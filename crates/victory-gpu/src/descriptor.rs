//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod card_tables;
#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

static NEXT_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// Identity of this heap allocation. Dynamic descriptor slot releases
    /// carry it so a later heap reusing the same address cannot inherit them.
    pub(crate) id: u64,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let shift = *INDEX_SHIFTS.get(self.desc.kind as usize)?;
        let at = handle.checked_sub(self.start)?;
        let index = at >> shift;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The descriptor start handles inside this heap that lie at or past
    /// `host_count`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn unmirrored_handles(&self, host_count: u32) -> Option<std::ops::RangeInclusive<u64>> {
        if host_count >= self.desc.count {
            return None;
        }
        let step = u64::from(increment(self.desc.kind)?);
        let first = self.start.checked_add(u64::from(host_count) * step)?;
        let last = self.start.checked_add(u64::from(self.desc.count - 1) * step)?;
        Some(first..=last)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors `count` descriptors copied to `dst`, `step` bytes apart, with
/// one heap lookup, one pending lock and one batch of retirements and
/// reclaims (upstream #3265). [`mirror`] took the `SHADER_HEAPS` lock,
/// searched the heaps and locked `pending` once per slot.
/// `VICTORY_COPY_MIRROR_BATCH=0`: slot by slot, as before.
#[cfg(windows)]
fn mirror_copy(dst: u64, count: u32, kind: u32, step: u64) {
    let slot_by_slot = || {
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    };
    if count == 0 || !crate::toggled!("VICTORY_COPY_MIRROR_BATCH") {
        return slot_by_slot();
    }
    let end = dst + u64::from(count) * step;
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(start, limit, at)) = heaps
        .iter()
        .find(|&&(start, limit, _)| dst < limit && start < end)
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let whole = dst >= start
        && end <= limit
        && kind == heap.desc.kind
        && (dst - start) % step == 0
        && heap.index(end - step).is_some();
    let first = heap.index(dst).filter(|_| whole);
    let Some(first) = first else {
        // A range crossing a heap boundary or of another stride: each
        // handle looked up on its own.
        drop(heaps);
        return slot_by_slot();
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.extend(first..first + count),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                let mut batch = host::SyncBatch::default();
                for i in first..first + count {
                    host.mirror_sync(i, start + u64::from(i) * step, &mut batch);
                }
                host.finish_sync(batch);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            // (The submitting thread waits for its rounds.)
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                priority.keep();
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (from, to) = (at as u64, (at as u64).saturating_add(len as u64));
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
/// Invalidates shader-visible descriptor heap buffer slots referencing any resource
/// pointer in `old_raws` in a single pass per heap (`VICTORY_ADAPTIVE_VRAM`).
#[cfg(windows)]
pub(crate) fn invalidate_buffer_shadows(old_raws: &mut Vec<usize>) -> u32 {
    old_raws.retain(|&r| r != 0);
    if old_raws.is_empty() {
        return 0;
    }
    old_raws.sort_unstable();
    old_raws.dedup();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut total = 0u32;
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered shader-visible heaps remain live until dropped/unregistered.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            total += host.invalidate_buffer_shadows(old_raws);
        }
    }
    total
}

#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let (pages_a_job, records_a_job) = sync_jobs();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let began = std::time::Instant::now();
        let taken = written.take(start as usize, end as usize);
        spent[0] += since(began);
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for (range_from, range_end) in taken {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
                page += crate::watch::PAGE;
            }
        }
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole =
                        unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    records
                };
                for (pos, &index) in changed.iter().enumerate() {
                    if let Some(&ahead) = changed.get(pos + 8) {
                        host.prefetch_slot(ahead);
                    }
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
            let mut batch = host::SyncBatch::default();
            let chunk = make.chunks(records_a_job).nth(n).unwrap_or_default();
            for (pos, &index) in chunk.iter().enumerate() {
                if let Some(&ahead) = chunk.get(pos + 8) {
                    host.prefetch_slot(ahead);
                }
                host.mirror_sync(index, start + u64::from(index) * step, &mut batch);
            }
            host.finish_sync(batch);
        });
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0` turns it off; on by default).
#[cfg(windows)]
fn sync_in_place() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time when `VICTORY_SYNC_FINE=0`.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time when `VICTORY_SYNC_FINE=0`.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// With `VICTORY_SYNC_FINE` (on by default): pages and records [`sync_heaps`]
/// gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;
#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=0` uses [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`]; on by
/// default: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`]).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    if let Some(fine) = crate::ab::pick("VICTORY_SYNC_FINE") {
        return if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_none_or(|v| v != "0")) {
        (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE)
    } else {
        (SYNC_PAGES, SYNC_AT_A_TIME)
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::draw::in_place_indirect_line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if quick[0] > 0.0 || sync_jobs().0 == SYNC_PAGES_FINE {
        tracing::info!(
            "writes of view slots per frame (VICTORY_SPANS_QUICK=0: off): {:.0} leaving the placed views' spans alone, {:.0} under \
             their lock; the heaps' records in jobs of {} pages (VICTORY_SYNC_FINE)",
            quick[0],
            quick[1],
            sync_jobs().0
        );
    }
    if pages == 0 {
        return;
    }
    if sync_in_place() {
        tracing::info!(
            "the heaps' records read where they are (VICTORY_SYNC_IN_PLACE=0: off): {:.1} pages per frame, {short} of them not all \
             there since the last line",
            pages as f64 / frames
        );
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && unsafe { &*(heap as *const Heap) }.id == id
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`. `kept`: whether the slot holds the buffer
/// (not for one that lives as long as the process; provenance:
/// Corgansm/victory-corgi 6bf8fcff7, Corgansm, GPL-3.0-or-later).
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
    kept: bool,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size, kept);
    }
}

#[cfg(windows)]
pub(crate) fn flush_card_tables(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    signal_fence: u64,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList> {
    if !card_tables::any_configured() {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let tables = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .flat_map(host::HostHeap::card_tables);
    card_tables::record_table_copies(device, fence, signal_fence, tables)
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

const STRIDES: [u32; 4] = [32, 16, 128, 128];
const INDEX_SHIFTS: [u8; 4] = [5, 4, 7, 7];

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    STRIDES.get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        if self.described != 0 {
            return self.explicit_desc();
        }
        let (format, resource) = self.default_shape()?;
        let slices = u32::from(resource.DepthOrArraySize);
        let mut view = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: DXGI_FORMAT(format as i32),
            ..Default::default()
        };
        match resource.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D if slices > 1 => {
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if resource.SampleDesc.Count > 1 && slices > 1 => {
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                view.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: 0, ArraySize: slices };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if resource.SampleDesc.Count > 1 => view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if slices > 1 => {
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                view.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices, PlaneSlice: 0 };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: 0, FirstWSlice: 0, WSize: slices };
            }
            _ => return None,
        }
        Some(view)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        if self.described != 0 {
            return self.explicit_desc();
        }
        let (format, resource) = self.default_shape()?;
        let slices = u32::from(resource.DepthOrArraySize);
        let mut view = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(format as i32),
            ..Default::default()
        };
        match resource.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D if slices > 1 => {
                view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1DARRAY;
                view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if resource.SampleDesc.Count > 1 && slices > 1 => {
                view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                view.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: 0, ArraySize: slices };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if resource.SampleDesc.Count > 1 => view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if slices > 1 => {
                view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                view.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D,
            _ => return None,
        }
        Some(view)
    }

    /// Default view needed only when host texture is typeless. Its typed
    /// format comes from the title; its shape comes from the live host copy.
    /// (From AScriver/Vice-Tay 5c2b96c, g6-vt4.)
    #[cfg(windows)]
    fn default_shape(&self) -> Option<(u32, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC)> {
        let format = crate::resource::view_format(self.resource)?;
        let resource = crate::resource::host_resource(self.resource)?;
        // SAFETY: the host copy remains live while the guest resource does.
        let desc = unsafe { resource.GetDesc() };
        Some((crate::resource::target_format(crate::resource::pc_format(format)), desc))
    }

    /// Explicit description keeps the title's dimension and subresource
    /// range; only its format needs host translation.
    #[cfg(windows)]
    fn explicit_desc<T>(&self) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = self.desc;
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
/// Lightweight 64-bit FxHasher so `Views` and per-thread L2/L3 caches avoid
/// pointer-chasing `BTreeMap` nodes without depending on OS-specific modules.
#[derive(Default)]
struct ViewHasher(u64);

impl std::hash::Hasher for ViewHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 33)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            self.write_u64(w);
            i += 8;
        }
        while i + 4 <= bytes.len() {
            let w = u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap());
            self.write_u32(w);
            i += 4;
        }
        while i < bytes.len() {
            self.write_u8(bytes[i]);
            i += 1;
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }
}

type FastViewMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<ViewHasher>>;

struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: FastViewMap<View, u32>,
    /// Entries naming each resource.
    by_resource: FastViewMap<usize, Vec<u32>>,
    free: Vec<u32>,
}

/// Append-only table of placed-view shapes, kept under its own `RwLock` so
/// frequent `PLACED` lookups across recording threads never stall behind
/// `VIEWS` resource-creation or `forget` writes.
struct ViewShapes {
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: FastViewMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry)
/// and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> = std::sync::LazyLock::new(|| {
    std::sync::RwLock::new(Views {
        list: Vec::new(),
        index: FastViewMap::with_capacity_and_hasher(1 << 17, Default::default()),
        by_resource: FastViewMap::default(),
        free: Vec::new(),
    })
});

static VIEW_SHAPES: std::sync::LazyLock<std::sync::RwLock<ViewShapes>> =
    std::sync::LazyLock::new(|| {
        std::sync::RwLock::new(ViewShapes {
            shapes: Vec::new(),
            shape_index: FastViewMap::default(),
        })
    });
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl ViewShapes {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    #[allow(dead_code)]
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }
}

impl Views {
    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        let gen_val = self.list[i as usize].1;
        entry_gen_store(i, gen_val);
        [i, gen_val]
    }
}

/// Lock-free segmented per-slot generation table for [`Views::list`].
/// `forget()` updates ONLY the freed slot's atomic generation so unrelated
/// entries in every thread's L2/L3 TLS cache remain valid indefinitely.
const GEN_CHUNK_SHIFT: usize = 12;
const GEN_CHUNK_SIZE: usize = 1 << GEN_CHUNK_SHIFT;
const GEN_CHUNKS: usize = 128; // up to 524,288 table slots

static ENTRY_GENS: [std::sync::OnceLock<Box<[std::sync::atomic::AtomicU32; GEN_CHUNK_SIZE]>>; GEN_CHUNKS] =
    [const { std::sync::OnceLock::new() }; GEN_CHUNKS];

#[inline]
fn entry_gen_store(i: u32, gen_val: u32) {
    let chunk = (i as usize) >> GEN_CHUNK_SHIFT;
    if let Some(slot) = ENTRY_GENS.get(chunk) {
        let table = slot.get_or_init(|| {
            (0..GEN_CHUNK_SIZE)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap()
        });
        table[(i as usize) & (GEN_CHUNK_SIZE - 1)].store(gen_val, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn entry_gen_load(i: u32) -> u32 {
    let chunk = (i as usize) >> GEN_CHUNK_SHIFT;
    let Some(slot) = ENTRY_GENS.get(chunk) else { return 0 };
    let Some(table) = slot.get() else { return 0 };
    table[(i as usize) & (GEN_CHUNK_SIZE - 1)].load(std::sync::atomic::Ordering::Acquire)
}

const TLS_SHAPE_SLOTS: usize = 4096;
const TLS_ENTRY_SLOTS: usize = 8192;
const TLS_VIEW_WORDS_BUCKETS: usize = 4096;

#[derive(Clone, Default)]
struct TlsViewEntry {
    i: u32,
    generation: u32,
    view: Option<View>,
}

struct TlsViewsCache {
    /// Append-only `Views::shapes` cache (`shape_id -> Shape`). Never invalidated.
    shapes: Box<[Option<(u32, Shape)>; TLS_SHAPE_SLOTS]>,
    /// Reverse `Shape -> shape_id` map for `words_for(View::Placed(..))`. Never invalidated.
    shape_ids: FastViewMap<Shape, u32>,
    /// Per-slot generation-validated table entry cache (`(i, generation) -> View`).
    entries: Box<[TlsViewEntry; TLS_ENTRY_SLOTS]>,
    /// 2-way set-associative reverse `View -> (i, generation)` cache for `words_for()`,
    /// validated lock-free via `entry_gen_load(i) == generation`.
    view_words: Box<[[Option<(View, u32, u32)>; 2]; TLS_VIEW_WORDS_BUCKETS]>,
}

impl TlsViewsCache {
    fn new() -> Self {
        Self {
            shapes: vec![None; TLS_SHAPE_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            shape_ids: FastViewMap::default(),
            entries: vec![TlsViewEntry::default(); TLS_ENTRY_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            view_words: vec![[None, None]; TLS_VIEW_WORDS_BUCKETS].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

#[inline]
fn hash_view(view: &View) -> usize {
    use std::hash::{Hash, Hasher};
    let mut h = ViewHasher::default();
    view.hash(&mut h);
    h.finish() as usize
}

thread_local! {
    static TLS_VIEWS: std::cell::RefCell<TlsViewsCache> = std::cell::RefCell::new(TlsViewsCache::new());
}

#[inline]
fn build_placed_view(shape: &Shape, address: u64) -> View {
    let (unordered, resource, rest) = *shape;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    let cached = TLS_VIEWS.with(|c| c.borrow().shape_ids.get(&shape).copied());
                    let shape_id = match cached {
                        Some(id) => Some(id),
                        None => {
                            let known = shapes_read().shape_index.get(&shape).copied();
                            let resolved = known.or_else(|| shapes_write().shape(shape));
                            if let Some(id) = resolved {
                                TLS_VIEWS.with(|c| {
                                    let mut c = c.borrow_mut();
                                    c.shape_ids.insert(shape, id);
                                    c.shapes[(id as usize) & (TLS_SHAPE_SLOTS - 1)] = Some((id, shape));
                                });
                            }
                            resolved
                        }
                    };
                    if let Some(shape) = shape_id {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // Check lock-free 2-way TLS cache before touching the global `VIEWS` RwLock.
    let vh = hash_view(&view) & (TLS_VIEW_WORDS_BUCKETS - 1);
    let cached_words = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        for way in &c.view_words[vh] {
            if let Some((v, i, g)) = way.as_ref()
                && *v == view
                && entry_gen_load(*i) == *g
            {
                return Some([*i, *g]);
            }
        }
        None
    });
    if let Some(words) = cached_words {
        return words;
    }
    let words = if let Some(words) = views_read().entry_of(&view) {
        words
    } else {
        views_write().entry(view.clone())
    };
    let [i, g] = words;
    if entry_gen_load(i) == g {
        TLS_VIEWS.with(|c| {
            let mut c = c.borrow_mut();
            let bucket = &mut c.view_words[vh];
            bucket[1] = bucket[0].take();
            bucket[0] = Some((view.clone(), i, g));
            let slot_idx = (i as usize ^ (g as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
            c.entries[slot_idx] = TlsViewEntry { i, generation: g, view: Some(view) };
        });
    }
    words
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

fn shapes_read() -> std::sync::RwLockReadGuard<'static, ViewShapes> {
    VIEW_SHAPES.read().unwrap_or_else(|e| e.into_inner())
}

fn shapes_write() -> std::sync::RwLockWriteGuard<'static, ViewShapes> {
    VIEW_SHAPES.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let shapes = shapes_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + shapes.shapes.capacity() as u64 * shape
            + shapes.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        shapes.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

/// A title descriptor slot showing an idle texture (`skornuta/victory-memory-stack`
/// `57fb136` + `trustno1-coder/darner`, GPL-3.0-or-later).
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) struct EvictionSlot {
    pub(crate) heap: usize,
    pub(crate) heap_ptr: usize,
    pub(crate) index: u32,
    pub(crate) key: u64,
}

/// Finds idle textures in `raws` (`raw ID3D12Resource -> Resource address`) that
/// are ONLY shown by cold table-bound title slots (never bindless-only slots and
/// never active dynamic slots), untouched since `cutoff`.
#[cfg(windows)]
#[allow(clippy::type_complexity)]
pub(crate) fn evictable_slots(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> (std::collections::HashMap<usize, Vec<EvictionSlot>>, u64, u64) {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<EvictionSlot>> = std::collections::HashMap::new();
    let mut blocked = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: registered heap is live while `SHADER_HEAPS` read lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            let heap_ptr = host.instance_ptr();
            for (index, raw, key, ok, lately, _indexed) in host.slots_showing(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if ok {
                    by_texture.entry(raw).or_default().push(EvictionSlot {
                        heap: at,
                        heap_ptr,
                        index,
                        key,
                    });
                } else {
                    blocked.insert(raw);
                }
            }
        }
    }
    let kept = seen.iter().filter(|raw| !blocked.contains(raw)).count() as u64;
    by_texture.retain(|raw, _| !seen.contains(raw) && !blocked.contains(raw));
    (
        by_texture
            .into_iter()
            .filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots)))
            .collect(),
        kept,
        blocked.len() as u64,
    )
}

/// Resets cold table slots of `resource` (`raw`) to null/reclaimed and puts their
/// handles into `WAITING` so any future table bind or `texture_made` restores them.
#[cfg(windows)]
pub(crate) fn evict_slots(
    resource: usize,
    raw: usize,
    slots: &[EvictionSlot],
    frame: u64,
    cutoff: u64,
) -> (u64, bool) {
    let (mut n, mut changed) = (0, false);
    for slot in slots {
        let EvictionSlot { heap: at, index, .. } = *slot;
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: registered heap is live while `SHADER_HEAPS` read lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        let Some(evicted) = host.texture_slot_evicted(slot, raw, frame, cutoff) else {
            changed = true;
            continue;
        };
        if evicted {
            drop(heaps);
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    (n, changed)
}

/// Finds dead (superseded or unmapped) render-target copies in `raws` shown solely
/// by title non-sampler slots untouched since `cutoff`.
#[cfg(windows)]
pub(crate) fn evictable_dead_rt_slots(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> std::collections::HashMap<usize, Vec<(usize, u32)>> {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<(usize, u32)>> = std::collections::HashMap::new();
    let mut seen = std::collections::HashSet::new();
    let mut other = std::collections::HashSet::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: registered heap is live while `SHADER_HEAPS` read lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            for (index, raw, _key, ok, lately, indexed) in host.slots_showing(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if ok || indexed {
                    by_texture.entry(raw).or_default().push((at, index));
                } else {
                    other.insert(raw);
                }
            }
        }
    }
    by_texture.retain(|raw, _| !seen.contains(raw) && !other.contains(raw));
    by_texture
        .into_iter()
        .filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots)))
        .collect()
}

/// Resets stale title slots pinning a dead render-target host copy (`expected_raw`).
#[cfg(windows)]
pub(crate) fn evict_dead_rt_slots(
    resource: usize,
    expected_raw: usize,
    slots: &[(usize, u32)],
    frame: u64,
    cutoff: u64,
) -> (u64, bool) {
    let (mut n, mut busy) = (0, false);
    for &(at, index) in slots {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: registered heap is live while `SHADER_HEAPS` read lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        let Some(evicted) = host.texture_slot_evicted_raw(index, expected_raw, frame, cutoff) else {
            busy = true;
            continue;
        };
        if evicted {
            drop(heaps);
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    (n, busy)
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    // Fast path: check under shared read lock before stalling readers with a write lock.
    if !views_read().by_resource.contains_key(&resource) {
        return;
    }
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        let next_gen = ((generation + 1) & GENERATIONS).max(1);
        views.list[i as usize].1 = next_gen;
        entry_gen_store(i, next_gen);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// Lock-free liveness check for a descriptor record `(i, generation)`.
/// Inline views (`CONSTANT` / `PLACED`) never die on `forget`; table entries
/// remain live iff `ENTRY_GENS[i] == generation`.
#[inline]
pub(crate) fn is_view_live(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => {
            let live_gen = entry_gen_load(i);
            live_gen != 0 && live_gen == generation
        }
        CONSTANT | PLACED => true,
        _ => false,
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let live_gen = entry_gen_load(i);
            if live_gen != 0 && live_gen != generation {
                return None;
            }
            let slot_idx =
                (i as usize ^ (generation as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
            if live_gen == generation {
                let hit = TLS_VIEWS.with(|c| {
                    let c = c.borrow();
                    let entry = &c.entries[slot_idx];
                    if entry.i == i && entry.generation == generation {
                        entry.view.clone()
                    } else {
                        None
                    }
                });
                if hit.is_some() {
                    return hit;
                }
            }
            let found = {
                let views = views_read();
                let (view, current) = views.list.get(i as usize)?;
                (*current == generation).then(|| view.clone())
            };
            if let Some(ref view) = found
                && live_gen == generation
            {
                TLS_VIEWS.with(|c| {
                    let mut c = c.borrow_mut();
                    c.entries[slot_idx] = TlsViewEntry {
                        i,
                        generation,
                        view: Some(view.clone()),
                    };
                });
            }
            found
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let p = payload(i, generation);
            let address = p & ((1 << PLACED_ADDRESS_BITS) - 1);
            let shape_id = (p >> PLACED_ADDRESS_BITS) as u32;
            let slot_idx = (shape_id as usize) & (TLS_SHAPE_SLOTS - 1);
            let cached = TLS_VIEWS.with(|c| {
                let c = c.borrow();
                c.shapes[slot_idx]
                    .as_ref()
                    .and_then(|(id, s)| (*id == shape_id).then(|| build_placed_view(s, address)))
            });
            if cached.is_some() {
                return cached;
            }
            let shape = {
                let shapes = shapes_read();
                *shapes.shapes.get(shape_id as usize)?
            };
            TLS_VIEWS.with(|c| {
                c.borrow_mut().shapes[slot_idx] = Some((shape_id, shape));
            });
            Some(build_placed_view(&shape, address))
        }
        _ => None,
    }
}

/// Whether `words` (already checked as `VIEW_TAG`) encodes a `View::Constant`.
/// Lets `draw::State::build_slots` skip `ListViews` map lookup and duplicate
/// `view_at` resolution for constant buffer views.
#[inline]
pub(crate) fn is_constant_record(words: [u32; 3]) -> bool {
    (words[2] >> KIND_SHIFT) == CONSTANT
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded in `words`, if one is (and its resource is alive).
#[inline]
pub(crate) fn view_words(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    view_words(words)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    // Marvisak/VIctory #2449: a null description clears the previous binding.
    let [lo, hi, size, _] = words(desc).unwrap_or([0; 4]);
    let address = u64::from(lo) | u64::from(hi) << 32;
    record(handle, View::Constant(address, size));
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Zeroes unused D3D12_RESOURCE_DESC alignment padding (`resource[1]`, `resource[13]`),
/// console SRV/UAV trailing format/memory & LOD-hint words (`desc[12..16]`),
/// D3D12_SHADER_RESOURCE_VIEW_DESC 4-byte union alignment padding (`desc[3]`), and
/// uninitialized union tail words per `ViewDimension`. None of these words are read
/// on host, and stack garbage or per-frame LOD hints in them otherwise explode
/// `Views::shapes` and leak entries into `Views::list`.
#[inline]
fn canonical_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    if !unordered {
        desc[3] = 0;
        let tail = match desc[1] {
            1 | 3 | 10 => 9,     // Buffer, Tex1DArray, TexCubeArray
            2 | 8 | 9 => 7,      // Tex1D, Tex3D, TexCube
            4 => 8,              // Tex2D (preserves ResourceMinLODClamp at desc[7])
            5 => 10,             // Tex2DArray
            6 => 4,              // Tex2DMS
            7 | 11 => 6,         // Tex2DMSArray, RaytracingAS
            _ => 10,
        };
        desc[tail..10].fill(0);
    } else {
        let tail = match desc[1] {
            1 => 9,      // Buffer
            2 => 3,      // Tex1D
            3 | 8 => 5,  // Tex1DArray, Tex3D
            4 => 4,      // Tex2D
            5 => 6,      // Tex2DArray
            _ => 10,
        };
        desc[tail..10].fill(0);
    }
    desc[12] = 0;
    desc[13] = 0;
    desc[14] = 0;
    desc[15] = 0;
    (resource, desc)
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        mirror_copy(dst, count, kind, step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        id: NEXT_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// A contiguous copy queues every slot before the host heap exists and
    /// makes them on it after (upstream #3265).
    #[cfg(windows)]
    #[test]
    fn descriptor_copies_mirror_batched_slots_before_and_after_host_creation() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 320,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let dst = heap(h).start;
        let mut source = vec![[0u64; 2]; 304];
        let src = source.as_mut_ptr() as u64;
        let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
        for i in [0, 255, 256, 303] {
            create_sampler(null, &sampler, src + i * 16);
        }
        copy_simple(null, 304, dst, src, SAMPLERS);
        assert_eq!(heap(h).pending.lock().unwrap().len(), 304);
        if crate::host::host().is_some() {
            let host = heap(h).host().expect("host sampler heap");
            for i in [0, 255, 256, 303] {
                assert!(host.made(i), "slot {i} made from the queue");
            }
            copy_simple(null, 304, dst, src, SAMPLERS);
            for i in [0, 255, 256, 303] {
                assert!(host.made(i), "slot {i} made again by the batch");
            }
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        drop(source);
    }

    #[test]
    fn null_cbv_clears_a_stale_view() {
        let mut slot = [0u64; 4];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        create_cbv(null, &[0x1000, 1, 256, 0], handle);
        assert_eq!(view(handle), Some(View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, null.cast(), handle);
        assert_eq!(view(handle), Some(View::Constant(0, 0)));
        create_srv(null, null, std::ptr::null(), handle);
        assert_eq!(view(handle), Some(View::Shader(0, None)));
        create_cbv(null, null.cast(), handle);
        assert_eq!(view(handle), Some(View::Constant(0, 0)));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let (canon_res, mut canon_srv) = canonical_placed(false, resource, desc);
        let (_, mut canon_uav) = canonical_placed(true, resource, desc);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == canon_res,
            _ => false,
        };
        let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || shapes_read().shapes.iter().filter(|s| s.1 == canon_res).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_srv[10], canon_srv[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_uav[10], canon_uav[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, canon_res, canon_uav)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        (canon_srv[10], canon_srv[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[test]
    fn tls_view_cache_invalidates_on_forget() {
        let res_a = 0xDEAD_BEEF_1000usize;
        let res_b = 0xDEAD_BEEF_2000usize;
        let res_c = 0xDEAD_BEEF_3000usize;
        let va = View::Shader(res_a, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
        let vc = View::Shader(res_c, Some([3, 3, 3, 3, 3, 3, 3, 3, 3, 3]));
        let [ia, ga] = words_for(va.clone());
        let [ic, gc] = words_for(vc.clone());
        assert!(is_view_live(ia, ga));
        assert!(is_view_live(ic, gc));
        assert_eq!(view_at(ia, ga), Some(va.clone()));
        assert_eq!(view_at(ia, ga), Some(va));
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        forget(res_a);
        assert!(!is_view_live(ia, ga));
        assert!(is_view_live(ic, gc));
        assert_eq!(view_at(ia, ga), None);
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        let vb = View::Shader(res_b, Some([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]));
        let [ib, gb] = words_for(vb.clone());
        assert_eq!(view_at(ib, gb), Some(vb.clone()));
        assert_eq!(view_at(ib, gb), Some(vb));
        assert_eq!(view_at(ia, ga), None);
        forget(res_b);
        forget(res_c);
        assert_eq!(view_at(ib, gb), None);
        assert_eq!(view_at(ic, gc), None);
    }

    #[test]
    fn placed_views_with_varying_lod_hints_share_one_shape() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        let mut resource = [3u32, 0, 0, 0, 1024, 0, 1024, 0x9_0001, 98, 1, 0, 0x105, 0x7777_0001, 0];
        let mut desc = [0u32; 16];
        desc[0] = 98;
        desc[1] = 4;
        desc[2] = 0x1688;
        desc[5] = 9;
        let (canon_res, _) = canonical_placed(false, resource, desc);
        let shapes = || shapes_read().shapes.iter().filter(|s| s.1 == canon_res).count();
        let before_entries = views_read().list.len();
        for n in 0..1_000u32 {
            resource[1] = n.wrapping_mul(0x9e37_79b9);
            resource[13] = n ^ 0xa5a5_5a5a;
            let addr = 0xd_5000_0000u64 + u64::from(n) * 0x1_0000;
            desc[3] = n.wrapping_mul(0x1337_cafe);
            desc[8] = n ^ 0xdead_0000;
            desc[9] = n.rotate_left(13);
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            desc[12] = n & 0xff;
            desc[13] = (n >> 8) & 0xff;
            desc[14] = (n as f32 * 0.013).to_bits();
            desc[15] = n;
            create_placed_srv(null, &resource, &desc, at);
        }
        assert_eq!(shapes(), 1);
        assert_eq!(VIEWS.read().unwrap().list.len(), before_entries);
    }

    #[test]
    fn heap_indices_include_interior_bytes_and_exclude_the_end() {
        for (kind, step) in [(0, 32u64), (1, 16), (2, 128), (3, 128)] {
            let heap = Heap {
                object: Object::new(&FUNCTIONS),
                desc: HeapDesc {
                    kind,
                    count: 3,
                    flags: 0,
                    nodes: 0,
                },
                id: 1,
                start: 0x1000,
                memory: None,
                #[cfg(windows)]
                host: std::sync::OnceLock::new(),
                #[cfg(windows)]
                pending: std::sync::Mutex::new(Vec::new()),
                #[cfg(windows)]
                written: None,
            };
            assert_eq!(heap.index(0x0fff), None);
            assert_eq!(heap.index(0x1000), Some(0));
            assert_eq!(heap.index(0x1000 + step - 1), Some(0));
            assert_eq!(heap.index(0x1000 + step), Some(1));
            assert_eq!(heap.index(0x1000 + 3 * step - 1), Some(2));
            assert_eq!(heap.index(0x1000 + 3 * step), None);
            assert_eq!(heap.unmirrored_handles(3), None);
            assert_eq!(heap.unmirrored_handles(1), Some((0x1000 + step)..=(0x1000 + 2 * step)));
        }
    }

    #[cfg(windows)]
    #[test]
    fn in_shader_heap_takes_no_empty_range_and_does_not_overflow() {
        let _ = in_shader_heap(usize::MAX - 7, 16);
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((0x1000, 0x2000, 0));
        drop(heaps);
        let empty_inside = in_shader_heap(0x1800, 0);
        let one_inside = in_shader_heap(0x1800, 1);
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, at)| at != 0);
        drop(heaps);
        assert!(!empty_inside);
        assert!(one_inside);
    }
}

#[cfg(all(test, windows))]
#[path = "descriptor/default_view_tests.rs"]
mod default_view_tests;
