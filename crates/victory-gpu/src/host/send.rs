//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(crate) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;
/// Distinct destination buffers scattered in a single compute dispatch.
const SLOTS: usize = 8;
/// Maximum words dispatched in one `SCATTER` invocation.
const MOST_WORDS: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

/// Packs `(slot, byte_offset)` into the first word of a pair: `slot` in bits 29..31 (`0..8`),
/// `byte_offset / 4` in bits 0..29 (up to `2 GiB` per buffer, 4-byte aligned).
#[inline]
fn pack_pair_dest(slot: u32, byte_offset: usize) -> u32 {
    debug_assert!(slot < SLOTS as u32);
    debug_assert!(byte_offset < (1 << 31) && byte_offset.is_multiple_of(4));
    (slot << 29) | ((byte_offset >> 2) as u32)
}

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.saturating_add(len) <= (1 << 31) && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7)"
cbuffer Part : register(b0) { uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer c0 : register(u0);
RWByteAddressBuffer c1 : register(u1);
RWByteAddressBuffer c2 : register(u2);
RWByteAddressBuffer c3 : register(u3);
RWByteAddressBuffer c4 : register(u4);
RWByteAddressBuffer c5 : register(u5);
RWByteAddressBuffer c6 : register(u6);
RWByteAddressBuffer c7 : register(u7);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(id.x * 8u);
    uint s = p.x >> 29u;
    uint o = (p.x & 0x1fffffffu) << 2u;
    [branch] switch (s) {
        case 0u: c0.Store(o, p.y); break;
        case 1u: c1.Store(o, p.y); break;
        case 2u: c2.Store(o, p.y); break;
        case 3u: c3.Store(o, p.y); break;
        case 4u: c4.Store(o, p.y); break;
        case 5u: c5.Store(o, p.y); break;
        case 6u: c6.Store(o, p.y); break;
        default: c7.Store(o, p.y); break;
    }
}
"#;

/// Masked pages ([`crate::masked`], provenance: `Biskwit/VIctory-reloaded`
/// `649f5df1a`, Biskwit, GPL-3.0-or-later): each [`MASKED`] bytes, its copy's
/// offset and words, then a bit for each word (32 words a dword), then the
/// words. A thread for each word; a word whose bit is set is stored, no other.
const MASKED_STORE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint pages; };
ByteAddressBuffer masked : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    uint page = group.x / 16u;
    uint word = (group.x % 16u) * 64u + thread.x;
    if (page >= pages) return;
    uint base = at + page * 4240u;
    uint2 head = masked.Load2(base);
    if (word >= head.y) return;
    uint bits = masked.Load(base + 16u + (word / 32u) * 4u);
    if (((bits >> (word % 32u)) & 1u) == 0u) return;
    card.Store(head.x + word * 4u, masked.Load(base + 144u + word * 4u));
}
"#;

/// The bytes of a masked page in a submission's memory (`MASKED_STORE`).
const MASKED: u64 = 16 + 128 + 4096;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| made(host, SCATTER, "victory: changed words sent to the card")).as_ref()
}

/// The masked pages' pass.
fn masked_pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| made(host, MASKED_STORE, "victory: the title's words of masked pages sent to the card")).as_ref()
}

fn made(host: &Host, source: &str, called: &'static str) -> Option<Pass> {
    let code = compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
    // SAFETY: the code lives through the calls; the root signature is
    // inside it.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .ok()?;
        name(&pso, || called.into());
        Some(Pass { root, pso })
    }
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// While a submission has it, not the spares: the bytes its request
    /// needed, at the size made for it ([`IN_USE`]).
    lent: Option<u64>,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(need) = self.lent {
            IN_USE.back(self.size, need);
        }
    }
}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// The least send memory made ([`made_for`]).
const LEAST: u64 = 8 << 20;
/// Send memory steps by doubles up to [`STEP`], then in [`STEP`] increments up to [`BIG`].
const STEP: u64 = 64 << 20;
/// Above [`BIG`], buffers are allocated exact (`64 KiB` aligned) and freed asynchronously on return.
const BIG: u64 = 256 << 20;
const CLASSES: usize = 10;
const HOT_FLOOR: u64 = 16 << 20;
const ROOMY: u64 = 8 << 30;

fn class(size: u64) -> usize {
    ((size.max(LEAST).ilog2() - LEAST.ilog2()) as usize).min(CLASSES - 1)
}

/// Rolling active-send tracker ported from `trustno1-coder/darner` (`send.rs`, GPL-3.0-or-later).
struct InUse {
    now: [std::sync::atomic::AtomicU32; CLASSES],
    most: [std::sync::atomic::AtomicU32; CLASSES],
    need_now: std::sync::atomic::AtomicU64,
    need_most: std::sync::atomic::AtomicU64,
}

impl InUse {
    const fn new() -> Self {
        Self {
            now: [const { std::sync::atomic::AtomicU32::new(0) }; CLASSES],
            most: [const { std::sync::atomic::AtomicU32::new(0) }; CLASSES],
            need_now: std::sync::atomic::AtomicU64::new(0),
            need_most: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn lend(&self, size: u64, need: u64) {
        let c = class(size);
        let now = self.now[c].fetch_add(1, Ordering::Relaxed) + 1;
        self.most[c].fetch_max(now, Ordering::Relaxed);
        let need = self.need_now.fetch_add(need, Ordering::Relaxed) + need;
        self.need_most.fetch_max(need, Ordering::Relaxed);
    }

    fn back(&self, size: u64, need: u64) {
        let _ = self.now[class(size)].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
        let _ = self.need_now.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(need)));
    }

    fn roll(&self) -> Sweep {
        let out = self.need_now.load(Ordering::Relaxed);
        Sweep {
            most: std::array::from_fn(|c| {
                self.most[c].swap(self.now[c].load(Ordering::Relaxed), Ordering::Relaxed)
            }),
            need: self.need_most.swap(out, Ordering::Relaxed),
            out,
        }
    }
}

static IN_USE: InUse = InUse::new();

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sweep {
    most: [u32; CLASSES],
    need: u64,
    out: u64,
}

static SEEN: Mutex<std::collections::VecDeque<Sweep>> = Mutex::new(std::collections::VecDeque::new());

fn keep_sweeps() -> usize {
    static SWEEPS: OnceLock<usize> = OnceLock::new();
    *SWEEPS.get_or_init(|| {
        std::env::var("VICTORY_SEND_KEEP_SECONDS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(10)
            .min(600)
    })
}

#[derive(Debug, PartialEq)]
struct TrimLine {
    wanted: [u32; CLASSES],
    need: u64,
    floor: u64,
    room: u64,
}

fn remember(seen: &mut std::collections::VecDeque<Sweep>, sweep: Sweep, sweeps: usize) {
    if sweeps == 0 {
        seen.clear();
        return;
    }
    seen.push_back(sweep);
    while seen.len() > sweeps {
        seen.pop_front();
    }
}

fn wanted(seen: &std::collections::VecDeque<Sweep>) -> [u32; CLASSES] {
    seen.iter().fold([0; CLASSES], |most, sweep| {
        std::array::from_fn(|c| most[c].max(sweep.most[c]))
    })
}

fn room(cap: u64, free: u64) -> u64 {
    (u128::from(cap) * u128::from(free.min(ROOMY)) / u128::from(ROOMY)) as u64
}

fn trim_line(
    critical: bool,
    seen: &std::collections::VecDeque<Sweep>,
    free: u64,
    cap: u64,
) -> TrimLine {
    if critical {
        return TrimLine { wanted: [0; CLASSES], need: 0, floor: 0, room: 0 };
    }
    let Some(last) = seen.back() else {
        return TrimLine { wanted: [0; CLASSES], need: 0, floor: HOT_FLOOR, room: 0 };
    };
    let busiest = seen.iter().map(|s| s.need).max().unwrap_or(0);
    TrimLine {
        wanted: wanted(seen),
        need: busiest.saturating_sub(last.out),
        floor: HOT_FLOOR,
        room: room(cap, free),
    }
}

fn staying(sizes: &[u64], line: &TrimLine) -> Vec<bool> {
    let mut stay = vec![false; sizes.len()];
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (class(sizes[i]), std::cmp::Reverse(sizes[i])));
    let mut left = line.wanted;
    let mut kept_bytes = 0u64;
    for &i in &order {
        let c = class(sizes[i]);
        if left[c] > 0 {
            left[c] -= 1;
            stay[i] = true;
            kept_bytes += sizes[i];
        }
    }
    order.sort_by_key(|&i| sizes[i]);
    for &i in &order {
        if !stay[i] && (kept_bytes < line.need || kept_bytes + sizes[i] <= line.floor) {
            stay[i] = true;
            kept_bytes += sizes[i];
        }
    }
    let mut beyond = 0u64;
    for &i in &order {
        if !stay[i] && beyond + sizes[i] <= line.room {
            stay[i] = true;
            beyond += sizes[i];
        }
    }
    stay
}

/// Drops evicted send buffers on a dedicated `BelowNormal` worker thread outside `SPARE.lock()`,
/// so `victory-relay` and `victory-submit` never stall in WDDM unmap/destroy.
fn let_go(going: Vec<Memory>) {
    if going.is_empty() {
        return;
    }
    static FREE: OnceLock<Option<std::sync::mpsc::Sender<Vec<Memory>>>> = OnceLock::new();
    let free = FREE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<Memory>>();
        std::thread::Builder::new()
            .name("victory-send-free".into())
            .spawn(move || {
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: sets only this worker thread's priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                }
                for batch in rx {
                    drop(batch);
                }
            })
            .ok()
            .map(|_| tx)
    });
    match free {
        Some(tx) => {
            if let Err(back) = tx.send(going) {
                drop(back.0);
            }
        }
        None => drop(going),
    }
}

/// Called once per sweep (`sweep_pass`) to roll the 10-second active send window.
pub(super) fn tick() {
    let sweep = IN_USE.roll();
    remember(
        &mut SEEN.lock().unwrap_or_else(|e| e.into_inner()),
        sweep,
        keep_sweeps(),
    );
}

/// Called under host memory pressure (`trim_spare_chunks`): preserves the active
/// 10-second send working set while releasing leftover scene spikes off-thread.
pub(super) fn trim() {
    let critical = crate::residency::critical_commit();
    let free = if critical { 0 } else { crate::residency::physical_free() };
    let line = trim_line(
        critical,
        &SEEN.lock().unwrap_or_else(|e| e.into_inner()),
        free,
        kept(),
    );
    let going: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.is_empty() {
            return;
        }
        let sizes: Vec<u64> = spare.iter().map(|m| m.size).collect();
        let (stay, going): (Vec<_>, Vec<_>) = std::mem::take(&mut *spare)
            .into_iter()
            .zip(staying(&sizes, &line))
            .partition(|(_, stays)| *stays);
        *spare = stay.into_iter().map(|(m, _)| m).collect();
        going.into_iter().map(|(m, _)| m).collect()
    };
    let_go(going);
}

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    match (on_card(), crate::residency::limited_host_ram()) {
        (true, true) => 128 << 20,
        (true, false) => 256 << 20,
        (false, true) => 384 << 20,
        (false, false) => 768 << 20,
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`).
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn made_for(size: u64) -> u64 {
    let size = size.max(LEAST);
    if size <= STEP {
        size.next_power_of_two()
    } else if size <= BIG {
        size.next_multiple_of(STEP)
    } else {
        size.next_multiple_of(64 << 10)
    }
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    let need = made_for(size);
    let taken = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, m)| m.size >= size)
            .min_by_key(|(_, m)| m.size)
            .map(|(i, _)| i);
        fit.map(|i| spare.swap_remove(i))
    };
    let mut mem = match taken {
        Some(mem) => mem,
        None => {
            let alloc_size = need;
            let mapped = if on_card() { host.mapped_card_buffer(alloc_size, false) } else { None };
            let (buffer, data) = match mapped {
                Some(made) => made,
                None => host.upload_buffer(alloc_size)?,
            };
            name(&buffer, || "bytes a submission sends up".into());
            Memory {
                buffer,
                data: data as usize,
                size: alloc_size,
                lent: None,
            }
        }
    };
    if mem.size <= BIG {
        IN_USE.lend(mem.size, need);
        mem.lent = Some(need);
    }
    Some(mem)
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    if let Some(need) = memory.lent.take() {
        IN_USE.back(memory.size, need);
    }
    if memory.size > BIG {
        let_go(vec![memory]);
        return;
    }
    let most = kept();
    let mut going = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        let mut bytes: u64 = spare.iter().map(|m| m.size).sum();
        while bytes > most && !spare.is_empty() {
            let gone = spare.remove(0);
            bytes -= gone.size;
            going.push(gone);
        }
    }
    let_go(going);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides; masked pages and their
/// words stored.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), its pairs (where in the memory, how many, slot index `0..SLOTS`),
/// and its masked pages (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32, u32),
    masked: (u64, u32),
}

/// One batched `SCATTER` compute dispatch covering up to [`SLOTS`] buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ScatterBatch {
    at: u64,
    words: u32,
    uavs: [usize; SLOTS],
    count: usize,
}

/// Plans `ScatterBatch`es and per-copy `(pair_byte_offset, words, slot)` assignments.
fn plan_scatter_batches(word_counts: &[usize], start_at: u64) -> (Vec<(u64, u32, u32)>, Vec<ScatterBatch>, u64) {
    let mut at = start_at.next_multiple_of(16);
    let mut pairs_meta = Vec::with_capacity(word_counts.len());
    let mut batches: Vec<ScatterBatch> = Vec::with_capacity(word_counts.len().div_ceil(SLOTS));
    let mut cur = ScatterBatch {
        at,
        words: 0,
        uavs: [0; SLOTS],
        count: 0,
    };
    let flush = |cur: &mut ScatterBatch, batches: &mut Vec<ScatterBatch>, at: &mut u64| {
        if cur.count > 0 && cur.words > 0 {
            batches.push(cur.clone());
            *at = (*at).next_multiple_of(16);
        }
        cur.at = *at;
        cur.words = 0;
        cur.uavs = [0; SLOTS];
        cur.count = 0;
    };
    for (idx, &words) in word_counts.iter().enumerate() {
        if words == 0 {
            pairs_meta.push((at, 0, 0));
            continue;
        }
        if words > MOST_WORDS as usize {
            flush(&mut cur, &mut batches, &mut at);
            let copy_at = at;
            let mut rem = words;
            let mut sub_at = copy_at;
            while rem > 0 {
                let n = rem.min(MOST_WORDS as usize) as u32;
                let mut uavs = [0; SLOTS];
                uavs[0] = idx;
                batches.push(ScatterBatch {
                    at: sub_at,
                    words: n,
                    uavs,
                    count: 1,
                });
                sub_at += u64::from(n) * 8;
                rem -= n as usize;
            }
            at = sub_at.next_multiple_of(16);
            cur.at = at;
            pairs_meta.push((copy_at, words.min(u32::MAX as usize) as u32, 0));
            continue;
        }
        let w32 = words as u32;
        if cur.count == SLOTS || cur.words.saturating_add(w32) > MOST_WORDS {
            flush(&mut cur, &mut batches, &mut at);
        }
        let slot = cur.count as u32;
        cur.uavs[cur.count] = idx;
        cur.count += 1;
        cur.words += w32;
        let copy_at = at;
        at += u64::from(w32) * 8;
        pairs_meta.push((copy_at, w32, slot));
    }
    flush(&mut cur, &mut batches, &mut at);
    (pairs_meta, batches, at)
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    batches: Vec<ScatterBatch>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;
/// Minimum number of long runs to parallelize even when each is small.
const PARALLEL_COPY_MIN_RUNS: usize = 64;
/// Minimum bytes for the many-small-runs path to create at least two tasks.
const PARALLEL_COPY_SMALL_BYTES: u64 = COPY_TASK_BYTES as u64 + 1;

fn parallel_copy_work(beside: bool, moves: usize, total_run_bytes: u64, scatter: bool) -> bool {
    !beside
        && moves > 0
        && (scatter
            || total_run_bytes >= PARALLEL_COPY_MIN_BYTES
            || (moves >= PARALLEL_COPY_MIN_RUNS && total_run_bytes >= PARALLEL_COPY_SMALL_BYTES))
}

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
    (pieces, tasks)
}

/// Takes what `dirty` sends up out of the CPU sides, and the words of the
/// masked pages of each (`masked`, a list for each of `dirty`).
pub(super) fn take(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    masked: &[Vec<crate::masked::Masked>],
) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    if masked.iter().any(|m| !m.is_empty()) {
        masked_pass(host)?;
    }
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |a: usize, b: usize| short(a, b - a);
    let mut at = 0u64;
    let mut all_runs: Vec<Vec<(usize, u64, usize)>> = Vec::with_capacity(dirty.len());
    let mut copy_words: Vec<usize> = Vec::with_capacity(dirty.len());
    let mut chunk_words: Vec<usize> = Vec::with_capacity(dirty.len() * 2);
    let mut total_runs = 0usize;
    let mut total_run_bytes = 0u64;
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        let mut words = 0usize;
        let mut in_chunk = 0usize;
        let mut chunk_len = 0usize;
        for &(a, b) in ranges {
            if short(a, b) {
                let w = (b - a) / 4;
                words += w;
                in_chunk += w;
            } else {
                let len = b - a;
                runs.push((a, at, len));
                at += (len as u64).next_multiple_of(16);
                total_run_bytes += len as u64;
            }
            chunk_len += 1;
            if chunk_len == RUNS_AT_A_TIME {
                chunk_words.push(in_chunk);
                in_chunk = 0;
                chunk_len = 0;
            }
        }
        if chunk_len > 0 {
            chunk_words.push(in_chunk);
        }
        total_runs += runs.len();
        all_runs.push(runs);
        copy_words.push(words);
    }
    let (pairs_meta, batches, mut total_at) = plan_scatter_batches(&copy_words, at);
    let mut copies: Vec<Copy> = all_runs
        .into_iter()
        .zip(pairs_meta)
        .map(|(runs, pairs)| Copy {
            runs,
            pairs,
            masked: (0, 0),
        })
        .collect();
    let mut total_masked_pages = 0usize;
    let mut total_masked_bytes = 0u64;
    for (copy, pages) in copies.iter_mut().zip(masked) {
        copy.masked = (total_at, pages.len() as u32);
        total_at += pages.len() as u64 * MASKED;
        total_masked_pages += pages.len();
        total_masked_bytes += pages.iter().map(|p| 4 * u64::from(p.words)).sum::<u64>();
    }
    if total_at == 0 {
        return None;
    }
    let memory = memory(host, total_at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(total_runs + total_masked_pages);
    let mut work: Vec<(usize, &[(usize, usize)], usize, u32)> = Vec::with_capacity(chunk_words.len());
    let mut chunk_idx = 0usize;
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        let slot = copy.pairs.2;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words = chunk_words[chunk_idx];
            chunk_idx += 1;
            if words > 0 {
                work.push((from, chunk, to, slot));
                to += words * 8;
            }
        }
    }
    // The masked pages: their heads and masks here, their words with the
    // other bytes.
    for (((shadow, _), copy), pages) in dirty.iter().zip(&copies).zip(masked) {
        let from = shadow.card_data() as usize;
        for (i, page) in pages.iter().enumerate() {
            let to = memory.data + (copy.masked.0 + i as u64 * MASKED) as usize;
            // SAFETY: inside the memory, which has `MASKED` bytes for each
            // page.
            unsafe {
                (to as *mut [u32; 4]).write_unaligned([page.at as u32, page.words, 0, 0]);
                ((to + 16) as *mut [u32; crate::masked::WORDS / 32]).write_unaligned(page.mask);
            }
            // (The page's words lie in the copy's CPU side, which the thread
            // that asked alone writes there.)
            moves.push((from + page.at, to + 144, 4 * page.words as usize));
        }
    }
    let run_scatter = |i: usize| {
        let (from, ranges, to, slot) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges {
            if !short(a, b) {
                continue;
            }
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([pack_pair_dest(slot, offset), word]);
                    to = to.add(1);
                }
            }
        }
    };
    let total_move_bytes = total_run_bytes + total_masked_bytes;
    STATS[0].fetch_add(total_move_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    let card = on_card();
    let copy_slice = |pieces: &[(usize, usize, usize)]| {
        if card {
            for &(from, to, len) in pieces {
                // SAFETY: disjoint non-overlapping destination slices in
                // `memory.data` and read-only CPU-side source mappings.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
        } else {
            let mut streamed = false;
            for &(from, to, len) in pieces {
                streamed |= len >= 256;
                // SAFETY: disjoint non-overlapping destination slices in
                // write-combined `memory.data` and CPU-side source mappings.
                unsafe { crate::shadow::copy_wc_slice(from as *const u8, to as *mut u8, len) };
            }
            if streamed {
                crate::shadow::wc_sfence();
            }
        }
    };
    let parallelize_copies = parallel_copy_work(false, moves.len(), total_move_bytes, !work.is_empty());
    if parallelize_copies {
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        let n_scatter = work.len();
        let total_tasks = n_scatter + copy_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i);
            } else {
                let (lo, hi) = copy_tasks[i - n_scatter];
                copy_slice(&copy_pieces[lo..hi]);
            }
        };
        if total_tasks > 1 {
            crate::land::each_under(total_tasks, &one);
        } else if total_tasks == 1 {
            one(0);
        }
    } else {
        if !work.is_empty() {
            if work.len() > 1 {
                crate::land::each_under(work.len(), &run_scatter);
            } else {
                run_scatter(0);
            }
        }
        copy_slice(&moves);
    }
    STATS[2].fetch_add(copy_words.iter().map(|&w| w as u64).sum(), Ordering::Relaxed);
    STATS[4].fetch_add(copies.iter().map(|c| u64::from(c.masked.1)).sum(), Ordering::Relaxed);
    STATS[5].fetch_add(masked.iter().flatten().map(|p| u64::from(p.count())).sum(), Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own {
        memory,
        copies,
        batches,
    })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) -> Vec<(*mut std::ffi::c_void, ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::with_capacity(dirty.len()), Vec::with_capacity(dirty.len()));
        let mut states: Vec<(*mut std::ffi::c_void, ID3D12Resource, D3D12_RESOURCE_STATES)> =
            Vec::with_capacity(dirty.len());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let has_pairs = copy.pairs.1 > 0;
            let has_masked = copy.masked.1 > 0;
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if has_pairs || has_masked {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || has_pairs || has_masked)
            {
                last.push(transition(&shadow.buffer, was, read));
                state = Some(read);
            }
            if let Some(st) = state {
                let raw = shadow.buffer.as_raw();
                if let Some(entry) = states.iter_mut().find(|(r, _, _)| *r == raw) {
                    entry.2 = st;
                } else {
                    states.push((raw, shadow.buffer.clone(), st));
                }
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && !self.batches.is_empty()
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                let mem_va = self.memory.buffer.GetGPUVirtualAddress();
                for batch in &self.batches {
                    list.SetComputeRootShaderResourceView(1, mem_va + batch.at);
                    let fallback_va = dirty[batch.uavs[0]].0.buffer.GetGPUVirtualAddress();
                    for s in 0..SLOTS {
                        let va = if s < batch.count {
                            dirty[batch.uavs[s]].0.buffer.GetGPUVirtualAddress()
                        } else {
                            fallback_va
                        };
                        list.SetComputeRootUnorderedAccessView(2 + s as u32, va);
                    }
                    list.SetComputeRoot32BitConstant(0, batch.words, 0);
                    list.Dispatch(batch.words.div_ceil(64), 1, 1);
                }
            }
            // The masked pages, after the pairs: other words of the same
            // copies, so no barrier between.
            if let Some(pass) = masked_pass(host)
                && self.copies.iter().any(|c| c.masked.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.masked.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    // Sixteen groups a page.
                    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION / 16;
                    let (at, pages) = copy.masked;
                    let mut done = 0;
                    while done < pages {
                        let n = (pages - done).min(MOST);
                        let constants = [(at + u64::from(done) * MASKED) as u32, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(16 * n, 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
        states
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_copy_threshold_requires_multiple_tasks() {
        assert!(!parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS,
            COPY_TASK_BYTES as u64,
            false
        ));
        assert!(parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS,
            PARALLEL_COPY_SMALL_BYTES,
            false
        ));
        assert!(!parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS - 1,
            PARALLEL_COPY_SMALL_BYTES,
            false
        ));
        assert!(parallel_copy_work(false, 1, PARALLEL_COPY_MIN_BYTES, false));
        assert!(parallel_copy_work(false, 1, 0, true));
        assert!(!parallel_copy_work(true, PARALLEL_COPY_MIN_RUNS, u64::MAX, true));
    }

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    #[test]
    fn pack_copy_tasks_handles_empty_exact_and_zero_length() {
        let (pieces, tasks) = pack_copy_tasks(&[]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[(0x1000, 0x2000, 0), (0x3000, 0x4000, 0)]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[
            (0x1000, 0x2000, 0),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES),
            (0x30_0000, 0x40_0000, 0),
        ]);
        assert_eq!(pieces, vec![(0x10_0000, 0x20_0000, COPY_TASK_BYTES)]);
        assert_eq!(tasks, vec![(0, 1)]);
    }

    #[test]
    fn pack_pair_dest_roundtrips_slot_and_2gib_offset() {
        for slot in 0..SLOTS as u32 {
            for &off in &[0usize, 4, 252, 0x10_0000, (1 << 31) - 4] {
                let packed = pack_pair_dest(slot, off);
                assert_eq!(packed >> 29, slot);
                assert_eq!(((packed & 0x1fff_ffff) as usize) << 2, off);
            }
        }
        assert!(short(0, 256));
        assert!(short((1 << 31) - 256, 256));
        assert!(!short((1 << 31) - 252, 256));
    }

    #[test]
    fn plan_scatter_batches_packs_eight_copies_per_dispatch() {
        let counts = [10usize, 0, 20, 30, 40, 50, 60, 70, 80, 90];
        let (meta, batches, end_at) = plan_scatter_batches(&counts, 12);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].at, 16);
        assert_eq!(batches[0].count, 8);
        assert_eq!(batches[0].words, 10 + 20 + 30 + 40 + 50 + 60 + 70 + 80);
        assert_eq!(batches[0].uavs, [0, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(meta[0], (16, 10, 0));
        assert_eq!(meta[2], (16 + 80, 20, 1));
        assert_eq!(meta[8], (16 + 280 * 8, 80, 7));
        assert_eq!(batches[1].at, (16 + 360 * 8u64).next_multiple_of(16));
        assert_eq!(batches[1].count, 1);
        assert_eq!(batches[1].words, 90);
        assert_eq!(batches[1].uavs[0], 9);
        assert_eq!(end_at, (batches[1].at + 90 * 8).next_multiple_of(16));
    }

    #[test]
    fn made_for_steps_by_64mib_above_64mib_and_exact_above_256mib() {
        assert_eq!(made_for(1), 8 << 20);
        assert_eq!(made_for(12 << 20), 16 << 20);
        assert_eq!(made_for(64 << 20), 64 << 20);
        assert_eq!(made_for(130 << 20), 192 << 20);
        assert_eq!(made_for(200 << 20), 256 << 20);
        assert_eq!(made_for((300 << 20) + 100), (300 << 20) + (64 << 10));
    }

    #[test]
    fn trim_line_preserves_recent_working_set_and_clears_on_critical_commit() {
        let mut seen = std::collections::VecDeque::new();
        let mut most = [0u32; CLASSES];
        most[class(16 << 20)] = 2;
        most[class(64 << 20)] = 1;
        remember(
            &mut seen,
            Sweep { most, need: 96 << 20, out: 16 << 20 },
            10,
        );
        let line = trim_line(false, &seen, 1 << 30, 384 << 20);
        let sizes = [64 << 20, 64 << 20, 16 << 20, 16 << 20, 8 << 20];
        let stay = staying(&sizes, &line);
        // 1x64 + 2x16 = 96 MiB wanted stays; extra 64 MiB exceeds 48 MiB room so it goes; 8 MiB fits room.
        assert_eq!(stay, vec![true, false, true, true, true]);
        let crit = trim_line(true, &seen, 1 << 30, 384 << 20);
        assert_eq!(staying(&sizes, &crit), vec![false; 5]);
    }
}
