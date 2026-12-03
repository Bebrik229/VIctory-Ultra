//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
    /// Bottom-of-pipe writes recorded into the current open `host` part, for
    /// intra-list `write -> wait` cut elision (`VICTORY_LATE_FENCE_JOIN`).
    #[cfg(windows)]
    pending_writes: std::sync::Mutex<Vec<(usize, usize, Written)>>,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `VICTORY_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        if work(host) {
            state.external_compute();
            state.replay(host);
        }
    });
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    /// A closed list of ours, to run among the title's.
    pub(crate) fn ours(host: crate::host::HostList) -> Self {
        Detached {
            host,
            _uploads: Vec::new(),
            _state: Default::default(),
        }
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and the `now_ms()` timestamp when it became idle.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// Idle-list trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

#[cfg(windows)]
fn push_idle_list(host: crate::host::HostList, bytes: u64, landed_early: bool) {
    let now = crate::host::now_ms();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
        idle.0.push(Idle(host, bytes, now));
        idle.1 += bytes;
        if let Some(secs) = idle_trim() {
            let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
            if n > 0 {
                let gone: Vec<Idle> = idle.0.drain(..n).collect();
                idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
                TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                drop(idle);
                if landed_early {
                    crate::host::retire(gone);
                } else {
                    crate::reaper::dispose(gone);
                }
            }
        }
    } else {
        drop(idle);
        if landed_early {
            crate::host::retire(host);
        } else {
            drop(host);
        }
    }
}

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// Recycled `draw::State` instances with warmed `HashMap`/`Vec` capacities so
/// `detach`/`detach_parts` never rebuilds 17 per-list collections from scratch
/// and `victory-reaper` never frees them on every landed submission.
#[cfg(windows)]
static STATE_IDLE: std::sync::Mutex<Vec<crate::draw::State>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
const STATE_IDLE_MOST: usize = 512;

#[cfg(windows)]
fn fresh_state() -> crate::draw::State {
    STATE_IDLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

#[cfg(windows)]
fn return_state(mut state: crate::draw::State) {
    state.reset(std::ptr::null());
    let mut idle = STATE_IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.len() < STATE_IDLE_MOST {
        idle.push(state);
    }
}

#[cfg(windows)]
struct RetiredState(Option<crate::draw::State>);

#[cfg(windows)]
impl Drop for RetiredState {
    fn drop(&mut self) {
        if let Some(state) = self.0.take() {
            return_state(state);
        }
    }
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
pub(crate) fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        return_state(_state);
        drop(_uploads);
        if !ran.contains(&i) || IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        push_idle_list(host, bytes, false);
    }
}

/// [`recycle`] for lists that have only just landed
/// (`VICTORY_RECYCLE_LANDED_EARLY=1`): the lists the card ran are reset and
/// kept for [`fresh_list`] at once, and what their commands named (descriptor
/// slots, upload memory, the objects the recording held) is retired on its
/// own, as late as it would have gone with the list. A list that is not
/// kept is retired too: nothing of a landed flight is freed before the lag.
#[cfg(windows)]
pub(crate) fn recycle_landed(lists: Vec<Detached>, ran: &[usize]) {
    for (i, mut detached) in lists.into_iter().enumerate() {
        if !pools() || !ran.contains(&i) {
            crate::host::retire(detached);
            continue;
        }
        crate::host::retire((
            RetiredState(Some(std::mem::take(&mut detached._state))),
            std::mem::take(&mut detached._uploads),
            detached.host.take_landed_objects(),
        ));
        let host = detached.host;
        host.reset();
        let bytes = host.scratch_kept();
        push_idle_list(host, bytes, true);
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    fresh.set_title_kind(list.kind as u8);
    current.close();
    if crate::host::hazard::defer_dispatch_barriers_active() {
        fresh.list.inherit_narrow(current.list.narrowed());
    }
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
type ListMap<T> = std::collections::HashMap<
    This,
    T,
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts (O(1) address-hashed lookup, wrq2007 a9340efc3f).
    let mut seen: ListMap<Option<(usize, usize)>> =
        ListMap::with_capacity_and_hasher(lists.len(), Default::default());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&at) = seen.get(&this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it. Leaving `list.host = None` defers
        // `fresh_list()` acquisition to `reset()` on the recording worker so
        // `victory-submit` never performs a dummy `fresh.close()` + double `reset()`.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.take() else {
            continue;
        };
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::replace(
            &mut *list.state.lock().unwrap_or_else(|e| e.into_inner()),
            fresh_state(),
        );
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.insert(this, if single { last } else { None });
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut at: ListMap<usize> = ListMap::with_capacity_and_hasher(lists.len(), Default::default());
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&i) = at.get(&this) {
            order.push(i);
            continue;
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it. Leaving `list.host = None` defers
        // `fresh_list()` acquisition to `reset()` on the recording worker so
        // `victory-submit` never performs a dummy `fresh.close()` + double `reset()`.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.take() else {
                continue;
            };
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state = std::mem::replace(
                &mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()),
                fresh_state(),
            );
            (host, uploads, state)
        };
        let place = taken.len();
        at.insert(this, place);
        order.push(place);
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    boxed_inner(kind, pipeline, thin, !thin)
}

/// A backing list for [`thin`]: starts with `host: None` so its first `RESET`
/// acquires an already-open list from [`fresh_list`] without a dummy `Close()`
/// + redundant `Reset()` pair.
#[cfg(windows)]
fn boxed_back(kind: u32) -> Box<List> {
    boxed_inner(kind, std::ptr::null(), false, false)
}

fn boxed_inner(kind: u32, pipeline: This, thin: bool, make_host: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = (thin, make_host);
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| make_host).and_then(|h| match h.new_list() {
            Ok(list) => {
                list.set_title_kind(kind as u8);
                Some(list)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
        #[cfg(windows)]
        pending_writes: std::sync::Mutex::new(Vec::new()),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if !this.is_null() {
        // SAFETY: `this` is a live `List` passed to `Close`.
        unsafe { (*this.cast::<List>()).state.lock().unwrap_or_else(|e| e.into_inner()).flush_slab() };
    }
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        list.pending_writes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        if let Some(host) = list.host.as_ref() {
            host.reset();
        } else if let Some(fresh) = fresh_list() {
            // `fresh_list()` already returns a clean, open `HostList` (either newly
            // created or reset once during `recycle`/`recycle_landed`).
            fresh.set_title_kind(list.kind as u8);
            list.host = Some(fresh);
        }
        if list.host.is_some() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).reset(pipeline);
            #[cfg(feature = "diagnostics")]
            crate::copystat::recorded(started);
        }
    }
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The host textures a UAV barrier the title records on `resource` is put
/// on: the twins its shaders write. A one-plane depth texture has one colour
/// twin. A depth-stencil texture's stencil plane and depth plane have one
/// each, and the title's barrier is on the whole texture, so it is on both:
/// the tiled lighting writes its material classes through unordered access
/// to the depth plane's twin, and a barrier left on the stencil plane's
/// waits for none of them. Empty for a resource the host gives no twin.
/// (Provenance: KyleS98/VIctory-Neo d533ce6 / Corgansm/victory-corgi 485a82309, GPL-3.0-or-later.)
#[cfg(windows)]
pub(crate) fn uav_barrier_twins(
    resource: This,
) -> Vec<&'static windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let mut twins = Vec::new();
    if resource.is_null() {
        return twins;
    }
    if let Some(twin) = crate::resource::twin_resource(resource) {
        twins.push(twin);
    }
    if let Some(plane) = crate::resource::twin_plane_resource(resource) {
        twins.push(plane);
    }
    twins
}

/// The barriers on host resources `b` makes, pushed to `out`: none if it
/// names a resource the host GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barriers(list: &crate::host::HostList, b: &Barrier, out: &mut HostBarriers) {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            if let Some((texture, before)) = list.transition(b.first, wanted) {
                out.push(Barrier {
                    kind: 0,
                    flags: 0,
                    first: texture.as_raw().cast_const().cast(),
                    second: 0xffff_ffff | (u64::from(before) << 32),
                    last: u64::from(crate::host::legal_state(texture, wanted)),
                });
            }
        }
        1 => {
            let first = if b.first.is_null() {
                Some(b.first)
            } else {
                host(b.first)
            };
            let second = if b.second == 0 {
                Some(0)
            } else {
                host(b.second as This).map(|h| h as u64)
            };
            if let (Some(first), Some(second)) = (first, second) {
                out.push(Barrier { first, second, ..*b });
            }
        }
        2 => twin_barriers(b, out),
        _ => {}
    }
}

/// The barriers a UAV barrier `b` records: on the twins of the resource its
/// shaders write, or on `b` itself for one that names every resource.
#[cfg(windows)]
fn twin_barriers(b: &Barrier, out: &mut HostBarriers) {
    use windows::core::Interface;
    if b.first.is_null() {
        out.push(*b);
        return;
    }
    // A depth texture's unordered access is a twin's (the host gives the
    // depth texture none): the barrier is on the texture shaders write, both
    // of a depth-stencil texture's planes.
    let twins = uav_barrier_twins(b.first);
    if twins.is_empty() {
        if let Some(first) = crate::resource::host_resource(b.first) {
            out.push(Barrier {
                first: first.as_raw().cast_const().cast(),
                ..*b
            });
        }
        return;
    }
    for twin in twins {
        out.push(Barrier {
            first: twin.as_raw().cast_const().cast(),
            ..*b
        });
    }
}

/// The host textures a UAV barrier on `resource` is recorded on, as their
/// addresses: the mapping `barrier` uses, for tests.
#[cfg(all(test, windows))]
pub(crate) fn uav_barrier_targets(resource: This) -> Vec<usize> {
    let b = Barrier {
        kind: 2,
        flags: 0,
        first: resource,
        second: 0,
        last: 0,
    };
    let mut out = HostBarriers::new(2);
    twin_barriers(&b, &mut out);
    out.as_slice().iter().map(|b| b.first as usize).collect()
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Stack-backed barrier buffer for the common `<= 16` barrier batch, falling back to `Vec` when larger.
enum HostBarriers {
    Stack {
        items: [std::mem::MaybeUninit<Barrier>; 17],
        len: usize,
    },
    Heap(Vec<Barrier>),
}

impl HostBarriers {
    fn new(max_len: usize) -> Self {
        if max_len <= 16 {
            Self::Stack {
                items: [const { std::mem::MaybeUninit::uninit() }; 17],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(max_len + 1))
        }
    }

    fn as_slice(&self) -> &[Barrier] {
        match self {
            Self::Stack { items, len } => {
                // SAFETY: `0..*len` are initialized `Barrier` values.
                unsafe { std::slice::from_raw_parts(items.as_ptr().cast::<Barrier>(), *len) }
            }
            Self::Heap(v) => v,
        }
    }

    fn push(&mut self, barrier: Barrier) {
        match self {
            Self::Stack { items, len } if *len < items.len() => {
                items[*len].write(barrier);
                *len += 1;
            }
            Self::Stack { .. } => {
                let mut v = Vec::with_capacity(32);
                v.extend_from_slice(self.as_slice());
                v.push(barrier);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(barrier),
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&Barrier) -> bool) {
        match self {
            Self::Stack { items, len } => {
                // SAFETY: `0..*len` are initialized `Barrier` values (`Barrier` is `Copy`).
                let slice = unsafe { std::slice::from_raw_parts_mut(items.as_mut_ptr().cast::<Barrier>(), *len) };
                let mut write = 0;
                for read in 0..slice.len() {
                    if keep(&slice[read]) {
                        slice[write] = slice[read];
                        write += 1;
                    }
                }
                *len = write;
            }
            Self::Heap(v) => v.retain(|b| keep(b)),
        }
    }
}

/// Emits targeted UAV barriers using a stack array for small batches (`<= 16`).
#[cfg(windows)]
fn emit_targeted_uav_barriers(
    list: &crate::host::HostList,
    texs: &[windows::Win32::Graphics::Direct3D12::ID3D12Resource],
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
    if texs.len() <= 16 {
        let mut buf = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; 16];
        for (slot, tex) in buf.iter_mut().zip(texs) {
            slot.write(crate::host::uav_barrier_for(tex));
        }
        // SAFETY: `texs.len()` entries were initialized above with borrowed pointers (no Drop ownership).
        let uavs = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), texs.len()) };
        // SAFETY: an open list and live host textures.
        unsafe { list.list.barriers(uavs) };
    } else {
        let uavs: Vec<_> = texs.iter().map(crate::host::uav_barrier_for).collect();
        // SAFETY: an open list and live host textures.
        unsafe { list.list.barriers(&uavs) };
    }
}

/// (`VICTORY_WAIT_SHARE`, default on unless `0`) Deduplicates consecutive global
/// waits on the same host list during thin-stream translation when only binds or
/// waits ran in between.
#[cfg(windows)]
pub(super) fn wait_share() -> bool {
    crate::toggled!("VICTORY_WAIT_SHARE")
}

#[cfg(windows)]
std::thread_local! {
    /// (`VICTORY_WAIT_SHARE`) Host list pointer of the last global wait during
    /// `thin::translate` (`Some(0)` = active, no unshared global wait yet).
    pub(super) static QUIET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(windows)]
fn wait_shared(list: &crate::host::HostList) -> bool {
    if !wait_share() {
        return false;
    }
    let at = std::ptr::from_ref(list) as usize;
    QUIET.with(|q| q.replace(Some(at)) == Some(at))
}

#[cfg(windows)]
fn wait_needed(this: This) -> bool {
    let mut out = true;
    with_state(this, |list, state| out = state.wait_needed(list));
    out
}

#[cfg(windows)]
fn wrote_since_wait(this: This) -> bool {
    let mut out = true;
    with_state(this, |list, state| out = state.wrote_since_wait(list));
    out
}

#[cfg(windows)]
fn mark_waited(this: This) {
    with_state(this, |_, state| state.mark_waited());
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host = HostBarriers::new(barriers.len());
        for b in barriers {
            host_barriers(list, b, &mut host);
        }
        let native = native_elide();
        let legacy_buf_sync = |b: &Barrier| {
            b.kind != 1
                && !b.first.is_null()
                && crate::resource::buffer_bytes(b.first).is_some()
                && (!native
                    || b.kind == 2
                    || (b.kind == 0
                        && (b.flags & 1) == 0
                        && {
                            let before = (b.second >> 32) as u32;
                            before == 0 || (before & (0x8 | 0x10 | 0x100 | 0x400 | 0x40_0000)) != 0
                        }))
        };
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for earlier shader writes when it leaves
        // a write-capable state (or all non-aliasing barriers when title elision is off).
        if !host.as_slice().iter().any(|h| h.kind == 2 && h.first.is_null())
            && barriers.iter().any(&legacy_buf_sync)
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            if !wrote_since_wait(this) && crate::draw::quiet_waits() {
                count_barrier_elided(1);
            } else if collect_buffer_barriers_active() {
                let mut items = [ThinBufferBarrier::default(); MAX_THIN_BUF_BARRIERS];
                let mut n = 0usize;
                let mut overflow = false;
                for b in barriers.iter().filter(|b| legacy_buf_sync(b)) {
                    if b.kind == 0 && (b.flags & 1) != 0 {
                        continue;
                    }
                    if n >= items.len() {
                        overflow = true;
                        break;
                    }
                    items[n] = legacy_buffer_to_thin(b);
                    n += 1;
                }
                if overflow {
                    count_buf_barrier_fallback_global(1, BufFbReason::Cap);
                    if !host.as_slice().is_empty() || !wait_shared(list) {
                        host.push(UAV_BARRIER);
                    } else {
                        count_barrier_elided(1);
                    }
                    mark_waited(this);
                } else if n > 0
                    && !try_handle_buffer_barriers(
                        list,
                        &items[..n],
                        crate::host::narrow::WaitKind::GraphicsAll,
                    )
                {
                    if !host.as_slice().is_empty() || !wait_shared(list) {
                        host.push(UAV_BARRIER);
                    } else {
                        count_barrier_elided(1);
                    }
                    mark_waited(this);
                }
            } else {
                if !host.as_slice().is_empty() || !wait_shared(list) {
                    host.push(UAV_BARRIER);
                } else {
                    count_barrier_elided(1);
                }
                mark_waited(this);
            }
        }
        let has_global = host.as_slice().iter().any(|h| h.kind == 2 && h.first.is_null());
        if native {
            if has_global {
                if (!wrote_since_wait(this) && crate::draw::quiet_waits()) || !list.take_uav_dirty() {
                    host.retain(|h| !(h.kind == 2 && h.first.is_null()));
                    count_barrier_elided(1);
                } else {
                    host.retain(|h| h.kind != 2);
                    mark_waited(this);
                    if crate::host::narrow::on() {
                        list.list.title_wait();
                    } else {
                        host.push(UAV_BARRIER);
                        count_barrier_emitted(1);
                    }
                }
            } else {
                let targeted = host.as_slice().iter().filter(|h| h.kind == 2 && !h.first.is_null()).count() as u64;
                if targeted > 0 {
                    if !list.is_uav_dirty() {
                        host.retain(|h| !(h.kind == 2 && !h.first.is_null()));
                        count_barrier_elided(1);
                    } else if defer_texture_uav_barriers_active()
                        && !crate::host::hazard::p8_tex_targeted()
                        && !barriers.iter().any(|b| {
                            b.kind == 2
                                && !b.first.is_null()
                                && crate::resource::is_castable_e5_resource(b.first)
                        })
                    {
                        let mut named = crate::host::hazard::ResourceSet::empty();
                        for h in host.as_slice() {
                            if h.kind == 2 && !h.first.is_null() {
                                named.insert_tex(h.first as usize);
                            }
                        }
                        if !named.any_opaque() {
                            host.retain(|h| !(h.kind == 2 && !h.first.is_null()));
                            count_tex_barrier_latched(targeted);
                            list.list.title_wait_buffers(
                                crate::host::narrow::WaitKind::GraphicsUav,
                                &named,
                                &named,
                            );
                        } else {
                            count_barrier_targeted(targeted);
                        }
                    } else {
                        count_barrier_targeted(targeted);
                    }
                }
            }
        } else if has_global {
            list.clear_uav_dirty();
            if crate::host::narrow::on() {
                host.retain(|h| h.kind != 2);
                list.list.title_wait();
            }
        }
        let host = host.as_slice();
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.barriers(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        if before != state {
            let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&[barrier]) };
            if state != 0x8 {
                use windows::core::Interface;
                list.list.on_texture_transitioned(texture.as_raw() as usize);
            }
        }
    }
    if state & WRITE_STATES != 0 {
        list.note_alias_source_write(resource);
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if list.place_copy(to as usize, from as usize, len) {
        with_state(this, |_, state| state.copied());
    } else {
        with_state(this, |_, state| state.wrote());
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Brings a copy source texture up to date: from a GPU-written alias of
/// the same memory when its host texture is separate ([`crate::resource::alias_of`]),
/// else from title memory if it is title-written.
#[cfg(windows)]
fn sync_copy_source(
    list: &crate::host::HostList,
    src: This,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    let aliased = crate::resource::alias_of(src)
        .is_some_and(|source| crate::texture::alias(list, src, source));
    if !aliased && crate::texture::title_written(texture) {
        crate::texture::upload(list, src, texture);
    }
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself (or a placed view over a texture
            // the host writes) is brought up to date first (upstream PR #671, #3170).
            sync_copy_source(list, src, from);
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.raw().CopyResource(to, from) };
            with_state(this, |_, state| state.wrote());
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if made.is_ok() {
                with_state(this, |_, state| state.wrote());
            }
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            sync_copy_source(list, src.resource, texture);
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.raw().CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        with_state(this, |_, state| state.wrote());
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind != 0 {
        return Err("not a texture subresource into a placed footprint");
    }
    // Empty source box copies nothing, as the native API does.
    if let Some(&[left, top, front, right, bottom, back]) = unsafe { source_box.as_ref() }
        && (left == right || top == bottom || front == back)
    {
        return Ok(());
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, _, _]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // A subresource index occupies only the low 32 bits of the native union.
    let index = src.footprint.offset as u32;
    let mut source_footprint = windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    // SAFETY: a live texture and one output for the selected native
    // subresource (including the selected depth/stencil plane).
    unsafe {
        host.device.GetCopyableFootprints(&texture.GetDesc(), index, 1, 0, Some(&mut source_footprint), None, None, None);
    }
    // SAFETY: the title supplies a whole box or null, as for the native call.
    let source_box_ptr = source_box;
    let source_box = unsafe { source_box_ptr.as_ref().copied() };
    let source_shape = source_footprint.Footprint;
    let region = dst
        .footprint
        .readback_region(
            source_shape.Format.0 as u32,
            [source_shape.Width, source_shape.Height, source_shape.Depth],
            source_box,
            [x, y, z],
            row.max(1).next_multiple_of(256),
            size,
        )
        .ok_or("a read-back region outside its footprints")?;
    let destination = dst
        .footprint
        .offset
        .checked_add(region.destination_offset)
        .ok_or("a destination outside its buffer")?;
    let data = buffer_range(dst.resource, destination, region.destination_span()).ok_or("a destination outside its buffer")?;
    let lease = host.texture_readback_buffer(size).ok_or("no read-back buffer")?;
    let buffer = lease.resource().clone();
    // As a texture source of any copy: what shaders wrote to a depth twin,
    // an aliased target, or title memory first, then the state.
    list.twin_use(src.resource, false, false);
    sync_copy_source(list, src.resource, texture);
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = source_box.map(|_| source_box_ptr.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {} slices of {} rows of {} bytes",
            src.resource,
            src.footprint.offset as u32,
            dst.resource,
            dst.footprint.offset,
            region.slices,
            region.rows,
            region.row_bytes
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), x, y, z, (&raw const from).cast(), host_box)
    };
    list.defer_pooled_read_back(lease, data, region);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOLVE_MODE_AVERAGE;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .raw()
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Some(list1) = list.list.raw_list1() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
        with_state(this, |_, state| state.wrote());
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        list.note_alias_source_write(record.resource);
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.barriers(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.raw().ClearRenderTargetView(rtv, color, rects);
        }
        with_state(this, |_, state| state.wrote());
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .raw()
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
        with_state(this, |_, state| state.wrote());
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
    #[cfg(windows)]
    if count > 0 {
        with_state(this, |_, state| state.wrote());
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            if !wait_needed(this) || wait_shared(list) {
                list.clear_uav_dirty();
                count_barrier_elided(1);
                return;
            }
            if native_elide() {
                if !list.take_uav_dirty() {
                    count_barrier_elided(1);
                    return;
                }
                count_barrier_emitted(1);
            } else {
                list.clear_uav_dirty();
            }
            list.list.full_wait(false);
            // SAFETY: the same layout; no resource named.
            let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
            // SAFETY: an open list.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        tracing::warn!(size, alignment, "upload memory asked of a size too large: none given");
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        tracing::warn!(size, alignment, "upload memory asked with no list or an alignment that is no power of two: none given");
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        let n = count as usize;
        // Stack fast-path avoiding per-OMSetRenderTargets heap allocation
        // (provenance: aleksesipenko/VIctory-RTX 5279cf082, GPL-3.0).
        if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            if n <= 8 {
                let mut buf = [0u64; 8];
                for (i, slot) in buf[..n].iter_mut().enumerate() {
                    *slot = first + 128 * (i as u64);
                }
                with_state(this, |list, s| s.set_targets(list, &buf[..n], depth));
            } else {
                let vec: Vec<u64> = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                with_state(this, |list, s| s.set_targets(list, &vec, depth));
            }
        } else {
            let slice = items(handles, count);
            with_state(this, |list, s| s.set_targets(list, slice, depth));
        }
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    // provenance: Biskwit/VIctory-reloaded ba4528a6d, Biskwit, GPL-3.0-or-later
    /// A wait for the 64-bit value at `address` (memory of ours) to reach
    /// `value` (`crate::queue`'s page mappings made aside).
    #[cfg(windows)]
    pub(crate) fn at_least(address: u64, value: u64) -> ValueWait {
        ValueWait { address, comparison: 7, reference: value, wide: true }
    }

    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        #[cfg(windows)]
        if self.address == crate::queue::maps_done_at() {
            return self.holds_for(crate::queue::maps_done());
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

#[cfg(windows)]
static ELIDED_LIST_CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
pub(crate) fn take_elided_list_cuts() -> u64 {
    ELIDED_LIST_CUTS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) const fn test_value_wait(address: u64, comparison: u32, reference: u64, wide: bool) -> ValueWait {
    ValueWait {
        address,
        comparison,
        reference,
        wide,
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, unless a prior bottom-of-pipe write in this same
    // open part already satisfies `wait` with no intervening GPU write there.
    #[cfg(windows)]
    if crate::queue::cuts() {
        if !this.is_null() && crate::queue::late_fence_join_active() {
            // SAFETY: one of our lists, recorded by one thread at a time.
            let list_obj = unsafe { &*this.cast::<List>() };
            let (at, bytes) = wait.place();
            let met_by_pending = if at != 0 {
                let pending = list_obj.pending_writes.lock().unwrap_or_else(|e| e.into_inner());
                pending
                    .iter()
                    .rev()
                    .find(|&&(w_at, w_bytes, _)| w_at < at + bytes && at < w_at + w_bytes)
                    .is_some_and(|&(w_at, w_bytes, what)| {
                        matches!(what, Written::Value(v) if w_at == at && w_bytes >= bytes && wait.holds_for(v))
                    })
            } else {
                false
            };
            if met_by_pending
                && let Some(host) = list_obj.host.as_ref()
                && !host.has_gpu_write_at(at, bytes)
            {
                with_state(this, |_, state| state.synced());
                host.clear_uav_dirty();
                if crate::host::narrow::supported() == Some(true)
                    && let Some(list7) = host.list.list7()
                {
                    use windows::Win32::Graphics::Direct3D12::{
                        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
                        D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_TYPE_GLOBAL, D3D12_GLOBAL_BARRIER,
                    };
                    host.list.full_wait(true);
                    let global = [D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_ALL,
                        SyncAfter: D3D12_BARRIER_SYNC_ALL,
                        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                    }];
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pGlobalBarriers: global.as_ptr(),
                        },
                    };
                    // SAFETY: open command list; `global` lives across `Barrier`.
                    unsafe { list7.Barrier(&[group]) };
                } else {
                    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                    host.list.full_wait(false);
                    // SAFETY: same layout; null UAV barrier.
                    let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                    // SAFETY: open command list.
                    unsafe { host.list.raw().ResourceBarrier(&[barrier]) };
                }
                ELIDED_LIST_CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
        if !this.is_null() {
            // SAFETY: one of our lists, recorded by one thread at a time.
            let list_obj = unsafe { &*this.cast::<List>() };
            list_obj.pending_writes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// Whether an experiment on barriers is on (`VICTORY_BARRIER_TEST`): bit 0
/// for `groups` (the title's barrier groups record no wait for earlier
/// shader writes), bit 1 for `indirect`, both bits for `both`.
#[cfg(windows)]
pub(crate) fn barrier_test() -> u8 {
    static TEST: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *TEST.get_or_init(|| {
        let raw = std::env::var("VICTORY_BARRIER_TEST").unwrap_or_default();
        let mode = match raw.trim() {
            "groups" => 1,
            "indirect" => 2,
            "both" => 3,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(mode = raw.trim(), "VICTORY_BARRIER_TEST active");
        }
        mode
    })
}

/// Native barrier mode from `VICTORY_NATIVE_BARRIERS`:
/// `0` = legacy global barriers (`"0"`),
/// `1` = full native barriers + title elision (`"1"`),
/// `2` = targeted host barriers only, never elide title `barrier`/`barrier_groups`/`sync` (default / `"targeted"`).
#[cfg(windows)]
fn native_barrier_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_NATIVE_BARRIERS").unwrap_or_default();
        let mode = match raw.trim() {
            "0" => 0,
            "1" => 1,
            _ => 2,
        };
        tracing::info!(
            mode = raw.trim(),
            on = mode != 0,
            elide = mode == 1,
            "VICTORY_NATIVE_BARRIERS"
        );
        mode
    })
}

/// Whether targeted native barriers are enabled (`VICTORY_NATIVE_BARRIERS != "0"`).
#[cfg(windows)]
pub(crate) fn native_barriers() -> bool {
    native_barrier_mode() != 0
}

/// Whether title `barrier` / `barrier_groups` / `sync` elision is enabled
/// (`VICTORY_NATIVE_BARRIERS == "1"`).
#[cfg(windows)]
pub(crate) fn native_elide() -> bool {
    native_barrier_mode() == 1
}

/// Whether targeted enhanced `D3D12_BUFFER_BARRIER`s are enabled
/// (`VICTORY_AB` override first, else default on unless `VICTORY_TARGETED_BUFFER_BARRIERS == "0"`).
#[cfg(windows)]
pub(crate) fn targeted_buffer_barriers() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_TARGETED_BUFFER_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_TARGETED_BUFFER_BARRIERS").is_none_or(|v| v != "0")
    })
}

#[cfg(windows)]
fn targeted_buffer_barriers_active() -> bool {
    targeted_buffer_barriers() && native_barriers() && crate::host::narrow::supported() == Some(true)
}

#[cfg(windows)]
pub(super) const MAX_THIN_BUF_BARRIERS: usize = 32;

#[cfg(windows)]
fn named_buffer_hazard_active() -> bool {
    native_barriers()
        && crate::host::narrow::kept()
        && crate::host::hazard::defer_dispatch_barriers_active()
}

#[cfg(windows)]
pub(crate) fn defer_texture_uav_barriers() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_DEFER_TEXTURE_UAV_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DEFER_TEXTURE_UAV_BARRIERS").is_none_or(|v| v != "0")
    })
}

#[cfg(windows)]
fn defer_texture_uav_barriers_active() -> bool {
    defer_texture_uav_barriers() && named_buffer_hazard_active()
}

#[cfg(windows)]
fn collect_buffer_barriers_active() -> bool {
    targeted_buffer_barriers_active() || named_buffer_hazard_active()
}

#[cfg(windows)]
static BARRIERS_EMITTED_GLOBAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BARRIERS_ELIDED_GLOBAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BARRIERS_TARGETED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static TEX_BARRIERS_LATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BARRIER_GROUPS_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_BARRIERS_TARGETED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_BARRIERS_EMPTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_BARRIERS_FALLBACK_GLOBAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_FB_CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_FB_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_FB_OVL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static BUF_FB_L7: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
fn maybe_log_native_barriers() {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_LOG_MS: AtomicU64 = AtomicU64::new(15_000);
    let elapsed_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let next = NEXT_LOG_MS.load(Ordering::Relaxed);
    if elapsed_ms < next {
        return;
    }
    if NEXT_LOG_MS
        .compare_exchange(
            next,
            elapsed_ms.saturating_add(15_000),
            Ordering::Relaxed,
            Ordering::Relaxed,
        )
        .is_err()
    {
        return;
    }
    tracing::info!(
        emitted_global = BARRIERS_EMITTED_GLOBAL.load(Ordering::Relaxed),
        elided_global = BARRIERS_ELIDED_GLOBAL.load(Ordering::Relaxed),
        targeted = BARRIERS_TARGETED.load(Ordering::Relaxed),
        tex_latched = TEX_BARRIERS_LATCHED.load(Ordering::Relaxed),
        group_skipped = BARRIER_GROUPS_SKIPPED.load(Ordering::Relaxed),
        buf_targeted = BUF_BARRIERS_TARGETED.load(Ordering::Relaxed),
        buf_empty = BUF_BARRIERS_EMPTY.load(Ordering::Relaxed),
        buf_fallback_global = BUF_BARRIERS_FALLBACK_GLOBAL.load(Ordering::Relaxed),
        fb_cap = BUF_FB_CAP.load(Ordering::Relaxed),
        fb_bytes = BUF_FB_BYTES.load(Ordering::Relaxed),
        fb_ovl = BUF_FB_OVL.load(Ordering::Relaxed),
        fb_l7 = BUF_FB_L7.load(Ordering::Relaxed),
        "native barriers"
    );
}

#[cfg(windows)]
fn count_tex_barrier_latched(n: u64) {
    TEX_BARRIERS_LATCHED.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
pub(crate) fn count_barrier_emitted(n: u64) {
    BARRIERS_EMITTED_GLOBAL.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
pub(crate) fn count_barrier_elided(n: u64) {
    BARRIERS_ELIDED_GLOBAL.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
pub(crate) fn count_barrier_targeted(n: u64) {
    BARRIERS_TARGETED.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
pub(crate) fn count_barrier_group_skipped(n: u64) {
    BARRIER_GROUPS_SKIPPED.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
fn count_buf_barrier_targeted(n: u64) {
    BUF_BARRIERS_TARGETED.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    count_barrier_targeted(n);
}

#[cfg(windows)]
fn count_buf_barrier_empty(n: u64) {
    BUF_BARRIERS_EMPTY.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    maybe_log_native_barriers();
}

#[cfg(windows)]
#[derive(Clone, Copy)]
enum BufFbReason {
    Cap,
    Bytes,
    Overlap,
    NoList7,
}

#[cfg(windows)]
fn count_buf_barrier_fallback_global(n: u64, reason: BufFbReason) {
    BUF_BARRIERS_FALLBACK_GLOBAL.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    match reason {
        BufFbReason::Cap => BUF_FB_CAP.fetch_add(n, std::sync::atomic::Ordering::Relaxed),
        BufFbReason::Bytes => BUF_FB_BYTES.fetch_add(n, std::sync::atomic::Ordering::Relaxed),
        BufFbReason::Overlap => BUF_FB_OVL.fetch_add(n, std::sync::atomic::Ordering::Relaxed),
        BufFbReason::NoList7 => BUF_FB_L7.fetch_add(n, std::sync::atomic::Ordering::Relaxed),
    };
    maybe_log_native_barriers();
}

#[cfg(windows)]
mod enhanced_barrier {
    use super::{ThinBufferBarrier, This};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
        D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
        D3D12_BARRIER_ACCESS_INDEX_BUFFER, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_STREAM_OUTPUT,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
        D3D12_BARRIER_GROUP, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_DRAW,
        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_INDEX_INPUT,
        D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
        D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_SYNC_VERTEX_SHADING,
        D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
        D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12Resource,
    };
    use windows::core::Interface;

    const SYNC_NONE: u32 = D3D12_BARRIER_SYNC_NONE.0 as u32;
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const SYNC_DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const SYNC_INDEX_INPUT: u32 = D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32;
    const SYNC_VERTEX_SHADING: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const SYNC_PIXEL_SHADING: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const SYNC_COMPUTE_SHADING: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const SYNC_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const SYNC_EXECUTE_INDIRECT: u32 = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    const SYNC_ALL_SHADING: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const SYNC_NON_PIXEL_SHADING: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const SYNC_CLEAR_UAV: u32 = D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32;

    const ACCESS_COMMON: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
    const ACCESS_VERTEX_BUFFER: u32 = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32;
    const ACCESS_CONSTANT_BUFFER: u32 = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32;
    const ACCESS_INDEX_BUFFER: u32 = D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32;
    pub(super) const ACCESS_UNORDERED_ACCESS: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const ACCESS_SHADER_RESOURCE: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const ACCESS_STREAM_OUTPUT: u32 = D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32;
    const ACCESS_INDIRECT_ARGUMENT: u32 = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    const ACCESS_COPY_DEST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const ACCESS_COPY_SOURCE: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    const ACCESS_RT_AS_WRITE: u32 =
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const BUF_WRITE_ACCESS: u32 =
        ACCESS_UNORDERED_ACCESS | ACCESS_STREAM_OUTPUT | ACCESS_COPY_DEST | ACCESS_RT_AS_WRITE;

    const VALID_BUF_SYNC: u32 = SYNC_ALL
        | SYNC_DRAW
        | SYNC_INDEX_INPUT
        | SYNC_VERTEX_SHADING
        | SYNC_PIXEL_SHADING
        | SYNC_COMPUTE_SHADING
        | SYNC_COPY
        | SYNC_EXECUTE_INDIRECT
        | SYNC_ALL_SHADING
        | SYNC_NON_PIXEL_SHADING
        | SYNC_CLEAR_UAV;

    const VALID_BUF_ACCESS: u32 = ACCESS_VERTEX_BUFFER
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_INDEX_BUFFER
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_STREAM_OUTPUT
        | ACCESS_INDIRECT_ARGUMENT
        | ACCESS_COPY_DEST
        | ACCESS_COPY_SOURCE;

    const TYPE_GLOBAL: u32 = D3D12_BARRIER_TYPE_GLOBAL.0 as u32;
    const TYPE_TEXTURE: u32 = D3D12_BARRIER_TYPE_TEXTURE.0 as u32;
    const TYPE_BUFFER: u32 = D3D12_BARRIER_TYPE_BUFFER.0 as u32;

    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct EnhancedBarrierGroup {
        pub(super) kind: u32,
        pub(super) num_barriers: u32,
        pub(super) barriers: *const u8,
    }

    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct GlobalBarrier {
        pub(super) sync_before: u32,
        pub(super) sync_after: u32,
        pub(super) access_before: u32,
        pub(super) access_after: u32,
    }

    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct BufferBarrier {
        pub(super) sync_before: u32,
        pub(super) sync_after: u32,
        pub(super) access_before: u32,
        pub(super) access_after: u32,
        pub(super) resource: This,
        pub(super) offset: u64,
        pub(super) size: u64,
    }

    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct TextureBarrier {
        pub(super) sync_before: u32,
        pub(super) sync_after: u32,
        pub(super) access_before: u32,
        pub(super) access_after: u32,
        pub(super) layout_before: u32,
        pub(super) layout_after: u32,
        pub(super) resource: This,
        pub(super) subresources: [u32; 6],
        pub(super) flags: u32,
    }

    const _: () = {
        assert!(size_of::<EnhancedBarrierGroup>() == size_of::<D3D12_BARRIER_GROUP>());
        assert!(size_of::<GlobalBarrier>() == size_of::<D3D12_GLOBAL_BARRIER>());
        assert!(size_of::<BufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());
        assert!(size_of::<TextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
    };

    pub(super) enum GroupSync {
        None,
        Global,
        Textures(Vec<ID3D12Resource>),
        Targeted {
            textures: Vec<ID3D12Resource>,
            buf_len: u8,
            buffers: [ThinBufferBarrier; super::MAX_THIN_BUF_BARRIERS],
        },
    }

    fn is_buf_access_compatible(sync: u32, access: u32) -> bool {
        if access == ACCESS_COMMON || (sync & SYNC_ALL) != 0 {
            return true;
        }
        const VS_COMPAT: u32 = SYNC_DRAW | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_VERTEX_SHADING;
        const SHADER_COMPAT: u32 = VS_COMPAT | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING;
        if (access & (ACCESS_VERTEX_BUFFER | ACCESS_STREAM_OUTPUT)) != 0 && (sync & VS_COMPAT) == 0 {
            return false;
        }
        if (access & ACCESS_INDEX_BUFFER) != 0 && (sync & (SYNC_DRAW | SYNC_INDEX_INPUT)) == 0 {
            return false;
        }
        if (access & (ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE)) != 0
            && (sync & SHADER_COMPAT) == 0
        {
            return false;
        }
        if (access & ACCESS_UNORDERED_ACCESS) != 0
            && (sync & (SHADER_COMPAT | SYNC_CLEAR_UAV)) == 0
        {
            return false;
        }
        if (access & ACCESS_INDIRECT_ARGUMENT) != 0 && (sync & SYNC_EXECUTE_INDIRECT) == 0 {
            return false;
        }
        if (access & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE)) != 0 && (sync & SYNC_COPY) == 0 {
            return false;
        }
        true
    }

    /// Maps console `(sync, access)` masks to valid PC `D3D12_BARRIER_SYNC` and
    /// `D3D12_BARRIER_ACCESS` values for `D3D12_BUFFER_BARRIER`, enforcing
    /// `D3D12_BARRIER_ACCESS_NO_ACCESS` rules (`NO_ACCESS` <-> `SYNC_NONE`, never
    /// combined with other access bits) and falling back to `SYNC_ALL` /
    /// `ACCESS_COMMON` on unrecognized bits.
    pub(super) fn map_buffer_sync_access(
        raw_sync: u32,
        raw_access: u32,
    ) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
        if (raw_access & ACCESS_NO_ACCESS) != 0 {
            if raw_access == ACCESS_NO_ACCESS || raw_sync == SYNC_NONE {
                return (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS);
            }
            return (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
        }
        if raw_sync == SYNC_NONE {
            return (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS);
        }
        let mut sync = if (raw_sync & !VALID_BUF_SYNC) != 0 {
            SYNC_ALL
        } else {
            raw_sync
        };
        let mut access = if raw_access == ACCESS_COMMON || (raw_access & !VALID_BUF_ACCESS) != 0 {
            ACCESS_COMMON
        } else {
            raw_access
        };
        // Indirect clamp compute shaders read indirect buffers as SRVs in compute shading
        // (and mesh amplification shaders in pre-rasterization when `VICTORY_MESH_AMPLIFY` is on).
        let amp_sync = if crate::pipeline::host::amplify() {
            SYNC_VERTEX_SHADING
        } else {
            0
        };
        if (sync & SYNC_EXECUTE_INDIRECT) != 0 && (sync & SYNC_ALL) == 0 {
            sync |= SYNC_COMPUTE_SHADING | amp_sync;
        }
        if access != ACCESS_COMMON && (access & ACCESS_INDIRECT_ARGUMENT) != 0 {
            access |= ACCESS_SHADER_RESOURCE;
            if (sync & SYNC_ALL) == 0 {
                sync |= SYNC_COMPUTE_SHADING | amp_sync;
            }
        }
        if !is_buf_access_compatible(sync, access) {
            sync = SYNC_ALL;
        }
        (D3D12_BARRIER_SYNC(sync as i32), D3D12_BARRIER_ACCESS(access as i32))
    }

    /// Maps `(sync_before, access_before)` and, when `!drawn` (no graphics draw
    /// has run since the last wait — only compute shaders ran), narrows
    /// `D3D12_BARRIER_SYNC_ALL_SHADING` / `NON_PIXEL_SHADING` in `SyncBefore`
    /// to `D3D12_BARRIER_SYNC_COMPUTE_SHADING` when compatible with `AccessBefore`.
    pub(super) fn map_buffer_sync_before(
        raw_sync: u32,
        raw_access: u32,
        drawn: bool,
    ) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
        let (mut sync, access) = map_buffer_sync_access(raw_sync, raw_access);
        const GRAPHICS_SHADING_WIDE: u32 = SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
        if !drawn && (sync.0 as u32 & GRAPHICS_SHADING_WIDE) != 0 {
            let narrowed = (sync.0 as u32 & !GRAPHICS_SHADING_WIDE) | SYNC_COMPUTE_SHADING;
            if is_buf_access_compatible(narrowed, access.0 as u32) {
                sync = D3D12_BARRIER_SYNC(narrowed as i32);
            }
        }
        (sync, access)
    }

    pub(super) fn merge_sync_access(
        (s1, a1): (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
        (s2, a2): (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    ) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
        if a1 == D3D12_BARRIER_ACCESS_NO_ACCESS {
            return (s2, a2);
        }
        if a2 == D3D12_BARRIER_ACCESS_NO_ACCESS {
            return (s1, a1);
        }
        let sync = s1 | s2;
        let access = if a1 == D3D12_BARRIER_ACCESS_COMMON || a2 == D3D12_BARRIER_ACCESS_COMMON {
            D3D12_BARRIER_ACCESS_COMMON
        } else {
            a1 | a2
        };
        (sync, access)
    }

    pub(super) fn legacy_state_to_enhanced(state: u32) -> (u32, u32) {
        if state == 0 {
            return (SYNC_ALL, ACCESS_COMMON);
        }
        const KNOWN_STATES: u32 = 0x1 | 0x2 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800;
        if (state & !KNOWN_STATES) != 0 {
            return (SYNC_ALL, ACCESS_COMMON);
        }
        let mut sync = 0u32;
        let mut access = 0u32;
        if (state & 0x1) != 0 {
            sync |= SYNC_ALL_SHADING | SYNC_VERTEX_SHADING;
            access |= ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER;
        }
        if (state & 0x2) != 0 {
            sync |= SYNC_INDEX_INPUT;
            access |= ACCESS_INDEX_BUFFER;
        }
        if (state & 0x8) != 0 {
            sync |= SYNC_ALL_SHADING;
            access |= ACCESS_UNORDERED_ACCESS;
        }
        if (state & 0x40) != 0 {
            sync |= SYNC_NON_PIXEL_SHADING;
            access |= ACCESS_SHADER_RESOURCE;
        }
        if (state & 0x80) != 0 {
            sync |= SYNC_PIXEL_SHADING;
            access |= ACCESS_SHADER_RESOURCE;
        }
        if (state & 0x100) != 0 {
            sync |= SYNC_VERTEX_SHADING;
            access |= ACCESS_STREAM_OUTPUT;
        }
        if (state & 0x200) != 0 {
            let amp_sync = if crate::pipeline::host::amplify() {
                SYNC_VERTEX_SHADING
            } else {
                0
            };
            sync |= SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING | amp_sync;
            access |= ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE;
        }
        if (state & 0x400) != 0 {
            sync |= SYNC_COPY;
            access |= ACCESS_COPY_DEST;
        }
        if (state & 0x800) != 0 {
            sync |= SYNC_COPY;
            access |= ACCESS_COPY_SOURCE;
        }
        (sync, access)
    }

    fn syncs(sync_before: u32, access_before: u32) -> bool {
        sync_before != SYNC_NONE && access_before != ACCESS_NO_ACCESS
    }

    fn record_shape(kind: u32, sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) {
        if cfg!(test) {
            return;
        }
        static SEEN: std::sync::Mutex<Vec<(u32, u32, u32, u32, u32)>> = std::sync::Mutex::new(Vec::new());
        let shape = (kind, sync_before, sync_after, access_before, access_after);
        let Ok(mut seen) = SEEN.try_lock() else {
            return;
        };
        if seen.len() < 32 && !seen.contains(&shape) {
            seen.push(shape);
            tracing::info!(
                kind,
                sync_before = format_args!("{sync_before:#x}"),
                sync_after = format_args!("{sync_after:#x}"),
                access_before = format_args!("{access_before:#x}"),
                access_after = format_args!("{access_after:#x}"),
                "enhanced barrier shape"
            );
        }
    }

    fn global_needs_uav(b: &GlobalBarrier) -> bool {
        syncs(b.sync_before, b.access_before)
    }

    fn buffer_needs_uav(b: &BufferBarrier) -> bool {
        if !syncs(b.sync_before, b.access_before) {
            return false;
        }
        if crate::host::hazard::p8_sync_copy_elide() {
            const COPY_ONLY: u32 = ACCESS_COPY_DEST | ACCESS_COPY_SOURCE;
            let before_copy_only = b.sync_before == SYNC_COPY
                && b.access_before != ACCESS_COMMON
                && (b.access_before & !COPY_ONLY) == 0;
            let after_copy_only = b.sync_after == SYNC_COPY
                && b.access_after != ACCESS_COMMON
                && (b.access_after & !COPY_ONLY) == 0;
            if before_copy_only || after_copy_only {
                crate::host::hazard::count_p8(crate::host::hazard::P8Count::SyncCopyElided);
                return false;
            }
        }
        b.access_before == ACCESS_COMMON
            || (b.access_before & BUF_WRITE_ACCESS) != 0
            || (b.access_after & ACCESS_UNORDERED_ACCESS) != 0
    }

    #[inline]
    pub(super) fn access_may_write_buffer(access: u32) -> bool {
        access == ACCESS_COMMON || (access & BUF_WRITE_ACCESS) != 0
    }

    /// 0 = non-UAV/skip (`ensure_state` already emits transitions for RTV/DSV/Copy/SRV and SRV->UAV),
    /// 1 = targeted texture UAV barrier on `b.resource`.
    fn texture_sync_kind(b: &TextureBarrier) -> u8 {
        if !syncs(b.sync_before, b.access_before) {
            return 0;
        }
        if b.access_before == ACCESS_COMMON || (b.access_before & ACCESS_UNORDERED_ACCESS) != 0 {
            return 1;
        }
        0
    }

    fn to_thin_buf(b: &BufferBarrier) -> ThinBufferBarrier {
        ThinBufferBarrier {
            raw_resource: b.resource as u64,
            offset: b.offset,
            size: b.size,
            sync_before: b.sync_before,
            sync_after: b.sync_after,
            access_before: b.access_before,
            access_after: b.access_after,
        }
    }

    const NON_GRAPHICS_SYNC: u32 = SYNC_NONE | SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT;
    const SHADER_GRAPHICS_SYNC: u32 = SYNC_ALL_SHADING
        | SYNC_NON_PIXEL_SHADING
        | SYNC_VERTEX_SHADING
        | SYNC_PIXEL_SHADING
        | SYNC_DRAW;

    #[inline]
    pub(super) fn barrier_wait_kind(
        sync_before: u32,
        access_before: u32,
    ) -> crate::host::narrow::WaitKind {
        if (sync_before & SYNC_EXECUTE_INDIRECT) != 0
            && (access_before == ACCESS_COMMON || (access_before & ACCESS_INDIRECT_ARGUMENT) != 0)
            && crate::pipeline::host::amplify()
        {
            return crate::host::narrow::WaitKind::GraphicsAll;
        }
        if (sync_before & !NON_GRAPHICS_SYNC) == 0 {
            crate::host::narrow::WaitKind::ComputeOnly
        } else if (sync_before & !(NON_GRAPHICS_SYNC | SHADER_GRAPHICS_SYNC)) == 0
            && access_before == ACCESS_UNORDERED_ACCESS
        {
            crate::host::narrow::WaitKind::GraphicsUav
        } else {
            crate::host::narrow::WaitKind::GraphicsAll
        }
    }

    /// Stack-only scan for `thin::barrier_groups` on the title thread: avoids heap
    /// allocation, resource-table locks, and COM refcounting while preserving up to
    /// 16 distinct targeted UAV texture handles and up to 32 buffer barrier items
    /// inline in the `thin` stream, plus the aggregated [`crate::host::narrow::WaitKind`].
    pub(super) fn scan_thin_scoped_with(
        count: u32,
        groups: *const u8,
        targeted_buffers: bool,
    ) -> (super::ThinBarrierSync, crate::host::narrow::WaitKind) {
        use crate::host::narrow::WaitKind;
        if count == 0 {
            return (super::ThinBarrierSync::Skip, WaitKind::ComputeOnly);
        }
        if groups.is_null() || count > 1024 {
            return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
        }
        let mut handles = [0u64; 16];
        let mut len = 0usize;
        let mut buffers = [ThinBufferBarrier::default(); super::MAX_THIN_BUF_BARRIERS];
        let mut buf_len = 0usize;
        let mut need_global = false;
        let mut wait_kind = WaitKind::ComputeOnly;
        let groups_ptr = groups.cast::<EnhancedBarrierGroup>();
        for gi in 0..count as usize {
            // SAFETY: caller supplies `count` `EnhancedBarrierGroup` elements.
            let g = unsafe { groups_ptr.add(gi).read_unaligned() };
            if g.num_barriers == 0 {
                continue;
            }
            if g.num_barriers > 4096 || g.barriers.is_null() {
                return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
            }
            match g.kind {
                TYPE_GLOBAL => {
                    let p = g.barriers.cast::<GlobalBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `GlobalBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_GLOBAL, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        if global_needs_uav(&b) {
                            need_global = true;
                            wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                            if wait_kind == WaitKind::GraphicsAll {
                                return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
                            }
                        }
                    }
                }
                TYPE_TEXTURE => {
                    let p = g.barriers.cast::<TextureBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `TextureBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_TEXTURE, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        if texture_sync_kind(&b) == 0 {
                            continue;
                        }
                        wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                        if b.resource.is_null() {
                            need_global = true;
                            if wait_kind == WaitKind::GraphicsAll {
                                return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
                            }
                            continue;
                        }
                        if !need_global {
                            let raw = b.resource as u64;
                            let tag_non_uav_after = (crate::host::hazard::p8_tex_targeted()
                                || crate::host::hazard::p8_uav_split()
                                || crate::host::hazard::p8_tex_uav_elide())
                                && (raw & 3) == 0
                                && b.access_after != ACCESS_COMMON
                                && (b.access_after & ACCESS_UNORDERED_ACCESS) == 0;
                            let tagged = if tag_non_uav_after { raw | 1 } else { raw };
                            if let Some(pos) = handles[..len].iter().position(|&h| (h & !3) == (raw & !3)) {
                                // If any barrier on this texture in the group has UAV/COMMON after,
                                // clear bit 0 conservatively (keep it as UAV->UAV).
                                if !tag_non_uav_after {
                                    handles[pos] &= !1;
                                }
                            } else if len >= handles.len() {
                                need_global = true;
                                if wait_kind == WaitKind::GraphicsAll {
                                    return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
                                }
                            } else {
                                handles[len] = tagged;
                                len += 1;
                            }
                        }
                    }
                }
                TYPE_BUFFER => {
                    let p = g.barriers.cast::<BufferBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `BufferBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_BUFFER, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        if buffer_needs_uav(&b) {
                            wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                            if !targeted_buffers {
                                need_global = true;
                                if wait_kind == WaitKind::GraphicsAll {
                                    return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
                                }
                                continue;
                            }
                            if b.resource.is_null() || buf_len >= buffers.len() {
                                if !need_global && !cfg!(test) {
                                    super::count_buf_barrier_fallback_global(1, super::BufFbReason::Cap);
                                }
                                need_global = true;
                                if wait_kind == WaitKind::GraphicsAll {
                                    return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll);
                                }
                                continue;
                            }
                            if !need_global {
                                buffers[buf_len] = to_thin_buf(&b);
                                buf_len += 1;
                            }
                        }
                    }
                }
                _ => return (super::ThinBarrierSync::Global, WaitKind::GraphicsAll),
            }
        }
        if need_global {
            (super::ThinBarrierSync::Global, wait_kind)
        } else if buf_len > 0 {
            (
                super::ThinBarrierSync::Targeted {
                    tex_len: len as u8,
                    textures: handles,
                    buf_len: buf_len as u8,
                    buffers,
                },
                wait_kind,
            )
        } else if len > 0 {
            (
                super::ThinBarrierSync::Textures {
                    len: len as u8,
                    handles,
                },
                wait_kind,
            )
        } else {
            (super::ThinBarrierSync::Skip, WaitKind::ComputeOnly)
        }
    }

    #[cfg(test)]
    pub(super) fn scan_thin_with(
        count: u32,
        groups: *const u8,
        targeted_buffers: bool,
    ) -> super::ThinBarrierSync {
        scan_thin_scoped_with(count, groups, targeted_buffers).0
    }

    pub(super) fn scan_thin_scoped(
        count: u32,
        groups: *const u8,
    ) -> (super::ThinBarrierSync, crate::host::narrow::WaitKind) {
        scan_thin_scoped_with(count, groups, super::collect_buffer_barriers_active())
    }

    /// Reads `EnhancedBarrierGroup` array and determines the host UAV sync needed.
    /// When `collect_textures` is `false`, any triggering texture barrier short-circuits
    /// into `GroupSync::Textures(Vec::new())` without touching resource tables or COM refs.
    pub(super) fn scan_scoped_with(
        list: Option<&crate::host::HostList>,
        count: u32,
        groups: *const u8,
        collect_textures: bool,
        targeted_buffers: bool,
    ) -> (GroupSync, crate::host::narrow::WaitKind) {
        use crate::host::narrow::WaitKind;
        if count == 0 {
            return (GroupSync::None, WaitKind::ComputeOnly);
        }
        if groups.is_null() || count > 1024 {
            return (GroupSync::Global, WaitKind::GraphicsAll);
        }
        let mut textures: Vec<ID3D12Resource> = Vec::new();
        let mut saw_texture = false;
        let mut buffers = [ThinBufferBarrier::default(); super::MAX_THIN_BUF_BARRIERS];
        let mut buf_len = 0usize;
        let mut need_global = false;
        let mut wait_kind = WaitKind::ComputeOnly;
        let groups_ptr = groups.cast::<EnhancedBarrierGroup>();
        for gi in 0..count as usize {
            // SAFETY: caller supplies `count` `EnhancedBarrierGroup` elements.
            let g = unsafe { groups_ptr.add(gi).read_unaligned() };
            if g.num_barriers == 0 {
                continue;
            }
            if g.num_barriers > 4096 || g.barriers.is_null() {
                return (GroupSync::Global, WaitKind::GraphicsAll);
            }
            match g.kind {
                TYPE_GLOBAL => {
                    let p = g.barriers.cast::<GlobalBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `GlobalBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_GLOBAL, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        if global_needs_uav(&b) {
                            need_global = true;
                            wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                            if wait_kind == WaitKind::GraphicsAll {
                                return (GroupSync::Global, WaitKind::GraphicsAll);
                            }
                        }
                    }
                }
                TYPE_TEXTURE => {
                    let p = g.barriers.cast::<TextureBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `TextureBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_TEXTURE, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        match texture_sync_kind(&b) {
                            0 => continue,
                            2 => return (GroupSync::Global, WaitKind::GraphicsAll),
                            _ => {}
                        }
                        wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                        saw_texture = true;
                        if !collect_textures || need_global {
                            continue;
                        }
                        let Some(host_tex) = super::host_uav_texture_in(list, b.resource) else {
                            need_global = true;
                            if wait_kind == WaitKind::GraphicsAll {
                                return (GroupSync::Global, WaitKind::GraphicsAll);
                            }
                            continue;
                        };
                        if !textures.iter().any(|t| t.as_raw() == host_tex.as_raw()) {
                            textures.push(host_tex);
                        }
                    }
                }
                TYPE_BUFFER => {
                    let p = g.barriers.cast::<BufferBarrier>();
                    for bi in 0..g.num_barriers as usize {
                        // SAFETY: group specifies `num_barriers` `BufferBarrier` elements.
                        let b = unsafe { p.add(bi).read_unaligned() };
                        record_shape(TYPE_BUFFER, b.sync_before, b.sync_after, b.access_before, b.access_after);
                        if buffer_needs_uav(&b) {
                            wait_kind = wait_kind.merge(barrier_wait_kind(b.sync_before, b.access_before));
                            if !targeted_buffers {
                                need_global = true;
                                if wait_kind == WaitKind::GraphicsAll {
                                    return (GroupSync::Global, WaitKind::GraphicsAll);
                                }
                                continue;
                            }
                            if b.resource.is_null() || buf_len >= buffers.len() {
                                if !need_global && !cfg!(test) {
                                    super::count_buf_barrier_fallback_global(1, super::BufFbReason::Cap);
                                }
                                need_global = true;
                                if wait_kind == WaitKind::GraphicsAll {
                                    return (GroupSync::Global, WaitKind::GraphicsAll);
                                }
                                continue;
                            }
                            if !need_global {
                                buffers[buf_len] = to_thin_buf(&b);
                                buf_len += 1;
                            }
                        }
                    }
                }
                _ => return (GroupSync::Global, WaitKind::GraphicsAll),
            }
        }
        if need_global {
            (GroupSync::Global, wait_kind)
        } else if buf_len > 0 {
            (
                GroupSync::Targeted {
                    textures,
                    buf_len: buf_len as u8,
                    buffers,
                },
                wait_kind,
            )
        } else if saw_texture {
            (GroupSync::Textures(textures), wait_kind)
        } else {
            (GroupSync::None, WaitKind::ComputeOnly)
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn scan_with(
        count: u32,
        groups: *const u8,
        collect_textures: bool,
        targeted_buffers: bool,
    ) -> GroupSync {
        scan_scoped_with(None, count, groups, collect_textures, targeted_buffers).0
    }

    pub(super) fn parse_in(
        list: &crate::host::HostList,
        count: u32,
        groups: *const u8,
    ) -> (GroupSync, crate::host::narrow::WaitKind) {
        scan_scoped_with(
            Some(list),
            count,
            groups,
            true,
            super::collect_buffer_barriers_active(),
        )
    }

    #[cfg(test)]
    pub(super) fn parse(count: u32, groups: *const u8) -> GroupSync {
        scan_with(count, groups, true, super::targeted_buffer_barriers_active())
    }

    #[cfg(test)]
    pub(super) fn needs_uav_bool(count: u32, groups: *const u8) -> bool {
        !matches!(scan_with(count, groups, false, false), GroupSync::None)
    }
}

/// Resolves a title texture to a host UAV texture: must carry
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` (`0x4`). When `CAST_E5` and
/// `defer_dispatch_barriers_active() && narrow::kept()`, settles `list` into
/// `UNORDERED_ACCESS` (`0x8`) so `host::emit_barriers` can emit a targeted
/// Enhanced `D3D12_TEXTURE_BARRIER` on `list7` without falling back to a global wait.
#[cfg(windows)]
fn host_uav_texture_in(
    list: Option<&crate::host::HostList>,
    r: This,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let (copy, twin) = crate::resource::host_or_twin_copy(r)?;
    if let Some(twin) = twin {
        return Some(twin.colour.texture.clone());
    }
    if copy.flags() & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32) == 0 {
        return None;
    }
    if copy.castable_e5 {
        if !(crate::host::hazard::defer_dispatch_barriers_active() && crate::host::narrow::kept()) {
            return None;
        }
        if let Some(list) = list {
            ensure_state(list, r, 0x8);
        }
        crate::host::hazard::count(crate::host::hazard::Count::CastE5Targeted);
    }
    Some(copy.texture.clone())
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ThinBufferBarrier {
    pub(super) raw_resource: u64,
    pub(super) offset: u64,
    pub(super) size: u64,
    pub(super) sync_before: u32,
    pub(super) sync_after: u32,
    pub(super) access_before: u32,
    pub(super) access_after: u32,
}

#[cfg(windows)]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ThinBarrierSync {
    Skip,
    Global,
    Textures {
        len: u8,
        handles: [u64; 16],
    },
    Targeted {
        tex_len: u8,
        textures: [u64; 16],
        buf_len: u8,
        buffers: [ThinBufferBarrier; MAX_THIN_BUF_BARRIERS],
    },
}

#[cfg(windows)]
fn legacy_buffer_to_thin(b: &Barrier) -> ThinBufferBarrier {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
    };
    if b.kind == 2 {
        return ThinBufferBarrier {
            raw_resource: b.first as u64,
            offset: 0,
            size: u64::MAX,
            sync_before: D3D12_BARRIER_SYNC_ALL.0 as u32,
            sync_after: D3D12_BARRIER_SYNC_ALL.0 as u32,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        };
    }
    let (sync_before, access_before) =
        enhanced_barrier::legacy_state_to_enhanced((b.second >> 32) as u32);
    let (sync_after, access_after) = enhanced_barrier::legacy_state_to_enhanced(b.last as u32);
    ThinBufferBarrier {
        raw_resource: b.first as u64,
        offset: 0,
        size: u64::MAX,
        sync_before,
        sync_after,
        access_before,
        access_after,
    }
}

#[cfg(windows)]
struct ResolvedBufBarrier {
    resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    before: (
        windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC,
        windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS,
    ),
    after: (
        windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC,
        windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS,
    ),
}

/// Resolves `items` via `buffer_bytes` + `overlapping_host_buffers`, merges
/// duplicate host `ID3D12Resource`s, and emits (or defers under `VICTORY_P8_DEFER_BUF`)
/// `D3D12_BUFFER_BARRIER`s on `list.list.list7()`. Returns `false` if global fallback is required.
#[cfg(windows)]
fn try_emit_targeted_buffer_barriers(
    list: &crate::host::HostList,
    items: &[ThinBufferBarrier],
) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        D3D12_BUFFER_BARRIER,
    };
    use windows::core::Interface;
    let Some(list7) = list.list.list7() else {
        count_buf_barrier_fallback_global(1, BufFbReason::NoList7);
        return false;
    };
    if native_elide() && !list.is_uav_dirty() {
        count_barrier_elided(1);
        return true;
    }
    let drawn = list.list.drawn_since_wait();
    let uav_drawn = list.list.uav_drawn_since_wait();
    let uav_narrow = crate::host::hazard::p8_uav_drawn_buf();
    if crate::host::hazard::p8_defer_buf() && crate::host::hazard::defer_dispatch_barriers_active() {
        let mut pending: Vec<crate::host::hazard::PendingBufBarrier> = Vec::with_capacity(items.len());
        let mut overlap: [Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64, u64)>; 64] =
            [const { None }; 64];
        let mut any_writes_before = false;
        let mut any_writes_after = false;
        for item in items {
            let Some((ptr, buf_size)) = crate::resource::buffer_bytes(item.raw_resource as This) else {
                count_buf_barrier_fallback_global(1, BufFbReason::Bytes);
                return false;
            };
            let base = ptr as u64;
            let span = item.size.min(buf_size.saturating_sub(item.offset));
            let start = base.saturating_add(item.offset.min(buf_size));
            let end = start.saturating_add(span);
            let Some(hit_count) =
                crate::shadow::overlapping_host_buffers_with_ranges(start, end, &mut overlap)
            else {
                count_buf_barrier_fallback_global(1, BufFbReason::Overlap);
                return false;
            };
            if hit_count == 0 {
                continue;
            }
            let item_drawn = if uav_narrow
                && item.access_before == enhanced_barrier::ACCESS_UNORDERED_ACCESS
            {
                uav_drawn
            } else {
                drawn
            };
            let before =
                enhanced_barrier::map_buffer_sync_before(item.sync_before, item.access_before, item_drawn);
            let after = enhanced_barrier::map_buffer_sync_access(item.sync_after, item.access_after);
            let writes_before = enhanced_barrier::access_may_write_buffer(item.access_before);
            let writes_after = enhanced_barrier::access_may_write_buffer(item.access_after);
            let indirect_after = (after.0.0 & D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0) != 0
                || (after.1.0 & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0) != 0;
            any_writes_before |= writes_before;
            any_writes_after |= writes_after;
            for slot in &mut overlap[..hit_count] {
                let Some((res, local_start, local_end)) = slot.take() else {
                    continue;
                };
                let raw = res.as_raw() as usize;
                pending.push(crate::host::hazard::PendingBufBarrier {
                    resource: res,
                    raw,
                    start: local_start,
                    end: local_end,
                    before,
                    after,
                    writes_before,
                    writes_after,
                    indirect_after,
                });
            }
        }
        if pending.is_empty() {
            count_buf_barrier_empty(1);
            return true;
        }
        if list.list.can_elide_empty(any_writes_before, any_writes_after) {
            crate::host::hazard::count_p8(crate::host::hazard::P8Count::ElidedEmpty);
            count_barrier_elided(1);
            return true;
        }
        list.list.latch_buf_barriers(pending);
        return true;
    }
    let mut resolved: [Option<ResolvedBufBarrier>; 64] = [const { None }; 64];
    let mut resolved_len = 0usize;
    let mut overlap: [Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>; 64] =
        [const { None }; 64];
    let mut any_writes_before = false;
    let mut any_writes_after = false;
    for item in items {
        let Some((ptr, buf_size)) = crate::resource::buffer_bytes(item.raw_resource as This) else {
            count_buf_barrier_fallback_global(1, BufFbReason::Bytes);
            return false;
        };
        let base = ptr as u64;
        let span = item.size.min(buf_size.saturating_sub(item.offset));
        let start = base.saturating_add(item.offset.min(buf_size));
        let end = start.saturating_add(span);
        let Some(hit_count) = crate::shadow::overlapping_host_buffers(start, end, &mut overlap)
        else {
            count_buf_barrier_fallback_global(1, BufFbReason::Overlap);
            return false;
        };
        if hit_count == 0 {
            continue;
        }
        any_writes_before |= enhanced_barrier::access_may_write_buffer(item.access_before);
        any_writes_after |= enhanced_barrier::access_may_write_buffer(item.access_after);
        let item_drawn = if uav_narrow
            && item.access_before == enhanced_barrier::ACCESS_UNORDERED_ACCESS
        {
            uav_drawn
        } else {
            drawn
        };
        let before =
            enhanced_barrier::map_buffer_sync_before(item.sync_before, item.access_before, item_drawn);
        let after = enhanced_barrier::map_buffer_sync_access(item.sync_after, item.access_after);
        for slot in &mut overlap[..hit_count] {
            let Some(res) = slot.take() else {
                continue;
            };
            let raw = res.as_raw();
            if let Some(existing) = resolved[..resolved_len]
                .iter_mut()
                .flatten()
                .find(|e| e.resource.as_raw() == raw)
            {
                existing.before = enhanced_barrier::merge_sync_access(existing.before, before);
                existing.after = enhanced_barrier::merge_sync_access(existing.after, after);
            } else if resolved_len < resolved.len() {
                resolved[resolved_len] = Some(ResolvedBufBarrier {
                    resource: res,
                    before,
                    after,
                });
                resolved_len += 1;
            } else {
                count_buf_barrier_fallback_global(1, BufFbReason::Overlap);
                return false;
            }
        }
    }
    if resolved_len == 0 {
        count_buf_barrier_empty(1);
        return true;
    }
    if list.list.can_elide_empty(any_writes_before, any_writes_after) {
        crate::host::hazard::count_p8(crate::host::hazard::P8Count::ElidedEmpty);
        count_barrier_elided(1);
        return true;
    }
    let mut raw_barriers = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; 64];
    for (i, entry) in resolved[..resolved_len].iter().enumerate() {
        let e = entry.as_ref().expect("initialized slot");
        // SAFETY: `e.resource` stays alive in `resolved` across `emit_buffer_barriers`.
        raw_barriers[i].write(unsafe {
            crate::host::rec::make_buffer_barrier(
                &e.resource,
                e.before.0,
                e.after.0,
                e.before.1,
                e.after.1,
            )
        });
    }
    // SAFETY: `0..resolved_len` were initialized above; open command list and live resources.
    unsafe {
        let slice =
            std::slice::from_raw_parts(raw_barriers.as_ptr().cast::<D3D12_BUFFER_BARRIER>(), resolved_len);
        crate::host::rec::emit_buffer_barriers(list7, slice);
    }
    count_buf_barrier_targeted(resolved_len as u64);
    true
}

/// Resolves `items` to host `Shadow` buffer raw pointers and latches them into
/// `HazardState` (`title_wait_buffers`) without clearing `list.uav_dirty`
/// (preserving `uav_dirty` for subsequent targeted barriers on other resources).
#[cfg(windows)]
fn try_latch_named_buffer_barriers(
    list: &crate::host::HostList,
    items: &[ThinBufferBarrier],
    kind: crate::host::narrow::WaitKind,
) -> bool {
    let mut named_reads = crate::host::hazard::ResourceSet::empty();
    let mut named_writes = crate::host::hazard::ResourceSet::empty();
    let mut overlap = [0usize; 64];
    for item in items {
        let Some((ptr, buf_size)) = crate::resource::buffer_bytes(item.raw_resource as This) else {
            count_buf_barrier_fallback_global(1, BufFbReason::Bytes);
            return false;
        };
        let base = ptr as u64;
        let span = item.size.min(buf_size.saturating_sub(item.offset));
        let start = base.saturating_add(item.offset.min(buf_size));
        let end = start.saturating_add(span);
        let Some(hit_count) = crate::shadow::overlapping_host_buffer_raws(start, end, &mut overlap)
        else {
            count_buf_barrier_fallback_global(1, BufFbReason::Overlap);
            return false;
        };
        if hit_count == 0 {
            continue;
        }
        let writes_before = enhanced_barrier::access_may_write_buffer(item.access_before);
        let writes_after = enhanced_barrier::access_may_write_buffer(item.access_after);
        for &raw in &overlap[..hit_count] {
            if writes_before {
                named_writes.insert_buf(raw);
            }
            if writes_after {
                named_reads.insert_buf(raw);
            }
            if named_reads.any_opaque() || named_writes.any_opaque() {
                count_buf_barrier_fallback_global(1, BufFbReason::Overlap);
                return false;
            }
        }
    }
    if named_reads.is_empty() && named_writes.is_empty() {
        count_buf_barrier_empty(1);
        return true;
    }
    if native_elide() && !list.is_uav_dirty() {
        count_barrier_elided(1);
        return true;
    }
    list.list.title_wait_buffers(kind, &named_reads, &named_writes);
    true
}

#[cfg(windows)]
fn try_handle_buffer_barriers(
    list: &crate::host::HostList,
    items: &[ThinBufferBarrier],
    kind: crate::host::narrow::WaitKind,
) -> bool {
    if targeted_buffer_barriers_active() {
        try_emit_targeted_buffer_barriers(list, items)
    } else if named_buffer_hazard_active() {
        try_latch_named_buffer_barriers(list, items, kind)
    } else {
        false
    }
}

/// Latches title texture handles into `HazardState` (`title_wait_buffers` or
/// `latch_tex_barriers` under `VICTORY_P8_TEX_TARGETED`) without emitting eager
/// synchronous `D3D12_RESOURCE_BARRIER_TYPE_UAV` drains and without clearing `list.uav_dirty`.
#[cfg(windows)]
fn try_latch_named_texture_handles(
    list: &crate::host::HostList,
    handles: &[u64],
    kind: crate::host::narrow::WaitKind,
) -> bool {
    if native_elide() && !list.is_uav_dirty() {
        count_barrier_elided(1);
        return true;
    }
    if list.list.can_elide_empty(true, false) {
        crate::host::hazard::count_p8(crate::host::hazard::P8Count::ElidedEmpty);
        count_barrier_elided(1);
        return true;
    }
    if crate::host::hazard::p8_tex_targeted() && crate::host::hazard::defer_dispatch_barriers_active() {
        use crate::resource::UavHazardRes;
        use windows::core::Interface;
        let mut pending: Vec<crate::host::hazard::PendingTexBarrier> =
            Vec::with_capacity(handles.len());
        for &tagged in handles {
            let uav_to_uav = (tagged & 1) == 0;
            let r = (tagged & !3) as This;
            match crate::resource::uav_hazard_texture_resources(Some(list), r) {
                UavHazardRes::SkipReadOnly => continue,
                UavHazardRes::NeedGlobal => return false,
                UavHazardRes::Resources(mut arr, n) => {
                    for slot in &mut arr[..n] {
                        let Some(res) = slot.take() else {
                            continue;
                        };
                        let raw = res.as_raw() as usize;
                        pending.push(crate::host::hazard::PendingTexBarrier {
                            resource: res,
                            raw,
                            writes_before: true,
                            writes_after: uav_to_uav,
                            uav_to_uav,
                        });
                    }
                }
            }
        }
        if pending.is_empty() {
            count_barrier_elided(1);
            return true;
        }
        list.list.latch_tex_barriers(pending);
        return true;
    }
    use crate::resource::UavHazardTex;
    let split = crate::host::hazard::p8_uav_split();
    let mut named_reads = crate::host::hazard::ResourceSet::empty();
    let mut named_writes = crate::host::hazard::ResourceSet::empty();
    let mut count = 0u64;
    for &tagged in handles {
        let uav_to_uav = (tagged & 1) == 0;
        let r = (tagged & !3) as This;
        match crate::resource::uav_hazard_texture_raws(r) {
            UavHazardTex::SkipReadOnly => continue,
            UavHazardTex::NeedGlobal => return false,
            UavHazardTex::Raws {
                primary,
                plane,
                alias_primary,
                alias_plane,
            } => {
                count += 1;
                for p in [primary, plane, alias_primary, alias_plane] {
                    if p != 0 {
                        named_writes.insert_tex(p);
                        if !split || uav_to_uav {
                            named_reads.insert_tex(p);
                        }
                    }
                }
                if named_reads.any_opaque() || named_writes.any_opaque() {
                    return false;
                }
            }
        }
    }
    if named_reads.is_empty() && named_writes.is_empty() {
        count_barrier_elided(1);
        return true;
    }
    count_tex_barrier_latched(count);
    list.list.title_wait_buffers(kind, &named_reads, &named_writes);
    true
}

#[cfg(windows)]
fn try_latch_resolved_textures(
    list: &crate::host::HostList,
    texs: &[windows::Win32::Graphics::Direct3D12::ID3D12Resource],
    kind: crate::host::narrow::WaitKind,
) -> bool {
    use windows::core::Interface;
    if texs.is_empty() {
        count_barrier_elided(1);
        return true;
    }
    if native_elide() && !list.is_uav_dirty() {
        count_barrier_elided(1);
        return true;
    }
    if list.list.can_elide_empty(true, false) {
        crate::host::hazard::count_p8(crate::host::hazard::P8Count::ElidedEmpty);
        count_barrier_elided(1);
        return true;
    }
    if crate::host::hazard::p8_tex_targeted() && crate::host::hazard::defer_dispatch_barriers_active() {
        let pending = texs.iter().map(|t| crate::host::hazard::PendingTexBarrier {
            resource: t.clone(),
            raw: t.as_raw() as usize,
            writes_before: true,
            writes_after: true,
            uav_to_uav: true,
        });
        list.list.latch_tex_barriers(pending);
        return true;
    }
    let mut named = crate::host::hazard::ResourceSet::empty();
    for t in texs {
        named.insert_tex(t.as_raw() as usize);
        if named.any_opaque() {
            return false;
        }
    }
    count_tex_barrier_latched(texs.len() as u64);
    list.list.title_wait_buffers(kind, &named, &named);
    true
}

#[cfg(windows)]
pub(super) fn scan_barrier_groups_thin(
    count: u32,
    groups: *const u8,
) -> (ThinBarrierSync, crate::host::narrow::WaitKind) {
    enhanced_barrier::scan_thin_scoped(count, groups)
}

#[cfg(all(test, windows))]
pub(super) fn groups_need_uav_bool(count: u32, groups: *const u8) -> bool {
    enhanced_barrier::needs_uav_bool(count, groups)
}

#[cfg(windows)]
fn emit_global_barrier_group(
    this: This,
    list: &crate::host::HostList,
    kind: crate::host::narrow::WaitKind,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
    let full_wait = !crate::host::narrow::on() || kind == crate::host::narrow::WaitKind::GraphicsAll;
    if full_wait {
        if !wait_needed(this) || wait_shared(list) {
            list.clear_uav_dirty();
            count_barrier_elided(1);
            return;
        }
    } else if !wrote_since_wait(this) && crate::draw::quiet_waits() {
        count_barrier_elided(1);
        return;
    }
    if native_elide() {
        if !list.take_uav_dirty() {
            count_barrier_elided(1);
            return;
        }
    } else {
        list.clear_uav_dirty();
    }
    if list
        .list
        .can_elide_empty(true, kind == crate::host::narrow::WaitKind::GraphicsAll)
    {
        crate::host::hazard::count_p8(crate::host::hazard::P8Count::ElidedEmpty);
        count_barrier_elided(1);
        return;
    }
    if crate::host::narrow::on() {
        list.list.title_wait_kind(kind);
        return;
    }
    count_barrier_emitted(1);
    list.list.full_wait(false);
    // SAFETY: the same layout; no resource named.
    let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
    // SAFETY: an open list.
    unsafe { list.list.ResourceBarrier(&[barrier]) };
}

#[cfg(windows)]
pub(super) fn barrier_groups_known(
    this: This,
    count: u32,
    needs_uav: bool,
    kind: crate::host::narrow::WaitKind,
) {
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 && barrier_test() & 1 != 0 {
        return;
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        if !native_barriers() {
            with_state(this, |_, state| state.synced());
            emit_global_barrier_group(this, list, crate::host::narrow::WaitKind::GraphicsAll);
            return;
        }
        if !needs_uav {
            count_barrier_group_skipped(1);
            if native_elide() {
                count_barrier_elided(1);
            }
            return;
        }
        with_state(this, |_, state| state.synced());
        emit_global_barrier_group(this, list, kind);
    }
}

#[cfg(windows)]
pub(super) fn barrier_groups_textures(
    this: This,
    count: u32,
    handles: &[u64],
    kind: crate::host::narrow::WaitKind,
) {
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 && barrier_test() & 1 != 0 {
        return;
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        if !native_barriers() || handles.is_empty() {
            with_state(this, |_, state| state.synced());
            emit_global_barrier_group(this, list, crate::host::narrow::WaitKind::GraphicsAll);
            return;
        }
        if native_elide() && !list.is_uav_dirty() {
            count_barrier_elided(1);
            return;
        }
        if defer_texture_uav_barriers_active() {
            if !try_latch_named_texture_handles(list, handles, kind) {
                with_state(this, |_, state| state.synced());
                emit_global_barrier_group(this, list, kind);
            }
            return;
        }
        let mut texs = Vec::with_capacity(handles.len());
        for &raw in handles {
            let r = (raw & !3) as This;
            let Some(host_tex) = host_uav_texture_in(Some(list), r) else {
                with_state(this, |_, state| state.synced());
                emit_global_barrier_group(this, list, kind);
                return;
            };
            if !texs.iter().any(|t: &windows::Win32::Graphics::Direct3D12::ID3D12Resource| {
                windows::core::Interface::as_raw(t) == windows::core::Interface::as_raw(&host_tex)
            }) {
                texs.push(host_tex);
            }
        }
        count_barrier_targeted(texs.len() as u64);
        emit_targeted_uav_barriers(list, &texs);
    }
}

#[cfg(windows)]
pub(super) fn barrier_groups_targeted(
    this: This,
    count: u32,
    tex_handles: &[u64],
    buf_items: &[ThinBufferBarrier],
    kind: crate::host::narrow::WaitKind,
) {
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 && barrier_test() & 1 != 0 {
        return;
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        if !buf_items.is_empty() {
            with_state(this, |_, state| state.synced());
        }
        if !collect_buffer_barriers_active() || (tex_handles.is_empty() && buf_items.is_empty()) {
            with_state(this, |_, state| state.synced());
            emit_global_barrier_group(this, list, kind);
            return;
        }
        if defer_texture_uav_barriers_active() {
            if !buf_items.is_empty() && !try_handle_buffer_barriers(list, buf_items, kind) {
                emit_global_barrier_group(this, list, kind);
                return;
            }
            if !tex_handles.is_empty() && !try_latch_named_texture_handles(list, tex_handles, kind) {
                with_state(this, |_, state| state.synced());
                emit_global_barrier_group(this, list, kind);
            }
            return;
        }
        let mut texs = Vec::with_capacity(tex_handles.len());
        for &raw in tex_handles {
            let r = (raw & !3) as This;
            let Some(host_tex) = host_uav_texture_in(Some(list), r) else {
                with_state(this, |_, state| state.synced());
                emit_global_barrier_group(this, list, kind);
                return;
            };
            if !texs.iter().any(|t: &windows::Win32::Graphics::Direct3D12::ID3D12Resource| {
                windows::core::Interface::as_raw(t) == windows::core::Interface::as_raw(&host_tex)
            }) {
                texs.push(host_tex);
            }
        }
        if !buf_items.is_empty() && !try_handle_buffer_barriers(list, buf_items, kind) {
            emit_global_barrier_group(this, list, kind);
            return;
        }
        if !texs.is_empty() {
            if native_elide() && !list.is_uav_dirty() {
                count_barrier_elided(1);
                return;
            }
            count_barrier_targeted(texs.len() as u64);
            emit_targeted_uav_barriers(list, &texs);
        }
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    #[cfg(windows)]
    if count > 0 && barrier_test() & 1 != 0 {
        return;
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        if !native_barriers() {
            with_state(this, |_, state| state.synced());
            emit_global_barrier_group(this, list, crate::host::narrow::WaitKind::GraphicsAll);
            return;
        }
        let (sync, kind) = enhanced_barrier::parse_in(list, count, groups);
        match sync {
            enhanced_barrier::GroupSync::None => {
                count_barrier_group_skipped(1);
                if native_elide() {
                    count_barrier_elided(1);
                }
            }
            enhanced_barrier::GroupSync::Textures(texs) => {
                if native_elide() && !list.is_uav_dirty() {
                    count_barrier_elided(1);
                    return;
                }
                if defer_texture_uav_barriers_active() {
                    if !try_latch_resolved_textures(list, &texs, kind) {
                        with_state(this, |_, state| state.synced());
                        emit_global_barrier_group(this, list, kind);
                    }
                    return;
                }
                count_barrier_targeted(texs.len() as u64);
                emit_targeted_uav_barriers(list, &texs);
            }
            enhanced_barrier::GroupSync::Targeted {
                textures,
                buf_len,
                buffers,
            } => {
                with_state(this, |_, state| state.synced());
                if !try_handle_buffer_barriers(list, &buffers[..usize::from(buf_len)], kind) {
                    emit_global_barrier_group(this, list, kind);
                    return;
                }
                if !textures.is_empty() {
                    if native_elide() && !list.is_uav_dirty() {
                        count_barrier_elided(1);
                        return;
                    }
                    if defer_texture_uav_barriers_active() {
                        if !try_latch_resolved_textures(list, &textures, kind) {
                            emit_global_barrier_group(this, list, kind);
                        }
                        return;
                    }
                    count_barrier_targeted(textures.len() as u64);
                    emit_targeted_uav_barriers(list, &textures);
                }
            }
            enhanced_barrier::GroupSync::Global => {
                with_state(this, |_, state| state.synced());
                emit_global_barrier_group(this, list, kind);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        fresh.set_title_kind(list.kind as u8);
        current.close();
        list.pending_writes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        // SAFETY: `host_list(this)` returned `Some`, so `this` is a live `List`.
        let list_obj = unsafe { &*this.cast::<List>() };
        list_obj
            .pending_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((address as usize, bytes, what));
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// Copy commands (`CopyResource`, texture-to-texture `CopyTextureRegion`,
    /// and texture-to-buffer read-back) reading a placed view whose memory is
    /// written on the GPU through an incompatible alias must sync from the
    /// alias's host texture rather than copying stale title memory.
    #[cfg(windows)]
    #[test]
    fn copy_commands_sync_aliased_texture_sources() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HeapProps {
            kind: u32,
            cpu_pages: u32,
            pool: u32,
            creation_nodes: u32,
            visible_nodes: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HeapDesc {
            size: u64,
            properties: HeapProps,
            alignment: u64,
            flags: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ResDesc {
            dimension: u32,
            alignment: u64,
            width: u64,
            height: u32,
            depth_or_array_size: u16,
            mip_levels: u16,
            format: u32,
            sample_count: u32,
            sample_quality: u32,
            layout: u32,
            flags: u32,
        }
        const _: () = assert!(size_of::<HeapDesc>() == size_of::<crate::resource::HeapDesc>());
        const _: () = assert!(size_of::<ResDesc>() == size_of::<crate::resource::ResourceDesc>());

        const PROPS: HeapProps = HeapProps {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        };
        const RENDER_TARGET: u32 = 1;
        const R32G32B32A32_FLOAT: u32 = 2;
        const R32G32B32A32_UINT: u32 = 3;
        let tex_desc = |width, height, format, flags| ResDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags,
        };
        let buf_desc = |width| ResDesc {
            dimension: 1,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let null = std::ptr::null();
        let heap_iid = crate::object::guid(
            0x6b3b2502,
            0x6e51,
            0x45b3,
            [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
        );
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let queue_iid = crate::object::guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let gpu_address = |o: This| slot::<extern "system" fn(This) -> u64>(o, 0x58)(o);

        let (mut queue, mut allocator) = (null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let execute = slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50);
        let close = |l: This| {
            assert_eq!(
                slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l),
                S_OK
            )
        };
        let uint_footprint = crate::resource::PlacedFootprint {
            offset: 0,
            format: R32G32B32A32_UINT,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let sub = |resource| CopyLocation {
            resource,
            kind: 0,
            footprint: crate::resource::PlacedFootprint {
                offset: 0,
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                row_pitch: 0,
            },
        };
        let fp = |resource| CopyLocation {
            resource,
            kind: 1,
            footprint: uint_footprint,
        };
        let expected_row = |color: [f32; 4]| {
            let mut row = Vec::with_capacity(64);
            for _ in 0..4 {
                for f in color {
                    row.extend_from_slice(&f.to_le_bytes());
                }
            }
            row
        };
        let alias_words = [
            3u32,
            0,
            0,
            0,
            4,
            0,
            4,
            0x1_0001,
            R32G32B32A32_UINT,
            1,
            0,
            0x105,
            0,
            0,
        ];
        let mut kept_heaps = Vec::new();
        let mut make_pair = || {
            let mut heap = null;
            let hdesc = HeapDesc {
                size: 1 << 20,
                properties: PROPS,
                alignment: 0,
                flags: 0,
            };
            assert_eq!(
                crate::resource::create_heap(
                    null,
                    std::ptr::from_ref(&hdesc).cast(),
                    &heap_iid,
                    &mut heap,
                ),
                S_OK
            );
            kept_heaps.push(heap);
            let (mut writer, mut dst_tex, mut out_buf, mut list) = (null, null, null, null);
            let writer_desc = tex_desc(4, 4, R32G32B32A32_FLOAT, RENDER_TARGET);
            let dst_desc = tex_desc(4, 4, R32G32B32A32_UINT, 0);
            let out_desc = buf_desc(4096);
            assert_eq!(
                crate::resource::create_placed(
                    null,
                    heap,
                    0,
                    std::ptr::from_ref(&writer_desc).cast(),
                    0,
                    null.cast(),
                    &res_iid,
                    &mut writer,
                ),
                S_OK
            );
            let alias = crate::resource::texture_at(gpu_address(writer), &alias_words).unwrap();
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    std::ptr::from_ref(&PROPS).cast(),
                    0,
                    std::ptr::from_ref(&dst_desc).cast(),
                    0,
                    null.cast(),
                    &res_iid,
                    &mut dst_tex,
                ),
                S_OK
            );
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    std::ptr::from_ref(&PROPS).cast(),
                    0,
                    std::ptr::from_ref(&out_desc).cast(),
                    0,
                    null.cast(),
                    &res_iid,
                    &mut out_buf,
                ),
                S_OK
            );
            assert_eq!(
                create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            (writer, alias, dst_tex, out_buf, list)
        };

        for (mode, color) in [
            ("copy_resource", [1.0f32, 2.0, 3.0, 4.0]),
            ("copy_texture_region", [5.0f32, 6.0, 7.0, 8.0]),
            ("read_back", [9.0f32, 10.0, 11.0, 12.0]),
        ] {
            let (writer, alias, dst_tex, out_buf, list) = make_pair();
            let (out_ptr, _) = crate::resource::buffer_bytes(out_buf).unwrap();
            // SAFETY: `out_buf` holds 4096 bytes.
            unsafe { std::ptr::write_bytes(out_ptr, 0xEE, 4096) };

            let mut rtv_mem = [0u64; 16];
            let rtv = rtv_mem.as_mut_ptr() as u64;
            crate::descriptor::create_rtv(null, writer, null.cast(), rtv);
            clear_rtv(list, rtv, &color, 0, null.cast());

            match mode {
                "copy_resource" => {
                    copy_resource(list, dst_tex, alias);
                    copy_texture_region(list, &fp(out_buf), 0, 0, 0, &sub(dst_tex), null.cast());
                }
                "copy_texture_region" => {
                    copy_texture_region(list, &sub(dst_tex), 0, 0, 0, &sub(alias), null.cast());
                    copy_texture_region(list, &fp(out_buf), 0, 0, 0, &sub(dst_tex), null.cast());
                }
                "read_back" => {
                    copy_texture_region(list, &fp(out_buf), 0, 0, 0, &sub(alias), null.cast());
                }
                _ => unreachable!(),
            }
            close(list);
            execute(queue, 1, &list);
            assert_eq!(crate::resource::alias_of(alias), Some(writer));

            // SAFETY: `out_buf` holds 4096 bytes and the submission has completed.
            let got = unsafe { std::slice::from_raw_parts(out_ptr, 4096) };
            let want = expected_row(color);
            for row in 0..4 {
                let at = row * 256;
                assert_eq!(
                    &got[at..at + 64],
                    want.as_slice(),
                    "{mode}: row {row} must match GPU-written alias source"
                );
            }

            for object in [list, out_buf, dst_tex, writer] {
                assert_eq!(release(object), 0);
            }
        }

        // Cross-submission sync: submission 1 writes `writer`, submission 2
        // reads back `alias`, and submission 3 updates `writer` again and
        // copies `alias` through `copy_resource`.
        let (writer, alias, dst_tex, out_buf, list) = make_pair();
        let (out_ptr, _) = crate::resource::buffer_bytes(out_buf).unwrap();
        let mut rtv_mem = [0u64; 16];
        let rtv = rtv_mem.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(null, writer, null.cast(), rtv);

        let first = [1.5f32, 2.5, 3.5, 4.5];
        clear_rtv(list, rtv, &first, 0, null.cast());
        close(list);
        execute(queue, 1, &list);

        // SAFETY: `out_buf` holds 4096 bytes.
        unsafe { std::ptr::write_bytes(out_ptr, 0xEE, 4096) };
        assert_eq!(reset(list, allocator, null), S_OK);
        copy_texture_region(list, &fp(out_buf), 0, 0, 0, &sub(alias), null.cast());
        close(list);
        execute(queue, 1, &list);
        // SAFETY: `out_buf` holds 4096 bytes and submission 2 has completed.
        let got = unsafe { std::slice::from_raw_parts(out_ptr, 4096) };
        let want = expected_row(first);
        for row in 0..4 {
            assert_eq!(&got[row * 256..row * 256 + 64], want.as_slice());
        }

        let second = [13.0f32, 14.0, 15.0, 16.0];
        // SAFETY: `out_buf` holds 4096 bytes.
        unsafe { std::ptr::write_bytes(out_ptr, 0xEE, 4096) };
        assert_eq!(reset(list, allocator, null), S_OK);
        clear_rtv(list, rtv, &second, 0, null.cast());
        copy_resource(list, dst_tex, alias);
        copy_texture_region(list, &fp(out_buf), 0, 0, 0, &sub(dst_tex), null.cast());
        close(list);
        execute(queue, 1, &list);
        // SAFETY: `out_buf` holds 4096 bytes and submission 3 has completed.
        let got = unsafe { std::slice::from_raw_parts(out_ptr, 4096) };
        let want = expected_row(second);
        for row in 0..4 {
            assert_eq!(&got[row * 256..row * 256 + 64], want.as_slice());
        }

        for object in [list, out_buf, dst_tex, writer, allocator, queue] {
            assert_eq!(release(object), 0);
        }
        for heap in kept_heaps {
            assert_eq!(release(heap), 0);
        }
    }
}

#[cfg(all(test, windows))]
mod native_barrier_tests {
    use super::enhanced_barrier::{
        BufferBarrier, EnhancedBarrierGroup, GlobalBarrier, GroupSync, TextureBarrier, parse,
    };
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_ACCESS_STREAM_OUTPUT, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_NONE,
        D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
    };

    const SYNC_NONE: u32 = D3D12_BARRIER_SYNC_NONE.0 as u32;
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const ACCESS_COMMON: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
    const ACCESS_VB: u32 = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32;
    const ACCESS_RT: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    const ACCESS_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const ACCESS_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const ACCESS_SO: u32 = D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32;
    const ACCESS_COPY_DEST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const ACCESS_COPY_SRC: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    const ACCESS_RT_AS_WRITE: u32 =
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const TYPE_GLOBAL: u32 = D3D12_BARRIER_TYPE_GLOBAL.0 as u32;
    const TYPE_TEXTURE: u32 = D3D12_BARRIER_TYPE_TEXTURE.0 as u32;
    const TYPE_BUFFER: u32 = D3D12_BARRIER_TYPE_BUFFER.0 as u32;

    fn tex_barrier(sync_before: u32, access_before: u32, access_after: u32) -> TextureBarrier {
        TextureBarrier {
            sync_before,
            sync_after: SYNC_ALL,
            access_before,
            access_after,
            layout_before: 0,
            layout_after: 0,
            resource: std::ptr::null(),
            subresources: [0; 6],
            flags: 0,
        }
    }

    fn buf_barrier(sync_before: u32, access_before: u32, access_after: u32) -> BufferBarrier {
        BufferBarrier {
            sync_before,
            sync_after: SYNC_ALL,
            access_before,
            access_after,
            resource: std::ptr::null(),
            offset: 0,
            size: u64::MAX,
        }
    }

    #[test]
    fn enhanced_groups_skip_non_uav_texture_and_no_access() {
        assert!(matches!(parse(0, std::ptr::null()), GroupSync::None));
        assert!(!groups_need_uav_bool(0, std::ptr::null()));

        let texs = [
            // SRV -> COPY_SRC (pure read-only texture transition)
            tex_barrier(SYNC_ALL, ACCESS_SRV, ACCESS_COPY_SRC),
            // UAV -> SRV with SyncBefore = NONE (no earlier work to wait for)
            tex_barrier(SYNC_NONE, ACCESS_UAV, ACCESS_SRV),
            // NO_ACCESS before (initial transition from undefined)
            tex_barrier(SYNC_ALL, ACCESS_NO_ACCESS, ACCESS_UAV),
        ];
        let bufs = [
            // Read-only buffer transition (VB/SRV -> COPY_SRC)
            buf_barrier(SYNC_ALL, ACCESS_VB | ACCESS_SRV, ACCESS_COPY_SRC),
            // Buffer NO_ACCESS
            buf_barrier(SYNC_ALL, ACCESS_NO_ACCESS, ACCESS_COPY_SRC),
        ];
        let globals = [
            GlobalBarrier {
                sync_before: SYNC_NONE,
                sync_after: SYNC_ALL,
                access_before: ACCESS_COMMON,
                access_after: ACCESS_SRV,
            },
            GlobalBarrier {
                sync_before: SYNC_ALL,
                sync_after: SYNC_ALL,
                access_before: ACCESS_NO_ACCESS,
                access_after: ACCESS_SRV,
            },
        ];
        let groups = [
            EnhancedBarrierGroup {
                kind: TYPE_TEXTURE,
                num_barriers: texs.len() as u32,
                barriers: texs.as_ptr().cast(),
            },
            EnhancedBarrierGroup {
                kind: TYPE_BUFFER,
                num_barriers: bufs.len() as u32,
                barriers: bufs.as_ptr().cast(),
            },
            EnhancedBarrierGroup {
                kind: TYPE_GLOBAL,
                num_barriers: globals.len() as u32,
                barriers: globals.as_ptr().cast(),
            },
            EnhancedBarrierGroup {
                kind: TYPE_BUFFER,
                num_barriers: 0,
                barriers: std::ptr::null(),
            },
        ];

        assert!(matches!(
            parse(groups.len() as u32, groups.as_ptr().cast()),
            GroupSync::None
        ));
        assert!(!groups_need_uav_bool(groups.len() as u32, groups.as_ptr().cast()));
    }

    #[test]
    fn enhanced_groups_catch_uav_and_buffer_writes() {
        // Global barrier with real sync + access
        let global = [GlobalBarrier {
            sync_before: SYNC_ALL,
            sync_after: SYNC_ALL,
            access_before: ACCESS_COMMON,
            access_after: ACCESS_SRV,
        }];
        let g_global = [EnhancedBarrierGroup {
            kind: TYPE_GLOBAL,
            num_barriers: 1,
            barriers: global.as_ptr().cast(),
        }];
        assert!(matches!(parse(1, g_global.as_ptr().cast()), GroupSync::Global));
        assert!(groups_need_uav_bool(1, g_global.as_ptr().cast()));

        // Buffer write barriers (UAV, STREAM_OUTPUT, COPY_DEST, RT_AS_WRITE, COMMON)
        for access_before in [
            ACCESS_COMMON,
            ACCESS_UAV,
            ACCESS_SO,
            ACCESS_COPY_DEST,
            ACCESS_RT_AS_WRITE,
        ] {
            let buf = [buf_barrier(SYNC_ALL, access_before, ACCESS_SRV)];
            let g_buf = [EnhancedBarrierGroup {
                kind: TYPE_BUFFER,
                num_barriers: 1,
                barriers: buf.as_ptr().cast(),
            }];
            assert!(matches!(parse(1, g_buf.as_ptr().cast()), GroupSync::Global));
            assert!(groups_need_uav_bool(1, g_buf.as_ptr().cast()));
        }

        // Non-UAV RTV/DSV/CopyDest and SRV->UAV texture transitions are already handled by `ensure_state`
        for non_uav_before in [
            tex_barrier(SYNC_ALL, ACCESS_RT, ACCESS_SRV),
            tex_barrier(SYNC_ALL, ACCESS_SRV, ACCESS_UAV),
        ] {
            let g_skip = [EnhancedBarrierGroup {
                kind: TYPE_TEXTURE,
                num_barriers: 1,
                barriers: (&raw const non_uav_before).cast(),
            }];
            assert!(matches!(parse(1, g_skip.as_ptr().cast()), GroupSync::None));
            assert!(!groups_need_uav_bool(1, g_skip.as_ptr().cast()));
        }

        // Buffer WAR (`SRV -> UAV`) must also synchronize
        let war_buf = [buf_barrier(SYNC_ALL, ACCESS_SRV, ACCESS_UAV)];
        let g_war_buf = [EnhancedBarrierGroup {
            kind: TYPE_BUFFER,
            num_barriers: 1,
            barriers: war_buf.as_ptr().cast(),
        }];
        assert!(matches!(parse(1, g_war_buf.as_ptr().cast()), GroupSync::Global));
        assert!(groups_need_uav_bool(1, g_war_buf.as_ptr().cast()));

        // Texture UAV barriers (COMMON, UAV -> SRV, or UAV -> NO_ACCESS) must NOT skip
        for tex in [
            tex_barrier(SYNC_ALL, ACCESS_COMMON, ACCESS_SRV),
            tex_barrier(SYNC_ALL, ACCESS_UAV, ACCESS_SRV),
            tex_barrier(SYNC_ALL, ACCESS_UAV, ACCESS_NO_ACCESS),
        ] {
            let g_tex = [EnhancedBarrierGroup {
                kind: TYPE_TEXTURE,
                num_barriers: 1,
                barriers: (&raw const tex).cast(),
            }];
            assert!(matches!(parse(1, g_tex.as_ptr().cast()), GroupSync::Global));
            assert!(groups_need_uav_bool(1, g_tex.as_ptr().cast()));
        }

        // Null pointer / out-of-bounds count / unknown group type -> Global
        assert!(matches!(parse(1, std::ptr::null()), GroupSync::Global));
        assert!(matches!(parse(1025, g_global.as_ptr().cast()), GroupSync::Global));
        let unknown = [EnhancedBarrierGroup {
            kind: 3,
            num_barriers: 1,
            barriers: global.as_ptr().cast(),
        }];
        assert!(matches!(parse(1, unknown.as_ptr().cast()), GroupSync::Global));
    }

    #[test]
    fn thin_pack_unpack_preserves_backward_compat() {
        // Legacy raw `u64::from(count)` (high 32 bits 0) => skip=false (needs_uav=true)
        assert_eq!(thin::unpack_barrier_groups(u64::from(0u32)), (0, false));
        assert_eq!(thin::unpack_barrier_groups(u64::from(7u32)), (7, false));

        // New packed values preserve count and skip bit
        let packed_skip = thin::pack_barrier_groups(3, true);
        assert_eq!(thin::unpack_barrier_groups(packed_skip), (3, true));

        let packed_noskip = thin::pack_barrier_groups(u32::MAX, false);
        assert_eq!(packed_noskip, u64::from(u32::MAX));
        assert_eq!(thin::unpack_barrier_groups(packed_noskip), (u32::MAX, false));
    }

    #[test]
    fn idle_list_stale_counts_only_expired_prefix() {
        assert_eq!(super::stale([1_000u64, 5_000, 20_000, 25_000].into_iter(), 35_000, 15_000), 2);
        assert_eq!(super::stale([20_000u64, 25_000].into_iter(), 35_000, 15_000), 0);
    }

    #[test]
    fn targeted_buffer_sync_access_mapping_honors_no_access_and_unrecognized_fallbacks() {
        use super::enhanced_barrier::{map_buffer_sync_access, merge_sync_access};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_SYNC_VERTEX_SHADING,
        };

        // NO_ACCESS forces Sync = NONE regardless of raw_sync, and SYNC_NONE forces NO_ACCESS.
        assert_eq!(
            map_buffer_sync_access(SYNC_ALL, ACCESS_NO_ACCESS),
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
        );
        assert_eq!(
            map_buffer_sync_access(SYNC_NONE, ACCESS_UAV),
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
        );
        // NO_ACCESS illegally combined with another access bit falls back safely without NO_ACCESS.
        assert_eq!(
            map_buffer_sync_access(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                ACCESS_NO_ACCESS | ACCESS_UAV
            ),
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        );

        // Recognized compute UAV->SRV masks map 1:1.
        assert_eq!(
            map_buffer_sync_access(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32, ACCESS_UAV),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            )
        );

        // Indirect argument also includes compute SRV (plus pre-rasterization SRV when `amplify()` is on).
        let expected_amp = if crate::pipeline::host::amplify() {
            D3D12_BARRIER_SYNC_VERTEX_SHADING
        } else {
            D3D12_BARRIER_SYNC_NONE
        };
        assert_eq!(
            map_buffer_sync_access(
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32
            ),
            (
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING
                    | expected_amp,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            )
        );

        // Unrecognized sync or access bits fall back to SYNC_ALL / ACCESS_COMMON.
        assert_eq!(
            map_buffer_sync_access(0x4000_0000, ACCESS_UAV),
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            map_buffer_sync_access(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32, 0x2000_0000),
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_COMMON)
        );
        // Incompatible sync/access pair (e.g. COPY sync with UAV access) widens sync to SYNC_ALL.
        assert_eq!(
            map_buffer_sync_access(D3D12_BARRIER_SYNC_COPY.0 as u32, ACCESS_UAV),
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
        );

        // Merging preserves COMMON (0) as superset and ignores NO_ACCESS side.
        assert_eq!(
            merge_sync_access(
                (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
            ),
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
        );
        assert_eq!(
            merge_sync_access(
                (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_COMMON),
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
            ),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON
            )
        );
    }

    #[test]
    fn targeted_buffer_scan_and_thin_roundtrip_preserve_up_to_8_buffers_and_16_textures() {
        use super::enhanced_barrier::{scan_thin_with, scan_with};

        let fake_tex = 0x1000usize as This;
        let fake_buf = 0x2000usize as This;
        let mut tex = tex_barrier(SYNC_ALL, ACCESS_UAV, ACCESS_SRV);
        tex.resource = fake_tex;
        let mut buf = BufferBarrier {
            sync_before: 0x80,
            sync_after: 0x800,
            access_before: ACCESS_UAV,
            access_after: 0x200,
            resource: fake_buf,
            offset: 256,
            size: 4096,
        };
        let groups = [
            EnhancedBarrierGroup {
                kind: TYPE_TEXTURE,
                num_barriers: 1,
                barriers: (&raw const tex).cast(),
            },
            EnhancedBarrierGroup {
                kind: TYPE_BUFFER,
                num_barriers: 1,
                barriers: (&raw const buf).cast(),
            },
        ];

        // With targeted buffers off, buffer barrier forces Global.
        assert_eq!(
            scan_thin_with(groups.len() as u32, groups.as_ptr().cast(), false),
            ThinBarrierSync::Global
        );

        // With targeted buffers on, captures both texture handle and buffer item.
        let got = scan_thin_with(groups.len() as u32, groups.as_ptr().cast(), true);
        match got {
            ThinBarrierSync::Targeted {
                tex_len,
                textures,
                buf_len,
                buffers,
            } => {
                assert_eq!(tex_len, 1);
                assert_eq!(textures[0], fake_tex as u64);
                assert_eq!(buf_len, 1);
                assert_eq!(
                    buffers[0],
                    ThinBufferBarrier {
                        raw_resource: fake_buf as u64,
                        offset: 256,
                        size: 4096,
                        sync_before: 0x80,
                        sync_after: 0x800,
                        access_before: ACCESS_UAV,
                        access_after: 0x200,
                    }
                );
                let packed = thin::pack_barrier_groups_targeted(7, tex_len, buf_len);
                let (c, tag) = thin::unpack_barrier_groups_tag(packed);
                assert_eq!(c, 7);
                assert_eq!(thin::unpack_barrier_groups_targeted(tag), Some((1, 1)));
                let encoded = thin::encode_thin_buffer_barrier(&buffers[0]);
                assert_eq!(thin::decode_thin_buffer_barrier(&encoded), buffers[0]);
            }
            other => panic!("expected Targeted, got {other:?}"),
        }

        // Null buffer resource or > 8 buffer barriers falls back to Global.
        buf.resource = std::ptr::null();
        let g_null = [EnhancedBarrierGroup {
            kind: TYPE_BUFFER,
            num_barriers: 1,
            barriers: (&raw const buf).cast(),
        }];
        assert_eq!(
            scan_thin_with(1, g_null.as_ptr().cast(), true),
            ThinBarrierSync::Global
        );
        assert!(matches!(
            scan_with(1, g_null.as_ptr().cast(), false, true),
            GroupSync::Global
        ));

        buf.resource = fake_buf;
        let full = [buf; 32];
        let g_full = [EnhancedBarrierGroup {
            kind: TYPE_BUFFER,
            num_barriers: 32,
            barriers: full.as_ptr().cast(),
        }];
        assert!(matches!(
            scan_thin_with(1, g_full.as_ptr().cast(), true),
            ThinBarrierSync::Targeted { buf_len: 32, .. }
        ));
        assert!(matches!(
            scan_with(1, g_full.as_ptr().cast(), false, true),
            GroupSync::Targeted { buf_len: 32, .. }
        ));

        let over = [buf; 33];
        let g_over = [EnhancedBarrierGroup {
            kind: TYPE_BUFFER,
            num_barriers: 33,
            barriers: over.as_ptr().cast(),
        }];
        assert_eq!(
            scan_thin_with(1, g_over.as_ptr().cast(), true),
            ThinBarrierSync::Global
        );
        assert!(matches!(
            scan_with(1, g_over.as_ptr().cast(), false, true),
            GroupSync::Global
        ));
    }

    #[test]
    fn targeted_buffer_sync_before_narrows_all_shading_to_compute_when_not_drawn() {
        use super::enhanced_barrier::map_buffer_sync_before;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
        };

        let all_shading = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
        let non_pixel = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
        let copy = D3D12_BARRIER_SYNC_COPY.0 as u32;

        // `!drawn`: ALL_SHADING (0x1000) and NON_PIXEL_SHADING (0x2000) narrow to COMPUTE_SHADING (0x80).
        assert_eq!(
            map_buffer_sync_before(all_shading, ACCESS_UAV, false),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            )
        );
        assert_eq!(
            map_buffer_sync_before(non_pixel, ACCESS_UAV, false),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            )
        );
        assert_eq!(
            map_buffer_sync_before(all_shading | copy, ACCESS_UAV | ACCESS_COPY_DEST, false),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST
            )
        );

        // `drawn`: ALL_SHADING and NON_PIXEL_SHADING stay intact.
        assert_eq!(
            map_buffer_sync_before(all_shading, ACCESS_UAV, true),
            (
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            )
        );
        assert_eq!(
            map_buffer_sync_before(non_pixel, ACCESS_UAV, true),
            (
                D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            )
        );

        // Incompatible graphics-only access (VERTEX_BUFFER) keeps ALL_SHADING even when `!drawn`.
        assert_eq!(
            map_buffer_sync_before(all_shading, ACCESS_VB, false),
            (
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_VERTEX_BUFFER
            )
        );
    }
}

#[cfg(all(test, windows))]
#[path = "list/readback_region_tests.rs"]
mod readback_region_tests;
