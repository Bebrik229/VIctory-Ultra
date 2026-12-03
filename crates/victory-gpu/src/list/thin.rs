//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let (schedule, urgent) = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            let urgent = recording.priority.load(Acquire);
            if !inner.active && !inner.queued {
                inner.queued = true;
                (true, urgent)
            } else {
                (false, urgent)
            }
        };
        if schedule {
            held(&READY).push(recording.clone(), urgent);
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Two-tier translation queue: recordings already submitted to `queue::behind`
/// (or waited on synchronously) run strictly ahead of unsubmitted speculative
/// chunks so `victory-submit` never stalls behind future lists.
struct ReadyQueue {
    urgent: VecDeque<Arc<Recording>>,
    normal: VecDeque<Arc<Recording>>,
}

impl ReadyQueue {
    const fn new() -> Self {
        ReadyQueue {
            urgent: VecDeque::new(),
            normal: VecDeque::new(),
        }
    }

    fn push(&mut self, rec: Arc<Recording>, urgent: bool) {
        if urgent {
            self.urgent.push_back(rec);
        } else {
            self.normal.push_back(rec);
        }
    }

    fn pop(&mut self) -> Option<Arc<Recording>> {
        self.urgent.pop_front().or_else(|| self.normal.pop_front())
    }

    fn pop_urgent(&mut self) -> Option<Arc<Recording>> {
        self.urgent.pop_front()
    }

    /// Moves `rec` from `normal` to `urgent` if currently queued there.
    fn promote(&mut self, rec: &Arc<Recording>) -> bool {
        if let Some(pos) = self.normal.iter().position(|r| Arc::ptr_eq(r, rec)) {
            if let Some(moved) = self.normal.remove(pos) {
                self.urgent.push_back(moved);
                return true;
            }
        }
        false
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate (submitted recordings prioritized first).
static READY: Mutex<ReadyQueue> = Mutex::new(ReadyQueue::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Cooperative `victory-submit` help stats since last frame line: `[chunks, us]`.
static HELP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether `victory-submit` cooperatively translates unclaimed recordings in
/// its head blocking submission instead of sleeping (`VICTORY_THIN_HELP=0`: off).
fn help_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_HELP").is_none_or(|v| v != "0"))
}

/// Whether `victory-submit` also steals one chunk from any queued recording in
/// [`READY`] (urgent-first) while its head blocking recording is active on a worker
/// (`VICTORY_SUBMIT_STEAL=0`: off).
fn submit_steal_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_STEAL").is_none_or(|v| v != "0"))
}
#[cfg(feature = "diagnostics")]
static THIN_OP_NS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
#[cfg(feature = "diagnostics")]
static THIN_OP_CNT: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
#[cfg(feature = "diagnostics")]
static THIN_BACK_LIST_NS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
fn op_name(op: u64) -> &'static str {
    match op {
        n if n == Plain::TOPOLOGY as u64 => "topology",
        n if n == Plain::STENCIL_REF as u64 => "stencil_ref",
        n if n == Plain::DEPTH_BOUNDS as u64 => "depth_bounds",
        n if n == Plain::COMPUTE_TABLE as u64 => "compute_table",
        n if n == Plain::GRAPHICS_TABLE as u64 => "graphics_table",
        n if n == Plain::COMPUTE_CONSTANT as u64 => "compute_const",
        n if n == Plain::GRAPHICS_CONSTANT as u64 => "graphics_const",
        n if n == Plain::COMPUTE_VIEW as u64 => "compute_view",
        n if n == Plain::GRAPHICS_VIEW as u64 => "graphics_view",
        n if n == Plain::SET_PIPELINE as u64 => "set_pipeline",
        n if n == Plain::DRAW as u64 => "draw",
        n if n == Plain::DRAW_INDEXED as u64 => "draw_indexed",
        n if n == Plain::DISPATCH as u64 => "dispatch",
        n if n == Plain::DISPATCH_X as u64 => "dispatch_x",
        n if n == Plain::DISPATCH_MESH as u64 => "dispatch_mesh",
        n if n == Plain::DISPATCH_MESH_X as u64 => "dispatch_mesh_x",
        n if n == Plain::COPY_BUFFER as u64 => "copy_buffer",
        n if n == Plain::COPY_RESOURCE as u64 => "copy_resource",
        n if n == Plain::COPY_RESOURCE_X as u64 => "copy_resource_x",
        n if n == Plain::COPY_MEMORY as u64 => "copy_memory",
        n if n == Plain::RESOLVE as u64 => "resolve",
        n if n == Plain::RESOLVE_QUERIES as u64 => "resolve_queries",
        n if n == Plain::EXECUTE_INDIRECT as u64 => "execute_indirect",
        n if n == Plain::WRITE32 as u64 => "write32",
        n if n == Plain::WRITE64 as u64 => "write64",
        n if n == Plain::WAIT_VALUE as u64 => "wait_value",
        n if n == Plain::WAIT_VALUE64 as u64 => "wait_value64",
        n if n == Plain::SYNC as u64 => "sync",
        RESET => "reset",
        CLOSE => "close",
        UPLOAD => "upload",
        BARRIER => "barrier",
        BARRIER_GROUPS => "barrier_groups",
        VIEWPORTS => "viewports",
        SCISSORS => "scissors",
        BLEND_FACTOR => "blend_factor",
        HEAPS => "heaps",
        COMPUTE_CONSTANTS => "compute_consts",
        GRAPHICS_CONSTANTS => "graphics_consts",
        INDEX_BUFFER => "index_buffer",
        VERTEX_BUFFERS => "vertex_buffers",
        TARGETS => "targets",
        CLEAR_RTV => "clear_rtv",
        CLEAR_DSV => "clear_dsv",
        COPY_TEXTURE => "copy_texture",
        EXTERNAL => "external",
        _ => "other",
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// Submitted to `queue::behind` or waited on by `for_external`: prioritize in `READY`.
    priority: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// An `Arc<Recording>` is currently queued inside [`READY`].
    queued: bool,
    /// A worker or cooperative helper is actively translating chunks right now.
    active: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            priority: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates all pending chunks while caller holds `inner.active == true`.
    fn drain_active(&self, helper: bool) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.active = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    return;
                };
                if inner.back == 0 {
                    #[cfg(feature = "diagnostics")]
                    let bl_t0 = std::time::Instant::now();
                    inner.back = back_list(self.kind) as usize;
                    #[cfg(feature = "diagnostics")]
                    THIN_BACK_LIST_NS.fetch_add(bl_t0.elapsed().as_nanos() as u64, Relaxed);
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            let us = began.elapsed().as_micros() as u64;
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(us, Relaxed);
            if helper {
                HELP_STATS[0].fetch_add(1, Relaxed);
                HELP_STATS[1].fetch_add(us, Relaxed);
            }
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
            }
        }
    }

    /// Worker entry point after popping this recording from [`READY`].
    fn run(&self) {
        {
            let mut inner = held(&self.inner);
            inner.queued = false;
            if inner.active || inner.chunks.is_empty() {
                return;
            }
            inner.active = true;
        }
        self.drain_active(false);
    }

    /// Cooperatively steals and translates this recording when `victory-submit`
    /// is blocked on it and no worker has claimed it yet. Returns `true` if work
    /// was performed; never blocks waiting on another active worker.
    pub(crate) fn try_help(&self) -> bool {
        if !help_enabled() || self.done() {
            return false;
        }
        {
            let mut inner = held(&self.inner);
            if inner.active || inner.chunks.is_empty() {
                return false;
            }
            inner.active = true;
        }
        self.drain_active(true);
        crate::host::flush_retired();
        true
    }

    /// Translates at most ONE pending chunk of `self` while `victory-submit` is
    /// waiting on `VICTORY_THIN`, then releases `active` and re-queues if more
    /// chunks remain so `victory-submit` immediately notices ready submissions.
    fn try_help_one_chunk(self: &Arc<Self>) -> bool {
        let (chunk, back) = {
            let mut inner = held(&self.inner);
            inner.queued = false;
            if inner.active {
                return false;
            }
            let Some(chunk) = inner.chunks.pop_front() else {
                return false;
            };
            inner.active = true;
            if inner.back == 0 {
                #[cfg(feature = "diagnostics")]
                let bl_t0 = std::time::Instant::now();
                inner.back = back_list(self.kind) as usize;
                #[cfg(feature = "diagnostics")]
                THIN_BACK_LIST_NS.fetch_add(bl_t0.elapsed().as_nanos() as u64, Relaxed);
            }
            (chunk, inner.back as This)
        };
        let began = std::time::Instant::now();
        let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
        let us = began.elapsed().as_micros() as u64;
        STATS[0].fetch_add(calls, Relaxed);
        STATS[1].fetch_add(us, Relaxed);
        HELP_STATS[0].fetch_add(1, Relaxed);
        HELP_STATS[1].fetch_add(us, Relaxed);
        let (requeue, urgent) = {
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                inner.active = false;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
                (false, false)
            } else {
                inner.active = false;
                if inner.waiting_for_back {
                    self.moved.notify_all();
                }
                if !inner.chunks.is_empty() && !inner.queued {
                    inner.queued = true;
                    (true, self.priority.load(Acquire))
                } else {
                    (false, false)
                }
            }
        };
        if requeue {
            held(&READY).push(Arc::clone(self), urgent);
            WORK.notify_one();
        }
        crate::host::flush_retired();
        true
    }
}

/// Pops one unclaimed urgent (already-submitted) recording from [`READY`] and
/// translates a single chunk on `victory-submit` while blocked on `VICTORY_THIN`.
/// Never steals speculative `normal` chunks so `victory-submit` stays responsive
/// when the blocking recording finishes.
pub(crate) fn try_help_any_chunk() -> bool {
    if !help_enabled() || !submit_steal_enabled() {
        return false;
    }
    for _ in 0..4 {
        let Some(rec) = held(&READY).pop_urgent() else {
            return false;
        };
        if rec.try_help_one_chunk() {
            return true;
        }
    }
    false
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed (`host: None` until its `RESET` acquires an
/// already-open list from [`super::fresh_list`]).
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::boxed_back(kind)).cast_const().cast()
}

fn default_thin_threads() -> usize {
    // Pair 1 list worker per non-submit physical core (`7` workers on 8C/16T
    // 7800X3D, steered onto SMT siblings `LP 1,3,5,7,9,11,13`).
    crate::cores::physical_core_count().saturating_sub(1).clamp(2, 8)
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(default_thin_threads)
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::cores::steer_worker_smt_sibling(i);
            crate::queue::no_drain_here();
            crate::host::retire_in_batches();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
                // Hand over retired resources before the worker may sleep.
                crate::host::flush_retired();
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out). Promotes submitted recordings to the urgent queue ahead of unsubmitted
/// speculative chunks.
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            if let Some(rec) = &front.recording {
                rec.priority.store(true, Release);
            }
            front.close();
            front.submitted = true;
            if let Some(rec) = &front.recording
                && !rec.done()
                && held(&READY).promote(rec)
            {
                WORK.notify_one();
            }
            front.recording.clone()
        })
        .collect()
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let help_chunks = HELP_STATS[0].swap(0, Relaxed) as f64 / frames;
    let help_ms = HELP_STATS[1].swap(0, Relaxed) as f64 / 1000.0 / frames;
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces (submit-helped {:.1} in {:.2} ms); left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        help_chunks,
        help_ms,
        s[3]
    );
    #[cfg(feature = "diagnostics")]
    {
        let mut ops: Vec<(u64, u64, usize)> = (0..64)
            .filter_map(|i| {
                let ns = THIN_OP_NS[i].swap(0, Relaxed);
                let cnt = THIN_OP_CNT[i].swap(0, Relaxed);
                (cnt > 0).then_some((ns, cnt, i))
            })
            .collect();
        ops.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let top: Vec<String> = ops
            .into_iter()
            .take(14)
            .map(|(ns, cnt, i)| {
                format!(
                    "{}={:.2}ms({:.0}x,{:.2}us)",
                    op_name(i as u64),
                    ns as f64 / 1e6 / frames,
                    cnt as f64 / frames,
                    ns as f64 / 1e3 / cnt.max(1) as f64
                )
            })
            .collect();
        let bl_ms = THIN_BACK_LIST_NS.swap(0, Relaxed) as f64 / 1e6 / frames;
        tracing::info!(
            "VICTORY_THIN opcode breakdown (all threads/frame, back_list={:.2}ms): {}",
            bl_ms,
            top.join(" ")
        );
    }
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    if let Some(rec) = &front.recording {
        rec.priority.store(true, Release);
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    if held(&READY).promote(recording) {
        WORK.notify_one();
    }
    let mut inner = held(&recording.inner);
    if inner.active || !inner.chunks.is_empty() {
        inner.waiting_for_back = true;
        inner = recording
            .moved
            .wait_while(inner, |i| i.active || !i.chunks.is_empty())
            .unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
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
    let front = front(this);
    if front.closed || front.recording.is_none() {
        tracing::warn!(size, alignment, closed = front.closed, recording = front.recording.is_some(), "upload memory asked of a list that is not recording: none given");
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
#[inline]
fn wait_kind_bits(kind: crate::host::narrow::WaitKind) -> u32 {
    match kind {
        crate::host::narrow::WaitKind::GraphicsAll => 0,
        crate::host::narrow::WaitKind::ComputeOnly => 1,
        crate::host::narrow::WaitKind::GraphicsUav => 2,
    }
}

#[inline]
fn wait_kind_from_bits(bits: u32) -> crate::host::narrow::WaitKind {
    match bits & 3 {
        1 => crate::host::narrow::WaitKind::ComputeOnly,
        2 => crate::host::narrow::WaitKind::GraphicsUav,
        _ => crate::host::narrow::WaitKind::GraphicsAll,
    }
}

pub(super) fn pack_barrier_groups(count: u32, skip: bool) -> u64 {
    u64::from(count) | (u64::from(skip) << 32)
}

pub(super) fn pack_barrier_groups_global(
    count: u32,
    kind: crate::host::narrow::WaitKind,
) -> u64 {
    let tag = wait_kind_bits(kind) << 12;
    u64::from(count) | (u64::from(tag) << 32)
}

pub(super) fn pack_barrier_groups_textures_scoped(
    count: u32,
    tex_len: u8,
    kind: crate::host::narrow::WaitKind,
) -> u64 {
    let tag = (2 + u32::from(tex_len)) | (wait_kind_bits(kind) << 12);
    u64::from(count) | (u64::from(tag) << 32)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn pack_barrier_groups_targeted(count: u32, tex_len: u8, buf_len: u8) -> u64 {
    let tag = 0x1_0000u32 | u32::from(tex_len) | (u32::from(buf_len) << 8);
    u64::from(count) | (u64::from(tag) << 32)
}

pub(super) fn pack_barrier_groups_targeted_scoped(
    count: u32,
    tex_len: u8,
    buf_len: u8,
    kind: crate::host::narrow::WaitKind,
) -> u64 {
    let tag = 0x1_0000u32
        | u32::from(tex_len)
        | (u32::from(buf_len) << 8)
        | (wait_kind_bits(kind) << 24);
    u64::from(count) | (u64::from(tag) << 32)
}

pub(super) fn unpack_barrier_groups_targeted(tag: u32) -> Option<(usize, usize)> {
    (tag >= 0x1_0000).then(|| ((tag & 0xff) as usize, ((tag >> 8) & 0xff) as usize))
}

pub(super) fn encode_thin_buffer_barrier(b: &super::ThinBufferBarrier) -> [u64; 5] {
    [
        b.raw_resource,
        b.offset,
        b.size,
        u64::from(b.sync_before) | (u64::from(b.sync_after) << 32),
        u64::from(b.access_before) | (u64::from(b.access_after) << 32),
    ]
}

pub(super) fn decode_thin_buffer_barrier(words: &[u64]) -> super::ThinBufferBarrier {
    super::ThinBufferBarrier {
        raw_resource: words[0],
        offset: words[1],
        size: words[2],
        sync_before: words[3] as u32,
        sync_after: (words[3] >> 32) as u32,
        access_before: words[4] as u32,
        access_after: (words[4] >> 32) as u32,
    }
}

#[cfg(test)]
pub(super) fn unpack_barrier_groups(packed: u64) -> (u32, bool) {
    (packed as u32, (packed >> 32) == 1)
}

pub(super) fn unpack_barrier_groups_tag(packed: u64) -> (u32, u32) {
    (packed as u32, (packed >> 32) as u32)
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    if count == 0 {
        front(this).put(BARRIER_GROUPS, &[pack_barrier_groups(0, true)]);
        return;
    }
    if !super::native_barriers() {
        front(this).put(BARRIER_GROUPS, &[pack_barrier_groups(count, false)]);
        return;
    }
    let (sync, kind) = super::scan_barrier_groups_thin(count, groups);
    match sync {
        super::ThinBarrierSync::Skip => {
            front(this).put(BARRIER_GROUPS, &[pack_barrier_groups(count, true)]);
        }
        super::ThinBarrierSync::Global => {
            front(this).put(BARRIER_GROUPS, &[pack_barrier_groups_global(count, kind)]);
        }
        super::ThinBarrierSync::Textures { len, handles } => {
            let n = usize::from(len);
            let mut words = [0u64; 17];
            words[0] = pack_barrier_groups_textures_scoped(count, len, kind);
            words[1..1 + n].copy_from_slice(&handles[..n]);
            front(this).put(BARRIER_GROUPS, &words[..1 + n]);
        }
        super::ThinBarrierSync::Targeted {
            tex_len,
            textures,
            buf_len,
            buffers,
        } => {
            let tn = usize::from(tex_len);
            let bn = usize::from(buf_len);
            let mut words = [0u64; 1 + 16 + super::MAX_THIN_BUF_BARRIERS * 5];
            words[0] = pack_barrier_groups_targeted_scoped(count, tex_len, buf_len, kind);
            words[1..1 + tn].copy_from_slice(&textures[..tn]);
            for (i, item) in buffers[..bn].iter().enumerate() {
                let dst = 1 + tn + i * 5;
                words[dst..dst + 5].copy_from_slice(&encode_thin_buffer_barrier(item));
            }
            front(this).put(BARRIER_GROUPS, &words[..1 + tn + bn * 5]);
        }
    }
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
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

#[inline]
fn binds_only(op: u64) -> bool {
    op == Plain::TOPOLOGY as u64
        || op == Plain::STENCIL_REF as u64
        || op == Plain::DEPTH_BOUNDS as u64
        || op == Plain::COMPUTE_TABLE as u64
        || op == Plain::GRAPHICS_TABLE as u64
        || op == Plain::COMPUTE_CONSTANT as u64
        || op == Plain::GRAPHICS_CONSTANT as u64
        || op == Plain::COMPUTE_VIEW as u64
        || op == Plain::GRAPHICS_VIEW as u64
        || op == Plain::SET_PIPELINE as u64
        || matches!(
            op,
            VIEWPORTS
                | SCISSORS
                | BLEND_FACTOR
                | HEAPS
                | COMPUTE_CONSTANTS
                | GRAPHICS_CONSTANTS
                | INDEX_BUFFER
                | VERTEX_BUFFERS
        )
}

#[inline]
fn waits(op: u64) -> bool {
    op == BARRIER || op == BARRIER_GROUPS || op == Plain::SYNC as u64
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    struct Quiet;
    impl Drop for Quiet {
        fn drop(&mut self) {
            super::QUIET.set(None);
        }
    }
    let _quiet = super::wait_share().then(|| {
        super::QUIET.set(Some(0));
        Quiet
    });
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == EXTERNAL || (!binds_only(op) && !waits(op)) {
            super::QUIET.with(|q| {
                if q.get().is_some() {
                    q.set(Some(0));
                }
            });
        }
        #[cfg(feature = "diagnostics")]
        let op_t0 = std::time::Instant::now();
        let handled_early = if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            true
        } else if op == EXTERNAL {
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            if !skip {
                super::run_external(list, work);
            }
            true
        } else if skip && op != CLOSE && op != RESET {
            true
        } else {
            run_plain(op, list, w)
        };
        if !handled_early {
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let (count, tag) = unpack_barrier_groups_tag(w.first().copied().unwrap_or(0));
                if let Some((tex_len, buf_len)) = unpack_barrier_groups_targeted(tag) {
                    let kind = wait_kind_from_bits(tag >> 24);
                    let needed = 1 + tex_len + buf_len * 5;
                    if tex_len <= 16
                        && buf_len <= super::MAX_THIN_BUF_BARRIERS
                        && w.len() >= needed
                    {
                        let mut bufs =
                            [super::ThinBufferBarrier::default(); super::MAX_THIN_BUF_BARRIERS];
                        for (i, slot) in bufs[..buf_len].iter_mut().enumerate() {
                            let from = 1 + tex_len + i * 5;
                            *slot = decode_thin_buffer_barrier(&w[from..from + 5]);
                        }
                        super::barrier_groups_targeted(
                            list,
                            count,
                            &w[1..1 + tex_len],
                            &bufs[..buf_len],
                            kind,
                        );
                    } else {
                        super::barrier_groups_known(list, count, true, kind);
                    }
                } else {
                    let kind = wait_kind_from_bits(tag >> 12);
                    match tag & 0x0fff {
                        1 => super::barrier_groups_known(list, count, false, kind),
                        t if t >= 2 => {
                            let tex_len = (t as usize - 2).min(w.len().saturating_sub(1));
                            super::barrier_groups_textures(list, count, &w[1..1 + tex_len], kind);
                        }
                        _ => super::barrier_groups_known(list, count, true, kind),
                    }
                }
            }
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
        }
        #[cfg(feature = "diagnostics")]
        {
            let slot = (op as usize).min(63);
            THIN_OP_NS[slot].fetch_add(op_t0.elapsed().as_nanos() as u64, Relaxed);
            THIN_OP_CNT[slot].fetch_add(1, Relaxed);
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(slot.as_ptr() as u64)[1], 99);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn wait_kind_packs_and_unpacks_cleanly_across_global_textures_and_targeted_tags() {
        use crate::host::narrow::WaitKind;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        };

        assert_eq!(
            super::super::enhanced_barrier::barrier_wait_kind(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
                    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            ),
            WaitKind::ComputeOnly
        );
        assert_eq!(
            super::super::enhanced_barrier::barrier_wait_kind(
                D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            ),
            WaitKind::GraphicsUav
        );
        assert_eq!(
            super::super::enhanced_barrier::barrier_wait_kind(
                D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            ),
            WaitKind::GraphicsAll
        );

        for kind in [WaitKind::GraphicsAll, WaitKind::ComputeOnly, WaitKind::GraphicsUav] {
            let (c, g_tag) = unpack_barrier_groups_tag(pack_barrier_groups_global(3, kind));
            assert_eq!((c, g_tag & 0x0fff, wait_kind_from_bits(g_tag >> 12)), (3, 0, kind));

            let (c, t_tag) = unpack_barrier_groups_tag(pack_barrier_groups_textures_scoped(4, 5, kind));
            assert_eq!((c, t_tag & 0x0fff, wait_kind_from_bits(t_tag >> 12)), (4, 7, kind));

            let (c, m_tag) = unpack_barrier_groups_tag(pack_barrier_groups_targeted_scoped(9, 2, 3, kind));
            assert_eq!(c, 9);
            assert_eq!(unpack_barrier_groups_targeted(m_tag), Some((2, 3)));
            assert_eq!(wait_kind_from_bits(m_tag >> 24), kind);
        }
    }

    #[test]
    fn ready_queue_prioritizes_urgent_and_promotes_submitted_recordings() {
        let mut q = ReadyQueue::new();
        let r1 = Arc::new(Recording::new(0));
        let r2 = Arc::new(Recording::new(0));
        let r3 = Arc::new(Recording::new(0));

        q.push(r1.clone(), false);
        q.push(r2.clone(), false);
        q.push(r3.clone(), true);

        // Urgent recording pops ahead of normal ones.
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &r3));
        // Promoting `r2` from `normal` moves it ahead of `r1`.
        assert!(q.promote(&r2));
        assert!(!q.promote(&r2));
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &r2));
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &r1));
        assert!(q.pop().is_none());
    }

    #[test]
    fn recording_try_help_skips_active_or_empty_and_preserves_mutual_exclusion() {
        let r = Arc::new(Recording::new(0));
        // Empty recording: `try_help` returns false without touching `active`.
        assert!(!r.try_help());
        assert!(!held(&r.inner).active);

        // Recording marked active by a worker: `try_help` refuses to run concurrently.
        {
            let mut inner = held(&r.inner);
            inner.chunks.push_back(vec![CLOSE]);
            inner.active = true;
        }
        assert!(!r.try_help());
        {
            let mut inner = held(&r.inner);
            inner.active = false;
            inner.chunks.clear();
        }
    }
}
