//! Phase 10 — Explicit Multi-Queue Execution Architecture & Overlap Profiler.
//!
//! Replaces implicit single-queue FIFO ordering assumptions with explicit
//! per-engine fence timelines (`Direct`, `Compute`, `Copy`), engine-aware
//! completion tokens (`EngineToken`, `FencePoint`), deduplicated cross-queue
//! GPU `Signal`/`Wait` synchronization, per-engine command-list pools,
//! subrange-precise buffer + texture resource ownership tracking (RAW/WAR/WAW,
//! aliases, indirect arguments, bindless fallback), queue-aware flight landing
//! and bottom-of-pipe completion, and live per-title-queue overlap profiling.
//!
//! Switches (all independently controllable):
//! - `VICTORY_P10_ASYNC_COMPARE=1`: offload `CardPlan` `CARD_COMPARE` compute
//!   passes onto a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue timeline
//!   with explicit `Direct -> Compute` waits, subrange-precise `Compute -> Direct`
//!   WAR waits, and multi-engine `FencePoint` landing in `victory-relay`.
//! - `VICTORY_P10_STRICT_WAIT=1`: debug/bisect knob forcing whole-engine
//!   `Direct -> Compute` wait instead of subrange WAR tracking.
//! - `VICTORY_P10_PROFILE=1`: enable live per-title-queue (`Direct kind=0`,
//!   `Compute kind=2`, `Copy kind=3`) submission/list/hazard/overlap profiling
//!   and GPU timestamp tagging for `kind=2` compute lists (zero overhead when off).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::{CardRange, Host, HostList, Prelude, fail};

/// Graphics-only `D3D12_RESOURCE_STATES` bits illegal on a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list or queue.
pub(crate) const COMPUTE_ILLEGAL_STATES: u32 =
    0x1 | 0x2 | 0x4 | 0x10 | 0x20 | 0x80 | 0x100 | 0x1000 | 0x2000 | 0x100_0000;

/// Maps a D3D12 resource state mask to a compute-queue-legal equivalent by
/// stripping `PIXEL_SHADER_RESOURCE` (`0x80` -> `0x40` when `0x40` is present),
/// returning `None` if any remaining graphics-only bit requires a `DIRECT` bridge.
#[inline]
pub(crate) const fn compute_legal_state(state: u32) -> Option<u32> {
    let mut s = state;
    if (s & 0x80) != 0 {
        s = (s & !0x80) | 0x40;
    }
    if (s & COMPUTE_ILLEGAL_STATES) != 0 {
        None
    } else {
        Some(s)
    }
}

/// Maps an Enhanced Barrier `D3D12_BARRIER_SYNC` mask to a compute-queue-legal
/// mask (`ALL_SHADING` -> `COMPUTE_SHADING`, stripping graphics-only sync bits).
#[allow(dead_code)]
#[inline]
pub(crate) fn compute_safe_enhanced_sync(sync: D3D12_BARRIER_SYNC) -> D3D12_BARRIER_SYNC {
    let raw = sync.0;
    let graphics_only = D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
        | D3D12_BARRIER_SYNC_RENDER_TARGET.0
        | D3D12_BARRIER_SYNC_RESOLVE.0;
    if raw == D3D12_BARRIER_SYNC_ALL_SHADING.0 {
        return D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    }
    let cleaned = raw & !graphics_only;
    if (raw & graphics_only) != 0 {
        D3D12_BARRIER_SYNC(cleaned | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0)
    } else {
        D3D12_BARRIER_SYNC(cleaned)
    }
}

/// Whether async-compute `CARD_COMPARE` offload is active
/// (default ON unless `VICTORY_P10_ASYNC_COMPARE=0`; `VICTORY_AB` override first).
#[inline]
pub(crate) fn async_compare_on() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_P10_ASYNC_COMPARE") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_P10_ASYNC_COMPARE").is_none_or(|v| v != "0"))
}

/// Debug/bisect switch forcing whole-engine `Direct` wait on `AsyncCompute`
/// instead of subrange-precise WAR dependency waits (`VICTORY_P10_STRICT_WAIT=1`).
#[inline]
fn strict_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_P10_STRICT_WAIT").is_some_and(|v| v == "1"))
}

/// Whether per-title-queue overlap & hazard profiling is enabled (`VICTORY_P10_PROFILE=1`).
#[inline]
pub(crate) fn profile_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_P10_PROFILE").is_some_and(|v| v == "1"))
}

/// Physical D3D12 hardware command engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum EngineKind {
    Direct = 0,
    Compute = 1,
    Copy = 2,
}

impl EngineKind {
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn list_type(self) -> D3D12_COMMAND_LIST_TYPE {
        match self {
            EngineKind::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
            EngineKind::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
            EngineKind::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
        }
    }
}

/// Engine-aware GPU completion token. `value == 0` represents an already-met token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EngineToken {
    pub(crate) engine: EngineKind,
    pub(crate) value: u64,
}

#[allow(dead_code)]
impl EngineToken {
    pub(crate) const NONE: Self = Self {
        engine: EngineKind::Direct,
        value: 0,
    };

    #[inline]
    pub(crate) const fn direct(value: u64) -> Self {
        Self {
            engine: EngineKind::Direct,
            value,
        }
    }

    #[inline]
    pub(crate) const fn compute(value: u64) -> Self {
        Self {
            engine: EngineKind::Compute,
            value,
        }
    }

    #[inline]
    pub(crate) const fn copy(value: u64) -> Self {
        Self {
            engine: EngineKind::Copy,
            value,
        }
    }

    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.value == 0
    }
}

/// Multi-engine monotonic completion watermark across `Direct`, `Compute`, and `Copy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FencePoint {
    pub(crate) direct: u64,
    pub(crate) compute: u64,
    pub(crate) copy: u64,
}

#[allow(dead_code)]
impl FencePoint {
    pub(crate) const ZERO: Self = Self {
        direct: 0,
        compute: 0,
        copy: 0,
    };

    #[inline]
    pub(crate) const fn direct_only(direct: u64) -> Self {
        Self {
            direct,
            compute: 0,
            copy: 0,
        }
    }

    #[inline]
    pub(crate) const fn get(self, engine: EngineKind) -> u64 {
        match engine {
            EngineKind::Direct => self.direct,
            EngineKind::Compute => self.compute,
            EngineKind::Copy => self.copy,
        }
    }

    #[inline]
    pub(crate) fn advance(&mut self, token: EngineToken) {
        match token.engine {
            EngineKind::Direct => self.direct = self.direct.max(token.value),
            EngineKind::Compute => self.compute = self.compute.max(token.value),
            EngineKind::Copy => self.copy = self.copy.max(token.value),
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: FencePoint) {
        self.direct = self.direct.max(other.direct);
        self.compute = self.compute.max(other.compute);
        self.copy = self.copy.max(other.copy);
    }

    #[inline]
    pub(crate) const fn is_satisfied_by(self, completed: FencePoint) -> bool {
        completed.direct >= self.direct
            && completed.compute >= self.compute
            && completed.copy >= self.copy
    }

    /// Returns the first engine token in `self` not yet satisfied by `completed`.
    #[inline]
    pub(crate) const fn blocking_token(self, completed: FencePoint) -> Option<EngineToken> {
        if completed.direct < self.direct {
            Some(EngineToken::direct(self.direct))
        } else if completed.compute < self.compute {
            Some(EngineToken::compute(self.compute))
        } else if completed.copy < self.copy {
            Some(EngineToken::copy(self.copy))
        } else {
            None
        }
    }
}

/// How many leading entries in `LINE` can be landed given `completed` multi-engine
/// fence values: everything before the first flight whose `FencePoint` is not yet
/// satisfied across all contributing engines. Bottom-of-pipe writes and signals
/// (`None`) behind a flight never land before their flight.
pub(crate) fn landable_points(line: &[Option<FencePoint>], completed: FencePoint) -> usize {
    line.iter()
        .position(|p| p.is_some_and(|fp| !fp.is_satisfied_by(completed)))
        .unwrap_or(line.len())
}

/// Independent hardware D3D12 command queue + monotonic fence timeline.
pub(crate) struct QueueTimeline {
    kind: EngineKind,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    event: HANDLE,
    next_value: AtomicU64,
    signalled: AtomicU64,
    /// Highest fence value per producer engine already passed to `self.queue.Wait`.
    waited_on: [AtomicU64; 3],
}

// SAFETY: D3D12 queues and fences are free-threaded; CPU wait uses `self.event`
// serialized or thread-local caller events.
unsafe impl Send for QueueTimeline {}
unsafe impl Sync for QueueTimeline {}

impl Drop for QueueTimeline {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: handle owned by this timeline.
            let _ = unsafe { CloseHandle(self.event) };
        }
    }
}

#[allow(dead_code)]
impl QueueTimeline {
    pub(crate) fn new(
        device: &ID3D12Device,
        kind: EngineKind,
        priority: D3D12_COMMAND_QUEUE_PRIORITY,
    ) -> windows::core::Result<Self> {
        // SAFETY: plain D3D12 object creation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind.list_type(),
                Priority: priority.0,
                ..Default::default()
            })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Self {
                kind,
                queue,
                fence,
                event,
                next_value: AtomicU64::new(0),
                signalled: AtomicU64::new(0),
                waited_on: [const { AtomicU64::new(0) }; 3],
            })
        }
    }

    #[inline]
    pub(crate) fn kind(&self) -> EngineKind {
        self.kind
    }

    #[inline]
    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    #[inline]
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    #[inline]
    pub(crate) fn allocate_value(&self) -> u64 {
        self.next_value.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[inline]
    pub(crate) fn signalled(&self) -> u64 {
        self.signalled.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn completed(&self) -> u64 {
        // SAFETY: free-threaded fence query.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Emits a deduplicated GPU-side `ID3D12CommandQueue::Wait` on `producer_fence`
    /// unless already waited on or already completed on GPU.
    pub(crate) fn wait_on_raw(
        &self,
        producer_kind: EngineKind,
        producer_fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<bool> {
        if value == 0 || producer_kind == self.kind {
            return Ok(false);
        }
        let slot = &self.waited_on[producer_kind.index()];
        if slot.load(Ordering::Acquire) >= value {
            return Ok(false);
        }
        // SAFETY: free-threaded fence query + queue Wait.
        let done = unsafe { producer_fence.GetCompletedValue() };
        if done != u64::MAX && done >= value {
            slot.fetch_max(value, Ordering::AcqRel);
            return Ok(false);
        }
        unsafe { self.queue.Wait(producer_fence, value)? };
        slot.fetch_max(value, Ordering::AcqRel);
        Ok(true)
    }

    /// Executes `lists` on this queue and signals `value` on this timeline's fence.
    pub(crate) fn execute_and_signal(
        &self,
        lists: &[Option<ID3D12CommandList>],
        value: u64,
    ) -> windows::core::Result<EngineToken> {
        // SAFETY: caller passes closed command lists of matching `self.kind.list_type()`.
        unsafe {
            if !lists.is_empty() {
                self.queue.ExecuteCommandLists(lists);
            }
            self.queue.Signal(&self.fence, value)?;
        }
        self.signalled.fetch_max(value, Ordering::AcqRel);
        Ok(EngineToken {
            engine: self.kind,
            value,
        })
    }

    /// Waits on CPU until `self.fence` reaches `value` using `event`.
    pub(crate) fn wait_cpu_with_event(&self, value: u64, event: HANDLE) -> windows::core::Result<()> {
        if value == 0 {
            return Ok(());
        }
        let done = self.completed();
        if done == u64::MAX || done >= value {
            return Ok(());
        }
        // SAFETY: valid fence and event handle.
        unsafe {
            self.fence.SetEventOnCompletion(value, event)?;
            WaitForSingleObject(event, INFINITE);
        }
        Ok(())
    }

    /// Waits on CPU until all work signalled so far on this engine finishes.
    pub(crate) fn wait_idle_cpu(&self) {
        let target = self.signalled();
        if target == 0 {
            return;
        }
        let _ = self.wait_cpu_with_event(target, self.event);
    }
}

/// Per-engine command-list pool strictly matching `D3D12_COMMAND_LIST_TYPE` and
/// gated by that engine's own completed fence value.
pub(crate) struct EngineListPool {
    kind: EngineKind,
    free: Mutex<VecDeque<(u64, Prelude)>>,
    max_kept: usize,
}

// SAFETY: D3D12 command allocators and lists are free-threaded; entries are
// only reused after their engine fence completes.
unsafe impl Send for EngineListPool {}
unsafe impl Sync for EngineListPool {}

impl EngineListPool {
    pub(crate) fn new(kind: EngineKind, max_kept: usize) -> Self {
        Self {
            kind,
            free: Mutex::new(VecDeque::new()),
            max_kept,
        }
    }

    /// Acquires a closed `(allocator, list)` ready for `Reset()`, reusing one
    /// whose `done_value` has completed on `timeline` or creating a new pair.
    pub(crate) fn acquire(
        &self,
        device: &ID3D12Device,
        timeline: &QueueTimeline,
    ) -> windows::core::Result<Prelude> {
        let completed = timeline.completed();
        if completed != u64::MAX {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if free.front().is_some_and(|(done, _)| completed >= *done) {
                if let Some((_, prelude)) = free.pop_front() {
                    return Ok(prelude);
                }
            }
        }
        let list_type = self.kind.list_type();
        // SAFETY: plain D3D12 allocator + list creation for exact engine type.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, list_type, &allocator, None)?;
            list.Close()?;
            Ok((allocator, list))
        }
    }

    /// Returns a command list + allocator to the pool tagged with `done_value`
    /// on this engine's timeline.
    pub(crate) fn release(&self, done_value: u64, prelude: Prelude) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < self.max_kept {
            free.push_back((done_value, prelude));
        }
    }
}

/// One buffer access interval `[start, end)` on `shadow_key`.
/// Conservative whole-buffer / unsized / bindless access uses `[0, u64::MAX)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferAccess {
    pub(crate) shadow_key: usize,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) write: bool,
}

#[allow(dead_code)]
impl BufferAccess {
    #[inline]
    pub(crate) const fn read(shadow_key: usize, start: u64, end: u64) -> Self {
        Self {
            shadow_key,
            start,
            end,
            write: false,
        }
    }

    #[inline]
    pub(crate) const fn write(shadow_key: usize, start: u64, end: u64) -> Self {
        Self {
            shadow_key,
            start,
            end,
            write: true,
        }
    }

    #[inline]
    pub(crate) const fn whole_write(shadow_key: usize) -> Self {
        Self {
            shadow_key,
            start: 0,
            end: u64::MAX,
            write: true,
        }
    }

    #[inline]
    pub(crate) const fn overlaps(self, start: u64, end: u64) -> bool {
        self.start < end && start < self.end
    }
}

/// One texture access on `tex_key` with required D3D12 resource state.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureAccess {
    pub(crate) tex_key: usize,
    pub(crate) state: u32,
    pub(crate) write: bool,
}

/// Queue ownership state of a tracked `HostTexture`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum TextureOwner {
    #[default]
    Common,
    Direct,
    Compute,
    Copy,
}

#[derive(Clone, Copy, Debug)]
struct IntervalRecord {
    start: u64,
    end: u64,
    write: bool,
    token: EngineToken,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
struct TextureRecord {
    owner: TextureOwner,
    state: u32,
    last_write: Option<EngineToken>,
    last_reads: FencePoint,
}

const MAX_INTERVALS_PER_BUFFER: usize = 64;

/// Explicit dependency-aware resource ownership & subrange hazard tracker.
///
/// Tracks RAW (`write -> read`), WAR (`read -> write`), WAW (`write -> write`),
/// conservative whole-buffer/bindless intervals (`[0, u64::MAX)`), and texture
/// queue ownership + `DIRECT -> COMMON` bridge requirements.
#[derive(Default)]
pub(crate) struct ResourceOwnershipTracker {
    buffers: HashMap<usize, Vec<IntervalRecord>>,
    #[allow(dead_code)]
    textures: HashMap<usize, TextureRecord>,
}

impl ResourceOwnershipTracker {
    /// Computes the exact cross-engine `FencePoint` that `engine` must wait on
    /// before executing `ops`, without mutating ownership yet.
    pub(crate) fn query_buffer_waits(
        &self,
        engine: EngineKind,
        ops: &[BufferAccess],
        completed: FencePoint,
    ) -> FencePoint {
        let mut wait = FencePoint::ZERO;
        for &op in ops {
            if op.start >= op.end {
                continue;
            }
            let Some(records) = self.buffers.get(&op.shadow_key) else {
                continue;
            };
            for rec in records {
                if rec.token.engine == engine || rec.token.value == 0 {
                    continue;
                }
                if completed.get(rec.token.engine) >= rec.token.value {
                    continue;
                }
                if !op.overlaps(rec.start, rec.end) {
                    continue;
                }
                // RAW (rec.write && !op.write), WAR (!rec.write && op.write), WAW (rec.write && op.write).
                if rec.write || op.write {
                    wait.advance(rec.token);
                }
            }
        }
        wait
    }

    /// Computes required cross-engine `FencePoint` waits for `ops` on `engine`
    /// and records `ops` as owned/accessed at `token`.
    pub(crate) fn schedule_buffer_ops(
        &mut self,
        engine: EngineKind,
        token: EngineToken,
        ops: &[BufferAccess],
        completed: FencePoint,
    ) -> FencePoint {
        let wait = self.query_buffer_waits(engine, ops, completed);
        for &op in ops {
            if op.start >= op.end {
                continue;
            }
            let list = self.buffers.entry(op.shadow_key).or_default();
            // Prune entries already completed on GPU to keep scans tiny.
            list.retain(|r| completed.get(r.token.engine) < r.token.value);
            // If an identical engine+mode+range already exists, bump its token in place.
            if let Some(existing) = list
                .iter_mut()
                .find(|r| r.token.engine == engine && r.write == op.write && r.start == op.start && r.end == op.end)
            {
                existing.token.value = existing.token.value.max(token.value);
                continue;
            }
            if list.len() >= MAX_INTERVALS_PER_BUFFER {
                // Coalesce conservatively by (engine, write) to stay bounded and safe.
                let mut merged: Vec<IntervalRecord> = Vec::with_capacity(6);
                for r in list.drain(..) {
                    if let Some(m) = merged
                        .iter_mut()
                        .find(|m| m.token.engine == r.token.engine && m.write == r.write)
                    {
                        m.start = m.start.min(r.start);
                        m.end = m.end.max(r.end);
                        m.token.value = m.token.value.max(r.token.value);
                    } else {
                        merged.push(r);
                    }
                }
                *list = merged;
            }
            list.push(IntervalRecord {
                start: op.start,
                end: op.end,
                write: op.write,
                token,
            });
        }
        wait
    }

    /// Computes required cross-engine `FencePoint` waits and the exact list of
    /// `tex_key`s needing a `DIRECT -> COMMON` bridge transition before `engine`
    /// executes `ops`, then records the new ownership at `token`.
    #[allow(dead_code)]
    pub(crate) fn schedule_texture_ops(
        &mut self,
        engine: EngineKind,
        token: EngineToken,
        ops: &[TextureAccess],
        completed: FencePoint,
    ) -> (FencePoint, Vec<usize>) {
        let mut wait = FencePoint::ZERO;
        let mut bridges = Vec::new();
        let target_owner = match engine {
            EngineKind::Direct => TextureOwner::Direct,
            EngineKind::Compute => TextureOwner::Compute,
            EngineKind::Copy => TextureOwner::Copy,
        };
        for &op in ops {
            let rec = self.textures.entry(op.tex_key).or_default();
            if let Some(lw) = rec.last_write {
                if lw.engine != engine && completed.get(lw.engine) < lw.value {
                    wait.advance(lw);
                }
            }
            if op.write {
                for other in [EngineKind::Direct, EngineKind::Compute, EngineKind::Copy] {
                    if other != engine {
                        let rv = rec.last_reads.get(other);
                        if rv != 0 && completed.get(other) < rv {
                            wait.advance(EngineToken { engine: other, value: rv });
                        }
                    }
                }
            }
            if engine == EngineKind::Compute
                && rec.owner == TextureOwner::Direct
                && (rec.state & COMPUTE_ILLEGAL_STATES) != 0
            {
                if !bridges.contains(&op.tex_key) {
                    bridges.push(op.tex_key);
                }
            }
            rec.owner = target_owner;
            rec.state = op.state;
            if op.write {
                rec.last_write = Some(token);
            } else {
                rec.last_reads.advance(token);
            }
        }
        (wait, bridges)
    }

    /// Drops retired buffer interval entries whose tokens have already completed.
    pub(crate) fn retire_completed(&mut self, completed: FencePoint) {
        self.buffers.retain(|_, list| {
            list.retain(|r| completed.get(r.token.engine) < r.token.value);
            !list.is_empty()
        });
    }
}

/// Recorded `CARD_COMPARE` pass ready to execute on the dedicated `AsyncCompute`
/// queue timeline and recycle back to `compute_pool` once its fence completes.
pub(crate) struct AsyncCheck {
    pub(crate) cmd: ID3D12CommandList,
    pub(crate) prelude: Prelude,
    pub(crate) spans: Vec<BufferAccess>,
    pub(crate) token: EngineToken,
}

// SAFETY: D3D12 command lists/allocators are free-threaded; moved exclusively
// from `card_record` -> `send_published` -> `card_done`.
unsafe impl Send for AsyncCheck {}

/// Global Phase 10 multi-queue coordinator lazily initialized when any Phase 10
/// async engine switch is active.
pub(crate) struct MultiQueue {
    compute: QueueTimeline,
    compute_pool: EngineListPool,
    tracker: Mutex<ResourceOwnershipTracker>,
    /// Highest `AsyncCompute` fence already passed to `Host.queue.Wait`.
    direct_waited_compute: AtomicU64,
}

// SAFETY: all fields are thread-safe or Mutex-guarded.
unsafe impl Send for MultiQueue {}
unsafe impl Sync for MultiQueue {}

impl MultiQueue {
    fn create(device: &ID3D12Device) -> Option<Self> {
        let compute = match QueueTimeline::new(
            device,
            EngineKind::Compute,
            D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        ) {
            Ok(q) => q,
            Err(e) => {
                tracing::warn!(error = %e, "Phase 10 async compute queue creation failed; staying on DIRECT");
                return None;
            }
        };
        tracing::info!(
            async_compare = async_compare_on(),
            strict_wait = strict_wait_on(),
            profile = profile_on(),
            "Phase 10 explicit multi-queue engine ready (dedicated COMPUTE timeline + subrange ownership tracker)"
        );
        Some(Self {
            compute,
            compute_pool: EngineListPool::new(EngineKind::Compute, 32),
            tracker: Mutex::new(ResourceOwnershipTracker::default()),
            direct_waited_compute: AtomicU64::new(0),
        })
    }

    fn completed_point(&self, direct_completed: u64) -> FencePoint {
        FencePoint {
            direct: direct_completed,
            compute: self.compute.completed(),
            copy: 0,
        }
    }

    fn direct_wait_compute(&self, direct_queue: &ID3D12CommandQueue, value: u64) {
        if value == 0 {
            return;
        }
        if self.direct_waited_compute.load(Ordering::Acquire) >= value {
            return;
        }
        let done = self.compute.completed();
        if done != u64::MAX && done >= value {
            self.direct_waited_compute.fetch_max(value, Ordering::AcqRel);
            return;
        }
        // SAFETY: live direct queue and compute fence.
        if let Err(e) = unsafe { direct_queue.Wait(self.compute.fence(), value) } {
            fail(format_args!("Phase 10 Direct->Compute Wait failed ({e})"));
        }
        self.direct_waited_compute.fetch_max(value, Ordering::AcqRel);
        STATS[STAT_D_WAIT_C].fetch_add(1, Ordering::Relaxed);
    }
}

static MULTI_QUEUE: OnceLock<Option<MultiQueue>> = OnceLock::new();

#[inline]
pub(crate) fn get_if_init() -> Option<&'static MultiQueue> {
    MULTI_QUEUE.get().and_then(Option::as_ref)
}

pub(crate) fn get_or_init(host: &Host) -> Option<&'static MultiQueue> {
    if !async_compare_on() {
        return None;
    }
    MULTI_QUEUE
        .get_or_init(|| MultiQueue::create(&host.device))
        .as_ref()
}

/// Returns current multi-engine completed `FencePoint` (reads `host.fence` plus
/// any active Phase 10 timelines).
#[inline]
pub(crate) fn completed_point(host: &Host) -> FencePoint {
    // SAFETY: free-threaded fence query.
    let direct = unsafe { host.fence.GetCompletedValue() };
    let compute = get_if_init().map_or(0, |mq| mq.compute.completed());
    FencePoint {
        direct,
        compute,
        copy: 0,
    }
}

/// Waits on CPU for `token` on whichever hardware engine owns it.
pub(crate) fn wait_token_cpu(host: &Host, token: EngineToken, event: HANDLE) -> windows::core::Result<()> {
    if token.value == 0 {
        return Ok(());
    }
    match token.engine {
        EngineKind::Direct => {
            // SAFETY: live host fence and caller's event handle.
            unsafe {
                host.fence.SetEventOnCompletion(token.value, event)?;
                WaitForSingleObject(event, INFINITE);
            }
            Ok(())
        }
        EngineKind::Compute => {
            if let Some(mq) = get_if_init() {
                mq.compute.wait_cpu_with_event(token.value, event)
            } else {
                Ok(())
            }
        }
        EngineKind::Copy => Ok(()),
    }
}

/// Drains all active Phase 10 side-engine timelines on CPU (used on non-relay
/// `Host::settle` and synchronous paths).
pub(crate) fn wait_side_engines_cpu() {
    if let Some(mq) = get_if_init() {
        mq.compute.wait_idle_cpu();
    }
}

/// Acquires a `D3D12_COMMAND_LIST_TYPE_COMPUTE` `(allocator, list)` pair from
/// `compute_pool` for recording `CARD_COMPARE` off the `Direct` queue.
pub(crate) fn acquire_compute_list(host: &Host) -> Option<Prelude> {
    let mq = get_or_init(host)?;
    match mq.compute_pool.acquire(&host.device, &mq.compute) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = %e, "Phase 10 compute list pool acquire failed; falling back to DIRECT");
            None
        }
    }
}

/// Releases an `AsyncCheck`'s compute command list back to `compute_pool` gated
/// by its exact `EngineToken` on the `Compute` timeline.
pub(crate) fn release_async_check(check: AsyncCheck) {
    if let Some(mq) = get_if_init() {
        mq.compute_pool.release(check.token.value, check.prelude);
    }
}

/// Allocates the next monotonic `Compute` fence value BEFORE `Direct` signals
/// `direct_fence` so `LINE` records `Flight.completion.compute` race-free.
pub(crate) fn allocate_compute_fence(host: &Host) -> u64 {
    get_or_init(host).map_or(0, |mq| mq.compute.allocate_value())
}

/// Ensures `Direct` waits for any still-in-flight `AsyncCompute` `CARD_COMPARE`
/// touching the exact 64 KiB piece spans of `dirty`, `masked`, or `whole`
/// shadows before `work.sync` (`CARD_SEND` + `CARD_HASH`) runs.
pub(super) fn wait_direct_for_card_sync(
    host: &Host,
    dirty: &[(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)],
    masked: &[Vec<crate::masked::Masked>],
    whole: &[std::sync::Arc<crate::shadow::Shadow>],
) {
    if dirty.is_empty() && whole.is_empty() {
        return;
    }
    let Some(mq) = get_if_init() else {
        return;
    };
    let active_c = mq.compute.signalled();
    if active_c == 0 || mq.compute.completed() >= active_c {
        return;
    }
    if strict_wait_on() {
        mq.direct_wait_compute(&host.queue, active_c);
        return;
    }
    let mut ops: Vec<BufferAccess> = Vec::with_capacity(dirty.len() * 2 + whole.len());
    for s in whole {
        ops.push(BufferAccess::whole_write(std::sync::Arc::as_ptr(s) as usize));
    }
    for ((shadow, ranges), pages) in dirty.iter().zip(masked) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if whole.iter().any(|w| std::sync::Arc::ptr_eq(w, shadow)) {
            continue;
        }
        if !ranges.is_empty() {
            for span in shadow.card_piece_runs(ranges) {
                if span.pieces > 0 {
                    ops.push(BufferAccess::write(
                        key,
                        u64::from(span.first),
                        u64::from(span.first + span.pieces),
                    ));
                }
            }
        }
        for p in pages {
            let end = p.at.saturating_add(p.words as usize * 4);
            if end > p.at {
                let span = shadow.card_run(p.at, end);
                if span.pieces > 0 {
                    ops.push(BufferAccess::write(
                        key,
                        u64::from(span.first),
                        u64::from(span.first + span.pieces),
                    ));
                }
            }
        }
    }
    if ops.is_empty() {
        return;
    }
    let completed = mq.completed_point(unsafe { host.fence.GetCompletedValue() });
    let wait = mq
        .tracker
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .query_buffer_waits(EngineKind::Direct, &ops, completed);
    if wait.compute != 0 {
        mq.direct_wait_compute(&host.queue, wait.compute);
        STATS[STAT_WAR_SYNC].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[STAT_OVERLAP_SYNC].fetch_add(1, Ordering::Relaxed);
    }
}

/// Ensures `Direct` waits for any still-in-flight `AsyncCompute` `CARD_COMPARE`
/// overlapping the exact 64 KiB piece spans of `ranges` (declared + picked GPU
/// writes) or `extra_writes` (`Step::Placed` copies into carded buffers) before
/// the submission's shader lists execute on `Direct`.
pub(super) fn wait_direct_for_card_writes(
    host: &Host,
    ranges: &[CardRange],
    extra_writes: &[BufferAccess],
) {
    if ranges.is_empty() && extra_writes.is_empty() {
        return;
    }
    let Some(mq) = get_if_init() else {
        return;
    };
    let active_c = mq.compute.signalled();
    if active_c == 0 || mq.compute.completed() >= active_c {
        return;
    }
    if strict_wait_on() {
        mq.direct_wait_compute(&host.queue, active_c);
        return;
    }
    let mut ops: Vec<BufferAccess> = Vec::with_capacity(ranges.len() + extra_writes.len());
    for r in ranges {
        if r.span.pieces > 0 {
            ops.push(BufferAccess::write(
                std::sync::Arc::as_ptr(&r.shadow) as usize,
                u64::from(r.span.first),
                u64::from(r.span.first + r.span.pieces),
            ));
        }
    }
    ops.extend_from_slice(extra_writes);
    if ops.is_empty() {
        return;
    }
    let completed = mq.completed_point(unsafe { host.fence.GetCompletedValue() });
    let wait = mq
        .tracker
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .query_buffer_waits(EngineKind::Direct, &ops, completed);
    if wait.compute != 0 {
        mq.direct_wait_compute(&host.queue, wait.compute);
        STATS[STAT_WAR_SHADER].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[STAT_OVERLAP_SHADER].fetch_add(1, Ordering::Relaxed);
    }
}

/// Ensures `Direct` waits for all outstanding `AsyncCompute` work (used before
/// synchronous `!late` submissions).
pub(crate) fn wait_direct_for_all_compute(host: &Host) {
    let Some(mq) = get_if_init() else {
        return;
    };
    let active_c = mq.compute.signalled();
    if active_c != 0 {
        mq.direct_wait_compute(&host.queue, active_c);
    }
}

/// Dispatches a recorded `AsyncCheck` (`CARD_COMPARE`) command list onto the
/// dedicated `AsyncCompute` timeline behind `direct_fence`, signals
/// `compute_fence`, and registers its subrange ownership in
/// `ResourceOwnershipTracker`.
pub(crate) fn dispatch_async_check(
    host: &Host,
    direct_fence: u64,
    compute_fence: u64,
    cmd: ID3D12CommandList,
    spans: Vec<BufferAccess>,
) {
    let Some(mq) = get_or_init(host) else {
        return;
    };
    match mq
        .compute
        .wait_on_raw(EngineKind::Direct, &host.fence, direct_fence)
    {
        Ok(true) => {
            STATS[STAT_C_WAIT_D].fetch_add(1, Ordering::Relaxed);
        }
        Ok(false) => {}
        Err(e) => fail(format_args!("Phase 10 Compute->Direct Wait failed ({e})")),
    }
    let token = match mq.compute.execute_and_signal(&[Some(cmd)], compute_fence) {
        Ok(t) => t,
        Err(e) => fail(format_args!("Phase 10 async CARD_COMPARE submit failed ({e})")),
    };
    STATS[STAT_ASYNC_CHECKS].fetch_add(1, Ordering::Relaxed);
    let completed = mq.completed_point(unsafe { host.fence.GetCompletedValue() });
    let mut tracker = mq.tracker.lock().unwrap_or_else(|e| e.into_inner());
    // `CARD_COMPARE` reads `shadow.buffer[from..to)` and updates `shadow.before`:
    // mark write=true so any subsequent `Direct` write or `CARD_HASH` on an
    // overlapping subrange emits `Direct -> Compute` Wait, while disjoint subranges
    // overlap freely.
    tracker.schedule_buffer_ops(EngineKind::Compute, token, &spans, completed);
    if compute_fence.is_multiple_of(64) {
        tracker.retire_completed(completed);
    }
}

/// Records `CARD_COMPARE` for `compare_runs` onto either an `AsyncCompute`
/// list from `compute_pool` (when `flown && async_compare_on()`) or a `DIRECT`
/// prelude from `work.check`.
pub(super) fn record_card_check(
    host: &Host,
    work: &mut super::CardWork,
    compare_runs: &[super::CardCompareRun],
    flown: bool,
    plan: &mut super::CardPlan,
) {
    let async_list = (flown && async_compare_on())
        .then(|| acquire_compute_list(host))
        .flatten();
    let is_async = async_list.is_some();
    let Some(check) = async_list.or_else(|| work.check.pop().or_else(|| host.make_prelude())) else {
        fail(format_args!(
            "no host list for the compare of host copies in the card's memory"
        ));
    };
    let (allocator, list) = &check;
    // SAFETY: the list's last run finished on its owning engine timeline; live
    // buffers; compare's own root signature.
    let recorded = unsafe {
        (|| -> windows::core::Result<ID3D12CommandList> {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            if !is_async {
                super::passtime::reset(list);
            }
            let comparing = (!is_async)
                .then(|| {
                    super::passtime::begin(
                        list,
                        super::passtime::Key::Ours(super::passtime::Kind::CardCompare),
                    )
                })
                .flatten();
            if crate::list::native_barriers() {
                let mut seen_res: Vec<*mut std::ffi::c_void> = Vec::with_capacity(compare_runs.len());
                let mut uavs: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(compare_runs.len());
                for r in compare_runs {
                    let raw = r.shadow.buffer.as_raw();
                    if !seen_res.contains(&raw) {
                        seen_res.push(raw);
                        uavs.push(super::uav_barrier_for(&r.shadow.buffer));
                    }
                }
                if !uavs.is_empty() {
                    crate::list::count_barrier_targeted(uavs.len() as u64);
                    list.ResourceBarrier(&uavs);
                } else {
                    crate::list::count_barrier_elided(1);
                }
            } else {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                }]);
            }
            super::card_batch::record_compare(list, work, compare_runs, flown);
            if !is_async {
                super::passtime::end(list, comparing, compare_runs.len() as u32);
                super::passtime::close(list);
            }
            list.Close()?;
            list.cast()
        })()
    };
    match recorded {
        Ok(cmd) if is_async => {
            let spans = compare_runs
                .iter()
                .filter(|r| r.span.pieces > 0)
                .map(|r| {
                    BufferAccess::write(
                        std::sync::Arc::as_ptr(&r.shadow) as usize,
                        u64::from(r.span.first),
                        u64::from(r.span.first + r.span.pieces),
                    )
                })
                .collect();
            plan.check_async = Some(AsyncCheck {
                cmd,
                prelude: check,
                spans,
                token: EngineToken::NONE,
            });
        }
        Ok(list) => {
            plan.check = Some(list);
            plan.lists.push((true, check));
        }
        Err(e) => fail(format_args!(
            "the compare of host copies in the card's memory could not be recorded ({e})"
        )),
    }
}

impl HostList {
    #[inline]
    pub(crate) fn set_title_kind(&self, kind: u8) {
        self.title_kind.store(kind, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn title_kind(&self) -> u8 {
        self.title_kind.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn has_twins_flag(&self) -> bool {
        self.has_twins.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn has_aliases_flag(&self) -> bool {
        self.has_aliases.load(Ordering::Relaxed)
    }

    pub(super) fn states_snapshot(&self) -> Vec<(u32, u32, u32)> {
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states
            .values()
            .map(|&(first, last, ref copy)| (first, last, copy.state.load(Ordering::Relaxed)))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Telemetry & Live Per-Title-Queue Overlap Profiler (`VICTORY_P10_PROFILE=1`)
// ---------------------------------------------------------------------------

const STAT_ASYNC_CHECKS: usize = 0;
const STAT_C_WAIT_D: usize = 1;
const STAT_D_WAIT_C: usize = 2;
const STAT_OVERLAP_SYNC: usize = 3;
const STAT_WAR_SYNC: usize = 4;
const STAT_OVERLAP_SHADER: usize = 5;
const STAT_WAR_SHADER: usize = 6;
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Per-frame title-queue topology & overlap counters (`VICTORY_P10_PROFILE=1`).
/// [0..3]: lists by title kind (Direct=0, Compute=2, Copy=3, Other)
/// [4]: `kind=2` lists that are compute-clean (no twins/aliases/graphics states)
/// [5]: `kind=2` lists entangled with graphics states/twins/aliases
/// [6]: `HostTexture`s touched by `kind=2` in graphics-only states (need bridge)
/// [7]: `kind=2` lists conflicting with prior `Direct` at whole-Shadow level
/// [8]: `kind=2` lists conflicting with prior `Direct` at subrange `[lo..hi)` level
/// [9]: `kind=2` lists completely subrange-disjoint from prior `Direct`
/// [10]: mixed flights (containing both `kind=0` and `kind=2` via `VICTORY_JOIN_PARTS`)
/// [11]: pure `kind=2` flights
static PROF: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

#[derive(Default)]
struct OverlapTracker {
    /// Whole-shadow keys written by recent `Direct` lists.
    direct_whole: std::collections::HashSet<usize>,
    /// Subrange intervals written by recent `Direct` lists.
    direct_sub: HashMap<usize, Vec<(u64, u64)>>,
}

static OVERLAP_PROF: OnceLock<Mutex<OverlapTracker>> = OnceLock::new();

/// Profiles one submitted batch of `runs` when `VICTORY_P10_PROFILE=1`.
pub(crate) fn profile_submission(runs: &[&HostList]) {
    if !profile_on() || runs.is_empty() {
        return;
    }
    let mut has_direct = false;
    let mut has_compute = false;
    let mut tracker = OVERLAP_PROF
        .get_or_init(|| Mutex::new(OverlapTracker::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    for &list in runs {
        let kind = list.title_kind();
        match kind {
            0 => {
                PROF[0].fetch_add(1, Ordering::Relaxed);
                has_direct = true;
                // Record Direct's GPU buffer writes for downstream Compute conflict check.
                let d = list.deferred();
                for step in &d.copies {
                    match step {
                        super::Step::GpuWrite(s, at, len) => {
                            let k = std::sync::Arc::as_ptr(s) as usize;
                            tracker.direct_whole.insert(k);
                            let entry = tracker.direct_sub.entry(k).or_default();
                            if entry.len() < 64 {
                                entry.push((*at as u64, (*at + *len) as u64));
                            }
                        }
                        super::Step::Placed(p) => {
                            let k = std::sync::Arc::as_ptr(&p.shadow) as usize;
                            tracker.direct_whole.insert(k);
                            let entry = tracker.direct_sub.entry(k).or_default();
                            if entry.len() < 64 {
                                entry.push((p.dst as u64, (p.dst + p.len) as u64));
                            }
                        }
                        _ => {}
                    }
                }
            }
            2 => {
                PROF[1].fetch_add(1, Ordering::Relaxed);
                has_compute = true;
                let mut entangled = list.has_twins_flag() || list.has_aliases_flag();
                let mut bridges = 0u64;
                {
                    let states = list.states_snapshot();
                    for (first, last, real) in states {
                        if compute_legal_state(first).is_none() || compute_legal_state(last).is_none() {
                            entangled = true;
                        }
                        if (real & COMPUTE_ILLEGAL_STATES) != 0 {
                            bridges += 1;
                        }
                    }
                }
                if entangled {
                    PROF[5].fetch_add(1, Ordering::Relaxed);
                } else {
                    PROF[4].fetch_add(1, Ordering::Relaxed);
                }
                if bridges > 0 {
                    PROF[6].fetch_add(bridges, Ordering::Relaxed);
                }
                let mut hit_whole = false;
                let mut hit_sub = false;
                let d = list.deferred();
                for step in &d.copies {
                    let (k, lo, hi) = match step {
                        super::Step::Refresh(s, at, len) | super::Step::GpuWrite(s, at, len) => {
                            (std::sync::Arc::as_ptr(s) as usize, *at as u64, (*at + *len) as u64)
                        }
                        super::Step::Placed(p) => {
                            (std::sync::Arc::as_ptr(&p.shadow) as usize, p.dst as u64, (p.dst + p.len) as u64)
                        }
                        _ => continue,
                    };
                    if tracker.direct_whole.contains(&k) {
                        hit_whole = true;
                        if let Some(spans) = tracker.direct_sub.get(&k) {
                            if spans.iter().any(|&(a, b)| lo < b && a < hi) {
                                hit_sub = true;
                            }
                        }
                    }
                }
                if hit_whole {
                    PROF[7].fetch_add(1, Ordering::Relaxed);
                }
                if hit_sub {
                    PROF[8].fetch_add(1, Ordering::Relaxed);
                } else {
                    PROF[9].fetch_add(1, Ordering::Relaxed);
                }
            }
            3 => {
                PROF[2].fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                PROF[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if has_direct && has_compute {
        PROF[10].fetch_add(1, Ordering::Relaxed);
    } else if has_compute && !has_direct {
        PROF[11].fetch_add(1, Ordering::Relaxed);
    }
}

/// Resets per-frame Direct write history at Present boundary for clean overlap profiling.
pub(crate) fn on_present_frame() {
    if let Some(lock) = OVERLAP_PROF.get() {
        let mut t = lock.lock().unwrap_or_else(|e| e.into_inner());
        t.direct_whole.clear();
        t.direct_sub.clear();
    }
}

/// Emits 1 Hz Phase 10 multi-queue & overlap profiling line when active.
pub(crate) fn log_line(frames: f64) {
    if async_compare_on() {
        let s: [f64; 7] = STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "Phase 10 async CARD_COMPARE per frame (VICTORY_P10_ASYNC_COMPARE=1, strict={}): \
             dispatched={:.1}, waits C->D={:.1} D->C={:.1}, \
             sync(overlap_free={:.1} war_wait={:.1}), shader(overlap_free={:.1} war_wait={:.1})",
            u8::from(strict_wait_on()),
            s[STAT_ASYNC_CHECKS],
            s[STAT_C_WAIT_D],
            s[STAT_D_WAIT_C],
            s[STAT_OVERLAP_SYNC],
            s[STAT_WAR_SYNC],
            s[STAT_OVERLAP_SHADER],
            s[STAT_WAR_SHADER],
        );
    }
    if profile_on() {
        let p: [f64; 12] = PROF.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "Phase 10 title-queue topology per frame (VICTORY_P10_PROFILE=1): \
             lists direct={:.1} compute={:.1} copy={:.1} internal={:.1}; \
             flights mixed_D+C={:.1} pure_C={:.1}; \
             compute lists clean={:.1} entangled={:.1} tex_bridges={:.1}; \
             compute-vs-direct buf conflicts: whole_shadow={:.1} subrange={:.1} subrange_disjoint={:.1}",
            p[0], p[1], p[2], p[3], p[10], p[11], p[4], p[5], p[6], p[7], p[8], p[9],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_point_satisfaction_and_landable_multi_engine_order() {
        let f1 = FencePoint { direct: 5, compute: 2, copy: 0 };
        let f2 = FencePoint { direct: 6, compute: 3, copy: 1 };
        let line = [Some(f1), None, None, Some(f2), None];

        // Direct finished 5, compute only at 1 -> f1 blocked on compute!
        let c0 = FencePoint { direct: 5, compute: 1, copy: 0 };
        assert_eq!(landable_points(&line, c0), 0);
        assert_eq!(f1.blocking_token(c0), Some(EngineToken::compute(2)));

        // Both direct=5 and compute=2 reached -> f1 + its bottom-of-pipe write + signal land!
        let c1 = FencePoint { direct: 5, compute: 2, copy: 0 };
        assert_eq!(landable_points(&line, c1), 3);

        // Direct=6 and compute=3 reached, but copy still at 0 -> f2 blocked on copy!
        let c2 = FencePoint { direct: 6, compute: 3, copy: 0 };
        assert_eq!(landable_points(&line, c2), 3);
        assert_eq!(f2.blocking_token(c2), Some(EngineToken::copy(1)));

        // All engines satisfied -> entire line lands.
        let c3 = FencePoint { direct: 6, compute: 3, copy: 1 };
        assert_eq!(landable_points(&line, c3), 5);
    }

    #[test]
    fn subrange_ownership_tracker_allows_disjoint_and_catches_raw_war_waw() {
        let mut tracker = ResourceOwnershipTracker::default();
        let heap = 0x1000_0000usize;
        let zero = FencePoint::ZERO;

        // Direct writes [0..4096) at direct=10.
        let w0 = tracker.schedule_buffer_ops(
            EngineKind::Direct,
            EngineToken::direct(10),
            &[BufferAccess::write(heap, 0, 4096)],
            zero,
        );
        assert_eq!(w0, FencePoint::ZERO);

        // Compute reads DISJOINT [4096..8192) -> ZERO wait!
        let w1 = tracker.schedule_buffer_ops(
            EngineKind::Compute,
            EngineToken::compute(1),
            &[BufferAccess::read(heap, 4096, 8192)],
            zero,
        );
        assert_eq!(w1, FencePoint::ZERO);

        // Compute reads OVERLAPPING [2048..6144) -> RAW wait on direct=10!
        let w2 = tracker.schedule_buffer_ops(
            EngineKind::Compute,
            EngineToken::compute(2),
            &[BufferAccess::read(heap, 2048, 6144)],
            zero,
        );
        assert_eq!(w2, FencePoint::direct_only(10));

        // Direct writes DISJOINT [8192..12288) -> ZERO wait on compute!
        let w3 = tracker.query_buffer_waits(
            EngineKind::Direct,
            &[BufferAccess::write(heap, 8192, 12288)],
            zero,
        );
        assert_eq!(w3, FencePoint::ZERO);

        // Direct writes OVERLAPPING [4096..5120) -> WAR wait on compute=2!
        let w4 = tracker.query_buffer_waits(
            EngineKind::Direct,
            &[BufferAccess::write(heap, 4096, 5120)],
            zero,
        );
        assert_eq!(w4, FencePoint { direct: 0, compute: 2, copy: 0 });

        // Once compute=2 completes on GPU, WAR wait drops to ZERO!
        let done = FencePoint { direct: 10, compute: 2, copy: 0 };
        let w5 = tracker.query_buffer_waits(
            EngineKind::Direct,
            &[BufferAccess::write(heap, 4096, 5120)],
            done,
        );
        assert_eq!(w5, FencePoint::ZERO);

        // Conservative whole-buffer write intersects everything!
        let w6 = tracker.query_buffer_waits(
            EngineKind::Direct,
            &[BufferAccess::whole_write(heap)],
            zero,
        );
        assert_eq!(w6, FencePoint { direct: 0, compute: 2, copy: 0 });
    }

    #[test]
    fn texture_ownership_tracks_direct_to_common_bridges_and_compute_legalization() {
        assert_eq!(compute_legal_state(0xC0), Some(0x40)); // SRV -> NON_PIXEL_SRV
        assert_eq!(compute_legal_state(0x8), Some(0x8)); // UAV stays UAV
        assert_eq!(compute_legal_state(0x4), None); // RENDER_TARGET illegal on compute
        assert_eq!(compute_legal_state(0x10), None); // DEPTH_WRITE illegal on compute
        assert_eq!(
            compute_safe_enhanced_sync(D3D12_BARRIER_SYNC_ALL_SHADING),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
        );

        let mut tracker = ResourceOwnershipTracker::default();
        let tex = 0x2000usize;
        let zero = FencePoint::ZERO;
        let (w0, b0) = tracker.schedule_texture_ops(
            EngineKind::Direct,
            EngineToken::direct(7),
            &[TextureAccess { tex_key: tex, state: 0x4, write: true }],
            zero,
        );
        assert_eq!(w0, FencePoint::ZERO);
        assert!(b0.is_empty());

        let (w1, b1) = tracker.schedule_texture_ops(
            EngineKind::Compute,
            EngineToken::compute(3),
            &[TextureAccess { tex_key: tex, state: 0x40, write: false }],
            zero,
        );
        assert_eq!(w1, FencePoint::direct_only(7));
        assert_eq!(b1, vec![tex]);
    }

    /// Real RTX 5070 hardware multi-queue D3D12 test:
    /// 1) Direct queue writes a GPU buffer via compute UAV shader & signals direct_fence.
    /// 2) AsyncCompute queue waits on direct_fence, reads the buffer & writes output via
    ///    a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list, signals compute_fence.
    /// 3) Direct queue waits on compute_fence via explicit cross-queue `Wait`, copies output
    ///    to CPU-readable staging, and verifies 100% bit-exact cross-engine visibility with
    ///    zero device removal.
    #[test]
    fn p10_hw_gpu_multi_queue_cross_engine_sync_and_pool_reuse() {
        let Some(host) = super::super::host() else {
            return;
        };
        let device = &host.device;
        let direct = QueueTimeline::new(
            device,
            EngineKind::Direct,
            D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        )
        .expect("direct timeline");
        let compute = QueueTimeline::new(
            device,
            EngineKind::Compute,
            D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        )
        .expect("compute timeline");
        let direct_pool = EngineListPool::new(EngineKind::Direct, 4);
        let compute_pool = EngineListPool::new(EngineKind::Compute, 4);

        // Shader A (runs on Direct): writes `val[i] = i * 3 + 7`.
        const WRITER: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4u, id.x * 3u + 7u);
}
"#;
        // Shader B (runs on AsyncCompute): reads `src[i]` as SRV, writes `dst[i] = src[i] ^ 0x5A5A5A5Au`.
        const TRANSFORM: &str = r#"
#define RS "SRV(t0), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = src.Load(id.x * 4u);
    dst.Store(id.x * 4u, v ^ 0x5A5A5A5Au);
}
"#;
        let make_pso = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
            let code = super::super::compile(src, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .expect("compile test shader");
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("rs");
                let pso: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .expect("pso");
                (root, pso)
            }
        };
        let (w_root, w_pso) = make_pso(WRITER);
        let (t_root, t_pso) = make_pso(TRANSFORM);

        let buf_a = host.uav_buffer(256).expect("buf_a");
        let buf_b = host.uav_buffer(256).expect("buf_b");
        let (readback, rb_ptr) = host.shared_buffer(256).expect("readback");

        // Run 2 iterations to also exercise EngineListPool fence-gated reuse!
        for iter in 0..2u32 {
            // 1. Direct produces buf_a.
            let (d_alloc, d_list) = direct_pool.acquire(device, &direct).expect("d_list");
            let d_val = direct.allocate_value();
            unsafe {
                d_alloc.Reset().unwrap();
                d_list.Reset(&d_alloc, &w_pso).unwrap();
                d_list.SetComputeRootSignature(&w_root);
                d_list.SetComputeRootUnorderedAccessView(0, buf_a.GetGPUVirtualAddress());
                d_list.Dispatch(1, 1, 1);
                d_list.Close().unwrap();
                let cmd: ID3D12CommandList = d_list.cast().unwrap();
                direct.execute_and_signal(&[Some(cmd)], d_val).unwrap();
            }
            direct_pool.release(d_val, (d_alloc, d_list));

            // 2. AsyncCompute waits on Direct(d_val), transforms buf_a -> buf_b, signals c_val.
            let (c_alloc, c_list) = compute_pool.acquire(device, &compute).expect("c_list");
            let c_val = compute.allocate_value();
            compute
                .wait_on_raw(EngineKind::Direct, direct.fence(), d_val)
                .unwrap();
            unsafe {
                c_alloc.Reset().unwrap();
                c_list.Reset(&c_alloc, &t_pso).unwrap();
                c_list.SetComputeRootSignature(&t_root);
                c_list.SetComputeRootShaderResourceView(0, buf_a.GetGPUVirtualAddress());
                c_list.SetComputeRootUnorderedAccessView(1, buf_b.GetGPUVirtualAddress());
                c_list.Dispatch(1, 1, 1);
                c_list.Close().unwrap();
                let cmd: ID3D12CommandList = c_list.cast().unwrap();
                compute.execute_and_signal(&[Some(cmd)], c_val).unwrap();
            }
            compute_pool.release(c_val, (c_alloc, c_list));

            // 3. Direct waits on Compute(c_val), copies buf_b -> readback, waits on CPU.
            direct
                .wait_on_raw(EngineKind::Compute, compute.fence(), c_val)
                .unwrap();
            let (d2_alloc, d2_list) = direct_pool.acquire(device, &direct).expect("d2_list");
            let d2_val = direct.allocate_value();
            unsafe {
                d2_alloc.Reset().unwrap();
                d2_list.Reset(&d2_alloc, None).unwrap();
                d2_list.CopyBufferRegion(&readback, 0, &buf_b, 0, 256);
                d2_list.Close().unwrap();
                let cmd: ID3D12CommandList = d2_list.cast().unwrap();
                direct.execute_and_signal(&[Some(cmd)], d2_val).unwrap();
            }
            direct_pool.release(d2_val, (d2_alloc, d2_list));
            direct.wait_idle_cpu();
            compute.wait_idle_cpu();

            let got = unsafe { std::slice::from_raw_parts(rb_ptr as *const u32, 64) };
            for i in 0..64u32 {
                let expected = (i * 3 + 7) ^ 0x5A5A_5A5A;
                assert_eq!(
                    got[i as usize], expected,
                    "iter {iter} lane {i} mismatch across Direct->Compute->Direct sync"
                );
            }
            unsafe {
                device
                    .GetDeviceRemovedReason()
                    .expect("no device removal on multi-queue sync");
            }
        }
    }
}
