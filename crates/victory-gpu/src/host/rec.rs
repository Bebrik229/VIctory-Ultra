//! Wrapper around [`ID3D12GraphicsCommandList`] on [`super::HostList`] that
//! pre-caches D3D12 command-list interfaces once per list, holds the title's
//! `barrier_groups` waits, emits narrowed Enhanced Global Barriers right before
//! the next action command (`super::narrow`), and routes barriers on
//! `VICTORY_CAST_E5` textures to `D3D12_TEXTURE_BARRIER`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{hazard, narrow};

fn waits_for_all(b: &D3D12_RESOURCE_BARRIER) -> bool {
    // SAFETY: union variant matches `D3D12_RESOURCE_BARRIER_TYPE_UAV`.
    b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV && unsafe { b.Anonymous.UAV.pResource.is_none() }
}

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    list1: Option<ID3D12GraphicsCommandList1>,
    list6: Option<ID3D12GraphicsCommandList6>,
    list7: Option<ID3D12GraphicsCommandList7>,
    narrow: AtomicU8,
    hazard: Mutex<hazard::HazardState>,
    hazard_armed: AtomicBool,
    /// Mirrors `hazard.is_active_opaque()` lock-free so `collect_compute_upcoming`
    /// and `before_dispatch_with` skip redundant descriptor walks and mutex locks
    /// when no barrier is pending/owed and active sets are already fully opaque.
    active_opaque: AtomicBool,
    /// Mirrors `hazard.has_pending_targeted()` lock-free (`VICTORY_P8_DEFER_BUF` / `VICTORY_P8_TEX_TARGETED`).
    has_pending_targeted: AtomicBool,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        let list1 = list.cast::<ID3D12GraphicsCommandList1>().ok();
        let list6 = list.cast::<ID3D12GraphicsCommandList6>().ok();
        let list7 = list.cast::<ID3D12GraphicsCommandList7>().ok();
        Self {
            list,
            list1,
            list6,
            list7,
            narrow: AtomicU8::new(narrow::State::initial().0),
            hazard: Mutex::new(hazard::HazardState::new()),
            hazard_armed: AtomicBool::new(false),
            active_opaque: AtomicBool::new(true),
            has_pending_targeted: AtomicBool::new(false),
        }
    }

    #[inline]
    fn disarm_hazard_if_off(&self) {
        if self.hazard_armed.swap(false, Relaxed) {
            let (bufs, texs) = {
                let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
                let drained = haz.drain_all_targeted();
                haz.restart();
                drained
            };
            self.active_opaque.store(true, Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            self.emit_targeted_drained(&bufs, &texs);
        }
    }

    /// Underlying D3D12 command list without flushing held waits (for reset,
    /// closing, or pure fixed-function pipeline state setters that do not read
    /// or write GPU memory until an action command).
    #[inline]
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Pre-cached `ID3D12GraphicsCommandList1` without flushing held waits (e.g. `OMSetDepthBounds`).
    #[inline]
    pub(crate) fn raw_list1(&self) -> Option<&ID3D12GraphicsCommandList1> {
        self.list1.as_ref()
    }

    /// Pre-cached `ID3D12GraphicsCommandList1` for action commands (flushes any held wait).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn list1(&self) -> Option<&ID3D12GraphicsCommandList1> {
        self.wait_due();
        self.list1.as_ref()
    }

    /// Pre-cached `ID3D12GraphicsCommandList6` (`DispatchMesh`; `prepare_for` already ran `before_draw`).
    #[inline]
    pub(crate) fn list6(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.wait_due();
        self.list6.as_ref()
    }

    /// Pre-cached `ID3D12GraphicsCommandList7` without COM `QueryInterface`.
    #[inline]
    pub(crate) fn list7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.list7.as_ref()
    }

    /// Pre-cached `ID3D12GraphicsCommandList7` when Enhanced Buffer Barriers are
    /// active for indirect clamp and budget buffers.
    #[inline]
    pub(crate) fn enhanced_clamp_list7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        (narrow::kept() && crate::list::native_barriers() && (crate::list::barrier_test() & 2 == 0))
            .then_some(self.list7.as_ref())
            .flatten()
    }

    /// Resets narrowed barrier tracking at the start of a new list recording.
    pub(crate) fn restart(&self) {
        self.narrow.store(narrow::State::initial().0, Relaxed);
        self.hazard_armed.store(false, Relaxed);
        self.hazard.lock().unwrap_or_else(|e| e.into_inner()).restart();
        self.active_opaque.store(true, Relaxed);
        self.has_pending_targeted.store(false, Relaxed);
    }

    /// Carries narrowed barrier state across `list::cut()` after the parent
    /// `HostList` has closed (and flushed any pending barrier), while keeping
    /// `HazardState` conservative until the first barrier in the new part.
    pub(crate) fn inherit_narrow(&self, state: narrow::State) {
        self.narrow.store(state.0, Relaxed);
        let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
        haz.restart();
        haz.had_graphics_draw = state.drawn_since_wait();
        haz.had_uav_draw = state.uav_drawn_since_wait();
        self.active_opaque.store(true, Relaxed);
        self.has_pending_targeted.store(false, Relaxed);
    }

    /// Whether an upcoming compute dispatch actually needs `collect_compute_upcoming`:
    /// `false` when no wait is pending or owed for `fetch`, no targeted barriers are
    /// pending, AND both `active_reads` and `active_writes` are already fully opaque.
    #[inline]
    pub(crate) fn needs_upcoming(&self, fetch: bool) -> bool {
        let state = self.narrowed();
        if state.pending() || (fetch && state.owed_fetch()) || self.has_pending_targeted.load(Relaxed) {
            return true;
        }
        !self.active_opaque.load(Relaxed)
    }

    /// Whether a barrier requesting `needs_writes`/`needs_reads` can be provably elided as empty
    /// (`VICTORY_P8_ELIDE_EMPTY`).
    #[inline]
    pub(crate) fn can_elide_empty(&self, needs_writes: bool, needs_reads: bool) -> bool {
        if !hazard::p8_elide_empty() || !hazard::defer_dispatch_barriers_active() {
            return false;
        }
        self.hazard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .can_elide_empty(needs_writes, needs_reads)
    }

    /// Defers targeted buffer barriers until a conflicting dispatch, draw, untracked action, or list close.
    pub(crate) fn latch_buf_barriers(
        &self,
        items: impl IntoIterator<Item = hazard::PendingBufBarrier>,
    ) {
        self.hazard_armed.store(true, Relaxed);
        let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
        haz.latch_buf_barriers(items);
        self.has_pending_targeted.store(haz.has_pending_targeted(), Relaxed);
    }

    /// Defers targeted texture UAV barriers until a conflicting dispatch, draw, untracked action,
    /// `ensure_state` transition, or list close.
    pub(crate) fn latch_tex_barriers(
        &self,
        items: impl IntoIterator<Item = hazard::PendingTexBarrier>,
    ) {
        self.hazard_armed.store(true, Relaxed);
        let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
        haz.latch_tex_barriers(items);
        self.has_pending_targeted.store(haz.has_pending_targeted(), Relaxed);
    }

    /// Retires any pending non-`UAV->UAV` texture barrier satisfied by a D3D12 transition.
    #[inline]
    pub(crate) fn on_texture_transitioned(&self, raw: usize) {
        if !self.has_pending_targeted.load(Relaxed) || !hazard::p8_tex_uav_elide() {
            return;
        }
        let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
        haz.on_texture_transitioned(raw);
        self.has_pending_targeted.store(haz.has_pending_targeted(), Relaxed);
    }

    fn emit_tex_uav_barriers(&self, texs: &[ID3D12Resource]) {
        if texs.is_empty() {
            return;
        }
        if texs.len() <= 16 {
            let mut uavs = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; 16];
            for (slot, tex) in uavs.iter_mut().zip(texs) {
                slot.write(super::uav_barrier_for(tex));
            }
            // SAFETY: `0..texs.len()` initialized above with borrowed pointers.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    uavs.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    texs.len(),
                )
            };
            // SAFETY: open list and live `texs` resources.
            unsafe { super::emit_barriers(&self.list, self.list7.as_ref(), slice) };
        } else {
            let uavs: Vec<D3D12_RESOURCE_BARRIER> =
                texs.iter().map(super::uav_barrier_for).collect();
            // SAFETY: open list and live `texs` resources.
            unsafe { super::emit_barriers(&self.list, self.list7.as_ref(), &uavs) };
        }
    }

    fn emit_targeted_drained(
        &self,
        bufs: &[hazard::PendingBufBarrier],
        texs: &[ID3D12Resource],
    ) {
        if !bufs.is_empty() {
            if let Some(list7) = &self.list7 {
                if bufs.len() <= 64 {
                    let mut raw = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; 64];
                    for (slot, b) in raw.iter_mut().zip(bufs) {
                        // SAFETY: `b.resource` outlives `emit_buffer_barriers` below.
                        slot.write(unsafe {
                            make_buffer_barrier(
                                &b.resource,
                                b.before.0,
                                b.after.0,
                                b.before.1,
                                b.after.1,
                            )
                        });
                    }
                    // SAFETY: `0..bufs.len()` initialized above on an open list.
                    unsafe {
                        let slice = std::slice::from_raw_parts(
                            raw.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
                            bufs.len(),
                        );
                        emit_buffer_barriers(list7, slice);
                    }
                } else {
                    let raw: Vec<D3D12_BUFFER_BARRIER> = bufs
                        .iter()
                        .map(|b| unsafe {
                            make_buffer_barrier(
                                &b.resource,
                                b.before.0,
                                b.after.0,
                                b.before.1,
                                b.after.1,
                            )
                        })
                        .collect();
                    // SAFETY: open list and live `bufs` resources.
                    unsafe { emit_buffer_barriers(list7, &raw) };
                }
            } else {
                // Fallback when `list7` is unavailable: emit a legacy global UAV barrier.
                self.record_wait(narrow::Scope {
                    drawn: true,
                    after: narrow::COMPUTE | narrow::GRAPHICS | narrow::FETCH,
                });
            }
        }
        self.emit_tex_uav_barriers(texs);
    }

    /// Emits any drained targeted buffer/texture barriers together with a co-emitted
    /// narrowed global barrier (`scope`). Under `VICTORY_P8_COALESCE_GLOBAL`, drops
    /// buffer/texture barriers strictly subsumed by `narrow::global(scope)` and packs
    /// remaining buffer + global groups into ONE `list7.Barrier(&[buf, global])` call.
    fn emit_targeted_and_wait(
        &self,
        bufs: &[hazard::PendingBufBarrier],
        texs: &[ID3D12Resource],
        scope: Option<narrow::Scope>,
    ) {
        let Some(scope) = scope else {
            if !bufs.is_empty() || !texs.is_empty() {
                self.emit_targeted_drained(bufs, texs);
            }
            return;
        };
        if !hazard::p8_coalesce_global() {
            if !bufs.is_empty() || !texs.is_empty() {
                self.emit_targeted_drained(bufs, texs);
            }
            self.record_wait(scope);
            return;
        }
        narrow::made(scope);
        let global_arr = [narrow::global(scope)];
        if !texs.is_empty() {
            if hazard::tex_subsumed_by_global(scope) {
                hazard::count_p8_n(hazard::P8Count::SubsumedByGlobal, texs.len() as u64);
            } else {
                self.emit_tex_uav_barriers(texs);
            }
        }
        let Some(list7) = &self.list7 else {
            // Legacy null UAV barrier already covers buffers + global wait.
            if !bufs.is_empty() {
                hazard::count_p8_n(hazard::P8Count::SubsumedByGlobal, bufs.len() as u64);
            }
            narrow::count(narrow::Count::Legacy);
            let null = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            // SAFETY: open command list.
            unsafe { self.list.ResourceBarrier(&[null]) };
            return;
        };
        let global_group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: global_arr.as_ptr(),
            },
        };
        if bufs.is_empty() {
            // SAFETY: open command list; `global_arr` lives across the call.
            unsafe { list7.Barrier(&[global_group]) };
            return;
        }
        if bufs.len() <= 64 {
            let mut raw = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; 64];
            let mut kept = 0usize;
            for b in bufs {
                if hazard::buf_subsumed_by_global(b.before, b.after, &global_arr[0]) {
                    continue;
                }
                // SAFETY: `b.resource` outlives `list7.Barrier` below.
                raw[kept].write(unsafe {
                    make_buffer_barrier(
                        &b.resource,
                        b.before.0,
                        b.after.0,
                        b.before.1,
                        b.after.1,
                    )
                });
                kept += 1;
            }
            let subsumed = bufs.len() - kept;
            if subsumed > 0 {
                hazard::count_p8_n(hazard::P8Count::SubsumedByGlobal, subsumed as u64);
            }
            if kept == 0 {
                // SAFETY: open command list; `global_arr` lives across the call.
                unsafe { list7.Barrier(&[global_group]) };
            } else {
                let buf_group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: kept as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: raw.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
                    },
                };
                // SAFETY: `0..kept` initialized above; `bufs` and `global_arr` live across the call.
                unsafe { list7.Barrier(&[buf_group, global_group]) };
            }
        } else {
            let mut raw: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(bufs.len());
            for b in bufs {
                if hazard::buf_subsumed_by_global(b.before, b.after, &global_arr[0]) {
                    continue;
                }
                // SAFETY: `b.resource` outlives `list7.Barrier` below.
                raw.push(unsafe {
                    make_buffer_barrier(
                        &b.resource,
                        b.before.0,
                        b.after.0,
                        b.before.1,
                        b.after.1,
                    )
                });
            }
            let subsumed = bufs.len() - raw.len();
            if subsumed > 0 {
                hazard::count_p8_n(hazard::P8Count::SubsumedByGlobal, subsumed as u64);
            }
            if raw.is_empty() {
                // SAFETY: open command list; `global_arr` lives across the call.
                unsafe { list7.Barrier(&[global_group]) };
            } else {
                let buf_group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: raw.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: raw.as_ptr(),
                    },
                };
                // SAFETY: open list; `raw` and `global_arr` live across the call.
                unsafe { list7.Barrier(&[buf_group, global_group]) };
            }
        }
    }

    /// Flushes all pending held, owed, and targeted barriers immediately before `Close()` so
    /// cross-list consumers on subsequent command lists always observe flushed writes.
    pub(crate) fn before_close(&self) {
        if !narrow::p8_close_flush_owed() {
            if self.has_pending_targeted.load(Relaxed) {
                let (bufs, texs) = {
                    let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
                    let drained = haz.drain_all_targeted();
                    self.has_pending_targeted.store(false, Relaxed);
                    drained
                };
                self.emit_targeted_drained(&bufs, &texs);
            }
            self.before_dispatch();
            return;
        }
        let has_targeted = self.has_pending_targeted.load(Relaxed);
        if !narrow::kept() {
            if has_targeted {
                let (bufs, texs) = {
                    let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
                    let drained = haz.drain_all_targeted();
                    self.has_pending_targeted.store(false, Relaxed);
                    drained
                };
                self.emit_targeted_drained(&bufs, &texs);
            }
            return;
        }
        if !self.narrowed().has_unfinished_wait() && !has_targeted {
            return;
        }
        if !hazard::defer_dispatch_barriers_active() {
            self.disarm_hazard_if_off();
            let state = self.narrowed();
            let (next, scope) = state.on_close();
            if next != state {
                self.narrow.store(next.0, Relaxed);
            }
            if let Some(scope) = scope {
                narrow::count(narrow::Count::AtClose);
                if !state.pending() {
                    narrow::count(narrow::Count::OwedOnly);
                }
                self.record_wait(scope);
            }
            return;
        }
        self.hazard_armed.store(true, Relaxed);
        let (step, bufs, texs) = {
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let (bufs, texs) = if haz.has_pending_targeted() {
                haz.drain_all_targeted()
            } else {
                (Vec::new(), Vec::new())
            };
            let step = haz.before_close(&self.narrow);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            (step, bufs, texs)
        };
        let scope = step.map(|(sc, owed_only)| {
            narrow::count(narrow::Count::AtClose);
            if owed_only {
                narrow::count(narrow::Count::OwedOnly);
            }
            sc
        });
        self.emit_targeted_and_wait(&bufs, &texs, scope);
    }

    #[inline]
    pub(crate) fn set_upcoming(&self, summary: hazard::AccessSummary) {
        self.hazard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_upcoming(summary);
    }

    pub(crate) fn narrowed(&self) -> narrow::State {
        narrow::State(self.narrow.load(Relaxed))
    }

    /// Whether any graphics draw may be un-waited on this list (`narrow` `DRAWN` / `DRAWN_READ`).
    #[inline]
    pub(crate) fn drawn_since_wait(&self) -> bool {
        !narrow::kept() || self.narrowed().drawn_since_wait()
    }

    /// Whether a UAV-writing graphics draw may be un-waited on this list (`narrow` `DRAWN | PENDING_DRAWN`).
    #[inline]
    pub(crate) fn uav_drawn_since_wait(&self) -> bool {
        !narrow::kept() || self.narrowed().uav_drawn_since_wait()
    }

    /// Holds a title wait of `kind` until the list's next action command.
    pub(crate) fn title_wait_kind(&self, kind: narrow::WaitKind) {
        let joined = if hazard::defer_dispatch_barriers_active() {
            self.hazard_armed.store(true, Relaxed);
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let j = haz.title_wait(&self.narrow, kind);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            j
        } else {
            self.disarm_hazard_if_off();
            let (state, joined) = self.narrowed().wait();
            self.narrow.store(state.0, Relaxed);
            joined
        };
        narrow::count(narrow::Count::Held);
        if joined {
            narrow::count(narrow::Count::Joined);
        }
    }

    /// Holds a named-resource barrier wait until a conflicting dispatch or draw/other command.
    pub(crate) fn title_wait_buffers(
        &self,
        kind: narrow::WaitKind,
        named_reads: &hazard::ResourceSet,
        named_writes: &hazard::ResourceSet,
    ) {
        let joined = if hazard::defer_dispatch_barriers_active() {
            self.hazard_armed.store(true, Relaxed);
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let j = haz.title_wait_buffers(&self.narrow, kind, named_reads, named_writes);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            j
        } else {
            self.disarm_hazard_if_off();
            let (state, joined) = self.narrowed().wait();
            self.narrow.store(state.0, Relaxed);
            joined
        };
        narrow::count(narrow::Count::Held);
        if joined {
            narrow::count(narrow::Count::Joined);
        }
    }

    /// Holds a title wait scoped to `sync_graphics_before` (`false` = compute-only).
    #[allow(dead_code)]
    pub(crate) fn title_wait_scoped(&self, sync_graphics_before: bool) {
        self.title_wait_kind(if sync_graphics_before {
            narrow::WaitKind::GraphicsAll
        } else {
            narrow::WaitKind::ComputeOnly
        });
    }

    /// Holds a title wait until the list's next action command (`VICTORY_NARROW_WAITS`).
    pub(crate) fn title_wait(&self) {
        self.title_wait_kind(narrow::WaitKind::GraphicsAll);
    }

    /// Notes that a legacy full null-UAV barrier was just emitted on the list.
    pub(crate) fn full_wait(&self, fetch: bool) {
        if !narrow::kept() {
            return;
        }
        let absorbed = if hazard::defer_dispatch_barriers_active() {
            self.hazard_armed.store(true, Relaxed);
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let a = haz.full_wait(&self.narrow, fetch);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            a
        } else {
            self.disarm_hazard_if_off();
            let state = self.narrowed();
            let (next, absorbed) = state.full(fetch);
            self.narrow.store(next.0, Relaxed);
            absorbed
        };
        if absorbed {
            narrow::count(narrow::Count::Absorbed);
        }
    }

    /// Emits resource barriers directly without prematurely widening a held
    /// `title_wait()` into `AtOther`, and routes any `VICTORY_CAST_E5` texture
    /// barrier to `ID3D12GraphicsCommandList7::Barrier` (`D3D12_TEXTURE_BARRIER`).
    ///
    /// # Safety
    /// Open command list; all referenced resources are live.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if barriers.iter().any(waits_for_all) {
            self.full_wait(false);
        }
        // SAFETY: caller guarantees open list and live resources.
        unsafe { super::emit_barriers(&self.list, self.list7.as_ref(), barriers) };
    }

    fn before_plain(&self, what: narrow::Use) {
        let state = self.narrowed();
        let (next, scope) = state.before(what);
        if next != state {
            self.narrow.store(next.0, Relaxed);
        }
        if let Some(scope) = scope {
            match what {
                narrow::Use::Dispatch { .. } => {
                    narrow::count(narrow::Count::AtDispatch);
                    hazard::count(if scope.drawn {
                        hazard::Count::ShadersToCompute
                    } else {
                        hazard::Count::ComputeToCompute
                    });
                }
                narrow::Use::Draw { .. } => narrow::count(narrow::Count::AtDraw),
                narrow::Use::Other => narrow::count(narrow::Count::AtOther),
            }
            if !state.pending() {
                narrow::count(narrow::Count::OwedOnly);
            }
            self.record_wait(scope);
        }
    }

    fn before_dispatch_with(&self, fetch: bool) {
        if !narrow::kept() {
            return;
        }
        let wide = narrow::wide_after();
        if !hazard::defer_dispatch_barriers_active() {
            self.disarm_hazard_if_off();
            self.before_plain(narrow::Use::Dispatch { wide, fetch });
            return;
        }
        if !self.needs_upcoming(fetch) {
            return;
        }
        self.hazard_armed.store(true, Relaxed);
        let (step, bufs, texs) = {
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let out = haz.before_dispatch_targeted(&self.narrow, wide, fetch);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(haz.has_pending_targeted(), Relaxed);
            out
        };
        match step {
            hazard::DispatchStep::Emit { scope, owed_only } => {
                narrow::count(narrow::Count::AtDispatch);
                if owed_only {
                    narrow::count(narrow::Count::OwedOnly);
                }
                self.emit_targeted_and_wait(&bufs, &texs, Some(scope));
            }
            hazard::DispatchStep::EmitWarExec => {
                if !bufs.is_empty() || !texs.is_empty() {
                    self.emit_targeted_drained(&bufs, &texs);
                }
                narrow::count(narrow::Count::AtDispatch);
                self.record_war_exec_wait();
            }
            hazard::DispatchStep::Deferred | hazard::DispatchStep::NoWait => {
                if !bufs.is_empty() || !texs.is_empty() {
                    self.emit_targeted_drained(&bufs, &texs);
                }
            }
        }
    }

    pub(crate) fn before_dispatch(&self) {
        self.before_dispatch_with(false);
    }

    pub(crate) fn before_dispatch_indirect(&self) {
        self.before_dispatch_with(true);
    }

    pub(crate) fn before_draw(&self, fetch: bool, writes_uav: bool) {
        if !narrow::kept() {
            return;
        }
        if !hazard::defer_dispatch_barriers_active() {
            self.disarm_hazard_if_off();
            self.before_plain(narrow::Use::Draw {
                fetch,
                writes_uav: true,
            });
            return;
        }
        self.hazard_armed.store(true, Relaxed);
        let (step, bufs, texs) = {
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let (bufs, texs) = if haz.has_pending_targeted() {
                haz.drain_all_targeted()
            } else {
                (Vec::new(), Vec::new())
            };
            let step = haz.before_draw(&self.narrow, fetch, writes_uav);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            (step, bufs, texs)
        };
        let scope = step.map(|(sc, owed_only)| {
            narrow::count(narrow::Count::AtDraw);
            if owed_only {
                narrow::count(narrow::Count::OwedOnly);
            }
            sc
        });
        self.emit_targeted_and_wait(&bufs, &texs, scope);
    }

    fn record_war_exec_wait(&self) {
        if let Some(list7) = &self.list7 {
            let barrier = [narrow::global_war_exec()];
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: barrier.as_ptr(),
                },
            };
            // SAFETY: open command list; `barrier` lives across the call.
            unsafe { list7.Barrier(&[group]) };
            return;
        }
        self.record_wait(narrow::Scope {
            drawn: false,
            after: narrow::COMPUTE,
        });
    }

    fn record_wait(&self, scope: narrow::Scope) {
        narrow::made(scope);
        if let Some(list7) = &self.list7 {
            let barrier = [narrow::global(scope)];
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: barrier.as_ptr(),
                },
            };
            // SAFETY: open command list; `barrier` lives across the call.
            unsafe { list7.Barrier(&[group]) };
            return;
        }
        narrow::count(narrow::Count::Legacy);
        let null = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        // SAFETY: open command list.
        unsafe { self.list.ResourceBarrier(&[null]) };
    }

    fn wait_due(&self) {
        let has_targeted = self.has_pending_targeted.load(Relaxed);
        if !narrow::State(self.narrow.load(Relaxed)).pending() && !has_targeted {
            return;
        }
        if !hazard::defer_dispatch_barriers_active() {
            self.disarm_hazard_if_off();
            self.before_plain(narrow::Use::Other);
            return;
        }
        self.hazard_armed.store(true, Relaxed);
        let (step, bufs, texs) = {
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let (bufs, texs) = if haz.has_pending_targeted() {
                haz.drain_all_targeted()
            } else {
                (Vec::new(), Vec::new())
            };
            let step = haz.before_other(&self.narrow);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            (step, bufs, texs)
        };
        let scope = step.map(|(sc, owed_only)| {
            narrow::count(narrow::Count::AtOther);
            if owed_only {
                narrow::count(narrow::Count::OwedOnly);
            }
            sc
        });
        self.emit_targeted_and_wait(&bufs, &texs, scope);
    }

    fn untracked_action(&self) {
        if !narrow::kept() {
            return;
        }
        if !hazard::defer_dispatch_barriers_active() {
            self.disarm_hazard_if_off();
            if narrow::State(self.narrow.load(Relaxed)).pending() {
                self.before_plain(narrow::Use::Other);
            }
            return;
        }
        self.hazard_armed.store(true, Relaxed);
        let (step, bufs, texs) = {
            let mut haz = self.hazard.lock().unwrap_or_else(|e| e.into_inner());
            let (bufs, texs) = if haz.has_pending_targeted() {
                haz.drain_all_targeted()
            } else {
                (Vec::new(), Vec::new())
            };
            let step = haz.before_other(&self.narrow);
            self.active_opaque.store(haz.is_active_opaque(), Relaxed);
            self.has_pending_targeted.store(false, Relaxed);
            (step, bufs, texs)
        };
        let scope = step.map(|(sc, owed_only)| {
            narrow::count(narrow::Count::AtOther);
            if owed_only {
                narrow::count(narrow::Count::OwedOnly);
            }
            sc
        });
        self.emit_targeted_and_wait(&bufs, &texs, scope);
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    #[inline]
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        self.untracked_action();
        &self.list
    }
}

/// Constructs an Enhanced `D3D12_BUFFER_BARRIER` borrowing `buf` without COM refcount churn.
///
/// # Safety
/// `buf` must outlive the returned `D3D12_BUFFER_BARRIER` (used immediately in `Barrier`).
#[inline]
pub(crate) unsafe fn make_buffer_barrier(
    buf: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: `ManuallyDrop<Option<ID3D12Resource>>` has the same pointer layout as
        // `ID3D12Resource` (`NonNull<c_void>`); `buf` outlives the immediate `Barrier` call.
        pResource: unsafe { std::mem::transmute_copy(buf) },
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Emits Enhanced `D3D12_BUFFER_BARRIER`s on `list7`.
///
/// # Safety
/// Open command list; all referenced buffer resources are live.
#[inline]
pub(crate) unsafe fn emit_buffer_barriers(
    list7: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_BUFFER_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr(),
        },
    };
    // SAFETY: open command list and live borrowed buffer pointers.
    unsafe { list7.Barrier(&[group]) };
}
