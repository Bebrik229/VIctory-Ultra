//! Wrapper around [`ID3D12GraphicsCommandList`] on [`super::HostList`] that
//! pre-caches D3D12 command-list interfaces once per list, holds the title's
//! `barrier_groups` waits, emits narrowed Enhanced Global Barriers right before
//! the next action command (`super::narrow`), and routes barriers on
//! `VICTORY_CAST_E5` textures to `D3D12_TEXTURE_BARRIER`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::narrow;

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
            narrow: AtomicU8::new(narrow::State::START.0),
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
        self.narrow.store(narrow::State::START.0, Relaxed);
    }

    pub(crate) fn narrowed(&self) -> narrow::State {
        narrow::State(self.narrow.load(Relaxed))
    }

    /// Whether any graphics draw may be un-waited on this list (`narrow` `DRAWN` bit).
    #[inline]
    pub(crate) fn drawn_since_wait(&self) -> bool {
        !narrow::kept() || self.narrowed().drawn_since_wait()
    }

    /// Holds a title wait until the list's next action command (`VICTORY_NARROW_WAITS`).
    pub(crate) fn title_wait(&self) {
        let (state, joined) = self.narrowed().wait();
        self.narrow.store(state.0, Relaxed);
        narrow::count(narrow::Count::Held);
        if joined {
            narrow::count(narrow::Count::Joined);
        }
    }

    /// Notes that a legacy full null-UAV barrier was just emitted on the list.
    pub(crate) fn full_wait(&self, fetch: bool) {
        if !narrow::kept() {
            return;
        }
        let state = self.narrowed();
        let (next, absorbed) = state.full(fetch);
        if absorbed {
            narrow::count(narrow::Count::Absorbed);
        }
        self.narrow.store(next.0, Relaxed);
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

    pub(crate) fn before(&self, what: narrow::Use) {
        if !narrow::kept() {
            return;
        }
        let state = self.narrowed();
        let (next, scope) = state.before(what);
        if next != state {
            self.narrow.store(next.0, Relaxed);
        }
        if let Some(scope) = scope {
            narrow::count(match what {
                narrow::Use::Dispatch { .. } => narrow::Count::AtDispatch,
                narrow::Use::Draw { .. } => narrow::Count::AtDraw,
                narrow::Use::Other => narrow::Count::AtOther,
            });
            if !state.pending() {
                narrow::count(narrow::Count::OwedOnly);
            }
            self.record_wait(scope);
        }
    }

    pub(crate) fn before_dispatch(&self) {
        if narrow::kept() {
            self.before(narrow::Use::Dispatch {
                wide: narrow::wide_after(),
                fetch: false,
            });
        }
    }

    pub(crate) fn before_dispatch_indirect(&self) {
        if narrow::kept() {
            self.before(narrow::Use::Dispatch {
                wide: narrow::wide_after(),
                fetch: true,
            });
        }
    }

    pub(crate) fn before_draw(&self, fetch: bool) {
        if narrow::kept() {
            self.before(narrow::Use::Draw { fetch });
        }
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
        if narrow::State(self.narrow.load(Relaxed)).pending() {
            self.before(narrow::Use::Other);
        }
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    #[inline]
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        self.wait_due();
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
