//! Wrapper around [`ID3D12GraphicsCommandList`] on [`super::HostList`] that
//! holds the title's `barrier_groups` waits and emits narrowed Enhanced Global
//! Barriers right before the next command (`super::narrow`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

use super::narrow;

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    narrow: AtomicU8,
    list7: OnceLock<Option<ID3D12GraphicsCommandList7>>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            narrow: AtomicU8::new(narrow::State::START.0),
            list7: OnceLock::new(),
        }
    }

    /// Underlying D3D12 command list without flushing held waits (for reset or
    /// casting an already-closed list for `ExecuteCommandLists`).
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Resets narrowed barrier tracking at the start of a new list recording.
    pub(crate) fn restart(&self) {
        self.narrow.store(narrow::State::START.0, Relaxed);
    }

    pub(crate) fn narrowed(&self) -> narrow::State {
        narrow::State(self.narrow.load(Relaxed))
    }

    /// Holds a title wait until the list's next command (`VICTORY_NARROW_WAITS`).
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
        let list7 = self
            .list7
            .get_or_init(|| windows::core::Interface::cast(&self.list).ok());
        if let Some(list7) = list7 {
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
