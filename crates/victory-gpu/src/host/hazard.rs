//! Per-list compute dispatch resource-hazard tracking for lossless deferral of
//! narrowed D3D12 Global Barriers (`VICTORY_DEFER_DISPATCH_BARRIERS`, default
//! on unless `"0"`, and switchable live via `VICTORY_AB`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::narrow;

/// Inline resource capacity before falling back to conservative `opaque = true`.
pub(crate) const MAX_RESOURCES: usize = 64;

/// Whether Wave 7A dispatch barrier deferral, non-UAV-draw `DRAWN` scoping,
/// and `CAST_E5` targeted UAV texture barriers are active (`VICTORY_AB`
/// override first, else `VICTORY_DEFER_DISPATCH_BARRIERS != "0"`).
#[inline]
pub(crate) fn defer_dispatch_barriers_active() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_DEFER_DISPATCH_BARRIERS") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DEFER_DISPATCH_BARRIERS").is_none_or(|v| v != "0")
    })
}

/// Whether pure compute->compute Write-After-Read hazards emit an execution-only
/// `NO_ACCESS -> NO_ACCESS` global barrier (default on unless
/// `VICTORY_WAR_EXEC_BARRIER=0`), preserving any un-flushed `latched_writes`
/// for later RAW/WAW barriers without paying an L1/L2 UAV cache flush on WAR.
#[inline]
pub(crate) fn war_exec_only_active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WAR_EXEC_BARRIER").is_none_or(|v| v != "0")
    })
}

/// Zero-allocation resource pointer set (`ID3D12Resource::as_raw() as usize`)
/// backed by a 256-bit 2-hash Bloom filter and a 64-slot exact inline array,
/// tracking buffer vs texture opacity independently (`bit 0`: `0` = buffer, `1` = texture).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResourceSet {
    bloom: [u64; 4],
    items: [usize; MAX_RESOURCES],
    len: u8,
    has_buf: bool,
    has_tex: bool,
    pub(crate) opaque_buf: bool,
    pub(crate) opaque_tex: bool,
}

impl ResourceSet {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            bloom: [0; 4],
            items: [0; MAX_RESOURCES],
            len: 0,
            has_buf: false,
            has_tex: false,
            opaque_buf: false,
            opaque_tex: false,
        }
    }

    #[inline]
    pub(crate) const fn opaque() -> Self {
        Self {
            bloom: [0; 4],
            items: [0; MAX_RESOURCES],
            len: 0,
            has_buf: false,
            has_tex: false,
            opaque_buf: true,
            opaque_tex: true,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        !self.opaque_buf && !self.opaque_tex && self.len == 0
    }

    #[inline]
    pub(crate) fn any_opaque(&self) -> bool {
        self.opaque_buf || self.opaque_tex
    }

    #[inline]
    pub(crate) fn is_fully_opaque(&self) -> bool {
        self.opaque_buf && self.opaque_tex
    }

    #[inline]
    pub(crate) fn set_opaque(&mut self) {
        self.opaque_buf = true;
        self.opaque_tex = true;
    }

    #[inline]
    fn bloom_bits(id: usize) -> (usize, u64, usize, u64) {
        let h = (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let b1 = (h >> 56) as usize;
        let b2 = ((h >> 48) & 0xff) as usize;
        (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
    }

    #[inline]
    fn bloom_may_contain(&self, id: usize) -> bool {
        let (w1, m1, w2, m2) = Self::bloom_bits(id);
        (self.bloom[w1] & m1) != 0 && (self.bloom[w2] & m2) != 0
    }

    #[inline]
    fn insert_tagged(&mut self, tagged: usize, is_tex: bool) {
        if is_tex {
            if self.opaque_tex {
                return;
            }
        } else if self.opaque_buf {
            return;
        }
        let (w1, m1, w2, m2) = Self::bloom_bits(tagged);
        let n = usize::from(self.len);
        if (self.bloom[w1] & m1) != 0
            && (self.bloom[w2] & m2) != 0
            && self.items[..n].contains(&tagged)
        {
            return;
        }
        if n >= MAX_RESOURCES {
            if is_tex {
                self.opaque_tex = true;
            } else {
                self.opaque_buf = true;
            }
            return;
        }
        self.bloom[w1] |= m1;
        self.bloom[w2] |= m2;
        self.items[n] = tagged;
        self.len += 1;
        if is_tex {
            self.has_tex = true;
        } else {
            self.has_buf = true;
        }
    }

    #[inline]
    pub(crate) fn insert_buf(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        self.insert_tagged(id & !1, false);
    }

    #[inline]
    pub(crate) fn insert_tex(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        self.insert_tagged((id & !1) | 1, true);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn insert(&mut self, id: usize) {
        self.insert_buf(id);
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: &Self) {
        if other.opaque_buf {
            self.opaque_buf = true;
        }
        if other.opaque_tex {
            self.opaque_tex = true;
        }
        if self.opaque_buf && self.opaque_tex {
            return;
        }
        for &tagged in &other.items[..usize::from(other.len)] {
            let is_tex = (tagged & 1) != 0;
            self.insert_tagged(tagged, is_tex);
            if self.opaque_buf && self.opaque_tex {
                return;
            }
        }
    }

    #[inline]
    pub(crate) fn intersects_via_opaque(&self, other: &Self) -> bool {
        (self.opaque_buf && (other.opaque_buf || other.has_buf))
            || (other.opaque_buf && self.has_buf)
            || (self.opaque_tex && (other.opaque_tex || other.has_tex))
            || (other.opaque_tex && self.has_tex)
    }

    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        if self.intersects_via_opaque(other) {
            return true;
        }
        if (!self.has_buf || !other.has_buf) && (!self.has_tex || !other.has_tex) {
            return false;
        }
        if ((self.bloom[0] & other.bloom[0])
            | (self.bloom[1] & other.bloom[1])
            | (self.bloom[2] & other.bloom[2])
            | (self.bloom[3] & other.bloom[3]))
            == 0
        {
            return false;
        }
        let (small, large) = if self.len <= other.len {
            (self, other)
        } else {
            (other, self)
        };
        let large_slice = &large.items[..usize::from(large.len)];
        for &tagged in &small.items[..usize::from(small.len)] {
            if large.bloom_may_contain(tagged) && large_slice.contains(&tagged) {
                return true;
            }
        }
        false
    }
}

/// Resource reads and writes collected for an upcoming compute dispatch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AccessSummary {
    pub(crate) reads: ResourceSet,
    pub(crate) writes: ResourceSet,
}

impl AccessSummary {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            reads: ResourceSet::empty(),
            writes: ResourceSet::empty(),
        }
    }

    #[inline]
    pub(crate) const fn opaque() -> Self {
        Self {
            reads: ResourceSet::opaque(),
            writes: ResourceSet::opaque(),
        }
    }

    #[inline]
    pub(crate) fn is_opaque(&self) -> bool {
        self.reads.is_fully_opaque() && self.writes.is_fully_opaque()
    }
}

/// Outcome of evaluating a compute dispatch against held narrowed barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchStep {
    /// Held `PENDING` wait was safely deferred past this dispatch.
    Deferred,
    /// No wait was pending or owed for this dispatch.
    NoWait,
    /// A global barrier must be emitted immediately before this dispatch.
    Emit {
        scope: narrow::Scope,
        owed_only: bool,
    },
    /// Execution-only compute->compute barrier (`NO_ACCESS -> NO_ACCESS`) for
    /// a pure Write-After-Read hazard with zero RAW/WAW conflict.
    EmitWarExec,
}

/// Per-list hazard state owned by [`super::rec::Rec`].
pub(crate) struct HazardState {
    pub(crate) active_reads: ResourceSet,
    pub(crate) active_writes: ResourceSet,
    pub(crate) latched_reads: ResourceSet,
    pub(crate) latched_writes: ResourceSet,
    /// Graphics draw ran since the last barrier with `scope.drawn == true`.
    pub(crate) had_graphics_draw: bool,
    /// UAV-writing graphics draw ran since the last barrier with `scope.drawn == true`.
    pub(crate) had_uav_draw: bool,
    /// Populated by `draw::State` immediately before `before_dispatch*`.
    pub(crate) upcoming: Option<AccessSummary>,
}

impl HazardState {
    pub(crate) const fn new() -> Self {
        Self {
            active_reads: ResourceSet::opaque(),
            active_writes: ResourceSet::opaque(),
            latched_reads: ResourceSet::empty(),
            latched_writes: ResourceSet::empty(),
            had_graphics_draw: true,
            had_uav_draw: true,
            upcoming: None,
        }
    }

    #[cfg(test)]
    pub(crate) const fn new_clean() -> Self {
        Self {
            active_reads: ResourceSet::empty(),
            active_writes: ResourceSet::empty(),
            latched_reads: ResourceSet::empty(),
            latched_writes: ResourceSet::empty(),
            had_graphics_draw: false,
            had_uav_draw: false,
            upcoming: None,
        }
    }

    pub(crate) fn restart(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub(crate) fn is_active_opaque(&self) -> bool {
        self.active_reads.is_fully_opaque() && self.active_writes.is_fully_opaque()
    }

    #[inline]
    pub(crate) fn set_upcoming(&mut self, summary: AccessSummary) {
        self.upcoming = Some(summary);
    }

    #[inline]
    pub(crate) fn take_upcoming(&mut self) -> AccessSummary {
        self.upcoming.take().unwrap_or_else(AccessSummary::opaque)
    }

    #[inline]
    pub(crate) fn mark_opaque(&mut self) {
        self.active_reads.set_opaque();
        self.active_writes.set_opaque();
        self.had_graphics_draw = true;
        self.had_uav_draw = true;
        self.upcoming = None;
    }

    fn on_barrier_emitted(&mut self, scope: narrow::Scope) {
        if scope.after & narrow::COMPUTE != 0 {
            self.latched_reads = ResourceSet::empty();
            self.latched_writes = ResourceSet::empty();
            self.active_reads = ResourceSet::empty();
            self.active_writes = ResourceSet::empty();
            if scope.drawn {
                self.had_graphics_draw = false;
                self.had_uav_draw = false;
            }
        }
    }

    /// Latches accumulated accesses on a title barrier and updates `narrow_atomic`.
    /// Returns `joined_existing_pending`.
    pub(crate) fn title_wait(
        &mut self,
        narrow_atomic: &AtomicU8,
        kind: narrow::WaitKind,
    ) -> bool {
        self.latched_reads.merge(&self.active_reads);
        self.latched_writes.merge(&self.active_writes);
        self.active_reads = ResourceSet::empty();
        self.active_writes = ResourceSet::empty();
        match kind {
            narrow::WaitKind::ComputeOnly => {}
            narrow::WaitKind::GraphicsUav => {
                if self.had_uav_draw {
                    self.latched_reads.set_opaque();
                    self.latched_writes.set_opaque();
                }
            }
            narrow::WaitKind::GraphicsAll => {
                if self.had_graphics_draw {
                    self.latched_reads.set_opaque();
                }
                if self.had_uav_draw {
                    self.latched_writes.set_opaque();
                }
            }
        }
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, joined) = state.wait_kind(kind);
        narrow_atomic.store(next.0, Relaxed);
        joined
    }

    /// Latches exact host resources named by a targeted barrier group without
    /// polluting `latched_*` with unrelated active bindless/texture/buffer accesses.
    pub(crate) fn title_wait_buffers(
        &mut self,
        narrow_atomic: &AtomicU8,
        kind: narrow::WaitKind,
        named_reads: &ResourceSet,
        named_writes: &ResourceSet,
    ) -> bool {
        self.latched_reads.merge(named_reads);
        self.latched_writes.merge(named_writes);
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, joined) = state.wait_kind(kind);
        narrow_atomic.store(next.0, Relaxed);
        joined
    }

    /// Evaluates whether a held barrier can be deferred past the upcoming
    /// compute dispatch, or flushes and seeds `active_*` with `upcoming`.
    pub(crate) fn before_dispatch(
        &mut self,
        narrow_atomic: &AtomicU8,
        wide: bool,
        fetch: bool,
    ) -> DispatchStep {
        let b = self.take_upcoming();
        let state = narrow::State(narrow_atomic.load(Relaxed));
        if state.pending() && !wide && !(fetch && state.owed_fetch()) {
            let raw_conflict = b.reads.intersects(&self.latched_writes);
            let waw_conflict = b.writes.intersects(&self.latched_writes);
            let war_conflict = b.writes.intersects(&self.latched_reads);
            if !(raw_conflict || waw_conflict || war_conflict) {
                self.active_reads.merge(&b.reads);
                self.active_writes.merge(&b.writes);
                count(Count::Deferred);
                return DispatchStep::Deferred;
            }
            if !raw_conflict
                && !waw_conflict
                && war_conflict
                && !fetch
                && !state.pending_drawn()
                && war_exec_only_active()
            {
                // Execution-only barrier drains prior compute reads without flushing caches.
                // Clear `latched_reads` (and `active_reads`, also drained); preserve
                // `latched_writes` and `PENDING` if any prior write still needs a cache flush.
                self.latched_reads = ResourceSet::empty();
                self.active_reads = ResourceSet::empty();
                if self.latched_writes.is_empty() {
                    let (next, _) = state.before(narrow::Use::Dispatch { wide: false, fetch: false });
                    if next != state {
                        narrow_atomic.store(next.0, Relaxed);
                    }
                }
                self.active_reads.merge(&b.reads);
                self.active_writes.merge(&b.writes);
                count(Count::WarExecOnly);
                return DispatchStep::EmitWarExec;
            }
            let via_opaque = b.reads.intersects_via_opaque(&self.latched_writes)
                || b.writes.intersects_via_opaque(&self.latched_writes)
                || b.writes.intersects_via_opaque(&self.latched_reads);
            count(if via_opaque {
                Count::FlushOpaque
            } else {
                Count::FlushHazard
            });
        } else if state.pending() {
            let any_opaque = self.latched_reads.any_opaque()
                || self.latched_writes.any_opaque()
                || b.reads.any_opaque()
                || b.writes.any_opaque();
            if any_opaque {
                count(Count::FlushOpaque);
            } else {
                count(Count::FlushHazard);
            }
        }
        let (next, scope) = state.before(narrow::Use::Dispatch { wide, fetch });
        if next != state {
            narrow_atomic.store(next.0, Relaxed);
        }
        match scope {
            Some(scope) => {
                self.on_barrier_emitted(scope);
                self.active_reads.merge(&b.reads);
                self.active_writes.merge(&b.writes);
                count(if scope.drawn {
                    Count::ShadersToCompute
                } else {
                    Count::ComputeToCompute
                });
                DispatchStep::Emit {
                    scope,
                    owed_only: !state.pending(),
                }
            }
            None => {
                self.active_reads.merge(&b.reads);
                self.active_writes.merge(&b.writes);
                DispatchStep::NoWait
            }
        }
    }

    pub(crate) fn before_draw(
        &mut self,
        narrow_atomic: &AtomicU8,
        fetch: bool,
        writes_uav: bool,
    ) -> Option<(narrow::Scope, bool)> {
        self.upcoming = None;
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, scope) = state.before(narrow::Use::Draw { fetch, writes_uav });
        if next != state {
            narrow_atomic.store(next.0, Relaxed);
        }
        let out = scope.map(|sc| {
            self.on_barrier_emitted(sc);
            (sc, !state.pending())
        });
        self.had_graphics_draw = true;
        if writes_uav {
            self.had_uav_draw = true;
        }
        out
    }

    pub(crate) fn before_other(
        &mut self,
        narrow_atomic: &AtomicU8,
    ) -> Option<(narrow::Scope, bool)> {
        self.upcoming = None;
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, scope) = state.before(narrow::Use::Other);
        if next != state {
            narrow_atomic.store(next.0, Relaxed);
        }
        let out = scope.map(|sc| {
            self.on_barrier_emitted(sc);
            (sc, !state.pending())
        });
        self.mark_opaque();
        out
    }

    pub(crate) fn full_wait(&mut self, narrow_atomic: &AtomicU8, fetch: bool) -> bool {
        self.upcoming = None;
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, absorbed) = state.full(fetch);
        narrow_atomic.store(next.0, Relaxed);
        self.latched_reads = ResourceSet::empty();
        self.latched_writes = ResourceSet::empty();
        self.active_reads = ResourceSet::empty();
        self.active_writes = ResourceSet::empty();
        self.had_graphics_draw = false;
        self.had_uav_draw = false;
        absorbed
    }
}

static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[derive(Clone, Copy)]
pub(crate) enum Count {
    Deferred,
    FlushHazard,
    FlushOpaque,
    ComputeToCompute,
    ShadersToCompute,
    CastE5Targeted,
    WarExecOnly,
}

#[inline]
pub(crate) fn count(what: Count) {
    COUNTS[what as usize].fetch_add(1, Relaxed);
}

pub(crate) fn line(frames: f64) {
    let f = frames.max(1.0);
    let vals = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / f);
    if vals.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "dispatch hazard deferral per frame (VICTORY_DEFER_DISPATCH_BARRIERS: now {}): \
         {:.0} deferred, {:.0} war-exec-only, {:.0} hazard flushes, {:.0} opaque flushes; \
         dispatch scopes: compute->compute {:.0}, shaders->compute {:.0}; \
         cast_e5 targeted {:.0}",
        if defer_dispatch_barriers_active() { "on" } else { "off" },
        vals[Count::Deferred as usize],
        vals[Count::WarExecOnly as usize],
        vals[Count::FlushHazard as usize],
        vals[Count::FlushOpaque as usize],
        vals[Count::ComputeToCompute as usize],
        vals[Count::ShadersToCompute as usize],
        vals[Count::CastE5Targeted as usize],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::narrow::{COMPUTE, FETCH, GRAPHICS, Scope, WaitKind};

    fn summary(reads: &[usize], writes: &[usize]) -> AccessSummary {
        let mut s = AccessSummary::empty();
        for &r in reads {
            s.reads.insert(r);
        }
        for &w in writes {
            s.reads.insert(w);
            s.writes.insert(w);
        }
        s
    }

    fn read_only_summary(reads: &[usize], raw_writes: &[usize]) -> AccessSummary {
        let mut s = AccessSummary::empty();
        for &r in reads {
            s.reads.insert(r);
        }
        for &w in raw_writes {
            s.writes.insert(w);
        }
        s
    }

    #[test]
    fn independent_dispatches_defer_until_raw_consumer_arrives() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Dispatch A writes Buf1 (0x1000).
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);

        // Title issues compute barrier -> held.
        assert!(!haz.title_wait(&narrow, WaitKind::ComputeOnly));

        // Dispatch B reads Buf2 (0x2000), writes Buf3 (0x3000) -> DEFERRED (0 barriers!).
        haz.set_upcoming(summary(&[0x2000], &[0x3000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);
        assert!(narrow::State(narrow.load(Relaxed)).pending());

        // Dispatch C reads Buf1 (0x1000) -> RAW conflict with A -> FLUSHED (1 barrier ordering A -> C)!
        haz.set_upcoming(summary(&[0x1000], &[]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );
        assert!(!narrow::State(narrow.load(Relaxed)).pending());
    }

    #[test]
    fn waw_hazard_flushes_immediately() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Dispatch A writes Buf1.
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);

        haz.title_wait(&narrow, WaitKind::ComputeOnly);

        // Dispatch B writes Buf1 (even without reading) -> WAW -> FLUSHED.
        haz.set_upcoming(read_only_summary(&[], &[0x1000]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );
    }

    #[test]
    fn war_hazard_flushes_immediately() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Dispatch A reads Buf1 only.
        haz.set_upcoming(read_only_summary(&[0x1000], &[]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);

        haz.title_wait(&narrow, WaitKind::ComputeOnly);

        // Dispatch B writes Buf1 -> pure compute->compute WAR -> execution-only barrier (no cache flush).
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::EmitWarExec);
        assert!(!narrow::State(narrow.load(Relaxed)).pending());

        // RAR (Read-After-Read) on Buf2 must DEFER cleanly.
        haz.set_upcoming(read_only_summary(&[0x2000], &[]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(read_only_summary(&[0x2000], &[]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);
    }

    #[test]
    fn war_exec_only_preserves_unflushed_latched_writes_for_later_raw() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Dispatch A reads Buf1 and writes Buf2.
        haz.set_upcoming(read_only_summary(&[0x1000], &[0x2000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);

        // Dispatch B writes Buf1 only -> pure WAR on Buf1, disjoint from Buf2 write.
        // Must emit execution-only WAR barrier AND keep `PENDING` + `latched_writes={Buf2}`!
        haz.set_upcoming(read_only_summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::EmitWarExec);
        assert!(narrow::State(narrow.load(Relaxed)).pending());

        // Dispatch C reads Buf2 -> RAW conflict with A's un-flushed write -> MUST emit full cache-flushing barrier!
        haz.set_upcoming(read_only_summary(&[0x2000], &[]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );
        assert!(!narrow::State(narrow.load(Relaxed)).pending());
    }

    #[test]
    fn opaque_fallback_flushes_when_bindless_or_raw_memory_used() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Case 1: Upcoming Dispatch B uses SLOT_MEMORY / uses_resource_heap (opaque).
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(AccessSummary::opaque());
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // Clear opaque from B via barrier so we test Case 2 cleanly.
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(summary(&[0x9000], &[]));
        let _ = haz.before_dispatch(&narrow, false, false);

        // Case 2: Prior Dispatch A was opaque (e.g. unset upcoming / external / SLOT_MEMORY).
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(summary(&[0x2000], &[0x3000]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // Case 3: ResourceSet overflow past MAX_RESOURCES falls back to opaque_buf and flushes.
        let mut overflow = AccessSummary::empty();
        for i in 1..=(MAX_RESOURCES + 1) {
            overflow.writes.insert(i * 0x100);
        }
        assert!(overflow.writes.opaque_buf);
        assert!(!overflow.writes.opaque_tex);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(overflow);
        assert!(matches!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit { .. }
        ));
    }

    #[test]
    fn rtv_only_draw_narrows_compute_barriers_while_preserving_drawn_for_graphics_inclusive_war() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // RTV-only Draw (`writes_uav = false`).
        assert_eq!(haz.before_draw(&narrow, false, false), None);

        // Dispatch A writes Buf1.
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);

        // Compute-only title_wait followed by conflicting Dispatch B -> emits `compute->compute` (`drawn == false`)!
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(summary(&[0x1000], &[0x2000]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // Even a UAV-only graphics-sync barrier (`GraphicsUav`) stays `drawn == false` after RTV-only draw!
        haz.title_wait(&narrow, WaitKind::GraphicsUav);
        haz.set_upcoming(summary(&[0x2000], &[0x3000]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // Subsequent graphics-inclusive / WAR barrier (`GraphicsAll`) STILL remembers `DRAWN` (`drawn == true`)
        // and refuses to defer even when Dispatch C's buffers are disjoint from Compute B!
        haz.title_wait(&narrow, WaitKind::GraphicsAll);
        haz.set_upcoming(summary(&[0x8000], &[0x9000]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: true,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // Once that `drawn == true` barrier has flushed, subsequent `GraphicsAll` barriers with no new draw have `drawn == false`.
        haz.title_wait(&narrow, WaitKind::GraphicsAll);
        haz.set_upcoming(summary(&[0x9000], &[]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );
    }

    #[test]
    fn deferred_wait_still_flushes_at_draw_and_indirect_owed_fetch_is_honored() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // Dispatch A writes Buf1 -> title_wait -> Dispatch B (disjoint, deferred) -> Draw flushes!
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(summary(&[0x2000], &[0x3000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);

        assert_eq!(
            haz.before_draw(&narrow, false, false),
            Some((
                Scope {
                    drawn: false,
                    after: COMPUTE | GRAPHICS,
                },
                false,
            ))
        );
        // `before_draw` left `OWED_FETCH` set since `fetch == false` on the draw:
        assert!(narrow::State(narrow.load(Relaxed)).owed_fetch());

        // Now Dispatch C writes Buf4 -> title_wait(ComputeOnly) -> Indirect Dispatch D (`fetch == true`):
        // Must NOT defer because `OWED_FETCH` is due from earlier barrier!
        haz.set_upcoming(summary(&[], &[0x4000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(summary(&[0x5000], &[]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, true),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE | FETCH,
                },
                owed_only: false,
            }
        );
    }

    #[test]
    fn split_reads_opaque_defers_when_writes_and_latched_writes_do_not_intersect() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        // 1) RTV-only draw -> GraphicsAll wait sets `latched_reads = opaque`, `latched_writes = empty`.
        // Upcoming bindless-SRV read-only compute dispatch (`reads = opaque`, `writes = empty`) has
        // zero RAW/WAW/WAR conflicts and safely defers while preserving `drawn` for a later writer!
        assert_eq!(haz.before_draw(&narrow, false, false), None);
        haz.title_wait(&narrow, WaitKind::GraphicsAll);
        let mut bindless_ro = AccessSummary::empty();
        bindless_ro.reads.set_opaque();
        haz.set_upcoming(bindless_ro);
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);

        // Next dispatch writes `0x7000` -> WAR against `latched_reads` flushes with `drawn: true`!
        let mut bindless_writer = AccessSummary::empty();
        bindless_writer.reads.set_opaque();
        bindless_writer.writes.insert(0x7000);
        haz.set_upcoming(bindless_writer);
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: true,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        // 2) `bindless_writer` seeded `active_reads = opaque, active_writes = {0x7000}`.
        // After `ComputeOnly` wait, an upcoming dispatch with known reads `{0x8000}` and EMPTY writes
        // has `reads ∩ {0x7000} == empty` and `empty ∩ latched == empty` -> safely defers!
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(read_only_summary(&[0x8000], &[]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);
    }

    #[test]
    fn buffer_vs_texture_opaque_and_named_buffer_waits_do_not_falsely_collide() {
        let narrow = AtomicU8::new(0);
        let mut haz = HazardState::new_clean();

        let mut a = AccessSummary::empty();
        a.reads.opaque_tex = true;
        a.writes.insert_buf(0x1000);
        a.reads.insert_buf(0x1000);
        haz.set_upcoming(a);
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);

        let mut named_w = ResourceSet::empty();
        named_w.insert_buf(0x1000);
        haz.title_wait_buffers(&narrow, WaitKind::GraphicsUav, &ResourceSet::empty(), &named_w);

        let mut b = AccessSummary::empty();
        b.reads.opaque_tex = true;
        b.reads.insert_buf(0x2000);
        b.writes.insert_buf(0x2000);
        haz.set_upcoming(b);
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);

        haz.set_upcoming(read_only_summary(&[0x1000], &[]));
        assert_eq!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        );

        let mut d = AccessSummary::empty();
        d.reads.insert_tex(0x4000);
        d.writes.insert_tex(0x4000);
        haz.set_upcoming(d);
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        haz.title_wait(&narrow, WaitKind::ComputeOnly);

        let mut e = AccessSummary::empty();
        e.reads.opaque_buf = true;
        e.reads.insert_buf(0x5000);
        e.writes.insert_buf(0x5000);
        haz.set_upcoming(e);
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::Deferred);
    }
}
