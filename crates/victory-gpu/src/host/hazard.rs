//! Per-list compute dispatch resource-hazard tracking for lossless deferral of
//! narrowed D3D12 Global Barriers (`VICTORY_DEFER_DISPATCH_BARRIERS`, default
//! on unless `"0"`, and switchable live via `VICTORY_AB`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_NON_PIXEL_SHADING, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_GLOBAL_BARRIER, ID3D12Resource,
};

use super::narrow;

/// Inline resource capacity before falling back to conservative `opaque = true`.
pub(crate) const MAX_RESOURCES: usize = 64;

/// Phase 8 independent barrier switches (all verified lossless on RTX 5070 native 1440p;
/// default ON unless explicitly set to `"0"` for bisection/diagnostics):
/// - `VICTORY_P8_SUBRANGE_SET`: byte-range interval tracking inside `ResourceSet`.
/// - `VICTORY_P8_DEFER_BUF`: defer & coalesce targeted `D3D12_BUFFER_BARRIER`s until conflict/draw/close.
/// - `VICTORY_P8_SYNC_COPY_ELIDE`: elide pure `SYNC_COPY` buffer barriers (already bracketed by `place.rs`).
/// - `VICTORY_P8_TEX_TARGETED`: defer targeted texture UAV barriers instead of escalating to global barriers.
/// - `VICTORY_P8_TEX_UAV_ELIDE`: retire pending texture barriers already satisfied by `ensure_state` transitions.
/// - `VICTORY_P8_UAV_SPLIT`: separate RAW (`UAV->SRV`), RAW+WAW (`UAV->UAV`), and WAR (`SRV->UAV`) tracking.
/// - `VICTORY_P8_ELIDE_EMPTY`: elide barriers when `active_*` is provably empty with cross-list `prior_list_dirty` guard.
#[inline]
fn env_p8(name: &'static str, slot: &'static OnceLock<bool>) -> bool {
    *slot.get_or_init(|| std::env::var_os(name).is_none_or(|v| v != "0"))
}

#[inline]
pub(crate) fn p8_subrange_set() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_SUBRANGE_SET", &ON)
}

#[inline]
pub(crate) fn p8_defer_buf() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_DEFER_BUF", &ON)
}

#[inline]
pub(crate) fn p8_sync_copy_elide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_SYNC_COPY_ELIDE", &ON)
}

#[inline]
pub(crate) fn p8_tex_targeted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_TEX_TARGETED", &ON)
}

#[inline]
pub(crate) fn p8_tex_uav_elide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_TEX_UAV_ELIDE", &ON)
}

#[inline]
pub(crate) fn p8_uav_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_UAV_SPLIT", &ON)
}

#[inline]
pub(crate) fn p8_elide_empty() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_ELIDE_EMPTY", &ON)
}

/// `VICTORY_P8_COALESCE_GLOBAL` (default on unless `"0"`): elide deferred buffer/texture
/// barriers strictly subsumed by a co-emitted `D3D12_GLOBAL_BARRIER` and pack any
/// remaining buffer + global groups into a single `ID3D12GraphicsCommandList7::Barrier`.
#[inline]
pub(crate) fn p8_coalesce_global() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_COALESCE_GLOBAL", &ON)
}

/// `VICTORY_P8_UAV_DRAWN_BUF` (default on unless `"0"`): use `uav_drawn_since_wait()`
/// instead of `drawn_since_wait()` when narrowing `ALL_SHADING` `SyncBefore` on pure
/// `UNORDERED_ACCESS` targeted buffer barriers so RTV-only draws do not force graphics drains.
#[inline]
pub(crate) fn p8_uav_drawn_buf() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_p8("VICTORY_P8_UAV_DRAWN_BUF", &ON)
}

#[inline]
fn expand_shading_sync(raw: u32) -> u32 {
    const ALL_SHADING: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const NON_PIXEL: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const VS: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const PS: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const CS: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let mut out = raw & !(ALL_SHADING | NON_PIXEL);
    if (raw & ALL_SHADING) != 0 {
        out |= VS | PS | CS;
    }
    if (raw & NON_PIXEL) != 0 {
        out |= VS | CS;
    }
    out
}

/// Returns `true` iff a targeted `D3D12_BUFFER_BARRIER` with `(before, after)` is
/// strictly subsumed by the co-emitted `D3D12_GLOBAL_BARRIER` `g` (which has
/// `AccessBefore = UNORDERED_ACCESS` and exact shader/indirect `Sync*`/`AccessAfter` bits).
#[inline]
pub(crate) fn buf_subsumed_by_global(
    before: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    after: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    g: &D3D12_GLOBAL_BARRIER,
) -> bool {
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    let sb = before.0.0 as u32;
    let sa = after.0.0 as u32;
    if (sb & SYNC_ALL) != 0 || (sa & SYNC_ALL) != 0 {
        return false;
    }
    if (expand_shading_sync(sb) & !(g.SyncBefore.0 as u32)) != 0 {
        return false;
    }
    if before.1 != D3D12_BARRIER_ACCESS_NO_ACCESS
        && before.1 != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    {
        return false;
    }
    if (expand_shading_sync(sa) & !(g.SyncAfter.0 as u32)) != 0 {
        return false;
    }
    if after.1 == D3D12_BARRIER_ACCESS_NO_ACCESS {
        return true;
    }
    after.1 != D3D12_BARRIER_ACCESS_COMMON
        && ((after.1.0 as u32) & !(g.AccessAfter.0 as u32)) == 0
}

/// Returns `true` iff pending pure-UAV texture barriers (no layout change) are
/// strictly subsumed by a co-emitted `D3D12_GLOBAL_BARRIER` for `scope`.
#[inline]
pub(crate) fn tex_subsumed_by_global(scope: narrow::Scope) -> bool {
    scope.drawn && (scope.after & (narrow::COMPUTE | narrow::GRAPHICS)) == (narrow::COMPUTE | narrow::GRAPHICS)
}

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

/// Zero-allocation resource pointer + byte-subrange set (`ID3D12Resource::as_raw() as usize`)
/// backed by a 256-bit 2-hash Bloom filter and a 64-slot exact inline array,
/// tracking buffer vs texture opacity independently (`bit 0`: `0` = buffer, `1` = texture).
///
/// When `VICTORY_P8_SUBRANGE_SET=1`, buffer entries track precise half-open byte intervals
/// `[start, end)` (`[0, u64::MAX)` for whole/unsized buffers and textures) so disjoint
/// subranges of a shared heap/MegaBuffer do not falsely collide.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResourceSet {
    bloom: [u64; 4],
    items: [usize; MAX_RESOURCES],
    starts: [u64; MAX_RESOURCES],
    ends: [u64; MAX_RESOURCES],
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
            starts: [0; MAX_RESOURCES],
            ends: [0; MAX_RESOURCES],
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
            starts: [0; MAX_RESOURCES],
            ends: [0; MAX_RESOURCES],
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
    fn insert_tagged_range(&mut self, tagged: usize, start: u64, end: u64, is_tex: bool, subrange: bool) {
        if is_tex {
            if self.opaque_tex {
                return;
            }
        } else if self.opaque_buf {
            return;
        }
        let (start, end) = if is_tex || !subrange || start >= end {
            (0u64, u64::MAX)
        } else {
            (start, end)
        };
        let (w1, m1, w2, m2) = Self::bloom_bits(tagged);
        let n = usize::from(self.len);
        let hit = (self.bloom[w1] & m1) != 0 && (self.bloom[w2] & m2) != 0;
        if hit {
            let mut first_same = None;
            for i in 0..n {
                if self.items[i] != tagged {
                    continue;
                }
                if !subrange || is_tex {
                    self.starts[i] = 0;
                    self.ends[i] = u64::MAX;
                    return;
                }
                if first_same.is_none() {
                    first_same = Some(i);
                }
                // Merge overlapping or adjacent intervals on the same resource.
                if self.starts[i] <= end && start <= self.ends[i] {
                    self.starts[i] = self.starts[i].min(start);
                    self.ends[i] = self.ends[i].max(end);
                    // Absorb any later slots on the same resource that now overlap.
                    let mut j = i + 1;
                    while j < usize::from(self.len) {
                        if self.items[j] == tagged
                            && self.starts[j] <= self.ends[i]
                            && self.starts[i] <= self.ends[j]
                        {
                            self.starts[i] = self.starts[i].min(self.starts[j]);
                            self.ends[i] = self.ends[i].max(self.ends[j]);
                            let last = usize::from(self.len) - 1;
                            self.items[j] = self.items[last];
                            self.starts[j] = self.starts[last];
                            self.ends[j] = self.ends[last];
                            self.len -= 1;
                        } else {
                            j += 1;
                        }
                    }
                    return;
                }
            }
            // If full, coalesce into an existing slot for the same resource before going opaque.
            if n >= MAX_RESOURCES
                && let Some(i) = first_same
            {
                self.starts[i] = self.starts[i].min(start);
                self.ends[i] = self.ends[i].max(end);
                return;
            }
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
        self.starts[n] = start;
        self.ends[n] = end;
        self.len += 1;
        if is_tex {
            self.has_tex = true;
        } else {
            self.has_buf = true;
        }
    }

    #[inline]
    pub(crate) fn insert_buf_range(&mut self, id: usize, start: u64, end: u64) {
        if id == 0 {
            return;
        }
        self.insert_tagged_range(id & !1, start, end, false, p8_subrange_set());
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn insert_buf_range_exact(&mut self, id: usize, start: u64, end: u64) {
        if id == 0 {
            return;
        }
        self.insert_tagged_range(id & !1, start, end, false, true);
    }

    #[inline]
    pub(crate) fn insert_buf(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        self.insert_tagged_range(id & !1, 0, u64::MAX, false, false);
    }

    #[inline]
    pub(crate) fn insert_tex(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        self.insert_tagged_range((id & !1) | 1, 0, u64::MAX, true, false);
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
        let subrange = p8_subrange_set();
        for i in 0..usize::from(other.len) {
            let tagged = other.items[i];
            let is_tex = (tagged & 1) != 0;
            self.insert_tagged_range(tagged, other.starts[i], other.ends[i], is_tex, subrange);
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
    pub(crate) fn intersects_buf_range_with(&self, raw: usize, start: u64, end: u64, subrange: bool) -> bool {
        if self.opaque_buf {
            return true;
        }
        if !self.has_buf || raw == 0 {
            return false;
        }
        let tagged = raw & !1;
        if !self.bloom_may_contain(tagged) {
            return false;
        }
        for i in 0..usize::from(self.len) {
            if self.items[i] == tagged
                && (!subrange || (self.starts[i] < end && start < self.ends[i]))
            {
                return true;
            }
        }
        false
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn intersects_buf_range(&self, raw: usize, start: u64, end: u64) -> bool {
        self.intersects_buf_range_with(raw, start, end, p8_subrange_set())
    }

    #[inline]
    pub(crate) fn intersects_tex(&self, raw: usize) -> bool {
        if self.opaque_tex {
            return true;
        }
        if !self.has_tex || raw == 0 {
            return false;
        }
        let tagged = (raw & !1) | 1;
        if !self.bloom_may_contain(tagged) {
            return false;
        }
        self.items[..usize::from(self.len)].contains(&tagged)
    }

    #[inline]
    pub(crate) fn intersects_with(&self, other: &Self, subrange: bool) -> bool {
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
        let ln = usize::from(large.len);
        for si in 0..usize::from(small.len) {
            let tagged = small.items[si];
            if !large.bloom_may_contain(tagged) {
                continue;
            }
            let is_tex = (tagged & 1) != 0;
            for li in 0..ln {
                if large.items[li] == tagged
                    && (is_tex
                        || !subrange
                        || (small.starts[si] < large.ends[li] && large.starts[li] < small.ends[si]))
                {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        self.intersects_with(other, p8_subrange_set())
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

/// Deferred targeted `D3D12_BUFFER_BARRIER` held until a conflicting dispatch,
/// draw, untracked command, or list close (`VICTORY_P8_DEFER_BUF`).
#[derive(Clone)]
pub(crate) struct PendingBufBarrier {
    pub(crate) resource: ID3D12Resource,
    pub(crate) raw: usize,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) before: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    pub(crate) after: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    pub(crate) writes_before: bool,
    pub(crate) writes_after: bool,
    pub(crate) indirect_after: bool,
}

/// Deferred targeted texture UAV barrier held until a conflicting dispatch,
/// draw, untracked command, list close, or `ensure_state` transition (`VICTORY_P8_TEX_TARGETED`).
#[derive(Clone)]
pub(crate) struct PendingTexBarrier {
    pub(crate) resource: ID3D12Resource,
    pub(crate) raw: usize,
    pub(crate) writes_before: bool,
    pub(crate) writes_after: bool,
    pub(crate) uav_to_uav: bool,
}

#[inline]
fn merge_sync_access_pair(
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
    /// Conservative cross-list dirty flag: `true` at list start/cut until a full
    /// barrier executes on this list so `VICTORY_P8_ELIDE_EMPTY` never elides a
    /// barrier that flushes writes from a preceding command list.
    pub(crate) prior_list_dirty: bool,
    /// Populated by `draw::State` immediately before `before_dispatch*`.
    pub(crate) upcoming: Option<AccessSummary>,
    /// Deferred targeted buffer barriers (`VICTORY_P8_DEFER_BUF`).
    pub(crate) pending_buf: Vec<PendingBufBarrier>,
    /// Deferred targeted texture UAV barriers (`VICTORY_P8_TEX_TARGETED`).
    pub(crate) pending_tex: Vec<PendingTexBarrier>,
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
            prior_list_dirty: true,
            upcoming: None,
            pending_buf: Vec::new(),
            pending_tex: Vec::new(),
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
            prior_list_dirty: false,
            upcoming: None,
            pending_buf: Vec::new(),
            pending_tex: Vec::new(),
        }
    }

    pub(crate) fn restart(&mut self) {
        self.active_reads = ResourceSet::opaque();
        self.active_writes = ResourceSet::opaque();
        self.latched_reads = ResourceSet::empty();
        self.latched_writes = ResourceSet::empty();
        self.had_graphics_draw = true;
        self.had_uav_draw = true;
        self.prior_list_dirty = true;
        self.upcoming = None;
        self.pending_buf.clear();
        self.pending_tex.clear();
    }

    #[inline]
    pub(crate) fn has_pending_targeted(&self) -> bool {
        !self.pending_buf.is_empty() || !self.pending_tex.is_empty()
    }

    /// Whether a barrier requesting `needs_writes` (RAW/WAW) and/or `needs_reads` (WAR)
    /// can be provably elided as empty (`VICTORY_P8_ELIDE_EMPTY`).
    #[inline]
    pub(crate) fn can_elide_empty(&self, needs_writes: bool, needs_reads: bool) -> bool {
        if self.prior_list_dirty || self.had_uav_draw {
            return false;
        }
        if needs_writes && !self.active_writes.is_empty() {
            return false;
        }
        if needs_reads && (self.had_graphics_draw || !self.active_reads.is_empty()) {
            return false;
        }
        true
    }

    /// Latches deferred targeted buffer barriers (`VICTORY_P8_DEFER_BUF`), coalescing
    /// overlapping subranges on the same host `ID3D12Resource`.
    pub(crate) fn latch_buf_barriers(&mut self, items: impl IntoIterator<Item = PendingBufBarrier>) {
        let subrange = p8_subrange_set();
        for item in items {
            if let Some(existing) = self.pending_buf.iter_mut().find(|e| {
                e.raw == item.raw
                    && (!subrange || (e.start <= item.end && item.start <= e.end))
            }) {
                existing.start = existing.start.min(item.start);
                existing.end = existing.end.max(item.end);
                existing.before = merge_sync_access_pair(existing.before, item.before);
                existing.after = merge_sync_access_pair(existing.after, item.after);
                existing.writes_before |= item.writes_before;
                existing.writes_after |= item.writes_after;
                existing.indirect_after |= item.indirect_after;
                count_p8(P8Count::BufCoalesced);
            } else {
                self.pending_buf.push(item);
                count_p8(P8Count::BufDeferred);
            }
        }
    }

    /// Latches deferred targeted texture UAV barriers (`VICTORY_P8_TEX_TARGETED`).
    pub(crate) fn latch_tex_barriers(&mut self, items: impl IntoIterator<Item = PendingTexBarrier>) {
        for item in items {
            if let Some(existing) = self.pending_tex.iter_mut().find(|e| e.raw == item.raw) {
                existing.writes_before |= item.writes_before;
                existing.writes_after |= item.writes_after;
                existing.uav_to_uav |= item.uav_to_uav;
            } else {
                self.pending_tex.push(item);
                count_p8(P8Count::TexDeferred);
            }
        }
    }

    /// Retires pending texture UAV barriers on `raw` once `ensure_state` has emitted
    /// (or scheduled in the prelude) a D3D12 layout/state transition out of `UAV`
    /// (`wanted != 0x8`). Keeping a UAV barrier after the texture leaves `UAV` state
    /// would both duplicate the transition flush and emit a UAV barrier on a non-UAV state.
    pub(crate) fn on_texture_transitioned(&mut self, raw: usize) {
        if self.pending_tex.is_empty() || raw == 0 {
            return;
        }
        let before = self.pending_tex.len();
        self.pending_tex.retain(|e| e.raw != raw);
        let removed = before - self.pending_tex.len();
        if removed > 0 {
            count_p8_n(P8Count::TexElidedByTransition, removed as u64);
        }
    }

    /// Drains deferred targeted buffer barriers conflicting with `upcoming` (or `fetch`),
    /// merging duplicate `ID3D12Resource`s into one barrier per buffer.
    pub(crate) fn drain_conflicting_buf(
        &mut self,
        upcoming: &AccessSummary,
        fetch: bool,
    ) -> Vec<PendingBufBarrier> {
        if self.pending_buf.is_empty() {
            return Vec::new();
        }
        let subrange = p8_subrange_set();
        let mut out: Vec<PendingBufBarrier> = Vec::new();
        let mut i = 0;
        while i < self.pending_buf.len() {
            let e = &self.pending_buf[i];
            let conflict = (fetch && e.indirect_after)
                || (e.writes_before
                    && (upcoming.reads.intersects_buf_range_with(e.raw, e.start, e.end, subrange)
                        || upcoming.writes.intersects_buf_range_with(e.raw, e.start, e.end, subrange)))
                || (e.writes_after
                    && upcoming.writes.intersects_buf_range_with(e.raw, e.start, e.end, subrange))
                || (!e.writes_before
                    && !e.writes_after
                    && upcoming.writes.intersects_buf_range_with(e.raw, e.start, e.end, subrange));
            if conflict {
                let popped = self.pending_buf.swap_remove(i);
                // Any other pending barrier on the SAME host buffer is also satisfied by
                // emitting a resource-level `D3D12_BUFFER_BARRIER` (Offset=0, Size=MAX).
                if let Some(m) = out.iter_mut().find(|x| x.raw == popped.raw) {
                    m.before = merge_sync_access_pair(m.before, popped.before);
                    m.after = merge_sync_access_pair(m.after, popped.after);
                } else {
                    out.push(popped);
                }
            } else {
                i += 1;
            }
        }
        // Absorb any remaining pending subranges on host buffers we are already flushing now.
        if !out.is_empty() && !self.pending_buf.is_empty() {
            let mut j = 0;
            while j < self.pending_buf.len() {
                if let Some(m) = out.iter_mut().find(|x| x.raw == self.pending_buf[j].raw) {
                    let extra = self.pending_buf.swap_remove(j);
                    m.before = merge_sync_access_pair(m.before, extra.before);
                    m.after = merge_sync_access_pair(m.after, extra.after);
                    count_p8(P8Count::BufCoalesced);
                } else {
                    j += 1;
                }
            }
        }
        if !out.is_empty() {
            count_p8_n(P8Count::BufFlushed, out.len() as u64);
        }
        out
    }

    /// Drains deferred targeted texture UAV barriers conflicting with `upcoming`.
    pub(crate) fn drain_conflicting_tex(&mut self, upcoming: &AccessSummary) -> Vec<ID3D12Resource> {
        if self.pending_tex.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<ID3D12Resource> = Vec::new();
        let mut i = 0;
        while i < self.pending_tex.len() {
            let e = &self.pending_tex[i];
            let conflict = (e.writes_before
                && (upcoming.reads.intersects_tex(e.raw) || upcoming.writes.intersects_tex(e.raw)))
                || (e.writes_after && upcoming.writes.intersects_tex(e.raw));
            if conflict {
                out.push(self.pending_tex.swap_remove(i).resource);
            } else {
                i += 1;
            }
        }
        if !out.is_empty() {
            count_p8_n(P8Count::TexFlushed, out.len() as u64);
        }
        out
    }

    /// Drains all deferred targeted buffer & texture barriers (before draws, untracked actions, or close).
    pub(crate) fn drain_all_targeted(&mut self) -> (Vec<PendingBufBarrier>, Vec<ID3D12Resource>) {
        let mut bufs: Vec<PendingBufBarrier> = Vec::new();
        for b in self.pending_buf.drain(..) {
            if let Some(m) = bufs.iter_mut().find(|x| x.raw == b.raw) {
                m.before = merge_sync_access_pair(m.before, b.before);
                m.after = merge_sync_access_pair(m.after, b.after);
                count_p8(P8Count::BufCoalesced);
            } else {
                bufs.push(b);
            }
        }
        let texs: Vec<ID3D12Resource> = self.pending_tex.drain(..).map(|t| t.resource).collect();
        if !bufs.is_empty() {
            count_p8_n(P8Count::BufFlushed, bufs.len() as u64);
        }
        if !texs.is_empty() {
            count_p8_n(P8Count::TexFlushed, texs.len() as u64);
        }
        (bufs, texs)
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
                self.prior_list_dirty = false;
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
    /// Also drains any conflicting deferred targeted buffer/texture barriers.
    pub(crate) fn before_dispatch_targeted(
        &mut self,
        narrow_atomic: &AtomicU8,
        wide: bool,
        fetch: bool,
    ) -> (DispatchStep, Vec<PendingBufBarrier>, Vec<ID3D12Resource>) {
        let b = self.take_upcoming();
        let (bufs, texs) = if self.has_pending_targeted() {
            (self.drain_conflicting_buf(&b, fetch), self.drain_conflicting_tex(&b))
        } else {
            (Vec::new(), Vec::new())
        };
        let step = self.before_dispatch_with_summary(narrow_atomic, wide, fetch, b);
        if matches!(step, DispatchStep::Emit { .. }) {
            // A global barrier with `after & COMPUTE != 0` flushes all compute UAV writes,
            // Wait: if `scope.drawn` is false, keep non-compute-only barriers; if `scope` covers
            // all pending targeted barriers, keep them separate unless full_wait runs to preserve
            // exact sync_before/sync_after (e.g. EXECUTE_INDIRECT/COPY/GRAPHICS).
        }
        (step, bufs, texs)
    }

    #[cfg(test)]
    pub(crate) fn before_dispatch(
        &mut self,
        narrow_atomic: &AtomicU8,
        wide: bool,
        fetch: bool,
    ) -> DispatchStep {
        let b = self.take_upcoming();
        self.before_dispatch_with_summary(narrow_atomic, wide, fetch, b)
    }

    fn before_dispatch_with_summary(
        &mut self,
        narrow_atomic: &AtomicU8,
        wide: bool,
        fetch: bool,
        b: AccessSummary,
    ) -> DispatchStep {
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

    pub(crate) fn before_close(
        &mut self,
        narrow_atomic: &AtomicU8,
    ) -> Option<(narrow::Scope, bool)> {
        self.upcoming = None;
        let state = narrow::State(narrow_atomic.load(Relaxed));
        let (next, scope) = state.on_close();
        if next != state {
            narrow_atomic.store(next.0, Relaxed);
        }
        scope.map(|sc| {
            self.on_barrier_emitted(sc);
            (sc, !state.pending())
        })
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
        self.prior_list_dirty = false;
        self.pending_buf.clear();
        self.pending_tex.clear();
        absorbed
    }
}

static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static P8_COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

#[derive(Clone, Copy)]
pub(crate) enum P8Count {
    BufDeferred,
    BufFlushed,
    BufCoalesced,
    TexDeferred,
    TexFlushed,
    TexElidedByTransition,
    SyncCopyElided,
    ElidedEmpty,
    SubsumedByGlobal,
}

#[inline]
pub(crate) fn count_p8(what: P8Count) {
    P8_COUNTS[what as usize].fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn count_p8_n(what: P8Count, n: u64) {
    P8_COUNTS[what as usize].fetch_add(n, Relaxed);
}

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
    let p8 = P8_COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / f);
    if vals.iter().all(|&v| v == 0.0) && p8.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "dispatch hazard deferral per frame (VICTORY_DEFER_DISPATCH_BARRIERS: now {}): \
         {:.0} deferred, {:.0} war-exec-only, {:.0} hazard flushes, {:.0} opaque flushes; \
         dispatch scopes: compute->compute {:.0}, shaders->compute {:.0}; \
         cast_e5 targeted {:.0}; \
         P8(sub={} dbuf={} scopy={} ttex={} telide={} split={} empty={} coalg={} udrawn={}): \
         buf def={:.0} flush={:.0} coal={:.0}, tex def={:.0} flush={:.0} trans_elide={:.0}, \
         sync_copy_elide={:.0}, elided_empty={:.0}, subsumed={:.0}",
        if defer_dispatch_barriers_active() { "on" } else { "off" },
        vals[Count::Deferred as usize],
        vals[Count::WarExecOnly as usize],
        vals[Count::FlushHazard as usize],
        vals[Count::FlushOpaque as usize],
        vals[Count::ComputeToCompute as usize],
        vals[Count::ShadersToCompute as usize],
        vals[Count::CastE5Targeted as usize],
        u8::from(p8_subrange_set()),
        u8::from(p8_defer_buf()),
        u8::from(p8_sync_copy_elide()),
        u8::from(p8_tex_targeted()),
        u8::from(p8_tex_uav_elide()),
        u8::from(p8_uav_split()),
        u8::from(p8_elide_empty()),
        u8::from(p8_coalesce_global()),
        u8::from(p8_uav_drawn_buf()),
        p8[P8Count::BufDeferred as usize],
        p8[P8Count::BufFlushed as usize],
        p8[P8Count::BufCoalesced as usize],
        p8[P8Count::TexDeferred as usize],
        p8[P8Count::TexFlushed as usize],
        p8[P8Count::TexElidedByTransition as usize],
        p8[P8Count::SyncCopyElided as usize],
        p8[P8Count::ElidedEmpty as usize],
        p8[P8Count::SubsumedByGlobal as usize],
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

    #[test]
    fn p8_subrange_disjoint_overlap_unsized_and_overflow_coalesce() {
        let mut a = ResourceSet::empty();
        let mut b = ResourceSet::empty();
        a.insert_buf_range_exact(0x10000, 0, 65536);
        b.insert_buf_range_exact(0x10000, 131072, 196608);
        // Whole-resource mode collides; subrange mode proves disjoint.
        assert!(a.intersects_with(&b, false));
        assert!(!a.intersects_with(&b, true));

        // Overlapping subrange collides in subrange mode.
        let mut c = ResourceSet::empty();
        c.insert_buf_range_exact(0x10000, 32768, 98304);
        assert!(a.intersects_with(&c, true));

        // Unsized root view `[131072, u64::MAX)` collides with `[196608, 262144)` but not `[0, 65536)`.
        let mut root_tail = ResourceSet::empty();
        root_tail.insert_buf_range_exact(0x10000, 131072, u64::MAX);
        assert!(!a.intersects_with(&root_tail, true));
        let mut high = ResourceSet::empty();
        high.insert_buf_range_exact(0x10000, 196608, 262144);
        assert!(root_tail.intersects_with(&high, true));

        // Adjacent intervals merge into one slot.
        let mut merged = ResourceSet::empty();
        merged.insert_buf_range_exact(0x20000, 0, 4096);
        merged.insert_buf_range_exact(0x20000, 4096, 8192);
        assert_eq!(merged.len, 1);
        assert_eq!(merged.starts[0], 0);
        assert_eq!(merged.ends[0], 8192);

        // Overflow on same buffer coalesces instead of falsely going opaque_buf.
        let mut many = ResourceSet::empty();
        for i in 0..(MAX_RESOURCES as u64 + 16) {
            many.insert_buf_range_exact(0x30000, i * 1024, i * 1024 + 256);
        }
        assert!(!many.opaque_buf);
        assert!(many.intersects_buf_range_with(0x30000, (MAX_RESOURCES as u64 + 10) * 1024, (MAX_RESOURCES as u64 + 10) * 1024 + 256, true));
        assert!(!many.intersects_buf_range_with(0x40000, 0, 256, true));
    }

    #[test]
    fn p8_elide_empty_respects_prior_list_dirty_and_graphics_draws() {
        let narrow = AtomicU8::new(narrow::State::START.0);
        let mut haz = HazardState::new();
        // Start of list: prior list may have left writes pending -> NEVER elide.
        assert!(!haz.can_elide_empty(true, false));
        assert!(!haz.can_elide_empty(false, true));

        // After a full barrier executes on this list, prior_list_dirty clears and active_* is empty.
        assert!(haz.full_wait(&narrow, false) || true);
        assert!(!haz.prior_list_dirty);
        assert!(haz.can_elide_empty(true, true));

        // After a read-only graphics draw: RAW/WAW elide ok, WAR/GraphicsAll must NOT elide.
        assert_eq!(haz.before_draw(&narrow, false, false), None);
        assert!(haz.can_elide_empty(true, false));
        assert!(!haz.can_elide_empty(true, true));
        assert!(!haz.can_elide_empty(false, true));

        // After a UAV-writing graphics draw: NOTHING may elide.
        assert_eq!(haz.before_draw(&narrow, false, true), None);
        assert!(!haz.can_elide_empty(true, false));

        // Clear via full barrier, then dispatch writing 0x1000: RAW/WAW must NOT elide.
        haz.full_wait(&narrow, false);
        haz.set_upcoming(summary(&[], &[0x1000]));
        assert_eq!(haz.before_dispatch(&narrow, false, false), DispatchStep::NoWait);
        assert!(!haz.can_elide_empty(true, false));
    }

    #[cfg(windows)]
    #[test]
    fn p8_gpu_adversarial_overlapping_and_non_overlapping_barriers() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return; // No D3D12 adapter available in environment.
        }
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .expect("queue");
        let alloc: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.expect("alloc");
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        }
        .expect("list");
        let Some(list7) = list.cast::<ID3D12GraphicsCommandList7>().ok() else {
            return;
        };

        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256 * 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut mega: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut mega,
            )
        }
        .expect("mega buffer");
        let mega = mega.unwrap();
        let mega_raw = mega.as_raw() as usize;

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex_a: Option<ID3D12Resource> = None;
        let mut tex_b: Option<ID3D12Resource> = None;
        for slot in [&mut tex_a, &mut tex_b] {
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    slot,
                )
            }
            .expect("uav tex");
        }
        let tex_a = tex_a.unwrap();
        let tex_b = tex_b.unwrap();
        let tex_a_raw = tex_a.as_raw() as usize;
        let tex_b_raw = tex_b.as_raw() as usize;

        // 1) Deferred subrange buffer barrier on [0, 64K) + second barrier on [64K, 128K):
        let mut haz = HazardState::new_clean();
        haz.latch_buf_barriers([PendingBufBarrier {
            resource: mega.clone(),
            raw: mega_raw,
            start: 0,
            end: 65536,
            before: (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            after: (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            writes_before: true,
            writes_after: false,
            indirect_after: false,
        }]);
        // Disjoint subrange [128K, 192K) must NOT trigger conflict when subrange check is active.
        let mut disjoint = AccessSummary::empty();
        disjoint.reads.insert_buf_range_exact(mega_raw, 131072, 196608);
        assert!(!disjoint.reads.intersects_buf_range_with(mega_raw, 0, 65536, true));
        // Overlapping subrange [32K, 96K) MUST conflict and emit a valid D3D12_BUFFER_BARRIER.
        let mut overlap = AccessSummary::empty();
        overlap.reads.insert_buf_range_exact(mega_raw, 32768, 98304);
        assert!(overlap.reads.intersects_buf_range_with(mega_raw, 0, 65536, true));
        let drained = haz.drain_conflicting_buf(&overlap, false);
        assert_eq!(drained.len(), 1);
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        let enhanced_ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o12).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        }
        .is_ok()
            && o12.EnhancedBarriersSupported.as_bool();
        if enhanced_ok {
            let raw_b = unsafe {
                crate::host::rec::make_buffer_barrier(
                    &drained[0].resource,
                    drained[0].before.0,
                    drained[0].after.0,
                    drained[0].before.1,
                    drained[0].after.1,
                )
            };
            unsafe { crate::host::rec::emit_buffer_barriers(&list7, &[raw_b]) };
        } else {
            let legacy_b = crate::host::uav_barrier_for(&drained[0].resource);
            unsafe { crate::host::emit_barriers(&list, Some(&list7), &[legacy_b]) };
        }

        // 2) Deferred targeted texture barriers: UAV->SRV (`tex_a`) retired on transition,
        //    UAV->UAV (`tex_b`) preserved and emitted on bindless (`opaque_tex`) dispatch.
        haz.latch_tex_barriers([
            PendingTexBarrier {
                resource: tex_a.clone(),
                raw: tex_a_raw,
                writes_before: true,
                writes_after: false,
                uav_to_uav: false,
            },
            PendingTexBarrier {
                resource: tex_b.clone(),
                raw: tex_b_raw,
                writes_before: true,
                writes_after: true,
                uav_to_uav: true,
            },
        ]);
        // `tex_a` transitions to SRV (`on_texture_transitioned`), retiring its pending UAV barrier;
        // `tex_b` stays in UAV state (no transition), so bindless (`opaque_tex`) drains & emits it.
        haz.on_texture_transitioned(tex_a_raw);
        assert_eq!(haz.pending_tex.len(), 1);
        assert_eq!(haz.pending_tex[0].raw, tex_b_raw);
        let mut bindless = AccessSummary::empty();
        bindless.reads.opaque_tex = true;
        let drained_tex = haz.drain_conflicting_tex(&bindless);
        assert_eq!(drained_tex.len(), 1);
        let uav_b = crate::host::uav_barrier_for(&drained_tex[0]);
        unsafe { crate::host::emit_barriers(&list, Some(&list7), &[uav_b]) };

        // 3) Close, submit to real hardware GPU, wait on fence, verify device healthy.
        unsafe { list.Close() }.expect("close");
        let cmd: ID3D12CommandList = list.cast().unwrap();
        unsafe { queue.ExecuteCommandLists(&[Some(cmd)]) };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("fence");
        let event = unsafe { CreateEventW(None, false, false, None) }.expect("event");
        unsafe {
            queue.Signal(&fence, 1).expect("signal");
            fence.SetEventOnCompletion(1, event).expect("event");
            WaitForSingleObject(event, 10_000);
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok(), "GPU device removed");
    }

    #[test]
    fn buf_and_tex_subsumption_by_global_barrier_is_sound() {
        use windows::Win32::Graphics::Direct3D12::*;
        let sc_all = Scope {
            drawn: true,
            after: COMPUTE | GRAPHICS,
        };
        let g_all = narrow::global(sc_all);
        let sc_fetch = Scope {
            drawn: true,
            after: COMPUTE | GRAPHICS | FETCH,
        };
        let g_fetch = narrow::global(sc_fetch);
        let sc_cs = Scope {
            drawn: false,
            after: COMPUTE,
        };
        let g_cs = narrow::global(sc_cs);

        // ALL_SHADING UAV -> ALL_SHADING SRV is strictly subsumed by shaders->shaders global barrier.
        assert!(buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            &g_all,
        ));
        // NOT subsumed by compute-only global barrier (missing VS/PS in before & after).
        assert!(!buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            &g_cs,
        ));
        // COMPUTE UAV -> COMPUTE UAV IS subsumed by compute->compute global barrier.
        assert!(buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            &g_cs,
        ));
        // UAV -> EXECUTE_INDIRECT INDIRECT_ARG is NOT subsumed without FETCH, IS subsumed with FETCH.
        assert!(!buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
            &g_all,
        ));
        assert!(buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
            &g_fetch,
        ));
        // WAR (SRV/INDIRECT before -> UAV after) is NEVER subsumed because global AccessBefore is UAV only.
        assert!(!buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            &g_fetch,
        ));
        // COPY sync or COMMON access is NEVER subsumed.
        assert!(!buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            &g_fetch,
        ));
        assert!(!buf_subsumed_by_global(
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_COMMON),
            &g_fetch,
        ));

        // Texture UAV barrier subsumption requires drawn=true AND COMPUTE|GRAPHICS after.
        assert!(tex_subsumed_by_global(sc_all));
        assert!(tex_subsumed_by_global(sc_fetch));
        assert!(!tex_subsumed_by_global(sc_cs));
        assert!(!tex_subsumed_by_global(Scope {
            drawn: true,
            after: GRAPHICS,
        }));
    }

    #[test]
    fn hazard_before_close_flushes_pending_and_owed_without_spurious_barrier() {
        let narrow = AtomicU8::new(narrow::State::START_CLEAN.0);
        let mut haz = HazardState::new();
        // Clean list with no waits -> before_close emits nothing.
        assert_eq!(haz.before_close(&narrow), None);

        // Compute wait + dispatch -> leaves OWED_GRAPHICS | OWED_FETCH -> before_close emits GRAPHICS | FETCH.
        haz.title_wait(&narrow, WaitKind::ComputeOnly);
        haz.set_upcoming(AccessSummary::opaque());
        assert!(matches!(
            haz.before_dispatch(&narrow, false, false),
            DispatchStep::Emit {
                scope: Scope {
                    drawn: false,
                    after: COMPUTE,
                },
                owed_only: false,
            }
        ));
        assert_eq!(
            haz.before_close(&narrow),
            Some((
                Scope {
                    drawn: false,
                    after: GRAPHICS | FETCH,
                },
                true,
            ))
        );
        assert_eq!(haz.before_close(&narrow), None);
    }
}
