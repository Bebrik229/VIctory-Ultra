//! Subrange-aware title memory protection & coherence registry.
//!
//! Tracks exact Xbox GDK / `XMemVirtualAlloc` page protection attributes across
//! disjoint, sorted `[start, end)` intervals — including split sub-regions of
//! `MEM_REPLACE_PLACEHOLDER` reservations such as the title's 185 MiB 32-bit
//! MegaBuffer (`game+0x1e86440`: `0x1004`, `0x1404`, `0x8404`, `0x2404`, `0x2004`).
//!
//! Provides:
//! - Merged, split-safe `WRITE_COMBINED` (`0x400`) tracking (replacing raw
//!   unmerged vector tracking in `shadow.rs`).
//! - Subrange clipping for mixed `Shadow` buffers (`VICTORY_WC_SUBRANGE=1`,
//!   gated via `VICTORY_AB` or env, honoring `VICTORY_WC_NO_BACK_MIN_KB`).
//! - Lock-free runtime audit (`VICTORY_WC_AUDIT=1`, `VICTORY_WC_AUDIT_GUARD=1`)
//!   that attributes GPU compare/fetch/merge traffic by sub-region protection
//!   and traps CPU reads/writes to GPU-written `0x2404` pages via one-shot
//!   `PAGE_GUARD` in `watch::on_write` without taking locks in the VEH.

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Official Xbox GDK / `winnt.h` protection bits passed to `XMemVirtualAlloc`.
pub const PAGE_WRITECOMBINE: u32 = 0x0000_0400;
pub const PAGE_GRAPHICS_NOACCESS: u32 = 0x0000_0800;
pub const PAGE_GRAPHICS_READONLY: u32 = 0x0000_1000;
pub const PAGE_GRAPHICS_READWRITE: u32 = 0x0000_2000;
pub const PAGE_GRAPHICS_EXECUTE: u32 = 0x0000_4000;
pub const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x0000_8000;
pub const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x0001_0000;
pub const PAGE_GRAPHICS_COHERENT: u32 = 0x0002_0000;
pub const PAGE_GRAPHICS_NOCACHE: u32 = 0x0004_0000;

const PAGE_GRAPHICS_RO_MASK: u32 =
    PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const PAGE_GRAPHICS_RW_MASK: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub protect: u32,
    pub flags: u64,
    pub placeholder: bool,
}

impl Region {
    pub fn is_wc(&self) -> bool {
        self.protect & PAGE_WRITECOMBINE != 0
    }

    pub fn is_gpu_ro(&self) -> bool {
        self.protect & PAGE_GRAPHICS_RO_MASK != 0 && self.protect & PAGE_GRAPHICS_RW_MASK == 0
    }

    pub fn is_gpu_rw(&self) -> bool {
        self.protect & PAGE_GRAPHICS_RW_MASK != 0
            || self.protect & (PAGE_GRAPHICS_NOACCESS | PAGE_GRAPHICS_RO_MASK) == 0
    }

    pub fn is_placeholder_gpu_rw_wc(&self) -> bool {
        self.placeholder && self.is_gpu_rw() && self.is_wc()
    }
}

/// Disjoint, sorted protection regions.
static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());

/// Disjoint, sorted, coalesced `[start, end)` intervals of `PAGE_WRITECOMBINE` memory.
static WC_RANGES: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
/// Lock-free `[min_start, max_end]` envelope over `WC_RANGES`.
static WC_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Lock-free envelope of the primary split-placeholder GPU-RW|WC sub-region (`0x2404`).
static PH_WC_BASE: AtomicU64 = AtomicU64::new(0);
static PH_WC_END: AtomicU64 = AtomicU64::new(0);

/// Bytes of shader/GPU write declarations clipped away as WC sub-ranges since
/// the last frame-rate line.
pub(crate) static WC_SUBRANGE_LEFT: AtomicU64 = AtomicU64::new(0);

/// 64 KiB card pieces skipped from `CARD_HASH` rehash passes because they lie
/// entirely inside `GPU_RO` or clipped `WC` sub-ranges that `CARD_COMPARE`
/// will never check.
pub(crate) static REHASH_SKIPPED_PIECES: AtomicU64 = AtomicU64::new(0);

/// Whether mixed `Shadow` buffers clip write-combined sub-ranges (`>= wc_no_back_min`)
/// out of shader/GPU write copy-back declarations (`VICTORY_WC_SUBRANGE=0` disables;
/// on by default after static RE + unmasked `PAGE_GUARD` + `UPCOPY_CHECK` + visual proof).
pub(crate) fn wc_subrange_skip() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_WC_SUBRANGE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_SUBRANGE").is_none_or(|v| v != "0"))
}

/// Whether `CARD_HASH` rehash passes skip 64 KiB pieces completely inside
/// `GPU_RO` or clipped `WC` sub-ranges (`VICTORY_SUBRANGE_REHASH=0|1`;
/// defaults to [`wc_subrange_skip`]).
pub(crate) fn rehash_skip_on() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_SUBRANGE_REHASH") {
        return on;
    }
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *OVERRIDE.get_or_init(|| {
        std::env::var_os("VICTORY_SUBRANGE_REHASH").map(|v| v != "0")
    }) {
        Some(v) => v,
        None => wc_subrange_skip(),
    }
}

/// Runtime sub-region audit (`VICTORY_WC_AUDIT=1`): breaks down GPU compare
/// passes, changed pieces, and merged pages by sub-region protection bucket.
pub(crate) fn audit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WC_AUDIT").is_some_and(|v| v == "1") || audit_guard_on()
    })
}

/// Runtime CPU-read/write hardware trap on GPU-merged `0x2404` WC pages
/// (`VICTORY_WC_AUDIT_GUARD=1`): arms one-shot `PAGE_GUARD` after GPU merge and
/// records every title CPU read vs write in `watch::on_write` (lock-free).
pub(crate) fn audit_guard_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_AUDIT_GUARD").is_some_and(|v| v == "1"))
}

fn update_wc_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    WC_BOUNDS[0].store(lo, Ordering::Relaxed);
    WC_BOUNDS[1].store(hi, Ordering::Relaxed);
}

fn insert_wc_interval(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let mut all = WC_RANGES.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut cur_s, mut cur_e) = (start, end);
    for &(a, b) in all.iter() {
        if b < cur_s {
            merged.push((a, b));
        } else if a > cur_e {
            if !inserted {
                merged.push((cur_s, cur_e));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            cur_s = cur_s.min(a);
            cur_e = cur_e.max(b);
        }
    }
    if !inserted {
        merged.push((cur_s, cur_e));
    }
    *all = merged;
    update_wc_bounds(&all);
}

fn remove_wc_interval(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let hi = WC_BOUNDS[1].load(Ordering::Relaxed);
    if hi <= start || WC_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = WC_RANGES.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    let mut changed = false;
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            changed = true;
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    if changed {
        *all = next;
        update_wc_bounds(&all);
    }
}

/// Records `[at, at + len)` as write-combined (coalescing adjacent intervals).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        return;
    };
    insert_wc_interval(start, end);
}

/// Removes `[at, at + len)` (or the allocation starting at `at` when `len == 0`)
/// from write-combined and region tracking.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let start = at as u64;
    if len != 0 {
        let end = start.saturating_add(len as u64);
        remove_wc_interval(start, end);
        region_cleared_range(start, end);
        return;
    }
    let mut all = WC_RANGES.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        update_wc_bounds(&all);
    }
    drop(all);
    let mut regs = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    regs.retain(|r| r.start != start);
}

/// Clears region/WC metadata for `[at, at + len)` (e.g. on fresh `MEM_RESERVE`
/// or `MEM_COALESCE_PLACEHOLDERS`).
pub fn title_memory_region_cleared(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    remove_wc_interval(start, end);
    region_cleared_range(start, end);
}

fn region_cleared_range(start: u64, end: u64) {
    let mut regs = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(regs.len() + 1);
    for &r in regs.iter() {
        if r.end <= start || r.start >= end {
            next.push(r);
        } else {
            if r.start < start {
                next.push(Region { end: start, ..r });
            }
            if r.end > end {
                next.push(Region { start: end, ..r });
            }
        }
    }
    *regs = next;
}

fn decode_protect(protect: u32) -> String {
    let mut parts = Vec::new();
    if protect & PAGE_GRAPHICS_NOACCESS != 0 {
        parts.push("GPU_NOACCESS");
    }
    if protect & PAGE_GRAPHICS_READONLY != 0 {
        parts.push("GPU_RO");
    }
    if protect & PAGE_GRAPHICS_READWRITE != 0 {
        parts.push("GPU_RW");
    }
    if protect & PAGE_GRAPHICS_EXECUTE != 0 {
        parts.push("GPU_EX");
    }
    if protect & PAGE_GRAPHICS_EXECUTE_READ != 0 {
        parts.push("GPU_EX_R");
    }
    if protect & PAGE_GRAPHICS_EXECUTE_READWRITE != 0 {
        parts.push("GPU_EX_RW");
    }
    if protect & PAGE_GRAPHICS_COHERENT != 0 {
        parts.push("GPU_COH");
    }
    if protect & PAGE_GRAPHICS_NOCACHE != 0 {
        parts.push("GPU_NC");
    }
    if protect & PAGE_WRITECOMBINE != 0 {
        parts.push("CPU_WC");
    } else {
        parts.push("CPU_WB");
    }
    parts.join("|")
}

/// Records exact protection/coherence metadata for `[at, at + len)`.
/// Called by `victory-hle::xmem` on both regular allocations and
/// `MEM_REPLACE_PLACEHOLDER` sub-region splits.
pub fn title_memory_region(at: usize, len: usize, protect: u32, flags: u64, placeholder: bool) {
    if at == 0 || len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        return;
    };
    let new_reg = Region { start, end, protect, flags, placeholder };
    if new_reg.is_wc() {
        insert_wc_interval(start, end);
    } else if placeholder {
        remove_wc_interval(start, end);
    }
    if new_reg.is_placeholder_gpu_rw_wc() {
        // Track the primary 0x2404 split sub-region for lock-free VEH audit.
        let prev_len = PH_WC_END.load(Ordering::Relaxed).saturating_sub(PH_WC_BASE.load(Ordering::Relaxed));
        if (end - start) >= prev_len {
            PH_WC_BASE.store(start, Ordering::Release);
            PH_WC_END.store(end, Ordering::Release);
        }
    }
    if placeholder {
        tracing::info!(
            range = format_args!("{start:#x}..{end:#x}"),
            size_hex = format_args!("{len:#x}"),
            size_mb = format_args!("{:.2}", len as f64 / (1024.0 * 1024.0)),
            protect = format_args!("{protect:#x}"),
            flags = format_args!("{flags:#x}"),
            kind = decode_protect(protect),
            "placeholder sub-region registered"
        );
    }
    let mut regs = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(regs.len() + 2);
    let mut inserted = false;
    for &r in regs.iter() {
        if r.end <= start {
            next.push(r);
        } else if r.start >= end {
            if !inserted {
                next.push(new_reg);
                inserted = true;
            }
            next.push(r);
        } else {
            if r.start < start {
                next.push(Region { end: start, ..r });
            }
            if !inserted {
                next.push(new_reg);
                inserted = true;
            }
            if r.end > end {
                next.push(Region { start: end, ..r });
            }
        }
    }
    if !inserted {
        next.push(new_reg);
    }
    // Coalesce adjacent identical regions.
    let mut coalesced: Vec<Region> = Vec::with_capacity(next.len());
    for r in next {
        if let Some(last) = coalesced.last_mut()
            && last.end == r.start
            && last.protect == r.protect
            && last.flags == r.flags
            && last.placeholder == r.placeholder
        {
            last.end = r.end;
        } else {
            coalesced.push(r);
        }
    }
    *regs = coalesced;
}

/// Whether all of `[start, start + len)` lies in coalesced write-combined title
/// memory.
pub(crate) fn is_write_combined(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || WC_BOUNDS[1].load(Ordering::Relaxed) < end
        || WC_BOUNDS[0].load(Ordering::Relaxed) > start
    {
        return false;
    }
    let all = WC_RANGES.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, b)| a <= start && end <= b)
}

/// Subtracts write-combined sub-ranges whose backing WC region is at least
/// `min_wc_len` bytes large from `[start, start + len)`.
/// Returns `None` when nothing is clipped (zero-allocation fast path), or
/// `Some((remaining, clipped_bytes))`.
pub(crate) fn non_wc_subranges(start: u64, len: u64, min_wc_len: u64) -> Option<(Vec<(u64, u64)>, u64)> {
    let end = start.saturating_add(len);
    if len == 0
        || WC_BOUNDS[1].load(Ordering::Relaxed) <= start
        || WC_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = WC_RANGES.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    let mut clipped = 0u64;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        i += 1;
        if b - a < min_wc_len {
            continue;
        }
        let cut_s = a.max(cursor);
        let cut_e = b.min(end);
        if cut_e <= cut_s {
            continue;
        }
        if cut_s > cursor {
            out.push((cursor, cut_s));
        }
        clipped += cut_e - cut_s;
        cursor = cut_e;
        if cursor >= end {
            break;
        }
    }
    if clipped == 0 {
        return None;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some((out, clipped))
}

/// Looks up exact protection metadata covering `addr`.
pub(crate) fn region_at(addr: u64) -> Option<Region> {
    let regs = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let i = regs.partition_point(|r| r.end <= addr);
    regs.get(i).copied().filter(|r| r.start <= addr && addr < r.end)
}

#[inline]
fn overlaps_wc_bounds(start: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let hi = WC_BOUNDS[1].load(Ordering::Relaxed);
    hi > start && WC_BOUNDS[0].load(Ordering::Relaxed) < end
}

/// Returns `true` iff `[start, start + len)` lies completely within a single
/// coalesced WC interval whose total length is at least `min_wc_len`.
pub(crate) fn is_clipped_wc_piece(start: u64, len: u64, min_wc_len: u64) -> bool {
    if len == 0 || !overlaps_wc_bounds(start, len) {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let all = WC_RANGES.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i)
        .is_some_and(|&(a, b)| a <= start && end <= b && b - a >= min_wc_len)
}

/// Pure core of [`clip_rehash_runs`]: drops 64 KiB pieces completely covered by
/// non-compared `GPU_RO` or clipped `WC` sub-ranges, splitting surviving runs.
pub(crate) fn clip_rehash_runs_for(
    shadow_start: u64,
    shadow_len: u64,
    hash_size: u64,
    gpu_ro: bool,
    wc: bool,
    min_wc: u64,
    runs: Vec<crate::shadow::CardSpan>,
) -> (Vec<crate::shadow::CardSpan>, u64) {
    let mut out = Vec::with_capacity(runs.len());
    let mut skipped = 0u64;
    let size = hash_size.min(shadow_len);
    for run in runs {
        let skew = u64::from(run.skew);
        let mut cur_first: Option<u32> = None;
        let mut cur_pieces = 0u32;
        let flush = |out: &mut Vec<crate::shadow::CardSpan>, first: u32, pieces: u32| {
            let from = (u64::from(first) * 65536).saturating_sub(skew).min(shadow_len) as u32;
            let to = ((u64::from(first + pieces) * 65536).saturating_sub(skew)).min(shadow_len) as u32;
            out.push(crate::shadow::CardSpan {
                first,
                pieces,
                skew: run.skew,
                from,
                to,
            });
        };
        for i in 0..run.pieces {
            let piece = run.first + i;
            let lo = (u64::from(piece) * 65536).saturating_sub(skew) & !15;
            let hi = ((u64::from(piece + 1) * 65536).saturating_sub(skew))
                .min(size)
                .next_multiple_of(16)
                .min(shadow_len);
            let skip = if hi > lo {
                let va_lo = shadow_start.saturating_add(lo);
                let va_len = hi - lo;
                (gpu_ro && crate::shadow::is_gpu_readonly_range(va_lo, va_len))
                    || (wc && is_clipped_wc_piece(va_lo, va_len, min_wc))
            } else {
                false
            };
            if skip {
                skipped += 1;
                if let Some(f) = cur_first.take() {
                    flush(&mut out, f, cur_pieces);
                    cur_pieces = 0;
                }
            } else {
                if cur_first.is_none() {
                    cur_first = Some(piece);
                }
                cur_pieces += 1;
            }
        }
        if let Some(f) = cur_first {
            flush(&mut out, f, cur_pieces);
        }
    }
    (out, skipped)
}

/// Clips `CARD_HASH` rehash spans for `shadow` by removing 64 KiB pieces that
/// lie completely inside `GPU_RO` or clipped `WC` sub-ranges guaranteed never
/// to reach `CARD_COMPARE`.
pub(crate) fn clip_rehash_runs(
    shadow: &crate::shadow::Shadow,
    runs: Vec<crate::shadow::CardSpan>,
) -> Vec<crate::shadow::CardSpan> {
    if runs.is_empty() || !rehash_skip_on() {
        return runs;
    }
    let (start, len) = shadow.span();
    let gpu_ro = crate::shadow::gpu_ro_skip() && crate::shadow::overlaps_gpu_readonly(start, len);
    let wc = shadow.can_wc_subrange_skip() && overlaps_wc_bounds(start, len);
    if !gpu_ro && !wc {
        return runs;
    }
    let min_wc = crate::shadow::wc_no_back_min();
    let (kept, skipped) = clip_rehash_runs_for(
        start,
        len,
        shadow.card_hash_size(),
        gpu_ro,
        wc,
        min_wc,
        runs,
    );
    if skipped > 0 {
        REHASH_SKIPPED_PIECES.fetch_add(skipped, Ordering::Relaxed);
    }
    kept
}

// ---------------------------------------------------------------------------
// Lock-free Runtime Audit (`VICTORY_WC_AUDIT=1`, `VICTORY_WC_AUDIT_GUARD=1`)
// ---------------------------------------------------------------------------

const BUCKETS: usize = 5;
const BUCKET_NAMES: [&str; BUCKETS] = [
    "ph_gpu_ro",
    "ph_0x2404_wc",
    "ph_0x2004_wb",
    "other_wc",
    "other_wb",
];

/// Per-bucket compared 64 KiB pieces & GPU-changed 64 KiB pieces.
static AUDIT_COMPARED: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static AUDIT_CHANGED: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

/// Per-shadow breakdown for `other_wc` and `ph_0x2004_wb` in `VICTORY_WC_AUDIT=1`.
#[derive(Default)]
struct ShadowAuditEntry {
    len: u64,
    compared: u64,
    changed: u64,
    min_off: u64,
    max_off: u64,
    bucket: usize,
}
static AUDIT_SHADOWS: std::sync::Mutex<Option<std::collections::HashMap<u64, ShadowAuditEntry>>> =
    std::sync::Mutex::new(None);
static AUDIT_ARMED_WHOLE_SUB4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `0x2404` merge stats: `[0]=merged_pages, [1]=merged_bytes, [2]=cpu_cowritten_pages,
/// [3]=guard_armed, [4]=min_off, [5]=max_off`.
static AUDIT_WC_MERGE: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(u64::MAX),
    AtomicU64::new(0),
];

/// Lock-free bitmap covering up to 65,536 4 KiB pages (256 MiB) of `PH_WC`.
const AUDIT_BITMAP_WORDS: usize = 1024;
static AUDIT_GUARD_BITS: [AtomicU64; AUDIT_BITMAP_WORDS] = [const { AtomicU64::new(0) }; AUDIT_BITMAP_WORDS];

/// Fault counters from VEH: `[0]=title_reads, [1]=title_writes, [2]=title_other, [3]=victory_internal`.
static AUDIT_FAULTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Lock-free table of up to 32 unique `(rip, packed_access_off)` fault sites for reporting.
const SITE_SLOTS: usize = 32;
static AUDIT_SITE_RIP: [AtomicU64; SITE_SLOTS] = [const { AtomicU64::new(0) }; SITE_SLOTS];
static AUDIT_SITE_INFO: [AtomicU64; SITE_SLOTS] = [const { AtomicU64::new(0) }; SITE_SLOTS];
static AUDIT_SITE_CNT: [AtomicU64; SITE_SLOTS] = [const { AtomicU64::new(0) }; SITE_SLOTS];

/// Bounds of `victory.exe` image itself so VEH can distinguish internal accesses
/// outside `safecopy` from title accesses without taking any locks.
static HOST_EXE_BOUNDS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

fn init_host_exe_bounds() {
    if HOST_EXE_BOUNDS[1].load(Ordering::Relaxed) != 0 {
        return;
    }
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    // SAFETY: GetModuleHandleW(null) returns our own executable base, valid for process lifetime.
    unsafe {
        let base = GetModuleHandleW(std::ptr::null()) as usize;
        if base != 0 {
            let e_lfanew = *(base.wrapping_add(0x3c) as *const u32) as usize;
            let size_of_image = *(base.wrapping_add(e_lfanew + 0x50) as *const u32) as usize;
            HOST_EXE_BOUNDS[0].store(base, Ordering::Relaxed);
            HOST_EXE_BOUNDS[1].store(base.saturating_add(size_of_image), Ordering::Release);
        }
    }
}

fn bucket_for(addr: u64) -> usize {
    match region_at(addr) {
        Some(r) if r.placeholder && r.is_gpu_ro() => 0,
        Some(r) if r.placeholder && r.is_gpu_rw() && r.is_wc() => 1,
        Some(r) if r.placeholder && r.is_gpu_rw() && !r.is_wc() => 2,
        Some(r) if r.is_wc() => 3,
        _ => {
            if is_write_combined(addr, 4096) {
                3
            } else {
                4
            }
        }
    }
}

/// Records one compared 64 KiB piece in `VICTORY_WC_AUDIT=1` mode, including
/// per-shadow attribution for `other_wc` and `ph_0x2004_wb`.
pub(crate) fn audit_piece(shadow_base: u64, shadow_len: u64, addr: u64, changed: bool) {
    let b = bucket_for(addr);
    AUDIT_COMPARED[b].fetch_add(1, Ordering::Relaxed);
    if changed {
        AUDIT_CHANGED[b].fetch_add(1, Ordering::Relaxed);
        if b == 1 {
            let base = PH_WC_BASE.load(Ordering::Acquire);
            if addr >= base {
                let off = addr - base;
                AUDIT_WC_MERGE[4].fetch_min(off, Ordering::Relaxed);
                AUDIT_WC_MERGE[5].fetch_max(off + 0x10000, Ordering::Relaxed);
            }
        }
    }
    if b == 2 || b == 3 {
        let mut guard = AUDIT_SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(Default::default);
        let e = map.entry(shadow_base).or_insert_with(|| ShadowAuditEntry {
            len: shadow_len,
            compared: 0,
            changed: 0,
            min_off: u64::MAX,
            max_off: 0,
            bucket: b,
        });
        e.compared += 1;
        if changed {
            e.changed += 1;
            let off = addr.saturating_sub(shadow_base);
            e.min_off = e.min_off.min(off);
            e.max_off = e.max_off.max(off + 0x10000);
        }
    }
}

/// Arms one-shot `PAGE_GUARD` across the entire `0x2404` split-placeholder
/// sub-region once in-world GPU writes into `0x2404` have actually started
/// (used when `VICTORY_WC_SUBRANGE=1` + `VICTORY_WC_AUDIT_GUARD=1` so
/// `land.rs` never clears the guards).
fn maybe_arm_whole_sub4(wc_sub_left_mb: f64) {
    if !audit_guard_on() || !wc_subrange_skip() {
        return;
    }
    // Wait until in-world GPU shader writes into 0x2404 are active so boot
    // pool initialization (`0x00cba72f`) finishes cleanly first.
    if wc_sub_left_mb <= 0.1 {
        return;
    }
    let base = PH_WC_BASE.load(Ordering::Acquire);
    let end = PH_WC_END.load(Ordering::Acquire);
    if end <= base || AUDIT_ARMED_WHOLE_SUB4.swap(true, Ordering::AcqRel) {
        return;
    }
    init_host_exe_bounds();
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
        VirtualQuery,
    };
    let mut armed = 0u64;
    let mut page = base;
    while page < end {
        let off = page - base;
        let idx = (off >> 12) as usize;
        if idx < AUDIT_BITMAP_WORDS * 64 {
            AUDIT_GUARD_BITS[idx / 64].fetch_or(1u64 << (idx % 64), Ordering::AcqRel);
        }
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut old = 0u32;
        let ok = unsafe {
            VirtualQuery(page as *const _, &mut info, size_of_val(&info)) != 0
                && info.State == MEM_COMMIT
                && matches!(info.Protect & !PAGE_GUARD, PAGE_READONLY | PAGE_READWRITE)
                && (info.Protect & PAGE_GUARD != 0
                    || VirtualProtect(page as *const _, 4096, info.Protect | PAGE_GUARD, &mut old) != 0)
        };
        if ok {
            armed += 1;
        }
        page += 4096;
    }
    tracing::info!(
        range = format_args!("{base:#x}..{end:#x}"),
        armed_pages = armed,
        "WC_AUDIT armed one-shot PAGE_GUARD across entire 0x2404 sub-region (unmasked CPU read/write trap)"
    );
}

/// Fast lock-free check whether `addr` lies in the primary split-placeholder
/// `0x2404` (`GPU_RW|WC`) sub-region.
#[inline]
pub(crate) fn in_placeholder_wc(addr: usize) -> bool {
    let base = PH_WC_BASE.load(Ordering::Acquire);
    let end = PH_WC_END.load(Ordering::Acquire);
    let a = addr as u64;
    end > base && a >= base && a < end
}

/// Called from `land.rs` whenever real GPU-written dwords are merged into a
/// 4 KiB title page. When `VICTORY_WC_AUDIT=1` and `page_addr` is inside the
/// `0x2404` MegaBuffer sub-region, counts merged bytes, checks CPU co-write,
/// and optionally arms a one-shot `PAGE_GUARD` trap (`VICTORY_WC_AUDIT_GUARD=1`).
pub(crate) fn audit_merged_page(page_addr: usize, dwords: u64, cpu_written_since: bool) {
    if !audit_on() || !in_placeholder_wc(page_addr) {
        return;
    }
    let base = PH_WC_BASE.load(Ordering::Acquire);
    let off = (page_addr as u64).saturating_sub(base);
    AUDIT_WC_MERGE[0].fetch_add(1, Ordering::Relaxed);
    AUDIT_WC_MERGE[1].fetch_add(dwords * 4, Ordering::Relaxed);
    if cpu_written_since {
        AUDIT_WC_MERGE[2].fetch_add(1, Ordering::Relaxed);
    }
    AUDIT_WC_MERGE[4].fetch_min(off, Ordering::Relaxed);
    AUDIT_WC_MERGE[5].fetch_max(off + 4096, Ordering::Relaxed);

    if !audit_guard_on() {
        return;
    }
    init_host_exe_bounds();
    let page_idx = (off >> 12) as usize;
    if page_idx >= AUDIT_BITMAP_WORDS * 64 {
        return;
    }
    let word = page_idx / 64;
    let bit = 1u64 << (page_idx % 64);
    // Avoid redundant VirtualProtect syscalls if already armed.
    if AUDIT_GUARD_BITS[word].fetch_or(bit, Ordering::AcqRel) & bit != 0 {
        return;
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mut old = 0u32;
    // SAFETY: valid page-aligned title address; only adds PAGE_GUARD to committed page.
    let ok = unsafe {
        VirtualQuery(page_addr as *const _, &mut info, size_of_val(&info)) != 0
            && info.State == MEM_COMMIT
            && (info.Protect & PAGE_GUARD != 0
                || VirtualProtect(page_addr as *const _, 4096, info.Protect | PAGE_GUARD, &mut old) != 0)
    };
    if ok {
        AUDIT_WC_MERGE[3].fetch_add(1, Ordering::Relaxed);
    } else {
        AUDIT_GUARD_BITS[word].fetch_and(!bit, Ordering::Release);
    }
}

/// Called from `watch::on_write` VEH on `STATUS_GUARD_PAGE_VIOLATION` when
/// `audit_guard_on()` is enabled. Strictly lock-free and allocation-free.
/// Returns `true` if the fault belongs to our `0x2404` audit guard and should
/// resume with `EXCEPTION_CONTINUE_EXECUTION`.
pub(crate) fn handle_audit_guard_fault(at: usize, access: usize, rip: usize, is_safecopy: bool) -> bool {
    if !in_placeholder_wc(at) {
        return false;
    }
    let base = PH_WC_BASE.load(Ordering::Acquire);
    let off = (at as u64).saturating_sub(base);
    let page_idx = (off >> 12) as usize;
    if page_idx < AUDIT_BITMAP_WORDS * 64 {
        let word = page_idx / 64;
        let bit = 1u64 << (page_idx % 64);
        AUDIT_GUARD_BITS[word].fetch_and(!bit, Ordering::AcqRel);
    }
    let host_lo = HOST_EXE_BOUNDS[0].load(Ordering::Relaxed);
    let host_hi = HOST_EXE_BOUNDS[1].load(Ordering::Acquire);
    let is_host = is_safecopy || (host_hi > host_lo && rip >= host_lo && rip < host_hi);
    if is_host {
        AUDIT_FAULTS[3].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let idx = match access {
        0 => 0, // READ
        1 => 1, // WRITE
        _ => 2,
    };
    AUDIT_FAULTS[idx].fetch_add(1, Ordering::Relaxed);
    // Record unique (rip, access) in lock-free slot table.
    let key_rip = (rip as u64) | ((access as u64 & 3) << 62);
    for s in 0..SITE_SLOTS {
        let cur = AUDIT_SITE_RIP[s].load(Ordering::Relaxed);
        if cur == key_rip {
            AUDIT_SITE_CNT[s].fetch_add(1, Ordering::Relaxed);
            break;
        }
        if cur == 0
            && AUDIT_SITE_RIP[s]
                .compare_exchange(0, key_rip, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            AUDIT_SITE_INFO[s].store(off, Ordering::Relaxed);
            AUDIT_SITE_CNT[s].fetch_add(1, Ordering::Relaxed);
            break;
        }
    }
    true
}

/// Logs periodic sub-region audit & WC-subrange clipping statistics.
pub(crate) fn stats_line(frames: f64) {
    let wc_sub_left = WC_SUBRANGE_LEFT.swap(0, Ordering::Relaxed) as f64 / (1 << 20) as f64 / frames;
    let rehash_skipped = REHASH_SKIPPED_PIECES.swap(0, Ordering::Relaxed) as f64 / frames;
    if wc_sub_left > 0.0 || rehash_skipped > 0.0 || wc_subrange_skip() {
        tracing::info!(
            "WC sub-range clipping per frame (VICTORY_WC_SUBRANGE={}, VICTORY_SUBRANGE_REHASH={}): {wc_sub_left:.1} MB declared written left on card, {rehash_skipped:.1} rehash pieces skipped",
            u8::from(wc_subrange_skip()),
            u8::from(rehash_skip_on())
        );
    }
    if !audit_on() {
        return;
    }
    maybe_arm_whole_sub4(wc_sub_left);
    let mut parts = Vec::with_capacity(BUCKETS);
    for i in 0..BUCKETS {
        let cmp = AUDIT_COMPARED[i].swap(0, Ordering::Relaxed) as f64 / frames;
        let chg = AUDIT_CHANGED[i].swap(0, Ordering::Relaxed) as f64 / frames;
        if cmp > 0.0 || chg > 0.0 {
            parts.push(format!("{}={:.1}/{:.1}", BUCKET_NAMES[i], chg, cmp));
        }
    }
    let mp = AUDIT_WC_MERGE[0].swap(0, Ordering::Relaxed) as f64 / frames;
    let mb = AUDIT_WC_MERGE[1].swap(0, Ordering::Relaxed) as f64 / 1024.0 / frames;
    let cow = AUDIT_WC_MERGE[2].swap(0, Ordering::Relaxed) as f64 / frames;
    let armed = AUDIT_WC_MERGE[3].swap(0, Ordering::Relaxed) as f64 / frames;
    let min_off = AUDIT_WC_MERGE[4].load(Ordering::Relaxed);
    let max_off = AUDIT_WC_MERGE[5].load(Ordering::Relaxed);
    let tr = AUDIT_FAULTS[0].load(Ordering::Relaxed);
    let tw = AUDIT_FAULTS[1].load(Ordering::Relaxed);
    let to = AUDIT_FAULTS[2].load(Ordering::Relaxed);
    let hi = AUDIT_FAULTS[3].load(Ordering::Relaxed);
    let off_str = if min_off <= max_off {
        format!("{min_off:#x}..{max_off:#x}")
    } else {
        "none".to_string()
    };
    tracing::info!(
        "WC_AUDIT per frame (chg/cmp 64KiB pieces): [{}]; 0x2404 merged={mp:.1}pg ({mb:.1} KiB/f, cpu_cowrite={cow:.1}pg/f, off={off_str}, armed={armed:.1}/f); cumul_faults: title_READ={tr} title_WRITE={tw} title_other={to} victory_int={hi}",
        parts.join(", ")
    );
    if tr > 0 || tw > 0 {
        let mut sites = Vec::new();
        for s in 0..SITE_SLOTS {
            let k = AUDIT_SITE_RIP[s].load(Ordering::Relaxed);
            if k == 0 {
                break;
            }
            let acc = match k >> 62 {
                0 => "R",
                1 => "W",
                _ => "?",
            };
            let rip = k & ((1u64 << 62) - 1);
            let off = AUDIT_SITE_INFO[s].load(Ordering::Relaxed);
            let cnt = AUDIT_SITE_CNT[s].load(Ordering::Relaxed);
            sites.push(format!("{acc}@{rip:#x}(+off={off:#x})x{cnt}"));
        }
        tracing::info!("WC_AUDIT 0x2404 fault sites: {}", sites.join(", "));
    }
    {
        let mut guard = AUDIT_SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut()
            && !map.is_empty()
        {
            let mut rows: Vec<(u64, u64, u64, u64, u64, u64, usize)> = map
                .drain()
                .map(|(base, e)| (base, e.len, e.changed, e.compared, e.min_off, e.max_off, e.bucket))
                .collect();
            rows.sort_by(|a, b| b.2.cmp(&a.2).then(b.3.cmp(&a.3)));
            let top: Vec<String> = rows
                .into_iter()
                .take(12)
                .map(|(base, len, chg, cmp, lo, hi, b)| {
                    let span = if lo <= hi {
                        format!("{lo:#x}..{hi:#x}")
                    } else {
                        "-".to_string()
                    };
                    format!(
                        "{}:{base:#x}({:.0}KiB)={:.1}/{:.1}[{span}]",
                        BUCKET_NAMES[b],
                        len as f64 / 1024.0,
                        chg as f64 / frames,
                        cmp as f64 / frames
                    )
                })
                .collect();
            tracing::info!("WC_AUDIT top other_wc/0x2004 shadows (chg/cmp per frame): {}", top.join(", "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn megabuffer_five_subregions_wc_clip() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7f10_0000_0000usize;
        let s1 = 0x0a0_0000usize; // 10 MiB 0x1004 GPU_RO|WB
        let s2 = 0x010_0000usize; //  1 MiB 0x1404 GPU_RO|WC
        let s3 = 0x1b0_0000usize; // 27 MiB 0x8404 GPU_EX_R|WC
        let s4 = 0x500_0000usize; // 80 MiB 0x2404 GPU_RW|WC
        let s5 = 0x430_0000usize; // 67 MiB 0x2004 GPU_RW|WB
        let total = s1 + s2 + s3 + s4 + s5;

        title_memory_region(base, s1, 0x1004, 0x27, true);
        title_memory_region(base + s1, s2, 0x1404, 0x27, true);
        title_memory_region(base + s1 + s2, s3, 0x8404, 0x27, true);
        title_memory_region(base + s1 + s2 + s3, s4, 0x2404, 0x27, true);
        title_memory_region(base + s1 + s2 + s3 + s4, s5, 0x2004, 0x27, true);

        // Adjacent WC subregions s2 + s3 + s4 coalesce cleanly!
        assert!(!is_write_combined(base as u64, s1 as u64));
        assert!(is_write_combined((base + s1) as u64, (s2 + s3 + s4) as u64));
        assert!(!is_write_combined((base + s1 + s2) as u64, (s3 + s4 + s5) as u64));

        // After GPU-RO skips s3, remaining [s4_start .. end] clipped by non_wc_subranges leaves only s5!
        let s4_start = (base + s1 + s2 + s3) as u64;
        let s5_start = s4_start + s4 as u64;
        let end = (base + total) as u64;
        let (rem, clipped) = non_wc_subranges(s4_start, (s4 + s5) as u64, 1 << 20).unwrap();
        assert_eq!(rem, vec![(s5_start, end)]);
        assert_eq!(clipped, s4 as u64);

        // Small WC regions (< 1 MiB) are NOT clipped when min_wc_len = 1 MiB.
        let small = 0x7f20_0000_0000usize;
        title_memory_region(small, 0x4_0000, 0x2404, 0x27, false);
        assert!(non_wc_subranges(small as u64, 0x8_0000, 1 << 20).is_none());

        // Cleanup
        title_memory_region_cleared(base, total);
        title_memory_region_cleared(small, 0x4_0000);
        assert!(!is_write_combined(s4_start, s4 as u64));
        assert!(region_at(s4_start).is_none());
    }

    #[test]
    fn clip_rehash_skips_gpu_ro_and_wc_keeps_wb() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7f30_0000_0000usize;
        let s3 = 0x1b0_0000usize; // 27 MiB 0x8404 GPU_EX_R|WC
        let s4 = 0x2f0_0000usize; // 47 MiB 0x2404 GPU_RW|WC
        let s5 = 0x640_0000usize; // 100 MiB 0x2004 GPU_RW|WB
        let total = (s3 + s4 + s5) as u64;

        crate::gpu_ro::title_memory_gpu_readonly(base, s3);
        title_memory_region(base, s3, 0x8404, 0x27, true);
        title_memory_region(base + s3, s4, 0x2404, 0x27, true);
        title_memory_region(base + s3 + s4, s5, 0x2004, 0x27, true);

        let total_pieces = (total / 65536) as u32;
        let whole = vec![crate::shadow::CardSpan {
            first: 0,
            pieces: total_pieces,
            skew: 0,
            from: 0,
            to: total as u32,
        }];
        let (kept, skipped) = clip_rehash_runs_for(
            base as u64,
            total,
            total,
            true,
            true,
            1 << 20,
            whole,
        );
        // Sub3 (432 pieces) + Sub4 (752 pieces) = 1184 pieces skipped; Sub5 (1600 pieces) kept.
        assert_eq!(skipped, ((s3 + s4) / 65536) as u64);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].first, ((s3 + s4) / 65536) as u32);
        assert_eq!(kept[0].pieces, (s5 / 65536) as u32);

        // Cleanup
        crate::gpu_ro::gpu_readonly_freed(base, s3);
        title_memory_region_cleared(base, total as usize);
    }
}
