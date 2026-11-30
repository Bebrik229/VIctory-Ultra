//! Title memory the console's GPU may read but not write.
//!
//! The title asks for parts of its memory with GPU page protection bits
//! (`PAGE_GRAPHICS_READONLY`, `_EXECUTE`, `_EXECUTE_READ`, without
//! `_READWRITE` / `_EXECUTE_READWRITE`): on the console the GPU's MMU refuses
//! shader stores there. A title may still place one buffer across regions of
//! both kinds and bind one raw UAV over it all (a CPU-written constant ring,
//! read-only to the GPU, followed by pools shaders write). Declaring the
//! whole view as shader-written makes every CPU fill of the read-only part
//! wait for the flights or go through the card's steps.
//!
//! This book keeps those regions; [`writable_subranges`] cuts them out of a
//! shader write declaration (`VICTORY_GPU_RO_SKIP=0`: off).

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Disjoint, sorted `[start, end)` intervals of GPU-read-only title memory.
static GPU_READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Lowest start and highest end across `GPU_READONLY` (both 0 when empty), for
/// a lock-free fast path on hot shader write declarations.
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn update_gpu_ro_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// Whether shader UAV write declarations exclude GPU-read-only sub-ranges
/// (`VICTORY_GPU_RO_SKIP=0` disables it; `VICTORY_GPU_RO_CHECK=1` also leaves
/// full ranges declared so the compare pass can verify zero GPU writes hit
/// them). On by default.
pub(crate) fn gpu_ro_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !gpu_ro_check() && std::env::var_os("VICTORY_GPU_RO_SKIP").is_none_or(|v| v != "0")
    })
}

/// Verification mode (`VICTORY_GPU_RO_CHECK=1`, off by default): keeps full
/// UAV ranges declared and warns if any GPU compare pass ever sees a changed
/// 64 KiB piece inside a GPU-read-only region.
pub(crate) fn gpu_ro_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"))
}

/// Bytes of shader UAV write declarations clipped away as GPU-read-only since
/// the last frame-rate line.
pub(crate) static GPU_RO_LEFT: AtomicU64 = AtomicU64::new(0);

/// Records `[at, at + len)` as GPU-read-only title memory.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    let Some(end) = (at as u64).checked_add(len as u64) else {
        return;
    };
    let start = at as u64;
    if len == 0 {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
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
    update_gpu_ro_bounds(&all);
    let regions = all.len();
    drop(all);
    tracing::info!(
        start = format_args!("{start:#x}"),
        len = format_args!("{len:#x}"),
        regions,
        "GPU-read-only title memory noted (VICTORY_GPU_RO_SKIP={})",
        u8::from(gpu_ro_skip())
    );
}

/// Removes `[at, at + len)` from GPU-read-only tracking (splitting any larger
/// interval that contains it).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let hi = GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed);
    if hi <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    update_gpu_ro_bounds(&all);
}

/// The title let go of `[at, at + len)` (`len` 0: the whole allocation at
/// `at`): GPU-read-only intervals in it are forgotten.
pub(crate) fn gpu_readonly_freed(at: usize, len: usize) {
    let start = at as u64;
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        update_gpu_ro_bounds(&all);
    }
}

/// Whether `[start, start + len)` overlaps any GPU-read-only region.
pub(crate) fn overlaps_gpu_readonly(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, _)| a < end)
}

/// Whether every byte of `[start, start + len)` lies inside a `GPU_READONLY`
/// region (`PAGE_GRAPHICS_READONLY` / `EXECUTE` / `EXECUTE_READ`), so no GPU
/// shader can write to it.
pub(crate) fn is_gpu_readonly_range(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || !gpu_ro_skip()
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) < end
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) > start
    {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, b)| a <= start && end <= b)
}

/// Subtracts GPU-read-only regions from `[start, start + len)`.
/// Returns `None` when nothing overlaps (fast path, zero allocation), or
/// `Some(remaining)` with the GPU-writable sub-ranges inside `[start, end)`.
pub(crate) fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn book() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7a00_0000_0000usize;
        title_memory_gpu_readonly(base, 0x1b0_0000);
        // A view over the read-only prefix and the writable rest.
        let len = 0xae0_0000u64;
        assert_eq!(
            writable_subranges(base as u64, len),
            Some(vec![(base as u64 + 0x1b0_0000, base as u64 + len)])
        );
        // Entirely inside: nothing left.
        assert_eq!(writable_subranges(base as u64 + 0x1000, 0x1000), Some(vec![]));
        // Elsewhere: untouched.
        assert_eq!(writable_subranges(base as u64 + 0x200_0000, 0x1000), None);
        // A hole punched in the middle splits it; a view across gets two writable pieces.
        title_memory_gpu_writable(base + 0x10_0000, 0x10_0000);
        assert_eq!(
            writable_subranges(base as u64, 0x200_0000),
            Some(vec![
                (base as u64 + 0x10_0000, base as u64 + 0x20_0000),
                (base as u64 + 0x1b0_0000, base as u64 + 0x200_0000),
            ])
        );
        // Adjacent regions merge.
        title_memory_gpu_readonly(base + 0x10_0000, 0x10_0000);
        assert_eq!(writable_subranges(base as u64, 0x1b0_0000), Some(vec![]));
        // Freed by start with no length: the region goes.
        gpu_readonly_freed(base, 0);
        assert_eq!(writable_subranges(base as u64, len), None);
    }

    #[test]
    fn clips_gpu_readonly_prefix_and_keeps_writable_suffix() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7e10_0000_0000usize;
        let ro_len = 0x0100_0000usize;
        let rw_len = 0x09e0_0000usize;
        let total = (ro_len + rw_len) as u64;

        title_memory_gpu_readonly(base, ro_len);
        title_memory_gpu_writable(base + ro_len, rw_len);

        assert_eq!(
            writable_subranges(base as u64, total),
            Some(vec![((base + ro_len) as u64, base as u64 + total)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1000));
        assert!(overlaps_gpu_readonly((base + ro_len - 0x1000) as u64, 0x2000));
        assert!(!overlaps_gpu_readonly((base + ro_len) as u64, 0x1000));
        assert!(is_gpu_readonly_range(base as u64, ro_len as u64));
        assert!(is_gpu_readonly_range((base + 0x4000) as u64, 0xb0));
        assert!(!is_gpu_readonly_range((base + ro_len - 0x1000) as u64, 0x2000));
        assert!(!is_gpu_readonly_range((base + ro_len) as u64, 0x1000));
        assert_eq!(writable_subranges((base + ro_len) as u64, rw_len as u64), None);

        gpu_readonly_freed(base, ro_len + rw_len);
        assert_eq!(writable_subranges(base as u64, total), None);
    }

    #[test]
    fn splits_middle_hole_suffix_and_whole_ro() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7e20_0000_0000usize;
        title_memory_gpu_readonly(base + 0x2_0000, 0x3_0000);

        assert_eq!(writable_subranges((base + 0x2_0000) as u64, 0x3_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));
        assert_eq!(
            writable_subranges(base as u64, 0x8_0000),
            Some(vec![
                (base as u64, (base + 0x2_0000) as u64),
                ((base + 0x5_0000) as u64, (base + 0x8_0000) as u64),
            ])
        );
        assert_eq!(
            writable_subranges(base as u64, 0x4_0000),
            Some(vec![(base as u64, (base + 0x2_0000) as u64)])
        );
        assert_eq!(writable_subranges(base as u64, 0x2_0000), None);
        assert_eq!(writable_subranges((base + 0x5_0000) as u64, 0x3_0000), None);

        gpu_readonly_freed(base + 0x2_0000, 0);
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x3_0000));
    }

    #[test]
    fn merges_and_splits_gpu_readonly_intervals() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7e30_0000_0000usize;
        title_memory_gpu_readonly(base, 0x2_0000);
        title_memory_gpu_readonly(base + 0x2_0000, 0x2_0000);
        title_memory_gpu_readonly(base + 0x3_0000, 0x3_0000);

        assert_eq!(writable_subranges(base as u64, 0x6_0000), Some(vec![]));

        title_memory_gpu_writable(base + 0x2_0000, 0x2_0000);
        assert_eq!(
            writable_subranges(base as u64, 0x6_0000),
            Some(vec![((base + 0x2_0000) as u64, (base + 0x4_0000) as u64)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1_0000));
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x2_0000));
        assert!(overlaps_gpu_readonly((base + 0x5_0000) as u64, 0x1_0000));

        gpu_readonly_freed(base, 0x6_0000);
        assert!(!overlaps_gpu_readonly(base as u64, 0x6_0000));
    }
}
