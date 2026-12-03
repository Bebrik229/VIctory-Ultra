//! Dedicated pool of `BATCH_ARGS_BYTES` device-local indirect batch scratch
//! buffers (`VICTORY_BATCH_SCRATCH_POOL`, on by default unless `0`).
//!
//! Provenance: `Corgansm/victory-corgi` (`f9cf4cb3d3`, GPL-3.0-or-later).
//! Previously each [`HostList`] retained up to four `batch_args` buffers across
//! resets (or retired extras behind `bury_lag`), pinning ~2.3 GB of uncounted
//! VRAM across pooled lists on 12 GB cards. Because [`HostList::reset`] runs
//! only after every submission of that list has completed on the GPU and
//! [`HostList::batches_common`] has returned active buffers to `COMMON`, the
//! buffers can be recycled immediately through [`SPARE_BATCHES`] up to
//! [`BATCH_SPARE_MOST`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::uav_pool::BATCH_ARGS_BYTES;

/// Maximum bytes held in [`SPARE_BATCHES`] (64 MiB; 32 MiB on limited-RAM hosts).
const BATCH_SPARE_MOST: u64 = 64 << 20;
const BATCH_SPARE_LIMITED: u64 = 32 << 20;

struct BatchBuf(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter `SPARE_BATCHES` only
// after every submission using them has finished and `batches_common` left them
// in `D3D12_RESOURCE_STATE_COMMON`.
unsafe impl Send for BatchBuf {}

static SPARE_BATCHES: Mutex<Vec<BatchBuf>> = Mutex::new(Vec::new());

/// `[hits, misses, kept_count, released_count]`.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) fn batch_pool() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_BATCH_SCRATCH_POOL") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

fn cap_buffers() -> usize {
    let limit = if crate::residency::limited_host_ram() {
        BATCH_SPARE_LIMITED
    } else {
        BATCH_SPARE_MOST
    };
    (limit / BATCH_ARGS_BYTES.max(1)).max(1) as usize
}

/// Takes a `COMMON`-state `batch_args` scratch buffer from [`SPARE_BATCHES`].
pub(super) fn take_batch_scratch() -> Option<ID3D12Resource> {
    if !batch_pool() {
        return None;
    }
    let popped = SPARE_BATCHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop();
    match popped {
        Some(BatchBuf(buf)) => {
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[2].fetch_sub(1, Ordering::Relaxed);
            Some(buf)
        }
        None => {
            STATS[1].fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// Returns `COMMON`-state `batch_args` buffers from a reset [`HostList`] to
/// [`SPARE_BATCHES`], disposing overflow asynchronously via [`crate::reaper`].
pub(super) fn give_batches(buffers: Vec<ID3D12Resource>) {
    if buffers.is_empty() {
        return;
    }
    if !batch_pool() {
        STATS[3].fetch_add(buffers.len() as u64, Ordering::Relaxed);
        crate::reaper::dispose(buffers);
        return;
    }
    let cap = if crate::residency::critical_commit() {
        0
    } else {
        cap_buffers()
    };
    let mut overflow = Vec::new();
    let mut added = 0u64;
    {
        let mut spare = SPARE_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
        for buf in buffers {
            if spare.len() < cap {
                spare.push(BatchBuf(buf));
                added += 1;
            } else {
                overflow.push(buf);
            }
        }
    }
    if added > 0 {
        STATS[2].fetch_add(added, Ordering::Relaxed);
    }
    if !overflow.is_empty() {
        STATS[3].fetch_add(overflow.len() as u64, Ordering::Relaxed);
        crate::reaper::dispose(overflow);
    }
}

/// Logs [`SPARE_BATCHES`] occupancy and hit/miss/release counters (`copystat::log_memory`).
pub(crate) fn batch_scratch_line() {
    let hits = STATS[0].load(Ordering::Relaxed);
    let misses = STATS[1].load(Ordering::Relaxed);
    let kept = STATS[2].load(Ordering::Relaxed);
    let released = STATS[3].load(Ordering::Relaxed);
    let kept_mb = (kept * BATCH_ARGS_BYTES) as f64 / (1 << 20) as f64;
    tracing::info!(
        "indirect batch scratch pool (VICTORY_BATCH_SCRATCH_POOL={}): {kept} buffers ({kept_mb:.1} MB) kept, {hits} hits, {misses} misses, {released} released",
        u8::from(batch_pool()),
    );
}
