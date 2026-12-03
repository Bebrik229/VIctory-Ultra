//! Pooled device-local scratch buffers (`UAV_SPARE`) for [`HostList`].
//!
//! Ported from `ToLIManl/VIctory-Hydra` (`71f001c3`, `babf5115`, GPL-3.0-or-later).
//! Creating a committed `D3D12_HEAP_TYPE_DEFAULT` UAV buffer costs a synchronous
//! `CreateCommittedResource` (64 KiB minimum alignment), `MakeResident`, and
//! copy-queue fence wait, and dropping it every recording drives `victory-reaper`
//! COM `Release` stalls. `HostList` recycles its per-recording `between`
//! buffers at [`HostList::reset`] and its `card_budget`, `indirect_args`,
//! `batch_args`, and `place_between` buffers through [`UAV_SPARE`], keyed by
//! exact `Width` in power-of-two multiples of 64 KiB.
//!
//! Only buffers verified to be back in `D3D12_RESOURCE_STATE_COMMON` and past
//! every in-flight GPU submission plus [`super::bury_lag`] ([`retire_uavs`],
//! [`drain_retired_uavs`]) enter [`UAV_SPARE`], and only scratch consumers that
//! overwrite their ranges before reading take from it (`Host::uav_buffer`
//! preserves zero-initialized semantics for `Shadow`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::*;

/// Minimum D3D12 default-heap placement alignment (64 KiB).
const MIN_UAV_BUCKET: u64 = 64 << 10;

/// Byte width of [`HostList::card_budget`]: 64 KiB matches D3D12 default-heap
/// placement alignment and shares the 64 KiB bucket with scratch UAVs.
pub(super) const CARD_BUDGET_BYTES: u64 = MIN_UAV_BUCKET;

/// Byte width of one [`HostList::batch_args`] buffer (`BATCHES * JOBS * SLOT`).
pub(super) const BATCH_ARGS_BYTES: u64 =
    (BATCHES as u64) * (crate::indirect::batch::JOBS as u64) * (crate::indirect::batch::SLOT as u64);

/// Maximum bytes kept in [`UAV_SPARE`] on > 32 GiB hosts.
const UAV_SPARE_MOST: u64 = 256 << 20;

/// Maximum bytes kept in [`UAV_SPARE`] when [`crate::residency::limited_host_ram`] is true.
const UAV_SPARE_LIMITED: u64 = 128 << 20;

/// Largest single scratch UAV buffer rounded to a power of two and cached.
const UAV_SPARE_MAX_ITEM: u64 = 16 << 20;

/// Warm floor retained under mild pressure or 10 s idle-watermark trims so
/// steady-state command list churn does not fall back to synchronous stalls.
const UAV_SPARE_WARM_FLOOR: u64 = 16 << 20;

struct SpareUav(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter UAV_SPARE only after
// returning to COMMON and passing every in-flight submission fence + bury_lag.
unsafe impl Send for SpareUav {}

static UAV_SPARE: Mutex<Spare<SpareUav>> = Mutex::new(Spare::new());

type RetiredBatch = (u64, Vec<(SpareUav, u64)>);
static RETIRED_UAVS: Mutex<VecDeque<RetiredBatch>> = Mutex::new(VecDeque::new());

/// `[hits, misses, kept_count, kept_bytes, trimmed_bytes]`.
pub(crate) static UAV_SPARE_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

// Allocator / scratch watermark trim (`VICTORY_ALLOCATOR_TRIM=1`, memory stack by
// skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0).
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM")
            .is_some_and(|v| v == "1")
            .then(|| {
                std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(30u64)
                    .clamp(5, 3600)
            })
    })
}

pub(crate) fn leave_uav_pool() {
    trim_uav_spare_to(0);
}

fn keeps_under_pressure() -> bool {
    !crate::residency::critical_commit()
}

impl<T> Spare<T> {
    /// Releases idle bytes above `floor` up to the low-water mark seen since
    /// the last trim.
    pub(super) fn trim_above(&mut self, floor: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        let mut left = self.low.saturating_sub(floor);
        while let Some(at) = self.kept.iter().position(|(_, s)| *s <= left) {
            let (thing, size) = self.kept.remove(at);
            left -= size;
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.bytes;
        out
    }

    /// Releases oldest kept items until total kept bytes <= `most`.
    pub(super) fn trim_to(&mut self, most: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        while self.bytes > most && !self.kept.is_empty() {
            let (thing, size) = self.kept.remove(0);
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.low.min(self.bytes);
        out
    }
}

impl Deferred {
    pub(super) fn retire_pooled_uavs(&mut self) {
        retire_uavs(std::mem::take(&mut self.retired_uavs));
        if !self.between_uavs.is_empty() {
            super::retire_resources(
                std::mem::take(&mut self.between_uavs)
                    .into_iter()
                    .map(|(b, _)| b)
                    .collect(),
            );
        }
    }
}

impl HostList {
    /// Before the list closes: per-recording `between` scratch buffers transition
    /// `COPY_SOURCE -> COMMON` and move to `retired_uavs` for `uav_pool` reuse.
    pub(super) fn between_common(&self) {
        let uavs = std::mem::take(&mut self.deferred().between_uavs);
        if uavs.is_empty() {
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = uavs
            .iter()
            .map(|(b, _)| transition(b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        // SAFETY: an open list and live buffers left in `COPY_SOURCE` by `place_source`.
        unsafe { self.list.raw().ResourceBarrier(&barriers) };
        self.deferred().retired_uavs.extend(uavs);
    }

    /// Returns oversized scratch UAV buffers (`> 256 KiB`) to `uav_pool` on reset
    /// so pooled lists do not pin peak high-water VRAM forever.
    pub(super) fn reset_uav_scratch(&self) {
        let mut oversized = Vec::new();
        {
            let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|(_, cap)| *cap > (256 << 10))
                && let Some(old) = slot.take()
            {
                oversized.push(old);
            }
        }
        {
            let mut between = self.place_between.lock().unwrap_or_else(|e| e.into_inner());
            if between.as_ref().is_some_and(|(_, cap)| *cap > (256 << 10))
                && let Some(old) = between.take()
            {
                oversized.push(old);
            }
        }
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            if args.1 == 0 && args.0.len() > 4 {
                oversized.extend(args.0.drain(4..).map(|b| (b, BATCH_ARGS_BYTES)));
            }
        }
        if !oversized.is_empty() {
            retire_uavs(oversized);
        }
    }
}

impl Drop for HostList {
    fn drop(&mut self) {
        let unclosed = self.deferred.get_mut().map_or(true, |d| {
            d.indirect_readable != 0 || d.budget_zeroed || !d.between_uavs.is_empty()
        });
        let mut uavs = Vec::new();
        let mut unpooled = Vec::new();
        if let Some(Some(card)) = self.card_budget.take() {
            if unclosed {
                unpooled.push(card);
            } else {
                uavs.push((card, CARD_BUDGET_BYTES));
            }
        }
        if let Some((indirect, cap)) = self.indirect_args.get_mut().ok().and_then(|s| s.take()) {
            if unclosed {
                unpooled.push(indirect);
            } else {
                uavs.push((indirect, cap));
            }
        }
        if let Some((between, cap)) = self.place_between.get_mut().ok().and_then(|s| s.take()) {
            uavs.push((between, cap));
        }
        if let Ok(args) = self.batch_args.get_mut() {
            let left = std::mem::take(&mut args.1);
            let buffers = std::mem::take(&mut args.0);
            if left == 0 && !unclosed {
                for b in buffers {
                    uavs.push((b, BATCH_ARGS_BYTES));
                }
            } else {
                unpooled.extend(buffers);
            }
        }
        retire_uavs(uavs);
        super::retire_resources(unpooled);
    }
}

/// Whether [`HostList`] shares device-local scratch UAV buffers through
/// [`UAV_SPARE`] (`VICTORY_UAV_POOL=0` disables pooling; `VICTORY_AB` can
/// flip it live across phases).
pub(super) fn uav_pool() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_UAV_POOL") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_POOL").is_none_or(|v| v != "0"))
}

pub(super) fn uav_spare_limit() -> u64 {
    if crate::residency::limited_host_ram() {
        UAV_SPARE_LIMITED
    } else {
        UAV_SPARE_MOST
    }
}

/// Rounds a scratch UAV request to a power-of-two multiple of 64 KiB up to
/// [`UAV_SPARE_MAX_ITEM`] (64 KiB multiples above that), keeping bucket counts
/// small while every buffer keeps `GetDesc().Width == requested_bucket_size`.
pub(super) fn uav_bucket_size(size: u64) -> u64 {
    let clamped = size.max(MIN_UAV_BUCKET);
    if clamped <= UAV_SPARE_MAX_ITEM {
        clamped
            .checked_next_power_of_two()
            .unwrap_or_else(|| clamped.next_multiple_of(MIN_UAV_BUCKET))
    } else {
        clamped.next_multiple_of(MIN_UAV_BUCKET)
    }
}

/// Takes a `COMMON`-state device-local UAV buffer of exact `size` bytes from
/// [`UAV_SPARE`], falling back to [`Host::uav_buffer`].
pub(super) fn take_uav(host: &Host, size: u64) -> Option<ID3D12Resource> {
    if uav_pool()
        && size <= UAV_SPARE_MAX_ITEM
        && let Some(SpareUav(buffer)) = UAV_SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        UAV_SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
        UAV_SPARE_STATS[2].fetch_sub(1, Ordering::Relaxed);
        UAV_SPARE_STATS[3].fetch_sub(size, Ordering::Relaxed);
        return Some(buffer);
    }
    UAV_SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
    if super::reserve::card_lane(size) {
        if let Some(buffer) = super::reserve::take_card() {
            return Some(buffer);
        }
        let started = std::time::Instant::now();
        let buffer = host.uav_buffer(size)?;
        super::reserve::made_by_list(started);
        return Some(buffer);
    }
    host.uav_buffer(size)
}

/// Returns `COMMON`-state UAV buffers whose GPU work and `bury_lag` have
/// completed to [`UAV_SPARE`], disposing overflow outside the lock.
fn give_uavs_wrapped(buffers: Vec<(SpareUav, u64)>) {
    if buffers.is_empty() {
        return;
    }
    let pool_on = uav_pool();
    let limit = uav_spare_limit();
    let mut freed = Vec::new();
    {
        let mut spare = UAV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (buffer, size) in buffers {
            let rejected = if pool_on && size <= UAV_SPARE_MAX_ITEM {
                spare.give(buffer, size, limit)
            } else {
                Some(buffer)
            };
            match rejected {
                None => {
                    UAV_SPARE_STATS[2].fetch_add(1, Ordering::Relaxed);
                    UAV_SPARE_STATS[3].fetch_add(size, Ordering::Relaxed);
                }
                Some(SpareUav(buffer)) => freed.push(buffer),
            }
        }
    }
    maybe_window_trim();
    if !freed.is_empty() {
        crate::reaper::dispose(freed);
    }
}

#[inline]
fn can_reuse_now(lag: u64, started: u64, finished: u64) -> bool {
    lag == 0 && started <= finished
}

fn take_ready_batches<T>(retired: &mut VecDeque<(u64, T)>, finished: u64) -> Vec<T> {
    let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
    if n == 0 {
        return Vec::new();
    }
    retired.drain(..n).map(|(_, list)| list).collect()
}

/// Returns `buffers` to [`UAV_SPARE`] once all currently started or queued GPU
/// submissions plus [`super::bury_lag`] have completed (or via `retire_resources`
/// when pooling is disabled so `bury_lag` is always respected).
pub(super) fn retire_uavs(buffers: Vec<(ID3D12Resource, u64)>) {
    if buffers.is_empty() {
        return;
    }
    if !uav_pool() {
        super::retire_resources(buffers.into_iter().map(|(b, _)| b).collect());
        return;
    }
    let wrapped: Vec<(SpareUav, u64)> = buffers.into_iter().map(|(b, s)| (SpareUav(b), s)).collect();
    let started = STARTED.load(Ordering::Acquire) + crate::queue::queued();
    let finished = FINISHED.load(Ordering::Acquire);
    if can_reuse_now(super::bury_lag(), started, finished) {
        give_uavs_wrapped(wrapped);
        return;
    }
    RETIRED_UAVS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, wrapped));
}

/// Drains UAV batches whose in-flight submission fence `finished` (already
/// offset by `bury_lag()` in `host::bury`) has completed.
pub(super) fn drain_retired_uavs(finished: u64) {
    let ready = {
        let mut retired = RETIRED_UAVS.lock().unwrap_or_else(|e| e.into_inner());
        take_ready_batches(&mut retired, finished)
    };
    for list in ready {
        give_uavs_wrapped(list);
    }
}

fn high_vram_usage() -> (bool, bool) {
    let Some([budget, used, ..]) = host().and_then(|h| h.video_memory()) else {
        return (false, false);
    };
    if budget == 0 {
        return (false, false);
    }
    let pct = u128::from(used) * 100 / u128::from(budget);
    (pct >= 88, pct >= 95)
}

fn maybe_window_trim() {
    if allocator_trim().is_none() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now >= last + 10_000
        && LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let (vram_high, vram_critical) = high_vram_usage();
        let floor = if vram_critical || crate::residency::critical_commit() {
            0
        } else if vram_high {
            UAV_SPARE_WARM_FLOOR
        } else {
            UAV_SPARE_WARM_FLOOR * 2
        };
        let trimmed = UAV_SPARE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim_above(floor);
        account_trimmed(trimmed);
    }
}

/// Trims [`UAV_SPARE`] down to `max_bytes` immediately.
pub(super) fn trim_uav_spare_to(max_bytes: u64) {
    let trimmed = UAV_SPARE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim_to(max_bytes);
    account_trimmed(trimmed);
}

/// Called when host memory is pressured (`trim_spare_chunks`).
pub(super) fn trim_uav_spare_pressure() {
    let floor = if crate::residency::critical_commit() || !keeps_under_pressure() {
        0
    } else {
        UAV_SPARE_WARM_FLOOR
    };
    trim_uav_spare_to(floor);
}

/// Once-per-second sweep hook (`Host::sweep`): trims on VRAM or host pressure
/// and advances the 10-second idle-watermark window when `allocator_trim` is on.
pub(super) fn sweep_uav_spare() {
    let (vram_high, vram_critical) = high_vram_usage();
    if crate::residency::critical_commit()
        || vram_critical
        || (crate::residency::pressured() && !keeps_under_pressure())
    {
        trim_uav_spare_to(0);
    } else if crate::residency::pressured() || vram_high {
        trim_uav_spare_to(UAV_SPARE_WARM_FLOOR);
    } else {
        maybe_window_trim();
    }
}

fn account_trimmed(trimmed: Vec<(SpareUav, u64)>) {
    if trimmed.is_empty() {
        return;
    }
    let count = trimmed.len() as u64;
    let bytes: u64 = trimmed.iter().map(|(_, s)| *s).sum();
    UAV_SPARE_STATS[2].fetch_sub(count, Ordering::Relaxed);
    UAV_SPARE_STATS[3].fetch_sub(bytes, Ordering::Relaxed);
    UAV_SPARE_STATS[4].fetch_add(bytes, Ordering::Relaxed);
    let resources: Vec<ID3D12Resource> = trimmed.into_iter().map(|(SpareUav(b), _)| b).collect();
    crate::reaper::dispose(resources);
}

pub(super) fn line(frames: f64) {
    let frames = frames.max(1.0);
    let hits = UAV_SPARE_STATS[0].swap(0, Ordering::Relaxed);
    let misses = UAV_SPARE_STATS[1].swap(0, Ordering::Relaxed);
    let trimmed = UAV_SPARE_STATS[4].swap(0, Ordering::Relaxed);
    if hits == 0 && misses == 0 && trimmed == 0 {
        return;
    }
    let kept = UAV_SPARE_STATS[2].load(Ordering::Relaxed);
    let kept_mb = UAV_SPARE_STATS[3].load(Ordering::Relaxed) >> 20;
    tracing::info!(
        "uav scratch pool (VICTORY_UAV_POOL={}): {:.1} hits/frame, {:.1} misses/frame, {kept} buffers ({kept_mb} MB) kept, {:.1} MB trimmed",
        u8::from(uav_pool()),
        hits as f64 / frames,
        misses as f64 / frames,
        trimmed as f64 / (1 << 20) as f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_sizes_are_power_of_two_multiples_of_64_kib_up_to_cap() {
        assert_eq!(uav_bucket_size(0), 64 << 10);
        assert_eq!(uav_bucket_size(256), 64 << 10);
        assert_eq!(uav_bucket_size(64 << 10), 64 << 10);
        assert_eq!(uav_bucket_size((64 << 10) + 1), 128 << 10);
        assert_eq!(uav_bucket_size(200 << 10), 256 << 10);
        assert_eq!(uav_bucket_size(UAV_SPARE_MAX_ITEM), UAV_SPARE_MAX_ITEM);
        assert_eq!(
            uav_bucket_size(UAV_SPARE_MAX_ITEM + 1),
            UAV_SPARE_MAX_ITEM + (64 << 10)
        );
    }

    #[test]
    fn bury_lag_gates_immediate_reuse_and_drains_only_past_lag_margin() {
        // Non-zero bury_lag never reuses immediately even when started <= finished.
        assert!(!can_reuse_now(64, 10, 10));
        assert!(!can_reuse_now(16, 0, 10));
        assert!(can_reuse_now(0, 10, 10));
        assert!(!can_reuse_now(0, 11, 10));

        let mut retired = VecDeque::from([(100u64, 1u32), (120, 2), (165, 3)]);
        // At GPU fence 164 with bury_lag=64, effective finished is 100: only stamp 100 drains.
        assert_eq!(take_ready_batches(&mut retired, 164u64.saturating_sub(64)), vec![1]);
        assert_eq!(retired.len(), 2);
        // At GPU fence 183 (effective 119), stamp 120 still waits.
        assert!(take_ready_batches(&mut retired, 183u64.saturating_sub(64)).is_empty());
        // At GPU fence 230 (effective 166), remaining batches drain in order.
        assert_eq!(take_ready_batches(&mut retired, 230u64.saturating_sub(64)), vec![2, 3]);
        assert!(retired.is_empty());
    }

    #[test]
    fn spare_trim_above_and_trim_to_maintain_low_water_accounting() {
        let mut spare = Spare::new();
        assert_eq!(spare.give("a", 64 << 10, 512 << 10), None);
        assert_eq!(spare.give("b", 128 << 10, 512 << 10), None);
        assert_eq!(spare.give("c", 64 << 10, 512 << 10), None);
        assert_eq!(spare.bytes, 256 << 10);
        // Taking "c" sets low-water mark to 192 KiB, then giving it back raises bytes to 256 KiB
        // while `low` stays at 192 KiB.
        let _ = spare.take(64 << 10);
        spare.low = spare.bytes;
        assert_eq!(spare.give("c2", 64 << 10, 512 << 10), None);
        assert_eq!((spare.bytes, spare.low), (256 << 10, 192 << 10));

        let trimmed = spare.trim_above(128 << 10);
        let trimmed_bytes: u64 = trimmed.iter().map(|(_, s)| *s).sum();
        assert_eq!(trimmed_bytes, 64 << 10);
        assert_eq!(spare.bytes, 192 << 10);

        let hard = spare.trim_to(64 << 10);
        let hard_bytes: u64 = hard.iter().map(|(_, s)| *s).sum();
        assert_eq!(hard_bytes, 128 << 10);
        assert_eq!(spare.bytes, 64 << 10);
    }
}
