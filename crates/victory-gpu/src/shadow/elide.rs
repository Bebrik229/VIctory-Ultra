//! Copy-back elision (`VICTORY_COPYBACK_ELIDE`): a big host copy in the card's
//! memory that only the card ever changes is not copied back into title memory.
//!
//! Every submission that declares a copy's ranges as written by shaders
//! ([`Shadow::gpu_writes`] / [`Shadow::shader_writes`]) has them compared on the
//! card, fetched and put into title memory where they differ. For a copy whose
//! bytes the title never reads on the CPU this is pure overhead.
//!
//! Provenance: ported from ProjectLeonida/mandy `8592ce3b22` + `6fc66854d8`
//! (NotRexed, GPL-3.0-or-later), itself ported from maren-halv/VIctory-DXR
//! `dd83629` (`VICTORY_GPU_ONLY_COPYBACK`, GPL-3.0-or-later).
//!
//! Off by default (`VICTORY_COPYBACK_ELIDE=1` or `2`): heuristic based on
//! observed uploads, fetches, overlap and list-step CPU reads. Small buffers
//! (< `VICTORY_COPYBACK_ELIDE_MIN_MB`, default 4 MiB) are never skipped, and
//! any sign of a CPU reader or overlapping shadow triggers sticky demotion.

use super::{Arc, EXACT, LOOSE, Shadow, WINDOW, buffers_read};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The state of a copy ([`Shadow::elide`]).
pub(super) const OBSERVING: u8 = 0;
pub(super) const PROMOTED: u8 = 1;
/// Sticky.
pub(super) const DEMOTED: u8 = 2;

/// Frames from the first fetch seen to promotion, at least.
pub(super) const WARMUP_FRAMES: u64 = 60;
/// Pieces fetched in that time, at least.
pub(super) const MIN_FETCHED_PIECES: u64 = 16;
/// Times the window starts over (an upload came in) before sticky demotion.
pub(super) const MAX_RESETS: u32 = 4;

const SWITCH: &str = "VICTORY_COPYBACK_ELIDE";

/// Whether elision watches copies (and promotes or demotes them).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::ab::bit(SWITCH).is_some() {
            return true;
        }
        std::env::var(SWITCH)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "2"))
    })
}

/// Whether a promoted copy is skipped now (`VICTORY_COPYBACK_ELIDE=1` or `2`).
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(SWITCH) {
        return on;
    }
    enabled()
}

/// `1`: promoted when nothing was uploaded while watched.
/// `2`: also allows disjoint uploaded vs fetched pieces.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var(SWITCH).as_deref().map(str::trim) {
        Ok("2") => 2,
        _ => 1,
    })
}

/// Minimum copy size watched (`VICTORY_COPYBACK_ELIDE_MIN_MB`, default 4 MiB).
fn min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_COPYBACK_ELIDE_MIN_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4)
            << 20
    })
}

/// Lowest start and highest end of watched copies (`[0, 0]` = none) for lock-free fast reject.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Only the large card-resident shadows currently `OBSERVING` or `PROMOTED`
/// (`<= ~20` entries, instead of scanning all `~3,500` `CARDED` entries per `cpu_read`).
static WATCHED: Mutex<Vec<(u64, u64, u64, std::sync::Weak<Shadow>)>> = Mutex::new(Vec::new());
static WATCHED_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// `[promoted_count, promoted_bytes, demotions, skipped_decls, skipped_bytes]`.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Per-copy observation tracker of uploaded and fetched 64 KiB pieces.
#[derive(Default)]
pub(super) struct Tracker {
    window_start: u64,
    fetched: u64,
    up_bits: Vec<u64>,
    fetched_bits: Vec<u64>,
    resets: u32,
}

impl Tracker {
    fn set(bits: &mut Vec<u64>, piece: usize) {
        let w = piece / 64;
        if w >= bits.len() {
            bits.resize(w + 1, 0);
        }
        bits[w] |= 1u64 << (piece % 64);
    }

    fn has(bits: &[u64], piece: usize) -> bool {
        bits.get(piece / 64).is_some_and(|&w| (w >> (piece % 64)) & 1 != 0)
    }

    fn reset(&mut self) -> bool {
        self.resets += 1;
        self.window_start = 0;
        self.fetched = 0;
        self.up_bits.iter_mut().for_each(|w| *w = 0);
        self.fetched_bits.iter_mut().for_each(|w| *w = 0);
        self.resets > MAX_RESETS
    }

    /// Pieces `[first, last)` were uploaded to the copy. Returns `true` if sticky-demoted.
    pub(super) fn upload(&mut self, mode: u8, promoted: bool, first: usize, last: usize) -> bool {
        if first >= last {
            return false;
        }
        if mode == 1 {
            return promoted || self.reset();
        }
        let mut overlaps = false;
        for p in first..last {
            if Self::has(&self.fetched_bits, p) {
                overlaps = true;
                break;
            }
            if !promoted {
                Self::set(&mut self.up_bits, p);
            }
        }
        if !overlaps {
            return false;
        }
        promoted || self.reset()
    }

    /// Pieces fetched from the copy in `frame`. Returns `(promote, demote)`.
    pub(super) fn fetch(&mut self, mode: u8, frame: u64, pieces: &[usize]) -> (bool, bool) {
        if pieces.is_empty() {
            return (false, false);
        }
        if self.window_start == 0 {
            self.window_start = frame;
        }
        for &p in pieces {
            if mode == 2 && Self::has(&self.up_bits, p) {
                return (false, self.reset());
            }
            Self::set(&mut self.fetched_bits, p);
        }
        self.fetched += pieces.len() as u64;
        (
            self.fetched >= MIN_FETCHED_PIECES && frame.saturating_sub(self.window_start) >= WARMUP_FRAMES,
            false,
        )
    }
}

/// Whether another copy of any kind (buffer, exact view, loose window) overlaps `[start, start + len)`.
fn has_overlap(start: u64, len: u64, own: u64) -> bool {
    let Some(end) = start.checked_add(len) else {
        return true;
    };
    {
        let map = buffers_read();
        for (_, entry) in map.range(..=(start, usize::MAX)).rev().take(64) {
            if entry.end > start && entry.shadow.as_ref().is_some_and(|s| s.id != own) {
                return true;
            }
        }
        for (_, entry) in map.range((start.saturating_add(1), 0)..(end, 0)) {
            if entry.shadow.as_ref().is_some_and(|s| s.id != own) {
                return true;
            }
        }
    }
    {
        let guard = EXACT.read().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = &*guard {
            for (&(at, n), (s, _, _)) in map.iter() {
                if at < end && at.saturating_add(n) > start && s.id != own {
                    return true;
                }
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        for (&(at, n), s) in loose.range((start.saturating_sub(WINDOW), 0)..(end, 0)) {
            if at.saturating_add(n) > start && s.id != own {
                return true;
            }
        }
    }
    false
}

/// Watched copies other than `skip` that overlap `[start, start + len)` are sticky-demoted.
fn demote_overlapping(start: u64, len: u64, skip: u64, why: &'static str) {
    if WATCHED_ACTIVE.load(Ordering::Relaxed) == 0 || len == 0 {
        return;
    }
    let (lo, hi) = (BOUNDS[0].load(Ordering::Relaxed), BOUNDS[1].load(Ordering::Relaxed));
    let end = start.saturating_add(len);
    if hi == 0 || start >= hi || end <= lo {
        return;
    }
    let mut copies: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        watched.retain(|&(id, s, e, ref weak)| {
            let Some(shadow) = weak.upgrade() else {
                return false;
            };
            if shadow.elide.load(Ordering::Relaxed) == DEMOTED {
                return false;
            }
            if id != skip && s < end && e > start {
                copies.push(shadow);
                return false;
            }
            true
        });
        WATCHED_ACTIVE.store(watched.len(), Ordering::Relaxed);
    }
    for shadow in copies {
        shadow.elide_demote(why);
    }
}

/// A list step reads title memory `[at, at + len)` on the CPU: demote any watched copy there.
pub(crate) fn cpu_read(at: usize, len: usize) {
    if enabled() && len > 0 {
        demote_overlapping(at as u64, len as u64, 0, "a list step reads it on the CPU");
    }
}

/// A new host copy was created: demote overlapping watched copies. Call outside table locks.
pub(super) fn made(shadow: &Shadow) {
    if enabled() {
        demote_overlapping(
            shadow.start,
            shadow.len,
            shadow.id,
            "another host copy of the same memory was made",
        );
    }
}

/// Pieces fetched from copies, grouped by consecutive shadow, feeding promotion tracking.
pub(crate) fn fetched<'a>(pieces: impl Iterator<Item = (&'a Arc<Shadow>, usize, usize)>) {
    if !enabled() {
        return;
    }
    let mut run: Option<(&Arc<Shadow>, Vec<(usize, usize)>)> = None;
    for (shadow, lo, hi) in pieces {
        match &mut run {
            Some((last, ranges)) if Arc::ptr_eq(last, shadow) => ranges.push((lo, hi)),
            _ => {
                if let Some((last, ranges)) = run.take() {
                    last.elide_fetched(&ranges);
                }
                run = Some((shadow, vec![(lo, hi)]));
            }
        }
    }
    if let Some((last, ranges)) = run {
        last.elide_fetched(&ranges);
    }
}

/// Logs copy-back elision statistics on the meter cadence when active.
pub(crate) fn log(frames: f64) {
    if !enabled() {
        return;
    }
    let skipped = STATS[3].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0);
    let bytes = STATS[4].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0);
    tracing::info!(
        "copy-back elision (VICTORY_COPYBACK_ELIDE={}, on {}, from {} MB): {} copies promoted ({} MB), {} demoted; {skipped:.1} declarations a frame skipped ({bytes:.1} MB)",
        mode(),
        on(),
        min_bytes() >> 20,
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed) >> 20,
        STATS[2].load(Ordering::Relaxed),
    );
}

impl Shadow {
    /// Registers a newly created card-resident buffer shadow eligible for watching.
    pub(super) fn elide_note_bounds(self: &Arc<Self>) {
        if !enabled() || self.window || self.card.is_none() || self.len < min_bytes() {
            return;
        }
        let end = self.start.saturating_add(self.len);
        let _ = BOUNDS[0].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(if cur == 0 { self.start } else { cur.min(self.start) })
        });
        BOUNDS[1].fetch_max(end, Ordering::Relaxed);
        let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        watched.retain(|(_, _, _, w)| w.strong_count() > 0);
        watched.push((self.id, self.start, end, Arc::downgrade(self)));
        WATCHED_ACTIVE.store(watched.len(), Ordering::Relaxed);
    }

    /// Whether shader/GPU write declarations on this copy are currently elided.
    #[inline]
    pub(super) fn elide_skip(&self) -> bool {
        self.elide.load(Ordering::Acquire) == PROMOTED && on()
    }

    /// Records a skipped write declaration.
    pub(super) fn elide_skipped(&self, len: u64) {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        STATS[4].fetch_add(len, Ordering::Relaxed);
    }

    /// Sticky demotion out of copy-back elision.
    pub(super) fn elide_demote(&self, why: &'static str) {
        let was = self.elide.swap(DEMOTED, Ordering::AcqRel);
        if was == PROMOTED {
            STATS[0].fetch_sub(1, Ordering::Relaxed);
            STATS[1].fetch_sub(self.len, Ordering::Relaxed);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                start = format_args!("{:#x}", self.start),
                len = self.len,
                why,
                "copy no longer left out of the copy-back (VICTORY_COPYBACK_ELIDE)"
            );
        }
    }

    /// CPU ranges (offsets in copy) uploaded to card side.
    pub(super) fn elide_uploaded(&self, ranges: &[(usize, usize)]) {
        if !enabled() || self.window || self.len < min_bytes() {
            return;
        }
        let state = self.elide.load(Ordering::Acquire);
        if state == DEMOTED || self.card.is_none() {
            return;
        }
        let demote = {
            let mut tracker = self.elide_track.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().filter(|r| r.0 < r.1).any(|&(a, b)| {
                let pieces = self.pieces(a, b);
                tracker.upload(mode(), state == PROMOTED, pieces.start, pieces.end)
            })
        };
        if demote {
            self.elide_demote("the CPU wrote it");
        }
    }

    /// Ranges (offsets in copy) fetched from card side; may promote after warmup.
    pub(super) fn elide_fetched(&self, ranges: &[(usize, usize)]) {
        if self.window
            || self.len < min_bytes()
            || ranges.is_empty()
            || self.elide.load(Ordering::Acquire) != OBSERVING
            || self.card.is_none()
        {
            return;
        }
        let mut pieces: Vec<usize> = Vec::with_capacity(ranges.len());
        for &(lo, hi) in ranges {
            if lo < hi {
                pieces.extend(self.pieces(lo, hi));
            }
        }
        let (promote, demote) = self
            .elide_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fetch(mode(), crate::frame::current(), &pieces);
        if demote {
            self.elide_demote("uploads and fetches over the same pieces");
            return;
        }
        if !promote {
            return;
        }
        if has_overlap(self.start, self.len, self.id) {
            self.elide_demote("another host copy of the same memory");
            return;
        }
        if self
            .elide
            .compare_exchange(OBSERVING, PROMOTED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.keep_stores();
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(self.len, Ordering::Relaxed);
            tracing::info!(
                start = format_args!("{:#x}", self.start),
                len = self.len,
                "copy left out of the copy-back: nothing but shaders wrote it for {WARMUP_FRAMES} frames (VICTORY_COPYBACK_ELIDE)"
            );
        }
    }

    /// Decrements promoted stats on drop.
    pub(super) fn elide_gone(&self) {
        if self.elide.load(Ordering::Relaxed) == PROMOTED {
            STATS[0].fetch_sub(1, Ordering::Relaxed);
            STATS[1].fetch_sub(self.len, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(n: usize) -> Vec<usize> {
        (0..n).collect()
    }

    #[test]
    fn mode_one_promotes_after_warmup_and_demotes_on_upload() {
        let mut t = Tracker::default();
        assert!(!t.upload(1, false, 0, 16));
        assert_eq!(t.fetch(1, 2, &run(8)), (false, false));
        assert_eq!(t.fetch(1, 2 + WARMUP_FRAMES - 1, &run(MIN_FETCHED_PIECES as usize)), (false, false));
        assert_eq!(t.fetch(1, 2 + WARMUP_FRAMES, &[0]), (true, false));
        assert!(t.upload(1, true, 5, 6));
    }

    #[test]
    fn too_many_uploads_while_watching_end_the_watching() {
        let mut t = Tracker::default();
        for _ in 0..MAX_RESETS {
            assert!(!t.upload(1, false, 0, 1));
        }
        assert!(t.upload(1, false, 0, 1));
    }

    #[test]
    fn an_empty_range_is_nothing() {
        let mut t = Tracker::default();
        assert!(!t.upload(1, true, 3, 3));
        assert_eq!(t.fetch(1, 9, &[]), (false, false));
        assert_eq!(t.window_start, 0);
    }

    #[test]
    fn it_takes_both_enough_pieces_and_enough_frames() {
        let mut t = Tracker::default();
        assert_eq!(t.fetch(1, 10, &run(MIN_FETCHED_PIECES as usize)), (false, false));
        assert_eq!(t.fetch(1, 10 + WARMUP_FRAMES - 1, &[1]), (false, false));
        let mut t = Tracker::default();
        assert_eq!(t.fetch(1, 10, &[0]), (false, false));
        assert_eq!(t.fetch(1, 10 + 10 * WARMUP_FRAMES, &[0]), (false, false));
    }

    #[test]
    fn mode_two_allows_apart_uploads_and_demotes_on_overlap() {
        let mut t = Tracker::default();
        assert!(!t.upload(2, false, 0, 4));
        let gpu: Vec<usize> = (10..10 + MIN_FETCHED_PIECES as usize).collect();
        assert_eq!(t.fetch(2, 1, &gpu), (false, false));
        assert!(!t.upload(2, false, 0, 4));
        assert_eq!(t.fetch(2, 1 + WARMUP_FRAMES, &[10]), (true, false));
        assert!(!t.upload(2, true, 0, 4));
        assert!(t.upload(2, true, 10, 11));
    }

    #[test]
    fn mode_two_fetch_over_an_uploaded_piece_starts_over() {
        let mut t = Tracker::default();
        assert!(!t.upload(2, false, 4, 6));
        assert_eq!(t.fetch(2, 5, &[3, 4]), (false, false));
        assert_eq!(t.resets, 1);
        assert_eq!(t.fetch(2, 6, &[4]), (false, false));
        assert_eq!(t.resets, 1);
        assert!(!t.upload(2, false, 4, 5));
        assert_eq!(t.resets, 2);
        assert_eq!(t.fetch(2, 7, &[4]), (false, false));
    }

    #[test]
    fn mode_two_gives_up_too() {
        let mut t = Tracker::default();
        for _ in 0..MAX_RESETS {
            assert!(!t.upload(2, false, 0, 1));
            assert_eq!(t.fetch(2, 1, &[0]), (false, false));
        }
        assert!(!t.upload(2, false, 0, 1));
        assert_eq!(t.fetch(2, 1, &[0]), (false, true));
    }

    #[test]
    fn bits_grow_to_the_piece() {
        let mut bits = Vec::new();
        assert!(!Tracker::has(&bits, 1000));
        Tracker::set(&mut bits, 1000);
        assert!(Tracker::has(&bits, 1000));
        assert!(!Tracker::has(&bits, 999));
        assert!(!Tracker::has(&bits, 100_000));
    }
}
