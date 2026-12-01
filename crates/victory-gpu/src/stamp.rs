//! Per-copy lock-free refresh skip stamps (`VICTORY_REFRESH_STAMPS`, on by
//! default; `0`: off; `VICTORY_AB` switches it while the title runs).
//!
//! provenance: Biskwit/VIctory-reloaded 9d4a6d25c, Biskwit, GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::watch::PAGE;

/// A hash for 64 KiB page numbers in [`Holders`].
#[derive(Default)]
pub(crate) struct HolderPageHash(u64);

impl std::hash::Hasher for HolderPageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(26)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

pub(crate) type Holders =
    std::collections::HashMap<usize, Vec<Holder>, std::hash::BuildHasherDefault<HolderPageHash>>;

/// A copy's stamp in a journal shard's [`Holders`], and the title address its
/// offsets count from.
pub(crate) struct Holder {
    pub(crate) stamp: *const Stamp,
    pub(crate) base: usize,
}

// SAFETY: the stamp is atomics, read and written by any thread; it is taken
// out of the index before its copy is dropped (`crate::watch::stamp_unregister`).
unsafe impl Send for Holder {}
// SAFETY: as above.
unsafe impl Sync for Holder {}

/// What of a host copy (offsets `[from, to)`) is known to hold every write
/// of the title's memory there that the journal holds, packed `from << 32 |
/// to`; 0 for nothing (`VICTORY_REFRESH_STAMPS`, [`stamps_on`]).
///
/// A look that found nothing new (`crate::watch::nothing_new`) sets it, under
/// the journal shard's lock, once the copy is registered
/// (`crate::watch::stamp_register`); every note of a page it holds clears it,
/// under the same shard's write lock ([`unstamp_holders`]), before the note is
/// in. So while it is set no note came for its bytes since that look, and a
/// refresh of a range inside it would find nothing new as that look did, if
/// the journal is whole for the range now: the submission's standing asking
/// holds it ([`Standing::holds`]), or its blocks are known by their bits
/// (`crate::watch::published_now`). That is asked anew at each use.
#[derive(Default)]
pub(crate) struct Stamp {
    pub(crate) word: AtomicU64,
    pub(crate) registered: AtomicBool,
}

impl Stamp {
    #[inline]
    pub(crate) fn pack(from: usize, to: usize) -> u64 {
        (from as u64) << 32 | to as u64
    }

    #[inline]
    pub(crate) fn unpack(word: u64) -> (usize, usize) {
        ((word >> 32) as usize, (word & 0xffff_ffff) as usize)
    }

    /// Whether the copy is in the index.
    #[inline]
    pub(crate) fn registered(&self) -> bool {
        self.registered.load(Ordering::Acquire)
    }

    /// Whether offsets `[from, to)` lie in what the stamp holds.
    #[inline]
    pub(crate) fn covers(&self, from: usize, to: usize) -> bool {
        let word = self.word.load(Ordering::Acquire);
        let (f, t) = Stamp::unpack(word);
        word != 0 && f <= from && to <= t
    }

    /// Offsets `[from, to)` were found to hold everything: with the journal
    /// shard's read lock held, so that no note comes between the look and
    /// this. Joined to what it holds if they touch (no note came for that
    /// either, or it would be 0), else instead of it.
    pub(crate) fn extend(&self, from: usize, to: usize) {
        use Ordering::{AcqRel, Acquire, Relaxed};
        if from >= to || !self.registered.load(Acquire) {
            return;
        }
        let mut was = self.word.load(Acquire);
        loop {
            let (f, t) = Stamp::unpack(was);
            let now = if was != 0 && f <= to && from <= t {
                Stamp::pack(f.min(from), t.max(to))
            } else {
                Stamp::pack(from, to)
            };
            if now == was {
                return;
            }
            match self.word.compare_exchange_weak(was, now, AcqRel, Acquire) {
                Ok(_) => {
                    STAMPS[2].fetch_add(1, Relaxed);
                    return;
                }
                Err(there) => was = there,
            }
        }
    }
}

/// The most bytes of a copy that is stamped: its offsets fit the stamp, and
/// bigger copies (the title's 174 MB heap) are refreshed a part at a time
/// and written somewhere nearly always.
pub(crate) const STAMP_MOST: usize = 64 << 20;

/// Since the last frame line: refreshes skipped by their stamps, stamps
/// cleared by notes, stamps set or widened, copies registered, and the
/// nanoseconds of clearing under a journal shard's write lock.
pub(crate) static STAMPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Before a note of `page`: the stamps of the copies in `holders` that hold
/// it lose what they say of it ([`Stamp`]).
pub(crate) fn unstamp_holders(holders: &Holders, page: usize) {
    use Ordering::{Relaxed, Release};
    let Some(list) = holders.get(&page) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    for holder in list {
        // SAFETY: a stamp is in the index from its registration to its
        // copy's drop, which takes it out under the shard's write lock first.
        let stamp = unsafe { &*holder.stamp };
        let word = stamp.word.load(Relaxed);
        if word == 0 {
            continue;
        }
        // The page's bytes as offsets of the copy (its first page may begin
        // before the copy).
        let (lo, hi) = (
            (page * PAGE).saturating_sub(holder.base),
            (page + 1) * PAGE - holder.base,
        );
        let (from, to) = Stamp::unpack(word);
        if from < hi && lo < to {
            stamp.word.store(0, Release);
            STAMPS[1].fetch_add(1, Relaxed);
        }
    }
    #[cfg(feature = "diagnostics")]
    STAMPS[4].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// Whether copies keep stamps (`VICTORY_REFRESH_STAMPS` on by default unless
/// `0`, or named in `VICTORY_AB`: kept in both phases, so that they hold when
/// the switch comes on). Needs the light refreshes.
pub(crate) fn stamps_armed() -> bool {
    #[cfg(test)]
    if STAMPS_FORCED.load(Ordering::Relaxed) {
        return crate::watch::light();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        let named = crate::ab::bit("VICTORY_REFRESH_STAMPS").is_some();
        #[cfg(not(feature = "diagnostics"))]
        let named = false;
        crate::watch::light()
            && (named || std::env::var_os("VICTORY_REFRESH_STAMPS").is_none_or(|v| v != "0"))
    })
}

/// Tests that need stamps whatever the environment says.
#[cfg(test)]
pub(crate) static STAMPS_FORCED: AtomicBool = AtomicBool::new(false);

/// Whether a submission's refreshes that their copies' stamps say are fresh
/// are skipped now ([`Stamp`]; on by default unless `VICTORY_REFRESH_STAMPS=0`
/// or toggled off by `VICTORY_AB`).
pub(crate) fn stamps_on() -> bool {
    if !stamps_armed() {
        return false;
    }
    #[cfg(test)]
    if STAMPS_FORCED.load(Ordering::Relaxed) {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_REFRESH_STAMPS") {
        return on;
    }
    true
}

/// What the submission's standing asking holds, as it stood when taken
/// (`crate::watch::standing`).
pub(crate) struct Standing {
    id: u64,
    current: &'static AtomicU64,
    /// Non-nested page ranges sorted with strictly increasing start and end.
    ranges: Vec<(usize, usize)>,
}

impl Standing {
    pub(crate) fn empty(current: &'static AtomicU64) -> Self {
        Self {
            id: 0,
            current,
            ranges: Vec::new(),
        }
    }

    /// Builds [`Standing`] from sorted `Ahead::ranges`, pruning nested intervals
    /// so starts and ends both rise strictly (preserving exact `Ahead::holds`
    /// semantics in a single binary search).
    pub(crate) fn from_sorted(id: u64, current: &'static AtomicU64, sorted: &[(usize, usize)]) -> Self {
        if id == 0 || sorted.is_empty() {
            return Self::empty(current);
        }
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        let mut max_end = 0usize;
        for &(s, e) in sorted {
            if e <= max_end {
                continue;
            }
            max_end = e;
            match ranges.last_mut() {
                Some(last) if last.0 == s => last.1 = e,
                _ => ranges.push((s, e)),
            }
        }
        Self { id, current, ranges }
    }

    /// Whether the asking still stands and holds `[start, end)`: then the
    /// journal holds every write the kernel had of it when it was made.
    #[inline]
    pub(crate) fn holds(&self, start: usize, end: usize) -> bool {
        if self.id == 0 || self.current.load(Ordering::Acquire) != self.id {
            return false;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let past = self.ranges.partition_point(|&(s, _)| s <= first);
        past != 0 && self.ranges[past - 1].1 >= last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A note of a page takes from a copy's stamp what the stamp said, if
    /// the stamp holds some of the page's bytes, and leaves other stamps
    /// (and the same stamp, of other bytes) alone. (Invariant 1.)
    #[test]
    fn a_note_takes_from_a_stamp_only_what_it_touches() {
        let [one, two]: [&'static Stamp; 2] = [Box::leak(Box::default()), Box::leak(Box::default())];
        let mut holders: Holders =
            std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new());
        let (a, b) = (10 * PAGE + 0x100, 20 * PAGE);
        for (stamp, base, pages) in [(one, a, 10..14), (two, b, 20..23)] {
            for page in pages {
                holders.entry(page).or_default().push(Holder {
                    stamp: std::ptr::from_ref(stamp),
                    base,
                });
            }
            stamp.registered.store(true, Ordering::Relaxed);
        }
        let set = |stamp: &Stamp, from: usize, to: usize| {
            stamp.word.store(Stamp::pack(from, to), Ordering::Relaxed)
        };
        set(one, 0, 3 * PAGE);
        set(two, PAGE, 2 * PAGE);
        unstamp_holders(&holders, 22);
        assert!(two.covers(PAGE, 2 * PAGE), "page 22 is beside its bytes");
        unstamp_holders(&holders, 30);
        assert!(
            one.covers(0, 3 * PAGE) && two.covers(PAGE, 2 * PAGE),
            "a page nobody holds"
        );
        unstamp_holders(&holders, 21);
        assert!(!two.covers(PAGE, PAGE + 1), "a part of page 21");
        unstamp_holders(&holders, 10);
        assert!(!one.covers(0, 1), "the copy's first page, which begins before it");
        set(one, 3 * PAGE - 0x100, 3 * PAGE + 16);
        unstamp_holders(&holders, 12);
        assert!(one.covers(3 * PAGE - 0x100, 3 * PAGE + 16));
        unstamp_holders(&holders, 13);
        assert!(!one.covers(3 * PAGE - 0x100, 3 * PAGE));
    }

    /// A stamp joins what it holds to a range that touches it, and else
    /// holds the newer; it takes nothing while its copy is not registered.
    #[test]
    fn a_stamp_joins_ranges_that_touch() {
        let stamp = Stamp::default();
        stamp.extend(0, 100);
        assert!(!stamp.covers(0, 1), "not registered");
        stamp.registered.store(true, Ordering::Relaxed);
        stamp.extend(0, 100);
        stamp.extend(100, 300);
        assert!(stamp.covers(0, 300));
        stamp.extend(50, 60);
        assert!(stamp.covers(0, 300));
        stamp.extend(400, 500);
        assert!(stamp.covers(400, 500) && !stamp.covers(0, 1));
        assert!(!stamp.covers(399, 401));
    }

    #[test]
    fn standing_from_sorted_prunes_nested_ranges_and_preserves_holds() {
        static CUR: AtomicU64 = AtomicU64::new(7);
        let sorted = [(0, 10), (0, 20), (5, 12), (18, 30)];
        let st = Standing::from_sorted(7, &CUR, &sorted);
        assert!(st.holds(5 * PAGE, 15 * PAGE));
        assert!(st.holds(18 * PAGE, 30 * PAGE));
        assert!(!st.holds(5 * PAGE, 25 * PAGE));
    }
}
