//! 4 KiB per-part GPU compare narrowing (`VICTORY_FETCH_PARTS`), card-dirty
//! masked collection (`VICTORY_UNDER_MASKS`), and stamp freshness / skip
//! verification (`VICTORY_REFRESH_STAMPS`, `VICTORY_REFRESH_CHECK`).
//!
//! provenance: Corgansm/victory-corgi 99fab93e2, Corgansm, GPL-3.0-or-later
//! provenance: Biskwit/VIctory-reloaded 649f5df1a & 9d4a6d25c, Biskwit, GPL-3.0-or-later

use super::*;

/// The 4 KiB parts of a 64 KiB piece that the compare on the card flags
/// one by one ([`fetch_parts`]).
pub(crate) const PARTS: u32 = 16;

/// Whether the compare on the card hashes each 4 KiB part of a piece as
/// well as the whole, so that a fetch brings down only the parts that
/// differ (`VICTORY_FETCH_PARTS`, on by default unless `0`).
///
/// With `VICTORY_FETCH_CHECK=1` the pieces still come down whole, as that
/// check hashes a piece as the compare does (`crate::host::torn`); only
/// the merge is then narrowed.
pub(crate) fn fetch_parts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FETCH_PARTS").is_none_or(|v| v != "0"))
}

/// The offsets to fetch of a piece whose 4 KiB parts `mask` flags, as runs
/// of parts that touch, each cut to `[lo, hi)` (what lies of the piece in
/// the range declared). `base` is where the compare's parts begin: the
/// piece's own offset rounded down to 16 ([`Shadow::card_hashed`]), which
/// is what the compare hashes from.
///
/// A `mask` of 0 means nothing is known of the parts (the piece was not
/// compared, or the compare flagged it without a mask): the whole of
/// `[lo, hi)`. Nothing to fetch is an answer: the parts that changed can
/// all lie outside the declared range, and the piece is flagged by its
/// own hash, which covers the whole 64 KiB.
pub(crate) fn card_part_runs(base: usize, mask: u32, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if mask == 0 || mask >= (1 << PARTS) - 1 || lo >= hi {
        return vec![(lo, hi)];
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut part = 0;
    while part < PARTS {
        if mask & (1 << part) == 0 {
            part += 1;
            continue;
        }
        let mut end = part + 1;
        while end < PARTS && mask & (1 << end) != 0 {
            end += 1;
        }
        let from = (base + part as usize * 4096).max(lo);
        let to = (base + end as usize * 4096).min(hi);
        if from < to {
            out.push((from, to));
        }
        part = end;
    }
    out
}

/// Since the last frame line, with `VICTORY_REFRESH_CHECK=1`: refreshes left
/// out that were checked ([`Shadow::skip_check`]), the bytes compared, blocks
/// found differing (the first time in a row), blocks said stale; refreshes
/// left out by a stamp where the journal would not have ([`Skip::StampAlone`]),
/// and those of them that differed.
pub(crate) static SKIP_CHECKED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What left a refresh out, for [`Shadow::skip_check`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Skip {
    /// The journal ([`Shadow::nothing_new`]), as without stamps.
    Journal,
    /// The copy's stamp, and the journal would have too.
    StampAndJournal,
    /// The copy's stamp, where the journal would have refreshed (or asked).
    StampAlone,
}

impl Skip {
    /// One in so many of the skips the journal makes too is checked.
    const SAMPLE: usize = 16;
}

/// `VICTORY_REFRESH_CHECK=1`.
fn refresh_checking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
}

fn take_card_dirty_one(
    shadow: &Shadow,
    c: &Card,
    sent_as: u64,
    fetched: u64,
    relay_on: bool,
) -> (Vec<(usize, usize)>, Vec<crate::masked::Masked>) {
    let gap = if join_dirty_gap()
        && !shadow.written.load(Ordering::Acquire)
        && !shadow.changes_only.load(Ordering::Acquire)
        && !shadow.has_pending.load(Ordering::Acquire)
    {
        512
    } else {
        0
    };
    let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
    let ranges = joined_with_gap(std::mem::take(&mut *dirty), gap);
    let mut sent_non_empty = false;
    if relay_on {
        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
        sent.forget(fetched);
        sent.note_joined(sent_as, ranges.clone());
        sent_non_empty = !sent.is_empty();
    }
    let pages = {
        let mut masks = c.masks.lock().unwrap_or_else(|e| e.into_inner());
        let pages = masks.take(sent_as, relay_on, fetched);
        c.has_masks.store(!masks.is_empty(), Ordering::Release);
        if relay_on {
            // Publish `has_sent` and `has_masks` before clearing `has_dirty`.
            c.has_sent
                .store(sent_non_empty || masks.has_sent(), Ordering::Release);
        }
        pages
    };
    c.has_dirty.store(false, Ordering::Release);
    if !ranges.is_empty() {
        shadow.elide_uploaded(&ranges);
    }
    if !pages.is_empty() && super::elide::enabled() {
        let masked_ranges: Vec<(usize, usize)> = pages
            .iter()
            .map(|p| (p.at, p.at.saturating_add(p.words as usize * 4)))
            .collect();
        shadow.elide_uploaded(&masked_ranges);
    }
    (ranges, pages)
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch, and its 4 KiB [`crate::masked::Masked`] pages under flights'
/// writes (a copy with masks alone is included with an empty range list).
pub(crate) fn card_dirty(
    sent_as: u64,
) -> (
    Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    Vec<Vec<crate::masked::Masked>>,
) {
    if card_lists() {
        return card_dirty_listed(sent_as);
    }
    let (mut out, mut masked) = (Vec::new(), Vec::new());
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let relay_on = relay();
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let Some(c) = shadow.card.as_ref() else {
            return true;
        };
        if !c.has_dirty.load(Ordering::Acquire) {
            return true;
        }
        let (ranges, pages) = take_card_dirty_one(&shadow, c, sent_as, fetched, relay_on);
        if !ranges.is_empty() || !pages.is_empty() {
            out.push((shadow, ranges));
            masked.push(pages);
        }
        true
    });
    (out, masked)
}

/// [`card_dirty`] from [`TOUCHED`] (`VICTORY_CARD_LISTS`; provenance:
/// Corgansm/victory-corgi e02057d9f + foxhound 441446d, GPL-3.0-or-later).
fn card_dirty_listed(
    sent_as: u64,
) -> (
    Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    Vec<Vec<crate::masked::Masked>>,
) {
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let relay_on = relay();
    let mut items: Vec<(Arc<Shadow>, Vec<(usize, usize)>, Vec<crate::masked::Masked>)> =
        Vec::with_capacity(touched.len());
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let Some(c) = shadow.card.as_ref() else {
            continue;
        };
        if !c.has_dirty.load(Ordering::Acquire) {
            continue;
        }
        let (ranges, pages) = take_card_dirty_one(&shadow, c, sent_as, fetched, relay_on);
        if !ranges.is_empty() || !pages.is_empty() {
            items.push((shadow, ranges, pages));
        }
    }
    // Preserve creation order as when all `CARDED` entries were scanned.
    items.sort_unstable_by_key(|(shadow, ..)| shadow.id);
    let mut out = Vec::with_capacity(items.len());
    let mut masked = Vec::with_capacity(items.len());
    for (shadow, ranges, pages) in items {
        out.push((shadow, ranges));
        masked.push(pages);
    }
    (out, masked)
}

impl Shadow {
    /// Pages of the title's words under flights' writes, by mask, to go to
    /// the card's side with its changed runs ([`crate::masked`]).
    pub(super) fn card_masked(&self, pages: Vec<crate::masked::Masked>) {
        let Some(card) = &self.card else {
            return;
        };
        if pages.is_empty() {
            return;
        }
        let _dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        card.masks.lock().unwrap_or_else(|e| e.into_inner()).put(pages);
        card.has_masks.store(true, Ordering::Release);
        if card_lists() {
            if !card.has_dirty.swap(true, Ordering::AcqRel)
                && let Some(me) = card.me.get()
            {
                TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
            }
        } else {
            card.has_dirty.store(true, Ordering::Release);
        }
    }

    /// Whether a refresh of `[address, address + len)` is known to copy
    /// nothing by the copy's stamp alone (`VICTORY_REFRESH_STAMPS`): the
    /// stamp holds the range, so no note of the journal came for it since a
    /// look found nothing new there; and the journal is whole for the range
    /// now, by the submission's standing asking (`standing`, write-watched
    /// memory) or by the blocks' bits (view memory), as that look asks.
    /// No lock is taken and nothing is asked.
    pub(crate) fn fresh(self: &Arc<Self>, address: usize, len: usize, standing: &crate::watch::Standing) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !self.stamp.covers(from - start, to - start) {
            return false;
        }
        let known = match self.watched.load(Ordering::Relaxed) {
            1 => standing.holds(from, to),
            GUARDED => crate::watch::published_now(from, to),
            _ => false,
        };
        if known {
            crate::watch::STAMPS[0].fetch_add(1, Ordering::Relaxed);
            if refresh_checking() {
                let journal = self.looks_same_inner(None, address, len);
                self.skip_check(
                    address,
                    len,
                    if journal { Skip::StampAndJournal } else { Skip::StampAlone },
                );
            }
        }
        known
    }

    /// Whether the copy's stamp holds offsets `[from, to)`.
    #[cfg(test)]
    pub(crate) fn stamped(&self, from: usize, to: usize) -> bool {
        self.stamp.covers(from, to)
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): checks a
    /// refresh left out as copying nothing against title memory.
    pub(super) fn skip_check(&self, address: usize, len: usize, kind: Skip) {
        use std::collections::HashMap;
        if !refresh_checking() {
            return;
        }
        const MOST: usize = 1 << 20;
        static TURN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SAMPLED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static DIFFERING: Mutex<Option<HashMap<u64, HashMap<usize, u32>>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let (from, to) = (address.max(start), (address + len).min(start + self.len as usize));
        if from >= to || self.place.is_some() {
            return;
        }
        if kind == Skip::StampAlone {
            SKIP_CHECKED[4].fetch_add(1, Ordering::Relaxed);
        } else if !SAMPLED.fetch_add(1, Ordering::Relaxed).is_multiple_of(Skip::SAMPLE) {
            return;
        }
        let (from, to) = if to - from > MOST {
            let at = from + TURN.fetch_add(MOST, Ordering::Relaxed) % (to - from - MOST + 1);
            (at, at + MOST)
        } else {
            (from, to)
        };
        let mut busy: Vec<(usize, usize)> = if self.has_pending.load(Ordering::Acquire) {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        } else {
            Vec::new()
        };
        busy.sort_unstable();
        let runs_pending = !busy.is_empty();
        let mut runs = Vec::new();
        let mut at = from;
        for (a, e) in busy {
            if a > at {
                runs.push((at, a));
            }
            at = at.max(e);
        }
        if at < to {
            runs.push((at, to));
        }
        let (step, sample) = if self.mapped { (4096, 64) } else { (PAGE, PAGE) };
        let (mut same, mut differ) = (Vec::new(), Vec::new());
        TITLE.with_borrow_mut(|title| {
            for (a, e) in runs {
                let mut at = a;
                while at < e {
                    let next = ((at / step + 1) * step).min(e);
                    let n = (next - at).min(sample);
                    title.resize(n, 0);
                    if crate::host::read_into(at as *const u8, &mut title[..n]) {
                        // SAFETY: `[at, next)` lies in the copy, inside its
                        // mapping; no shader's range holds it.
                        let held = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                        SKIP_CHECKED[1].fetch_add(n as u64, Ordering::Relaxed);
                        if held == &title[..n] {
                            same.push(at / PAGE);
                        } else {
                            differ.push((at / PAGE, at, first_difference(held, &title[..n])));
                        }
                    }
                    at = next;
                }
            }
        });
        SKIP_CHECKED[0].fetch_add(1, Ordering::Relaxed);
        differ.dedup_by_key(|d| d.0);
        same.dedup();
        same.retain(|block| !differ.iter().any(|d| d.0 == *block));
        if same.is_empty() && differ.is_empty() {
            return;
        }
        let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(Default::default);
        let blocks = map.entry(self.id).or_default();
        for block in same {
            blocks.remove(&block);
        }
        if kind == Skip::StampAlone && !differ.is_empty() {
            SKIP_CHECKED[5].fetch_add(1, Ordering::Relaxed);
            static TOLD: AtomicU64 = AtomicU64::new(0);
            if TOLD.fetch_add(1, Ordering::Relaxed) < 32 {
                let (block, at, first) = differ[0];
                let (taken, ranged) = {
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    let taken = copied.at.get(block - start / PAGE).copied();
                    let ranged = self.ranged(from, to);
                    (taken, ranged)
                };
                tracing::info!(
                    copy = self.id,
                    copy_start = format_args!("{start:#x}"),
                    copy_bytes = self.len,
                    refreshed = format_args!("{from:#x}..{to:#x}"),
                    address = format_args!("{at:#x}"),
                    first_difference = ?first.map(|d| format!("{:#x}", at + d)),
                    journal = crate::watch::last_write(block),
                    taken,
                    ranged,
                    shader_writes = runs_pending,
                    "a refresh left out by its stamp alone differed from title memory (VICTORY_REFRESH_CHECK=1)"
                );
            }
        }
        for (block, at, first) in differ {
            let times = blocks.entry(block).or_insert(0);
            *times += 1;
            if *times == 1 {
                SKIP_CHECKED[2].fetch_add(1, Ordering::Relaxed);
            }
            if *times == 3 {
                SKIP_CHECKED[3].fetch_add(1, Ordering::Relaxed);
                let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if said <= 64 || said.is_power_of_two() {
                    tracing::warn!(
                        said,
                        skipped_by = ?kind,
                        copy = self.id,
                        copy_start = format_args!("{start:#x}"),
                        copy_bytes = self.len,
                        address = format_args!("{at:#x}"),
                        first_difference = ?first.map(|d| format!("{:#x}", at + d)),
                        stamped = self.stamp.registered(),
                        watched = self.watched.load(Ordering::Relaxed),
                        on_the_card = self.card.is_some(),
                        window = self.window,
                        "a refresh left out as copying nothing left a host copy stale, three times in a row (VICTORY_REFRESH_CHECK=1)"
                    );
                }
            }
        }
        if blocks.is_empty() {
            map.remove(&self.id);
        }
    }
}

#[cfg(test)]
mod part_tests {
    use super::{PARTS, card_part_runs};

    /// A mask of nothing, or of everything, asks for the whole range; the
    /// runs of a mask hold every flagged part and no unflagged one.
    #[test]
    fn part_runs_cover_the_flagged_parts_and_no_more() {
        let piece = 64 << 10;
        assert_eq!(card_part_runs(0, 0, 0, piece), vec![(0, piece)]);
        assert_eq!(card_part_runs(0, (1 << PARTS) - 1, 0, piece), vec![(0, piece)]);
        // Parts 0, 3, 4, 5 and 15: three runs.
        let mask = (1 << 0) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 15);
        assert_eq!(
            card_part_runs(0, mask, 0, piece),
            vec![(0, 4096), (3 * 4096, 6 * 4096), (15 * 4096, piece)]
        );
        // Cut to a range inside the piece: the ends move, the middle stands.
        assert_eq!(
            card_part_runs(0, mask, 5000, 15 * 4096 + 100),
            vec![(3 * 4096, 6 * 4096), (15 * 4096, 15 * 4096 + 100)]
        );
        // A base below the range (a piece that does not start on 4 KiB).
        let base = 0x10000 - 16;
        assert_eq!(
            card_part_runs(base, 1 << 1, base, base + piece),
            vec![(base + 4096, base + 2 * 4096)]
        );
        // Flagged parts all outside the range: nothing to fetch.
        assert!(card_part_runs(0, 1 << 15, 0, 4096).is_empty());
        // One byte of a flagged part inside the range is enough.
        assert_eq!(card_part_runs(0, 1 << 15, 0, 15 * 4096 + 1), vec![(15 * 4096, 15 * 4096 + 1)]);
    }

    /// Every byte of a run was flagged, and the runs are in order and do
    /// not touch one another.
    #[test]
    fn part_runs_are_in_order_and_apart() {
        for mask in 1u32..(1 << PARTS) - 1 {
            let runs = card_part_runs(0, mask, 0, 64 << 10);
            let mut last = 0;
            for &(from, to) in &runs {
                assert!(from >= last, "{mask:#x}: {from} after {last}");
                assert!(from < to);
                assert!(from.is_multiple_of(4096) && to.is_multiple_of(4096));
                for part in from / 4096..to / 4096 {
                    assert_ne!(mask & (1 << part), 0, "{mask:#x} part {part}");
                }
                last = to;
            }
            let covered: u32 = runs.iter().map(|&(from, to)| ((to - from) / 4096) as u32).sum();
            assert_eq!(covered, mask.count_ones(), "{mask:#x}");
        }
    }
}

#[cfg(test)]
mod overlapping_host_buffers_tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::AtomicU32;
    use windows::core::Interface;

    #[repr(C)]
    struct FakeComVtbl {
        query_interface: unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct FakeResource {
        vtbl: *const FakeComVtbl,
        refs: AtomicU32,
    }

    unsafe extern "system" fn fake_qi(_: *mut c_void, _: *const c_void, out: *mut *mut c_void) -> i32 {
        if !out.is_null() {
            // SAFETY: caller supplied valid out pointer.
            unsafe { *out = std::ptr::null_mut() };
        }
        -2147467262i32 // E_NOINTERFACE
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        // SAFETY: `this` points to a live `FakeResource`.
        unsafe { (*this.cast::<FakeResource>()).refs.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        // SAFETY: `this` points to a live `FakeResource`.
        unsafe { (*this.cast::<FakeResource>()).refs.fetch_sub(1, Ordering::Relaxed) - 1 }
    }

    static FAKE_VTBL: FakeComVtbl = FakeComVtbl {
        query_interface: fake_qi,
        add_ref: fake_add_ref,
        release: fake_release,
    };

    struct OwnedFakeResource(Box<FakeResource>);

    impl OwnedFakeResource {
        fn new() -> Self {
            Self(Box::new(FakeResource {
                vtbl: &FAKE_VTBL,
                refs: AtomicU32::new(1),
            }))
        }

        fn resource(&self) -> ID3D12Resource {
            let ptr: *mut FakeResource = (&raw const *self.0).cast_mut();
            // SAFETY: `ptr` has a valid `IUnknown` vtable header; bump refcount for the new handle.
            unsafe {
                fake_add_ref(ptr.cast());
                ID3D12Resource::from_raw(ptr.cast())
            }
        }

        fn refs(&self) -> u32 {
            self.0.refs.load(Ordering::Relaxed)
        }
    }

    struct Cleanup {
        buffers: Vec<(usize, u64)>,
        loose: Vec<(u64, u64)>,
    }

    impl Drop for Cleanup {
        fn drop(&mut self) {
            for &(res, start) in &self.buffers {
                unregister(res, start);
            }
            if !self.loose.is_empty() {
                let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
                for key in &self.loose {
                    map.remove(key);
                }
            }
        }
    }

    #[test]
    fn overlapping_host_buffers_handles_empty_dedup_loose_and_overflow() {
        let base = 0x7d00_0000_0000u64;
        let mut cleanup = Cleanup {
            buffers: Vec::new(),
            loose: Vec::new(),
        };
        let mut out: [Option<ID3D12Resource>; 8] = [const { None }; 8];

        // Empty or inverted ranges and unregistered memory return Some(0).
        assert_eq!(overlapping_host_buffers(base, base, &mut out), Some(0));
        assert_eq!(overlapping_host_buffers(base + 64, base, &mut out), Some(0));
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), Some(0));

        // Registered buffer without a materialized Shadow yet still returns Some(0).
        register(0x9001, base, 0x2000);
        cleanup.buffers.push((0x9001, base));
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), Some(0));

        // Adjacent buffers outside [base, base + 0x2000) must not be returned.
        let adj_before = OwnedFakeResource::new();
        let adj_after = OwnedFakeResource::new();
        register(0x9002, base - 0x1000, 0x1000);
        cleanup.buffers.push((0x9002, base - 0x1000));
        buffers().get_mut(&(base - 0x1000, 0x9002)).unwrap().shadow = Some(Arc::new(Shadow::new(
            adj_before.resource(),
            std::ptr::null_mut(),
            0,
            base - 0x1000,
            0x1000,
        )));
        register(0x9003, base + 0x2000, 0x1000);
        cleanup.buffers.push((0x9003, base + 0x2000));
        buffers().get_mut(&(base + 0x2000, 0x9003)).unwrap().shadow = Some(Arc::new(Shadow::new(
            adj_after.resource(),
            std::ptr::null_mut(),
            0,
            base + 0x2000,
            0x1000,
        )));
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), Some(0));

        // Attach a Shadow to [base, base + 0x2000) and a second registration sharing the SAME ID3D12Resource.
        let r0 = OwnedFakeResource::new();
        buffers().get_mut(&(base, 0x9001)).unwrap().shadow = Some(Arc::new(Shadow::new(
            r0.resource(),
            std::ptr::null_mut(),
            0,
            base,
            0x2000,
        )));
        register(0x9004, base + 0x400, 0x800);
        cleanup.buffers.push((0x9004, base + 0x400));
        buffers().get_mut(&(base + 0x400, 0x9004)).unwrap().shadow = Some(Arc::new(Shadow::new(
            r0.resource(),
            std::ptr::null_mut(),
            0,
            base + 0x400,
            0x800,
        )));
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), Some(1));
        assert_eq!(out[0].as_ref().unwrap().as_raw(), r0.resource().as_raw());
        assert!(out[1..].iter().all(Option::is_none));

        // Add a LOOSE window overlapping the tail and 6 more distinct buffers -> Some(8).
        let loose_res = OwnedFakeResource::new();
        let loose_key = (base + 0x1800, 0x10_0000);
        LOOSE.write().unwrap_or_else(|e| e.into_inner()).insert(
            loose_key,
            Arc::new(Shadow::new(
                loose_res.resource(),
                std::ptr::null_mut(),
                0,
                loose_key.0,
                loose_key.1,
            )),
        );
        cleanup.loose.push(loose_key);

        let mut extras = Vec::new();
        for i in 0..6usize {
            let f = OwnedFakeResource::new();
            let res_id = 0x9100 + i;
            let s = base + (i as u64) * 0x100;
            register(res_id, s, 0x200);
            cleanup.buffers.push((res_id, s));
            buffers().get_mut(&(s, res_id)).unwrap().shadow = Some(Arc::new(Shadow::new(
                f.resource(),
                std::ptr::null_mut(),
                0,
                s,
                0x200,
            )));
            extras.push(f);
        }
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), Some(8));

        // Adding a 9th distinct overlapping buffer overflows the 8-entry stack cap -> None and clears `out`.
        let ninth = OwnedFakeResource::new();
        register(0x9200, base - 0x400, 0x800);
        cleanup.buffers.push((0x9200, base - 0x400));
        buffers().get_mut(&(base - 0x400, 0x9200)).unwrap().shadow = Some(Arc::new(Shadow::new(
            ninth.resource(),
            std::ptr::null_mut(),
            0,
            base - 0x400,
            0x800,
        )));
        assert_eq!(overlapping_host_buffers(base, base + 0x2000, &mut out), None);
        assert!(out.iter().all(Option::is_none));

        drop(cleanup);
        assert_eq!(r0.refs(), 1);
        assert_eq!(loose_res.refs(), 1);
        assert_eq!(ninth.refs(), 1);
        for f in &extras {
            assert_eq!(f.refs(), 1);
        }
    }
}
