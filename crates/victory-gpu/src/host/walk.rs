//! Single-walk submission refresh gathering (`VICTORY_ONE_WALK`), stamp-backed
//! refresh skip tests (`VICTORY_REFRESH_STAMPS`), and 4 KiB per-part GPU
//! compare flag helpers (`VICTORY_FETCH_PARTS`).
//!
//! provenance: Biskwit/VIctory-reloaded 021726292 & 9d4a6d25c, Biskwit, GPL-3.0-or-later
//! provenance: Corgansm/victory-corgi 99fab93e2, Biskwit, GPL-3.0-or-later

use std::sync::Arc;

use super::*;

/// Whether a submission's steps are walked once for what it asks about and
/// what it refreshes in front of them, and its copies' stamps looked at once
/// a copy (`VICTORY_ONE_WALK`, on by default unless `0`).
pub(super) fn one_walk() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ONE_WALK") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ONE_WALK").is_none_or(|v| v != "0"))
}

/// What a submission's steps refresh, per copy, gathered in one walk over
/// them ([`Batch::gather`]).
pub(super) struct Walked {
    /// Where each copy (by address) is in `copies`.
    index: ByCopy<usize>,
    copies: Vec<Walk>,
    /// Textures to bring up to date in front of the steps ([`wide_textures`]).
    due: Vec<Arc<crate::texture::Staging>>,
    ask_guards: bool,
}

impl Default for Walked {
    fn default() -> Self {
        Self {
            index: ByCopy::default(),
            copies: Vec::new(),
            due: Vec::new(),
            ask_guards: crate::watch::ask_once_guards() != 0,
        }
    }
}

/// A copy as a submission's steps refresh it.
struct Walk {
    shadow: Arc<crate::shadow::Shadow>,
    /// The span of all its refreshes, if the submission's asking asks about
    /// it ([`crate::shadow::Shadow::asked_ahead`]); empty for none yet.
    asked: Option<(usize, usize)>,
    /// Guarded-view span when `ask_once_guards() != 0`.
    guarded: Option<(usize, usize)>,
    /// The span of all its refreshes across every part (for `stale_under_flights`).
    all: (usize, usize),
    /// What is refreshed in front of the steps, as [`front_spans`] has it:
    /// its refreshes up to its first write by shaders in each part.
    front: (usize, usize),
    /// Ranges declared written by shaders in `Step::GpuWrite` (deduped lazily).
    gpu_writes: Vec<(usize, usize)>,
    /// The part that last gave it to shaders (0: none).
    given: u32,
}

impl Walked {
    /// Where `shadow` is in `copies`, put there if it was not.
    fn place(&mut self, shadow: &Arc<crate::shadow::Shadow>) -> usize {
        let copies = &mut self.copies;
        let ask_guards = self.ask_guards;
        *self
            .index
            .entry(Arc::as_ptr(shadow) as usize)
            .or_insert_with(|| {
                copies.push(Walk {
                    shadow: shadow.clone(),
                    asked: shadow.asked_ahead().then_some((usize::MAX, 0)),
                    guarded: (ask_guards && shadow.is_guarded()).then_some((usize::MAX, 0)),
                    all: (usize::MAX, 0),
                    front: (usize::MAX, 0),
                    gpu_writes: Vec::new(),
                    given: 0,
                });
                copies.len() - 1
            })
    }

    /// A refresh of `[from, to)` of the copy at `i`, in part `part`: as the
    /// asking takes it, and as [`front_spans`] takes it.
    fn refreshed(&mut self, i: usize, from: usize, to: usize, part: u32) {
        let c = &mut self.copies[i];
        c.all = (c.all.0.min(from), c.all.1.max(to));
        if let Some(asked) = &mut c.asked {
            *asked = (asked.0.min(from), asked.1.max(to));
        }
        if let Some(guarded) = &mut c.guarded {
            *guarded = (guarded.0.min(from), guarded.1.max(to));
        }
        if c.given != part {
            c.front = (c.front.0.min(from), c.front.1.max(to));
        }
    }

    /// Per-copy refresh spans for copies with flights' shader writes pending
    /// (same semantics as scanning all `Step::Refresh` in `stale_under_flights`).
    pub(super) fn stale_spans(&self) -> Vec<(Arc<crate::shadow::Shadow>, usize, usize)> {
        self.copies
            .iter()
            .filter(|c| c.all.0 < c.all.1 && c.shadow.writes_pending())
            .map(|c| (c.shadow.clone(), c.all.0, c.all.1))
            .collect()
    }

    /// Per-copy shader write ranges declared across `runs`, deduplicated per copy.
    pub(super) fn declared_writes(&self) -> Vec<Declared> {
        let mut back: Vec<Declared> = Vec::new();
        for c in &self.copies {
            if c.gpu_writes.is_empty() {
                continue;
            }
            let mut ranges = c.gpu_writes.clone();
            if ranges.len() > 1 {
                ranges.sort_unstable();
                ranges.dedup();
            }
            back.push((c.shadow.clone(), ranges));
        }
        back
    }

    /// The write-watched and guarded ranges the submission's asking asks about.
    pub(super) fn ask_ranges(&self) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let asked = self
            .copies
            .iter()
            .filter_map(|c| c.asked.filter(|a| a.0 < a.1))
            .collect();
        let guarded = if self.ask_guards {
            self.copies
                .iter()
                .filter_map(|c| c.guarded.filter(|g| g.0 < g.1))
                .collect()
        } else {
            Vec::new()
        };
        (asked, guarded)
    }

    /// The write-watched ranges the submission's asking asks about, a copy each.
    #[cfg(test)]
    pub(super) fn asked(&self) -> Vec<(usize, usize)> {
        self.copies
            .iter()
            .filter_map(|c| c.asked.filter(|a| a.0 < a.1))
            .collect()
    }

    /// Returns `Some((a, b))` if `[from, to)` of the copy at `key` lies in what
    /// is done in front of the steps.
    #[inline]
    pub(super) fn front_of(&self, key: usize, from: usize, to: usize) -> Option<(usize, usize)> {
        let &i = self.index.get(&key)?;
        let (a, b) = self.copies[i].front;
        (a <= from && to <= b).then_some((a, b))
    }

    /// Whether `[from, to)` of the copy at `key` lies in what is done in
    /// front of the steps.
    #[cfg(test)]
    pub(super) fn holds(&self, key: usize, from: usize, to: usize) -> bool {
        self.front_of(key, from, to).is_some()
    }

    /// Clears `front` spans overlapping `meets` (for `VICTORY_NARROW_WRITES=1`),
    /// returning how many non-empty front spans remain.
    pub(super) fn clear_hitting(&mut self, mut meets: impl FnMut(usize, usize) -> bool) -> u64 {
        let mut kept = 0u64;
        for c in &mut self.copies {
            if c.front.0 < c.front.1 {
                if meets(c.front.0, c.front.1) {
                    c.front = (usize::MAX, 0);
                } else {
                    kept += 1;
                }
            }
        }
        kept
    }
}

impl Batch {
    /// The one walk over the steps of `runs` ([`one_walk`]), a new part of
    /// the submission beginning at each of `parts`, made before the
    /// submission's asking: per copy, the span its refreshes ask about and
    /// what is refreshed in front of the steps; and the textures due.
    pub(super) fn gather(&mut self, runs: &[&HostList], parts: &[usize]) -> Walked {
        let mut walked = Walked::default();
        let mut part = 1;
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            // The copy of the refresh before (most come several times on end).
            let mut last = usize::MAX;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let i = match walked.copies.get(last) {
                            Some(c) if Arc::ptr_eq(&c.shadow, shadow) => last,
                            _ => walked.place(shadow),
                        };
                        last = i;
                        walked.refreshed(i, *at, *at + *len, part);
                    }
                    Step::GpuWrite(shadow, at, len) => {
                        let i = walked.place(shadow);
                        let c = &mut walked.copies[i];
                        c.given = part;
                        let r = (*at, *at + *len);
                        if c.gpu_writes.last().copied() != Some(r) {
                            c.gpu_writes.push(r);
                        }
                    }
                    Step::Texture(staging) if wide_textures() => {
                        if self.texture_due(staging) {
                            walked.due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        walked
    }

    /// [`Batch::refresh_front`] from the one walk ([`Batch::gather`]): each
    /// copy's stamp is looked at once, for all it refreshes in front, and
    /// what the steps would refresh of it there is known done.
    pub(super) fn refresh_walked(&mut self, mut walked: Walked) {
        let fresh = crate::watch::stamps_on().then(crate::watch::standing);
        let due = std::mem::take(&mut walked.due);
        let mut spans = Vec::with_capacity(walked.copies.len());
        for c in &walked.copies {
            let (from, to) = c.front;
            if from >= to {
                continue;
            }
            if let Some(standing) = &fresh
                && c.shadow.fresh(from, to - from, standing)
            {
                continue;
            }
            spans.push((c.shadow.clone(), from, to));
        }
        self.front = true;
        self.fresh = fresh;
        self.walked = Some(walked);
        self.refresh_spans(spans, due, None);
    }
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy, whether it is wanted, and its 4 KiB part
/// bitmask (`0` when whole). Returns sorted unique `(copy, piece, part_mask)`.
pub(super) fn flagged_pieces(
    flags: impl IntoIterator<Item = (usize, u32, bool, u32)>,
) -> Vec<(usize, u32, u32)> {
    let mut pieces: Vec<(usize, u32, u32)> = flags
        .into_iter()
        .filter(|f| f.2)
        .map(|f| (f.0, f.1, f.3))
        .collect();
    pieces.sort_unstable();
    // The same piece under two ranges: the parts flagged under either of
    // them, and nothing known of the parts if either knew nothing (a mask
    // of 0, which asks for the piece whole).
    pieces.dedup_by(|b, a| {
        if (a.0, a.1) != (b.0, b.1) {
            return false;
        }
        a.2 = if a.2 == 0 || b.2 == 0 { 0 } else { a.2 | b.2 };
        true
    });
    pieces
}

/// The 4 KiB parts the compare flagged of piece `at` of its results
/// (`marks`), or 0 where nothing is known of them.
pub(super) fn flagged_parts(marks: Option<&[u32]>, compared: bool, at: u32) -> u32 {
    if !compared {
        return 0;
    }
    marks
        .and_then(|marks| marks.get(at as usize))
        .copied()
        .unwrap_or(0)
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
pub(super) fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
pub(super) const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
pub(super) struct ListFront {
    copies: Vec<(usize, usize, usize, bool)>,
    shadows: Vec<(usize, Arc<crate::shadow::Shadow>)>,
    pub(super) textures: Vec<Arc<crate::texture::Staging>>,
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
pub(super) fn list_front(
    steps: &[Step],
    textures: bool,
    fresh: Option<&crate::watch::Standing>,
) -> ListFront {
    let mut shadows: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            if let Some(standing) = fresh
                && shadow.fresh(*from, *len, standing)
            {
                return None;
            }
            let key = Arc::as_ptr(shadow) as usize;
            if refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(Arc::as_ptr(shadow) as usize)),
        Step::Texture(staging) if textures => {
            staged.push(staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront { copies, shadows, textures: staged }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
fn join_keys<'a>(
    lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>,
    parts: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            if given[i] != part && from < to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys`] of the lists' parts, with their copies.
pub(super) fn join_fronts(
    fronts: &[ListFront],
    parts: &[usize],
) -> Vec<(Arc<crate::shadow::Shadow>, usize, usize)> {
    let mut shadows: ByCopy<Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in &front.shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts)
        .into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}

/// What a step is to the copies' refreshes, for [`written_spans`].
#[allow(dead_code)]
pub(super) enum Touch {
    Refresh(usize, usize, usize),
    Write(usize),
    Title,
    Nothing,
    Part,
}

// provenance: DoubleGhosty/cool_fox b2c0275a7, fabian-wolf09, GPL-3.0-or-later
thread_local! {
    pub(super) static KEPT_TOUCHES: std::cell::Cell<Vec<Touch>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
pub(super) fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans
        .into_iter()
        .filter(|(_, s)| s.2)
        .map(|(copy, (from, to, _))| (copy, from, to))
        .collect()
}

#[cfg(test)]
mod front_tests {
    use super::{Touch, fold_touches, front_spans, join_keys, split, written_spans};

    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::shadow::Shadow;

    /// The one walk ([`Walked`]) takes from the same steps what
    /// `front_spans` takes, a copy each, and for the asking the span of all
    /// of a copy's refreshes.
    #[test]
    fn one_walk_takes_what_front_spans_and_the_asking_take() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let steps = || {
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
        };
        let copies: Vec<_> = (0..5)
            .map(|k| Shadow::unbacked(0x1000_0000 * (k + 1), std::ptr::null_mut(), 0x1000, false))
            .collect();
        let mut walked = Walked::default();
        let mut part = 1;
        for step in steps() {
            match step {
                Refresh(k, from, to) => {
                    let i = walked.place(&copies[k]);
                    walked.refreshed(i, from, to, part);
                }
                Write(k) => {
                    let i = walked.place(&copies[k]);
                    walked.copies[i].given = part;
                }
                Part => part += 1,
                Title | Nothing => {}
            }
        }
        let key = |k: usize| Arc::as_ptr(&copies[k]) as usize;
        let mut front: Vec<_> = walked
            .copies
            .iter()
            .filter(|c| c.front.0 < c.front.1)
            .map(|c| {
                (
                    (1..5)
                        .find(|&k| Arc::ptr_eq(&c.shadow, &copies[k]))
                        .unwrap(),
                    c.front.0,
                    c.front.1,
                )
            })
            .collect();
        front.sort_unstable();
        assert_eq!(front, front_spans(steps().into_iter()));
        let mut asked = walked.asked();
        asked.sort_unstable();
        assert_eq!(asked, [(0, 5), (0, 9), (0, 100), (1, 2)]);
        assert!(
            walked.holds(key(1), 12, 40)
                && !walked.holds(key(1), 0, 100)
                && !walked.holds(key(3), 1, 2)
        );
    }

    /// One piece flagged under two ranges is fetched for the parts flagged
    /// under either; a range that knew nothing of its parts takes it whole.
    #[test]
    fn the_parts_of_a_piece_flagged_twice_are_joined() {
        let a = 0x1000usize;
        let flags = [
            (a, 3, true, 0b0001),
            (a, 3, true, 0b0100),
            (a, 7, true, 0b0010),
            (a, 7, true, 0),
        ];
        let fetch = flagged_pieces(flags);
        assert_eq!(fetch, vec![(a, 3, 0b0101), (a, 7, 0)]);
    }

    /// What a piece's parts are taken to be: nothing without a compare,
    /// nothing without marks, and the mask where there is one.
    #[test]
    fn parts_are_known_only_from_a_compare_that_marked_them() {
        let marks = [0b0010u32, 0b1000];
        assert_eq!(flagged_parts(Some(&marks), true, 1), 0b1000);
        assert_eq!(flagged_parts(Some(&marks), false, 1), 0);
        assert_eq!(flagged_parts(None, true, 1), 0);
        assert_eq!(flagged_parts(Some(&marks), true, 9), 0);
    }

    /// Randomized refresh verification with `VICTORY_REFRESH_STAMPS` forced on.
    #[test]
    fn refreshed_ranges_hold_title_memory_with_stamps() {
        crate::watch::STAMPS_FORCED.store(true, Ordering::Relaxed);
        super::refresh_tests::refreshed_ranges(0x0F1E_2D3C_4B5A_6978);
    }

    /// Stamps (`VICTORY_REFRESH_STAMPS`): once a look found nothing new in a
    /// copy, its refreshes are left out with nothing asked; what the title
    /// writes, what is landed, a title copy of ours, each ends that until
    /// the copy took it; and a refresh left out keeps what shaders wrote.
    #[test]
    fn refreshes_left_out_by_stamps_hold_title_memory() {
        use super::refresh_tests::{PAGE, memory, submission, title};
        use crate::watch::SUBMITTING as ONE;

        crate::watch::STAMPS_FORCED.store(true, Ordering::Relaxed);
        for view in [false, true] {
            const LEN: usize = 4 * PAGE;
            let region = title(LEN, view);
            // SAFETY (all blocks): the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, LEN) };
            let data = memory(LEN);
            let copy = Shadow::unbacked(region as u64, data, LEN as u64, false);
            let whole = [(copy.clone(), region, LEN)];
            let same = |from: usize, to: usize| unsafe {
                std::slice::from_raw_parts((region + from) as *const u8, to - from)
                    == std::slice::from_raw_parts(data.add(from), to - from)
            };
            let fresh = || {
                (0..100).any(|_| {
                    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                    crate::watch::ask_once(&[(region, region + LEN)]);
                    let fresh = copy.fresh(region, LEN, &crate::watch::standing());
                    crate::watch::ask_once_end();
                    fresh
                })
            };
            let settle = || {
                for _ in 0..3 {
                    submission(&whole, 1);
                }
                assert!(same(0, LEN), "view {view}");
                assert!(fresh(), "view {view}: never stamped");
            };
            settle();
            // The title writes.
            unsafe { ((region + 2 * PAGE + 5) as *mut u8).write_volatile(9) };
            assert!(!fresh(), "view {view}: the title wrote");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the title wrote");
            settle();
            // What shaders wrote is landed.
            let was: Vec<u8> = (0..16)
                .map(|i| unsafe { ((region + PAGE + 64 + i) as *const u8).read() })
                .collect();
            Shadow::put(region + PAGE + 64, &was, &[7; 16]);
            assert!(!fresh(), "view {view}: landed");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the landing");
            settle();
            // A title copy of ours while the submission's asking stands.
            let mut told = false;
            let watched = title(PAGE, false);
            for round in 0..100 {
                if round > 0 {
                    settle();
                }
                let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::ask_once(&[(region, region + LEN), (watched, watched + PAGE)]);
                unsafe {
                    std::ptr::write_bytes((region + 3 * PAGE + 10) as *mut u8, 5 + round as u8, 4);
                }
                crate::watch::wrote(region + 3 * PAGE + 10, 4);
                told = !copy.stamped(0, LEN);
                crate::watch::ask_once_end();
                if told {
                    break;
                }
            }
            assert!(told, "view {view}: our copy was not told");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after our copy");
            settle();
            // Shaders write a range of the copy: left out, the refresh keeps
            // their bytes, and the title's as they are beside them.
            copy.writing(region + PAGE, 64);
            unsafe { std::ptr::write_bytes(data.add(PAGE), 3, 64) };
            assert!(fresh(), "view {view}: nothing new for shader writes");
            submission(&whole, 1);
            assert!(
                unsafe { std::slice::from_raw_parts(data.add(PAGE), 64) }
                    .iter()
                    .all(|&b| b == 3)
            );
            assert!(
                same(0, PAGE) && same(PAGE + 64, LEN),
                "view {view}: beside shader writes"
            );
        }
    }
}
