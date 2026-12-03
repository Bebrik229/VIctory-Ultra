//! Background pre-resident scratch chunk and 64 KiB UAV allocator (`VICTORY_RESIDENT_AHEAD`,
//! on by default unless `"0"`; ported from `trustno1-coder/darner` `reserve.rs`,
//! GPL-3.0-or-later).
//!
//! When a `victory-list-*` thread misses in `SPARE` / `SHARED_SPARE` / `UAV_SPARE`,
//! creating a fresh resource synchronously waits on WDDM `MakeResident` and `mapped`
//! (up to 100–580 ms under 32 GiB RAM / 12 GiB VRAM pressure). Keeping a small rolling
//! reserve sized to the busiest 1-second window of the last 8 seconds moves those WDDM
//! residency waits onto a `BelowNormal` background worker (`victory-resident-ahead`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use super::*;

const WINDOWS: usize = 8;
const WINDOW: Duration = Duration::from_secs(1);
const IDLE: Duration = Duration::from_millis(50);
const RETRY: Duration = Duration::from_millis(250);
const SAY_EVERY: Duration = Duration::from_secs(15);

const SHARED_FIRST: u64 = 256 << 10;
const SHARED_CHUNK: u64 = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Scratch,
    Shared,
    Card,
}

const LANES: [(Kind, u64, u64); 5] = [
    (Kind::Scratch, SCRATCH_FIRST, 4 << 20),
    (Kind::Scratch, SCRATCH_CHUNK, 32 << 20),
    (Kind::Shared, SHARED_FIRST, 4 << 20),
    (Kind::Shared, SHARED_CHUNK, 16 << 20),
    (Kind::Card, uav_pool::CARD_BUDGET_BYTES, 4 << 20),
];

pub(super) struct Lane<T> {
    size: u64,
    most: usize,
    ready: Vec<T>,
    asked: u32,
    windows: [u32; WINDOWS],
    at: usize,
}

impl<T> Lane<T> {
    pub(super) const fn new(size: u64, most_bytes: u64) -> Self {
        Lane {
            size,
            most: (most_bytes / size) as usize,
            ready: Vec::new(),
            asked: 0,
            windows: [0; WINDOWS],
            at: 0,
        }
    }

    pub(super) fn take(&mut self) -> Option<T> {
        self.asked = self.asked.saturating_add(1);
        self.ready.pop()
    }

    pub(super) fn tick(&mut self) {
        self.windows[self.at] = self.asked;
        self.at = (self.at + 1) % WINDOWS;
        self.asked = 0;
    }

    pub(super) fn target(&self) -> usize {
        let busiest = self.windows.iter().copied().max().unwrap_or(0).max(self.asked);
        (busiest as usize).min(self.most)
    }

    pub(super) fn short(&self) -> usize {
        self.target().saturating_sub(self.ready.len())
    }

    pub(super) fn give(&mut self, thing: T) -> Option<T> {
        if self.ready.len() >= self.target() {
            return Some(thing);
        }
        self.ready.push(thing);
        None
    }

    pub(super) fn over(&mut self) -> Vec<T> {
        let past = self.ready.len().saturating_sub(self.target());
        self.ready.drain(..past).collect()
    }

    pub(super) fn all(&mut self) -> Vec<T> {
        std::mem::take(&mut self.ready)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.ready.len() as u64 * self.size
    }
}

fn on() -> bool {
    if cfg!(test) {
        return false;
    }
    if let Some(on) = crate::ab::pick("VICTORY_RESIDENT_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENT_AHEAD").is_none_or(|v| v != "0"))
}

static CHUNKS: Mutex<[Lane<Chunk>; 4]> = Mutex::new([
    Lane::new(LANES[0].1, LANES[0].2),
    Lane::new(LANES[1].1, LANES[1].2),
    Lane::new(LANES[2].1, LANES[2].2),
    Lane::new(LANES[3].1, LANES[3].2),
]);

static CARDS: Mutex<Lane<ID3D12Resource>> = Mutex::new(Lane::new(LANES[4].1, LANES[4].2));
static FILLER: OnceLock<Thread> = OnceLock::new();

static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
mod at {
    pub(super) const TAKEN: usize = 0;
    pub(super) const OWN: usize = 1;
    pub(super) const OWN_US: usize = 2;
    pub(super) const OWN_LONGEST: usize = 3;
    pub(super) const MADE: usize = 4;
    pub(super) const MADE_US: usize = 5;
    pub(super) const MADE_LONGEST: usize = 6;
    pub(super) const LET_GO: usize = 7;
    pub(super) const RESIDENT: usize = 8;
    pub(super) const RESIDENT_US: usize = 9;
    pub(super) const MAPPED: usize = 10;
    pub(super) const MAPPED_US: usize = 11;
}

thread_local! {
    static FILLING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn own_wait(mapped: bool, started: Instant) -> bool {
    if !FILLING.get() {
        return false;
    }
    let us = started.elapsed().as_micros() as u64;
    let (n, t) = if mapped {
        (at::MAPPED, at::MAPPED_US)
    } else {
        (at::RESIDENT, at::RESIDENT_US)
    };
    COUNTS[n].fetch_add(1, Ordering::Relaxed);
    COUNTS[t].fetch_add(us, Ordering::Relaxed);
    true
}

pub(super) fn upload_chunk_lane(size: u64) -> Option<usize> {
    if !on() {
        return None;
    }
    LANES.iter().position(|&(k, s, _)| k == Kind::Scratch && s == size)
}

pub(super) fn shared_chunk_lane(size: u64) -> Option<usize> {
    if !on() {
        return None;
    }
    LANES.iter().position(|&(k, s, _)| k == Kind::Shared && s == size)
}

pub(super) fn take_chunk(lane: usize) -> Option<Chunk> {
    let taken = CHUNKS.lock().unwrap_or_else(|e| e.into_inner())[lane].take();
    asked(taken.is_some());
    taken
}

pub(super) fn card_lane(size: u64) -> bool {
    on() && size == LANES[4].1
}

pub(super) fn take_card() -> Option<ID3D12Resource> {
    let taken = CARDS.lock().unwrap_or_else(|e| e.into_inner()).take();
    asked(taken.is_some());
    taken
}

fn asked(taken: bool) {
    if taken {
        COUNTS[at::TAKEN].fetch_add(1, Ordering::Relaxed);
    }
    start();
    if let Some(filler) = FILLER.get() {
        filler.unpark();
    }
}

pub(super) fn made_by_list(started: Instant) {
    let us = started.elapsed().as_micros() as u64;
    COUNTS[at::OWN].fetch_add(1, Ordering::Relaxed);
    COUNTS[at::OWN_US].fetch_add(us, Ordering::Relaxed);
    COUNTS[at::OWN_LONGEST].fetch_max(us, Ordering::Relaxed);
}

pub(super) fn let_go_chunks() -> u64 {
    let gone: Vec<Chunk> = {
        let mut lanes = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        lanes.iter_mut().flat_map(Lane::all).collect()
    };
    if gone.is_empty() {
        return 0;
    }
    let bytes: u64 = gone
        .iter()
        .map(|chunk| unsafe { chunk.buffer.GetDesc() }.Width)
        .sum();
    COUNTS[at::LET_GO].fetch_add(gone.len() as u64, Ordering::Relaxed);
    crate::reaper::dispose(gone);
    bytes
}

fn start() {
    if cfg!(test) {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        match std::thread::Builder::new()
            .name("victory-resident-ahead".into())
            .spawn(fill)
        {
            Ok(handle) => {
                let _ = FILLER.set(handle.thread().clone());
            }
            Err(_) => tracing::warn!("failed to spawn victory-resident-ahead"),
        }
    });
}

fn fill() {
    crate::cores::keep_many_on_fast_cores("victory-resident-ahead");
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: sets only this worker thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    FILLING.set(true);
    let Some(host) = host() else { return };
    let mut window = Instant::now();
    let mut said = Instant::now();
    let mut said_counts = [0u64; 12];
    let mut retry = [None::<Instant>; LANES.len()];
    loop {
        if window.elapsed() >= WINDOW {
            window = Instant::now();
            tick();
        }
        if !step(host, &mut retry) {
            std::thread::park_timeout(IDLE);
        }
        if said.elapsed() >= SAY_EVERY {
            said = Instant::now();
            let counts = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
            if counts != said_counts {
                said_counts = counts;
                line(&counts);
            }
        }
    }
}

fn tick() {
    let chunks: Vec<Chunk> = {
        let mut lanes = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        lanes
            .iter_mut()
            .flat_map(|lane| {
                lane.tick();
                lane.over()
            })
            .collect()
    };
    let cards = {
        let mut lane = CARDS.lock().unwrap_or_else(|e| e.into_inner());
        lane.tick();
        lane.over()
    };
    let count = (chunks.len() + cards.len()) as u64;
    if count > 0 {
        COUNTS[at::LET_GO].fetch_add(count, Ordering::Relaxed);
    }
    if !chunks.is_empty() {
        crate::reaper::dispose(chunks);
    }
    if !cards.is_empty() {
        crate::reaper::dispose(cards);
    }
}

fn step(host: &Host, retry: &mut [Option<Instant>; LANES.len()]) -> bool {
    let critical = crate::residency::critical_commit();
    if critical {
        let_go_chunks();
    }
    let mut made_any = false;
    for (i, &(kind, size, _)) in LANES.iter().enumerate() {
        if kind != Kind::Card && critical {
            continue;
        }
        let short = match kind {
            Kind::Card => CARDS.lock().unwrap_or_else(|e| e.into_inner()).short(),
            Kind::Scratch | Kind::Shared => CHUNKS.lock().unwrap_or_else(|e| e.into_inner())[i].short(),
        };
        if short == 0 || retry[i].is_some_and(|at| Instant::now() < at) {
            continue;
        }
        let started = Instant::now();
        let kept = match kind {
            Kind::Card => host.uav_buffer(size).map(|card| {
                name(&card, || "a card buffer made ahead".into());
                let back = CARDS.lock().unwrap_or_else(|e| e.into_inner()).give(card);
                if let Some(extra) = back {
                    crate::reaper::dispose(extra);
                    false
                } else {
                    true
                }
            }),
            Kind::Scratch => new_upload_chunk(host, size).map(|chunk| {
                let back = CHUNKS.lock().unwrap_or_else(|e| e.into_inner())[i].give(chunk);
                if let Some(extra) = back {
                    crate::reaper::dispose(extra);
                    false
                } else {
                    true
                }
            }),
            Kind::Shared => card_steps::new_shared_chunk(host, size).map(|chunk| {
                let back = CHUNKS.lock().unwrap_or_else(|e| e.into_inner())[i].give(chunk);
                if let Some(extra) = back {
                    crate::reaper::dispose(extra);
                    false
                } else {
                    true
                }
            }),
        };
        retry[i] = kept.is_none().then(|| Instant::now() + RETRY);
        let Some(kept) = kept else { continue };
        let us = started.elapsed().as_micros() as u64;
        COUNTS[at::MADE].fetch_add(1, Ordering::Relaxed);
        COUNTS[at::MADE_US].fetch_add(us, Ordering::Relaxed);
        COUNTS[at::MADE_LONGEST].fetch_max(us, Ordering::Relaxed);
        if !kept {
            COUNTS[at::LET_GO].fetch_add(1, Ordering::Relaxed);
        }
        made_any = true;
    }
    made_any
}

fn line(counts: &[u64; 12]) {
    let ms = |i: usize| counts[i] as f64 / 1000.0;
    let (chunks, chunk_bytes) = {
        let lanes = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        (
            lanes.iter().map(|l| l.ready.len()).sum::<usize>(),
            lanes.iter().map(Lane::bytes).sum::<u64>(),
        )
    };
    let cards = CARDS.lock().unwrap_or_else(|e| e.into_inner()).ready.len();
    tracing::info!(
        "resident ahead (VICTORY_RESIDENT_AHEAD=1): {} taken, {} list-made ({:.1} ms, max {:.1} ms); worker-made {} ({:.1} ms, max {:.1} ms; resident {}x {:.1} ms, mapped {}x {:.1} ms), {} let go; ready {chunks} chunks ({} MB), {cards} uavs",
        counts[at::TAKEN],
        counts[at::OWN],
        ms(at::OWN_US),
        ms(at::OWN_LONGEST),
        counts[at::MADE],
        ms(at::MADE_US),
        ms(at::MADE_LONGEST),
        counts[at::RESIDENT],
        ms(at::RESIDENT_US),
        counts[at::MAPPED],
        ms(at::MAPPED_US),
        counts[at::LET_GO],
        chunk_bytes >> 20,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_keeps_what_the_busiest_recent_window_asked() {
        let mut lane: Lane<u32> = Lane::new(4 << 20, 32 << 20);
        assert_eq!((lane.target(), lane.short()), (0, 0));
        assert_eq!(lane.give(1), Some(1));
        for _ in 0..3 {
            assert_eq!(lane.take(), None);
        }
        assert_eq!((lane.target(), lane.short()), (3, 3));
        lane.tick();
        assert_eq!(lane.target(), 3);
        for id in 10..13 {
            assert_eq!(lane.give(id), None);
        }
        assert_eq!((lane.short(), lane.bytes()), (0, 12 << 20));
        assert_eq!(lane.give(13), Some(13));
        assert_eq!(lane.take(), Some(12));
        assert_eq!(lane.short(), 1);
    }

    #[test]
    fn a_lane_lets_go_past_its_target_once_asking_falls() {
        let mut lane: Lane<u32> = Lane::new(64 << 10, 4 << 20);
        for _ in 0..5 {
            lane.take();
        }
        lane.tick();
        for id in 0..5 {
            assert_eq!(lane.give(id), None);
        }
        for k in 0..WINDOWS - 1 {
            assert_eq!(lane.take(), Some(if k == 0 { 4 } else { 9 }));
            lane.tick();
            assert_eq!(lane.target(), 5);
            assert!(lane.over().is_empty());
            assert_eq!(lane.give(9), None);
        }
        assert_eq!(lane.take(), Some(9));
        lane.tick();
        assert_eq!(lane.target(), 1);
        assert_eq!(lane.over(), vec![0, 1, 2]);
        assert_eq!(lane.ready, vec![3]);
        for _ in 0..WINDOWS {
            lane.tick();
        }
        assert_eq!(lane.target(), 0);
        assert_eq!(lane.over(), vec![3]);
    }

    #[test]
    fn the_lanes_are_the_sizes_lists_ask_for() {
        let sizes: Vec<(Kind, u64)> = LANES.iter().map(|&(k, s, _)| (k, s)).collect();
        assert_eq!(
            sizes,
            vec![
                (Kind::Scratch, 256 << 10),
                (Kind::Scratch, 4 << 20),
                (Kind::Shared, 256 << 10),
                (Kind::Shared, 2 << 20),
                (Kind::Card, 64 << 10),
            ]
        );
        assert_eq!(uav_pool::uav_bucket_size(uav_pool::CARD_BUDGET_BYTES), LANES[4].1);
        assert!(LANES.iter().map(|&(_, _, b)| b).sum::<u64>() <= 64 << 20);
    }

    #[test]
    fn only_the_filling_threads_waits_are_counted_here() {
        let before = COUNTS[at::RESIDENT].load(Ordering::Relaxed);
        assert!(!own_wait(false, Instant::now()));
        let counted = std::thread::spawn(|| {
            FILLING.set(true);
            own_wait(false, Instant::now()) && own_wait(true, Instant::now())
        })
        .join()
        .unwrap();
        assert!(counted);
        assert!(COUNTS[at::RESIDENT].load(Ordering::Relaxed) > before);
    }
}
