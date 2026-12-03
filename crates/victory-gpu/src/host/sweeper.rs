//! Off-thread 1 Hz sweep and card-window rebalance (`VICTORY_SWEEP_OFF_THREAD`,
//! on by default unless `"0"`; ported from `trustno1-coder/darner` `sweeper.rs`,
//! GPL-3.0-or-later).
//!
//! Previously, `Host::submit` ran `sweep()` and `rebalance_card_windows()` inline
//! on `victory-submit` — and when `residency::pressured()` held (permanent on
//! 32 GiB RAM), forced a full `self.settle(..., WHY_SYNC)` GPU+relay pipeline
//! drain every 1.5 seconds! Moving the pass to a dedicated `BelowNormal` worker
//! (`victory-sweep`) with an atomic newest-wins mailbox and 5 ms cooperative
//! slicing eliminates periodic `WHY_SYNC` stalls and lock pauses on `victory-submit`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the periodic sweep and card rebalance run off `victory-submit`
/// (`VICTORY_SWEEP_OFF_THREAD`, default `1`; `0` restores inline).
pub(crate) fn on() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_SWEEP_OFF_THREAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_OFF_THREAD").is_none_or(|v| v != "0"))
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Due {
    pub(crate) whole: Option<u64>,
    pub(crate) census: bool,
}

pub(crate) struct Line {
    whole: AtomicU64,
    census: AtomicBool,
    worker: OnceLock<std::thread::Thread>,
    replaced: AtomicU64,
}

impl Line {
    pub(crate) const fn new() -> Self {
        Self {
            whole: AtomicU64::new(0),
            census: AtomicBool::new(false),
            worker: OnceLock::new(),
            replaced: AtomicU64::new(0),
        }
    }

    pub(crate) fn serve_here(&self) {
        let _ = self.worker.set(std::thread::current());
    }

    pub(crate) fn ask_whole(&self, now: u64) -> bool {
        let replaced = self.whole.swap(now.max(1), Ordering::AcqRel) != 0;
        if replaced {
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.wake();
        replaced
    }

    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    pub(crate) fn ask_census(&self) {
        self.census.store(true, Ordering::Release);
        self.wake();
    }

    fn wake(&self) {
        if let Some(worker) = self.worker.get() {
            worker.unpark();
        }
    }

    pub(crate) fn take(&self) -> Option<Due> {
        let whole = self.whole.swap(0, Ordering::AcqRel);
        let census = self.census.swap(false, Ordering::AcqRel);
        (whole != 0 || census).then_some(Due {
            whole: (whole != 0).then_some(whole),
            census,
        })
    }

    pub(crate) fn next(&self) -> Due {
        loop {
            if let Some(due) = self.take() {
                return due;
            }
            std::thread::park();
        }
    }
}

static LINE: Line = Line::new();

fn thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        let made = std::thread::Builder::new()
            .name("victory-sweep".into())
            .spawn(run)
            .is_ok();
        if made {
            tracing::info!("off-thread sweep worker started (VICTORY_SWEEP_OFF_THREAD=1)");
        } else {
            tracing::warn!("failed to spawn victory-sweep; keeping inline sweep");
        }
        made
    })
}

fn run() {
    crate::cores::keep_many_on_fast_cores("victory-sweep");
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: sets only this worker thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    HERE.set(true);
    LINE.serve_here();
    loop {
        let due = LINE.next();
        SLICES.with_borrow_mut(|s| *s = Slices::begin("sweep start"));
        if due.whole.is_some() {
            super::sweep_pass();
            slice("card window rebalance");
            crate::shadow::rebalance_card_windows();
        }
        let done = SLICES.with_borrow_mut(Slices::end);
        STATS.pass(&done);
        line();
    }
}

/// Signals a background sweep + card rebalance pass (`0.000 ms` wait on caller).
/// Returns `false` only if the worker thread could not be created.
pub(crate) fn ask(now: u64) -> bool {
    if !thread() {
        return false;
    }
    let started = Instant::now();
    LINE.ask_whole(now);
    submit_side(started.elapsed());
    true
}

thread_local! {
    static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SLICES: RefCell<Slices> = RefCell::new(Slices::begin(""));
}

pub(crate) fn here() -> bool {
    HERE.get()
}

pub(crate) const SLICE: Duration = Duration::from_millis(5);
const YIELD: Duration = Duration::from_millis(1);

#[derive(Debug)]
pub(crate) struct Slices {
    step: &'static str,
    step_work: Duration,
    mark: Instant,
    since_yield: Duration,
    work: Duration,
    longest_step: (Duration, &'static str),
    yields: u64,
}

impl Slices {
    pub(crate) fn begin(step: &'static str) -> Self {
        Self {
            step,
            step_work: Duration::ZERO,
            mark: Instant::now(),
            since_yield: Duration::ZERO,
            work: Duration::ZERO,
            longest_step: (Duration::ZERO, ""),
            yields: 0,
        }
    }

    fn run(&mut self) {
        let now = Instant::now();
        let ran = now - self.mark;
        self.step_work += ran;
        self.since_yield += ran;
        self.mark = now;
    }

    fn close_step(&mut self) {
        if self.step_work > self.longest_step.0 {
            self.longest_step = (self.step_work, self.step);
        }
        self.step_work = Duration::ZERO;
    }

    pub(crate) fn between(&mut self, step: &'static str, most: Duration, pause: impl FnOnce()) {
        self.run();
        if step != self.step {
            self.close_step();
            self.step = step;
        }
        if self.since_yield >= most {
            self.work += std::mem::take(&mut self.since_yield);
            pause();
            self.yields += 1;
            self.mark = Instant::now();
        }
    }

    pub(crate) fn end(&mut self) -> Self {
        self.run();
        self.close_step();
        self.work += std::mem::take(&mut self.since_yield);
        std::mem::replace(self, Self::begin(""))
    }
}

/// Yields briefly between sweep steps (never called with a lock held) when
/// cumulative work since the last yield reaches [`SLICE`].
pub(crate) fn slice(step: &'static str) {
    if here() {
        SLICES.with_borrow_mut(|s| s.between(step, SLICE, || std::thread::sleep(YIELD)));
    }
}

pub(crate) fn submit_side(took: Duration) {
    STATS.asks.fetch_add(1, Ordering::Relaxed);
    STATS.submit_us.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

struct Stats {
    passes: AtomicU64,
    work_us: AtomicU64,
    longest_pass_us: AtomicU64,
    longest_step: Mutex<(Duration, &'static str)>,
    yields: AtomicU64,
    asks: AtomicU64,
    submit_us: AtomicU64,
    line_at: AtomicU64,
}

static STATS: Stats = Stats {
    passes: AtomicU64::new(0),
    work_us: AtomicU64::new(0),
    longest_pass_us: AtomicU64::new(0),
    longest_step: Mutex::new((Duration::ZERO, "")),
    yields: AtomicU64::new(0),
    asks: AtomicU64::new(0),
    submit_us: AtomicU64::new(0),
    line_at: AtomicU64::new(0),
};

impl Stats {
    fn pass(&self, done: &Slices) {
        let us = done.work.as_micros() as u64;
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.work_us.fetch_add(us, Ordering::Relaxed);
        self.longest_pass_us.fetch_max(us, Ordering::Relaxed);
        self.yields.fetch_add(done.yields, Ordering::Relaxed);
        let mut longest = self.longest_step.lock().unwrap_or_else(|e| e.into_inner());
        if done.longest_step.0 > longest.0 {
            *longest = done.longest_step;
        }
    }
}

fn line() {
    let now = super::now_ms();
    let at = STATS.line_at.load(Ordering::Relaxed);
    if now < at + 10_000 {
        return;
    }
    STATS.line_at.store(now, Ordering::Relaxed);
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let ms = |us: u64| us as f64 / 1e3;
    let (step_took, step) =
        std::mem::take(&mut *STATS.longest_step.lock().unwrap_or_else(|e| e.into_inner()));
    let passes = take(&STATS.passes);
    if passes == 0 {
        return;
    }
    tracing::info!(
        "sweep aside (VICTORY_SWEEP_OFF_THREAD=1): {passes} passes, {:.1} ms work (longest {:.1} ms, step {:.1} ms: {step}), {} yields, {} coalesced; submit thread {:.2} ms in {} signals",
        ms(take(&STATS.work_us)),
        ms(take(&STATS.longest_pass_us)),
        step_took.as_secs_f64() * 1e3,
        take(&STATS.yields),
        take(&LINE.replaced),
        ms(take(&STATS.submit_us)),
        take(&STATS.asks),
    );
}

#[cfg(test)]
mod tests {
    use super::{Due, Line, Slices};
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;

    fn leaked() -> &'static Line {
        Box::leak(Box::new(Line::new()))
    }

    #[test]
    fn a_sweep_asked_for_is_taken_by_the_serving_thread() {
        let line = leaked();
        let me = std::thread::current().id();
        let (ready, is_ready) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            line.serve_here();
            ready.send(()).unwrap();
            let due = line.next();
            (std::thread::current().id(), due)
        });
        is_ready.recv().unwrap();
        assert!(!line.ask_whole(1234));
        let (them, due) = worker.join().unwrap();
        assert_ne!(them, me);
        assert_eq!(due, Due { whole: Some(1234), census: false });
    }

    #[test]
    fn sweeps_asked_while_a_pass_runs_never_wait_and_the_newest_wins() {
        let line = leaked();
        let gate = Arc::new(Barrier::new(2));
        let (began, has_begun) = mpsc::channel();
        let worker = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                line.serve_here();
                let mut seen = Vec::new();
                for _ in 0..2 {
                    let due = line.next();
                    seen.push(due.whole.unwrap());
                    began.send(()).unwrap();
                    gate.wait();
                }
                seen
            })
        };
        line.ask_whole(1);
        has_begun.recv().unwrap();
        let (said, all_said) = mpsc::channel();
        std::thread::spawn(move || {
            assert!(!line.ask_whole(2));
            assert!(line.ask_whole(3));
            assert!(line.ask_whole(4));
            said.send(()).unwrap();
        });
        all_said.recv_timeout(Duration::from_secs(5)).expect("asking waited");
        gate.wait();
        has_begun.recv().unwrap();
        gate.wait();
        assert_eq!(worker.join().unwrap(), vec![1, 4]);
        assert_eq!(line.replaced.load(Relaxed), 2);
        assert!(line.take().is_none());
    }

    #[test]
    fn a_long_pass_yields_between_slices_and_counts_only_its_work() {
        let work = |ms: u64| {
            let began = std::time::Instant::now();
            while began.elapsed() < Duration::from_millis(ms) {
                std::hint::spin_loop();
            }
        };
        const MOST: Duration = Duration::from_millis(20);
        let mut s = Slices::begin("first");
        let mut paused = 0;
        work(2);
        s.between("second", MOST, || paused += 1);
        assert_eq!(paused, 0);
        work(25);
        s.between("second", MOST, || {
            paused += 1;
            std::thread::sleep(Duration::from_millis(100));
        });
        assert_eq!(paused, 1);
        work(1);
        let done = s.end();
        assert_eq!(done.yields, 1);
        assert!(done.work >= Duration::from_millis(28));
        assert!(done.work < Duration::from_millis(100));
        assert_eq!(done.longest_step.1, "second");
    }
}
