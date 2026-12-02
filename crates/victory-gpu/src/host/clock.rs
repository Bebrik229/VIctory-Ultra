//! The card's clock and submitting-thread work counters (`host` + `ab`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use super::now_us;

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`super::Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
pub(super) static CARD_CLOCK_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The card's idle microseconds since the start, as [`CARD_CLOCK_US`]'s first
/// and never reset: `crate::ab` reads the card's idle and busy time a frame of
/// each phase from it.
pub(crate) static CARD_IDLE_TOTAL_US: AtomicU64 = AtomicU64::new(0);

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// Whether this thread currently owns the active [`WORKING`] span.
    /// Callers like `relay_wait` may run without holding the submission lock;
    /// without per-thread ownership, another thread calling `working(false)`
    /// steals `was_working = true` from the submitting thread and later leaves
    /// `WORKING[1]` stuck non-zero while nobody holds the submission lock.
    static OWNS_WORKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether *this thread* worked until now.
pub(super) fn working(on: bool) -> bool {
    let was_mine = OWNS_WORKING.get();
    if !on && !was_mine {
        return false;
    }
    OWNS_WORKING.set(on);
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::AcqRel);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::AcqRel);
    }
    was_mine
}

/// [`WORKING`] as of now: microseconds worked so far (also `crate::ab`'s, per phase).
pub(crate) fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Acquire);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Acquire) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
pub(super) fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
pub(super) struct CardClock {
    pub(super) fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    pub(super) state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    pub(super) sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
pub(super) fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// Swaps [`CARD_CLOCK_US`] to zero and returns the raw microsecond totals.
pub(super) fn take_card_clock() -> [u64; 3] {
    [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed))
}

/// Logs [`CARD_CLOCK_US`] per frame, `ms` being the frame's time.
pub(super) fn log_card_clock(raw: [u64; 3], frames: f64, ms: f64) {
    let [idle, behind, stood] = raw.map(|us| us as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_owner_thread_cannot_steal_or_stick_working_span() {
        WORKING[0].store(0, Ordering::SeqCst);
        WORKING[1].store(0, Ordering::SeqCst);
        OWNS_WORKING.set(false);

        assert!(!working(true));
        // Another thread enters `relay_wait` (`working(false)` .. `working(was)`)
        // while this thread holds the submission lock.
        let stolen = std::thread::spawn(|| {
            let was = working(false);
            (was, WORKING[1].load(Ordering::SeqCst))
        })
        .join()
        .unwrap();
        assert!(!stolen.0, "non-owner thread must not observe `was_working = true`");
        assert_ne!(stolen.1, 0, "non-owner thread must leave active WORKING[1] intact");

        // Submitting thread finishes and goes idle.
        assert!(working(false));
        assert_eq!(WORKING[1].load(Ordering::SeqCst), 0);
        let settled = worked();

        // Non-owner thread wakes and restores `was` (`false`); WORKING must stay 0.
        std::thread::spawn(move || {
            working(stolen.0);
        })
        .join()
        .unwrap();
        assert_eq!(WORKING[1].load(Ordering::SeqCst), 0);
        assert_eq!(worked(), settled);
    }
}
