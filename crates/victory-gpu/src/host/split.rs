//! Two-stage submission pipeline (`VICTORY_SUBMIT_SPLIT`, on unless `0`):
//! `victory-submit` prepares submission `N+1` while `victory-send` records the
//! card-copy sync/compare lists, waits on synced heaps, and calls
//! `ExecuteCommandLists` + `Signal` for submission `N`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, Once, OnceLock};

use super::*;

/// What [`Host::submit`] captured for copies in the card's memory, handed to
/// [`Host::card_record`] on the sender thread.
pub(super) struct CardTake {
    pub(super) declared: Vec<Declared>,
    pub(super) looked: Vec<crate::picked::Range>,
    pub(super) sent_as: u64,
    pub(super) dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    pub(super) masked: Vec<Vec<crate::masked::Masked>>,
    pub(super) whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    pub(super) own: Option<send::Own>,
}

/// Published submission payload handed from `victory-submit` to `victory-send`.
pub(super) struct Handoff {
    pub(super) number: u64,
    pub(super) fence: u64,
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    pub(super) firsts: Vec<usize>,
    pub(super) parts: Vec<usize>,
    pub(super) take: Option<CardTake>,
    pub(super) placed_writes: Vec<multi_queue::BufferAccess>,
    pub(super) flown: bool,
    pub(super) heaps: Option<crate::descriptor::SyncedHeaps>,
    pub(super) heaps_on: bool,
}

// SAFETY: D3D12 objects are free-threaded; a handoff is touched by the
// publishing thread before enqueue and then exclusively by `victory-send`.
unsafe impl Send for Handoff {}

static SENDS: Mutex<(VecDeque<Box<Handoff>>, u64, u64)> = Mutex::new((VecDeque::new(), 0, 0));
static SENDS_MOVED: Condvar = Condvar::new();
static SENT_FENCE: AtomicU64 = AtomicU64::new(0);
static PENDING_SENDS: AtomicU64 = AtomicU64::new(0);
static EVER_PUBLISHED: AtomicBool = AtomicBool::new(false);
static SEND_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Records a fence value signalled on the direct host queue (lock-free).
#[inline]
pub(super) fn note_sent(fence: u64) {
    SENT_FENCE.fetch_max(fence, Ordering::Release);
}

/// Returns `true` when the host GPU queue currently has an uncompleted
/// submission in flight or a published handoff queued on `victory-send`
/// (non-blocking, zero mutex locks; provenance: ToLIManl/VIctory-Hydra#18
/// 9141d9d13, justadudeinbulgaria, GPL-3.0-or-later).
#[inline]
pub(crate) fn card_busy() -> bool {
    if PENDING_SENDS.load(Ordering::Acquire) > 0 {
        return true;
    }
    let sent = SENT_FENCE.load(Ordering::Acquire);
    if sent == 0 {
        return false;
    }
    let Some(h) = host_made() else {
        return false;
    };
    // SAFETY: plain non-blocking user-mode D3D12 fence query.
    unsafe { h.fence.GetCompletedValue() < sent }
}

/// Whether preparing and sending run on two consecutive threads
/// (`VICTORY_SUBMIT_SPLIT=0` disables; on by default when `relay_exact`,
/// `relay_copy`, and `send::own` are active).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_SPLIT").is_none_or(|v| v != "0"))
        && relay_exact()
        && relay_copy()
        && send::own()
}

pub(super) fn publish(handoff: Box<Handoff>) {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-send".into()).spawn(sender) {
            fail(format_args!(
                "no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"
            ));
        }
        tracing::info!(
            "submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT)"
        );
    });
    EVER_PUBLISHED.store(true, Ordering::Relaxed);
    PENDING_SENDS.fetch_add(1, Ordering::Release);
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    sends.0.push_back(handoff);
    sends.1 += 1;
    drop(sends);
    SENDS_MOVED.notify_all();
}

/// Waits until `victory-send` has submitted every published handoff so far.
/// Callers hold `Host::submitted`, which `victory-send` never acquires.
pub(super) fn wait_sent() {
    if !EVER_PUBLISHED.load(Ordering::Relaxed) {
        return;
    }
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    if sends.1 == sends.2 {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    while sends.1 != sends.2 {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Prepends `count` worker upload lists (stored at `first..first + count` in
/// `lists`) ahead of `order` and shifts every joined-part split boundary in
/// `parts` by `+count` so submission part cuts preserve title split points.
pub(super) fn prepend_ahead_order(
    order: &mut Vec<usize>,
    parts: &[usize],
    first: usize,
    count: usize,
) -> Vec<usize> {
    if count == 0 {
        return parts.to_vec();
    }
    order.splice(0..0, first..first + count);
    parts.iter().map(|&p| p + count).collect()
}

pub(super) fn log_line(frames: f64) {
    let sends: [f64; 4] = SEND_STATS
        .each_ref()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames);
    if sends[0] > 0.0 || on() {
        tracing::info!(
            "the thread that sends prepared submissions, per frame (VICTORY_SUBMIT_SPLIT): {:.1} sent, it worked {:.1} ms, \
             {:.1} of them waiting for landings; other submissions waited {:.1} ms for it",
            sends[0],
            sends[1] / 1000.0,
            sends[2] / 1000.0,
            sends[3] / 1000.0
        );
    }
}

fn sender() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    // SAFETY: setting this worker thread's own scheduling priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    crate::cores::keep_on_fast_cores("victory-send");
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let handoff = {
                let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(handoff) = sends.0.pop_front() {
                        break handoff;
                    }
                    sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
                }
            };
            host.send_published(*handoff);
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
            SENDS_MOVED.notify_all();
        }
    }));
    if ended.is_err() {
        fail(format_args!(
            "the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"
        ));
    }
}

impl Host {
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        if h.flown && self.card_results_low() {
            let sent = SENT_FENCE.load(Ordering::Relaxed);
            let waiting = std::time::Instant::now();
            relay_wait(WHY_MOST, |line| {
                !line.settling
                    && !line
                        .line
                        .iter()
                        .any(|l| matches!(l, Late::Run(f) if f.fence <= sent))
            });
            SEND_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let mut card = h
            .take
            .take()
            .and_then(|take| self.card_record(take, None, h.flown).0);
        let sync = card.as_ref().and_then(|c| c.sync.clone());
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            h.lists.push(Some(check));
        }
        let mut pending_async_check = None;
        let mut compute_fence = 0u64;
        if let Some(card) = card.as_mut() {
            multi_queue::wait_direct_for_card_writes(self, &card.ranges, &h.placed_writes);
            if let Some(ac) = card.check_async.as_mut() {
                compute_fence = multi_queue::allocate_compute_fence(self);
                ac.token = multi_queue::EngineToken::compute(compute_fence);
                pending_async_check = Some((
                    compute_fence,
                    ac.cmd.clone(),
                    std::mem::take(&mut ac.spans),
                ));
            }
        } else if !h.placed_writes.is_empty() {
            multi_queue::wait_direct_for_card_writes(self, &[], &h.placed_writes);
        }
        if let Some(card) = card {
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => {
                    if compute_fence != 0 {
                        flight.completion.compute = compute_fence;
                    }
                    flight.card = Some(card);
                }
                None => fail(format_args!(
                    "a published submission is not in the line (VICTORY_SUBMIT_SPLIT)"
                )),
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        if let Some(heaps) = h.heaps {
            stage.next("sending: waiting for the heaps' records");
            let heaps_began = std::time::Instant::now();
            drop(heaps);
            crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, h.heaps_on);
            crate::descriptor::make_waiting();
        }
        if let Some(table_sync) = crate::descriptor::flush_card_tables(&self.device, &self.fence, h.fence) {
            h.lists.insert(0, Some(table_sync));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        split.part(15);
        stage.next("sending: the lists");
        if let Some((ahead, behind)) = passtime::submission() {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists() {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let sync_folded = sync.is_some();
        if let Some(sync) = sync {
            h.lists.insert(0, Some(sync));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = h
            .parts
            .iter()
            .filter_map(|&n| h.firsts.get(n).copied())
            .collect();
        let mut sync_order = sync_folded.then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: closed lists; fence value assigned monotonically under `submitted`.
        let signalled = unsafe {
            let mut from = 0;
            for to in cuts.into_iter().chain([h.lists.len()]) {
                self.queue.ExecuteCommandLists(&h.lists[from..to]);
                drop(sync_order.take());
                from = to;
            }
            self.queue.Signal(&self.fence, h.fence)
        };
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp);
        self.card_sent();
        if let Err(e) = signalled {
            fail(format_args!(
                "a submission sent ahead could not be followed by a signal ({e})"
            ));
        }
        if let Some((c_fence, cmd, spans)) = pending_async_check {
            multi_queue::dispatch_async_check(self, h.fence, c_fence, cmd, spans);
        }
        note_sent(h.fence);
        PENDING_SENDS.fetch_sub(1, Ordering::AcqRel);
        #[cfg(feature = "diagnostics")]
        split.part(5);
        SEND_STATS[0].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::prepend_ahead_order;

    #[test]
    fn prepend_ahead_lists_shifts_join_parts() {
        let mut order = vec![0, 1, 2];
        let parts = [1, 2];
        let shifted = prepend_ahead_order(&mut order, &parts, 3, 2);
        assert_eq!(order, [3, 4, 0, 1, 2]);
        assert_eq!(shifted, [3, 4]);
    }
}
