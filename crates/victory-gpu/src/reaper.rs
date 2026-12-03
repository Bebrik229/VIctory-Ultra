//! `VICTORY_REAPER=1`: what the host is done with is let go of on a thread
//! of its own. Host lists of landed flights are reset and kept for reuse
//! ([`crate::list::recycle`]) and retired objects whose submissions have run
//! are dropped. Both are the driver's work (command allocators reset,
//! allocations destroyed, addresses freed). Without the switch they run on
//! the thread that lands or retires them: the submitting thread
//! (`victory-submit`) at the end of each submission sent ahead, the
//! settling thread (`victory-late-wait`), the relay. In a timeline of the
//! world (Series X, RX 7900 XTX) host lists were reset 250 times a frame,
//! 20 ms of threads' time. Only what is already due is sent over: the lag
//! of [`crate::host`]'s `bury` and what `land` hands over are unchanged.
//! Port of Grein a2cf68bb1e via Grimkaaah f2586ef4d7 (GPL-3.0-or-later, as
//! this).
//!
//! Off by default. The frame-rate line counts, per thread, the lists reset
//! and the milliseconds spent resetting them and dropping objects
//! ("reaper:"), with the switch on or off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::Sender;

/// Threads the counters tell apart: the submitting thread, the thread that
/// settles flights, the relay, the reaper, any other.
const SUBMIT: usize = 0;
const LATE: usize = 1;
const RELAY: usize = 2;
const REAPER: usize = 3;
const OTHER: usize = 4;
const NAMES: [&str; 5] = ["submit", "late-wait", "relay", "reaper", "other"];

/// Per thread, since the last frame line: lists reset, microseconds spent
/// resetting them, objects dropped (batches), microseconds spent dropping.
static LISTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static LIST_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DROPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DROP_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[cfg(feature = "diagnostics")]
static DROP_BY_TYPE: std::sync::Mutex<std::collections::BTreeMap<&'static str, (u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
pub(crate) struct TaggedDrop<T>(pub(crate) &'static str, pub(crate) Option<T>);

#[cfg(feature = "diagnostics")]
impl<T> Drop for TaggedDrop<T> {
    fn drop(&mut self) {
        let started = std::time::Instant::now();
        drop(self.1.take());
        let us = started.elapsed().as_micros() as u64;
        let mut map = DROP_BY_TYPE.lock().unwrap_or_else(|e| e.into_inner());
        let e = map.entry(self.0).or_insert((0, 0));
        e.0 += 1;
        e.1 += us;
    }
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn tag<T: 'static>(x: T) -> TaggedDrop<T> {
    TaggedDrop(std::any::type_name::<T>(), Some(x))
}

#[cfg(not(feature = "diagnostics"))]
#[inline]
pub(crate) fn tag<T: 'static>(x: T) -> T {
    x
}

/// Whether the work goes to the reaper thread.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REAPER").is_some_and(|v| v == "1"))
}

/// Which of the threads above this is.
fn class() -> usize {
    thread_local! {
        static CLASS: usize = match std::thread::current().name() {
            Some("victory-submit") => SUBMIT,
            Some("victory-late-wait") => LATE,
            Some("victory-relay") => RELAY,
            Some(n) if n.starts_with("victory-reaper") => REAPER,
            _ => OTHER,
        };
    }
    CLASS.with(|c| *c)
}

/// Work to do on the reaper thread.
struct Job(Box<dyn FnOnce()>);

// SAFETY: what is sent has run (lists) or is retired (objects): D3D12
// objects may be released and reset on any thread, as the line, which held
// them, and the host's `Retired`; nothing else names them.
unsafe impl Send for Job {}

struct Reapers {
    txs: Vec<Sender<Job>>,
    next: AtomicU64,
}

/// Worker threads for `VICTORY_REAPER=1` (`VICTORY_REAPER_THREADS`, clamped `1..=16`):
/// worker `0` keeps ordered list resets, remaining workers share background COM drops.
fn worker_count() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::env::var("VICTORY_REAPER_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 6))
            })
            .clamp(1, 16)
    })
}

/// The reaper's workers (`0`: list recycle + fallback drops; `1..`: parallel drop workers),
/// `None` when off or when no thread could be made.
fn reapers() -> Option<&'static Reapers> {
    if !on() {
        return None;
    }
    static REAPERS: OnceLock<Option<Reapers>> = OnceLock::new();
    REAPERS
        .get_or_init(|| {
            let count = worker_count();
            let mut txs = Vec::with_capacity(count);
            for i in 0..count {
                let (tx, rx) = std::sync::mpsc::channel::<Job>();
                let thread_name = if i == 0 {
                    "victory-reaper".to_owned()
                } else {
                    format!("victory-reaper-{i}")
                };
                match std::thread::Builder::new().name(thread_name).spawn(move || {
                    if i > 0 {
                        crate::cores::keep_many_on_fast_cores("victory-reaper");
                        #[cfg(windows)]
                        {
                            use windows_sys::Win32::System::Threading::{
                                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                            };
                            // SAFETY: lowers only unordered COM-release workers (`1..`) so
                            // `AboveNormal` render/submit/relay threads are never preempted
                            // by bulk `ID3D12Resource` destruction storms, while worker `0`
                            // (`HostList::recycle`) keeps normal priority.
                            unsafe {
                                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                            }
                        }
                    }
                    for Job(work) in rx {
                        work();
                    }
                }) {
                    Ok(_) => txs.push(tx),
                    Err(e) if i == 0 => {
                        tracing::warn!(error = %e, "no reaper thread: host lists are reset where they land");
                        return None;
                    }
                    Err(_) => {}
                }
            }
            tracing::info!(
                workers = txs.len(),
                "VICTORY_REAPER=1: landed host lists are reset and retired objects dropped on background reaper threads"
            );
            Some(Reapers {
                txs,
                next: AtomicU64::new(0),
            })
        })
        .as_ref()
}

/// Runs `work` on a background reaper worker (`ordered`: pinned to worker 0; unordered drops
/// spread across workers `1..` so list recycles never wait behind COM release storms), or inline when off.
fn run(ordered: bool, work: impl FnOnce() + 'static) {
    match reapers() {
        Some(r) => {
            let idx = if ordered || r.txs.len() == 1 {
                0
            } else {
                1 + (r.next.fetch_add(1, Relaxed) as usize) % (r.txs.len() - 1)
            };
            if let Err(std::sync::mpsc::SendError(Job(work))) = r.txs[idx].send(Job(Box::new(work))) {
                work();
            }
        }
        None => work(),
    }
}

/// [`crate::list::recycle`] of the lists of a flight that has run, on the
/// reaper if there is one.
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<crate::list::Detached>, ran: Vec<usize>) {
    if lists.is_empty() {
        return;
    }
    run(true, move || {
        let started = std::time::Instant::now();
        let n = lists.len() as u64;
        crate::list::recycle(lists, &ran);
        let c = class();
        LISTS[c].fetch_add(n, Relaxed);
        LIST_US[c].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    });
}

/// Drops `objects`, retired and due, on the reaper if there is one.
pub(crate) fn dispose<T: 'static>(objects: T) {
    #[cfg(feature = "diagnostics")]
    let ty = std::any::type_name::<T>();
    run(false, move || {
        let started = std::time::Instant::now();
        drop(objects);
        let us = started.elapsed().as_micros() as u64;
        let c = class();
        DROPS[c].fetch_add(1, Relaxed);
        DROP_US[c].fetch_add(us, Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let mut map = DROP_BY_TYPE.lock().unwrap_or_else(|e| e.into_inner());
            let e = map.entry(ty).or_insert((0, 0));
            e.0 += 1;
            e.1 += us;
        }
    });
}

/// With the frame line: per thread, over `frames`, the lists reset and the
/// milliseconds a frame spent resetting them and dropping objects.
pub(crate) fn summary(frames: f64) -> String {
    let frames = frames.max(1.0);
    let mut out = format!("reaper {}:", if on() { "on" } else { "off" });
    for (c, name) in NAMES.iter().enumerate() {
        let lists = LISTS[c].swap(0, Relaxed);
        let list_us = LIST_US[c].swap(0, Relaxed);
        let drops = DROPS[c].swap(0, Relaxed);
        let drop_us = DROP_US[c].swap(0, Relaxed);
        if lists == 0 && drops == 0 {
            continue;
        }
        out += &format!(
            " {name} {:.1} lists {:.2} ms resetting + {:.2} ms dropping objects per frame;",
            lists as f64 / frames,
            list_us as f64 / 1e3 / frames,
            drop_us as f64 / 1e3 / frames
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut by_ty: Vec<(&'static str, u64, u64)> = {
            let mut map = DROP_BY_TYPE.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map).into_iter().map(|(k, (n, us))| (k, n, us)).collect()
        };
        by_ty.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        if !by_ty.is_empty() {
            let detail: Vec<String> = by_ty
                .into_iter()
                .take(8)
                .map(|(k, n, us)| format!("{k}={:.2}ms({:.1}x)", us as f64 / 1e3 / frames, n as f64 / frames))
                .collect();
            tracing::info!("reaper drop breakdown/frame: {}", detail.join(" | "));
        }
    }
    out
}
