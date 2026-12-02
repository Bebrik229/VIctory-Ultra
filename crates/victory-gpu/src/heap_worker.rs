//! Dedicated worker thread for uploading bindless textures picked by index
//! (`VICTORY_HEAP_WORKER=1`, on by default when `crate::host::late()` is active).
//!
//! [`crate::draw::State::heap_textures`] otherwise runs synchronously on the
//! recording thread that encounters the frame's first bindless shader, checking
//! mapped pages, creating host textures, staging and recording copies while
//! other threads wait on that command list. With this worker enabled, the
//! recording thread only wakes `victory-heap`, which records uploads into its
//! own closed [`HostList`] batches, detiles mapped textures ahead of
//! submission, and hands ready lists to `Host::send_late` to run ahead of the
//! title's lists with key-pinned descriptor publication.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::descriptor::Heap;
use crate::host::HostList;
use crate::object::This;

/// Whether bindless texture uploads run on `victory-heap` (`VICTORY_HEAP_WORKER=0` disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WORKER").is_none_or(|v| v != "0"))
        && crate::host::late()
}

/// Per-frame telemetry: `[busy_ns, detile_ns, lists, shown, rewritten, left_to_submit]`.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

const LIST_BYTES: u64 = 128 << 20;
const LIST_MS: u128 = 80;

pub(crate) struct Publish {
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
}

struct HeldHeap(This);
// SAFETY: reference-counted title heap object; only atomic refcount and locked fields are accessed.
unsafe impl Send for HeldHeap {}

impl HeldHeap {
    fn new(heap: &Heap) -> Self {
        let this = std::ptr::from_ref(heap).cast();
        crate::object::add_ref(this);
        HeldHeap(this)
    }

    fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_boxed::<Heap>(self.0);
    }
}

struct Ready {
    list: Option<HostList>,
    publish: Vec<Publish>,
    _heap: HeldHeap,
}
// SAFETY: D3D12 objects are free-threaded; the closed list is untouched until taken by a submission.
unsafe impl Send for Ready {}

static READY: Mutex<Vec<Ready>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) struct Batch {
    heap: This,
    list: Option<HostList>,
    publish: Vec<Publish>,
    bytes: u64,
    began: std::time::Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            list: None,
            publish: Vec::new(),
            bytes: 0,
            began: std::time::Instant::now(),
        }
    }

    pub(crate) fn list(&mut self) -> Option<&HostList> {
        if self.list.is_none() {
            self.list = crate::list::fresh_list();
            self.began = std::time::Instant::now();
        }
        self.list.as_ref()
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn open_list(&self) -> Option<&HostList> {
        self.list.as_ref()
    }

    pub(crate) fn publish(&mut self, index: u32, handle: u64, key: u64) {
        self.publish.push(Publish {
            heap: self.heap as usize,
            index,
            handle,
            key,
        });
    }

    pub(crate) fn uploaded(&mut self, bytes: u64) {
        self.bytes += bytes;
        if self.bytes >= LIST_BYTES || self.began.elapsed().as_millis() >= LIST_MS {
            self.flush();
        }
    }

    fn flush(&mut self) {
        self.bytes = 0;
        let publish = std::mem::take(&mut self.publish);
        let list = self.list.take();
        if list.is_none() && publish.is_empty() {
            return;
        }
        if let Some(list) = &list {
            let started = std::time::Instant::now();
            let left = list.refresh_textures_ahead();
            STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            STATS[5].fetch_add(left, Relaxed);
            list.close();
        }
        let heap = HeldHeap::new(crate::descriptor::heap(self.heap));
        lock(&READY).push(Ready {
            list,
            publish,
            _heap: heap,
        });
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Takes closed worker upload lists for `Host::send_late` to run ahead of the
/// title's lists, publishing their key-pinned descriptors (or scheduling flips).
pub(crate) fn take_ready_for_late() -> Vec<HostList> {
    if JOB.get().is_none() {
        return Vec::new();
    }
    let ready = std::mem::take(&mut *lock(&READY));
    if ready.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ready.len());
    for r in ready {
        for p in &r.publish {
            let Some(host) = crate::descriptor::heap(p.heap as This).host() else {
                continue;
            };
            let shown = host.publish_for_late(r.list.as_ref(), p.index, p.handle, p.key);
            STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
        }
        if let Some(list) = r.list {
            out.push(list);
        }
    }
    STATS[2].fetch_add(out.len() as u64, Relaxed);
    out
}

/// Executes and publishes any worker batches already flushed to [`READY`]
/// before a synchronous decoration bake runs. Called while holding [`PASS`]
/// via [`urgent`].
pub(crate) fn drain_for_bake(gpu: &crate::host::Host) -> usize {
    if JOB.get().is_none() {
        return 0;
    }
    let ready = std::mem::take(&mut *lock(&READY));
    if ready.is_empty() {
        return 0;
    }
    let mut lists = Vec::new();
    let mut publishes = Vec::new();
    let mut heaps = Vec::new();
    for r in ready {
        if let Some(list) = r.list {
            lists.push(list);
        }
        publishes.extend(r.publish);
        heaps.push(r._heap);
    }
    let list_count = lists.len();
    if !lists.is_empty() {
        STATS[2].fetch_add(list_count as u64, Relaxed);
        let refs: Vec<&HostList> = lists.iter().collect();
        gpu.execute_sync_internal_many(&refs);
        let order: Vec<usize> = (0..lists.len()).collect();
        let detached: Vec<_> = lists
            .into_iter()
            .map(crate::list::Detached::ours)
            .collect();
        crate::list::recycle(detached, &order);
    } else if !publishes.is_empty() {
        crate::host::settle_for_fence();
    }
    let mut shown_count = 0usize;
    for p in &publishes {
        let Some(host) = crate::descriptor::heap(p.heap as This).host() else {
            continue;
        };
        let shown = host.publish_uploaded_slot(p.index, p.handle, p.key);
        STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
        if shown {
            shown_count += 1;
        }
    }
    drop(heaps);
    shown_count.max(list_count)
}

pub(crate) fn log_line(frames: f64) {
    let [busy, detiling, lists, shown, again, left] =
        std::array::from_fn::<f64, 6, _>(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if busy > 0.0 {
        tracing::info!(
            "textures picked by index, their own thread (VICTORY_HEAP_WORKER), per frame: {:.1} ms at work, of them {:.1} detiling; \
             {lists:.1} lists, {shown:.0} slots shown, {again:.1} written again before, {left:.1} textures left to the submission",
            busy / 1e6,
            detiling / 1e6
        );
    }
}

struct Job {
    heap: Mutex<Option<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
static PASS: Mutex<()> = Mutex::new(());
static URGENT: AtomicUsize = AtomicUsize::new(0);

/// Coalesces repeated `victory-heap` kicks within the same frame per `HostHeap`
/// (`VICTORY_HEAP_COALESCE=0`: wake on every bindless pass as before).
pub(crate) fn coalesce_kicks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_COALESCE").is_none_or(|v| v != "0"))
}

pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job {
            heap: Mutex::new(None),
            wake: Condvar::new(),
        });
        match std::thread::Builder::new()
            .name("victory-heap".into())
            .spawn(worker)
        {
            Ok(_) => {
                tracing::info!(
                    "textures picked by index are uploaded by a thread of their own (VICTORY_HEAP_WORKER)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for textures picked by index");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    if coalesce_kicks() {
        let frame = crate::queue::presented();
        if frame > 0
            && let Some(host) = heap.host()
            && host.tex_kick_frame.swap(frame, Relaxed) == frame
        {
            return true;
        }
    }
    let _prev = lock(&job.heap).replace(HeldHeap::new(heap));
    job.wake.notify_one();
    true
}

pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    struct UrgentWaiter;
    impl Drop for UrgentWaiter {
        fn drop(&mut self) {
            URGENT.fetch_sub(1, Relaxed);
        }
    }
    URGENT.fetch_add(1, Relaxed);
    let _waiter = UrgentWaiter;
    lock(&PASS)
}

pub(crate) fn make_way() -> bool {
    URGENT.load(Relaxed) > 0
}

fn worker() {
    crate::cores::keep_on_fast_cores("victory-heap");
    let Some(job) = JOB.get() else {
        return;
    };
    loop {
        let heap = {
            let mut next = lock(&job.heap);
            loop {
                match next.take() {
                    Some(heap) => break heap,
                    None => next = job.wake.wait(next).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        {
            let _pass = lock(&PASS);
            let started = std::time::Instant::now();
            let heap = heap.heap();
            if let Some(host) = heap.host() {
                let mut batch = Batch::new(heap);
                let _ = crate::draw::State::heap_textures(
                    crate::draw::TextureTarget::Ahead(&mut batch),
                    heap,
                    host,
                    None,
                );
            }
            STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
        while make_way() {
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urgent_stops_worker_and_ready_drains_cleanly() {
        assert!(!make_way());
        assert_eq!(URGENT.load(Relaxed), 0);
        let held = lock(&PASS);
        let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Arc::new(Mutex::new(release_rx));
        let spawn_waiter = || {
            let acquired_tx = acquired_tx.clone();
            let release_rx = std::sync::Arc::clone(&release_rx);
            std::thread::spawn(move || {
                let pass = urgent();
                acquired_tx.send((make_way(), URGENT.load(Relaxed))).unwrap();
                release_rx.lock().unwrap().recv().unwrap();
                drop(pass);
            })
        };
        let waiter1 = spawn_waiter();
        let waiter2 = spawn_waiter();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while URGENT.load(Relaxed) < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "both concurrent urgent() calls should increment URGENT while PASS is held"
            );
            std::thread::yield_now();
        }
        assert!(make_way());
        drop(held);

        let (still_urgent, remaining) = acquired_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("first urgent() should acquire PASS once released");
        assert!(still_urgent);
        assert_eq!(remaining, 1);
        release_tx.send(()).unwrap();

        let (after, remaining) = acquired_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("second urgent() should acquire PASS once first releases it");
        assert!(!after);
        assert_eq!(remaining, 0);
        release_tx.send(()).unwrap();

        waiter1.join().unwrap();
        waiter2.join().unwrap();
        assert!(!make_way());
        assert_eq!(URGENT.load(Relaxed), 0);

        assert!(take_ready_for_late().is_empty());
        assert!(lock(&READY).is_empty());
    }
}
