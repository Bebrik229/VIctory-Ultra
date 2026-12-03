//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// Per-page last copied write-watch sequence, paired with a 64-page-per-word
/// bitmask of uncopied pages so partially-initialized buffers and windows
/// still hit the O(1)/O(|written|) fast path on initialized subranges and skip
/// initialized regions 64 pages at a time when uncopied pages exist.
struct CopiedPages {
    at: Vec<u64>,
    /// Bit `i` (word `i / 64`, bit `i % 64`) is 1 iff `at[i] == 0`.
    /// Unused high bits in the final word are always 0.
    uncopied_bits: Vec<u64>,
    uncopied: usize,
}

impl CopiedPages {
    fn new(pages: usize) -> Self {
        let words = pages.div_ceil(64);
        let mut uncopied_bits = vec![u64::MAX; words];
        let rem = pages % 64;
        if rem != 0 {
            uncopied_bits[words - 1] = (1u64 << rem) - 1;
        }
        Self {
            at: vec![0; pages],
            uncopied_bits,
            uncopied: pages,
        }
    }

    fn set(&mut self, index: usize, now: u64) {
        if let Some(slot) = self.at.get_mut(index) {
            if *slot == 0 && now != 0 {
                self.uncopied -= 1;
                self.uncopied_bits[index / 64] &= !(1u64 << (index % 64));
            } else if *slot != 0 && now == 0 {
                self.uncopied += 1;
                self.uncopied_bits[index / 64] |= 1u64 << (index % 64);
            }
            *slot = now;
        }
    }

    #[cfg(test)]
    fn all_copied(&self) -> bool {
        self.uncopied == 0
    }

    /// Whether every page index in `lo..=hi` has been copied whole at least once.
    fn range_all_copied(&self, lo: usize, hi: usize) -> bool {
        if lo > hi || self.uncopied == 0 {
            return true;
        }
        let first_w = lo / 64;
        let last_w = hi / 64;
        let lo_mask = u64::MAX << (lo % 64);
        let hi_mask = u64::MAX >> (63 - (hi % 64));
        if first_w == last_w {
            return (self.uncopied_bits[first_w] & lo_mask & hi_mask) == 0;
        }
        if (self.uncopied_bits[first_w] & lo_mask) != 0 {
            return false;
        }
        for &word in &self.uncopied_bits[first_w + 1..last_w] {
            if word != 0 {
                return false;
            }
        }
        (self.uncopied_bits[last_w] & hi_mask) == 0
    }

    /// Lowest page index `>= from_idx` and `<= hi` that has never been copied whole.
    fn next_uncopied(&self, from_idx: usize, hi: usize) -> Option<usize> {
        if from_idx > hi || self.uncopied == 0 {
            return None;
        }
        let mut w = from_idx / 64;
        let last_w = hi / 64;
        let mut word = self.uncopied_bits[w] & (u64::MAX << (from_idx % 64));
        loop {
            if w == last_w {
                word &= u64::MAX >> (63 - (hi % 64));
            }
            if word != 0 {
                return Some(w * 64 + word.trailing_zeros() as usize);
            }
            if w == last_w {
                return None;
            }
            w += 1;
            word = self.uncopied_bits[w];
        }
    }

    fn written_start(written: &[(usize, u64)], first_page: usize) -> usize {
        if written.len() > 8 {
            written.partition_point(|&(p, _)| p < first_page)
        } else {
            let mut i = 0;
            while i < written.len() && written[i].0 < first_page {
                i += 1;
            }
            i
        }
    }

    /// Plans the coalesced byte runs `(run_from, run_to, known)` inside
    /// `[from, to)` that must be copied from title memory, together with
    /// `(page, taken)` for pages taken before and written since, while updating
    /// whole-page copied timestamps to `now`. Runs purely on metadata so
    /// callers can release the `copied` mutex before invoking memory copies.
    #[allow(clippy::too_many_arguments)]
    fn plan_stale(
        &mut self,
        base: usize,
        start: usize,
        end: usize,
        from: usize,
        to: usize,
        now: u64,
        ranged: u64,
        written: &[(usize, u64)],
    ) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        if from >= to {
            return (runs, again_at);
        }
        let first_page = from / PAGE;
        let last = (to - 1) / PAGE;
        let lo = first_page - base;
        let hi = last - base;

        let push_page = |runs: &mut Vec<(usize, usize, bool)>,
                         run: &mut Option<(usize, usize, bool)>,
                         page: usize,
                         again: bool| {
            match *run {
                Some((_, run_end, _)) if page < run_end => {}
                Some((run_start, run_end, known)) if page == run_end && known == again => {
                    *run = Some((run_start, page + 1, known));
                }
                Some((run_start, run_end, known)) => {
                    runs.push(((run_start * PAGE).max(from), (run_end * PAGE).min(to), known));
                    *run = Some((page, page + 1, again));
                }
                None => *run = Some((page, page + 1, again)),
            }
        };

        let mut run: Option<(usize, usize, bool)> = None;
        let w_start = Self::written_start(written, first_page);

        // Fast path: every page in `[from, to)` has been copied at least once
        // (whole or via a covering `ranged` capture).
        if ranged != 0 || self.range_all_copied(lo, hi) {
            if w_start >= written.len() || written[w_start].0 > last {
                return (runs, again_at);
            }
            for &(page, write) in &written[w_start..] {
                if page > last {
                    break;
                }
                let idx = page - base;
                let taken = self.at[idx].max(ranged);
                if write <= taken {
                    continue;
                }
                if let Some((_, run_end, _)) = run
                    && page < run_end
                {
                    continue;
                }
                // A page only partly in the range is copied in part: it stays
                // stale for the rest.
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    self.set(idx, now);
                }
                again_at.push((page, taken));
                push_page(&mut runs, &mut run, page, true);
            }
            if let Some((run_start, run_end, known)) = run {
                runs.push(((run_start * PAGE).max(from), (run_end * PAGE).min(to), known));
            }
            return (runs, again_at);
        }

        // Sparse merge of uncopied pages (via 64-page bitmask) and dirty
        // `written` entries in `[first_page, last]`, skipping already-clean
        // initialized spans without touching `self.at`.
        let mut wi = w_start;
        let mut next_u = self.next_uncopied(lo, hi);
        loop {
            while wi < written.len() && written[wi].0 <= last {
                let (wp, write) = written[wi];
                let idx = wp - base;
                if self.at[idx] == 0 || write > self.at[idx] {
                    break;
                }
                wi += 1;
            }
            let next_w = (wi < written.len() && written[wi].0 <= last).then(|| written[wi].0 - base);
            let (idx, taken) = match (next_u, next_w) {
                (Some(u), Some(w)) if u < w => {
                    next_u = self.next_uncopied(u + 1, hi);
                    (u, 0)
                }
                (Some(u), Some(w)) if w < u => {
                    let page = base + w;
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    (w, self.at[w])
                }
                (Some(u), Some(_)) => {
                    let page = base + u;
                    next_u = self.next_uncopied(u + 1, hi);
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    (u, 0)
                }
                (Some(u), None) => {
                    next_u = self.next_uncopied(u + 1, hi);
                    (u, 0)
                }
                (None, Some(w)) => {
                    let page = base + w;
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    (w, self.at[w])
                }
                (None, None) => break,
            };
            let page = base + idx;
            if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                self.set(idx, now);
            }
            let again = taken != 0;
            if again {
                again_at.push((page, taken));
            }
            push_page(&mut runs, &mut run, page, again);
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((run_start, run_end, known)) = run {
            runs.push(((run_start * PAGE).max(from), (run_end * PAGE).min(to), known));
        }
        (runs, again_at)
    }

    /// Pages of `[a, e)` within this copy that were never taken or were written
    /// after they were last taken, in ascending page order.
    fn stale_pages_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
        let mut out = Vec::new();
        if a >= e {
            return out;
        }
        let first = (a / PAGE).max(base);
        let last_excl = e.div_ceil(PAGE).min(base.saturating_add(self.at.len()));
        if first >= last_excl {
            return out;
        }
        let last = last_excl - 1;
        let lo = first - base;
        let hi = last - base;
        let w_start = Self::written_start(written, first);
        if self.range_all_copied(lo, hi) {
            for &(page, write) in &written[w_start..] {
                if page > last {
                    break;
                }
                if write > self.at[page - base] && out.last() != Some(&page) {
                    out.push(page);
                }
            }
            return out;
        }
        let mut wi = w_start;
        let mut next_u = self.next_uncopied(lo, hi);
        loop {
            while wi < written.len() && written[wi].0 <= last {
                let (wp, write) = written[wi];
                let idx = wp - base;
                if self.at[idx] == 0 || write > self.at[idx] {
                    break;
                }
                wi += 1;
            }
            let next_w = (wi < written.len() && written[wi].0 <= last).then(|| written[wi].0 - base);
            let idx = match (next_u, next_w) {
                (Some(u), Some(w)) if u < w => {
                    next_u = self.next_uncopied(u + 1, hi);
                    u
                }
                (Some(u), Some(w)) if w < u => {
                    let page = base + w;
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    w
                }
                (Some(u), Some(_)) => {
                    let page = base + u;
                    next_u = self.next_uncopied(u + 1, hi);
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    u
                }
                (Some(u), None) => {
                    next_u = self.next_uncopied(u + 1, hi);
                    u
                }
                (None, Some(w)) => {
                    let page = base + w;
                    while wi < written.len() && written[wi].0 == page {
                        wi += 1;
                    }
                    w
                }
                (None, None) => break,
            };
            out.push(base + idx);
        }
        out
    }

    /// Allocation-free check for whether [`Self::stale_pages_in`] is non-empty.
    fn has_stale_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> bool {
        if a >= e {
            return false;
        }
        let first = (a / PAGE).max(base);
        let last_excl = e.div_ceil(PAGE).min(base.saturating_add(self.at.len()));
        if first >= last_excl {
            return false;
        }
        let last = last_excl - 1;
        let lo = first - base;
        let hi = last - base;
        if !self.range_all_copied(lo, hi) {
            return true;
        }
        let w_start = Self::written_start(written, first);
        for &(page, write) in &written[w_start..] {
            if page > last {
                break;
            }
            if write > self.at[page - base] {
                return true;
            }
        }
        false
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn copied_count(&self) -> usize {
        self.at.len() - self.uncopied
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never), indexed with a 64-page
    /// uncopied bitmask for O(dirty) `copy_stale`.
    copied: Mutex<CopiedPages>,
    /// Whether every entry of `copied` is non-zero (monotonic once true;
    /// provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
    all_copied: AtomicBool,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Lock-free mirror of `!ranged.is_empty()` so un-ranged buffers skip `ranged` mutex.
    has_ranged: AtomicBool,
    /// What of the copy is known to hold every write the journal holds
    /// ([`crate::watch::Stamp`], [`Shadow::fresh`]).
    stamp: crate::watch::Stamp,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free mirror of `!pending.is_empty()` so read-only windows and
    /// buffers skip acquiring `pending` on refreshes and flight checks.
    has_pending: AtomicBool,
    /// (Coder W, `VICTORY_CLEAN_STAMP`) The last range [`Shadow::nothing_new`] found clean,
    /// with `crate::watch::block_seq_now` read before it looked: `(number, from, to)`; `0` = none.
    clean: Mutex<(u64, usize, usize)>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Striped by 64 KiB title page (`page % 64`)
    /// and always locked in ascending stripe order ahead of `before`
    /// (provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
    merging: [RwLock<()>; MERGE_STRIPES],
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Phase 9 adaptive VRAM telemetry: GPU lookup/use count, CPU dirty refresh
    /// count, cumulative CPU dirty bytes copied, creation timestamp (ms), and last
    /// placement/promotion/demotion timestamp (ms) for dwell-time hysteresis.
    gpu_hits: std::sync::atomic::AtomicU32,
    dirty_updates: std::sync::atomic::AtomicU32,
    dirty_bytes: AtomicU64,
    created_ms: u64,
    placed_ms: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: AtomicBool,
    /// Whether shaders' writes are left out of the copy-back (`elide`, `VICTORY_COPYBACK_ELIDE`).
    elide: AtomicU8,
    /// What copy-back elision watching has seen of uploads and fetches.
    elide_track: Mutex<elide::Tracker>,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// Read-only NVAPI `D3D12_HEAP_TYPE_UPLOAD` GDDR7 window: stays in
    /// `GENERIC_READ` with no `ALLOW_UNORDERED_ACCESS`, no `COPY_DEST`, and no
    /// legacy `ResourceBarrier` transitions.
    read_only: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
}

/// Plain OS-backed CPU shadow memory (`VirtualAlloc`, demand-zero pages) used
/// as `Card::staging` when `VICTORY_SEND_OWN=1` (`VICTORY_CARD_CPU_STAGING`,
/// default on unless `"0"`). Eliminates thousands of unused D3D12 L0
/// `shared_buffer` COM objects (~1.3 GB of WDDM `shared_used_mb`) that the GPU
/// never touches when `send::Own` copies dirty ranges into its own upload ring.
struct CpuBacking {
    ptr: *mut u8,
    size: u64,
}

// SAFETY: `ptr` owns a unique `VirtualAlloc` region of `size` bytes freed on drop.
unsafe impl Send for CpuBacking {}
// SAFETY: synchronized identically to `Shadow::data` (`*mut u8`).
unsafe impl Sync for CpuBacking {}

static CARD_CPU_STAGING_BYTES: AtomicU64 = AtomicU64::new(0);

impl CpuBacking {
    fn new(size: u64) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let bytes = usize::try_from(size.max(1)).ok()?;
        // SAFETY: allocates a private zero-initialized read-write region of `bytes`.
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if ptr.is_null() {
            return None;
        }
        CARD_CPU_STAGING_BYTES.fetch_add(size, Ordering::Relaxed);
        Some(Self { ptr: ptr.cast(), size })
    }

    fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for CpuBacking {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        CARD_CPU_STAGING_BYTES.fetch_sub(self.size, Ordering::Relaxed);
        // SAFETY: `self.ptr` was returned by `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`.
        unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
    }
}

/// CPU-side backing for a carded copy: either a plain OS `VirtualAlloc` buffer
/// (when `VICTORY_SEND_OWN=1`) or a legacy D3D12 `shared_buffer` (`VICTORY_SEND_OWN=0`).
enum CardStaging {
    D3d(ID3D12Resource),
    Cpu(#[allow(dead_code)] CpuBacking),
}

impl CardStaging {
    fn d3d(&self) -> Option<&ID3D12Resource> {
        match self {
            Self::D3d(res) => Some(res),
            Self::Cpu(_) => None,
        }
    }
}

/// Whether carded copies back their CPU side with plain OS `VirtualAlloc`
/// memory instead of a D3D12 `shared_buffer` (`VICTORY_CARD_CPU_STAGING`,
/// default on unless `"0"`, gated on `VICTORY_SEND_OWN=1`).
pub(crate) fn card_cpu_staging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::host::send::own()
            && std::env::var_os("VICTORY_UPCHECK").is_none_or(|v| v == "0")
            && std::env::var_os("VICTORY_CARD_CPU_STAGING").is_none_or(|v| v != "0")
    })
}

/// Live bytes of carded CPU-side shadows backed by `VirtualAlloc` instead of D3D12 `shared_buffer`.
pub(crate) fn card_cpu_staging_bytes() -> u64 {
    CARD_CPU_STAGING_BYTES.load(Ordering::Relaxed)
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: CardStaging,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Lock-free mirror of `!dirty.is_empty()`; cleared only after `sent` and
    /// `has_sent` have been updated so concurrent `card_merge_relay` and
    /// `land_card` readers observing `has_dirty == false` are guaranteed to
    /// observe `has_sent == true`.
    has_dirty: AtomicBool,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Lock-free mirror of `!sent.is_empty()` so clean carded copies skip
    /// locking `sent` on every submission and landing.
    has_sent: AtomicBool,
    /// Pages of the title's words under flights' writes, by mask
    /// ([`crate::masked`]): not taken yet, and sent. Locked inside `dirty`'s
    /// lock.
    masks: Mutex<crate::masked::Masks>,
    /// Lock-free mirror of `!masks.is_empty()`.
    has_masks: AtomicBool,
    /// (Coder W, `VICTORY_CARD_LISTS=1`; foxhound 441446d) The copy itself, set when it is noted
    /// among [`CARDED`]: put on [`TOUCHED`] when `has_dirty` goes from clear to set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// Persistent slot (`1..8192`) in [`crate::host::card_batch::BindlessHeap`], or `0`.
    bindless_slot: AtomicU16,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Bytes counted in [`WINDOW_CARD_BYTES`] when `self.window` is true (`size` for card windows, `reserved_bytes` for [`by_address`]).
    window_bytes: u64,
    /// Bytes reserved in [`BY_ADDRESS_ON_CARD`] (`0` unless placed on the card by [`by_address`]).
    reserved_bytes: u64,
}

impl Card {
    fn new(staging: ID3D12Resource, size: u64) -> Self {
        Self::with_staging(CardStaging::D3d(staging), size)
    }

    fn new_cpu(staging: CpuBacking, size: u64) -> Self {
        Self::with_staging(CardStaging::Cpu(staging), size)
    }

    fn with_staging(staging: CardStaging, size: u64) -> Self {
        Self {
            staging,
            before: Mutex::default(),
            dirty: Mutex::default(),
            has_dirty: AtomicBool::new(false),
            sent: Mutex::default(),
            has_sent: AtomicBool::new(false),
            masks: Mutex::default(),
            has_masks: AtomicBool::new(false),
            me: std::sync::OnceLock::new(),
            bindless_slot: AtomicU16::new(0),
            size,
            window_bytes: size,
            reserved_bytes: 0,
        }
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        let slot = *self.bindless_slot.get_mut();
        if slot != 0 {
            crate::host::card_batch::free_host_slot(slot);
        }
    }
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Whether active GDDR7 working-set management is enabled (`VICTORY_ACTIVE_CARD_WINDOWS`,
/// default ON unless `== "0"`, live-toggleable via `VICTORY_AB`):
/// - uncaps `< 1 MiB` registered buffer copies (`CARD_SMALL_BYTES` up to `most`),
/// - scales 10–12 GiB non-BAR `LOOSE` window budget to `2304 MiB` / `89%`,
/// - coalesces small `<= 512 B` dirty upload gaps on CPU-only copies,
/// - evicts idle carded `LOOSE` windows after `2.5 s` and promotes hot un-carded
///   `LOOSE` windows into GDDR7 without stalling in-flight submissions.
pub(crate) fn active_card_windows() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_ACTIVE_CARD_WINDOWS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ACTIVE_CARD_WINDOWS").is_none_or(|v| v != "0"))
}

fn join_dirty_gap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_DIRTY_GAP").is_some_and(|v| v == "1"))
}

fn active_card_windows_configured() -> bool {
    std::env::var_os("VICTORY_CARD_SMALL_BUFFERS").is_none_or(|v| v != "0")
        || active_card_windows()
        || crate::ab::bit("VICTORY_ACTIVE_CARD_WINDOWS").is_some()
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let min_mb_env = env_mb("VICTORY_CARD_BUFFERS_MIN_MB");
        let max_mb_env = env_mb("VICTORY_CARD_BUFFERS_MB");
        let min_kb_env = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&kib| kib > 0);
        let (mut min_bytes, mut max_bytes) = resolve_card_limits(
            vram_budget,
            min_mb_env,
            max_mb_env,
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = min_kb_env {
            min_bytes = kib << 10;
        } else if min_mb_env.is_none()
            && active_card_windows_configured()
            && vram_budget.is_some_and(|b| (b >> 20) >= 10 * 1024)
        {
            min_bytes = 64 << 10;
        }
        if max_mb_env.is_none()
            && active_card_windows_configured()
            && vram_budget.is_some_and(|b| (b >> 20) >= 10 * 1024)
            && max_bytes < (1280 << 20)
        {
            max_bytes = 1280 << 20;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Bytes alive of copies' card sides under 1 MiB (`size < 1 << 20`), capped
/// separately so thousands of tiny buffers cannot starve `>= 1 MiB` shader-written
/// buffers out of the card's memory.
static CARD_SMALL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `VICTORY_CARD_LISTS` (default on unless `0`; provenance: Corgansm/victory-corgi
/// e02057d9f + foxhound 441446d & 8c1fa5d, GPL-3.0-or-later): the copies in the
/// card's memory whose CPU side changed are taken from a list made as they are
/// touched (`TOUCHED`), not found by walking all ~3,500 `CARDED` entries at every
/// submission.
fn card_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_LISTS").is_none_or(|v| v != "0"))
}

/// (`VICTORY_CARD_LISTS`) The copies touched since [`card_dirty`] last took them.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, among [`CARDED`]; with `card_lists()`
/// it knows itself, and one touched before that is queued on [`TOUCHED`] at once.
/// Dead weak entries in [`CARDED`] are pruned as the list doubles.
fn carded(shadow: &Arc<Shadow>) {
    let Some(card) = &shadow.card else {
        return;
    };
    let me = Arc::downgrade(shadow);
    if card_lists() {
        let _ = card.me.set(me.clone());
        if card.has_dirty.load(Ordering::Acquire) {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }
    static PRUNE_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.push(me);
    if carded.len() >= PRUNE_AT.load(Ordering::Relaxed) {
        carded.retain(|w| w.strong_count() > 0);
        PRUNE_AT.store((carded.len() * 2).max(1024), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds;
/// then, of the pieces fetched, the bytes they hold whole and the bytes
/// actually fetched of them ([`fetch_parts`] leaves the rest out).
pub(crate) static CARD_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 12] {
    let mut out = [0u64; 12];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[9] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[10] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[11] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more), and 8 more for each of a piece's sixteen 4 KiB
/// parts with [`fetch_parts`] — 144 a piece.
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * if fetch_parts() { 144 } else { 16 }
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    if size < 1 << 20 {
        CARD_SMALL_BYTES.fetch_add(size, Ordering::Relaxed);
    }
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    let small = size < 1 << 20;
    let small_cap = most / 2;
    if small && CARD_SMALL_BYTES.fetch_add(size, Ordering::Relaxed) + size > small_cap {
        CARD_SMALL_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let cap = most + most / 2;
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > cap {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        if small {
            CARD_SMALL_BYTES.fetch_sub(size, Ordering::Relaxed);
        }
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        if small {
            CARD_SMALL_BYTES.fetch_sub(size, Ordering::Relaxed);
        }
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; unset follows [`default_window_card_mb`]
/// when `D3D12_HEAP_TYPE_GPU_UPLOAD` is unavailable).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while the card's effective use is under [`window_line`]: textures keep
/// their room, and once they have filled the card later windows stay where
/// they are. The CPU's side stays in the PC's memory, so the memory shared
/// with the card does not shrink by this alone; what moves is what shaders
/// read.
/// Phase 9 adaptive discrete GPU memory manager (`VICTORY_ADAPTIVE_VRAM`, default ON unless `"0"`).
/// Replaces fixed RTX 5070 caps with smooth multi-GPU scaling (12 / 16 / 24 / 32 GB+),
/// hysteresis watermarks, texture-streaming pressure feedback, Tier 1 BAR + Tier 2 local
/// DEFAULT VRAM overflow, and descriptor-slot rebinding on promotion/eviction.
pub(crate) fn adaptive_vram_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        active_card_windows()
            && std::env::var_os("VICTORY_ADAPTIVE_VRAM").is_none_or(|v| v != "0")
    })
}

/// Live multi-GPU adaptive budget & hysteresis watermarks (in bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdaptiveBudget {
    admit_line: u64,
    evict_line: u64,
    hard_line: u64,
    bar_cap: u64,
    card_cap: u64,
    tex_pressured: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromoteTier {
    Bar,
    DefaultCard,
    Sysmem,
}

/// Whether Phase 9 adaptive VRAM may evict cold pinned BAR/Card windows (held only
/// by unused descriptor slots) when BAR or VRAM is near full and hotter active
/// sysmem windows are waiting (`VICTORY_ADAPTIVE_VRAM_SWAP=0`: disabled).
fn adaptive_vram_swap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ADAPTIVE_VRAM_SWAP").is_none_or(|v| v != "0"))
}

/// Selects oldest-used cold pinned BAR/Card windows to unpin and evict within
/// `(max_count, max_bytes)` so hot sysmem buffers can claim GDDR7 BAR space.
fn select_cold_pinned_evictions(
    mut cold_pinned: Vec<((u64, u64), u64)>,
    max_count: usize,
    max_bytes: u64,
) -> Vec<(u64, u64, bool)> {
    cold_pinned.sort_unstable_by_key(|&(_, used)| used);
    let mut out = Vec::new();
    let mut bytes = 0u64;
    for (k, _) in cold_pinned {
        if out.len() >= max_count {
            break;
        }
        if !out.is_empty() && bytes.saturating_add(k.1) > max_bytes {
            continue;
        }
        bytes = bytes.saturating_add(k.1);
        out.push((k.0, k.1, true));
        if bytes >= max_bytes {
            break;
        }
    }
    out
}

/// Computes smooth budget-proportional admission/eviction watermarks and BAR/DEFAULT caps
/// across 8/12/16/24/32 GB discrete GPUs with a 3.5% hysteresis deadband and automatic
/// texture-streaming / host-RAM pressure backoff.
fn compute_adaptive_budget(
    budget: u64,
    mapped_bar: bool,
    tex_pressured: bool,
    host_pressured: bool,
    kept: u64,
    room_cap: u64,
    bar_override_mb: Option<u64>,
    card_override_mb: Option<u64>,
) -> AdaptiveBudget {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let budget_gib = budget / GIB;
    if budget < 7 * GIB {
        return AdaptiveBudget {
            admit_line: 0,
            evict_line: 0,
            hard_line: 0,
            bar_cap: 0,
            card_cap: 0,
            tex_pressured,
        };
    }
    // Smooth admit percentage in permille (1000 = 100%) scaling across 8/12/16/24/32 GB GPUs:
    // ~86.0% at <=9 GiB, ~88.5% at 10-12 GiB (RTX 5070), ~91.0% at 15-16 GiB,
    // ~92.5% at 22-24 GiB, ~94.0% at >=28 GiB (RTX 5090).
    let base_admit_pm: u64 = if budget_gib >= 28 {
        940
    } else if budget_gib >= 20 {
        925
    } else if budget_gib >= 14 {
        910
    } else if budget_gib >= 10 {
        885
    } else {
        860
    };
    let backoff_pm: u64 = if tex_pressured { 35 } else { 0 } + if host_pressured { 20 } else { 0 };
    let admit_pm = base_admit_pm.saturating_sub(backoff_pm).max(760);
    // Keep `evict_pm` anchored above `base_admit_pm` (only gently lowered by 1% on texture
    // pressure) so transient `tex_pressure` pauses promotions without triggering an
    // evict/re-promote oscillation loop.
    let evict_backoff_pm: u64 = if tex_pressured { 10 } else { 0 } + if host_pressured { 10 } else { 0 };
    let evict_pm = (base_admit_pm + 40).saturating_sub(evict_backoff_pm).max(admit_pm + 35).min(965);
    let hard_pm = (evict_pm + 20).min(975);

    let pct_of = |pm: u64| budget / 1000 * pm;
    let floor_pm = admit_pm.saturating_sub(50).max(740);
    let admit_line = pct_of(admit_pm)
        .saturating_sub(kept)
        .min(room_cap.max(pct_of(floor_pm)))
        .max(pct_of(floor_pm));
    let evict_line = pct_of(evict_pm).max(admit_line.saturating_add(256 * MIB));
    let hard_line = pct_of(hard_pm).max(evict_line.saturating_add(128 * MIB));

    // Tier 1 BAR cap (NVAPI / GPU_UPLOAD CPU-visible VRAM): keep 26% on <=12 GiB GPUs
    // (avoids triggering `tex_pressure` on RTX 5070) and scale smoothly up to 34% on
    // >=20 GiB GPUs (RTX 5090 32 GB), clamped [1.5 GiB, 11 GiB].
    let bar_pct: u64 = if budget_gib >= 20 {
        34
    } else if budget_gib >= 14 {
        30
    } else {
        26
    };
    let bar_cap = if !mapped_bar {
        0
    } else if let Some(mb) = bar_override_mb {
        mb << 20
    } else {
        (budget * bar_pct / 100).clamp(1536 * MIB, 11264 * MIB)
    };

    // Tier 2 local DEFAULT VRAM cap (with VirtualAlloc CpuBacking):
    // Enabled even when BAR is active as overflow for low-CPU-dirty GPU-read windows,
    // strictly gated by live `effective + size <= admit_line`.
    let card_cap = if let Some(mb) = card_override_mb {
        mb << 20
    } else if mapped_bar {
        (budget * 24 / 100).clamp(1024 * MIB, 16384 * MIB)
    } else {
        (budget * 40 / 100).clamp(1024 * MIB, 16384 * MIB)
    };

    AdaptiveBudget {
        admit_line,
        evict_line,
        hard_line,
        bar_cap,
        card_cap,
        tex_pressured,
    }
}

/// Classifies a hot sysmem `LOOSE` window into Tier 1 BAR, Tier 2 local DEFAULT VRAM,
/// or Tier 3 sysmem based on access frequency, CPU dirty rate, size, and headroom.
fn classify_promote_tier(
    len: u64,
    gpu_hits: u32,
    dirty_updates: u32,
    dirty_bytes: u64,
    bar_room: bool,
    card_room: bool,
) -> PromoteTier {
    if gpu_hits < 3 {
        return PromoteTier::Sysmem;
    }
    if bar_room {
        return PromoteTier::Bar;
    }
    if card_room {
        let hits = u64::from(gpu_hits.max(1));
        let updates = u64::from(dirty_updates);
        let dirty_per_hit = dirty_bytes / hits;
        let low_dirty = updates == 0
            || (updates * 4 <= hits
                && dirty_per_hit <= 64 * 1024
                && dirty_bytes <= len.saturating_mul(2));
        if low_dirty {
            return PromoteTier::DefaultCard;
        }
    }
    PromoteTier::Sysmem
}

/// Priority score for promotion: maximizes PCIe bandwidth saved per descriptor rebind
/// while deprioritizing frequently dirtied buffers.
fn promote_priority_score(len: u64, gpu_hits: u32, dirty_updates: u32) -> u64 {
    let kb = (len >> 10).max(1);
    let hits = u64::from(gpu_hits.min(100_000));
    let penalty = 1 + u64::from(dirty_updates).saturating_mul(4);
    hits.saturating_mul(kb) / penalty
}

/// Tracks whether bindless texture streaming (`HEAP_TEXTURES_FULL`) stalled in the last 2 seconds.
fn texture_streaming_pressured(now: u64) -> bool {
    static PREV_FULL: AtomicU64 = AtomicU64::new(0);
    static PRESSURE_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
    let cur = crate::draw::HEAP_TEXTURES_FULL.load(Ordering::Relaxed);
    let prev = PREV_FULL.swap(cur, Ordering::Relaxed);
    if cur > prev {
        PRESSURE_UNTIL_MS.fetch_max(now.saturating_add(2_000), Ordering::Relaxed);
    }
    now < PRESSURE_UNTIL_MS.load(Ordering::Relaxed)
}

fn bar_override_mb() -> Option<u64> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

fn card_override_mb() -> Option<u64> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

fn live_adaptive_budget(now: u64) -> Option<(AdaptiveBudget, u64, u64)> {
    let h = host()?;
    let [budget, used, ..] = h.video_memory()?;
    let mapped_bar = h.mapped_card_memory() || h.nvapi_window_memory();
    let tex_p = texture_streaming_pressured(now);
    let host_p = crate::residency::pressured();
    let effective = used.saturating_sub(
        crate::pool::texture_room().saturating_add(crate::tiles::free_bytes()),
    );
    let policy = compute_adaptive_budget(
        budget,
        mapped_bar,
        tex_p,
        host_p,
        card_room_kept() + crate::resource::targets_room_kept(),
        crate::resource::room_line(budget),
        bar_override_mb(),
        card_override_mb(),
    );
    Some((policy, budget, effective))
}

fn window_card_most() -> u64 {
    if let Some(mb) = card_override_mb() {
        return mb << 20;
    }
    if adaptive_vram_on()
        && let Some((policy, _, _)) = live_adaptive_budget(crate::host::now_ms())
    {
        return policy.card_cap;
    }
    static BASE_BUDGET: std::sync::OnceLock<(bool, Option<u64>)> = std::sync::OnceLock::new();
    let (mapped, budget) = *BASE_BUDGET.get_or_init(|| {
        let mapped = host().is_some_and(|h| h.mapped_card_memory() || h.nvapi_window_memory());
        let budget = host().and_then(|h| h.video_memory()).map(|[b, ..]| b);
        (mapped, budget)
    });
    if mapped {
        return 0;
    }
    let mb = match budget.map(|b| b >> 20) {
        Some(mb) if (10 * 1024..=12 * 1024).contains(&mb) && active_card_windows() => 1664,
        _ => default_window_card_mb(budget),
    };
    mb << 20
}

fn default_window_card_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 20 * 1024 => 5120,
        Some(mb) if mb > 12 * 1024 => 2560,
        Some(mb) if mb >= 10 * 1024 => 1280,
        Some(mb) if mb >= 8 * 1024 => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

fn default_window_bar_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 20 * 1024 => 5120,
        Some(mb) if mb > 12 * 1024 => 3072,
        Some(mb) if mb >= 10 * 1024 => 2432,
        Some(mb) if mb >= 8 * 1024 => 1792,
        _ => 0,
    }
}

fn default_window_card_percent(budget: u64, mapped_bar: bool) -> u64 {
    match budget >> 20 {
        mb if mb >= 20 * 1024 => 91,
        mb if mb > 12 * 1024 => 90,
        mb if mb >= 10 * 1024 && mapped_bar => 90,
        mb if mb >= 10 * 1024 => 84,
        _ if mapped_bar => 88,
        _ => 80,
    }
}

fn window_card_percent(budget: u64, mapped_bar: bool) -> u64 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    SET.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|percent| percent.clamp(50, 97))
    })
    .unwrap_or_else(|| {
        let mb = budget >> 20;
        if mapped_bar
            && (10 * 1024..=12 * 1024).contains(&mb)
            && host().is_some_and(|h| h.nvapi_window_memory())
        {
            // With active rebalancer + same-cell subsumed-tail pruning freeing
            // ~1.4-1.7 GB of overlapping tails, 87% keeps nvidia-smi fb at ~11.2 GB
            // (zero texture thrash) while cutting PCIe rx -727 MB/s and raising 1% low.
            if active_card_windows() { 87 } else { 83 }
        } else if !mapped_bar && (10 * 1024..=12 * 1024).contains(&mb) && active_card_windows() {
            85
        } else {
            default_window_card_percent(budget, mapped_bar)
        }
    })
}

fn window_line(budget: u64, percent: u64, kept: u64, cap: u64) -> u64 {
    let share = |pct: u64| budget / 100 * pct;
    let floor = if percent >= 90 { 86 } else { percent.min(80) };
    share(percent).saturating_sub(kept).min(cap).max(share(floor))
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; unset
/// follows [`default_window_bar_mb`] when `D3D12_HEAP_TYPE_GPU_UPLOAD` is
/// supported, `0` disables): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no
/// CPU's side, no copy to send and no list of changes, unlike
/// [`window_card_most`]. The CPU only writes them, as no shader is declared to
/// write a window; if one were, its snapshot and compare would read through the
/// bus, right but slow. In a captured frame the lists take 26 ms of the card
/// instead of 29, the frame 32 instead of 36; filling them costs the CPU what
/// it did, while shrinking `NON_LOCAL` shared memory by the windows' size.
fn window_mapped_most() -> u64 {
    if let Some(mb) = bar_override_mb() {
        return mb << 20;
    }
    if adaptive_vram_on()
        && let Some((policy, _, _)) = live_adaptive_budget(crate::host::now_ms())
    {
        return policy.bar_cap;
    }
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = {
            let Some(h) = host().filter(|h| h.mapped_card_memory() || h.nvapi_window_memory()) else {
                return 0;
            };
            let budget = h.video_memory().map(|[b, ..]| b);
            if h.nvapi_window_memory()
                && budget.is_some_and(|b| (b >> 20) >= 10 * 1024 && (b >> 20) <= 12 * 1024)
            {
                if active_card_windows() { 2048 } else { 1664 }
            } else {
                default_window_bar_mb(budget)
            }
        };
        tracing::info!(windows_bar_mb = mb, "card BAR budget for title allocator windows (VICTORY_WINDOWS_BAR_MB)");
        mb << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]). Returns `(buffer, data, read_only)`.
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    let host = host()?;
    let most = if adaptive_vram_on() {
        if let Some((policy, _, effective)) = live_adaptive_budget(crate::host::now_ms()) {
            if policy.bar_cap == 0 || effective.saturating_add(size) > policy.admit_line {
                return None;
            }
            policy.bar_cap
        } else {
            return None;
        }
    } else {
        let most = window_mapped_most();
        if most == 0 {
            return None;
        }
        if let Some([budget, used, ..]) = host.video_memory() {
            let effective = used.saturating_sub(crate::pool::texture_room().saturating_add(crate::tiles::free_bytes()));
            let line = window_line(
                budget,
                window_card_percent(budget, true),
                card_room_kept() + crate::resource::targets_room_kept(),
                crate::resource::room_line(budget),
            );
            if effective + size > line {
                return None;
            }
        }
        most
    };
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_window_buffer(size);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let most = if adaptive_vram_on() {
        let (policy, _, effective) = live_adaptive_budget(crate::host::now_ms())?;
        if policy.card_cap == 0 || effective.saturating_add(size) > policy.admit_line {
            return None;
        }
        policy.card_cap
    } else {
        let most = window_card_most();
        if most == 0 {
            return None;
        }
        if let Some([budget, used, ..]) = host.video_memory() {
            let effective = used.saturating_sub(crate::pool::texture_room().saturating_add(crate::tiles::free_bytes()));
            let line = window_line(
                budget,
                window_card_percent(budget, false),
                card_room_kept() + crate::resource::targets_room_kept(),
                crate::resource::room_line(budget),
            );
            if effective + size > line {
                return None;
            }
        }
        most
    };
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

mod parts;
pub(crate) mod elide;
#[allow(unused_imports)]
pub(crate) use parts::{PARTS, SKIP_CHECKED, card_dirty, card_part_runs, fetch_parts};

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).at.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Non-temporal streaming copy into Write-Combined (`D3D12_HEAP_TYPE_UPLOAD`)
/// memory. Avoids polluting Zen 4 / 3D V-Cache L3 (`96 MB` on `7800X3D`) with
/// single-use upload streams (`34+ MB/frame`) via `_MM_HINT_NTA` + `VMOVNTDQ`.
///
/// # Safety
/// `src..src+len` and `dst..dst+len` must be valid, readable/writable, non-overlapping ranges.
#[inline]
pub(crate) unsafe fn copy_wc_slice(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 256 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: `avx` verified above; caller guarantees valid non-overlapping ranges.
            unsafe { copy_wc_avx(src, dst, len) };
            return;
        }
    }
    // SAFETY: caller's ranges.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn copy_wc_avx(mut src: *const u8, mut dst: *mut u8, mut len: usize) {
    use std::arch::x86_64::{
        _MM_HINT_NTA, _mm_prefetch, _mm256_loadu_si256, _mm256_stream_si256,
    };
    let mis = (dst as usize) & 31;
    if mis != 0 {
        let head = (32 - mis).min(len);
        // SAFETY: `head <= len`, non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head);
            dst = dst.add(head);
        }
        len -= head;
    }
    while len >= 128 {
        // SAFETY: `len >= 128`, `dst` is 32-byte aligned, `_mm_prefetch` never faults on x86_64.
        unsafe {
            _mm_prefetch(src.wrapping_add(256).cast::<i8>(), _MM_HINT_NTA);
            _mm_prefetch(src.wrapping_add(320).cast::<i8>(), _MM_HINT_NTA);
            let v0 = _mm256_loadu_si256(src.cast());
            let v1 = _mm256_loadu_si256(src.add(32).cast());
            let v2 = _mm256_loadu_si256(src.add(64).cast());
            let v3 = _mm256_loadu_si256(src.add(96).cast());
            _mm256_stream_si256(dst.cast(), v0);
            _mm256_stream_si256(dst.add(32).cast(), v1);
            _mm256_stream_si256(dst.add(64).cast(), v2);
            _mm256_stream_si256(dst.add(96).cast(), v3);
            src = src.add(128);
            dst = dst.add(128);
        }
        len -= 128;
    }
    while len >= 32 {
        // SAFETY: `len >= 32` and `dst` is 32-byte aligned.
        unsafe {
            let v0 = _mm256_loadu_si256(src.cast());
            _mm256_stream_si256(dst.cast(), v0);
            src = src.add(32);
            dst = dst.add(32);
        }
        len -= 32;
    }
    if len > 0 {
        // SAFETY: tail `< 32` bytes inside caller's range.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

#[inline]
pub(crate) fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` is baseline SSE on all x86_64 CPUs.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// Copies of memory using non-temporal AVX streaming stores (`VMOVNTDQ` +
/// `SFENCE`) into Write-Combined `UPLOAD` memory so streaming sends do not
/// evict L3 / 3D V-Cache lines.
#[cfg(test)]
pub(crate) fn copy_all_wc(copies: Vec<(usize, usize, usize)>) {
    if copies.is_empty() {
        return;
    }
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes >= 256 << 10 || (copies.len() >= 16 && bytes >= 64 << 10) {
        wide(copy_jobs_sized(copies, 128 << 10, true));
        return;
    }
    let mut streamed = false;
    for (src, dst, len) in copies {
        streamed |= len >= 256;
        // SAFETY: the caller's ranges.
        unsafe { copy_wc_slice(src as *const u8, dst as *mut u8, len) };
    }
    if streamed {
        wc_sfence();
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        if !shadow.has_pending.load(Ordering::Acquire) {
            shadow.copy(from, to);
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    joined_with_gap(ranges, 0)
}

/// Ranges in order, coalescing adjacent runs separated by at most `gap` bytes.
fn joined_with_gap(mut ranges: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if ranges.len() < 2 {
        return ranges;
    }
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut last = 0;
    for index in 1..ranges.len() {
        let (from, to) = ranges[index];
        if from <= ranges[last].1.saturating_add(gap) {
            ranges[last].1 = ranges[last].1.max(to);
        } else {
            last += 1;
            ranges[last] = (from, to);
        }
    }
    ranges.truncate(last + 1);
    ranges
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    runs.dedup_by(|next, previous| {
        if next.first > previous.first + previous.pieces {
            return false;
        }
        previous.pieces = previous.pieces.max(next.first + next.pieces - previous.first);
        previous.to = previous.to.max(next.to);
        true
    });
    runs
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

/// Pieces of `ranges` as sorted disjoint runs (`from`/`to` are piece-aligned
/// bounds, unused by sync rehash passes).
fn card_piece_runs_of(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let first_base = start / PIECE;
    let total_pieces = (start + len - 1) / PIECE - first_base + 1;
    let words = total_pieces.div_ceil(64);
    let mut bits = vec![0u64; words];
    for &(a, b) in ranges {
        let to = b.min(len);
        if to == 0 {
            continue;
        }
        let from = a.min(to - 1);
        let p0 = (start + from) / PIECE - first_base;
        let p1 = (start + to - 1) / PIECE - first_base;
        if p0 == p1 {
            bits[p0 / 64] |= 1u64 << (p0 & 63);
        } else {
            let w0 = p0 / 64;
            let w1 = p1 / 64;
            if w0 == w1 {
                let count = p1 - p0 + 1;
                let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << (p0 & 63) };
                bits[w0] |= mask;
            } else {
                bits[w0] |= u64::MAX << (p0 & 63);
                for w in &mut bits[w0 + 1..w1] {
                    *w = u64::MAX;
                }
                let tail = (p1 & 63) + 1;
                bits[w1] |= if tail == 64 { u64::MAX } else { (1u64 << tail) - 1 };
            }
        }
    }
    let skew = (start % PIECE) as u32;
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let emit = |out: &mut Vec<CardSpan>, s: usize, end: usize| {
        let (lo, _) = piece_at(start, len, s);
        let (_, hi) = piece_at(start, len, end - 1);
        out.push(CardSpan {
            from: lo as u32,
            to: hi as u32,
            first: s as u32,
            pieces: (end - s) as u32,
            skew,
        });
    };
    for (wi, &word) in bits.iter().enumerate() {
        let base = wi * 64;
        if word == 0 {
            if let Some(s) = run_start.take() {
                emit(&mut out, s, base);
            }
            continue;
        }
        if word == u64::MAX {
            if run_start.is_none() {
                run_start = Some(base);
            }
            continue;
        }
        let mut rem = word;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            let ones = (rem >> tz).trailing_ones() as usize;
            let seg_lo = base + tz;
            let seg_hi = seg_lo + ones;
            match run_start {
                Some(s) if seg_lo == base => {
                    if seg_hi < base + 64 {
                        emit(&mut out, s, seg_hi);
                        run_start = None;
                    }
                }
                Some(s) => {
                    emit(&mut out, s, base);
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                        run_start = None;
                    }
                }
                None => {
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                    }
                }
            }
            if tz + ones >= 64 {
                break;
            }
            rem &= u64::MAX << (tz + ones);
        }
    }
    if let Some(s) = run_start {
        emit(&mut out, s, total_pieces);
    }
    out
}

#[cfg(test)]
mod card_tests {
    use super::{
        CardSpan, PIECE, card_hashed_of, card_piece_of, card_piece_runs_of, card_span_of, joined,
        joined_piece_runs, joined_with_gap,
    };

    #[test]
    fn card_piece_runs_bitset_matches_joined_piece_runs() {
        let check = |start: usize, len: usize, ranges: &[(usize, usize)]| {
            let want: Vec<(u32, u32)> = joined_piece_runs(
                ranges
                    .iter()
                    .filter_map(|&(a, b)| {
                        let to = b.min(len);
                        (to > 0).then(|| card_span_of(start, a.min(to - 1), to))
                    })
                    .collect(),
            )
            .into_iter()
            .map(|s| (s.first, s.pieces))
            .collect();
            let got: Vec<(u32, u32)> = card_piece_runs_of(start, len, ranges)
                .into_iter()
                .map(|s| (s.first, s.pieces))
                .collect();
            assert_eq!(got, want, "start={start:#x} len={len:#x} ranges={ranges:?}");
        };
        let start = 0x1000_1234usize;
        let len = PIECE * 200 + 777;
        check(
            start,
            len,
            &[
                (0, 16),
                (PIECE * 63 - 10, PIECE * 65 + 20),
                (PIECE * 66, PIECE * 135),
                (PIECE * 199, len + 1024),
                (PIECE * 3, PIECE * 3 + 4),
                (PIECE * 4, PIECE * 4 + 4),
                (PIECE * 3 + 12, PIECE * 3 + 16),
            ],
        );
        assert!(card_piece_runs_of(start, len, &[]).is_empty());
        assert!(card_piece_runs_of(start, 0, &[(0, 16)]).is_empty());
        assert!(card_piece_runs_of(start, len, &[(0, 0), (16, 0)]).is_empty());
        check(0x2000_0000, PIECE * 128, &[(0, PIECE * 64), (PIECE * 127, PIECE * 128)]);
        check(0x2000_0000, PIECE * 64, &[(0, PIECE * 64)]);
        check(0x2000_0000, PIECE * 64, &[(PIECE * 10, PIECE * 5), (PIECE * 90, PIECE * 99), (0, 0)]);
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
        assert_eq!(
            joined_with_gap(vec![(0, 192), (256, 448), (512, 704), (1500, 1600)], 512),
            [(0, 704), (1500, 1600)]
        );
        assert_eq!(
            joined_with_gap(vec![(0, 64), (576, 640), (1153, 1200)], 512),
            [(0, 640), (1153, 1200)]
        );
    }

    /// A piece looks only at the joined ranges from the first that ends
    /// past its start, and finds the parts the full search finds.
    #[test]
    fn a_piece_finds_its_parts_from_the_first_range_that_reaches_it() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        for _ in 0..2000 {
            let ranges: Vec<(usize, usize)> = (0..next(12))
                .map(|_| {
                    let from = next(200);
                    (from, from + next(24))
                })
                .collect();
            let skip = joined(ranges.clone());
            let lo = next(200);
            let hi = lo + 1 + next(40);
            let near = &skip[skip.partition_point(|&(_, end)| end <= lo)..];
            let mut parts = Vec::new();
            super::for_outside(lo, hi, near.iter().copied(), |a, b| parts.push((a, b)));
            let all = ranges.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            assert_eq!(parts, super::outside(lo, hi, all), "{ranges:?} around {lo}..{hi}");
            assert_eq!(near.first().is_none_or(|&(start, _)| start >= hi), parts == [(lo, hi)]);
        }
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    for_outside(from, to, skip, |a, b| out.push((a, b)));
    out
}

/// Visits the parts of `[from, to)` outside ranges sorted by their start.
fn for_outside(
    from: usize,
    to: usize,
    skip: impl IntoIterator<Item = (usize, usize)>,
    mut part: impl FnMut(usize, usize),
) {
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            part(at, a);
        }
        at = at.max(b);
    }
    if at < to {
        part(at, to);
    }
}

/// Drops empty intervals and merges overlapping or touching intervals in-place
/// (provenance: DoubleGhosty/cool_fox 5c2570ce8 PR #195, GPL-3.0-or-later).
fn coalesce_ranges(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|&(a, b)| a < b);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (a, b) = ranges[read];
        if a <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(b);
        } else {
            write += 1;
            ranges[write] = (a, b);
        }
    }
    ranges.truncate(write + 1);
}

/// Emits `[from, to)` minus pre-coalesced `skip` intervals, shifted by `-from`, into `out`
/// (provenance: DoubleGhosty/cool_fox 5c2570ce8 PR #195, GPL-3.0-or-later).
fn outside_into(from: usize, to: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut at = from;
    for &(a, b) in &skip[skip.partition_point(|&(_, b)| b <= from)..] {
        if a >= to {
            break;
        }
        if a > at {
            out.push((at - from, a - from));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at - from, to - from));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, Shadow, first_difference, last_difference};

    #[test]
    fn parallel_compare_includes_the_first_partial_piece() {
        const LEN: usize = 48 << 20;
        const START: u64 = 0x0012_3456_8000;
        let before = vec![0u8; LEN];
        let mut data = before.clone();
        let changed = [0, PIECE - 1, 3 << 20, 20 << 20, 40 << 20, LEN - 1];
        for at in changed {
            data[at] = 1;
        }

        // The compare reads the copy directly, so it needs no D3D12 device.
        let shadow = Shadow::unbacked(START, data.as_mut_ptr(), LEN as u64, false);
        let found = shadow.differing(0, LEN, &before);
        for at in changed {
            assert!(
                found.iter().any(|&(start, len)| (start..start + len).contains(&at)),
                "missed change at {at:#x}"
            );
        }
        for (start, len) in found {
            assert!(changed.iter().any(|at| (start..start + len).contains(at)));
            let end = start + len;
            assert!(end == LEN || (START as usize + end).is_multiple_of(PIECE));
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Clone, Copy)]
struct ScopedWork(*const (dyn Fn(usize, usize) + Sync));

// SAFETY: `wide_each_scoped` keeps the borrowed closure alive until every
// helper has left `run_scoped_helper` (`scoped_running == 0`) and `scoped` is `None`.
unsafe impl Send for ScopedWork {}

struct ScopedTask {
    work: ScopedWork,
    len: usize,
    grain: usize,
    chunks: usize,
    panicked: bool,
}

struct WorkQueue {
    jobs: std::collections::VecDeque<Job>,
    scoped: Option<ScopedTask>,
    scoped_waiting: bool,
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    queue: Mutex<WorkQueue>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    /// How many queued `Job`s there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// Unclaimed chunks of the active scoped task (> 0 while work remains).
    scoped_rem: std::sync::atomic::AtomicIsize,
    /// Helpers currently executing the active scoped task.
    scoped_running: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VICTORY_WAIT_SPIN` (or `VICTORY_WIDE_SPIN`) microseconds
/// at most (0 by default): asleep, a thread is woken in 50 us and more, ~100 times a frame.
pub(crate) fn wait_spin() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WAIT_SPIN")
            .ok()
            .or_else(|| std::env::var("VICTORY_WIDE_SPIN").ok())
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

pub(crate) fn spin(there: impl Fn() -> bool) {
    let most = wait_spin();
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`] (`VICTORY_WIDE_THREADS`, clamped `1..=16`).
fn wide_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("VICTORY_WIDE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 2).clamp(2, 12))
            .clamp(1, 16)
    })
}

fn run_scoped_helper(workers: &Workers, work: ScopedWork, len: usize, grain: usize, chunks: usize) {
    let _working = crate::timeline::span("a scoped job for another thread");
    let mut panicked = false;
    loop {
        let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
        if prev <= 0 {
            break;
        }
        let chunk_idx = chunks - prev as usize;
        let lo = chunk_idx * grain;
        let hi = (lo + grain).min(len);
        // SAFETY: counted in `scoped_running`, so `wide_each_scoped` has not returned.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(lo, hi) }));
        if ran.is_err() {
            panicked = true;
            break;
        }
    }
    if panicked {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = q.scoped.as_mut() {
            s.panicked = true;
        }
    }
    if workers.scoped_running.fetch_sub(1, Ordering::AcqRel) == 1 {
        let q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped_waiting {
            workers.idle.notify_all();
        }
    }
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        queue: Mutex::new(WorkQueue {
            jobs: std::collections::VecDeque::new(),
            scoped: None,
            scoped_waiting: false,
        }),
        more: std::sync::Condvar::new(),
        idle: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        scoped_rem: std::sync::atomic::AtomicIsize::new(0),
        scoped_running: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                enum Pick {
                    Job(Job),
                    Scoped(ScopedWork, usize, usize, usize),
                }
                loop {
                    let pick = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| {
                            workers.there.load(Ordering::Acquire) > 0
                                || workers.scoped_rem.load(Ordering::Acquire) > 0
                        });
                        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(ref s) = q.scoped
                                && workers.scoped_rem.load(Ordering::Relaxed) > 0
                            {
                                let pick = Pick::Scoped(s.work, s.len, s.grain, s.chunks);
                                workers.scoped_running.fetch_add(1, Ordering::AcqRel);
                                break pick;
                            }
                            if let Some(job) = q.jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break Pick::Job(job);
                            }
                            q = workers.more.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    priority.keep();
                    match pick {
                        Pick::Scoped(work, len, grain, chunks) => {
                            run_scoped_helper(workers, work, len, grain, chunks);
                        }
                        Pick::Job(job) => {
                            let _working = crate::timeline::span("a job for another thread");
                            job();
                        }
                    }
                }
            });
        }
    });
    workers
}

struct WideWait {
    remaining: std::sync::atomic::AtomicUsize,
    lock: Mutex<()>,
    done: std::sync::Condvar,
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    let mut iter = jobs.into_iter();
    let local = iter.next().expect("jobs len >= 2");
    let rest_len = iter.len();
    let left = Arc::new(WideWait {
        remaining: std::sync::atomic::AtomicUsize::new(rest_len),
        lock: Mutex::new(()),
        done: std::sync::Condvar::new(),
    });
    {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        workers.there.fetch_add(rest_len, Ordering::AcqRel);
        for job in iter {
            let left = left.clone();
            q.jobs.push_back(Box::new(move || {
                job();
                if left.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let _g = left.lock.lock().unwrap_or_else(|e| e.into_inner());
                    left.done.notify_one();
                }
            }));
        }
    }
    if rest_len < wide_threads() {
        (0..rest_len).for_each(|_| workers.more.notify_one());
    } else {
        workers.more.notify_all();
    }
    local();
    loop {
        let job = workers.queue.lock().unwrap_or_else(|e| e.into_inner()).jobs.pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    spin(|| left.remaining.load(Ordering::Acquire) == 0);
    if left.remaining.load(Ordering::Acquire) > 0 {
        let mut g = left.lock.lock().unwrap_or_else(|e| e.into_inner());
        while left.remaining.load(Ordering::Acquire) > 0 {
            g = left.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Zero-allocation scoped parallel chunked iteration over `0..len` in steps
/// of `grain`, running on the persistent `victory-wide` helpers and this thread.
/// Shares `workers.queue` directly (1 lock on entry, 0 locks on exit for
/// non-last helpers, 0 heap allocations). Falls back inline if nested.
pub(crate) fn wide_each_scoped(len: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let grain = grain.max(1);
    if len == 0 {
        return;
    }
    if len <= grain || wide_threads() == 0 {
        f(0, len);
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // SAFETY: erased lifetime is strictly bounded by `q.scoped = None` after
    // `scoped_running == 0` below before this function returns or unwinds.
    let work = ScopedWork(unsafe {
        std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const (dyn Fn(usize, usize) + Sync + 'static)>(f)
    });
    let chunks = len.div_ceil(grain);
    let claimed = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped.is_some() {
            false
        } else {
            q.scoped = Some(ScopedTask {
                work,
                len,
                grain,
                chunks,
                panicked: false,
            });
            q.scoped_waiting = false;
            workers.scoped_rem.store(chunks as isize, Ordering::Release);
            true
        }
    };
    if !claimed {
        let mut lo = 0;
        while lo < len {
            let hi = (lo + grain).min(len);
            f(lo, hi);
            lo = hi;
        }
        return;
    }
    let wake = (chunks - 1).min(wide_threads());
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
            if prev <= 0 {
                break;
            }
            let chunk_idx = chunks - prev as usize;
            let lo = chunk_idx * grain;
            f(lo, (lo + grain).min(len));
        }
    }));
    workers.scoped_rem.store(0, Ordering::Release);
    spin(|| workers.scoped_running.load(Ordering::Acquire) == 0);
    let panicked = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if workers.scoped_running.load(Ordering::Acquire) > 0 {
            q.scoped_waiting = true;
            while workers.scoped_running.load(Ordering::Acquire) > 0 {
                q = workers.idle.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.scoped_waiting = false;
        }
        q.scoped.take().is_some_and(|s| s.panicked)
    };
    if let Err(panic) = ran {
        std::panic::resume_unwind(panic);
    }
    assert!(!panicked, "a scoped wide job panicked");
}

/// Stripes of [`Shadow::merging`], indexed by 64 KiB title page (`page % 64`)
/// and always locked in ascending stripe order so landings and under-flight
/// merges in different parts of a large buffer do not block one another
/// (provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
const MERGE_STRIPES: usize = 64;

#[allow(dead_code)]
enum MergeReadGuard<'a> {
    None,
    One(std::sync::RwLockReadGuard<'a, ()>),
    Many(Vec<std::sync::RwLockReadGuard<'a, ()>>),
}

#[allow(dead_code)]
enum MergeWriteGuard<'a> {
    None,
    One(std::sync::RwLockWriteGuard<'a, ()>),
    Many(Vec<std::sync::RwLockWriteGuard<'a, ()>>),
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
/// Returns as soon as all `n` items have completed (`Ordering::AcqRel`),
/// without waiting on late-waking helper threads that claimed no item
/// (provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if n == 0 {
        return;
    }
    if n == 1 {
        work(0);
        return;
    }
    let helpers = wide_threads().min(n - 1);
    if helpers == 0 {
        for i in 0..n {
            work(i);
        }
        return;
    }
    struct Shared {
        next: std::sync::atomic::AtomicUsize,
        completed: std::sync::atomic::AtomicUsize,
        done: Mutex<bool>,
        cv: std::sync::Condvar,
    }
    let shared = Arc::new(Shared {
        next: std::sync::atomic::AtomicUsize::new(0),
        completed: std::sync::atomic::AtomicUsize::new(0),
        done: Mutex::new(false),
        cv: std::sync::Condvar::new(),
    });
    let work = Arc::new(work);
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        workers.there.fetch_add(helpers, Ordering::AcqRel);
        for _ in 0..helpers {
            let (shared, work) = (shared.clone(), work.clone());
            q.jobs.push_back(Box::new(move || {
                loop {
                    let i = shared.next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                    if shared.completed.fetch_add(1, Ordering::AcqRel) + 1 == n {
                        *shared.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        shared.cv.notify_all();
                    }
                }
            }));
        }
    }
    if helpers >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..helpers).for_each(|_| workers.more.notify_one());
    }
    loop {
        let i = shared.next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        work(i);
        if shared.completed.fetch_add(1, Ordering::AcqRel) + 1 == n {
            *shared.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
            shared.cv.notify_all();
        }
    }
    if shared.completed.load(Ordering::Acquire) == n {
        return;
    }
    let began = std::time::Instant::now();
    while shared.completed.load(Ordering::Acquire) < n && began.elapsed().as_micros() < 35 {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
    if shared.completed.load(Ordering::Acquire) == n {
        return;
    }
    let mut done = shared.done.lock().unwrap_or_else(|e| e.into_inner());
    while !*done && shared.completed.load(Ordering::Acquire) < n {
        done = shared.cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// Claims adjacent jobs together to keep small refreshes from contending
/// on one atomic for each range. Long or uneven jobs can still claim one.
pub(crate) fn wide_ranges(n: usize, grain: usize, work: impl Fn(std::ops::Range<usize>) + Send + Sync + 'static) {
    if n == 0 {
        return;
    }
    let grain = grain.max(1);
    if n <= grain {
        work(0..n);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n.div_ceil(grain));
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(grain, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i..i.saturating_add(grain).min(n));
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

#[cfg(test)]
mod wide_range_tests {
    use super::*;

    #[test]
    fn wide_each_scoped_visits_every_index_once_and_handles_nesting() {
        use std::sync::atomic::AtomicUsize;
        for &(len, grain) in &[(0, 1), (1, 1), (7, 8), (64, 1), (1000, 8), (1003, 13)] {
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            super::wide_each_scoped(len, grain, &|lo, hi| {
                for slot in &hits[lo..hi] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
            });
            for (i, slot) in hits.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 1, "len={len} grain={grain} index={i}");
            }
        }
        // Nested call inside an active scoped batch must fall back inline without deadlocking.
        let total = AtomicUsize::new(0);
        super::wide_each_scoped(32, 4, &|lo, hi| {
            super::wide_each_scoped(hi - lo, 2, &|a, b| {
                total.fetch_add(b - a, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 32);
    }

    #[test]
    fn grouped_work_visits_each_index_once() {
        for n in [0, 1, 7, 8, 9, 63, 64, 255, 513] {
            let counts = Arc::new((0..n).map(|_| std::sync::atomic::AtomicU8::new(0)).collect::<Vec<_>>());
            let shared = counts.clone();
            wide_ranges(n, 8, move |range| {
                for i in range {
                    shared[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1), "{n} jobs");
        }
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    copy_jobs_sized(copies, WIDE_JOB, false)
}

fn copy_jobs_sized(copies: Vec<(usize, usize, usize)>, chunk_bytes: usize, wc_stream: bool) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                if wc_stream {
                    let mut streamed = false;
                    for (src, dst, len) in group {
                        streamed |= len >= 256;
                        // SAFETY: the caller's non-overlapping ranges.
                        unsafe { copy_wc_slice(src as *const u8, dst as *mut u8, len) };
                    }
                    if streamed {
                        wc_sfence();
                    }
                } else {
                    for (src, dst, len) in group {
                        // SAFETY: the caller's ranges: a host copy's mapping and
                        // its snapshot, which do not overlap.
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                    }
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (chunk_bytes - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= chunk_bytes {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let wc_left = WC_LEFT.swap(0, Ordering::Relaxed) as f64 / (1 << 20) as f64 / frames;
    if wc_left > 0.0 {
        tracing::info!(
            "{wc_left:.1} MB declared written in write-combined memory per frame left on the card \
             (VICTORY_WC_NO_BACK, min {} KiB)",
            wc_no_back_min() >> 10
        );
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes; pages put in by mask, and
/// their words.
static MERGED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    crate::subrange::title_memory_write_combined(at, len);
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    crate::subrange::write_combined_freed(at, len);
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (coalesced across adjacent split sub-regions).
fn is_write_combined(start: u64, len: u64) -> bool {
    crate::subrange::is_write_combined(start, len)
}

pub(crate) use crate::gpu_ro::{
    GPU_RO_LEFT, gpu_readonly_freed, gpu_ro_check, gpu_ro_skip, is_gpu_readonly_range, overlaps_gpu_readonly,
    writable_subranges,
};

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory at least [`wc_no_back_min`] bytes large stays on
/// the card and is not compared, fetched and merged into title memory
/// (`VICTORY_WC_NO_BACK=0` turns it off; on by default).
fn wc_no_back() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_WC_NO_BACK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_none_or(|v| v != "0"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, default `1024` = 1 MiB so small
/// cutscene readback buffers still copy back cleanly while large write-combined
/// buffers stay on the card).
pub(crate) fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            .saturating_mul(1024)
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: resizable BAR) instead of
/// two sides (`VICTORY_WC_BAR=1`; off by default).
fn wc_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_BAR").is_some_and(|v| v == "1"))
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(at, title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    debug_assert_eq!(title.len(), held.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let prefix = ((4 - (at & 3)) & 3).min(n);
    if prefix > 0 && title[..prefix] != held[..prefix] {
        push(0, prefix);
    }
    let aligned_end = prefix + ((n - prefix) & !3);
    let mut i = prefix;
    while i + 256 <= aligned_end {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= aligned_end <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 32 <= aligned_end {
        // SAFETY: inside both slices (`i + 32 <= aligned_end <= n`).
        let same = unsafe {
            _mm256_cmpeq_epi32(
                _mm256_loadu_si256(title.as_ptr().add(i).cast()),
                _mm256_loadu_si256(held.as_ptr().add(i).cast()),
            )
        };
        let mut differ = !_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8;
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            differ &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i + 4 <= aligned_end {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    if aligned_end < n && title[aligned_end..n] != held[aligned_end..n] {
        push(aligned_end, n - aligned_end);
    }
    runs
}

/// (C3, from another-victory-fork 6f3ede5) `VICTORY_UNDER_FUSED=1`, default
/// off: [`Shadow::merge_under_writes`] puts the title's bytes into the CPU's
/// side of a copy in the card's memory as it compares, a block of 32 bytes
/// where one of its words differs.
fn under_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UNDER_FUSED").is_ok_and(|v| v.trim() == "1"))
}

/// Pages compared and put in in one pass ([`under_fused`]) since the start.
pub(crate) static MERGED_FUSED: AtomicU64 = AtomicU64::new(0);

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(at, title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    debug_assert_eq!(title.len(), held.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let prefix = ((4 - (at & 3)) & 3).min(n);
    if prefix > 0 && title[..prefix] != held[..prefix] {
        held[..prefix].copy_from_slice(&title[..prefix]);
        push(0, prefix);
    }
    let aligned_end = prefix + ((n - prefix) & !3);
    let mut i = prefix;
    while i + 256 <= aligned_end {
        let mut differ = 0u64;
        for k in 0..8 {
            let off = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= aligned_end <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(off).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(off).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(off).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 32 <= aligned_end {
        // SAFETY: inside both slices (`i + 32 <= aligned_end <= n`).
        let mut differ = unsafe {
            let now = _mm256_loadu_si256(title.as_ptr().add(i).cast());
            let old = _mm256_loadu_si256(held.as_ptr().add(i).cast());
            let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
            if block != 0 {
                _mm256_storeu_si256(held.as_mut_ptr().add(i).cast(), now);
            }
            block
        };
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            differ &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i + 4 <= aligned_end {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    if aligned_end < n && title[aligned_end..n] != held[aligned_end..n] {
        held[aligned_end..n].copy_from_slice(&title[aligned_end..n]);
        push(aligned_end, n - aligned_end);
    }
    runs
}

/// Applies one page chunk of [`Shadow::take`]: copies changed dwords from
/// `title` into `held` (or the whole slice when `whole`), returning the
/// changed byte runs relative to `0..title.len()`.
#[cfg(test)]
fn take_chunk(at: usize, title: &[u8], held: &mut [u8], whole: bool) -> Vec<(usize, usize)> {
    if whole {
        held.copy_from_slice(title);
        return if title.is_empty() { Vec::new() } else { vec![(0, title.len())] };
    }
    word_runs_put(at, title, held)
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = word_runs(at, title, merged);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        // Out of the journal's index before its memory goes.
        crate::watch::stamp_unregister(&self.stamp, self.start as usize, (self.start + self.len) as usize);
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        self.elide_gone();
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.window_bytes, Ordering::Relaxed);
                BY_ADDRESS_ON_CARD.fetch_sub(card.reserved_bytes, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
                if card.size < 1 << 20 {
                    CARD_SMALL_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                }
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
#[cfg(test)]
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            // Coalesce contiguous set bits in `parts` (4 KiB sub-pages) into maximal runs
            // (provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
            let mut bits = parts;
            while bits != 0 {
                let lo = bits.trailing_zeros() as usize;
                let run = (bits >> lo).trailing_ones() as usize;
                let hi = lo + run;
                bits &= !(((1u32 << run) - 1) << lo) as u16;
                let (a, b) = ((page * PAGE + lo * PART).max(from), (page * PAGE + hi * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to, false);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to, false);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100, false);
        copy.take_landed(from, to, false);
        assert_eq!(copy.take_dirty(), []);
        // `all == true` (`VICTORY_TAKE_BLOCKS`): zero-lock fast path when `landing == false`
        // skips identical 4 KiB pages and marks only mutated pages dirty.
        write(4);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to, true);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        assert_eq!(super::joined(dirty), [part(4, 5)]);
        assert_eq!(side[4 * KERNEL_PAGE + 9], 8);
        drop(room);
    }

    #[test]
    fn take_batches_dirty_runs_for_whole_and_diff_paths() {
        use super::PAGE;
        const PAGES: usize = 3;
        let mut room = vec![0x11u8; (PAGES + 1) * PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(PAGE);
        let title_off = title - room.as_ptr() as usize;
        let mut side = vec![0u8; PAGES * PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        copy.changes_only.store(true, std::sync::atomic::Ordering::Relaxed);

        // Whole path (`known == false`, `before` unset): marks entire range dirty in one run.
        copy.take(title, title + PAGES * PAGE, false);
        assert_eq!(copy.take_dirty(), [(0, PAGES * PAGE)]);
        assert!(side.iter().all(|&b| b == 0x11));

        // Diff path (`known == true`): modifies two dwords on separate pages.
        room[title_off + 64..title_off + 68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        room[title_off + 2 * PAGE + 128..title_off + 2 * PAGE + 132].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        copy.take(title, title + PAGES * PAGE, true);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        assert_eq!(dirty, [(64, 68), (2 * PAGE + 128, 2 * PAGE + 132)]);
        assert_eq!(&side[64..68], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&side[2 * PAGE + 128..2 * PAGE + 132], &0xCAFE_BABEu32.to_le_bytes());

        // Unchanged diff path produces zero dirty runs.
        copy.take(title, title + PAGES * PAGE, true);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.copied_count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

static WINDOW_REBALANCE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Returns `(start, len)` keys in `entries` (`(start, len, read_only)`) that are
/// strictly subsumed by another entry in the same `WINDOW` (`4 MiB`) cell whose
/// writability is equal or broader (`!cover.read_only || entry.read_only`).
/// Because both `longest_tail` and `holder` scan from `cell = address & !(WINDOW - 1)`,
/// any same-cell strictly subsumed window can never win a future lookup and can be
/// evicted immediately once `strong_count == 1 && !has_pending && references == 1`.
fn same_cell_subsumed_loose_keys(entries: &[(u64, u64, bool)]) -> Vec<(u64, u64)> {
    if entries.len() < 2 {
        return Vec::new();
    }
    let mut sorted: Vec<(u64, u64, u64, bool)> = entries
        .iter()
        .map(|&(s, l, ro)| (s & !(WINDOW - 1), s, s.saturating_add(l), ro))
        .collect();
    // Within each cell: ascending start, descending end, writable (`false`) before read-only (`true`).
    sorted.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    let mut subsumed = Vec::new();
    let mut cur_cell = u64::MAX;
    let mut best_rw_end = 0u64;
    let mut best_any_end = 0u64;
    for (cell, start, end, ro) in sorted {
        if cell != cur_cell {
            cur_cell = cell;
            best_rw_end = 0;
            best_any_end = 0;
        }
        let covered = if ro { end <= best_any_end } else { end <= best_rw_end };
        if covered {
            subsumed.push((start, end.saturating_sub(start)));
        } else {
            best_any_end = best_any_end.max(end);
            if !ro {
                best_rw_end = best_rw_end.max(end);
            }
        }
    }
    subsumed
}

/// Non-blocking active working-set rebalancer for `LOOSE` windows on GDDR7
/// (`VICTORY_ACTIVE_CARD_WINDOWS`, throttled to every `500 ms` on `Host::submit`
/// without calling `settle()`):
/// 1. Immediately evicts same-cell strictly subsumed `LOOSE` windows (0 s idle wait)
///    once unreferenced (`strong_count == 1 && !has_pending && references == 1`),
///    reclaiming overlapping tail waste in GDDR7 BAR and shared RAM.
/// 2. Evicts cold carded/BAR-mapped `LOOSE` windows unused for `>= 2,500 ms` and `>= 8`
///    frames, and cold sysmem `LOOSE` windows unused for `>= 10,000 ms` and `>= 30` frames.
/// 3. Promotes up to `8` (`<= 32 MiB`) hot CPU-only un-carded `LOOSE` windows
///    used within the last `500 ms` (`references == 1`) into GDDR7 memory.
pub(crate) fn rebalance_card_windows() {
    if adaptive_vram_on() {
        rebalance_card_windows_adaptive();
        return;
    }
    const EVERY_MS: u64 = 500;
    const COLD_CARD_IDLE_MS: u64 = 2_500;
    const COLD_CARD_IDLE_FRAMES: u64 = 8;
    const HOT_PROMOTE_MS: u64 = 500;
    const MAX_EVICT_PER_TICK: usize = 24;
    const MAX_PROMOTE_PER_TICK: usize = 4;
    const MAX_PROMOTE_BYTES: u64 = 16 << 20;

    if !active_card_windows() || !cards() {
        return;
    }
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now < prev.saturating_add(EVERY_MS)
        || LAST_MS
            .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }

    // Phase 1: Evict same-cell subsumed windows immediately (0s wait, card or sysmem)
    // and cold carded/BAR-mapped windows after 2.5s (never evict non-subsumed sysmem
    // windows early so infrequently-touched sysmem ranges are not re-created/re-copied).
    let (subsumed_candidates, has_cold) = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let entries: Vec<(u64, u64, bool)> = map.iter().map(|(&(s, l), sh)| (s, l, sh.read_only)).collect();
        let subsumed: Vec<(u64, u64)> = same_cell_subsumed_loose_keys(&entries)
            .into_iter()
            .filter(|k| {
                map.get(k).is_some_and(|s| {
                    Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                        && crate::host::references(&s.buffer) == 1
                })
            })
            .take(MAX_EVICT_PER_TICK)
            .collect();
        let has_cold = map.values().any(|s| {
            (s.card.is_some() || (s.mapped && s.window))
                && Arc::strong_count(s) == 1
                && !s.has_pending.load(Ordering::Acquire)
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), COLD_CARD_IDLE_MS, COLD_CARD_IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
        });
        (subsumed, has_cold)
    };
    let mut evicted_any = false;
    if !subsumed_candidates.is_empty() || has_cold {
        let (evicted_subsumed, evicted_cold): (Vec<Arc<Shadow>>, Vec<Arc<Shadow>>) = {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            let mut sub_out = Vec::new();
            for k in subsumed_candidates {
                let ok = map.get(&k).is_some_and(|s| {
                    Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                        && crate::host::references(&s.buffer) == 1
                });
                if ok && let Some(s) = map.remove(&k) {
                    sub_out.push(s);
                }
            }
            let rem = MAX_EVICT_PER_TICK.saturating_sub(sub_out.len());
            let cold_keys: Vec<(u64, u64)> = if has_cold && rem > 0 {
                map.iter()
                    .filter(|(_, s)| {
                        (s.card.is_some() || (s.mapped && s.window))
                            && Arc::strong_count(s) == 1
                            && !s.has_pending.load(Ordering::Acquire)
                            && crate::host::long_ago(s.used.load(Ordering::Relaxed), COLD_CARD_IDLE_MS, COLD_CARD_IDLE_FRAMES)
                            && crate::host::references(&s.buffer) == 1
                    })
                    .take(rem)
                    .map(|(k, _)| *k)
                    .collect()
            } else {
                Vec::new()
            };
            let cold_out = cold_keys.into_iter().filter_map(|k| map.remove(&k)).collect();
            (sub_out, cold_out)
        };
        for shadow in evicted_subsumed {
            evicted_any = true;
            LET_GO[0].fetch_add(1, Ordering::Relaxed);
            LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[4].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[5].fetch_add(shadow.len, Ordering::Relaxed);
            crate::host::retire(shadow);
        }
        for shadow in evicted_cold {
            evicted_any = true;
            LET_GO[0].fetch_add(1, Ordering::Relaxed);
            LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            crate::host::retire(shadow);
        }
    }

    // Phase 2: Promote hot CPU-only un-carded LOOSE windows into GDDR7 when room exists
    // (either single-buffer BAR-mapped via native GPU_UPLOAD / NVAPI, or two-sided card window).
    let mapped_most = window_mapped_most();
    let use_mapped = mapped_most > 0;
    let most = if use_mapped { mapped_most } else { window_card_most() };
    let used_window_bytes = if use_mapped {
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
    } else {
        WINDOW_CARD_BYTES.load(Ordering::Relaxed)
    };
    if most == 0 || used_window_bytes.saturating_add(64 << 10) > most {
        return;
    }
    let Some(host) = host().filter(|h| use_mapped || h.card_ready()) else {
        return;
    };
    if let Some([budget, used, ..]) = host.video_memory() {
        let effective = used.saturating_sub(crate::pool::texture_room().saturating_add(crate::tiles::free_bytes()));
        let line = window_line(
            budget,
            window_card_percent(budget, use_mapped),
            card_room_kept() + crate::resource::targets_room_kept(),
            crate::resource::room_line(budget),
        );
        if effective.saturating_add(64 << 10) > line {
            return;
        }
    }

    let candidates: Vec<(u64, u64)> = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let mut hot: Vec<((u64, u64), u64)> = map
            .iter()
            .filter(|(_, s)| {
                s.window
                    && s.card.is_none()
                    && !s.mapped
                    && s.place.is_none()
                    && !s.written.load(Ordering::Acquire)
                    && !s.has_pending.load(Ordering::Acquire)
                    && !crate::host::long_ago(s.used.load(Ordering::Relaxed), HOT_PROMOTE_MS, 0)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&k, s)| (k, s.used.load(Ordering::Relaxed)))
            .collect();
        hot.sort_unstable_by_key(|&(k, used)| (std::cmp::Reverse(used), std::cmp::Reverse(k.1)));
        let mut bytes = 0u64;
        let mut out = Vec::with_capacity(MAX_PROMOTE_PER_TICK);
        for (k, _) in hot {
            if out.len() >= MAX_PROMOTE_PER_TICK || bytes.saturating_add(k.1) > MAX_PROMOTE_BYTES {
                break;
            }
            bytes = bytes.saturating_add(k.1);
            out.push(k);
        }
        out
    };

    let mut promoted_any = false;
    for (start, len) in candidates {
        let new_shadow = if use_mapped {
            let Some((buffer, data, read_only)) = window_mapped_for(len) else {
                break;
            };
            crate::host::name(&buffer, || {
                format!("title memory {start:#x}+{len:#x} mapped on the card (promoted)")
            });
            // SAFETY: live device-local D3D12 buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, start, len);
            shadow.window = true;
            shadow.mapped = true;
            shadow.read_only = read_only;
            Arc::new(shadow)
        } else {
            let Some(on_card) = window_room_for(len) else {
                break;
            };
            let (staging, data) = if card_cpu_staging() {
                let Some(cpu) = CpuBacking::new(len) else {
                    WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                    drop(on_card);
                    break;
                };
                let ptr = cpu.ptr();
                (CardStaging::Cpu(cpu), ptr)
            } else {
                let Some((buf, ptr)) = host.shared_buffer(len) else {
                    WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                    drop(on_card);
                    break;
                };
                crate::host::name(&buf, || format!("title memory {start:#x}+{len:#x}"));
                (CardStaging::D3d(buf), ptr)
            };
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card (promoted)"));
            // SAFETY: live device-local D3D12 buffer.
            let gpu = unsafe { on_card.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(on_card, data, gpu, start, len);
            shadow.window = true;
            shadow.card = Some(Card::with_staging(staging, len));
            Arc::new(shadow)
        };

        let replaced = {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            let ok = map.get(&(start, len)).is_some_and(|old| {
                old.window
                    && old.card.is_none()
                    && !old.mapped
                    && old.place.is_none()
                    && !old.written.load(Ordering::Acquire)
                    && !old.has_pending.load(Ordering::Acquire)
                    && crate::host::references(&old.buffer) == 1
            });
            if ok {
                if let Some(old) = map.get(&(start, len)) {
                    new_shadow.used.store(old.used.load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.asked[0].store(old.asked[0].load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.asked[1].store(old.asked[1].load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.unsized_asks.store(old.unsized_asks.load(Ordering::Relaxed), Ordering::Relaxed);
                }
                if !use_mapped {
                    carded(&new_shadow);
                }
                map.insert((start, len), new_shadow.clone())
            } else {
                None
            }
        };
        if let Some(old_shadow) = replaced {
            promoted_any = true;
            WINDOW_REBALANCE_STATS[2].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[3].fetch_add(len, Ordering::Relaxed);
            crate::host::retire(old_shadow);
        } else {
            drop(new_shadow);
        }
    }

    let prev_log = LAST_LOG_MS.load(Ordering::Relaxed);
    if (evicted_any || promoted_any)
        && now >= prev_log.saturating_add(5_000)
        && LAST_LOG_MS
            .compare_exchange(prev_log, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            evicted = WINDOW_REBALANCE_STATS[0].load(Ordering::Relaxed),
            evicted_mb = WINDOW_REBALANCE_STATS[1].load(Ordering::Relaxed) >> 20,
            subsumed = WINDOW_REBALANCE_STATS[4].load(Ordering::Relaxed),
            subsumed_mb = WINDOW_REBALANCE_STATS[5].load(Ordering::Relaxed) >> 20,
            promoted = WINDOW_REBALANCE_STATS[2].load(Ordering::Relaxed),
            promoted_mb = WINDOW_REBALANCE_STATS[3].load(Ordering::Relaxed) >> 20,
            window_card_mb = WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
            window_mapped_mb = WINDOW_MAPPED_BYTES.load(Ordering::Relaxed) >> 20,
            "GDDR7 LOOSE window working-set rebalancer (VICTORY_ACTIVE_CARD_WINDOWS)"
        );
    }
}

/// Phase 9 adaptive multi-GPU working-set controller (`VICTORY_ADAPTIVE_VRAM`):
/// - Smoothly scales BAR + local DEFAULT VRAM caps and hysteresis watermarks across
///   12 GB (RTX 5070), 16 GB, 24 GB, and 32 GB (RTX 5090) GPUs via live WDDM budget.
/// - Promotes proven hot sysmem `LOOSE` windows regardless of descriptor `references`
///   count, copies live bytes before swapping, and rebinds affected shader-visible
///   buffer slots via `descriptor::invalidate_buffer_shadow`.
/// - Uses Tier 1 NVAPI/GPU_UPLOAD BAR first, overflowing low-CPU-dirty GPU-read windows
///   into Tier 2 local DEFAULT VRAM + VirtualAlloc `CpuBacking`.
/// - Enforces dwell-time hysteresis (6 s) + 3.5% VRAM deadband + texture-streaming
///   pressure backoff to prevent oscillation and p99 eviction spikes.
fn rebalance_card_windows_adaptive() {
    use windows::core::Interface;
    const EVERY_MS: u64 = 500;
    const COLD_IDLE_MS: u64 = 4_000;
    const COLD_IDLE_FRAMES: u64 = 60;
    const COLD_PINNED_IDLE_MS: u64 = 8_000;
    const COLD_PINNED_IDLE_FRAMES: u64 = 120;
    const DWELL_MS: u64 = 10_000;
    const MIN_AGE_MS: u64 = 500;
    const HOT_IDLE_MS: u64 = 1_000;
    const MAX_EVICT_PER_TICK: usize = 24;
    const MAX_PINNED_EVICT_PER_TICK: usize = 4;
    const MAX_PINNED_EVICT_BYTES: u64 = 16 << 20;
    const MAX_PRESSURE_EVICT_BYTES: u64 = 24 << 20;
    const MAX_PROMOTE_PER_TICK: usize = 4;
    const MAX_PROMOTE_BYTES: u64 = 16 << 20;

    if !cards() {
        return;
    }
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
    static ADAPTIVE_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5]; // [rebound_slots, pressure_evict_bytes, promoted_bar_bytes, promoted_card_bytes, pinned_cold_evict_bytes]
    let now = crate::host::now_ms();
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now < prev.saturating_add(EVERY_MS)
        || LAST_MS
            .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let Some((policy, budget, mut effective)) = live_adaptive_budget(now) else {
        return;
    };
    let Some(host) = host() else {
        return;
    };

    // Phase 1: Same-cell subsumed pruning (0s wait) + cold & pressure-driven eviction with dwell hysteresis.
    let under_pressure = effective > policy.evict_line;
    let under_hard_pressure = effective > policy.hard_line;
    let target_after_pressure = (policy.admit_line + policy.evict_line) / 2;
    let bar_used_pre = WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    let want_swap = adaptive_vram_swap_on()
        && !under_pressure
        && !policy.tex_pressured
        && (bar_used_pre >= policy.bar_cap * 80 / 100 || effective >= policy.admit_line);

    let (subsumed_keys, cold_keys, pressure_keys): (Vec<(u64, u64)>, Vec<(u64, u64, bool)>, Vec<(u64, u64, bool)>) = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let entries: Vec<(u64, u64, bool)> = map.iter().map(|(&(s, l), sh)| (s, l, sh.read_only)).collect();
        let subsumed: Vec<(u64, u64)> = same_cell_subsumed_loose_keys(&entries)
            .into_iter()
            .filter(|k| {
                map.get(k).is_some_and(|s| {
                    Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                        && crate::host::references(&s.buffer) == 1
                })
            })
            .take(MAX_EVICT_PER_TICK)
            .collect();

        let has_hot_sysmem = want_swap
            && map.values().any(|s| {
                s.window
                    && s.card.is_none()
                    && !s.mapped
                    && s.place.is_none()
                    && !s.written.load(Ordering::Acquire)
                    && !s.has_pending.load(Ordering::Acquire)
                    && now.saturating_sub(s.created_ms) >= MIN_AGE_MS
                    && now.saturating_sub(s.placed_ms.load(Ordering::Relaxed)) >= DWELL_MS
                    && !crate::host::long_ago(s.used.load(Ordering::Relaxed), HOT_IDLE_MS, 0)
                    && s.gpu_hits.load(Ordering::Relaxed) >= 3
            });

        let mut cold: Vec<((u64, u64), u64, bool)> = Vec::new();
        let mut cold_pinned: Vec<((u64, u64), u64)> = Vec::new();
        let mut pressure: Vec<((u64, u64), u64, bool)> = Vec::new();
        for (&k, s) in map.iter() {
            if !(s.card.is_some() || (s.mapped && s.window)) {
                continue;
            }
            if Arc::strong_count(s) != 1 || s.has_pending.load(Ordering::Acquire) {
                continue;
            }
            let used = s.used.load(Ordering::Relaxed);
            let dwell_ok = now.saturating_sub(s.placed_ms.load(Ordering::Relaxed)) >= DWELL_MS;
            let unref = crate::host::references(&s.buffer) == 1;
            if dwell_ok && unref && crate::host::long_ago(used, COLD_IDLE_MS, COLD_IDLE_FRAMES) {
                cold.push((k, used, false));
            } else if has_hot_sysmem
                && dwell_ok
                && !unref
                && crate::host::long_ago(used, COLD_PINNED_IDLE_MS, COLD_PINNED_IDLE_FRAMES)
            {
                cold_pinned.push((k, used));
            } else if under_pressure && (dwell_ok || under_hard_pressure) {
                pressure.push((k, used, !unref));
            }
        }
        cold.sort_unstable_by_key(|&(_, used, _)| used);
        let mut cold_out: Vec<(u64, u64, bool)> = cold
            .into_iter()
            .take(MAX_EVICT_PER_TICK.saturating_sub(subsumed.len()))
            .map(|(k, _, unpin)| (k.0, k.1, unpin))
            .collect();
        let rem_slots = MAX_EVICT_PER_TICK.saturating_sub(subsumed.len() + cold_out.len());
        if !cold_pinned.is_empty() && rem_slots > 0 {
            cold_out.extend(select_cold_pinned_evictions(
                cold_pinned,
                MAX_PINNED_EVICT_PER_TICK.min(rem_slots),
                MAX_PINNED_EVICT_BYTES,
            ));
        }
        let pressure_out: Vec<(u64, u64, bool)> = if under_pressure {
            pressure.sort_unstable_by_key(|&(_, used, _)| used);
            let mut need = effective.saturating_sub(target_after_pressure).min(MAX_PRESSURE_EVICT_BYTES);
            let mut out = Vec::new();
            for (k, _, unpin) in pressure {
                if need == 0 || out.len() >= MAX_EVICT_PER_TICK {
                    break;
                }
                need = need.saturating_sub(k.1);
                out.push((k.0, k.1, unpin));
            }
            out
        } else {
            Vec::new()
        };
        (subsumed, cold_out, pressure_out)
    };

    let mut evicted_any = false;
    let mut to_invalidate: Vec<usize> = Vec::new();
    if !subsumed_keys.is_empty() || !cold_keys.is_empty() || !pressure_keys.is_empty() {
        let (ev_sub, ev_cold, ev_pres) = {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            let mut sub_out = Vec::new();
            for k in subsumed_keys {
                if map.get(&k).is_some_and(|s| {
                    Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                        && crate::host::references(&s.buffer) == 1
                }) && let Some(s) = map.remove(&k)
                {
                    sub_out.push(s);
                }
            }
            let mut cold_out = Vec::new();
            for (a, b, unpin) in cold_keys {
                if map.get(&(a, b)).is_some_and(|s| {
                    (s.card.is_some() || (s.mapped && s.window))
                        && Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                        && (unpin || crate::host::references(&s.buffer) == 1)
                }) && let Some(s) = map.remove(&(a, b))
                {
                    cold_out.push((s, unpin));
                }
            }
            let mut pres_out = Vec::new();
            for (a, b, unpin) in pressure_keys {
                if map.get(&(a, b)).is_some_and(|s| {
                    (s.card.is_some() || (s.mapped && s.window))
                        && Arc::strong_count(s) == 1
                        && !s.has_pending.load(Ordering::Acquire)
                }) && let Some(s) = map.remove(&(a, b))
                {
                    pres_out.push((s, unpin));
                }
            }
            (sub_out, cold_out, pres_out)
        };
        for shadow in ev_sub {
            evicted_any = true;
            effective = effective.saturating_sub(shadow.len);
            LET_GO[0].fetch_add(1, Ordering::Relaxed);
            LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[4].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[5].fetch_add(shadow.len, Ordering::Relaxed);
            crate::host::retire(shadow);
        }
        for (shadow, unpin) in ev_cold {
            evicted_any = true;
            effective = effective.saturating_sub(shadow.len);
            if unpin && crate::host::references(&shadow.buffer) > 1 {
                to_invalidate.push(shadow.buffer.as_raw() as usize);
                ADAPTIVE_STATS[4].fetch_add(shadow.len, Ordering::Relaxed);
            }
            LET_GO[0].fetch_add(1, Ordering::Relaxed);
            LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            crate::host::retire(shadow);
        }
        for (shadow, unpin) in ev_pres {
            evicted_any = true;
            effective = effective.saturating_sub(shadow.len);
            if unpin && crate::host::references(&shadow.buffer) > 1 {
                to_invalidate.push(shadow.buffer.as_raw() as usize);
            }
            ADAPTIVE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            LET_GO[0].fetch_add(1, Ordering::Relaxed);
            LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REBALANCE_STATS[1].fetch_add(shadow.len, Ordering::Relaxed);
            crate::host::retire(shadow);
        }
    }

    crate::host::sweeper::slice("card window rebalance promote");

    // Phase 2: Hysteresis admission gate — only promote when strictly below `admit_line`.
    let mut promoted_any = false;
    let bar_used = WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    let card_used = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    let bar_has_room = policy.bar_cap > 0 && bar_used.saturating_add(64 << 10) <= policy.bar_cap;
    let card_has_room =
        policy.card_cap > 0 && host.card_ready() && card_used.saturating_add(64 << 10) <= policy.card_cap;

    if effective.saturating_add(64 << 10) <= policy.admit_line && (bar_has_room || card_has_room) {
        let mut headroom = policy.admit_line.saturating_sub(effective);
        let mut bar_left = policy.bar_cap.saturating_sub(bar_used);
        let mut card_left = if host.card_ready() {
            policy.card_cap.saturating_sub(card_used)
        } else {
            0
        };
        let candidates: Vec<(u64, u64, PromoteTier)> = {
            let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let mut scored: Vec<((u64, u64), u64, u32, u32, u64)> = Vec::new();
            for (&k, s) in map.iter() {
                if !s.window
                    || s.card.is_some()
                    || s.mapped
                    || s.place.is_some()
                    || s.written.load(Ordering::Acquire)
                    || s.has_pending.load(Ordering::Acquire)
                {
                    continue;
                }
                if now.saturating_sub(s.created_ms) < MIN_AGE_MS
                    || now.saturating_sub(s.placed_ms.load(Ordering::Relaxed)) < DWELL_MS
                {
                    continue;
                }
                if crate::host::long_ago(s.used.load(Ordering::Relaxed), HOT_IDLE_MS, 0) {
                    continue;
                }
                let hits = s.gpu_hits.load(Ordering::Relaxed);
                if hits < 3 {
                    continue;
                }
                let dirty_u = s.dirty_updates.load(Ordering::Relaxed);
                let dirty_b = s.dirty_bytes.load(Ordering::Relaxed);
                let score = promote_priority_score(k.1, hits, dirty_u);
                scored.push((k, score, hits, dirty_u, dirty_b));
            }
            scored.sort_unstable_by_key(|&(_, score, _, _, _)| std::cmp::Reverse(score));
            let mut bytes = 0u64;
            let mut out = Vec::with_capacity(MAX_PROMOTE_PER_TICK);
            for (k, _, hits, dirty_u, dirty_b) in scored {
                if out.len() >= MAX_PROMOTE_PER_TICK || bytes.saturating_add(k.1) > MAX_PROMOTE_BYTES {
                    break;
                }
                if k.1 > headroom {
                    continue;
                }
                let tier = classify_promote_tier(
                    k.1,
                    hits,
                    dirty_u,
                    dirty_b,
                    k.1 <= bar_left,
                    k.1 <= card_left,
                );
                match tier {
                    PromoteTier::Bar => {
                        bar_left = bar_left.saturating_sub(k.1);
                        headroom = headroom.saturating_sub(k.1);
                        bytes = bytes.saturating_add(k.1);
                        out.push((k.0, k.1, tier));
                    }
                    PromoteTier::DefaultCard => {
                        card_left = card_left.saturating_sub(k.1);
                        headroom = headroom.saturating_sub(k.1);
                        bytes = bytes.saturating_add(k.1);
                        out.push((k.0, k.1, tier));
                    }
                    PromoteTier::Sysmem => {}
                }
            }
            out
        };

        for (start, len, tier) in candidates {
            // Snapshot `old` before allocating so we can copy its current valid bytes into `new_shadow`.
            let old_snap = {
                let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
                map.get(&(start, len)).cloned()
            };
            let Some(old_snap) = old_snap else {
                continue;
            };
            if old_snap.card.is_some()
                || old_snap.mapped
                || old_snap.place.is_some()
                || old_snap.written.load(Ordering::Acquire)
                || old_snap.has_pending.load(Ordering::Acquire)
            {
                continue;
            }
            let new_shadow = match tier {
                PromoteTier::Bar => {
                    let Some((buffer, data, read_only)) = window_mapped_for(len) else {
                        continue;
                    };
                    crate::host::name(&buffer, || {
                        format!("title memory {start:#x}+{len:#x} mapped on the card (adaptive)")
                    });
                    // SAFETY: live device-local D3D12 buffer; `old_snap.data` is live mapped sysmem.
                    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                    unsafe { std::ptr::copy_nonoverlapping(old_snap.data, data, len as usize) };
                    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
                    shadow.window = true;
                    shadow.mapped = true;
                    shadow.read_only = read_only;
                    shadow.placed_ms.store(now, Ordering::Relaxed);
                    Arc::new(shadow)
                }
                PromoteTier::DefaultCard => {
                    let Some(on_card) = window_room_for(len) else {
                        continue;
                    };
                    let (staging, data) = if card_cpu_staging() {
                        let Some(cpu) = CpuBacking::new(len) else {
                            WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                            drop(on_card);
                            continue;
                        };
                        let ptr = cpu.ptr();
                        (CardStaging::Cpu(cpu), ptr)
                    } else {
                        let Some((buf, ptr)) = host.shared_buffer(len) else {
                            WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                            drop(on_card);
                            continue;
                        };
                        crate::host::name(&buf, || format!("title memory {start:#x}+{len:#x}"));
                        (CardStaging::D3d(buf), ptr)
                    };
                    crate::host::name(&on_card, || {
                        format!("title memory {start:#x}+{len:#x} on the card (adaptive)")
                    });
                    // SAFETY: live `CpuBacking`/`shared_buffer` and live `old_snap.data` of `len` bytes.
                    let gpu = unsafe { on_card.GetGPUVirtualAddress() };
                    unsafe { std::ptr::copy_nonoverlapping(old_snap.data, data, len as usize) };
                    let mut shadow = Shadow::new(on_card, data, gpu, start, len);
                    shadow.window = true;
                    shadow.card = Some(Card::with_staging(staging, len));
                    shadow.placed_ms.store(now, Ordering::Relaxed);
                    Arc::new(shadow)
                }
                PromoteTier::Sysmem => continue,
            };

            let replaced = {
                let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
                let ok = map.get(&(start, len)).is_some_and(|old| {
                    Arc::ptr_eq(old, &old_snap)
                        && !old.written.load(Ordering::Acquire)
                        && !old.has_pending.load(Ordering::Acquire)
                });
                if ok {
                    new_shadow.used.store(old_snap.used.load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.asked[0].store(old_snap.asked[0].load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.asked[1].store(old_snap.asked[1].load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.unsized_asks.store(old_snap.unsized_asks.load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.gpu_hits.store(old_snap.gpu_hits.load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.dirty_updates.store(old_snap.dirty_updates.load(Ordering::Relaxed), Ordering::Relaxed);
                    new_shadow.dirty_bytes.store(old_snap.dirty_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
                    if tier == PromoteTier::DefaultCard {
                        carded(&new_shadow);
                        new_shadow.card_changed(0, len as usize);
                    }
                    map.insert((start, len), new_shadow.clone())
                } else {
                    None
                }
            };
            if let Some(old_shadow) = replaced {
                promoted_any = true;
                WINDOW_REBALANCE_STATS[2].fetch_add(1, Ordering::Relaxed);
                WINDOW_REBALANCE_STATS[3].fetch_add(len, Ordering::Relaxed);
                if tier == PromoteTier::Bar {
                    ADAPTIVE_STATS[2].fetch_add(len, Ordering::Relaxed);
                } else {
                    ADAPTIVE_STATS[3].fetch_add(len, Ordering::Relaxed);
                }
                if crate::host::references(&old_shadow.buffer) > 1 {
                    to_invalidate.push(old_shadow.buffer.as_raw() as usize);
                }
                crate::host::retire(old_shadow);
            } else {
                drop(new_shadow);
            }
        }
    }

    crate::host::sweeper::slice("card window rebalance invalidate");

    // One batched descriptor-slot invalidation pass per tick across all promoted/evicted shadows.
    if !to_invalidate.is_empty() {
        let rebound = crate::descriptor::invalidate_buffer_shadows(&mut to_invalidate);
        ADAPTIVE_STATS[0].fetch_add(u64::from(rebound), Ordering::Relaxed);
    }

    let prev_log = LAST_LOG_MS.load(Ordering::Relaxed);
    if (evicted_any || promoted_any || under_pressure)
        && now >= prev_log.saturating_add(5_000)
        && LAST_LOG_MS
            .compare_exchange(prev_log, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            evicted = WINDOW_REBALANCE_STATS[0].load(Ordering::Relaxed),
            evicted_mb = WINDOW_REBALANCE_STATS[1].load(Ordering::Relaxed) >> 20,
            subsumed_mb = WINDOW_REBALANCE_STATS[5].load(Ordering::Relaxed) >> 20,
            pinned_cold_evict_mb = ADAPTIVE_STATS[4].load(Ordering::Relaxed) >> 20,
            pressure_evict_mb = ADAPTIVE_STATS[1].load(Ordering::Relaxed) >> 20,
            promoted = WINDOW_REBALANCE_STATS[2].load(Ordering::Relaxed),
            promoted_mb = WINDOW_REBALANCE_STATS[3].load(Ordering::Relaxed) >> 20,
            promoted_bar_mb = ADAPTIVE_STATS[2].load(Ordering::Relaxed) >> 20,
            promoted_card_mb = ADAPTIVE_STATS[3].load(Ordering::Relaxed) >> 20,
            rebound_slots = ADAPTIVE_STATS[0].load(Ordering::Relaxed),
            bar_mb = WINDOW_MAPPED_BYTES.load(Ordering::Relaxed) >> 20,
            bar_cap_mb = policy.bar_cap >> 20,
            card_mb = WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
            card_cap_mb = policy.card_cap >> 20,
            effective_mb = effective >> 20,
            admit_mb = policy.admit_line >> 20,
            evict_mb = policy.evict_line >> 20,
            budget_mb = budget >> 20,
            tex_pressure = policy.tex_pressured,
            "Phase 9 adaptive VRAM manager (VICTORY_ADAPTIVE_VRAM)"
        );
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// (Coder W) Whether the copy is view memory guarded by us (not asked of the kernel ahead).
    pub(crate) fn is_guarded(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == GUARDED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Valid offset limit in `self.buffer` corresponding to `self.start + self.len`.
    pub(crate) fn len(&self) -> u64 {
        self.len + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = ((start + len).div_ceil(PAGE as u64) - start / PAGE as u64) as usize;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(CopiedPages::new(pages)),
            all_copied: AtomicBool::new(false),
            ranged: Mutex::default(),
            has_ranged: AtomicBool::new(false),
            stamp: Default::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: AtomicBool::new(false),
            clean: Mutex::new((0, 0, 0)),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: [const { RwLock::new(()) }; MERGE_STRIPES],
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            gpu_hits: std::sync::atomic::AtomicU32::new(1),
            dirty_updates: std::sync::atomic::AtomicU32::new(0),
            dirty_bytes: AtomicU64::new(0),
            created_ms: crate::host::now_ms(),
            placed_ms: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            elide: AtomicU8::new(elide::OBSERVING),
            elide_track: Mutex::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            read_only: false,
            place: None,
        }
    }

    /// Whether this shadow is backed by a read-only NVAPI `D3D12_HEAP_TYPE_UPLOAD`
    /// GDDR7 buffer (always `GENERIC_READ`, no `ALLOW_UNORDERED_ACCESS` / `COPY_DEST`).
    pub(crate) fn read_only(&self) -> bool {
        self.read_only
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() || self.read_only {
            return;
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VICTORY_WC_NO_BACK` for copies at least `wc_no_back_min()` bytes,
        // and always for `VICTORY_WC_BAR`'s copies, which the CPU would read
        // through the bus): what shaders write stays on the card.
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
        {
            self.written.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(len.min(self.left(address)), Ordering::Relaxed);
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        if self.elide_skip() {
            self.elide_skipped(len);
            return;
        }
        let mut ranges: Option<Vec<(u64, u64)>> = None;
        if gpu_ro_skip()
            && let Some(ro_rem) = writable_subranges(address, len)
        {
            let kept: u64 = ro_rem.iter().map(|&(a, b)| b - a).sum();
            GPU_RO_LEFT.fetch_add(len - kept, Ordering::Relaxed);
            ranges = Some(ro_rem);
        }
        if self.can_wc_subrange_skip() {
            let min_wc = wc_no_back_min();
            match &mut ranges {
                Some(cur) => {
                    let mut next = Vec::with_capacity(cur.len());
                    let mut wc_clipped = 0u64;
                    for &(a, b) in cur.iter() {
                        if let Some((rem, c)) = crate::subrange::non_wc_subranges(a, b - a, min_wc) {
                            wc_clipped += c;
                            next.extend(rem);
                        } else {
                            next.push((a, b));
                        }
                    }
                    if wc_clipped > 0 {
                        crate::subrange::WC_SUBRANGE_LEFT.fetch_add(wc_clipped, Ordering::Relaxed);
                        *cur = next;
                    }
                }
                None => {
                    if let Some((rem, wc_clipped)) = crate::subrange::non_wc_subranges(address, len, min_wc) {
                        crate::subrange::WC_SUBRANGE_LEFT.fetch_add(wc_clipped, Ordering::Relaxed);
                        ranges = Some(rem);
                    }
                }
            }
        }
        if let Some(ranges) = ranges {
            for (a, b) in ranges {
                list.defer_gpu_write(self, a as usize, (b - a) as usize);
            }
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    #[inline]
    pub(crate) fn can_wc_subrange_skip(&self) -> bool {
        crate::subrange::wc_subrange_skip()
            && (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
    }

    /// Shaders of `list` may write `[address, address + len)` through an
    /// unordered-access view. Unlike [`Shadow::gpu_writes`] (which also serves
    /// explicit host-recorded `CopyBufferRegion` destinations), this subtracts
    /// sub-ranges whose title page protection forbids GPU writes
    /// ([`title_memory_gpu_readonly`]) when `VICTORY_GPU_RO_SKIP` is enabled,
    /// and write-combined sub-ranges when `VICTORY_WC_SUBRANGE=1` is enabled.
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, pipeline: usize) {
        let _ = pipeline;
        if self.place.is_some() || self.read_only {
            return;
        }
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
        {
            self.written.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(len.min(self.left(address)), Ordering::Relaxed);
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        if self.elide_skip() {
            self.written.store(true, Ordering::Relaxed);
            self.elide_skipped(len);
            return;
        }
        let mut ranges: Option<Vec<(u64, u64)>> = None;
        if gpu_ro_skip()
            && let Some(ro_rem) = writable_subranges(address, len)
        {
            let kept: u64 = ro_rem.iter().map(|&(a, b)| b - a).sum();
            let clipped = len - kept;
            GPU_RO_LEFT.fetch_add(clipped, Ordering::Relaxed);
            {
                static LOGGED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
                let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let set = seen.get_or_insert_with(Default::default);
                if set.len() < 64 && set.insert((address, len)) {
                    let kept_desc: Vec<String> = ro_rem.iter().map(|&(a, b)| format!("{a:#x}..{b:#x}")).collect();
                    tracing::info!(
                        declared = format_args!("{address:#x}..{:#x}", address + len),
                        clipped_mb = format_args!("{:.1}", clipped as f64 / 1e6),
                        kept = kept_desc.join(", "),
                        "shader UAV write clipped GPU-read-only prefix/sub-range (VICTORY_GPU_RO_SKIP=0 disables)"
                    );
                }
            }
            ranges = Some(ro_rem);
        }
        if self.can_wc_subrange_skip() {
            let min_wc = wc_no_back_min();
            match &mut ranges {
                Some(cur) => {
                    let mut next = Vec::with_capacity(cur.len());
                    let mut wc_clipped = 0u64;
                    for &(a, b) in cur.iter() {
                        if let Some((rem, c)) = crate::subrange::non_wc_subranges(a, b - a, min_wc) {
                            wc_clipped += c;
                            next.extend(rem);
                        } else {
                            next.push((a, b));
                        }
                    }
                    if wc_clipped > 0 {
                        self.written.store(true, Ordering::Relaxed);
                        crate::subrange::WC_SUBRANGE_LEFT.fetch_add(wc_clipped, Ordering::Relaxed);
                        *cur = next;
                    }
                }
                None => {
                    if let Some((rem, wc_clipped)) = crate::subrange::non_wc_subranges(address, len, min_wc) {
                        self.written.store(true, Ordering::Relaxed);
                        crate::subrange::WC_SUBRANGE_LEFT.fetch_add(wc_clipped, Ordering::Relaxed);
                        ranges = Some(rem);
                    }
                }
            }
        }
        if let Some(ranges) = ranges {
            if !ranges.is_empty() {
                self.written.store(true, Ordering::Relaxed);
                for (a, b) in ranges {
                    #[cfg(feature = "diagnostics")]
                    crate::host::wide_write(a, b - a, pipeline);
                    list.defer_gpu_write(self, a as usize, (b - a) as usize);
                }
            }
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::host::wide_write(address, len, pipeline);
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() || self.read_only {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // (Coder W) Shaders may write it now: what was found clean is not known any more.
        if crate::copystep::clean_stamp() != 0 {
            *self.clean.lock().unwrap_or_else(|e| e.into_inner()) = (0, 0, 0);
        }
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = Vec::with_capacity(if pending.is_empty() { 1 } else { 2 });
        parts.push(self.inside(address, len));
        for &(a, e) in pending.iter() {
            if parts.is_empty() {
                break;
            }
            let (a, e) = self.inside(a, e - a);
            // Only the consecutive parts with to > a and from < e can change.
            // A zero-width declaration strictly inside a part still splits it.
            let first = parts.partition_point(|&(_, to)| to <= a);
            let Some(&(from, to)) = parts.get(first) else { continue };
            if from >= e {
                continue;
            }
            if from < a && e < to {
                parts[first].1 = a;
                parts.insert(first + 1, (e, to));
                continue;
            }
            let mut last = first + 1 + parts[first + 1..].partition_point(|&(from, _)| from < e);
            let mut remove = first;
            if from < a {
                parts[first].1 = a;
                remove += 1;
            }
            if e < parts[last - 1].1 {
                parts[last - 1].0 = e;
                last -= 1;
            }
            parts.drain(remove..last);
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        thread_local! {
            static MERGE_WAS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        MERGE_WAS.with(|cell| {
            let mut was = cell.borrow_mut();
            was.clear();
            was.extend_from_slice(title);
            if !merge_piece(now, held, title) {
                return 0;
            }
            put_changed(start + at, &was, title)
        })
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            // The first piece can begin before the copy.
            at.saturating_sub((start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() || self.read_only {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.has_pending.store(!pending.is_empty(), Ordering::Release);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    fn changed_runs(&self, runs: impl IntoIterator<Item = (usize, usize)>) {
        if !keeps() {
            return;
        }
        let mut runs = runs.into_iter().filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in runs {
            for piece in self.pieces(from, to) {
                kept.0[piece] = false;
            }
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy = joined(
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|&&(a, e)| a < to && e > from)
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect(),
        );
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => copied.has_stale_in(base, a, e, &written),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy = joined(
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|&&(a, e)| a < to && e > from)
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect(),
        );
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                copied.stale_pages_in(base, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let mut mask = 0u64;
            for &p in &stale {
                mask |= 1u64 << (p % MERGE_STRIPES);
            }
            let merging = self.merge_write(mask);
            let mut before = if self.card.is_none() {
                Some(self.before.lock().unwrap_or_else(|e| e.into_inner()))
            } else {
                None
            };
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before
                    .as_mut()
                    .and_then(|b| b.as_mut())
                    .map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed, or its mask ([`crate::masked`]); none for a page that
            // is not there (left as it is, and looked at again next time) or
            // that had too many.
            type Done = Option<(Vec<(usize, usize)>, Vec<crate::masked::Masked>)>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<std::sync::OnceLock<Done>> = (0..stale.len()).map(|_| std::sync::OnceLock::new()).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => {
                            let _ = done[i].set(runs);
                        }
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            let chunk = stale.len().div_ceil(4).clamp(1, 4);
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len().div_ceil(chunk), &|slot| {
                    let from = slot * chunk;
                    let to = (from + chunk).min(stale.len());
                    for i in from..to {
                        one(i);
                    }
                });
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            let mut card_runs = Vec::new();
            let mut masked = Vec::new();
            let mut total_runs = 0u64;
            let mut total_bytes = 0u64;
            let mut total_masks = 0u64;
            let mut total_mask_words = 0u64;
            for (i, slot) in done.into_iter().enumerate() {
                let Some((runs, masks)) = slot.into_inner().flatten() else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                total_runs += runs.len() as u64;
                total_bytes += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                total_masks += masks.len() as u64;
                total_mask_words += masks.iter().map(|m| u64::from(m.count())).sum::<u64>();
                masked.extend(masks);
                if self.card.is_some() {
                    card_runs.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            if total_runs > 0 {
                MERGED[1].fetch_add(total_runs, Ordering::Relaxed);
                MERGED[2].fetch_add(total_bytes, Ordering::Relaxed);
            }
            if total_masks > 0 {
                MERGED[3].fetch_add(total_masks, Ordering::Relaxed);
                MERGED[4].fetch_add(total_mask_words, Ordering::Relaxed);
            }
            if !card_runs.is_empty() {
                self.card_changed_runs(card_runs.into_iter());
            }
            if !masked.is_empty() {
                self.card_masked(masked);
            }
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    copied.set(page - base, now);
                }
                if copied.uncopied == 0 {
                    self.all_copied.store(true, Ordering::Relaxed);
                }
            }
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<(Vec<(usize, usize)>, Vec<crate::masked::Masked>)>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some()
                && crate::host::words_under()
                && crate::host::relay()
                && crate::masked::on()
                && at.is_multiple_of(4)
                && n.is_multiple_of(4)
            {
                // The words that differ, by mask, 4 KiB at a time: the CPU
                // side takes the title's (where they are the same it holds
                // them already).
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let mut masks = Vec::new();
                for (k, (title_chunk, held_chunk)) in title
                    .chunks(crate::masked::WORDS * 4)
                    .zip(held.chunks_mut(crate::masked::WORDS * 4))
                    .enumerate()
                {
                    if let Some(mask) =
                        crate::masked::Masked::of(at + k * crate::masked::WORDS * 4, title_chunk, held_chunk)
                    {
                        held_chunk.copy_from_slice(title_chunk);
                        masks.push(mask);
                    }
                }
                if let Some(was) = was.filter(|_| !masks.is_empty()) {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some((Vec::new(), masks)));
            }
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // (C3, [`under_fused`]) Compared and put in, in one pass,
                // where the most copies of their own the page can have are
                // left to take: taken first, what is not used given back.
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && crate::host::goes_as_words(0, 4)
                    && !crate::host::upcheck::on()
                    && at % 4 == 0
                    && lo % 4 == 0
                    && n % 4 == 0
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                if fused {
                    let runs = word_runs_put(lo, title, held);
                    let own = |&&(r, m): &&(usize, usize)| !crate::host::goes_as_words(at + r, m);
                    let copies = runs.iter().filter(own).count() as i64;
                    left.fetch_add(most - copies.min(most), Ordering::Relaxed);
                    MERGED_FUSED.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some((runs, Vec::new())));
                }
                let runs = if crate::host::words_under() { word_runs(lo, title, held) } else { changed_runs(title, held) };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some((runs, Vec::new())));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some((runs, Vec::new())))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return self.update_free(from, to);
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    ///
    /// With stamps ([`crate::watch::stamps_armed`]) a yes stamps the range
    /// ([`Shadow::fresh`]); the first yes puts the copy in the journal's
    /// index of stamps instead.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        let same = self.looks_same_inner(None, address, len);
        if same {
            self.skip_check(address, len, parts::Skip::Journal);
        }
        same
    }

    /// As [`Shadow::nothing_new`], reusing a shared [`crate::watch::JournalRead`].
    pub(crate) fn nothing_new_with(&self, journal: &crate::watch::JournalRead, address: usize, len: usize) -> bool {
        let same = self.looks_same_inner(Some(journal), address, len);
        if same {
            self.skip_check(address, len, parts::Skip::Journal);
        }
        same
    }

    pub(super) fn looks_same_inner(
        &self,
        journal: Option<&crate::watch::JournalRead>,
        address: usize,
        len: usize,
    ) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // (Coder W, `VICTORY_CLEAN_STAMP=1|verify`) Found clean before, and nothing it rests
        // on changed since: clean, with no other lock, no walk.
        let stamp = crate::copystep::clean_stamp();
        let generation = if stamp != 0 { crate::watch::block_seq_now() } else { 0 };
        let stamped = stamp != 0 && {
            let c = *self.clean.lock().unwrap_or_else(|e| e.into_inner());
            c.0 != 0 && c.1 <= from && to <= c.2 && crate::watch::blocks_unchanged_since(from, to, c.0)
        };
        if stamped && stamp == 1 && (!crate::watch::stamps_armed() || self.stamp.covers(from - start, to - start)) {
            crate::copystep::stamp_count(crate::copystep::S_HIT, 1);
            return true;
        }
        let looked = (stamp != 0).then(std::time::Instant::now);
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
        {
            if let Some(at) = looked {
                crate::copystep::stamp_looked(stamped, false, at);
            }
            return false;
        }
        let stamps = crate::watch::stamps_armed();
        let stamp_arg = stamps.then_some((&self.stamp, start));
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = self.ranged(from, to);
        let base = start / PAGE;
        let mut all_copied = self.all_copied.load(Ordering::Relaxed);
        if !all_copied && copied.uncopied == 0 {
            self.all_copied.store(true, Ordering::Relaxed);
            all_copied = true;
        }
        let range_copied = all_copied
            || ranged != 0
            || copied.range_all_copied(from / PAGE - base, (to - 1) / PAGE - base);
        let same = range_copied
            && match journal {
                Some(j) => crate::watch::nothing_new_with(j, from, to, base, &copied.at, ranged, range_copied, stamp_arg),
                None => crate::watch::nothing_new(from, to, base, &copied.at, ranged, range_copied, stamp_arg),
            };
        drop(copied);
        if same && stamps && !self.stamp.registered() {
            match journal {
                Some(j) => crate::watch::stamp_register_with(j, &self.stamp, start, end),
                None => crate::watch::stamp_register(&self.stamp, start, end),
            }
        }
        if let Some(at) = looked {
            crate::copystep::stamp_looked(stamped, same, at);
        }
        // (Only an answer the blocks' bits gave: one the submission's asking gave can change
        // with the asking, which no block number follows.)
        if same && stamp != 0 && crate::watch::known_by_bits(from, to) {
            let mut c = self.clean.lock().unwrap_or_else(|e| e.into_inner());
            // (A wider range still clean is kept.)
            if !(c.0 != 0 && c.1 <= from && to <= c.2 && crate::watch::blocks_unchanged_since(from, to, c.0)) {
                *c = (generation, from, to);
            }
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        if !self.has_ranged.load(Ordering::Acquire) {
            return 0;
        }
        let ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let prev = self.watched.load(Ordering::Relaxed);
        if prev != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                if next != prev {
                    self.watched.store(next, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer. Keeps the page state locked
    /// until the planned copies finish.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let light = crate::watch::light();
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        // Pages held in part are copied on every refresh. Whole, unwritten
        // pages and a range already covered by ranged can be left alone.
        let ranged = if light { self.ranged(from, to) } else { 0 };
        let (runs, again_at) = copied.plan_stale(base, start, end, from, to, now, ranged, written);
        let bytes = if runs.is_empty() {
            0
        } else {
            let runs = if again_at.is_empty() {
                runs
            } else {
                let parts = crate::watch::parts_written(&again_at);
                by_parts(runs, &again_at, &parts)
            };
            self.take_all(runs)
        };
        if light {
            // Publish the completed range with copied -> ranged lock order.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
            self.has_ranged.store(true, Ordering::Release);
        }
        drop(copied);
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 256 << 10;
        const PART: usize = 64 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes > 0 {
            self.dirty_updates.fetch_add(1, Ordering::Relaxed);
            self.dirty_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        wide_each_scoped(parts.len(), 1, &|lo, hi| {
            for &(from, to, known) in &parts[lo..hi] {
                self.take(from, to, known);
            }
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    #[cfg(test)]
    fn note_landing(&self, from: usize, to: usize) {
        self.note_landings(&[(from, to)]);
    }

    /// Batched [`Shadow::note_landing`] acquiring `landings` once per batch
    /// (provenance: DoubleGhosty/cool_fox 5c2570ce8 PR #195, GPL-3.0-or-later).
    fn note_landings(&self, ranges: &[(usize, usize)]) {
        if ranges.is_empty() {
            return;
        }
        let first = self.start as usize / KERNEL_PAGE;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for &(from, to) in ranges {
            let pages = (self.start as usize + from) / KERNEL_PAGE - first
                ..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
            for page in pages {
                bits[page / 64] |= 1 << (page % 64);
            }
        }
        self.landing.store(true, Ordering::Release);
    }

    /// `VICTORY_TAKE_BLOCKS` (or legacy alias `VICTORY_EXP_TAKE_BLOCKS`; default ON unless `"0"`):
    /// diffs every 4 KiB block of `known` card refreshes against CPU shadow memory before
    /// scheduling GPU uploads, using a zero-lock / zero-Vec fast path when `!self.landing`
    /// (provenance: ProjectLeonida/mandy + ToLIManl/VIctory-Hydra `5d7f3ef1b`+`207130a47`,
    /// GPL-3.0-or-later).
    #[inline]
    fn take_blocks_on() -> bool {
        if let Some(on) = crate::ab::pick("VICTORY_TAKE_BLOCKS") {
            return on;
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            if let Some(v) = std::env::var_os("VICTORY_TAKE_BLOCKS") {
                v != "0"
            } else if let Some(v) = std::env::var_os("VICTORY_EXP_TAKE_BLOCKS") {
                v != "0"
            } else {
                true
            }
        })
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it (or
    /// every 4 KiB page when `all == true`), pages identical to the CPU shadow
    /// are left unsent ([`land_echo`] / [`Self::take_blocks_on`]).
    fn take_landed(&self, from: usize, to: usize, all: bool) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        let (mut echo_same, mut echo_diff) = (0u64, 0u64);
        // Zero-lock / zero-Vec fast path when `all == true` and no landing bits need clearing.
        if all && !self.landing.load(Ordering::Acquire) {
            TITLE.with_borrow_mut(|title| {
                let mut chunk_from = from;
                while chunk_from < to {
                    let chunk_to = (chunk_from + PAGE).min(to);
                    title.resize(chunk_to - chunk_from, 0);
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(
                        title.as_mut_ptr(),
                        chunk_from as *const u8,
                        chunk_to - chunk_from,
                        false,
                    );
                    let mut at = chunk_from;
                    while at < chunk_to {
                        let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(chunk_to);
                        let src = &title[at - chunk_from..next - chunk_from];
                        // SAFETY: inside the mapping of the copy's CPU side, which
                        // nothing else reads or writes there: no shader's range
                        // holds it, and the parts of a refresh lie apart.
                        let held = unsafe {
                            std::slice::from_raw_parts_mut(self.data.add(at - start), next - at)
                        };
                        if src == held {
                            echo_same += (next - at) as u64;
                        } else {
                            echo_diff += (next - at) as u64;
                            held.copy_from_slice(src);
                            let (lo, hi) = (at - start, next - start);
                            match dirty_runs.last_mut() {
                                Some((_, end)) if *end == lo => *end = hi,
                                _ => dirty_runs.push((lo, hi)),
                            }
                        }
                        at = next;
                    }
                    chunk_from = chunk_to;
                }
            });
        } else {
            // Runs of pages noted, and not noted (any more).
            let mut runs: Vec<(usize, usize, bool)> = Vec::new();
            {
                let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let page = at / KERNEL_PAGE - first;
                    let landed = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                    // (A page looked at in part is looked at again.)
                    if landed && next - at == KERNEL_PAGE {
                        bits[page / 64] &= !(1 << (page % 64));
                    }
                    let noted = landed || all;
                    match runs.last_mut() {
                        Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                        _ => runs.push((at, next, noted)),
                    }
                    at = next;
                }
                // Clear the lock-free `landing` hint once every page bit has been drained
                // (under `self.landings` lock, race-free with `note_landings`).
                if bits.iter().all(|&w| w == 0) {
                    self.landing.store(false, Ordering::Release);
                }
            }
            TITLE.with_borrow_mut(|title| {
                for (from, to, noted) in runs {
                    if !noted {
                        self.copy(from, to);
                        continue;
                    }
                    title.resize(to - from, 0);
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                    let mut at = from;
                    while at < to {
                        let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                        let title = &title[at - from..next - from];
                        // SAFETY: inside the mapping of the copy's CPU side, which
                        // nothing else reads or writes there: no shader's range
                        // holds it, and the parts of a refresh lie apart.
                        let held = unsafe {
                            std::slice::from_raw_parts_mut(self.data.add(at - start), next - at)
                        };
                        if title == held {
                            echo_same += (next - at) as u64;
                        } else {
                            echo_diff += (next - at) as u64;
                            held.copy_from_slice(title);
                            let (lo, hi) = (at - start, next - start);
                            match dirty_runs.last_mut() {
                                Some((_, end)) if *end == lo => *end = hi,
                                _ => dirty_runs.push((lo, hi)),
                            }
                        }
                        at = next;
                    }
                }
            });
        }
        if echo_same != 0 {
            ECHO[0].fetch_add(echo_same, Ordering::Relaxed);
        }
        if echo_diff != 0 {
            ECHO[1].fetch_add(echo_diff, Ordering::Relaxed);
        }
        if !dirty_runs.is_empty() {
            self.changed_runs(dirty_runs.iter().copied());
            self.card_changed_runs(dirty_runs.into_iter());
        }
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && !crate::host::upcheck::on() {
                let blocks = Self::take_blocks_on();
                if blocks || (self.landing.load(Ordering::Acquire) && land_echo()) {
                    return self.take_landed(from, to, blocks);
                }
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        let upcheck_on = crate::host::upcheck::on();
        let mut batched_runs: Vec<(usize, usize)> = Vec::new();
        let mut local_send = [0u64; 4];
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = upcheck_on.then(|| held.to_vec());
                if whole {
                    held.copy_from_slice(title);
                    local_send[2] += n as u64;
                    local_send[3] += 1;
                } else {
                    let runs = word_runs_put(at, title, held);
                    if runs.is_empty() {
                        local_send[1] += n as u64;
                    } else {
                        local_send[3] += runs.len() as u64;
                        let base = at - start;
                        for (a, len) in runs {
                            local_send[2] += len as u64;
                            let lo = base + a;
                            let hi = lo + len;
                            match batched_runs.last_mut() {
                                Some(last) if lo <= last.1 && hi >= last.0 => {
                                    *last = (last.0.min(lo), last.1.max(hi));
                                }
                                _ => batched_runs.push((lo, hi)),
                            }
                        }
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                local_send[0] += n as u64;
                at += n;
            }
        });
        if whole {
            self.changed(from - start, to - start);
            self.card_changed(from - start, to - start);
        } else if !batched_runs.is_empty() {
            self.changed_runs(batched_runs.iter().copied());
            self.card_changed_runs(batched_runs.into_iter());
        }
        for (k, &v) in local_send.iter().enumerate() {
            if v != 0 {
                SEND[k].fetch_add(v, Ordering::Relaxed);
            }
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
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

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// Stripe bitmask of [`Self::merging`] covering offsets `[lo, hi)` of this copy.
    pub(crate) fn merge_mask_of(&self, lo: usize, hi: usize) -> u64 {
        let base = self.start as usize;
        Self::merge_mask(base.saturating_add(lo), base.saturating_add(hi))
    }

    fn merge_mask(from_addr: usize, to_addr: usize) -> u64 {
        if from_addr >= to_addr {
            return 0;
        }
        let first = from_addr / PAGE;
        let last = (to_addr - 1) / PAGE;
        if last - first >= MERGE_STRIPES - 1 {
            return u64::MAX;
        }
        let mut mask = 0u64;
        for p in first..=last {
            mask |= 1u64 << (p % MERGE_STRIPES);
        }
        mask
    }

    fn merge_read(&self, mut mask: u64) -> MergeReadGuard<'_> {
        if mask == 0 {
            return MergeReadGuard::None;
        }
        if mask.is_power_of_two() {
            let s = mask.trailing_zeros() as usize;
            return MergeReadGuard::One(self.merging[s].read().unwrap_or_else(|e| e.into_inner()));
        }
        let mut guards = Vec::with_capacity(mask.count_ones() as usize);
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            guards.push(self.merging[s].read().unwrap_or_else(|e| e.into_inner()));
        }
        MergeReadGuard::Many(guards)
    }

    fn merge_write(&self, mut mask: u64) -> MergeWriteGuard<'_> {
        if mask == 0 {
            return MergeWriteGuard::None;
        }
        if mask.is_power_of_two() {
            let s = mask.trailing_zeros() as usize;
            return MergeWriteGuard::One(self.merging[s].write().unwrap_or_else(|e| e.into_inner()));
        }
        let mut guards = Vec::with_capacity(mask.count_ones() as usize);
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            guards.push(self.merging[s].write().unwrap_or_else(|e| e.into_inner()));
        }
        MergeWriteGuard::Many(guards)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merge_write(Self::merge_mask(self.start as usize + from, self.start as usize + to));
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| {
            if !c.has_dirty.load(Ordering::Acquire) {
                return Vec::new();
            }
            c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone()
        })
    }

    /// Of a copy in the card's memory: the optional D3D12 CPU-side resource
    /// (`None` when backed by `CpuBacking` under `VICTORY_SEND_OWN=1`), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((card.staging.d3d(), before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if let Some(ref b) = *before {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
            if let Some(slot) = crate::host::card_batch::register_host_slot(&self.buffer, b) {
                card.bindless_slot.store(slot, Ordering::Release);
            }
        }
        before.is_some()
    }

    /// Returns this carded copy's bindless descriptor slot (`1..8192`), lazily
    /// registering `(self.buffer, before)` if `before` was created before the
    /// bindless heap or after temporary slot exhaustion.
    pub(crate) fn card_bindless_slot_with(&self, before: &ID3D12Resource) -> Option<u16> {
        let card = self.card.as_ref()?;
        let fast = card.bindless_slot.load(Ordering::Acquire);
        if fast != 0 {
            return Some(fast);
        }
        let _guard = card.before.lock().unwrap_or_else(|e| e.into_inner());
        let again = card.bindless_slot.load(Ordering::Relaxed);
        if again != 0 {
            return Some(again);
        }
        let slot = crate::host::card_batch::register_host_slot(&self.buffer, before)?;
        card.bindless_slot.store(slot, Ordering::Release);
        Some(slot)
    }

    /// Fast lock-free check for [`crate::host::card_batch::record_compare`]:
    /// `None` if no `Card` or no `before` twin; `Some((slot_opt, hash_size))` otherwise.
    pub(crate) fn card_bindless_ready(&self) -> Option<(Option<u16>, u64)> {
        let card = self.card.as_ref()?;
        let size = self.card_hash_size();
        let fast = card.bindless_slot.load(Ordering::Acquire);
        if fast != 0 {
            return Some((Some(fast), size));
        }
        let guard = card.before.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.as_ref()?;
        let again = card.bindless_slot.load(Ordering::Relaxed);
        if again != 0 {
            return Some((Some(again), size));
        }
        let slot = crate::host::card_batch::register_host_slot(&self.buffer, before);
        if let Some(s) = slot {
            card.bindless_slot.store(s, Ordering::Release);
        }
        Some((slot, size))
    }

    #[cfg(test)]
    pub(crate) fn card_bindless_slot(&self) -> Option<u16> {
        self.card_bindless_ready()?.0
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// Pieces of `ranges` as sorted disjoint runs.
    pub(crate) fn card_piece_runs(&self, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
        card_piece_runs_of(self.start as usize, self.len as usize, ranges)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _merging = self.merge_read(Self::merge_mask(start + at, start + at + gpu.len()));
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        // Check `has_dirty` FIRST, then `has_sent`: `card_dirty` publishes
        // `has_sent` (Release) before clearing `has_dirty` (Release), so
        // observing `has_dirty == false` guarantees observing `has_sent == true`
        // for any range transitioning from `dirty` to `sent`.
        let skip: Vec<(usize, usize)> =
            if !card.has_dirty.load(Ordering::Acquire)
                && !card.has_sent.load(Ordering::Acquire)
                && !card.has_masks.load(Ordering::Acquire)
            {
                Vec::new()
            } else {
                let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
                if card.has_sent.load(Ordering::Acquire) {
                    let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.near(fetched_after, at, at + n, &mut skip);
                }
                if card.has_masks.load(Ordering::Acquire) {
                    card.masks.lock().unwrap_or_else(|e| e.into_inner()).near(fetched_after, at, at + n, &mut skip);
                }
                skip
            };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card::new(none(), len.next_multiple_of(PIECE as u64)));
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    #[cfg(test)]
    pub(crate) fn new_card_for_bindless_test(host: &crate::host::Host, size: u64) -> Option<Arc<Shadow>> {
        let size = size.next_multiple_of(PIECE as u64);
        let (staging, data) = host.shared_buffer(size)?;
        let buffer = host.uav_buffer(size)?;
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
        if size < 1 << 20 {
            CARD_SMALL_BYTES.fetch_add(size, Ordering::Relaxed);
        }
        let mut shadow = Shadow::new(buffer, data, gpu, 0x7f00_0000, size);
        shadow.card = Some(Card::new(staging, size));
        Some(Arc::new(shadow))
    }

    /// Includes a synthetic card copy in submission-time updates for a test.
    pub(crate) fn track_carded_test(self: &Arc<Self>) -> impl Drop {
        struct Tracked(std::sync::Weak<Shadow>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                CARDED.lock().unwrap().retain(|weak| !weak.ptr_eq(&self.0));
            }
        }
        let weak = Arc::downgrade(self);
        CARDED.lock().unwrap().push(weak.clone());
        if card_lists()
            && let Some(card) = &self.card
        {
            let _ = card.me.set(weak.clone());
            if card.has_dirty.load(Ordering::Acquire) {
                TOUCHED.lock().unwrap().push(weak.clone());
            }
        }
        Tracked(weak)
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let mut raw = std::mem::take(&mut *dirty);
        let sent_non_empty = {
            let mut sent = card.sent.lock().unwrap();
            sent.forget(merged);
            if !raw.is_empty() {
                sent.note_joined(number, joined(raw.clone()));
            }
            !sent.is_empty()
        };
        let pages = {
            let mut masks = card.masks.lock().unwrap();
            let pages = masks.take(number, true, merged);
            card.has_masks.store(!masks.is_empty(), Ordering::Release);
            card.has_sent.store(sent_non_empty || masks.has_sent(), Ordering::Release);
            pages
        };
        for page in &pages {
            page.runs_in(0, usize::MAX, &mut raw);
        }
        let ranges = joined(raw);
        card.has_dirty.store(false, Ordering::Release);
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let mut raw = std::mem::take(&mut *dirty);
        let pages = {
            let mut masks = card.masks.lock().unwrap();
            let pages = masks.take(0, false, u64::MAX);
            card.has_masks.store(!masks.is_empty(), Ordering::Release);
            pages
        };
        for page in &pages {
            page.runs_in(0, usize::MAX, &mut raw);
        }
        let ranges = joined(raw);
        card.has_dirty.store(false, Ordering::Release);
        ranges
    }
}

/// Prepared read-only landing state for a card-resident [`Shadow`], holding
/// striped `merging` read guards and a coalesced `dirty`/`sent`/`masks` skip list
/// once for all pieces (provenance: DoubleGhosty/cool_fox 5c2570ce8 PR #195,
/// adapted to striped `merging` and `card.masks`, GPL-3.0-or-later).
pub(crate) struct CardLanding<'a> {
    shadow: &'a Shadow,
    _merging: MergeReadGuard<'a>,
    skip: Vec<(usize, usize)>,
}

impl<'a> CardLanding<'a> {
    pub(crate) fn prepare(shadow: &'a Shadow, from: usize, to: usize, mask: u64, fetched_after: u64) -> Option<Self> {
        let card = shadow.card.as_ref()?;
        let waiting = std::time::Instant::now();
        let merging = shadow.merge_read(mask);
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let mut skip = Vec::new();
        if from < to
            && (card.has_dirty.load(Ordering::Acquire)
                || card.has_sent.load(Ordering::Acquire)
                || card.has_masks.load(Ordering::Acquire))
        {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            skip.extend(dirty.iter().copied().filter(|&(a, b)| a < to && b > from));
            if card.has_sent.load(Ordering::Acquire) {
                let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.near(fetched_after, from, to, &mut skip);
            }
            if card.has_masks.load(Ordering::Acquire) {
                card.masks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .near(fetched_after, from, to, &mut skip);
            }
            drop(dirty);
            coalesce_ranges(&mut skip);
        }
        Some(Self { shadow, _merging: merging, skip })
    }

    /// # Safety
    /// Same as [`Shadow::land_card`].
    pub(crate) unsafe fn land_pieces(&self, pieces: &[(usize, usize, usize)], notes: &mut crate::land::Notes) -> u64 {
        // SAFETY: caller's.
        unsafe { self.land_pieces_at(pieces, notes, crate::land::beside_on()) }
    }

    #[cfg_attr(not(test), inline)]
    unsafe fn land_pieces_at(&self, pieces: &[(usize, usize, usize)], notes: &mut crate::land::Notes, beside: bool) -> u64 {
        thread_local! {
            static SCRATCH: std::cell::RefCell<(Vec<(usize, usize)>, Vec<(usize, usize)>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        struct Clear<'b>(&'b mut (Vec<(usize, usize)>, Vec<(usize, usize)>));
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.0.clear();
                self.0.1.clear();
            }
        }
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let guard = Clear(&mut scratch);
            let (parts, landed) = (&mut guard.0.0, &mut guard.0.1);
            let mut put = 0u64;
            let mut on_merged = |idx: usize, merged: u64| {
                let (lo, hi, _) = pieces[idx];
                self.shadow.walls_merged(hi - lo, merged as usize);
                if merged > 0 {
                    landed.push((lo, hi));
                }
                put += merged;
            };
            crate::land::with_batch(|batch| {
                for (idx, &(lo, hi, now)) in pieces.iter().enumerate() {
                    if lo >= hi || hi > self.shadow.len as usize {
                        continue;
                    }
                    let slice: &[(usize, usize)] = if self.skip.is_empty() {
                        &[(0, hi - lo)]
                    } else {
                        outside_into(lo, hi, &self.skip, parts);
                        parts.as_slice()
                    };
                    // SAFETY: inside the mapping (checked above), in a range
                    // declared and not done with, which no refresh writes; the
                    // title's bytes are kept out by `_merging`; the caller's.
                    unsafe {
                        batch.push(
                            self.shadow.start as usize + lo,
                            now as *const u8,
                            self.shadow.data.add(lo),
                            slice,
                            true,
                            notes,
                            beside,
                            self.shadow,
                            idx,
                            &mut on_merged,
                        );
                    }
                }
                batch.flush(&mut on_merged);
            });
            if !landed.is_empty() {
                self.shadow.note_landings(landed);
            }
            put
        })
    }
}

/// Prepared read-only landing state for a PC-memory [`Shadow`], holding
/// striped `merging` read guards and the snapshot base pointer once for all pieces
/// (provenance: DoubleGhosty/cool_fox 5c2570ce8 PR #195, adapted to striped
/// `merging`, GPL-3.0-or-later).
pub(crate) struct BackLanding<'a> {
    shadow: &'a Shadow,
    _merging: MergeReadGuard<'a>,
    held: *mut u8,
}

// SAFETY: `held` points into `shadow.before`, whose allocation stays pinned while
// `_merging` is held (before `copy_back_done` runs); jobs land disjoint 64 KiB blocks.
unsafe impl Sync for BackLanding<'_> {}

impl<'a> BackLanding<'a> {
    pub(crate) fn prepare(shadow: &'a Shadow, mask: u64) -> Option<Self> {
        if shadow.card.is_some() {
            return None;
        }
        let waiting = std::time::Instant::now();
        let merging = shadow.merge_read(mask);
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let held = shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr)?;
        Some(Self { shadow, _merging: merging, held })
    }

    pub(crate) fn land_pieces(&self, pieces: &[(usize, usize)], notes: &mut crate::land::Notes) -> u64 {
        self.land_pieces_at(pieces, notes, crate::land::beside_on())
    }

    #[cfg_attr(not(test), inline)]
    fn land_pieces_at(&self, pieces: &[(usize, usize)], notes: &mut crate::land::Notes, beside: bool) -> u64 {
        let mut put = 0u64;
        let mut on_merged = |_, merged: u64| put += merged;
        crate::land::with_batch(|batch| {
            for &(at, n) in pieces {
                if n == 0 || at + n > self.shadow.len as usize {
                    continue;
                }
                // SAFETY: inside the copy's mapping (checked above) and inside the
                // snapshot's allocation; `_merging` keeps out what else writes them.
                unsafe {
                    batch.push(
                        self.shadow.start as usize + at,
                        self.shadow.data.add(at),
                        self.held.add(at),
                        &[(0, n)],
                        false,
                        notes,
                        beside,
                        self.shadow,
                        0,
                        &mut on_merged,
                    );
                }
            }
            batch.flush(&mut on_merged);
        });
        put
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    #[cfg(test)]
    pub(crate) unsafe fn land_card(
        &self,
        pieces: impl Iterator<Item = (usize, usize, usize)> + Clone,
        fetched_after: u64,
        notes: &mut crate::land::Notes,
    ) -> u64 {
        let mut collected = Vec::new();
        let (mut from, mut to, mut mask) = (usize::MAX, 0usize, 0u64);
        for (lo, hi, now) in pieces {
            if lo < hi && hi <= self.len as usize {
                from = from.min(lo);
                to = to.max(hi);
                mask |= self.merge_mask_of(lo, hi);
                collected.push((lo, hi, now));
            }
        }
        if collected.is_empty() {
            return 0;
        }
        let Some(prepared) = CardLanding::prepare(self, from, to, mask, fetched_after) else {
            return 0;
        };
        // SAFETY: caller's.
        unsafe { prepared.land_pieces(&collected, notes) }
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    #[cfg(test)]
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if n == 0 || at + n > self.len as usize {
            return 0;
        }
        let Some(prepared) = BackLanding::prepare(self, self.merge_mask_of(at, at + n)) else {
            return 0;
        };
        prepared.land_pieces(&[(at, n)], notes)
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&at) = copied.at.get(page) else {
            return false;
        };
        let held = at != 0 && at >= before && crate::watch::block_published(block);
        if held {
            copied.set(page, at.max(now));
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card::new(buffer, len as u64));
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    card.has_dirty.store(!dirty.is_empty(), Ordering::Release);
                    let sent_runs = super::SentRuns::of(&sent);
                    let has_sent = !sent_runs.is_empty();
                    *card.sent.lock().unwrap() = sent_runs;
                    card.has_sent.store(has_sent, Ordering::Release);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed = pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo));
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let sent_non_empty = {
                        let mut sent = card.sent.lock().unwrap();
                        sent.note(9, std::mem::take(&mut *dirty));
                        !sent.is_empty()
                    };
                    let mut masks = card.masks.lock().unwrap();
                    let _ = masks.take(9, true, 0);
                    card.has_masks.store(!masks.is_empty(), Ordering::Release);
                    card.has_sent.store(sent_non_empty || masks.has_sent(), Ordering::Release);
                    card.has_dirty.store(false, Ordering::Release);
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(std::iter::once((lo, hi, at + lo)), 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }

    #[test]
    fn card_landing_matches_card_merge_relay_with_overlapping_dirty_sent_and_unaligned_pieces() {
        assert!(crate::safecopy::on());
        const PIECES: usize = 6;
        const LEN: usize = PIECES * PIECE;
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return;
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..20u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (vec![(2 * PIECE, 3 * PIECE)], Vec::new());
                for k in 0..80 {
                    let at = random(&mut seed) % (LEN - 16) & !1;
                    let n = (random(&mut seed) % 1200).max(4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().unwrap();
                    *card.dirty.lock().unwrap() = dirty.clone();
                    card.has_dirty.store(!dirty.is_empty(), Ordering::Release);
                    let sent_runs = super::SentRuns::of(&sent);
                    card.has_sent.store(!sent_runs.is_empty(), Ordering::Release);
                    *card.sent.lock().unwrap() = sent_runs;
                }
                let pieces = [
                    (5, PIECE - 3),
                    (PIECE + 12, 2 * PIECE - 8),
                    (2 * PIECE, 3 * PIECE),
                    (3 * PIECE + 3, 4 * PIECE - 7),
                    (4 * PIECE, 5 * PIECE),
                    (5 * PIECE + 17, 6 * PIECE - 1),
                ];
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<_> = pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mask = many.merge_mask_of(0, LEN);
                crate::land::reset_watch_landing_calls();
                crate::land::Notes::with_reused(|notes| {
                    let landing = super::CardLanding::prepare(&many, 0, LEN, mask, after).unwrap();
                    // SAFETY: inside owned allocations.
                    unsafe { landing.land_pieces_at(&addressed, notes, view) };
                    notes.flush();
                });
                if !view {
                    assert!(crate::land::watch_landing_calls() < PIECES as u64, "round {round}");
                }
                assert_eq!(bytes(a), bytes(b), "title view={view} round={round}");
                assert_eq!(bytes(one.data as usize), bytes(many.data as usize), "CPU view={view} round={round}");
                let bits = many.landings.lock().unwrap();
                if !bits.is_empty() {
                    let first_page = many.start as usize / super::KERNEL_PAGE;
                    let (p2_first, p2_end) = (
                        (many.start as usize + 2 * PIECE) / super::KERNEL_PAGE - first_page,
                        (many.start as usize + 3 * PIECE).div_ceil(super::KERNEL_PAGE) - first_page,
                    );
                    assert!(
                        (p2_first..p2_end).all(|page| (bits[page / 64] >> (page % 64)) & 1 == 0),
                        "piece 2 view={view} round={round}"
                    );
                }
            }
        }
    }

    #[test]
    fn back_landing_batch_matches_single_piece_land_back() {
        assert!(crate::safecopy::on());
        const PIECES: usize = 6;
        const LEN: usize = PIECES * PIECE;
        let mut seed = 0x9988_7766_5544_3322u64;
        let pieces = [
            (7usize, PIECE - 11),
            (PIECE + 4, PIECE - 8),
            (2 * PIECE, PIECE),
            (3 * PIECE + 3, PIECE - 9),
            (4 * PIECE, PIECE),
            (5 * PIECE + 13, PIECE - 21),
        ];
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(mut one), Some(mut many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return;
            };
            (one.card, many.card) = (None, None);
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..16u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut now, mut title) = (base.clone(), base.clone());
                for (block, &(at, n)) in pieces.iter().enumerate().filter(|(b, _)| *b != 2) {
                    let mut p = at;
                    while p < at + n {
                        now[p] ^= (round as u8).wrapping_add(1);
                        p += 4096;
                    }
                    now[at + n - 1] ^= (round as u8).wrapping_add(1);
                    title[block * PIECE + 2048..block * PIECE + 2112].fill(0x77);
                }
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&now);
                    *shadow.before.lock().unwrap() = Some(base.clone());
                }
                let mut notes_one = crate::land::Notes::default();
                for &(at, n) in &pieces {
                    // SAFETY: inside owned allocations.
                    unsafe {
                        crate::land::piece_at(
                            a + at,
                            one.data.add(at),
                            one.before.lock().unwrap().as_mut().unwrap().as_mut_ptr().add(at),
                            &[(0, n)],
                            false,
                            &mut notes_one,
                            view,
                            &one,
                        );
                    }
                }
                notes_one.flush();
                crate::land::reset_watch_landing_calls();
                let mask = many.merge_mask_of(0, LEN);
                crate::land::Notes::with_reused(|notes_many| {
                    super::BackLanding::prepare(&many, mask).unwrap().land_pieces_at(&pieces, notes_many, view);
                    notes_many.flush();
                });
                if !view {
                    assert_eq!(crate::land::watch_landing_calls(), 2, "round {round}");
                }
                assert_eq!(bytes(a), bytes(b), "title view={view} round={round}");
                assert_eq!(
                    one.before.lock().unwrap().as_deref(),
                    many.before.lock().unwrap().as_deref(),
                    "before view={view} round={round}"
                );
            }
        }
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    // A pending constructor and the identity of this registration until it publishes.
    building: Option<Arc<Mutex<()>>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BufferTable> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BufferTable> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// [`BUFFERS`] to write, WITHOUT telling the threads' memories to start
/// again ([`FOUND`]).
///
/// Only for taking an entry's copy from `None` to `Some` in [`lookup`]
/// (provenance: Corgansm/victory-corgi 99fab93e2, Corgansm, GPL-3.0-or-later):
/// a remembered answer is a `Weak` of a copy that was handed out; filling in
/// a different entry does not touch it, and this entry had no copy to remember.
/// Everything that changes the map's shape or takes back a copy (`shadow.take()`)
/// keeps [`buffers`].
fn buffers_filling() -> std::sync::RwLockWriteGuard<'static, BufferTable> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers (`VICTORY_QUICK_FIND_SLOTS` sets it;
/// provenance: Corgansm/victory-corgi 99fab93e2, Corgansm, GPL-3.0-or-later).
fn found_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_QUICK_FIND_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n.is_power_of_two())
            .unwrap_or(8192)
    })
}

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // The high bits, then the table's size: `found_most` is a power of two.
    (h >> 32) as usize & (found_most() - 1)
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::Acquire);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out. On x86-64,
    // `Weak::upgrade()` above already executed a `LOCK CMPXCHG` (a full
    // hardware SeqCst barrier), so a compiler fence suffices without an extra
    // redundant `MFENCE` (provenance: ToLIManl/VIctory-Hydra#21 45c0c6dff, justadudeinbulgaria, GPL-3.0-or-later).
    #[cfg(target_arch = "x86_64")]
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::Acquire) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(found_most(), || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BufferTable> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

static MAX_BUFFER_LEN: AtomicU64 = AtomicU64::new(0);

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    MAX_BUFFER_LEN.fetch_max(len, Ordering::Relaxed);
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
            building: None,
        },
    );
    crate::copy_ahead::declared(resource, start);
}

/// With [`crate::copy_ahead`]: makes the copy of the buffer `resource` at
/// `start` if the title has not let it go and no ask made the copy yet.
/// Returns its length and whether a copy was made.
pub(crate) fn copy_ahead_of(resource: usize, start: u64) -> Option<(u64, bool)> {
    let key = (start, resource);
    loop {
        {
            let map = buffers_read();
            let entry = map.get(&key)?;
            if entry.shadow.is_some() {
                return Some((entry.end - start, false));
            }
        }
        let mut map = buffers();
        let entry = map.get_mut(&key)?;
        let len = entry.end - start;
        if entry.shadow.is_some() {
            return Some((len, false));
        }
        let size = len.next_multiple_of(1 << 16);
        let big = cards() && (size >= card_limits().0 || card_all());
        if let Some(placed) = crate::port::place_for(key.0, len, false)
            .or_else(|| if big { None } else { crate::inplace::place_for(key.0, len, false) })
        {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return Some((len, true));
        }
        if wc_bar()
            && is_write_combined(key.0, len)
            && let Some((buffer, data)) = wc_mapped_for(size)
        {
            entry.shadow = Some(mapped_wc_buffer(key.0, len, buffer, data));
            return Some((len, true));
        }
        if crate::port::on() || crate::inplace::level() >= 2 {
            let (buffer, data) = host()?.shared_buffer(size)?;
            entry.shadow = Some(copied_buffer(key.0, len, size, buffer, data));
            return Some((len, true));
        }
        let ticket = entry.building.get_or_insert_with(Default::default).clone();
        drop(map);
        let _only = ticket.lock().unwrap_or_else(|e| e.into_inner());
        {
            let map = buffers_read();
            let Some(entry) = map.get(&key) else {
                return None;
            };
            if entry.shadow.is_some() {
                return Some((entry.end - start, false));
            }
            if !still_building(entry, &ticket) {
                continue;
            }
        }
        let backing = host()?.shared_buffer(size);
        let mut map = buffers();
        if !map.get(&key).is_some_and(|e| still_building(e, &ticket)) {
            drop(map);
            drop(backing);
            continue;
        }
        let (buffer, data) = backing?;
        let entry = map.get_mut(&key)?;
        entry.shadow = Some(copied_buffer(key.0, len, size, buffer, data));
        entry.building = None;
        return Some((len, true));
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], guaranteeing a GPU-writable (`ALLOW_UNORDERED_ACCESS`) host
/// buffer. If the range hits a read-only NVAPI `LOOSE` window, upgrades that
/// window in place to a writable `shared_buffer` and retires the old buffer.
pub(crate) fn find_writable(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup_writable(address, len, false, true)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

/// Distinct `Shadow.buffer` handles overlapping `[start, end)`.
/// Returns `Some(0)` if no `Shadow` exists yet for `[start, end)`, or `None`
/// if more than `out.len()` distinct host buffers overlap.
pub(crate) fn overlapping_host_buffers(
    start: u64,
    end: u64,
    out: &mut [Option<ID3D12Resource>],
) -> Option<usize> {
    use windows::core::Interface;
    for slot in out.iter_mut() {
        *slot = None;
    }
    if start >= end {
        return Some(0);
    }
    let mut len = 0usize;
    let mut push = |buf: &ID3D12Resource| -> bool {
        let raw = buf.as_raw();
        if out[..len]
            .iter()
            .any(|slot| slot.as_ref().is_some_and(|r| r.as_raw() == raw))
        {
            return true;
        }
        if len >= out.len() {
            return false;
        }
        out[len] = Some(buf.clone());
        len += 1;
        true
    };
    {
        let map = buffers_read();
        let floor = start.saturating_sub(MAX_BUFFER_LEN.load(Ordering::Relaxed));
        for (_, entry) in map.range((floor, 0)..(end, 0)) {
            if entry.end > start
                && let Some(shadow) = &entry.shadow
                && !shadow.read_only
                && !push(&shadow.buffer)
            {
                for slot in out[..len].iter_mut() {
                    *slot = None;
                }
                return None;
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if !loose.is_empty() {
            let floor = start.saturating_sub(WINDOW);
            for (&(w_start, w_len), shadow) in loose.range((floor, 0)..(end, 0)) {
                if !shadow.read_only && w_start.saturating_add(w_len) > start && !push(&shadow.buffer) {
                    for slot in out[..len].iter_mut() {
                        *slot = None;
                    }
                    return None;
                }
            }
        }
    }
    if OWN_MADE.load(Ordering::Relaxed) != 0
        && end > EXACT_SPAN[0].load(Ordering::Relaxed)
        && start < EXACT_SPAN[1].load(Ordering::Relaxed)
        && let Some(exact) = &*EXACT.read().unwrap_or_else(|e| e.into_inner())
    {
        for (&(e_start, e_len), (shadow, _, _)) in exact {
            if e_start < end
                && e_start.saturating_add(e_len) > start
                && !push(&shadow.buffer)
            {
                for slot in out[..len].iter_mut() {
                    *slot = None;
                }
                return None;
            }
        }
    }
    Some(len)
}

/// Distinct `Shadow.buffer` handles overlapping `[start, end)` together with each
/// shadow's local byte interval `[local_start, local_end)` for subrange barrier tracking
/// (`VICTORY_P8_SUBRANGE_SET` / `VICTORY_P8_DEFER_BUF`).
pub(crate) fn overlapping_host_buffers_with_ranges(
    start: u64,
    end: u64,
    out: &mut [Option<(ID3D12Resource, u64, u64)>],
) -> Option<usize> {
    use windows::core::Interface;
    for slot in out.iter_mut() {
        *slot = None;
    }
    if start >= end {
        return Some(0);
    }
    let mut len = 0usize;
    let mut push = |shadow: &Shadow| -> bool {
        let s_end = shadow.start.saturating_add(shadow.len);
        let lo = start.max(shadow.start);
        let hi = end.min(s_end);
        if lo >= hi {
            return true;
        }
        let local_start = lo - shadow.start;
        let local_end = hi - shadow.start;
        let raw = shadow.buffer.as_raw();
        if let Some(Some((_, a, b))) = out[..len]
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|(r, _, _)| r.as_raw() == raw))
        {
            *a = (*a).min(local_start);
            *b = (*b).max(local_end);
            return true;
        }
        if len >= out.len() {
            return false;
        }
        out[len] = Some((shadow.buffer.clone(), local_start, local_end));
        len += 1;
        true
    };
    {
        let map = buffers_read();
        let floor = start.saturating_sub(MAX_BUFFER_LEN.load(Ordering::Relaxed));
        for (_, entry) in map.range((floor, 0)..(end, 0)) {
            if entry.end > start
                && let Some(shadow) = &entry.shadow
                && !shadow.read_only
                && !push(shadow)
            {
                for slot in out[..len].iter_mut() {
                    *slot = None;
                }
                return None;
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if !loose.is_empty() {
            let floor = start.saturating_sub(WINDOW);
            for (&(w_start, w_len), shadow) in loose.range((floor, 0)..(end, 0)) {
                if !shadow.read_only && w_start.saturating_add(w_len) > start && !push(shadow) {
                    for slot in out[..len].iter_mut() {
                        *slot = None;
                    }
                    return None;
                }
            }
        }
    }
    if OWN_MADE.load(Ordering::Relaxed) != 0
        && end > EXACT_SPAN[0].load(Ordering::Relaxed)
        && start < EXACT_SPAN[1].load(Ordering::Relaxed)
        && let Some(exact) = &*EXACT.read().unwrap_or_else(|e| e.into_inner())
    {
        for (&(e_start, e_len), (shadow, _, _)) in exact {
            if e_start < end && e_start.saturating_add(e_len) > start && !push(shadow) {
                for slot in out[..len].iter_mut() {
                    *slot = None;
                }
                return None;
            }
        }
    }
    Some(len)
}

/// Distinct `Shadow.buffer` raw pointers (`as_raw() as usize`) overlapping `[start, end)`
/// without COM `AddRef`/`Release` traffic (for `HazardState` named-buffer latching).
pub(crate) fn overlapping_host_buffer_raws(
    start: u64,
    end: u64,
    out: &mut [usize],
) -> Option<usize> {
    use windows::core::Interface;
    if start >= end {
        return Some(0);
    }
    let mut len = 0usize;
    let mut push = |buf: &ID3D12Resource| -> bool {
        let raw = buf.as_raw() as usize;
        if out[..len].contains(&raw) {
            return true;
        }
        if len >= out.len() {
            return false;
        }
        out[len] = raw;
        len += 1;
        true
    };
    {
        let map = buffers_read();
        let floor = start.saturating_sub(MAX_BUFFER_LEN.load(Ordering::Relaxed));
        for (_, entry) in map.range((floor, 0)..(end, 0)) {
            if entry.end > start
                && let Some(shadow) = &entry.shadow
                && !shadow.read_only
                && !push(&shadow.buffer)
            {
                return None;
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if !loose.is_empty() {
            let floor = start.saturating_sub(WINDOW);
            for (&(w_start, w_len), shadow) in loose.range((floor, 0)..(end, 0)) {
                if !shadow.read_only && w_start.saturating_add(w_len) > start && !push(&shadow.buffer) {
                    return None;
                }
            }
        }
    }
    if OWN_MADE.load(Ordering::Relaxed) != 0
        && end > EXACT_SPAN[0].load(Ordering::Relaxed)
        && start < EXACT_SPAN[1].load(Ordering::Relaxed)
        && let Some(exact) = &*EXACT.read().unwrap_or_else(|e| e.into_inner())
    {
        for (&(e_start, e_len), (shadow, _, _)) in exact {
            if e_start < end
                && e_start.saturating_add(e_len) > start
                && !push(&shadow.buffer)
            {
                return None;
            }
        }
    }
    Some(len)
}

/// Select the same registration after locking, before and after a slow allocation.
type BufferTable = BTreeMap<(u64, usize), Entry>;

fn buffer_key(map: &BufferTable, address: u64, end: u64) -> Option<(u64, usize)> {
    map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).map(|(k, _)| *k)
}

fn still_building(entry: &Entry, ticket: &Arc<Mutex<()>>) -> bool {
    entry.building.as_ref().is_some_and(|id| Arc::ptr_eq(id, ticket))
}

/// RAII guard for a pre-allocated card buffer before it is attached to a
/// `Shadow`; rolls back `CARD_BYTES[0]` / `CARD_SMALL_BYTES` if dropped unused
/// on a lookup race.
enum PreallocatedBacking {
    CardCpu {
        on_card: Option<ID3D12Resource>,
        cpu: CpuBacking,
        size: u64,
    },
    Shared(Option<ID3D12Resource>, *mut u8),
}

impl Drop for PreallocatedBacking {
    fn drop(&mut self) {
        if let Self::CardCpu { on_card, size, .. } = self
            && on_card.is_some()
        {
            CARD_BYTES[0].fetch_sub(*size, Ordering::Relaxed);
            if *size < 1 << 20 {
                CARD_SMALL_BYTES.fetch_sub(*size, Ordering::Relaxed);
            }
        }
    }
}

fn make_buffer_backing(
    size: u64,
    try_cpu_card: bool,
    make: &impl Fn(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<PreallocatedBacking> {
    if try_cpu_card
        && card_cpu_staging()
        && let Some(on_card) = card_for(size)
    {
        if let Some(cpu) = CpuBacking::new(size) {
            return Some(PreallocatedBacking::CardCpu {
                on_card: Some(on_card),
                cpu,
                size,
            });
        }
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        if size < 1 << 20 {
            CARD_SMALL_BYTES.fetch_sub(size, Ordering::Relaxed);
        }
        drop(on_card);
    }
    let (buffer, data) = make(size)?;
    Some(PreallocatedBacking::Shared(Some(buffer), data))
}

fn finish_buffer_backing(start: u64, len: u64, size: u64, mut backing: PreallocatedBacking) -> Arc<Shadow> {
    match backing {
        PreallocatedBacking::CardCpu {
            ref mut on_card,
            ref mut cpu,
            ..
        } => {
            let on_card = on_card.take().expect("PreallocatedBacking consumed once");
            let data = cpu.ptr();
            // Move `cpu` out without tripping `Drop` on `on_card` (already `None`).
            let cpu = std::mem::replace(
                cpu,
                CpuBacking {
                    ptr: std::ptr::null_mut(),
                    size: 0,
                },
            );
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", start));
            tracing::info!(
                start = format_args!("{:#x}", start),
                len,
                "a buffer's host copy is in the card's memory"
            );
            // SAFETY: a live buffer.
            let gpu = unsafe { on_card.GetGPUVirtualAddress() };
            if len >= 16 << 20 {
                tracing::info!(
                    start = format_args!("{:#x}", start),
                    len,
                    "large buffer copied to the host"
                );
            } else {
                tracing::debug!(
                    start = format_args!("{:#x}", start),
                    len,
                    "buffer copied to the host"
                );
            }
            let mut shadow = Shadow::new(on_card, data, gpu, start, len);
            shadow.card = Some(Card::new_cpu(cpu, size));
            let shadow = Arc::new(shadow);
            carded(&shadow);
            shadow.elide_note_bounds();
            shadow
        }
        PreallocatedBacking::Shared(ref mut buffer, data) => {
            let buffer = buffer.take().expect("PreallocatedBacking::Shared consumed once");
            copied_buffer(start, len, size, buffer, data)
        }
    }
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    lookup_writable(address, len, any, false)
}

fn lookup_writable(address: u64, len: u64, any: bool, writable: bool) -> Option<Arc<Shadow>> {
    lookup_with_mode(address, len, any, writable, true, |size| host()?.shared_buffer(size))
}

#[cfg_attr(not(test), allow(dead_code))]
fn lookup_with(
    address: u64,
    len: u64,
    any: bool,
    make: impl Fn(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<Arc<Shadow>> {
    lookup_with_mode(address, len, any, false, false, make)
}

fn lookup_with_mode(
    address: u64,
    len: u64,
    any: bool,
    writable: bool,
    try_cpu_card: bool,
    make: impl Fn(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    loop {
        {
            let map = buffers_read();
            match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
                Some((_, Entry { shadow: Some(shadow), .. })) => {
                    if quick {
                        remember(address, len, BUFFERS_CHANGED.load(Ordering::Acquire), shadow);
                    }
                    return Some(shadow.clone());
                }
                Some(_) => {}
                None => {
                    drop(map);
                    return loose(address, end, len <= 1, any, writable);
                }
            }
        }
        // Only fills a copy in, so the threads' memories stay ([`buffers_filling`]).
        let mut map = buffers_filling();
        let Some(key) = buffer_key(&map, address, end) else {
            drop(map);
            return loose(address, end, len <= 1, any, writable);
        };
        let entry = map.get_mut(&key)?;
        if let Some(shadow) = &entry.shadow {
            return Some(shadow.clone());
        }
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        let size = len.next_multiple_of(1 << 16);
        let big = cards() && (size >= card_limits().0 || card_all());
        if let Some(placed) = crate::port::place_for(key.0, len, false)
            .or_else(|| if big { None } else { crate::inplace::place_for(key.0, len, false) })
        {
            let shadow = Arc::new(Shadow::placed(placed, key.0, len, false));
            entry.shadow = Some(shadow.clone());
            drop(map);
            elide::made(&shadow);
            return Some(shadow);
        }
        // Write-combined memory with `VICTORY_WC_BAR`: one buffer in the card's
        // memory that the CPU maps, no CPU's side, nothing sent, and what
        // shaders write stays there ([`wc_bar`]).
        if wc_bar()
            && is_write_combined(key.0, len)
            && let Some((buffer, data)) = wc_mapped_for(size)
        {
            let shadow = mapped_wc_buffer(key.0, len, buffer, data);
            entry.shadow = Some(shadow.clone());
            drop(map);
            elide::made(&shadow);
            return Some(shadow);
        }
        // Keep the original transaction for optional imported/placed memory.
        // The change below can only manufacture independent, untouched backing.
        if crate::port::on() || crate::inplace::level() >= 2 {
            let backing = make_buffer_backing(size, try_cpu_card && big, &make)?;
            let shadow = finish_buffer_backing(key.0, len, size, backing);
            entry.shadow = Some(shadow.clone());
            drop(map);
            elide::made(&shadow);
            return Some(shadow);
        }
        let ticket = entry.building.get_or_insert_with(Default::default).clone();
        drop(map);
        // Never wait for an entry while holding the global table. Other
        // lookups can proceed; followers of this entry cannot allocate twins.
        let _only = ticket.lock().unwrap_or_else(|e| e.into_inner());
        {
            let map = buffers_read();
            if buffer_key(&map, address, end) != Some(key) || !map.get(&key).is_some_and(|e| still_building(e, &ticket)) {
                continue;
            }
        }
        let backing = make_buffer_backing(size, try_cpu_card && big, &make);
        // Only fills a copy in, so the threads' memories stay ([`buffers_filling`]).
        let mut map = buffers_filling();
        if buffer_key(&map, address, end) != Some(key) || !map.get(&key).is_some_and(|e| still_building(e, &ticket)) {
            // Registration was replaced or an overlapping buffer now wins.
            // Drop an unpublished buffer without blocking table readers.
            drop(map);
            drop(backing);
            continue;
        }
        let backing = backing?;
        let entry = map.get_mut(&key)?;
        let shadow = finish_buffer_backing(key.0, len, size, backing);
        entry.shadow = Some(shadow.clone());
        entry.building = None;
        drop(map);
        elide::made(&shadow);
        return Some(shadow);
    }
}

fn mapped_wc_buffer(start: u64, len: u64, buffer: ID3D12Resource, data: *mut u8) -> Arc<Shadow> {
    crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x} mapped on the card"));
    tracing::info!(
        start = format_args!("{start:#x}"),
        len,
        "a write-combined buffer's host copy is in card memory the CPU maps"
    );
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.mapped = true;
    *shadow.wc.get_mut() = 2;
    Arc::new(shadow)
}

/// Publish card bookkeeping before attaching the completed copy to its entry.
fn copied_buffer(start: u64, len: u64, size: u64, buffer: ID3D12Resource, data: *mut u8) -> Arc<Shadow> {
    crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", start));
    // A big one, with `cards`: shaders get a buffer in the card's own
    // memory, and the one just made is the CPU's side.
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", start));
            tracing::info!(
                start = format_args!("{:#x}", start),
                len,
                "a buffer's host copy is in the card's memory"
            );
            (on_card, Some(Card::new(buffer, size)))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", start),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", start),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    let shadow = Arc::new(shadow);
    carded(&shadow);
    if shadow.card.is_some() {
        shadow.elide_note_bounds();
    }
    shadow
}

#[cfg(test)]
mod title_allocation_tests;

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .or(Some(1024));
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_none_or(|v| v != "0"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// Bytes of [`by_address`] copies alive on the card, held to its limit. It
/// was a running total of every copy ever placed, never given back, and the
/// bytes of a refused card buffer stayed in it too: once a session had passed
/// the limit through it, every later copy went to the PC's memory (two shared
/// buffers each) whatever room the card had. The fix is VIctory-xmem's
/// (lobomfz, 7df1fdd).
static BY_ADDRESS_ON_CARD: AtomicU64 = AtomicU64::new(0);

/// Reserves `len` bytes of [`BY_ADDRESS_ON_CARD`] within `most` and makes the
/// card's buffer with `make`; the reservation is undone when the limit would
/// be passed or `make` gives nothing.
fn reserve_by_address<T>(len: u64, most: u64, make: impl FnOnce() -> Option<T>) -> Option<T> {
    reserve_card(&BY_ADDRESS_ON_CARD, len, most, make)
}

fn reserve_card<T>(used: &AtomicU64, len: u64, most: u64, make: impl FnOnce() -> Option<T>) -> Option<T> {
    if used.fetch_add(len, Ordering::Relaxed).saturating_add(len) > most {
        used.fetch_sub(len, Ordering::Relaxed);
        return None;
    }
    let made = make();
    if made.is_none() {
        used.fetch_sub(len, Ordering::Relaxed);
    }
    made
}

#[cfg(test)]
mod by_address_reserve_tests {
    use super::*;

    #[test]
    fn the_count_is_of_copies_alive() {
        let used = AtomicU64::new(0);
        assert_eq!(reserve_card(&used, 60, 100, || Some(())), Some(()));
        assert_eq!(reserve_card(&used, 60, 100, || Some(())), None);
        assert_eq!(used.load(Ordering::Relaxed), 60);
        assert_eq!(reserve_card(&used, 30, 100, || None::<()>), None);
        assert_eq!(used.load(Ordering::Relaxed), 60);
        used.fetch_sub(60, Ordering::Relaxed);
        assert_eq!(reserve_card(&used, 100, 100, || Some(())), Some(()));
    }
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = if card_cpu_staging() {
        let cpu = CpuBacking::new(len)?;
        let ptr = cpu.ptr();
        (CardStaging::Cpu(cpu), ptr)
    } else {
        let (buf, ptr) = host.shared_buffer(len)?;
        crate::host::name(&buf, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
        (CardStaging::D3d(buf), ptr)
    };
    let on_card = if room {
        reserve_by_address(len, most, || host.uav_buffer(len))
    } else {
        None
    };
    let reserved_bytes = if on_card.is_some() { len } else { 0 };
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // Only count actual device-local VRAM in `WINDOW_CARD_BYTES`; shared-memory
    // fallback copies hold 0 card bytes and give 0 back when dropped.
    if reserved_bytes != 0 {
        WINDOW_CARD_BYTES.fetch_add(reserved_bytes, Ordering::Relaxed);
    }
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    let mut card = Card::with_staging(staging, len);
    card.window_bytes = reserved_bytes;
    // Given back to `BY_ADDRESS_ON_CARD` when the copy goes (`Drop`).
    card.reserved_bytes = reserved_bytes;
    shadow.card = Some(card);
    let shadow = Arc::new(shadow);
    carded(&shadow);
    elide::made(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// Count of read-only NVAPI `LOOSE` windows upgraded on demand for UAV access.
static NVAPI_WINDOW_UPGRADED: AtomicU64 = AtomicU64::new(0);

/// Per-key build serialization for `LOOSE` so slow D3D12 / NVAPI / VirtualAlloc
/// allocations run outside `LOOSE.write()` without duplicate twin allocations.
static LOOSE_BUILDING: Mutex<
    Option<std::collections::HashMap<(u64, u64), Arc<Mutex<()>>, std::hash::BuildHasherDefault<crate::host::AddressHash>>>,
> = Mutex::new(None);

fn loose_building_ticket(key: (u64, u64)) -> Arc<Mutex<()>> {
    let mut guard = LOOSE_BUILDING.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .entry(key)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn loose_building_release(key: (u64, u64), ticket: Arc<Mutex<()>>) {
    let mut guard = LOOSE_BUILDING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && let Some(cur) = map.get(&key)
        && Arc::ptr_eq(cur, &ticket)
        && Arc::strong_count(cur) == 2
    {
        map.remove(&key);
    }
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool, writable: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) < now {
            shadow.used.fetch_max(now, Ordering::Relaxed);
        }
        shadow.gpu_hits.fetch_add(1, Ordering::Relaxed);
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    let resolve_key = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| -> (u64, u64) {
        if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // Shared read-lock fast path for all window modes including `fine()`/`tails()`
    // (provenance: aleksesipenko/VIctory-RTX c5e3de3e0; kitty-core/Kitty6 42046f5, GPL-3.0).
    loop {
        let (start, len) = {
            let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let key = resolve_key(&map);
            if let Some(shadow) = map.get(&key)
                && (!writable || !shadow.read_only)
            {
                note(shadow);
                return Some(shadow.clone());
            }
            key
        };
        let ticket = loose_building_ticket((start, len));
        let _only = ticket.lock().unwrap_or_else(|e| e.into_inner());
        let replacing_readonly = {
            let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let current_key = resolve_key(&map);
            if current_key != (start, len) {
                drop(map);
                drop(_only);
                loose_building_release((start, len), ticket);
                continue;
            }
            if let Some(shadow) = map.get(&(start, len)) {
                if !writable || !shadow.read_only {
                    note(shadow);
                    let out = shadow.clone();
                    drop(map);
                    drop(_only);
                    loose_building_release((start, len), ticket);
                    return Some(out);
                }
                Some(shadow.clone())
            } else {
                None
            }
        };
        // All D3D12 / NVAPI / VirtualAlloc resource creation runs outside `LOOSE.write()`.
        let built: Option<Arc<Shadow>> = (|| {
            // In place, if asked for and the window's memory can be opened: the
            // window is the title's own memory, with nothing to copy.
            if replacing_readonly.is_none()
                && let Some(placed) = crate::port::place_for(start, len, true)
                    .or_else(|| crate::inplace::place_for(start, len, true))
            {
                return Some(Arc::new(Shadow::placed(placed, start, len, true)));
            }
            // One buffer in the card's memory, filled by the CPU through the bus.
            // Skip NVAPI read-only window path when a UAV-writable buffer is requested.
            let allow_mapped = !writable || host().is_some_and(|h| h.mapped_card_memory());
            if allow_mapped
                && replacing_readonly.is_none()
                && let Some((buffer, data, read_only)) = window_mapped_for(len)
            {
                crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let mut shadow = Shadow::new(buffer, data, gpu, start, len);
                shadow.window = true;
                shadow.mapped = true;
                shadow.read_only = read_only;
                shadow.placed_ms.store(crate::host::now_ms(), Ordering::Relaxed);
                return Some(Arc::new(shadow));
            }
            // When adaptive VRAM + BAR are active, newly seen windows overflowing BAR start in
            // Tier 3 sysmem and graduate to Tier 2 DEFAULT VRAM only after proving hot & low-dirty.
            let initial_card_ok = !(adaptive_vram_on()
                && host().is_some_and(|h| h.mapped_card_memory() || h.nvapi_window_memory()));
            let (buffer, data, card) = if initial_card_ok
                && card_cpu_staging()
                && let Some(on_card) = window_card_for(len)
            {
                if let Some(cpu) = CpuBacking::new(len) {
                    let ptr = cpu.ptr();
                    crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                    (on_card, ptr, Some(Card::new_cpu(cpu, len)))
                } else {
                    WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                    drop(on_card);
                    let (buffer, data) = host()?.shared_buffer(len)?;
                    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
                    (buffer, data, None)
                }
            } else {
                let (buffer, data) = host()?.shared_buffer(len)?;
                crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
                // With room for windows on the card (`window_card_most`): shaders get a
                // buffer there, and the one just made is the CPU's side.
                match if initial_card_ok { window_card_for(len) } else { None } {
                    Some(on_card) => {
                        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                        (on_card, data, Some(Card::new(buffer, len)))
                    }
                    None => (buffer, data, None),
                }
            };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            tracing::debug!(
                start = format_args!("{start:#x}"),
                len,
                "loose memory copied to the host"
            );
            let mut shadow = Shadow::new(buffer, data, gpu, start, len);
            shadow.window = true;
            if card.is_some() {
                shadow.placed_ms.store(crate::host::now_ms(), Ordering::Relaxed);
            }
            shadow.card = card;
            if let Some(old) = &replacing_readonly {
                shadow.used.store(old.used.load(Ordering::Relaxed), Ordering::Relaxed);
                shadow.asked[0].store(old.asked[0].load(Ordering::Relaxed), Ordering::Relaxed);
                shadow.asked[1].store(old.asked[1].load(Ordering::Relaxed), Ordering::Relaxed);
                shadow.unsized_asks.store(old.unsized_asks.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            Some(Arc::new(shadow))
        })();
        let Some(shadow) = built else {
            drop(_only);
            loose_building_release((start, len), ticket);
            return None;
        };
        let (result, old, unused) = {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&(start, len))
                && (!writable || !existing.read_only)
            {
                note(existing);
                (existing.clone(), None, Some(shadow))
            } else {
                if shadow.card.is_some() {
                    carded(&shadow);
                }
                note(&shadow);
                let old = map.insert((start, len), shadow.clone());
                (shadow, old, None)
            }
        };
        drop(_only);
        loose_building_release((start, len), ticket);
        let inserted_new = unused.is_none();
        drop(unused);
        if inserted_new {
            elide::made(&result);
        }
        if let Some(old) = old {
            let n = NVAPI_WINDOW_UPGRADED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::info!(
                    upgraded = n,
                    start = format_args!("{start:#x}"),
                    len,
                    "NVAPI read-only LOOSE window upgraded to writable UAV buffer on demand"
                );
            }
            crate::host::retire(old);
        }
        return Some(result);
    }
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
type ExactMap = std::collections::HashMap<
    (u64, u64),
    (Arc<Shadow>, AtomicU64, u64),
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

static EXACT: RwLock<Option<ExactMap>> = RwLock::new(None);
static EXACT_TICK: AtomicU64 = AtomicU64::new(0);
static EXACT_SPAN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

#[allow(clippy::type_complexity)]
static EXACT_FREE: Mutex<(Vec<(u64, ID3D12Resource, usize, u64)>, u64)> = Mutex::new((Vec::new(), 0));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    const MOST: u64 = 64 << 20;
    const FREE_MOST: u64 = 64 << 20;
    const REST_MS: u64 = 32;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = EXACT_TICK.fetch_add(1, Ordering::Relaxed) + 1;
    // Lock-shared fast path: cache hits never acquire an exclusive lock.
    {
        let guard = EXACT.read().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = &*guard
            && let Some((shadow, used, _)) = map.get(&(address, len))
        {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let now_ms = crate::host::now_ms();
    let mut evicted_shadows: Vec<(Arc<Shadow>, u64)> = Vec::new();
    {
        let mut guard = EXACT.write().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(|| ExactMap::with_capacity_and_hasher(MANY, Default::default()));
        if let Some((shadow, used, _)) = map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
        if map.len() >= MANY {
            map.retain(|_, (shadow, used, cap)| {
                let keep = Arc::strong_count(shadow) > 1
                    || crate::host::references(&shadow.buffer) > 1
                    || used.load(Ordering::Relaxed) + LATELY > now;
                if !keep {
                    evicted_shadows.push((shadow.clone(), *cap));
                }
                keep
            });
        }
    }
    if !evicted_shadows.is_empty() {
        let mut to_park = Vec::with_capacity(evicted_shadows.len());
        for (shadow, cap) in evicted_shadows {
            let buf = shadow.buffer.clone();
            let ptr = shadow.data as usize;
            drop(shadow);
            to_park.push((cap, buf, ptr, now_ms));
        }
        let mut free = EXACT_FREE.lock().unwrap_or_else(|e| e.into_inner());
        for (cap, buf, ptr, t) in to_park {
            if free.1 + cap <= FREE_MOST {
                free.1 += cap;
                free.0.push((cap, buf, ptr, t));
            }
        }
    }
    let cap = len.next_multiple_of(256).max(65536).next_power_of_two();
    let reused = {
        let mut free = EXACT_FREE.lock().unwrap_or_else(|e| e.into_inner());
        let mut picked = None;
        let mut i = 0;
        while i < free.0.len() {
            let (c, ref buf, _, t) = free.0[i];
            if c == cap && now_ms.saturating_sub(t) >= REST_MS && crate::host::references(buf) == 1 {
                let (c, buf, ptr, _) = free.0.swap_remove(i);
                free.1 = free.1.saturating_sub(c);
                picked = Some((buf, ptr as *mut u8));
                break;
            }
            i += 1;
        }
        picked
    };
    let (buffer, data, was_reused) = match reused {
        Some((buf, data)) => {
            // SAFETY: live mapped allocation of `cap >= len` bytes with no active reader.
            unsafe { std::ptr::write_bytes(data, 0, len as usize) };
            (buf, data, true)
        }
        None => {
            let h = host()?;
            let bar_ok = h
                .video_memory()
                .is_some_and(|[budget, used, ..]| used + cap <= budget / 100 * 98);
            let (buf, data) = match bar_ok.then(|| h.mapped_card_buffer(cap, true)).flatten() {
                Some(made) => made,
                None => h.shared_buffer(cap)?,
            };
            crate::host::name(&buf, || format!("title view {cap:#x}"));
            (buf, data, false)
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    let mut guard = EXACT.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| ExactMap::with_capacity_and_hasher(MANY, Default::default()));
    if let Some((existing, used, _)) = map.get(&(address, len)) {
        used.store(now, Ordering::Relaxed);
        existing.used.store(crate::host::moment(), Ordering::Relaxed);
        let won = existing.clone();
        drop(guard);
        let buf = shadow.buffer.clone();
        let ptr = shadow.data as usize;
        drop(shadow);
        let mut free = EXACT_FREE.lock().unwrap_or_else(|e| e.into_inner());
        if free.1 + cap <= FREE_MOST {
            free.1 += cap;
            free.0.push((cap, buf, ptr, now_ms));
        }
        return Some(won);
    }
    map.insert((address, len), (shadow.clone(), AtomicU64::new(now), cap));
    EXACT_SPAN[0].fetch_min(address, Ordering::Relaxed);
    EXACT_SPAN[1].fetch_max(address.saturating_add(len), Ordering::Relaxed);
    drop(guard);
    elide::made(&shadow);
    if was_reused {
        EXACT_STATS[2].fetch_add(1, Ordering::Relaxed);
    } else {
        EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
        OWN_MADE.fetch_add(1, Ordering::Relaxed);
    }
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made, reused] = [0, 1, 2].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, ExactMap::len);
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies made + {:.1} reused per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames,
        reused as f64 / frames,
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of,
    };

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    #[test]
    fn same_cell_subsumed_loose_keys_prunes_shorter_tails_and_respects_cells_and_writability() {
        let cell0 = 0x1_0000_0000u64;
        let cell1 = cell0 + WINDOW;
        let entries = [
            // Longer tail in cell0 (read-write) subsumes shorter tails in cell0 (both rw and ro).
            (cell0 + 0x10_0000, WINDOW - 0x10_0000, false),
            (cell0 + 0x20_0000, WINDOW - 0x20_0000, false),
            (cell0 + 0x20_0000, 0x10_0000, true),
            // Same start, shorter len: subsumed by longer tail starting at same address.
            (cell0 + 0x10_0000, 0x10_0000, false),
            // Read-only cover in cell1 subsumes read-only child, but MUST NOT subsume writable child.
            (cell1, WINDOW, true),
            (cell1 + 0x10_0000, 0x10_0000, true),
            (cell1 + 0x20_0000, 0x10_0000, false),
            // Cross-cell span from cell0 extending into cell1 must NOT subsume cell1 entries.
            (cell0, 2 * WINDOW, false),
        ];
        let mut got = super::same_cell_subsumed_loose_keys(&entries);
        got.sort_unstable();
        let mut want = vec![
            (cell0 + 0x10_0000, WINDOW - 0x10_0000),
            (cell0 + 0x10_0000, 0x10_0000),
            (cell0 + 0x20_0000, WINDOW - 0x20_0000),
            (cell0 + 0x20_0000, 0x10_0000),
            (cell1 + 0x10_0000, 0x10_0000),
        ];
        want.sort_unstable();
        assert_eq!(got, want);
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod copied_and_take_tests {
    use super::*;

    fn assert_copied_invariants(cp: &CopiedPages, oracle: &[u64]) {
        assert_eq!(cp.at, oracle);
        let expected_uncopied = oracle.iter().filter(|&&v| v == 0).count();
        assert_eq!(cp.uncopied, expected_uncopied);
        assert_eq!(cp.all_copied(), expected_uncopied == 0);
        assert_eq!(cp.copied_count(), oracle.len() - expected_uncopied);
        for (i, &val) in oracle.iter().enumerate() {
            let bit = (cp.uncopied_bits[i / 64] >> (i % 64)) & 1;
            assert_eq!(bit == 1, val == 0, "bitmask mismatch at page {i}");
        }
        if let Some(&last_word) = cp.uncopied_bits.last() {
            let rem = oracle.len() % 64;
            if rem != 0 {
                assert_eq!(last_word >> rem, 0, "unused high bits must stay zero");
            }
        }
    }

    #[test]
    fn copied_pages_bitmask_matches_dense_oracle_across_word_boundaries() {
        for pages in [0usize, 1, 63, 64, 65, 127, 128, 129, 257] {
            let mut cp = CopiedPages::new(pages);
            let mut oracle = vec![0u64; pages];
            assert_copied_invariants(&cp, &oracle);

            // Out-of-bounds set is a no-op.
            cp.set(pages, 42);
            cp.set(pages.saturating_add(100), 99);
            assert_copied_invariants(&cp, &oracle);

            // Mark selected pages copied across 64-page word boundaries.
            for idx in 0..pages {
                if idx % 3 != 0 || idx % 64 == 0 || idx % 64 == 63 {
                    let seq = (idx as u64 % 7) + 1;
                    cp.set(idx, seq);
                    oracle[idx] = seq;
                }
            }
            assert_copied_invariants(&cp, &oracle);

            // Reset a subset back to 0 and update existing non-zero entries.
            for idx in (0..pages).step_by(11) {
                cp.set(idx, 0);
                oracle[idx] = 0;
            }
            for idx in (1..pages).step_by(13) {
                let seq = 100 + idx as u64;
                cp.set(idx, seq);
                oracle[idx] = seq;
            }
            assert_copied_invariants(&cp, &oracle);

            // Compare `range_all_copied` and `next_uncopied` against dense scans.
            let probes: Vec<usize> = [0, 1, 2, 62, 63, 64, 65, 126, 127, 128, 129, pages.saturating_sub(1)]
                .into_iter()
                .filter(|&i| i < pages)
                .collect();
            for &lo in &probes {
                for &hi in &probes {
                    if lo > hi {
                        continue;
                    }
                    let expected_all = oracle[lo..=hi].iter().all(|&v| v != 0);
                    assert_eq!(cp.range_all_copied(lo, hi), expected_all, "pages={pages} {lo}..={hi}");
                    let expected_next = (lo..=hi).find(|&i| oracle[i] == 0);
                    assert_eq!(cp.next_uncopied(lo, hi), expected_next, "pages={pages} {lo}..={hi}");
                }
            }

            // Fill remaining pages and confirm fast-path completion.
            for idx in 0..pages {
                cp.set(idx, 500 + idx as u64);
                oracle[idx] = 500 + idx as u64;
            }
            assert_copied_invariants(&cp, &oracle);
            if pages > 0 {
                assert!(cp.range_all_copied(0, pages - 1));
                assert_eq!(cp.next_uncopied(0, pages - 1), None);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_stale_oracle(
        oracle: &mut [u64],
        base: usize,
        start: usize,
        end: usize,
        from: usize,
        to: usize,
        now: u64,
        ranged: u64,
        written: &[(usize, u64)],
    ) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
        let mut runs = Vec::new();
        let mut again_at = Vec::new();
        if from >= to {
            return (runs, again_at);
        }
        let mut run: Option<(usize, bool)> = None;
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = written
                .binary_search_by_key(&page, |&(p, _)| p)
                .map_or(0, |i| written[i].1);
            let at = &mut oracle[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        (runs, again_at)
    }

    #[test]
    fn plan_stale_matches_dense_oracle_with_ranged_and_partial_init() {
        const PAGES: usize = 160;
        let base = 0x400usize;
        let start = base * PAGE + 123;
        let end = (base + PAGES) * PAGE - 77;

        let mut oracle = vec![0u64; PAGES];
        let mut fast = CopiedPages::new(PAGES);

        // Partial initialization spanning 64-page word boundaries.
        for idx in (0..PAGES).filter(|i| i % 3 != 0 || *i == 63 || *i == 64 || *i == 127 || *i == 128) {
            let seq = (idx as u64 % 5) + 1;
            oracle[idx] = seq;
            fast.set(idx, seq);
        }

        let written = [
            (base - 2, 99),
            (base + 1, 10),
            (base + 2, 10),
            (base + 63, 2),
            (base + 64, 12),
            (base + 65, 12),
            (base + 66, 12),
            (base + 127, 15),
            (base + 128, 1),
            (base + 159, 20),
            (base + PAGES + 5, 99),
        ];

        // Mix unaligned ranges, partial pages, `ranged == 0`, and `ranged > 0`.
        let queries = [
            (start, start + 16, 0u64),
            (start, start + 16, 5u64),
            (start, (base + 4) * PAGE, 0u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 0u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 11u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 25u64),
            ((base + 126) * PAGE, (base + 130) * PAGE, 0u64),
            (start, end, 0u64),
            // Once fully initialized, verify clean and dirty fast paths.
            (start, end, 0u64),
            (start, end, 50u64),
        ];

        for (step, &(from, to, ranged)) in queries.iter().enumerate() {
            let now = 30 + step as u64;
            let expected = plan_stale_oracle(&mut oracle, base, start, end, from, to, now, ranged, &written);
            let got = fast.plan_stale(base, start, end, from, to, now, ranged, &written);
            assert_eq!(got, expected, "step {step} [{from:#x}..{to:#x}) ranged={ranged}");
            assert_copied_invariants(&fast, &oracle);
        }
    }

    #[test]
    fn stale_pages_in_and_has_stale_in_match_dense_oracle() {
        const PAGES: usize = 140;
        let base = 0x200usize;
        let mut oracle = vec![0u64; PAGES];
        let mut fast = CopiedPages::new(PAGES);
        for idx in (0..PAGES).filter(|i| i % 4 != 0) {
            let seq = (idx as u64 % 6) + 1;
            oracle[idx] = seq;
            fast.set(idx, seq);
        }
        let written = [
            (base - 3, 50),
            (base + 1, 10),
            (base + 63, 2),
            (base + 64, 10),
            (base + 127, 10),
            (base + 128, 1),
            (base + 139, 10),
            (base + PAGES + 2, 50),
        ];
        let at = |p: usize| p * PAGE;
        let ranges = [
            (at(base), at(base)),
            (at(base - 4), at(base)),
            (at(base + PAGES), at(base + PAGES + 4)),
            (at(base) + 17, at(base + 3) + 5),
            (at(base + 62), at(base + 67)),
            (at(base + 125), at(base + 131)),
            (at(base - 2), at(base + PAGES + 3)),
        ];
        for &(a, e) in &ranges {
            let expected = stale_pages_in(base, &oracle, a, e, &written);
            assert_eq!(fast.stale_pages_in(base, a, e, &written), expected, "[{a:#x}..{e:#x})");
            assert_eq!(fast.has_stale_in(base, a, e, &written), !expected.is_empty(), "[{a:#x}..{e:#x})");
        }
        // Mark all pages copied and re-verify fast path.
        for idx in 0..PAGES {
            oracle[idx] = 5;
            fast.set(idx, 5);
        }
        for &(a, e) in &ranges {
            let expected = stale_pages_in(base, &oracle, a, e, &written);
            assert_eq!(fast.stale_pages_in(base, a, e, &written), expected, "all-copied [{a:#x}..{e:#x})");
            assert_eq!(fast.has_stale_in(base, a, e, &written), !expected.is_empty(), "all-copied [{a:#x}..{e:#x})");
        }
    }

    #[test]
    fn lock_free_pending_mirror_matches_pending_state() {
        for card in [false, true] {
            let mut buf = vec![0x5Au8; 2 * PAGE];
            let start = buf.as_ptr() as usize;
            let shadow = Shadow::unbacked(start as u64, buf.as_mut_ptr(), buf.len() as u64, card);
            assert!(!shadow.writes_pending());
            assert!(!shadow.has_pending.load(Ordering::Acquire));
            assert!(!shadow.writes_pending_in(start, start + PAGE));
            assert!(!shadow.stale_under_writes(start, PAGE));
            let mut runs = 16;
            assert!(!shadow.merge_under_writes(start, PAGE, &mut runs));

            let r1 = (start, start + 4096);
            let r2 = (start + PAGE, start + PAGE + 4096);
            shadow.writing(r1.0, r1.1 - r1.0);
            if !card {
                take_snapshots();
            }
            assert!(shadow.writes_pending());
            assert!(shadow.has_pending.load(Ordering::Acquire));
            assert!(shadow.writes_pending_in(r1.0, r1.1));
            assert!(!shadow.writes_pending_in(r2.0, r2.1));

            // Duplicate declaration keeps mirror set.
            shadow.writing(r1.0, r1.1 - r1.0);
            shadow.writing(r2.0, r2.1 - r2.0);
            if !card {
                take_snapshots();
            }
            assert!(shadow.writes_pending());
            assert!(shadow.writes_pending_in(r2.0, r2.1));

            // Completing one range leaves mirror true while the other remains pending.
            shadow.copy_back_done(&[r1]);
            assert!(shadow.writes_pending());
            assert!(shadow.has_pending.load(Ordering::Acquire));
            assert!(!shadow.writes_pending_in(r1.0, r1.1));
            assert!(shadow.writes_pending_in(r2.0, r2.1));

            // Completing the last range clears the mirror.
            shadow.copy_back_done(&[r2]);
            assert!(!shadow.writes_pending());
            assert!(!shadow.has_pending.load(Ordering::Acquire));
            assert!(!shadow.writes_pending_in(start, start + 2 * PAGE));
        }
    }

    #[test]
    fn lock_free_card_dirty_and_sent_mirrors_match_transitions() {
        let mut title = vec![0x11u8; PAGE];
        let mut side = vec![0x11u8; PAGE];
        let start = title.as_ptr() as usize;
        let shadow = Shadow::unbacked(start as u64, side.as_mut_ptr(), side.len() as u64, true);
        let _tracked = shadow.track_carded_test();
        let card = shadow.card.as_ref().expect("carded copy");

        assert!(!card.has_dirty.load(Ordering::Acquire));
        assert!(!card.has_sent.load(Ordering::Acquire));
        assert!(shadow.card_dirty_now().is_empty());

        // Empty range does not mark dirty.
        shadow.card_changed(64, 64);
        assert!(!card.has_dirty.load(Ordering::Acquire));

        // Recording runs sets `has_dirty` and exposes them via `card_dirty_now`.
        shadow.card_changed_runs([(16, 32), (32, 48), (128, 160)].into_iter());
        assert!(card.has_dirty.load(Ordering::Acquire));
        assert_eq!(shadow.card_dirty_now(), [(16, 48), (128, 160)]);

        // `card_dirty` collects and clears `has_dirty` (and populates `sent` if relay is on).
        let (taken, _) = card_dirty(10);
        let mine = taken
            .iter()
            .find(|(s, _)| Arc::ptr_eq(s, &shadow))
            .map(|(_, r)| r.clone())
            .unwrap_or_default();
        assert_eq!(mine, [(16, 48), (128, 160)]);
        assert!(!card.has_dirty.load(Ordering::Acquire));
        assert!(shadow.card_dirty_now().is_empty());
        assert_eq!(card.has_sent.load(Ordering::Acquire), relay());

        // `send_up` transitions dirty -> sent and clears `has_sent` once pruned.
        shadow.card_changed(256, 320);
        assert!(card.has_dirty.load(Ordering::Acquire));
        assert_eq!(shadow.send_up(20, 0), [(256, 320)]);
        assert!(!card.has_dirty.load(Ordering::Acquire));
        assert!(card.has_sent.load(Ordering::Acquire));
        assert!(shadow.send_up(21, 20).is_empty());
        assert!(!card.has_sent.load(Ordering::Acquire));

        // `take_dirty` clears `has_dirty`.
        shadow.card_changed(400, 464);
        assert!(card.has_dirty.load(Ordering::Acquire));
        assert_eq!(shadow.take_dirty(), [(400, 464)]);
        assert!(!card.has_dirty.load(Ordering::Acquire));

        // Verify `card_merge_relay` across all 4 `(has_dirty, has_sent)` mirror combinations.
        for &(with_dirty, with_sent) in &[(false, false), (true, false), (false, true), (true, true)] {
            title.fill(0x20);
            side.fill(0x20);
            let mut gpu = vec![0x20u8; 256];
            // GPU wrote [0..16), [64..80), [128..144).
            gpu[0..16].fill(0xA1);
            gpu[64..80].fill(0xA2);
            gpu[128..144].fill(0xA3);
            if with_dirty {
                title[64..80].fill(0x71);
                side[64..80].fill(0x71);
                shadow.card_changed(64, 80);
            }
            if with_sent {
                title[128..144].fill(0x72);
                side[128..144].fill(0x72);
                shadow.card_changed(128, 144);
                shadow.send_up(30, 0);
                // Re-apply dirty after `send_up` cleared it when testing both together.
                if with_dirty {
                    shadow.card_changed(64, 80);
                }
            }
            assert_eq!(card.has_dirty.load(Ordering::Acquire), with_dirty);
            assert_eq!(card.has_sent.load(Ordering::Acquire), with_sent);

            let mut scratch = Vec::new();
            let _ = shadow.card_merge_relay(0, &gpu, 25, &mut scratch);
            assert_eq!(&title[0..16], &[0xA1; 16], "dirty={with_dirty} sent={with_sent}");
            assert_eq!(
                &title[64..80],
                if with_dirty { &[0x71; 16] } else { &[0xA2; 16] },
                "dirty={with_dirty} sent={with_sent}"
            );
            assert_eq!(
                &title[128..144],
                if with_sent { &[0x72; 16] } else { &[0xA3; 16] },
                "dirty={with_dirty} sent={with_sent}"
            );

            // Reset dirty and sent before the next case.
            shadow.take_dirty();
            shadow.send_up(31, 30);
            assert!(!card.has_dirty.load(Ordering::Acquire));
            assert!(!card.has_sent.load(Ordering::Acquire));
        }
    }

    #[test]
    fn word_runs_and_put_match_scalar_across_alignments_and_tails() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let lengths = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31, 32, 33, 35, 36, 63, 64, 65, 252, 255, 256,
            257, 259, 260, 287, 288, 289, 511, 512, 515, 4096, 4099,
        ];
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for &len in &lengths {
                let held_base: Vec<u8> = (0..len).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();

                // Check identical, all-differing, boundary-byte, and mixed sparse/dense patterns.
                for pattern in 0..4 {
                    let mut title = held_base.clone();
                    match pattern {
                        0 => {}
                        1 => {
                            for b in &mut title {
                                *b ^= 0xFF;
                            }
                        }
                        2 => {
                            for &pos in &[0usize, 1, 2, 3, 4, 31, 32, 33, 255, 256, 257, len.saturating_sub(1)] {
                                if pos < len {
                                    title[pos] ^= 0x5A;
                                }
                            }
                        }
                        _ => {
                            let edits = ((next() as usize) % 24).min(len);
                            for _ in 0..edits {
                                let pos = (next() as usize) % len;
                                let span = [1usize, 2, 4, 12, 40][(next() as usize) % 5].min(len - pos);
                                for b in &mut title[pos..pos + span] {
                                    *b ^= 0x3C;
                                }
                            }
                        }
                    }

                    let expected = dword_runs(at, &held_base, &title, 0);
                    assert_eq!(
                        word_runs(at, &title, &held_base),
                        expected,
                        "word_runs at={at:#x} len={len} pattern={pattern}"
                    );

                    let mut held_put = held_base.clone();
                    assert_eq!(
                        word_runs_put(at, &title, &mut held_put),
                        expected,
                        "word_runs_put at={at:#x} len={len} pattern={pattern}"
                    );
                    assert_eq!(held_put, title, "word_runs_put bytes at={at:#x} len={len} pattern={pattern}");

                    let mut held_chunk = held_base.clone();
                    assert_eq!(
                        take_chunk(at, &title, &mut held_chunk, false),
                        expected,
                        "take_chunk(!whole) at={at:#x} len={len} pattern={pattern}"
                    );
                    assert_eq!(held_chunk, title);

                    let mut held_whole = held_base.clone();
                    let expected_whole = if len == 0 { Vec::new() } else { vec![(0, len)] };
                    assert_eq!(take_chunk(at, &title, &mut held_whole, true), expected_whole);
                    assert_eq!(held_whole, title);
                }
            }
        }
    }

    #[test]
    fn shadow_take_matches_scalar_oracle_across_alignments_and_pages() {
        let total = 2 * PAGE + 515;
        let mut title_mem: Vec<u8> = (0..total).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        let initial_side = title_mem.clone();

        // Mutate bytes spanning prefix, 32B/256B boundaries, cross-page boundary, and unaligned tail.
        for &pos in &[
            1usize,
            2,
            19,
            255,
            256,
            257,
            4095,
            4096,
            PAGE - 3,
            PAGE - 1,
            PAGE,
            PAGE + 3,
            PAGE + 300,
            2 * PAGE + 514,
        ] {
            title_mem[pos] ^= 0x6B;
        }

        let start = title_mem.as_ptr() as usize;
        for &(from_off, to_off) in &[
            (0usize, total),
            (1, total - 2),
            (3, PAGE + 37),
            (PAGE - 5, PAGE + 261),
            (PAGE + 2, PAGE + 291),
        ] {
            let mut side = initial_side.clone();
            let copy = Shadow::unbacked(start as u64, side.as_mut_ptr(), total as u64, true);
            copy.keep_stores();

            // `known = true`: compare and update changed dwords only.
            let taken = copy.take(start + from_off, start + to_off, true);
            assert_eq!(taken, to_off - from_off);
            let got_dirty = joined(copy.take_dirty());

            // Scalar oracle across the exact same page-split chunks as `Shadow::take`.
            let mut oracle_side = initial_side.clone();
            let mut oracle_dirty = Vec::new();
            let mut at = start + from_off;
            let to = start + to_off;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let off = at - start;
                let runs = dword_runs(at, &oracle_side[off..off + n], &title_mem[off..off + n], 0);
                for (a, len) in runs {
                    oracle_side[off + a..off + a + len].copy_from_slice(&title_mem[off + a..off + a + len]);
                    oracle_dirty.push((off + a, off + a + len));
                }
                at += n;
            }
            assert_eq!(side, oracle_side, "bytes [{from_off}..{to_off})");
            assert_eq!(got_dirty, joined(oracle_dirty), "dirty [{from_off}..{to_off})");

            // `known = false` with no `card.before`: takes the whole range.
            let mut side_whole = vec![0u8; total];
            let copy_whole = Shadow::unbacked(start as u64, side_whole.as_mut_ptr(), total as u64, true);
            copy_whole.keep_stores();
            assert_eq!(copy_whole.take(start + from_off, start + to_off, false), to_off - from_off);
            assert_eq!(&side_whole[from_off..to_off], &title_mem[from_off..to_off]);
            assert_eq!(joined(copy_whole.take_dirty()), [(from_off, to_off)]);
        }
    }

    #[test]
    #[ignore = "manual benchmark: cargo test -p victory-gpu --release bench_copied_pages_and_word_runs -- --ignored --nocapture"]
    fn bench_copied_pages_and_word_runs() {
        use std::time::Instant;
        const MIB: usize = 1 << 20;

        {
            const PAGES: usize = 2560;
            let base = 0x1000usize;
            let mut cp = CopiedPages::new(PAGES);
            for i in 0..PAGES {
                cp.set(i, 1);
            }
            let written = [(base + 10, 2), (base + 500, 2), (base + 1200, 2), (base + 2500, 2)];
            let (start, end) = (base * PAGE, (base + PAGES) * PAGE);
            let iters = 20_000u32;
            let t0 = Instant::now();
            let mut runs = 0usize;
            for i in 0..iters {
                let (r, _) = cp.plan_stale(base, start, end, start, end, 3 + u64::from(i), 0, &written);
                runs += r.len();
            }
            std::hint::black_box(runs);
            let ns = t0.elapsed().as_nanos() as f64 / f64::from(iters);
            eprintln!("plan_stale (160 MiB, 4 dirty): {ns:8.1} ns/call");
        }

        {
            const LEN: usize = 64 * MIB;
            let held_init: Vec<u8> = (0..LEN).map(|i| (i.wrapping_mul(17) & 0xff) as u8).collect();
            let mut title = held_init.clone();
            for off in (0..LEN).step_by(4096) {
                title[off] ^= 0x55;
                title[off + 64] ^= 0x33;
            }

            let t0 = Instant::now();
            let mut scalar_runs = 0usize;
            for c in 0..(LEN / PAGE) {
                let lo = c * PAGE;
                scalar_runs += dword_runs(lo, &held_init[lo..lo + PAGE], &title[lo..lo + PAGE], 0).len();
            }
            std::hint::black_box(scalar_runs);
            let scalar_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut held_avx2 = held_init.clone();
            let t0 = Instant::now();
            let mut avx2_runs = 0usize;
            for c in 0..(LEN / PAGE) {
                let lo = c * PAGE;
                avx2_runs += word_runs_put(lo, &title[lo..lo + PAGE], &mut held_avx2[lo..lo + PAGE]).len();
            }
            std::hint::black_box(avx2_runs);
            let avx2_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(avx2_runs, scalar_runs);
            assert_eq!(held_avx2, title);

            eprintln!("64 MiB Shadow::take diff: scalar {scalar_ms:.2} ms | AVX2 word_runs_put {avx2_ms:.2} ms");
        }
    }
}

#[cfg(test)]
mod clean_stamp_tests {
    use super::*;

    #[test]
    fn clean_stamp_caches_published_range_and_invalidates_on_changes() {
        const CHILD: &str = "VICTORY_TEST_CLEAN_STAMP_MODE";
        if let Ok(expected_mode) = std::env::var(CHILD) {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
                UnmapViewOfFile,
            };

            let expected: u8 = expected_mode.parse().unwrap();
            assert_eq!(crate::copystep::clean_stamp(), expected);

            // SAFETY: fresh 2-block pagefile section mapped read-write for this test.
            let (section, view) = unsafe {
                let section = CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    (2 * PAGE) as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize;
                (section, view)
            };
            assert_ne!(view, 0);

            let mut staging = vec![0u8; 2 * PAGE];
            let copy = Shadow::unbacked(view as u64, staging.as_mut_ptr(), (2 * PAGE) as u64, true);

            // Initial update guards the mapped view, copies bytes, and publishes both blocks.
            assert_eq!(copy.update(view, 2 * PAGE), 2 * PAGE);
            assert!(crate::watch::known_by_bits(view, view + 2 * PAGE));

            // First `nothing_new` checks bits + journal and stamps `clean` when enabled.
            assert!(copy.nothing_new(view, 2 * PAGE));
            let first = *copy.clean.lock().unwrap_or_else(|e| e.into_inner());
            if expected == 0 {
                assert_eq!(first, (0, 0, 0));
            } else {
                assert_ne!(first.0, 0);
                assert_eq!((first.1, first.2), (view, view + 2 * PAGE));
            }

            // Subrange check stays clean and keeps the wider cached stamp.
            assert!(copy.nothing_new(view + 128, PAGE));
            assert_eq!(*copy.clean.lock().unwrap_or_else(|e| e.into_inner()), first);

            // Opening block 0 for a title write bumps block 0 only.
            crate::watch::opened_for_writing(view);
            // SAFETY: block 0 was opened for writing above and lies inside our mapped view.
            unsafe { (view as *mut u8).write_volatile(0x5A) };
            if expected != 0 {
                assert!(!crate::watch::blocks_unchanged_since(view, view + PAGE, first.0));
                assert!(crate::watch::blocks_unchanged_since(view + PAGE, view + 2 * PAGE, first.0));
            }
            assert!(!copy.nothing_new(view, PAGE));
            assert!(copy.nothing_new(view + PAGE, PAGE));

            // Re-refreshing block 0 re-publishes it; checking the full range advances the stamp.
            assert_eq!(copy.update(view, PAGE), PAGE);
            assert_eq!(staging[0], 0x5A);
            assert!(copy.nothing_new(view, 2 * PAGE));
            let second = *copy.clean.lock().unwrap_or_else(|e| e.into_inner());
            if expected == 0 {
                assert_eq!(second, (0, 0, 0));
            } else {
                assert!(second.0 > first.0);
                assert_eq!((second.1, second.2), (view, view + 2 * PAGE));
            }

            // Declaring a shader write invalidates the cached clean stamp.
            copy.writing(view, 4096);
            assert_eq!(*copy.clean.lock().unwrap_or_else(|e| e.into_inner()), (0, 0, 0));
            assert!(!copy.nothing_new(view, PAGE));

            crate::watch::title_memory_unmapping(view, 2 * PAGE);
            // SAFETY: our mapped view and section handle, no longer referenced.
            unsafe {
                assert_ne!(
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: view as *mut _,
                    }),
                    0
                );
                assert_ne!(CloseHandle(section), 0);
            }
            return;
        }

        for (env_val, expected_mode) in [
            (None, "1"),
            (Some("1"), "1"),
            (Some("verify"), "2"),
            (Some("0"), "0"),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "shadow::clean_stamp_tests::clean_stamp_caches_published_range_and_invalidates_on_changes",
            ])
            .env(CHILD, expected_mode);
            if let Some(v) = env_val {
                cmd.env("VICTORY_CLEAN_STAMP", v);
            } else {
                cmd.env_remove("VICTORY_CLEAN_STAMP");
            }
            let run = cmd.output().unwrap();
            assert!(
                run.status.success(),
                "VICTORY_CLEAN_STAMP={env_val:?} (expected {expected_mode}): stdout={}\nstderr={}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, wc_no_back, wc_no_back_min, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64 + 0x10_0000, 0x1000),
            "decommitted sub-range cleared"
        );
        assert!(
            !is_write_combined(base as u64, 0x20_0000),
            "span crossing decommitted hole is not whole-WC"
        );
        assert!(
            is_write_combined(base as u64, 0x1000),
            "unfreed prefix stays WC under sub-range splitting"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
        if std::env::var_os("VICTORY_WC_NO_BACK").is_none() {
            assert!(wc_no_back());
        }
        if std::env::var_os("VICTORY_WC_NO_BACK_MIN_KB").is_none() {
            assert_eq!(wc_no_back_min(), 1024 * 1024);
        }
    }
}

#[cfg(test)]
mod window_and_wc_tests {
    #[test]
    fn rebar_window_budget_and_line_scale_with_vram() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(super::default_window_bar_mb(Some(6 * GIB)), 0);
        assert_eq!(super::default_window_bar_mb(Some(8_500 * MIB)), 1792);
        assert_eq!(super::default_window_bar_mb(Some(10_600 * MIB)), 2432);
        assert_eq!(super::default_window_card_mb(Some(10_600 * MIB)), 1280);
        assert_eq!(super::default_window_bar_mb(Some(15_450 * MIB)), 3072);
        assert_eq!(super::default_window_bar_mb(Some(24 * GIB)), 5120);
        assert_eq!(super::default_window_card_percent(10_600 * MIB, true), 90);
        assert_eq!(super::default_window_card_percent(10_600 * MIB, false), 84);
        let b = 10_600 * MIB;
        assert_eq!(super::window_line(b, 88, 3072 * MIB, b / 100 * 91), b / 100 * 80);
        assert_eq!(super::window_line(b, 90, 3072 * MIB, b / 100 * 92), b / 100 * 86);
        assert_eq!(super::window_line(b, 88, 0, b / 100 * 91), b / 100 * 88);
    }

    #[test]
    fn copy_all_wc_preserves_unaligned_heads_tails_and_parallel_chunks() {
        let len: usize = (384 << 10) + 73;
        let src: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8).collect();
        let mut dst = vec![0xa5u8; len + 64];
        for (s_off, d_off, n) in [
            (0usize, 3usize, 19usize),
            (19, 22, 517),
            (536, 539, 1024 + 13),
            (1573, 1576, len - 1573),
        ] {
            super::copy_all_wc(vec![(
                src.as_ptr() as usize + s_off,
                dst.as_mut_ptr() as usize + d_off,
                n,
            )]);
        }
        assert_eq!(&dst[..3], &[0xa5; 3]);
        assert_eq!(&dst[3..3 + len], &src[..]);
        assert!(dst[3 + len..].iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn adaptive_vram_scales_12_16_24_32gb_with_hysteresis_and_pressure() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let p12 = super::compute_adaptive_budget(10_700 * MIB, true, false, false, 0, 10_700 * MIB, None, None);
        let p16 = super::compute_adaptive_budget(15 * GIB, true, false, false, 0, 15 * GIB, None, None);
        let p24 = super::compute_adaptive_budget(23 * GIB, true, false, false, 0, 23 * GIB, None, None);
        let p32 = super::compute_adaptive_budget(30 * GIB, true, false, false, 0, 30 * GIB, None, None);

        // Strictly monotonic scaling from 12 GB (RTX 5070) -> 16 -> 24 -> 32 GB (RTX 5090).
        assert!(p12.bar_cap > 2500 * MIB && p12.bar_cap < 3000 * MIB);
        assert!(p12.card_cap > 2000 * MIB, "Tier 2 local DEFAULT VRAM enabled alongside BAR");
        assert!(p16.bar_cap > p12.bar_cap && p24.bar_cap > p16.bar_cap && p32.bar_cap > p24.bar_cap);
        assert!(p32.bar_cap >= 7 * GIB, "RTX 5090 exploits larger BAR cap without 5070 cap");
        assert!(p32.card_cap >= 7 * GIB, "RTX 5090 exploits larger local DEFAULT VRAM cap");
        assert!(p32.admit_line > 27 * GIB);

        // Hysteresis deadband: admit < evict < hard across every GPU class.
        for p in [p12, p16, p24, p32] {
            assert!(p.admit_line < p.evict_line, "hysteresis band required");
            assert!(p.evict_line < p.hard_line, "hard ceiling above evict line");
            assert!(p.evict_line - p.admit_line >= 256 * MIB);
        }

        // Texture streaming pressure pulls admission and eviction lines down cleanly.
        let p12_tex = super::compute_adaptive_budget(10_700 * MIB, true, true, false, 0, 10_700 * MIB, None, None);
        assert!(p12_tex.admit_line < p12.admit_line);
        assert!(p12_tex.evict_line < p12.evict_line);
        assert!(p12_tex.tex_pressured);
    }

    #[test]
    fn adaptive_vram_classifies_bar_default_and_sysmem_tiers() {
        use super::{PromoteTier, classify_promote_tier, promote_priority_score};
        const MIB: u64 = 1 << 20;

        // Cold / ephemeral (< 3 hits) stays in sysmem.
        assert_eq!(classify_promote_tier(4 * MIB, 2, 0, 0, true, true), PromoteTier::Sysmem);
        // Hot window with BAR room goes to Tier 1 BAR (even with CPU updates).
        assert_eq!(classify_promote_tier(4 * MIB, 20, 10, 512 * 1024, true, true), PromoteTier::Bar);
        // BAR full + GPU-read-dominant / low-CPU-dirty overflows cleanly to Tier 2 DEFAULT VRAM.
        assert_eq!(classify_promote_tier(4 * MIB, 50, 2, 16 * 1024, false, true), PromoteTier::DefaultCard);
        // BAR full + high-CPU-dirty stays in Tier 3 sysmem (no two-sided staging thrash).
        assert_eq!(classify_promote_tier(4 * MIB, 20, 15, 2 * MIB, false, true), PromoteTier::Sysmem);
        // Higher GPU-read bandwidth / lower dirty churn scores higher.
        assert!(promote_priority_score(4 * MIB, 100, 0) > promote_priority_score(4 * MIB, 100, 10));
        assert!(promote_priority_score(4 * MIB, 100, 0) > promote_priority_score(1 * MIB, 100, 0));
    }

    #[test]
    fn select_cold_pinned_evictions_orders_oldest_first_and_respects_caps() {
        const MIB: u64 = 1 << 20;
        let items = vec![
            ((0x3000, 16 * MIB), 300),
            ((0x1000, 12 * MIB), 100),
            ((0x2000, 12 * MIB), 200),
            ((0x4000, 12 * MIB), 400),
        ];
        // Max 32 MiB cap picks oldest 0x1000 (12 MiB) + 0x2000 (12 MiB) = 24 MiB, skips 0x3000 (would be 40 > 32) and 0x4000 (36 > 32).
        let picked = super::select_cold_pinned_evictions(items.clone(), 8, 32 * MIB);
        assert_eq!(picked, vec![(0x1000, 12 * MIB, true), (0x2000, 12 * MIB, true)]);
        // Count cap strictly bounds selection.
        let capped = super::select_cold_pinned_evictions(items, 1, 64 * MIB);
        assert_eq!(capped, vec![(0x1000, 12 * MIB, true)]);
    }
}
