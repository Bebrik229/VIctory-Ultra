//! GPU timestamp profiler for our own card passes, title compute dispatches,
//! and title graphics/mesh draws (`VICTORY_OUR_PASS_TIMING`; off by default;
//! zero runtime overhead when unset; available in release builds).
//!
//! Levels (`VICTORY_OUR_PASS_TIMING=<mask>`):
//! - `1` (`OURS`): runtime card passes (`card-send`, `card-hash`, `card-compare`,
//!   `card-steps`, `indirect-clamp`, `batch-clamp`, `indirect-budget`,
//!   `ambient-*`, `reflect-hold`, `plane-pass`, `twin-copy`, `texture-upload`,
//!   `alias-copy`, `placed-copy`, `texture-back`, `present-copy`).
//! - `2` (`TITLE`): title compute dispatches by 16-hex-digit CS hash (top 30).
//! - `3` (`OURS | TITLE`): our passes + title compute.
//! - `4` (`DRAWS`): title graphics & mesh draws by pipeline shader hashes (top 30).
//! - `5` / `6` / `7`: any bitmask combination (`7` = ours + compute + draws).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::host;

/// Bitmask flags for `VICTORY_OUR_PASS_TIMING`.
pub(crate) const OURS: u8 = 1;
pub(crate) const TITLE: u8 = 2;
pub(crate) const DRAWS: u8 = 4;

/// Timestamps per query heap chunk (two per span).
const CHUNK: u32 = 512;
/// Maximum chunks per command list (`32 * 512 = 16,384` timestamps = `8,192` spans).
const CHUNKS: usize = 32;
/// Frame ring capacity and completion lag before reporting.
const RING: usize = 256;
const LAG: u64 = 8;
/// Submission bracket pairs in ring (`> 1024` max `VICTORY_LATE_WAIT` flights).
const SUBMISSIONS: usize = 2048;
/// Top shader/pipeline entries logged per line.
const TOP: usize = 30;

fn parse_level(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => OURS,
        Some("2") => TITLE,
        Some("3") => OURS | TITLE,
        Some("4") => DRAWS,
        Some("5") => OURS | DRAWS,
        Some("6") => TITLE | DRAWS,
        Some("7") => OURS | TITLE | DRAWS,
        _ => 0,
    }
}

fn asked() -> u8 {
    static ASKED: OnceLock<u8> = OnceLock::new();
    *ASKED.get_or_init(|| parse_level(std::env::var("VICTORY_OUR_PASS_TIMING").ok().as_deref()))
}

#[cfg(test)]
static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    {
        let forced = FORCED.load(Relaxed);
        if forced != 0 {
            return forced;
        }
    }
    asked()
}

#[inline]
fn asked_at_all() -> bool {
    level() != 0
}

#[inline]
pub(crate) fn title() -> bool {
    level() & TITLE != 0
}

#[inline]
pub(crate) fn draws() -> bool {
    level() & DRAWS != 0
}

/// Runtime GPU pass categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    CardSend,
    CardHash,
    CardCompare,
    CardSteps,
    Clamp,
    BatchClamp,
    Budget,
    AmbientRadiance,
    AmbientAir,
    AmbientResolve,
    AmbientMiss,
    AmbientMarch,
    ReflectHold,
    PlanePass,
    TwinCopy,
    TextureUpload,
    AliasCopy,
    PlacedCopy,
    TextureBack,
    Present,
    TitleComputeQueue,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::CardSend => "card-send",
            Kind::CardHash => "card-hash",
            Kind::CardCompare => "card-compare",
            Kind::CardSteps => "card-steps",
            Kind::Clamp => "indirect-clamp",
            Kind::BatchClamp => "batch-clamp",
            Kind::Budget => "indirect-budget",
            Kind::AmbientRadiance => "ambient-radiance",
            Kind::AmbientAir => "ambient-air",
            Kind::AmbientResolve => "ambient-resolve",
            Kind::AmbientMiss => "ambient-miss",
            Kind::AmbientMarch => "ambient-march",
            Kind::ReflectHold => "reflect-hold",
            Kind::PlanePass => "plane-pass",
            Kind::TwinCopy => "twin-copy",
            Kind::TextureUpload => "texture-upload",
            Kind::AliasCopy => "alias-copy",
            Kind::PlacedCopy => "placed-copy",
            Kind::TextureBack => "texture-back",
            Kind::Present => "present-copy",
            Kind::TitleComputeQueue => "title-compute-queue",
        }
    }
}

/// Timed span key: runtime pass, title compute shader hash, or graphics/mesh pipeline `(first_stage, last_stage)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Ours(Kind),
    Title(u64),
    Draw(u64, u64),
}

pub(crate) fn title_key(hash: &str) -> Key {
    Key::Title(u64::from_str_radix(hash, 16).unwrap_or(0))
}

pub(crate) fn draw_key(first_hash: &str, last_hash: &str) -> Key {
    let a = u64::from_str_radix(first_hash, 16).unwrap_or(0);
    let b = u64::from_str_radix(last_hash, 16).unwrap_or(0);
    Key::Draw(a, b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    key: Key,
    slot: u32,
    count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Recording {
    spans: Vec<Span>,
    used: u32,
    frame: u64,
    open: Option<usize>,
}

impl Recording {
    fn begin(&mut self, key: Key, frame: u64, room: u32) -> Option<u32> {
        if self.open.is_some() || self.used + 2 > room {
            return None;
        }
        if self.spans.is_empty() {
            self.frame = frame;
        }
        let slot = self.used;
        self.used += 2;
        self.open = Some(self.spans.len());
        self.spans.push(Span { key, slot, count: 1 });
        Some(slot)
    }

    fn end(&mut self, count: u32) -> Option<u32> {
        let span = &mut self.spans[self.open.take()?];
        span.count = count;
        Some(span.slot + 1)
    }
}

fn complete(stamps: &[u64]) -> bool {
    !stamps.is_empty() && stamps.iter().all(|&s| s != 0)
}

fn tally(spans: &[Span], stamps: &[u64], sums: &mut HashMap<Key, (u64, u64)>) {
    for span in spans {
        let (Some(&from), Some(&to)) = (stamps.get(span.slot as usize), stamps.get(span.slot as usize + 1)) else {
            continue;
        };
        let sum = sums.entry(span.key).or_default();
        sum.0 += u64::from(span.count);
        sum.1 += to.saturating_sub(from);
    }
}

fn covered(mut intervals: Vec<(u64, u64)>) -> u64 {
    intervals.retain(|&(a, b)| a != 0 && b > a);
    intervals.sort_unstable();
    let mut total = 0;
    let mut at: Option<(u64, u64)> = None;
    for (a, b) in intervals {
        match at.as_mut() {
            Some(run) if a <= run.1 => run.1 = run.1.max(b),
            _ => {
                if let Some((x, y)) = at {
                    total += y - x;
                }
                at = Some((a, b));
            }
        }
    }
    total + at.map_or(0, |(x, y)| y - x)
}

#[derive(Clone, Debug, Default)]
struct Frame {
    frame: u64,
    on: Option<bool>,
    sums: HashMap<Key, (u64, u64)>,
    submissions: Vec<(u64, u64)>,
    lists: u64,
}

#[derive(Debug, Default, PartialEq)]
struct Report {
    frames: u64,
    by: Vec<(Key, f64, f64)>,
    submissions_ms: f64,
    lists: f64,
}

struct Tally {
    ring: Vec<Frame>,
    reported: u64,
    late: u64,
    unread: u64,
    full: u64,
    nested: u64,
}

impl Tally {
    fn new() -> Self {
        Self {
            ring: vec![Frame::default(); RING],
            reported: 0,
            late: 0,
            unread: 0,
            full: 0,
            nested: 0,
        }
    }

    fn frame(&mut self, frame: u64) -> Option<&mut Frame> {
        if frame <= self.reported && self.reported != 0 {
            self.late += 1;
            return None;
        }
        let slot = &mut self.ring[frame as usize % RING];
        if slot.frame != frame {
            if slot.frame > frame {
                self.late += 1;
                return None;
            }
            *slot = Frame {
                frame,
                ..Frame::default()
            };
        }
        Some(slot)
    }

    fn add(&mut self, frame: u64, spans: &[Span], stamps: &[u64]) {
        if let Some(f) = self.frame(frame) {
            tally(spans, stamps, &mut f.sums);
            f.lists += 1;
        }
    }

    fn submission(&mut self, frame: u64, from: u64, to: u64) {
        if let Some(f) = self.frame(frame) {
            f.submissions.push((from, to));
        }
    }

    fn ended(&mut self, frame: u64, on: bool) {
        if let Some(f) = self.frame(frame) {
            f.on = Some(on);
        }
    }

    fn report(&mut self, now: u64, ms: f64) -> Option<Report> {
        let upto = now.checked_sub(LAG)?;
        if upto <= self.reported {
            return None;
        }
        let from = (self.reported + 1).max(upto.saturating_sub(RING as u64 - 1));
        self.reported = upto;
        let mut sums: HashMap<Key, (u64, u64)> = HashMap::new();
        let (mut frames, mut submissions, mut lists) = (0u64, 0u64, 0u64);
        for frame in from..=upto {
            let f = &self.ring[frame as usize % RING];
            if f.frame != frame || f.on != Some(true) {
                continue;
            }
            frames += 1;
            lists += f.lists;
            submissions += covered(f.submissions.clone());
            for (key, (n, ticks)) in &f.sums {
                let sum = sums.entry(*key).or_default();
                sum.0 += n;
                sum.1 += ticks;
            }
        }
        if frames == 0 {
            return None;
        }
        let per = frames as f64;
        let mut by: Vec<(Key, f64, f64)> = sums
            .into_iter()
            .map(|(key, (n, ticks))| (key, n as f64 / per, ticks as f64 * ms / per))
            .collect();
        by.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.total_cmp(&b.1)));
        Some(Report {
            frames,
            by,
            submissions_ms: submissions as f64 * ms / per,
            lists: lists as f64 / per,
        })
    }
}

fn ours_line(report: &Report, missed: [u64; 4]) -> Option<String> {
    use std::fmt::Write as _;
    let ours: Vec<(Kind, f64, f64)> = report
        .by
        .iter()
        .filter_map(|&(key, n, ms)| match key {
            Key::Ours(kind) => Some((kind, n, ms)),
            Key::Title(_) | Key::Draw(..) => None,
        })
        .collect();
    if ours.is_empty() {
        return None;
    }
    let mut line = format!("our card passes per frame ({} frames):", report.frames);
    let (mut n, mut ms) = (0.0, 0.0);
    for (kind, count, took) in &ours {
        let _ = write!(line, " {}={count:.1}/{took:.3}", kind.name());
        n += count;
        ms += took;
    }
    let _ = write!(line, " total={n:.1}/{ms:.2} ms");
    if report.submissions_ms > 0.0 {
        let _ = write!(
            line,
            "; the title's submissions on the card {:.2} ms a frame (ours {:.0}% of that)",
            report.submissions_ms,
            100.0 * ms / report.submissions_ms
        );
    }
    let [late, unread, full, nested] = missed;
    let _ = write!(
        line,
        "; {:.0} lists timed a frame; since the last line {late} read late, {unread} not run or not resolved, {full} spans past the heaps, {nested} nested",
        report.lists
    );
    Some(line)
}

fn title_line(report: &Report) -> Option<String> {
    use std::fmt::Write as _;
    let title: Vec<(u64, f64, f64)> = report
        .by
        .iter()
        .filter_map(|&(key, n, ms)| match key {
            Key::Title(hash) => Some((hash, n, ms)),
            Key::Ours(_) | Key::Draw(..) => None,
        })
        .collect();
    if title.is_empty() {
        return None;
    }
    let (n, ms) = title.iter().fold((0.0, 0.0), |(n, ms), t| (n + t.1, ms + t.2));
    let mut line = format!(
        "the title's compute per frame by shader ({} frames, the {} of {} that took most): ",
        report.frames,
        title.len().min(TOP),
        title.len()
    );
    for (hash, count, took) in title.iter().take(TOP) {
        let _ = write!(line, "{hash:016x}={count:.1}/{took:.3} ");
    }
    let _ = write!(line, "all={n:.0}/{ms:.2} ms");
    if report.submissions_ms > 0.0 {
        let _ = write!(line, " of {:.2} ms on the card", report.submissions_ms);
    }
    Some(line)
}

fn draws_line(report: &Report) -> Option<String> {
    use std::fmt::Write as _;
    let draws: Vec<((u64, u64), f64, f64)> = report
        .by
        .iter()
        .filter_map(|&(key, n, ms)| match key {
            Key::Draw(a, b) => Some(((a, b), n, ms)),
            Key::Ours(_) | Key::Title(_) => None,
        })
        .collect();
    if draws.is_empty() {
        return None;
    }
    let (n, ms) = draws.iter().fold((0.0, 0.0), |(n, ms), t| (n + t.1, ms + t.2));
    let mut line = format!(
        "the title's draws per frame by pipeline ({} frames, the {} of {} that took most): ",
        report.frames,
        draws.len().min(TOP),
        draws.len()
    );
    for ((a, b), count, took) in draws.iter().take(TOP) {
        if a == b || *b == 0 {
            let _ = write!(line, "{a:016x}={count:.1}/{took:.3} ");
        } else {
            let _ = write!(line, "{a:016x}+{b:016x}={count:.1}/{took:.3} ");
        }
    }
    let _ = write!(line, "all={n:.0}/{ms:.2} ms");
    if report.submissions_ms > 0.0 {
        let _ = write!(line, " of {:.2} ms on the card", report.submissions_ms);
    }
    Some(line)
}

struct Chunk {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    back: usize,
}

impl Chunk {
    fn make() -> Option<Chunk> {
        let host = host()?;
        let (buffer, back) = host.shared_buffer(8 * u64::from(CHUNK))?;
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation; fresh mapping of `8 * CHUNK` bytes.
        unsafe {
            std::ptr::write_bytes(back, 0, 8 * CHUNK as usize);
            host.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: CHUNK,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
                .ok()?;
        }
        Some(Chunk {
            heap: heap?,
            buffer,
            back: back as usize,
        })
    }

    fn at(&self, index: u32) -> *mut u64 {
        (self.back as *mut u64).wrapping_add(index as usize)
    }
}

#[derive(Default)]
struct Clock {
    chunks: Vec<Chunk>,
    now: Recording,
    closed: Option<Recording>,
    high: u32,
}

// SAFETY: free-threaded D3D12 objects and shard-locked host mappings.
unsafe impl Send for Clock {}

impl Clock {
    fn place(&mut self, slot: u32) -> Option<(&ID3D12QueryHeap, u32)> {
        let chunk = (slot / CHUNK) as usize;
        while self.chunks.len() <= chunk {
            if self.chunks.len() >= CHUNKS {
                return None;
            }
            self.chunks.push(Chunk::make()?);
        }
        Some((&self.chunks[chunk].heap, slot % CHUNK))
    }

    fn stamps(&self, used: u32) -> Vec<u64> {
        (0..used)
            .map(|slot| {
                let chunk = &self.chunks[(slot / CHUNK) as usize];
                // SAFETY: `CHUNK` u64 slots written by GPU, read under shard lock.
                unsafe { chunk.at(slot % CHUNK).read_volatile() }
            })
            .collect()
    }

    fn zero(&self, used: u32) {
        for slot in 0..used {
            let chunk = &self.chunks[(slot / CHUNK) as usize];
            // SAFETY: GPU finished with these slots before read/reset.
            unsafe { chunk.at(slot % CHUNK).write_volatile(0) };
        }
    }

    fn read(&mut self, tally: &mut Tally, last: bool, now: u64) -> bool {
        let Some(closed) = &self.closed else {
            return true;
        };
        let stamps = self.stamps(closed.used);
        if complete(&stamps) {
            tally.add(closed.frame, &closed.spans, &stamps);
        } else if !last && closed.frame + RING as u64 > now {
            return false;
        } else {
            tally.unread += 1;
        }
        let used = closed.used;
        self.closed = None;
        self.zero(used);
        true
    }

    fn restart(&mut self, tally: &mut Tally) {
        self.read(tally, true, 0);
        if !self.now.spans.is_empty() {
            tally.unread += 1;
            self.zero(self.now.used);
        }
        self.now = Recording::default();
    }
}

const SHARDS: usize = 16;

type Clocks = Mutex<Option<HashMap<usize, Clock>>>;

static CLOCKS: [Clocks; SHARDS] = [const { Mutex::new(None) }; SHARDS];
static PENDING: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static TALLY: Mutex<Option<Tally>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(1);

fn shard(list: usize) -> std::sync::MutexGuard<'static, Option<HashMap<usize, Clock>>> {
    CLOCKS[(list >> 4) % SHARDS]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn with_tally<R>(f: impl FnOnce(&mut Tally) -> R) -> R {
    let mut tally = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    f(tally.get_or_insert_with(Tally::new))
}

#[must_use]
pub(crate) struct Mark {
    list: usize,
}

#[inline]
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, key: Key) -> Option<Mark> {
    let lvl = level();
    if lvl == 0 {
        return None;
    }
    let timed = match key {
        Key::Ours(_) => lvl & OURS != 0,
        Key::Title(_) => lvl & TITLE != 0,
        Key::Draw(..) => lvl & DRAWS != 0,
    };
    if !timed {
        return None;
    }
    begin_slow(list, key)
}

fn begin_slow(list: &ID3D12GraphicsCommandList, key: Key) -> Option<Mark> {
    let at = list.as_raw() as usize;
    let mut clocks = shard(at);
    let clock = clocks.get_or_insert_with(HashMap::new).entry(at).or_default();
    if clock.now.spans.is_empty() {
        if clock.closed.is_some() {
            with_tally(|tally| clock.read(tally, true, 0));
        }
        clock.zero(clock.high);
    }
    if clock.now.open.is_some() {
        with_tally(|tally| tally.nested += 1);
        return None;
    }
    let room = CHUNK * CHUNKS as u32;
    let Some(slot) = clock.now.begin(key, FRAME.load(Relaxed), room) else {
        with_tally(|tally| tally.full += 1);
        return None;
    };
    if clock.place(slot).is_none() {
        clock.now.spans.pop();
        clock.now.open = None;
        clock.now.used -= 2;
        with_tally(|tally| tally.full += 1);
        return None;
    }
    if let Some((heap, index)) = clock.place(slot) {
        // SAFETY: open list and valid query slot.
        unsafe { list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, index) };
    }
    Some(Mark { list: at })
}

#[inline]
pub(crate) fn end(list: &ID3D12GraphicsCommandList, mark: Option<Mark>, count: u32) {
    let Some(mark) = mark else {
        return;
    };
    end_slow(list, mark, count);
}

fn end_slow(list: &ID3D12GraphicsCommandList, mark: Mark, count: u32) {
    debug_assert_eq!(mark.list, list.as_raw() as usize);
    let mut clocks = shard(mark.list);
    let Some(clock) = clocks.as_mut().and_then(|c| c.get_mut(&mark.list)) else {
        return;
    };
    let Some(slot) = clock.now.end(count) else {
        return;
    };
    let Some((heap, index)) = clock.place(slot) else {
        return;
    };
    // SAFETY: open list and valid query slot.
    unsafe { list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, index) };
}

#[inline]
pub(crate) fn ours_span<R>(
    list: &ID3D12GraphicsCommandList,
    kind: Kind,
    count: impl FnOnce(&R) -> u32,
    record: impl FnOnce() -> R,
) -> R {
    let mark = begin(list, Key::Ours(kind));
    let recorded = record();
    if mark.is_some() {
        end(list, mark, count(&recorded));
    }
    recorded
}

#[inline]
pub(crate) fn close(list: &ID3D12GraphicsCommandList) {
    if !asked_at_all() {
        return;
    }
    close_slow(list);
}

fn close_slow(list: &ID3D12GraphicsCommandList) {
    let at = list.as_raw() as usize;
    let mut clocks = shard(at);
    let Some(clock) = clocks.as_mut().and_then(|c| c.get_mut(&at)) else {
        return;
    };
    if clock.now.spans.is_empty() {
        return;
    }
    if let Some(slot) = clock.now.end(1)
        && let Some((heap, index)) = clock.place(slot)
    {
        // SAFETY: open list and valid query slot.
        unsafe { list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, index) };
    }
    let used = clock.now.used;
    clock.high = clock.high.max(used);
    for (c, chunk) in clock.chunks.iter().enumerate() {
        let first = c as u32 * CHUNK;
        if first >= used {
            break;
        }
        let n = (used - first).min(CHUNK);
        // SAFETY: open list; slots `0..n` written in this recording; readback buffer in COMMON.
        unsafe {
            list.ResolveQueryData(&chunk.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, n, &chunk.buffer, 0);
        }
    }
    if clock.closed.is_some() {
        with_tally(|tally| tally.unread += 1);
    }
    clock.closed = Some(std::mem::take(&mut clock.now));
    drop(clocks);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(at);
}

#[inline]
pub(crate) fn reset(list: &ID3D12GraphicsCommandList) {
    if !asked_at_all() {
        return;
    }
    let at = list.as_raw() as usize;
    let mut clocks = shard(at);
    if let Some(clock) = clocks.as_mut().and_then(|c| c.get_mut(&at)) {
        with_tally(|tally| clock.restart(tally));
    }
}

struct Brackets {
    lists: Vec<ID3D12CommandList>,
    back: usize,
    frames: Vec<u64>,
    next: usize,
    _kept: (ID3D12CommandAllocator, ID3D12QueryHeap, ID3D12Resource),
}

// SAFETY: free-threaded D3D12 objects and mutex-protected mapping.
unsafe impl Send for Brackets {}

static BRACKETS: Mutex<Option<Option<Brackets>>> = Mutex::new(None);

impl Brackets {
    fn make() -> windows::core::Result<Brackets> {
        let host = host().ok_or_else(windows::core::Error::empty)?;
        let Some((buffer, back)) = host.shared_buffer(16 * SUBMISSIONS as u64) else {
            return Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY));
        };
        // SAFETY: plain D3D12 query heap and pre-recorded bracket command lists.
        unsafe {
            std::ptr::write_bytes(back, 0, 16 * SUBMISSIONS);
            let mut heap: Option<ID3D12QueryHeap> = None;
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2 * SUBMISSIONS as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mut lists = Vec::with_capacity(2 * SUBMISSIONS);
            for at in 0..2 * SUBMISSIONS as u32 {
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &buffer, u64::from(at) * 8);
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Brackets {
                lists,
                back: back as usize,
                frames: vec![0; SUBMISSIONS],
                next: 0,
                _kept: (allocator, heap, buffer),
            })
        }
    }

    fn at(&self, slot: usize) -> *mut u64 {
        (self.back as *mut u64).wrapping_add(slot)
    }

    fn read(&mut self, tally: &mut Tally) {
        for pair in 0..SUBMISSIONS {
            let frame = self.frames[pair];
            if frame == 0 {
                continue;
            }
            // SAFETY: `2 * SUBMISSIONS` u64 slots in shared readback buffer.
            let (from, to) = unsafe {
                (
                    self.at(pair).read_volatile(),
                    self.at(SUBMISSIONS + pair).read_volatile(),
                )
            };
            if from != 0 && to != 0 {
                tally.submission(frame, from, to);
                self.frames[pair] = 0;
                // SAFETY: slots already consumed.
                unsafe {
                    self.at(pair).write_volatile(0);
                    self.at(SUBMISSIONS + pair).write_volatile(0);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn submission() -> Option<(ID3D12CommandList, ID3D12CommandList)> {
    if level() == 0 {
        return None;
    }
    submission_slow()
}

fn submission_slow() -> Option<(ID3D12CommandList, ID3D12CommandList)> {
    let mut brackets = BRACKETS.lock().unwrap_or_else(|e| e.into_inner());
    let brackets = brackets
        .get_or_insert_with(|| {
            Brackets::make()
                .inspect_err(|e| {
                    tracing::warn!(
                        error = %e,
                        "the title's submissions are not timed (VICTORY_OUR_PASS_TIMING)"
                    )
                })
                .ok()
        })
        .as_mut()?;
    let pair = brackets.next;
    if brackets.frames[pair] != 0 {
        // Check whether GPU already wrote both timestamps since last sweep; if
        // still in flight (`from == 0 || to == 0`), never re-submit the same
        // closed ID3D12CommandList concurrently (D3D12 simultaneous-execution
        // device removal).
        // SAFETY: `2 * SUBMISSIONS` u64 slots in shared readback buffer.
        let (from, to) = unsafe {
            (
                brackets.at(pair).read_volatile(),
                brackets.at(SUBMISSIONS + pair).read_volatile(),
            )
        };
        if from == 0 || to == 0 {
            with_tally(|tally| tally.full += 1);
            return None;
        }
        let frame = brackets.frames[pair];
        with_tally(|tally| tally.submission(frame, from, to));
        brackets.frames[pair] = 0;
    }
    brackets.next = (pair + 1) % SUBMISSIONS;
    // SAFETY: bracket command list at `pair` is guaranteed idle on GPU.
    unsafe {
        brackets.at(pair).write_volatile(0);
        brackets.at(SUBMISSIONS + pair).write_volatile(0);
    }
    brackets.frames[pair] = FRAME.load(Relaxed);
    Some((
        brackets.lists[pair].clone(),
        brackets.lists[SUBMISSIONS + pair].clone(),
    ))
}

#[inline]
pub(crate) fn presented() {
    if !asked_at_all() {
        return;
    }
    presented_slow();
}

fn presented_slow() {
    let on = level() != 0;
    let now = FRAME.load(Relaxed);
    let pending: Vec<usize> = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    let mut still = Vec::with_capacity(pending.len());
    for at in pending {
        let mut clocks = shard(at);
        if let Some(clock) = clocks.as_mut().and_then(|c| c.get_mut(&at))
            && !with_tally(|tally| clock.read(tally, false, now))
        {
            still.push(at);
        }
    }
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(still);
    if let Some(Some(brackets)) = BRACKETS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        with_tally(|tally| brackets.read(tally));
    }
    let frame = FRAME.fetch_add(1, Relaxed);
    with_tally(|tally| tally.ended(frame, on));
}

fn tick_ms() -> f64 {
    static MS: OnceLock<f64> = OnceLock::new();
    *MS.get_or_init(|| {
        // SAFETY: plain queue frequency query.
        let frequency = host()
            .and_then(|h| unsafe { h.queue.GetTimestampFrequency() }.ok())
            .unwrap_or(0);
        if frequency == 0 {
            0.0
        } else {
            1e3 / frequency as f64
        }
    })
}

#[inline]
pub(crate) fn line() {
    if !asked_at_all() {
        return;
    }
    line_slow();
}

fn line_slow() {
    let ms = tick_ms();
    let (report, missed) = with_tally(|tally| {
        let report = tally.report(FRAME.load(Relaxed), ms);
        let missed = [
            std::mem::take(&mut tally.late),
            std::mem::take(&mut tally.unread),
            std::mem::take(&mut tally.full),
            std::mem::take(&mut tally.nested),
        ];
        (report, missed)
    });
    let Some(report) = report else {
        return;
    };
    if let Some(line) = ours_line(&report, missed) {
        tracing::info!("{line} (VICTORY_OUR_PASS_TIMING)");
    }
    if let Some(line) = title_line(&report) {
        tracing::info!("{line} (VICTORY_OUR_PASS_TIMING)");
    }
    if let Some(line) = draws_line(&report) {
        tracing::info!("{line} (VICTORY_OUR_PASS_TIMING)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_parses_bitmask_levels() {
        assert_eq!(parse_level(None), 0);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some("1")), OURS);
        assert_eq!(parse_level(Some("2")), TITLE);
        assert_eq!(parse_level(Some("3")), OURS | TITLE);
        assert_eq!(parse_level(Some("4")), DRAWS);
        assert_eq!(parse_level(Some("7")), OURS | TITLE | DRAWS);
        assert_eq!(parse_level(Some(" 7 ")), OURS | TITLE | DRAWS);
        assert_eq!(parse_level(Some("yes")), 0);
    }

    #[test]
    fn spans_take_two_slots_and_report_all_three_categories() {
        let report = Report {
            frames: 10,
            by: vec![
                (Key::Draw(0x1111, 0x2222), 20.0, 5.25),
                (Key::Title(0x17af15c4015cb4b6), 12.0, 3.5),
                (Key::Ours(Kind::CardCompare), 51.0, 1.2),
            ],
            submissions_ms: 30.0,
            lists: 180.0,
        };
        assert!(ours_line(&report, [0; 4]).unwrap().contains("card-compare=51.0/1.200"));
        assert!(title_line(&report).unwrap().contains("17af15c4015cb4b6=12.0/3.500"));
        assert!(
            draws_line(&report)
                .unwrap()
                .contains("0000000000001111+0000000000002222=20.0/5.250")
        );
    }

    #[test]
    fn timed_list_roundtrip_on_gpu() {
        let Some(host) = host() else {
            return;
        };
        FORCED.store(OURS | TITLE | DRAWS, Relaxed);
        let mut found = false;
        for _ in 0..32 {
            let list = host.new_list().unwrap();
            let frame = FRAME.load(Relaxed);
            let m1 = begin(list.list.raw(), Key::Ours(Kind::Present));
            end(list.list.raw(), m1, 1);
            let m2 = begin(list.list.raw(), Key::Draw(0xaa, 0xbb));
            end(list.list.raw(), m2, 2);
            list.close();
            host.execute_sync_internal(&list);
            presented();
            let ok = with_tally(|t| {
                let f = &t.ring[frame as usize % RING];
                f.frame == frame && f.sums.contains_key(&Key::Draw(0xaa, 0xbb))
            });
            list.reset();
            list.close();
            if ok {
                found = true;
                break;
            }
        }
        FORCED.store(0, Relaxed);
        assert!(found, "GPU timestamp queries resolved and tallied");
    }
}
