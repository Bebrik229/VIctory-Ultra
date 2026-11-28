//! Structured runtime telemetry, frame-time percentiles, worst-frame spike
//! attribution, CPU/GPU bottleneck classification, and shader context tagging
//! for release builds.
//!
//! All hot-path hooks use thread-local cells or `Relaxed` atomics so steady
//! gameplay incurs negligible overhead while still exposing actionable shader
//! hashes, entry names, and millisecond subsystem breakdowns in logs and an
//! optional JSONL stream (`VICTORY_TELEMETRY_JSONL`).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::object::This;

thread_local! {
    /// Active title pipeline pointer (`This as usize`) on the current recording
    /// thread so descriptor, view, and alias warnings can report shader hashes
    /// and entry names without passing context through every helper.
    static ACTIVE_PIPELINE: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard setting the thread-local active title pipeline for diagnostics.
pub(crate) struct ActiveGuard {
    prev: usize,
}

impl ActiveGuard {
    #[inline]
    pub(crate) fn new(pipeline: usize) -> Self {
        let prev = ACTIVE_PIPELINE.with(|c| c.replace(pipeline));
        Self { prev }
    }
}

impl Drop for ActiveGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_PIPELINE.with(|c| c.set(self.prev));
    }
}

/// Compact `stage:hash(entry)` label of the active pipeline on this thread.
pub(crate) fn active_label() -> String {
    let raw = ACTIVE_PIPELINE.with(Cell::get);
    if raw == 0 {
        return "none".to_owned();
    }
    crate::pipeline::label_compact(raw as This)
}

/// Separated draw/dispatch drop counters for release builds:
/// `[0]` skipped by policy (RT/weathering/DoF/hair/BVH off),
/// `[1]` still compiling in worker queue,
/// `[2]` failed translation, refused host PSO, or bind failure.
static DROPPED_BY_KIND: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Total calls to unimplemented device pipeline methods (`0x1c8`, `0x218`).
static UNIMPL_PIPELINE_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Longest slow-sweep duration (microseconds) seen in the current 5s window.
static WINDOW_MAX_SWEEP_US: AtomicU64 = AtomicU64::new(0);

/// Deduplicated counts of genuinely failed/missing pipelines (`DROPPED_BY_KIND[2]`).
static FAILED_PIPELINES: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

#[inline]
pub(crate) fn note_drop_policy() {
    DROPPED_BY_KIND[0].fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_drop_compiling() {
    DROPPED_BY_KIND[1].fetch_add(1, Relaxed);
}

pub(crate) fn note_drop_failed(pipeline: This, site: &'static str) {
    DROPPED_BY_KIND[2].fetch_add(1, Relaxed);
    let key = format!("{site}: {}", crate::pipeline::failure_summary(pipeline));
    let count = {
        let mut map = FAILED_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 128 && !map.contains_key(&key) {
            return;
        }
        let entry = map.entry(key.clone()).or_insert(0);
        *entry += 1;
        *entry
    };
    if count == 1 || count == 100 || count == 1_000 {
        tracing::warn!(
            site,
            occurrences = count,
            pipeline = %key,
            "draw or dispatch dropped due to missing or failed host pipeline"
        );
        emit_jsonl(|out| {
            let _ = write!(
                out,
                "{{\"kind\":\"pipeline_drop\",\"frame\":{},\"site\":\"{}\",\"count\":{},\"pipeline\":\"",
                crate::frame::current(),
                json_escape(site),
                count
            );
            out.push_str(&json_escape(&key));
            out.push_str("\"}");
        });
    }
}

pub(crate) fn record_pipeline_drop(pipeline: This, site: &'static str) {
    match crate::pipeline::classify_drop(pipeline) {
        crate::pipeline::DropKind::Policy => note_drop_policy(),
        crate::pipeline::DropKind::Compiling => note_drop_compiling(),
        crate::pipeline::DropKind::Failed => note_drop_failed(pipeline, site),
    }
}

pub(crate) fn note_unimpl_pipeline(slot: usize, calls: u32, decoded: &str) {
    let idx = usize::from(slot == 0x218);
    UNIMPL_PIPELINE_CALLS[idx].fetch_add(1, Relaxed);
    if decoded == "throttled" {
        return;
    }
    emit_jsonl(|out| {
        let _ = write!(
            out,
            "{{\"kind\":\"unimpl_pipeline\",\"frame\":{},\"slot\":\"{:#x}\",\"calls\":{},\"decoded\":\"{}\"}}",
            crate::frame::current(),
            slot,
            calls,
            json_escape(decoded)
        );
    });
}

pub(crate) fn note_view_anomaly(kind: &'static str, detail: &str) {
    static SEEN: Mutex<BTreeMap<(&'static str, String), u64>> = Mutex::new(BTreeMap::new());
    let pipe = active_label();
    let count = {
        let mut map = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 256 && !map.contains_key(&(kind, pipe.clone())) {
            return;
        }
        let n = map.entry((kind, pipe.clone())).or_insert(0);
        *n += 1;
        *n
    };
    if !matches!(count, 1 | 10 | 100 | 1_000) {
        return;
    }
    emit_jsonl(|out| {
        let _ = write!(
            out,
            "{{\"kind\":\"view_anomaly\",\"frame\":{},\"anomaly\":\"{}\",\"count\":{},\"pipeline\":\"{}\",\"detail\":\"{}\"}}",
            crate::frame::current(),
            json_escape(kind),
            count,
            json_escape(&pipe),
            json_escape(detail)
        );
    });
}

#[inline]
pub(crate) fn note_slow_sweep_us(us: u64) {
    WINDOW_MAX_SWEEP_US.fetch_max(us, Relaxed);
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct RawCounters {
    pub(crate) cpu_prep_us: u64,
    pub(crate) gpu_wait_us: u64,
    pub(crate) copy_us: u64,
    pub(crate) tex_us: u64,
    pub(crate) copy_back_us: u64,
    pub(crate) heap_buf_us: u64,
    pub(crate) card_idle_us: u64,
    pub(crate) card_starved_us: u64,
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct FrameSample {
    pub(crate) frame_no: u64,
    pub(crate) total_us: u64,
    pub(crate) cpu_prep_us: u64,
    pub(crate) gpu_wait_us: u64,
    pub(crate) copy_us: u64,
    pub(crate) tex_us: u64,
    pub(crate) copy_back_us: u64,
    pub(crate) heap_buf_us: u64,
    pub(crate) card_idle_us: u64,
    pub(crate) card_starved_us: u64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Percentiles {
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
    pub(crate) low_1pct_fps: f64,
}

pub(crate) fn compute_percentiles(samples: &[FrameSample]) -> Percentiles {
    if samples.is_empty() {
        return Percentiles::default();
    }
    let mut times: Vec<u64> = samples.iter().map(|s| s.total_us).collect();
    times.sort_unstable();
    let n = times.len();
    let at = |pct: usize| -> f64 {
        let idx = ((n - 1) * pct) / 100;
        times[idx] as f64 / 1_000.0
    };
    let tail_count = (n / 100).max(1);
    let tail_mean_us: f64 =
        times[n - tail_count..].iter().map(|&v| v as f64).sum::<f64>() / tail_count as f64;
    let low_1pct_fps = if tail_mean_us > 0.0 {
        1_000_000.0 / tail_mean_us
    } else {
        0.0
    };
    Percentiles {
        p50_ms: at(50),
        p95_ms: at(95),
        p99_ms: at(99),
        max_ms: times[n - 1] as f64 / 1_000.0,
        low_1pct_fps,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BottleneckInputs {
    pub(crate) frame_ms: f64,
    pub(crate) cpu_prep_ms: f64,
    pub(crate) copy_ms: f64,
    pub(crate) copy_back_ms: f64,
    pub(crate) heap_buf_ms: f64,
    pub(crate) gpu_wait_ms: f64,
    pub(crate) card_idle_ms: f64,
    pub(crate) card_starved_ms: f64,
    pub(crate) submit_stood_ms: f64,
    pub(crate) vram_used_mb: u64,
    pub(crate) vram_budget_mb: u64,
    pub(crate) shared_used_mb: u64,
    pub(crate) textures_waiting: u64,
}

/// Classifies the primary and secondary CPU/GPU/VRAM bottlenecks for a window.
pub(crate) fn classify_bottleneck(b: &BottleneckInputs) -> (String, f64) {
    let gpu_busy_pct = if b.frame_ms > 0.0 {
        (100.0 * (1.0 - b.card_idle_ms / b.frame_ms)).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let mut tags: Vec<&'static str> = Vec::with_capacity(4);
    let title_idle_ms = (b.card_idle_ms - b.card_starved_ms).max(0.0);

    if b.card_starved_ms >= 3.0 && b.card_starved_ms >= 0.08 * b.frame_ms {
        tags.push("CPU-SUBMIT-STARVING-GPU");
    } else if b.cpu_prep_ms >= 22.0 && b.cpu_prep_ms >= 0.40 * b.frame_ms {
        tags.push("CPU-PREP-HEAVY");
    }
    if b.copy_ms >= 8.0 && b.copy_ms >= 0.14 * b.frame_ms {
        tags.push("CPU-COPY-UPLOAD");
    }
    if b.copy_back_ms >= 6.0 && b.copy_back_ms >= 0.12 * b.frame_ms {
        tags.push("CPU-READBACK");
    }
    if gpu_busy_pct < 90.0 && b.gpu_wait_ms + b.submit_stood_ms >= 8.0 {
        tags.push("GPU-FENCE-WAIT");
    }
    if b.vram_budget_mb > 0
        && (b.vram_used_mb.saturating_add(512) >= b.vram_budget_mb
            || (b.shared_used_mb >= 4096 && b.textures_waiting >= 8_000))
    {
        tags.push("VRAM-SPILL");
    }
    if gpu_busy_pct >= 90.0 && b.card_starved_ms < 3.0 {
        tags.push("GPU-BOUND");
    } else if gpu_busy_pct >= 80.0 && tags.is_empty() {
        tags.push("GPU-HEAVY");
    }
    if title_idle_ms >= 5.0 && title_idle_ms >= 0.12 * b.frame_ms {
        tags.push("TITLE-RECORDING-GAP");
    }
    if b.heap_buf_ms >= 5.0 {
        tags.push("BINDLESS-HEAP-SCAN");
    }
    if tags.is_empty() {
        tags.push("BALANCED");
    }
    (tags.join("+"), gpu_busy_pct)
}

struct WindowTracker {
    last_present: Option<Instant>,
    prev: RawCounters,
    samples: Vec<FrameSample>,
    last_spike_log: Option<Instant>,
    window_card_idle_us: u64,
    window_card_starved_us: u64,
    window_card_stood_us: u64,
    window_cpu_prep_us: u64,
    window_gpu_wait_us: u64,
    window_copy_us: u64,
    window_tex_us: u64,
    window_back_us: u64,
    window_heap_buf_us: u64,
}

impl WindowTracker {
    fn new() -> Self {
        Self {
            last_present: None,
            prev: RawCounters::default(),
            samples: Vec::with_capacity(512),
            last_spike_log: None,
            window_card_idle_us: 0,
            window_card_starved_us: 0,
            window_card_stood_us: 0,
            window_cpu_prep_us: 0,
            window_gpu_wait_us: 0,
            window_copy_us: 0,
            window_tex_us: 0,
            window_back_us: 0,
            window_heap_buf_us: 0,
        }
    }
}

static TRACKER: Mutex<Option<WindowTracker>> = Mutex::new(None);

fn spike_threshold_us() -> u64 {
    static THRESHOLD_US: OnceLock<u64> = OnceLock::new();
    *THRESHOLD_US.get_or_init(|| {
        std::env::var("VICTORY_SPIKE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(120)
            .saturating_mul(1_000)
    })
}

/// Called at the top of `Meter::frame` on every presented frame before 1s
/// accumulators are swapped to zero.
pub(crate) fn on_present(raw: RawCounters) {
    let now = Instant::now();
    let frame_no = crate::frame::current();
    let mut spike_to_log: Option<FrameSample> = None;
    {
        let mut guard = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        let t = guard.get_or_insert_with(WindowTracker::new);
        let dt_us = t
            .last_present
            .map(|prev| now.duration_since(prev).as_micros() as u64)
            .unwrap_or(0);
        t.last_present = Some(now);
        let delta = |cur: u64, prev: u64| cur.saturating_sub(prev);
        let sample = FrameSample {
            frame_no,
            total_us: dt_us,
            cpu_prep_us: delta(raw.cpu_prep_us, t.prev.cpu_prep_us),
            gpu_wait_us: delta(raw.gpu_wait_us, t.prev.gpu_wait_us),
            copy_us: delta(raw.copy_us, t.prev.copy_us),
            tex_us: delta(raw.tex_us, t.prev.tex_us),
            copy_back_us: delta(raw.copy_back_us, t.prev.copy_back_us),
            heap_buf_us: delta(raw.heap_buf_us, t.prev.heap_buf_us),
            card_idle_us: delta(raw.card_idle_us, t.prev.card_idle_us),
            card_starved_us: delta(raw.card_starved_us, t.prev.card_starved_us),
        };
        t.prev = raw;
        if dt_us > 0 && t.samples.len() < 4_096 {
            t.samples.push(sample);
            let thresh = spike_threshold_us();
            if thresh > 0
                && frame_no >= 300
                && dt_us >= thresh
                && t.last_spike_log
                    .is_none_or(|last| now.duration_since(last).as_millis() >= 1_000)
            {
                t.last_spike_log = Some(now);
                spike_to_log = Some(sample);
            }
        }
    }
    if let Some(s) = spike_to_log {
        tracing::info!(
            target: "victory_gpu::diag",
            frame = s.frame_no,
            ms = format_args!("{:.1}", s.total_us as f64 / 1e3),
            prep_ms = format_args!("{:.1}", s.cpu_prep_us as f64 / 1e3),
            copy_ms = format_args!("{:.1}", s.copy_us as f64 / 1e3),
            tex_ms = format_args!("{:.1}", s.tex_us as f64 / 1e3),
            back_ms = format_args!("{:.1}", s.copy_back_us as f64 / 1e3),
            heap_buf_ms = format_args!("{:.1}", s.heap_buf_us as f64 / 1e3),
            gpu_wait_ms = format_args!("{:.1}", s.gpu_wait_us as f64 / 1e3),
            card_idle_ms = format_args!("{:.1}", s.card_idle_us as f64 / 1e3),
            starved_ms = format_args!("{:.1}", s.card_starved_us as f64 / 1e3),
            "SPIKE frame exceeded threshold"
        );
        emit_jsonl(|out| {
            let _ = write!(
                out,
                "{{\"kind\":\"spike\",\"frame\":{},\"ms\":{:.2},\"prep_ms\":{:.2},\"copy_ms\":{:.2},\"tex_ms\":{:.2},\"back_ms\":{:.2},\"heap_buf_ms\":{:.2},\"gpu_wait_ms\":{:.2},\"starved_ms\":{:.2}}}",
                s.frame_no,
                s.total_us as f64 / 1e3,
                s.cpu_prep_us as f64 / 1e3,
                s.copy_us as f64 / 1e3,
                s.tex_us as f64 / 1e3,
                s.copy_back_us as f64 / 1e3,
                s.heap_buf_us as f64 / 1e3,
                s.gpu_wait_us as f64 / 1e3,
                s.card_starved_us as f64 / 1e3
            );
        });
    }
}

/// Called once per 1s meter tick right after `Meter::frame` swaps the global
/// microsecond accumulators to zero, feeding exact 1s totals into the 5s window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_meter_tick(
    cpu_prep_us: u64,
    gpu_wait_us: u64,
    copy_us: u64,
    tex_us: u64,
    back_us: u64,
    heap_buf_us: u64,
    card_idle_us: u64,
    card_starved_us: u64,
    card_stood_us: u64,
) {
    let mut guard = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    let t = guard.get_or_insert_with(WindowTracker::new);
    t.prev = RawCounters::default();
    t.window_cpu_prep_us += cpu_prep_us;
    t.window_gpu_wait_us += gpu_wait_us;
    t.window_copy_us += copy_us;
    t.window_tex_us += tex_us;
    t.window_back_us += back_us;
    t.window_heap_buf_us += heap_buf_us;
    t.window_card_idle_us += card_idle_us;
    t.window_card_starved_us += card_starved_us;
    t.window_card_stood_us += card_stood_us;
}

/// Emits the 5-second diagnostic summary (`victory_gpu::diag`) and flushes JSONL.
pub(crate) fn emit_window_digest(
    vram_memory: Option<[u64; 4]>,
    draws_per_frame: f64,
    indirect_drops_per_frame: f64,
    making_now: u64,
    textures_waiting: u64,
) {
    let (samples, totals) = {
        let mut guard = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = guard.as_mut() else {
            return;
        };
        if t.samples.is_empty() {
            return;
        }
        let samples = std::mem::take(&mut t.samples);
        let totals = (
            std::mem::replace(&mut t.window_cpu_prep_us, 0),
            std::mem::replace(&mut t.window_gpu_wait_us, 0),
            std::mem::replace(&mut t.window_copy_us, 0),
            std::mem::replace(&mut t.window_tex_us, 0),
            std::mem::replace(&mut t.window_back_us, 0),
            std::mem::replace(&mut t.window_heap_buf_us, 0),
            std::mem::replace(&mut t.window_card_idle_us, 0),
            std::mem::replace(&mut t.window_card_starved_us, 0),
            std::mem::replace(&mut t.window_card_stood_us, 0),
        );
        (samples, totals)
    };

    let n = samples.len() as f64;
    let total_window_us: u64 = samples.iter().map(|s| s.total_us).sum();
    let avg_ms = if n > 0.0 {
        total_window_us as f64 / 1_000.0 / n
    } else {
        0.0
    };
    let avg_fps = if avg_ms > 0.0 { 1_000.0 / avg_ms } else { 0.0 };
    let pct = compute_percentiles(&samples);
    let worst = samples
        .iter()
        .copied()
        .max_by_key(|s| s.total_us)
        .unwrap_or_default();

    let per_f = |us: u64| us as f64 / 1_000.0 / n;
    let cpu_prep_ms = per_f(totals.0);
    let gpu_wait_ms = per_f(totals.1);
    let copy_ms = per_f(totals.2);
    let tex_ms = per_f(totals.3);
    let back_ms = per_f(totals.4);
    let heap_buf_ms = per_f(totals.5);
    let card_idle_ms = per_f(totals.6);
    let card_starved_ms = per_f(totals.7);
    let submit_stood_ms = per_f(totals.8);
    let max_sweep_ms = WINDOW_MAX_SWEEP_US.swap(0, Relaxed) as f64 / 1_000.0;

    let [drop_policy, drop_compiling, drop_failed] =
        DROPPED_BY_KIND.each_ref().map(|a| a.swap(0, Relaxed) as f64 / n);
    let [unimpl_1c8, unimpl_218] = UNIMPL_PIPELINE_CALLS.each_ref().map(|a| a.load(Relaxed));

    let [vram_budget_mb, vram_used_mb, _shared_budget_mb, shared_used_mb] =
        vram_memory.map_or([0; 4], |m| m.map(|b| b >> 20));

    let (bound_verdict, gpu_busy_pct) = classify_bottleneck(&BottleneckInputs {
        frame_ms: avg_ms,
        cpu_prep_ms,
        copy_ms,
        copy_back_ms: back_ms,
        heap_buf_ms,
        gpu_wait_ms,
        card_idle_ms,
        card_starved_ms,
        submit_stood_ms,
        vram_used_mb,
        vram_budget_mb,
        shared_used_mb,
        textures_waiting,
    });

    let top_failed: Vec<(String, u64)> = {
        let mut map = FAILED_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(String, u64)> = std::mem::take(&mut *map).into_iter().collect();
        v.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        v.truncate(5);
        v
    };

    let frame_now = crate::frame::current();
    tracing::info!(
        target: "victory_gpu::diag",
        "DIAG frame={frame_now} fps={avg_fps:.1} (1%low={:.1}) ms(p50={:.1} p95={:.1} p99={:.1} max={:.1}) \
         worst(#{} {:.1}ms: prep={:.1} cp={:.1} tx={:.1} cb={:.1} hb={:.1} gpu_w={:.1} starved={:.1} sweep_max={max_sweep_ms:.1}) | \
         bound={bound_verdict} (gpu_busy={gpu_busy_pct:.0}% starved_by_submit={card_starved_ms:.1}ms submit_wait_gpu={submit_stood_ms:.1}ms) | \
         draws={draws_per_frame:.0}/f drops/f(policy={drop_policy:.1} compiling={drop_compiling:.1}[q={making_now}] failed={drop_failed:.2} ind={indirect_drops_per_frame:.0} unimpl_0x218={unimpl_218}) | \
         vram={vram_used_mb}/{vram_budget_mb}MB shared={shared_used_mb}MB tex_wait={textures_waiting}",
        pct.low_1pct_fps,
        pct.p50_ms,
        pct.p95_ms,
        pct.p99_ms,
        pct.max_ms,
        worst.frame_no,
        worst.total_us as f64 / 1e3,
        worst.cpu_prep_us as f64 / 1e3,
        worst.copy_us as f64 / 1e3,
        worst.tex_us as f64 / 1e3,
        worst.copy_back_us as f64 / 1e3,
        worst.heap_buf_us as f64 / 1e3,
        worst.gpu_wait_us as f64 / 1e3,
        worst.card_starved_us as f64 / 1e3,
    );
    if !top_failed.is_empty() {
        tracing::warn!(
            target: "victory_gpu::diag",
            failed = ?top_failed,
            "DIAG non-policy host pipeline failures in window"
        );
    }

    emit_jsonl(|out| {
        let _ = write!(
            out,
            "{{\"kind\":\"window\",\"frame\":{frame_now},\"samples\":{},\"fps\":{avg_fps:.2},\"low_1pct_fps\":{:.2},\
             \"ms_avg\":{avg_ms:.2},\"ms_p50\":{:.2},\"ms_p95\":{:.2},\"ms_p99\":{:.2},\"ms_max\":{:.2},\
             \"worst\":{{\"frame\":{},\"ms\":{:.2},\"prep_ms\":{:.2},\"copy_ms\":{:.2},\"tex_ms\":{:.2},\"back_ms\":{:.2},\"heap_buf_ms\":{:.2},\"gpu_wait_ms\":{:.2},\"starved_ms\":{:.2},\"sweep_max_ms\":{max_sweep_ms:.2}}},\
             \"bound\":\"{}\",\"gpu_busy_pct\":{gpu_busy_pct:.1},\"cpu_prep_ms\":{cpu_prep_ms:.2},\"copy_ms\":{copy_ms:.2},\"tex_ms\":{tex_ms:.2},\"back_ms\":{back_ms:.2},\"heap_buf_ms\":{heap_buf_ms:.2},\
             \"card_idle_ms\":{card_idle_ms:.2},\"card_starved_ms\":{card_starved_ms:.2},\"submit_stood_ms\":{submit_stood_ms:.2},\
             \"draws_per_f\":{draws_per_frame:.1},\"drops_policy_per_f\":{drop_policy:.2},\"drops_compiling_per_f\":{drop_compiling:.2},\"drops_failed_per_f\":{drop_failed:.3},\"drops_indirect_per_f\":{indirect_drops_per_frame:.1},\
             \"making_queue\":{making_now},\"unimpl_0x1c8\":{unimpl_1c8},\"unimpl_0x218\":{unimpl_218},\
             \"vram_used_mb\":{vram_used_mb},\"vram_budget_mb\":{vram_budget_mb},\"shared_used_mb\":{shared_used_mb},\"tex_waiting\":{textures_waiting}}}",
            samples.len(),
            pct.low_1pct_fps,
            pct.p50_ms,
            pct.p95_ms,
            pct.p99_ms,
            pct.max_ms,
            worst.frame_no,
            worst.total_us as f64 / 1e3,
            worst.cpu_prep_us as f64 / 1e3,
            worst.copy_us as f64 / 1e3,
            worst.tex_us as f64 / 1e3,
            worst.copy_back_us as f64 / 1e3,
            worst.heap_buf_us as f64 / 1e3,
            worst.gpu_wait_us as f64 / 1e3,
            worst.card_starved_us as f64 / 1e3,
            json_escape(&bound_verdict),
        );
    });
    flush_jsonl();
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn jsonl_sink() -> Option<&'static Mutex<BufWriter<File>>> {
    static SINK: OnceLock<Option<Mutex<BufWriter<File>>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var("VICTORY_TELEMETRY_JSONL").ok()?;
        let trimmed = path.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        if let Some(parent) = std::path::Path::new(trimmed).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(trimmed)
            .inspect_err(|e| tracing::warn!(path = trimmed, error = %e, "VICTORY_TELEMETRY_JSONL open failed"))
            .ok()?;
        let mut writer = BufWriter::new(file);
        let _ = writeln!(
            writer,
            "{{\"kind\":\"session_start\",\"pid\":{},\"translator\":\"{}\"}}",
            std::process::id(),
            json_escape(crate::pipeline::translator_id())
        );
        let _ = writer.flush();
        tracing::info!(path = trimmed, "structured JSONL telemetry enabled");
        Some(Mutex::new(writer))
    })
    .as_ref()
}

fn emit_jsonl(build: impl FnOnce(&mut String)) {
    let Some(sink) = jsonl_sink() else {
        return;
    };
    let mut line = String::with_capacity(384);
    build(&mut line);
    line.push('\n');
    let mut writer = sink.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writer.write_all(line.as_bytes());
}

fn flush_jsonl() {
    if let Some(sink) = jsonl_sink() {
        let mut writer = sink.lock().unwrap_or_else(|e| e.into_inner());
        let _ = writer.flush();
    }
}

/// Extracts an embedded ASCII entry/debug symbol (`*CS_*`, `*PS_*`, `*_Wrapped`,
/// etc.) from a console shader container when present, capped for log brevity.
pub(crate) fn container_symbol(container: &[u8]) -> Option<String> {
    const END: &[u8] = b"_Wrapped";
    if let Some((at, _)) = container.windows(END.len()).enumerate().find(|(_, w)| *w == END) {
        let start = at.saturating_sub(96);
        let before = &container[start..at];
        let sym = before
            .rsplit(|b| !b.is_ascii_alphanumeric() && *b != b'_' && *b != b':')
            .next()
            .unwrap_or_default();
        if sym.len() >= 3 {
            return Some(String::from_utf8_lossy(sym).into_owned());
        }
    }
    for prefix in [&b"CS_"[..], &b"PS_"[..], &b"VS_"[..], &b"MS_"[..]] {
        if let Some((at, _)) = container
            .windows(prefix.len())
            .enumerate()
            .find(|(_, w)| *w == prefix)
        {
            let slice = &container[at..container.len().min(at + 72)];
            let end = slice
                .iter()
                .position(|b| !b.is_ascii_alphanumeric() && *b != b'_')
                .unwrap_or(slice.len());
            if end >= 4 {
                return Some(String::from_utf8_lossy(&slice[..end]).into_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_one_percent_low_match_known_distribution() {
        let samples: Vec<FrameSample> = (1..=100)
            .map(|i| FrameSample {
                frame_no: i,
                total_us: i * 1_000, // 1.0 ms .. 100.0 ms
                ..Default::default()
            })
            .collect();
        let pct = compute_percentiles(&samples);
        assert!((pct.p50_ms - 50.0).abs() < 1.5, "{pct:?}");
        assert!((pct.p95_ms - 95.0).abs() < 1.5, "{pct:?}");
        assert!((pct.p99_ms - 99.0).abs() < 1.5, "{pct:?}");
        assert!((pct.max_ms - 100.0).abs() < 1e-6, "{pct:?}");
        // Slowest 1% of 100 samples = 100.0 ms -> 10.0 FPS.
        assert!((pct.low_1pct_fps - 10.0).abs() < 1e-6, "{pct:?}");
    }

    #[test]
    fn bottleneck_classifier_distinguishes_cpu_starvation_vram_spill_and_gpu_bound() {
        let (verdict, busy) = classify_bottleneck(&BottleneckInputs {
            frame_ms: 58.0,
            cpu_prep_ms: 27.0,
            copy_ms: 7.5,
            copy_back_ms: 9.2,
            heap_buf_ms: 6.1,
            gpu_wait_ms: 0.0,
            card_idle_ms: 9.5,
            card_starved_ms: 7.8,
            submit_stood_ms: 0.0,
            vram_used_mb: 9_504,
            vram_budget_mb: 10_175,
            shared_used_mb: 5_892,
            textures_waiting: 28_959,
        });
        assert!(verdict.contains("CPU-SUBMIT-STARVING-GPU"), "{verdict}");
        assert!(verdict.contains("CPU-READBACK"), "{verdict}");
        assert!(verdict.contains("VRAM-SPILL"), "{verdict}");
        assert!(verdict.contains("BINDLESS-HEAP-SCAN"), "{verdict}");
        assert!((busy - 83.6).abs() < 1.0, "busy={busy}");

        let (gpu_only, gpu_busy) = classify_bottleneck(&BottleneckInputs {
            frame_ms: 33.3,
            cpu_prep_ms: 5.0,
            copy_ms: 1.0,
            copy_back_ms: 0.5,
            heap_buf_ms: 0.5,
            gpu_wait_ms: 12.0,
            card_idle_ms: 1.0,
            card_starved_ms: 0.4,
            submit_stood_ms: 14.0,
            vram_used_mb: 6_000,
            vram_budget_mb: 11_000,
            shared_used_mb: 512,
            textures_waiting: 0,
        });
        assert_eq!(gpu_only, "GPU-BOUND");
        assert!(gpu_busy > 96.0);
    }

    #[test]
    fn container_symbol_extracts_wrapped_and_prefixed_entry_names() {
        let wrapped = b"\x00\x01lighting:CS_TemporalResolve2_Opaque_Wrapped\x00";
        assert_eq!(
            container_symbol(wrapped).as_deref(),
            Some("lighting:CS_TemporalResolve2_Opaque")
        );
        let plain = b"\x00PS_TiledWeathering_WET_01\x00";
        assert_eq!(
            container_symbol(plain).as_deref(),
            Some("PS_TiledWeathering_WET_01")
        );
        assert_eq!(container_symbol(b"\x00\x01\x02"), None);
    }

    #[test]
    fn active_guard_nests_and_restores_previous_pipeline() {
        assert_eq!(ACTIVE_PIPELINE.with(Cell::get), 0);
        {
            let _outer = ActiveGuard::new(0x1234);
            assert_eq!(ACTIVE_PIPELINE.with(Cell::get), 0x1234);
            {
                let _inner = ActiveGuard::new(0x5678);
                assert_eq!(ACTIVE_PIPELINE.with(Cell::get), 0x5678);
            }
            assert_eq!(ACTIVE_PIPELINE.with(Cell::get), 0x1234);
        }
        assert_eq!(ACTIVE_PIPELINE.with(Cell::get), 0);
    }
}
