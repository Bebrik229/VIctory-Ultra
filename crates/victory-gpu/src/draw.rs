//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Per-table resource declaration annotated with static UAV write attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TableEntry {
    pub(crate) used: UsedResource,
    pub(crate) statically_written: bool,
    pub(crate) write_max: Option<u32>,
}

impl std::ops::Deref for TableEntry {
    type Target = UsedResource;

    fn deref(&self) -> &Self::Target {
        &self.used
    }
}

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    dynamic_written: bool,
    exact_written_entries: Vec<(u32, Option<u32>)>,
    srv_mask: [u64; 4],
    non_mask_entries: Vec<u16>,
    max_dword: u32,
    entries: Vec<TableEntry>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    /// (Fox T, `VICTORY_TABLE_NAMED_ONLY`) The descriptors of the table the
    /// program can read (`HostShader::table_reads`) and those its used-resource
    /// list names, sorted; `None`: any (read at a computed place, picked by a
    /// root constant, or not known).
    named: Option<Vec<u32>>,
}

impl TablePlan {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView], reads: Option<&[(u8, u32)]>) -> Self {
        Self::with_uav_writes(
            used,
            indexed,
            reads,
            &crate::pipeline::uav_writes::UavWritePlan::All,
        )
    }

    pub(crate) fn with_uav_writes(
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        reads: Option<&[(u8, u32)]>,
        uav_writes: &crate::pipeline::uav_writes::UavWritePlan,
    ) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                dynamic_written: uav_writes.is_table_dynamic(slot),
                exact_written_entries: uav_writes.exact_table_entries(slot),
                srv_mask: [0; 4],
                non_mask_entries: Vec::new(),
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
                named: None,
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            let entry_idx = group.entries.len();
            if u.kind == ResourceType::Srv
                && u.table_offset_dwords.is_multiple_of(8)
                && (u.table_offset_dwords / 8) < 256
            {
                let k = (u.table_offset_dwords / 8) as usize;
                group.srv_mask[k >> 6] |= 1u64 << (k & 63);
            } else if u.kind != ResourceType::Cbv {
                group.non_mask_entries.push(entry_idx as u16);
            }
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, entry_idx));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, entry_idx));
            let statically_written = u.kind == ResourceType::Uav
                && uav_writes.is_table_uav_written(u.slot, u.table_offset_dwords);
            let write_max = if statically_written {
                uav_writes.table_uav_bound(u.slot, u.table_offset_dwords)
            } else {
                None
            };
            group.entries.push(TableEntry {
                used: u,
                statically_written,
                write_max,
            });
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
            group.named = reads.and_then(|reads| {
                let mut named: Vec<u32> = group.by_descriptor.iter().map(|d| d.0).collect();
                for &(_, k) in reads.iter().filter(|r| r.0 == group.slot) {
                    if k == u32::MAX {
                        return None;
                    }
                    named.push(k);
                }
                named.sort_unstable();
                named.dedup();
                group.indexed.is_empty().then_some(named)
            });
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn snapshot_required(&self, state: &State, compute: bool) -> bool {
        self.has_cbv
            || match state.roots_ref(compute).get(usize::from(self.slot)) {
                Some(&Root::Table(table)) => state.heap_of(table).is_some_and(|(heap, _)| {
                    heap.host().is_some_and(|host| self.needs_snapshot(heap, host.count(), table))
                }),
                _ => false,
            }
    }

    fn indexed_descriptor(&self, state: &State, compute: bool, index: &RootIndexedView) -> u32 {
        let constant = state.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
        // Match the shader's wrapping i32 byte offset and shift by five.
        index.byte_offset.wrapping_add(constant << index.shift) / 32
    }

    fn snapshot_count(&self, state: &State, compute: bool) -> u32 {
        self.indexed.iter().map(|index| self.indexed_descriptor(state, compute, index))
            .fold(self.max_dword / 8, u32::max) + 1
    }

    fn entry(&self, descriptor: u32) -> Option<&TableEntry> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    #[inline]
    fn descriptor_write_plan(&self, descriptor: u32) -> (bool, Option<u32>) {
        if self.dynamic_written {
            return (true, None);
        }
        let Some(dw) = descriptor.checked_mul(8) else {
            return (false, None);
        };
        match self.exact_written_entries.binary_search_by_key(&dw, |&(d, _)| d) {
            Ok(i) => (true, self.exact_written_entries[i].1),
            Err(_) => (false, None),
        }
    }

    #[inline]
    fn is_descriptor_written(&self, descriptor: u32) -> bool {
        self.descriptor_write_plan(descriptor).0
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let Some(unmirrored) = heap.unmirrored_handles(host_count) else {
            return false;
        };
        let unmirrored_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .is_some_and(|end| unmirrored.contains(&end))
        };
        match table
            .checked_add(u64::from(self.max_dword) * 4)
            .and_then(|end| heap.index(end))
        {
            Some(i) => i >= host_count,
            None => self.entries.iter().any(|u| unmirrored_at(u.table_offset_dwords)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// While a mesh draw through the pipeline's amplified twin is prepared
    /// (`State::amplified`): `State::bind` sets the twin.
    static AMPLIFIED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// `VICTORY_HEAP_RECHECK_LONG=0`: a texture picked by index is not looked
/// at again after the last of [`RECHECK_FRAMES`] (g6-vt2: on by default).
fn recheck_long() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK_LONG").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `VICTORY_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
pub(crate) struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// Where `State::heap_textures` records its uploads: into a title list or into
/// `victory-heap` batches.
pub(crate) enum TextureTarget<'a> {
    List(&'a HostList),
    Ahead(&'a mut crate::heap_worker::Batch),
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

pub(crate) fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    let h = shader.hash.as_str();
    BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
}

/// Last presented-frame number on which a world draw synced heap textures.
static LAST_WORLD_HEAP_TEX_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// Whether buffer UAV write declarations are filtered and bounded using each
/// shader's static [`crate::pipeline::uav_writes::UavWritePlan`] (`VICTORY_AB`
/// override first, else `VICTORY_UAV_WRITE_MASK == "1"`, default `false` for
/// clean A/B comparison).
pub(crate) fn uav_write_mask() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_UAV_WRITE_MASK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_WRITE_MASK").is_some_and(|v| v == "1"))
}

/// 1-Hz telemetry counters for `VICTORY_UAV_WRITE_MASK`.
static ROOT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static ROOT_BOUNDED: AtomicU64 = AtomicU64::new(0);
static ROOT_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
static TABLE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TABLE_BOUNDED: AtomicU64 = AtomicU64::new(0);
static TABLE_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn table_write_clamp_on(mask_on: bool) -> bool {
    if mask_on {
        return true;
    }
    if crate::ab::bit("VICTORY_UAV_WRITE_MASK").is_some() {
        return false;
    }
    static UNSET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNSET.get_or_init(|| std::env::var_os("VICTORY_UAV_WRITE_MASK").is_none())
        && crate::queue::late_fence_join_active()
}

pub(crate) fn uav_write_mask_line(frames: f64) {
    let f = frames.max(1.0);
    let root_skipped = ROOT_SKIPPED.swap(0, Ordering::Relaxed) as f64 / f;
    let root_bounded = ROOT_BOUNDED.swap(0, Ordering::Relaxed) as f64 / f;
    let root_mb = ROOT_BYTES_SAVED.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let table_skipped = TABLE_SKIPPED.swap(0, Ordering::Relaxed) as f64 / f;
    let table_bounded = TABLE_BOUNDED.swap(0, Ordering::Relaxed) as f64 / f;
    let table_mb = TABLE_BYTES_SAVED.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    if root_skipped + root_bounded + table_skipped + table_bounded > 0.0 {
        tracing::info!(
            "UAV write mask per frame (VICTORY_UAV_WRITE_MASK): {root_skipped:.0} root UAVs skipped, \
             {root_bounded:.0} root UAVs bounded ({root_mb:.1} MB root saved), \
             {table_skipped:.0} table buffer UAVs skipped, {table_bounded:.0} table buffer UAVs bounded ({table_mb:.1} MB table saved)"
        );
    }
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VICTORY_PORT_CONSTANTS=1`) are
/// clamped alone, right before they run (`VICTORY_PORT_CONSTANTS_ORDER`; `=0`:
/// in batches and windows as any other).
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// the record. For a host copy that is fine, its bytes are the title's of
/// the submission. Where the card reads the title's memory in place, the
/// records the title's culling passes write between the two are read before
/// they are written: the execution draws the records of an earlier frame,
/// or none. With port 1 on, palms and trees in the boat mission's cutscene
/// were missing for runs of frames while the camera moved (runs pop-5,
/// pop-11 to pop-13), and with ports 1 and 5 off they were not (pop-10;
/// POPIN.md).
fn in_place_order() -> bool {
    crate::toggled!("VICTORY_PORT_CONSTANTS_ORDER")
}

/// With [`in_place_order`]: such executions never in a batch (unset or
/// `VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`: the palms stayed in every frame,
/// run pop-14). `=0`: in a batch opened after the last shader that may
/// write buffers; not enough, the palms still came and went (run pop-15).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER_ALONE").is_none_or(|v| v != "0"))
}

/// Since the last line: indirect executions with arguments in place, those
/// clamped alone for it, and the 1 MiB ranges they came from (diagnostics).
static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// An indirect execution of `kind` with its arguments at `arguments` in place.
fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    let mut ranges = IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

/// With the frame line: indirect executions with arguments in place per
/// frame over `frames`, and the ranges most of them came from.
pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| format!("{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh", mb << 20, n[0] as f64 / frames, n[1] as f64 / frames, n[2] as f64 / frames))
        .collect();
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VICTORY_PORT_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

/// Whether single-record indirect mesh draws execute directly from the host
/// copy's buffer via `ExecuteIndirect` (`VICTORY_MESH_DIRECT=0`: off, clamped
/// via `indirect` as before). Requires [`crate::host::narrow::kept`] so held
/// UAV waits include `D3D12_BARRIER_SYNC_EXECUTE_INDIRECT` / `INDIRECT_ARGUMENT`.
fn mesh_direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::host::narrow::kept()
        && *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_DIRECT").is_none_or(|v| v != "0"))
}

/// Whether single-record uncounted indirect compute dispatches bypass the
/// indirect clamp pass and execute directly via `ExecuteIndirect`
/// (`VICTORY_AB` override first, else default ON unless `VICTORY_DIRECT_DISPATCH_INDIRECT == "0"`).
fn direct_dispatch_indirect() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_DIRECT_DISPATCH_INDIRECT") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DIRECT_DISPATCH_INDIRECT").is_none_or(|v| v != "0")
    })
}

/// Whether single-record uncounted indirect `DRAW` / `INDEXED` draws bypass the
/// indirect clamp/batch/window scratch pass and execute directly via
/// `ExecuteIndirect` (`VICTORY_AB` override first, else default ON unless `VICTORY_DIRECT_DRAW_INDIRECT == "0"`).
fn direct_draw_indirect() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_DIRECT_DRAW_INDIRECT") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DIRECT_DRAW_INDIRECT").is_none_or(|v| v != "0")
    })
}

fn direct_draw_indirect_args_ok(kind: u32, stride: u32, offset: u64, buf_len: u64) -> bool {
    let min_stride = match kind {
        0 => 16,
        1 => 20,
        _ => return false,
    };
    stride >= min_stride
        && offset.is_multiple_of(4)
        && offset
            .checked_add(u64::from(stride))
            .is_some_and(|end| end <= buf_len)
}

fn is_wide_tile_dispatch_hash(hash: &str) -> bool {
    matches!(hash, "2dc364df5d3278b8" | "940c2635dc1312f4")
}

fn is_wide_tile_dispatch(p: &HostPipeline) -> bool {
    p.stages.iter().any(|s| is_wide_tile_dispatch_hash(&s.shader.hash))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
/// (Fox port C2, from victory-dev P3; `VICTORY_BIND_FILTER=1`, default off =
/// cool_fox) Root arguments a draw would give the host list again unchanged
/// are left out. D3D12 keeps root arguments from one draw to the next until a
/// root signature is set; fox sets the root signature only when it changes
/// (`State::host_roots`, zeroed by every pass of ours that binds its own and
/// by `replay`), and this record is cleared with it. Fox's `BIND_CACHE`
/// covers targets and pipelines only. Counted in "bind filter: root
/// arguments given N, left out M" every 2^20 given.
pub(crate) fn bind_filter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BIND_FILTER").is_some_and(|v| v == "1"))
}

/// (`VICTORY_BIND_FILTER`) Since the start: root arguments given, left out.
pub(crate) static FILTERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts one root argument given or left out; a line every 2^20 of them.
fn filtered(same: bool) {
    let n = FILTERED[usize::from(same)].fetch_add(1, Ordering::Relaxed) + 1;
    if !same && n.is_multiple_of(1 << 20) {
        tracing::info!(
            "bind filter (VICTORY_BIND_FILTER=1), since the start: root arguments given {}, left out as unchanged {}",
            n,
            FILTERED[1].load(Ordering::Relaxed)
        );
    }
}

/// (`VICTORY_BIND_FILTER`) A root argument as last given to the host list.
#[derive(Debug, Clone, PartialEq, Default)]
enum GivenRoot {
    #[default]
    None,
    /// Root constants, all the parameter's words.
    Words(Vec<u32>),
    /// A root view: constant buffer 0, shader resource 1; its GPU address.
    View(u8, u64),
    /// A descriptor table's first host descriptor.
    Table(u64),
}

const DIRECT_SRV_CAP: usize = 4096;
const SRV_READABLE_CAP: usize = 4096;

/// L2-resident direct-mapped cache entry (48 bytes; 4,096 entries = 192 KB)
/// for an SRV direct-table slot already mirrored, marked readable, and tabled.
#[derive(Clone, Copy, Default)]
struct DirectSrvEntry {
    cgen: u32,
    depth_hit: bool,
    ro_ok: bool,
    is_tex: bool,
    words: [u32; 3],
    handle: u64,
    tested_depth: usize,
    epoch: u64,
}

/// L2-resident direct-mapped cache entry (40 bytes; 4,096 entries = 160 KB) for an SRV
/// record `words` already marked readable in this list across pipelines/tables.
#[derive(Clone, Copy, Default)]
struct SrvReadableEntry {
    cgen: u32,
    depth_hit: bool,
    ro_ok: bool,
    words: [u32; 3],
    tested_depth: usize,
    epoch: u64,
}

#[derive(Default)]
pub(crate) struct State {
    cache_gen: u32,
    direct_srv: Option<Box<[DirectSrvEntry]>>,
    srv_readable: Option<Box<[SrvReadableEntry]>>,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// (Fox port C2, `VICTORY_BIND_FILTER`) Root arguments as last given to
    /// the host list, graphics and compute, by parameter.
    given: [Vec<GivenRoot>; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Selected view-heap bank for the active recording: `(title_heap, bank_index)`.
    view_bank: Option<(usize, usize)>,
    /// Tables made afresh in this list: (table, slot count, contents, uav_write_mask) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64, bool), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, heap identity, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Per-recorder slab of reserved dynamic slots
    /// `(title_heap, heap_id, bank, first, len, used)` (`VICTORY_DYNAMIC_SLAB`)
    /// to avoid per-table mutex contention on `HeapBank::next`
    /// (provenance: ToLIManl/VIctory-Hydra d831214bd & 81386fcf5, ToLIManl, GPL-3.0-or-later).
    slab: Option<(usize, u64, usize, u32, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// (Fox T, `VICTORY_TABLE_MEMO`) Table entries made readable in this
    /// list, by what they are: the epoch the list had after it, and whether it
    /// read the depth target the draw tests ([`State::entry_begin`]).
    entry_memo: std::collections::HashMap<EntryKey, (u64, bool, Seen), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// (Fox T, `VICTORY_TABLE_MEMO`) Root views brought up to date in this
    /// list: (address, kind) -> (epoch after, host address).
    view_memo: std::collections::HashMap<(u64, u8), (u64, Option<u64>), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// (Fox T, `VICTORY_LIST_HOLD`) Reused for each new table's kept resources.
    copy_batch: crate::descriptor::host::CopyBatch,
    /// (Fox T, `VICTORY_BIND_SAME`) Last bind's key and `TESTED_DEPTH` on this list.
    last_bind: Option<(BindKey, (usize, bool))>,
    /// (`VICTORY_QUIET_WAITS`) No shader write, copy, clear or resolve has been
    /// recorded since the last full wait on this host list.
    quiet: bool,
}

/// (Fox T, `VICTORY_TABLE_MEMO`) A table entry as [`readable`] takes it: the
/// descriptor's address and its 32 bytes in title memory, how the shader
/// reads it, whether the shader stores, and the depth target the draw tests.
type EntryKey = (u64, [u64; 4], ResourceType, bool, Option<u32>, usize);

enum EntryMemo {
    Off,
    Skip,
    Do { key: EntryKey, hit: bool, epoch: u64, depth_before: (usize, bool), depth_hit: bool },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Nothing,
    Texture(usize, usize),
    Placed(usize, usize),
}

fn copy_of(r: usize) -> usize {
    crate::resource::made_copy(r as This).map_or(0, |c| std::sync::Arc::as_ptr(&c) as usize)
}

fn memo_copy(view: &crate::descriptor::View) -> Option<Seen> {
    use crate::descriptor::View;
    let texture = |r: usize| -> Option<(usize, usize)> {
        if crate::resource::buffer_bytes(r as This).is_some() { None } else { Some((r, copy_of(r))) }
    };
    let aliased = |r: usize| crate::resource::alias_of(r as This).is_some();
    if let View::Shader(r, _) | View::Unordered(r, _, _) = view
        && aliased(*r)
    {
        return None;
    }
    if let View::Placed(..) = view
        && let Some(View::Shader(r, _) | View::Unordered(r, _, _)) = crate::descriptor::host::placed_texture(view)
        && aliased(r)
    {
        return None;
    }
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => Some(texture(*r).map_or(Seen::Nothing, |(r, c)| Seen::Texture(r, c))),
        View::Constant(..) => Some(Seen::Nothing),
        View::Placed(..) => match crate::descriptor::host::placed_texture(view) {
            Some(View::Shader(r, _) | View::Unordered(r, _, _)) => Some(texture(r).map_or(Seen::Nothing, |(r, c)| Seen::Placed(r, c))),
            Some(_) => None,
            None => Some(Seen::Nothing),
        },
        _ => None,
    }
}

fn copy_stands(seen: Seen, handle: u64) -> bool {
    match seen {
        Seen::Nothing => true,
        Seen::Texture(r, copy) => copy_of(r) == copy,
        Seen::Placed(r, copy) => crate::descriptor::view(handle).is_some_and(|view| {
            matches!(
                crate::descriptor::host::placed_texture(&view),
                Some(crate::descriptor::View::Shader(p, _) | crate::descriptor::View::Unordered(p, _, _)) if p == r
            ) && copy_of(r) == copy
        }),
    }
}

/// `VICTORY_TABLE_MEMO_SLOTS=1` (with `VICTORY_TABLE_MEMO`): the memo also for
/// the slots of tables made afresh.
fn table_memo_slots() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    table_memo() != 0 && *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_MEMO_SLOTS").is_some_and(|v| v == "1"))
}

/// `VICTORY_TABLE_MEMO`: 0 off (default), 1 on, 2 verify.
fn table_memo() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_TABLE_MEMO").as_deref() {
        Ok("1") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

static MEMO: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

thread_local! {
    static MEMO_LOCAL: std::cell::RefCell<([u64; 13], u32)> = const { std::cell::RefCell::new(([0; 13], 0)) };
}

fn memo_count(i: usize) {
    MEMO_LOCAL.with_borrow_mut(|(c, n)| {
        c[i] += 1;
        *n += 1;
        if *n >= 4096 {
            *n = 0;
            for (k, v) in c.iter_mut().enumerate() {
                MEMO[k].fetch_add(std::mem::take(v), Ordering::Relaxed);
            }
        }
    });
}

/// Logs `VICTORY_TABLE_MEMO` hit statistics per frame when active.
pub(crate) fn table_memo_line(frames: f64) {
    if table_memo() == 0 {
        return;
    }
    let v: [u64; 13] = std::array::from_fn(|i| MEMO[i].swap(0, Ordering::Relaxed));
    let f = frames.max(1.0);
    tracing::info!(
        "table memo (VICTORY_TABLE_MEMO={}) per frame: table entries {:.0}, hits {:.0} ({:.1} %); root views {:.0}, hits {:.0} ({:.1} %)",
        if table_memo() == 2 { "verify" } else { "1" },
        v[0] as f64 / f,
        v[1] as f64 / f,
        100.0 * v[1] as f64 / v[0].max(1) as f64,
        v[5] as f64 / f,
        v[6] as f64 / f,
        100.0 * v[6] as f64 / v[5].max(1) as f64,
    );
}

/// `VICTORY_LIST_ALIAS_EXACT=1` (default off): views of new tables known
/// ready in the list (`make_listed`'s `ready`) are made readable again when
/// they show an aliased texture ([`aliased_view`]).
fn list_alias_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_ALIAS_EXACT").is_some_and(|v| v == "1"))
}

/// (`VICTORY_LIST_ALIAS_EXACT`) Ready skips refused for an aliased texture,
/// and of them those whose readable() did something (the copy was due).
static LIST_ALIAS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether `view` (directly or placed in memory) shows a texture read through
/// an alias copy (`crate::texture::alias`).
fn aliased_view(view: &View) -> bool {
    let resource = match view {
        View::Shader(r, _) => Some(*r),
        View::Placed(..) => match crate::descriptor::host::placed_texture(view) {
            Some(View::Shader(r, _)) => Some(r),
            _ => None,
        },
        _ => None,
    };
    resource.is_some_and(|r| crate::resource::alias_of(r as This).is_some())
}

/// The texture an aliased view shows, for the log: size, format.
fn alias_label(view: &View) -> String {
    let resource = match view {
        View::Shader(r, _) => Some(*r),
        View::Placed(..) => match crate::descriptor::host::placed_texture(view) {
            Some(View::Shader(r, _)) => Some(r),
            _ => None,
        },
        _ => None,
    };
    match resource.and_then(|r| crate::resource::host_resource(r as This)) {
        Some(t) => {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{}x{} format {} levels {}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels)
        }
        None => "(no host texture)".into(),
    }
}

/// For the frame lines.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn list_alias_line(frames: f64) {
    if !list_alias_exact() {
        return;
    }
    let f = frames.max(1.0);
    let [a, b] = [0, 1].map(|i| LIST_ALIAS[i].swap(0, Ordering::Relaxed) as f64 / f);
    tracing::info!(
        "aliased views of new tables (VICTORY_LIST_ALIAS_EXACT=1) per frame: {a:.1} taken as ready made readable again, {b:.1} of them had their copy redone (a stale read without the switch)"
    );
}

/// `VICTORY_TABLE_NAMED_ONLY`: 0 off (default); 1 a new table's slots made
/// only where the program can read them ([`TableGroup::named`]), the others
/// left as they are (no shader reads them), and made when a later program of
/// the list that reuses the table reads them; 2 verify (every slot made as
/// before; what named-only would have made is kept and checked).
fn table_named_only() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_TABLE_NAMED_ONLY").as_deref() {
        Ok("1") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

/// The slots below `n` a program reads of `group`'s table; `None`: any.
fn named_need(group: &TableGroup, n: u32) -> Option<&[u32]> {
    let named = group.named.as_deref()?;
    Some(&named[..named.partition_point(|&k| k < n)])
}

fn bit(bits: &[u64], k: u32) -> bool {
    bits.get((k / 64) as usize).is_some_and(|w| w >> (k % 64) & 1 != 0)
}

fn set_bit(bits: &mut [u64], k: u32) {
    if let Some(w) = bits.get_mut((k / 64) as usize) {
        *w |= 1 << (k % 64);
    }
}

/// (`VICTORY_TABLE_NAMED_ONLY`) 0 slots left as they are (verify: would
/// be); 1 reused tables with slots added, 2 the slots; 3 verify: slots a
/// program names not ready (must be 0); 4 verify: slots the code reads past
/// the table (made by neither path); 5 verify: slots the code reads that its
/// used-resource list does not name; 6 new tables named-only applies to; 7
/// new tables.
static NAMED_ONLY: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

thread_local! {
    static NAMED_ONLY_LOCAL: std::cell::RefCell<([u64; 8], u32)> = const { std::cell::RefCell::new(([0; 8], 0)) };
}

fn named_count(i: usize, by: u64) {
    if table_named_only() == 0 {
        return;
    }
    NAMED_ONLY_LOCAL.with_borrow_mut(|(c, n)| {
        c[i] += by;
        *n += 1;
        if *n >= 2048 {
            *n = 0;
            for (k, v) in c.iter_mut().enumerate() {
                NAMED_ONLY[k].fetch_add(std::mem::take(v), Ordering::Relaxed);
            }
        }
    });
}

/// For the frame lines.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn table_named_only_line(frames: f64) {
    if table_named_only() == 0 {
        return;
    }
    let v: [u64; 8] = std::array::from_fn(|i| NAMED_ONLY[i].swap(0, Ordering::Relaxed));
    let f = frames.max(1.0);
    tracing::info!(
        "named-only tables (VICTORY_TABLE_NAMED_ONLY={}) per frame: new tables {:.0}, of them named-only {:.0}; slots skipped {:.0}; \
         tables reused with slots added {:.1} ({:.1} slots); verify: slots a program names not ready {:.1} (must be 0), \
         slots the code reads past the table {:.1}, slots the code reads that its used list does not name {:.1}",
        if table_named_only() == 2 { "verify" } else { "1" },
        v[7] as f64 / f,
        v[6] as f64 / f,
        v[0] as f64 / f,
        v[1] as f64 / f,
        v[2] as f64 / f,
        v[3] as f64 / f,
        v[4] as f64 / f,
        v[5] as f64 / f,
    );
}

/// FNV-1a mix over 64-bit words.
fn mix(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

/// (Fox T, `VICTORY_BIND_SAME`) Key capturing all state a `bind` depends on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BindKey {
    epoch: u64,
    pso: usize,
    compute: bool,
    uav_write_mask: bool,
    heaps: [usize; 2],
    view_bank: Option<(usize, usize)>,
    depth: usize,
    depth_state: u32,
    roots: u64,
    descriptors: u64,
}

/// `VICTORY_BIND_SAME`: 0 off (default), 1 on, 2/`verify` (run whole bind and verify zero changes).
fn bind_same() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_BIND_SAME").as_deref() {
        Ok("1") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

#[derive(Default)]
struct SameCounts([u64; 8]);

static BIND_SAME: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

impl Drop for SameCounts {
    fn drop(&mut self) {
        for (i, &n) in self.0.iter().enumerate() {
            BIND_SAME[i].fetch_add(n, Ordering::Relaxed);
        }
    }
}

thread_local! {
    static ROOT_DIFFS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SAME: std::cell::RefCell<(SameCounts, u32)> = std::cell::RefCell::new((SameCounts::default(), 0));
}

fn same_count(i: usize) {
    SAME.with_borrow_mut(|(c, n)| {
        c.0[i] += 1;
        if i == 0 {
            *n += 1;
            if *n >= 1024 {
                *n = 0;
                for (k, v) in c.0.iter_mut().enumerate() {
                    BIND_SAME[k].fetch_add(std::mem::take(v), Ordering::Relaxed);
                }
            }
        }
    });
}

/// Telemetry line for `VICTORY_BIND_SAME`.
pub(crate) fn bind_same_line(frames: f64) {
    if bind_same() == 0 {
        return;
    }
    let v: [u64; 8] = std::array::from_fn(|i| BIND_SAME[i].swap(0, Ordering::Relaxed));
    let f = frames.max(1.0);
    tracing::info!(
        "same binds (VICTORY_BIND_SAME={}) per frame: {:.0} binds looked at, {:.0} hits ({:.1} %), {:.0} uncacheable; \
         verify diffs (must be 0): epoch {:.1}, deferred {:.1}, dynamic {:.1}, roots {:.1}",
        if bind_same() == 2 { "verify" } else { "1" },
        v[0] as f64 / f,
        v[1] as f64 / f,
        100.0 * v[1] as f64 / v[0].max(1) as f64,
        v[6] as f64 / f,
        v[2] as f64 / f,
        v[3] as f64 / f,
        v[4] as f64 / f,
        v[5] as f64 / f,
    );
}

pub(crate) static PROBE_EMPTY: AtomicU64 = AtomicU64::new(0);

/// Whether each command-list recorder reserves dynamic descriptor slots in a
/// local slab (`VICTORY_DYNAMIC_SLAB`, on by default; `0`: one locked call per table).
fn dynamic_slab_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DYNAMIC_SLAB").is_none_or(|v| v != "0"))
}

const DYNAMIC_SLAB: u32 = 256;

impl Drop for State {
    fn drop(&mut self) {
        self.flush_slab();
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
    }
}

/// (`VICTORY_TABLE_SAME`, A/B-able via `VICTORY_AB`) A root table entry read by a
/// stage without a fresh table: `(handle, heap_ptr, kind, 32B_record, tested_depth, depth_hit)`.
type SameEntry = (u64, usize, ResourceType, [u64; 4], usize, bool);

fn table_same() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default = *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_SAME").is_none_or(|v| v != "0"));
    crate::ab::pick("VICTORY_TABLE_SAME").unwrap_or(default)
}

std::thread_local! {
    /// (`VICTORY_TABLE_SAME`) For the list now recording (`epoch`): the non-UAV
    /// table entries already mirrored and made readable in it.
    static SAME_ENTRIES: std::cell::Cell<(u64, Vec<SameEntry>)> = const { std::cell::Cell::new((0, Vec::new())) };
}

fn remember_same_entry(
    epoch: u64,
    key: Option<(u64, usize, ResourceType, [u64; 4], usize)>,
    depth_hit: bool,
) {
    if let Some((h, hp, k, r, td)) = key {
        SAME_ENTRIES.with(|cell| {
            let (at, mut entries) = cell.take();
            if at != epoch {
                entries.clear();
            }
            if entries.len() < 256 {
                entries.push((h, hp, k, r, td, depth_hit));
            }
            cell.set((epoch, entries));
        });
    }
}

impl State {
    /// Commits the used prefix of any active per-recorder dynamic slot slab to
    /// `self.dynamic` and immediately returns its unused tail to the heap.
    pub(crate) fn flush_slab(&mut self) {
        if let Some((heap, id, _bank, first, len, used)) = self.slab.take() {
            if used > 0 {
                self.dynamic.push((heap, id, first, used));
            }
            if used < len {
                crate::descriptor::release_dynamic(heap, id, first + used, len - used);
            }
        }
    }

    /// Reserves `n` consecutive dynamic slots in `bank` of `host`, serving from
    /// this recorder's local slab when enabled (`VICTORY_DYNAMIC_SLAB`) and
    /// `n <= DYNAMIC_SLAB` (provenance: ToLIManl/VIctory-Hydra d831214bd & 81386fcf5, ToLIManl, GPL-3.0-or-later).
    fn alloc_dynamic(
        &mut self,
        heap: usize,
        host_id: u64,
        bank: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        if dynamic_slab_on() && n > 0 && n <= DYNAMIC_SLAB {
            if let Some((h, id, b, first, len, used)) = &mut self.slab
                && *h == heap
                && *id == host_id
                && *b == bank
                && used.checked_add(n).is_some_and(|end| end <= *len)
            {
                let out = *first + *used;
                *used += n;
                return Some(out);
            }
            self.flush_slab();
            let (first, got) = host
                .dynamic_slab_in(bank, n, DYNAMIC_SLAB)
                .or_else(|| crate::host::wait_for_slots(|| host.dynamic_slab_in(bank, n, DYNAMIC_SLAB)))?;
            self.slab = Some((heap, host_id, bank, first, got, n));
            return Some(first);
        }
        let first = host
            .dynamic_in(bank, n)
            .or_else(|| crate::host::wait_for_slots(|| host.dynamic_in(bank, n)))?;
        self.dynamic.push((heap, host_id, first, n));
        Some(first)
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.flush_slab();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.entry_memo.clear();
        self.view_memo.clear();
        self.view_bank = None;
        self.host_heaps_set = false;
        self.tables_gone = true;
        self.bump_cache_gen();
    }

    #[inline]
    fn bump_cache_gen(&mut self) {
        self.cache_gen = self.cache_gen.wrapping_add(1);
        if self.cache_gen == 0 {
            self.cache_gen = 1;
            if let Some(buf) = self.direct_srv.as_deref_mut() {
                buf.fill(DirectSrvEntry::default());
            }
            if let Some(buf) = self.srv_readable.as_deref_mut() {
                buf.fill(SrvReadableEntry::default());
            }
        }
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Full buffer-heap rescan cadence (`VICTORY_HEAP_RESCAN_FRAMES`, falling back to
/// `VICTORY_HEAP_ROUND`, default 16; `0`: only `changed` slots after pass 0).
fn heap_round() -> u64 {
    static ROUND: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ROUND.get_or_init(|| {
        std::env::var("VICTORY_HEAP_RESCAN_FRAMES")
            .ok()
            .or_else(|| std::env::var("VICTORY_HEAP_ROUND").ok())
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(HEAP_ROUND)
    })
}

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
struct HeapRanges<T> {
    /// Index into `dense` per slot (`u32::MAX` = empty).
    index: Vec<u32>,
    /// Tightly packed `(slot, (T, from, to))` for active slots only.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

/// Descriptor-derived references belong to the heap that produced them.
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    last_spans: usize,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self {
            passes: 0,
            ranges: HeapRanges::default(),
            unwatched: Default::default(),
            last_spans: 0,
        }
    }
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        if slot >= self.index.len() {
            return;
        }
        let idx = self.index[slot];
        if idx == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let idx = idx as usize;
        self.dense.swap_remove(idx);
        if let Some((moved_slot, _)) = self.dense.get(idx) {
            self.index[*moved_slot as usize] = idx as u32;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot_idx = slot as usize;
        let Some(range) = range else {
            self.remove(slot_idx);
            return;
        };
        if slot_idx >= self.index.len() {
            self.index.resize(slot_idx + 1, u32::MAX);
        }
        let idx = self.index[slot_idx];
        if idx == u32::MAX {
            self.index[slot_idx] = self.dense.len() as u32;
            self.dense.push((slot, range));
        } else {
            self.dense[idx as usize].1 = range;
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut slot = part as usize;
        let step = parts as usize;
        while slot < self.index.len() {
            self.remove(slot);
            slot += step;
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&idx| idx == u32::MAX)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, last_spans } = &mut *kept;
    let changed = host.buffer_changes();
    let round = heap_round();
    let all = *passes == 0 || (round > 0 && *passes % round == 0 && !heap_spread());
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if round > 0 && heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % round) as u32, round as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of(part, parts);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A cleared/non-buffer slot needs neither `made` lock nor `VIEWS` read,
        // and a draw's table slot is made by the draw itself.
        if !host.has_buffer(index) || host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        let _ = found[n].set(looked);
    });
    if alive
        && let Some(why) = crate::descriptor::host::device_removed()
        && !GONE.swap(true, Ordering::Relaxed)
    {
        let last: Vec<String> = slots
            .iter()
            .take(16)
            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
            .map(|s| s.chars().take(200).collect())
            .collect();
        tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
        crate::host::log_removal_context();
    }
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
        std::collections::HashMap::with_capacity_and_hasher(*last_spans, Default::default());
    let mut views = 0u32;
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
        span.1 = span.1.min(*from);
        span.2 = span.2.max(*to);
    }
    let copies = spans.len();
    *last_spans = copies;
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    if every > 1 {
        let mut next_unwatched = std::collections::HashMap::with_capacity(unwatched.len());
        for (_, (shadow, from, to)) in spans {
            if shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= from && to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, from, to));
            }
            let end = to.min(from + shadow.left(from));
            found.push((shadow, from, end));
        }
        *unwatched = next_unwatched;
    } else {
        if !unwatched.is_empty() {
            unwatched.clear();
        }
        for (_, (shadow, from, to)) in spans {
            let end = to.min(from + shadow.left(from));
            found.push((shadow, from, end));
        }
    }
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, next_pipeline: This) {
        self.flush_slab();
        let State {
            cache_gen,
            direct_srv,
            srv_readable,
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            depth_state,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            host_targets,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            window,
            batch,
            #[cfg(feature = "diagnostics")]
            user,
            ambient_tables,
            host_pipeline,
            host_roots,
            given,
            host_heaps,
            host_heaps_set,
            view_bank,
            fresh_tables,
            dynamic,
            slab: _,
            root_srv_slots,
            root_uav_slots,
            tables_gone,
            recording,
            entry_memo,
            view_memo,
            copy_batch,
            last_bind,
            quiet,
        } = self;
        for (heap, id, first, n) in dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        *quiet = false;
        *pipeline = next_pipeline as usize;
        *heaps = [0; 2];
        graphics.clear();
        compute.clear();
        *vertex = Default::default();
        *index = Default::default();
        targets.clear();
        *depth = 0;
        *depth_state = 0;
        *topology = 0;
        *topology_set = false;
        target_handles.clear();
        *depth_handle = 0;
        *targets_set = false;
        *host_targets = None;
        viewports.clear();
        scissors.clear();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *window = None;
        *batch = None;
        #[cfg(feature = "diagnostics")]
        user.clear();
        ambient_tables.clear();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        given[0].clear();
        given[1].clear();
        *host_heaps = [0; 2];
        *host_heaps_set = false;
        *view_bank = None;
        fresh_tables.clear();
        if fresh_tables.capacity() > 1 << 14 {
            fresh_tables.shrink_to(1 << 12);
        }
        root_srv_slots.clear();
        if root_srv_slots.capacity() > 1 << 12 {
            root_srv_slots.shrink_to(1 << 10);
        }
        root_uav_slots.clear();
        if root_uav_slots.capacity() > 1 << 12 {
            root_uav_slots.shrink_to(1 << 10);
        }
        *tables_gone = false;
        *recording = 0;
        entry_memo.clear();
        if entry_memo.capacity() > 1 << 15 {
            entry_memo.shrink_to(1 << 13);
        }
        view_memo.clear();
        if view_memo.capacity() > 1 << 13 {
            view_memo.shrink_to(1 << 11);
        }
        copy_batch.keep.clear();
        copy_batch.dst.clear();
        copy_batch.src.clear();
        copy_batch.now = false;
        *last_bind = None;
        *cache_gen = cache_gen.wrapping_add(1);
        if *cache_gen == 0 {
            *cache_gen = 1;
            if let Some(buf) = direct_srv.as_deref_mut() {
                buf.fill(DirectSrvEntry::default());
            }
            if let Some(buf) = srv_readable.as_deref_mut() {
                buf.fill(SrvReadableEntry::default());
            }
        }
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .raw()
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.given[0].clear();
        self.given[1].clear();
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
        self.last_bind = None;
        self.quiet = false;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let dsv_key = dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key()));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_cache = *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"));

        const MAX_RTV: usize = 8;
        if handles.len() <= MAX_RTV {
            let mut textures: [Option<&ID3D12Resource>; MAX_RTV] = [None; MAX_RTV];
            let mut descs: [Option<D3D12_RENDER_TARGET_VIEW_DESC>; MAX_RTV] = [None; MAX_RTV];
            let mut keys: [TargetKey; MAX_RTV] = [(0, (0, [0; 7])); MAX_RTV];
            let mut count = 0usize;
            for &h in handles {
                let Some(record) = crate::descriptor::rtv_record(h) else {
                    once!(
                        handle = format_args!("{h:#x}"),
                        "render target without a recorded view"
                    );
                    continue;
                };
                let Some(texture) = crate::resource::host_resource(record.resource) else {
                    let null = record
                        .desc()
                        .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                    if let Some(desc) = null {
                        descs[count] = Some(desc);
                        keys[count] = (0, record.key());
                        count += 1;
                    }
                    continue;
                };
                self.targets.push(record.resource as usize);
                #[cfg(feature = "diagnostics")]
                crate::capture::note_target(record.resource);
                let raw = texture.as_raw() as usize;
                textures[count] = Some(texture);
                descs[count] = record.desc();
                keys[count] = (raw, record.key());
                count += 1;
            }
            if use_cache
                && self
                    .host_targets
                    .as_ref()
                    .is_some_and(|(cached, cached_dsv)| cached.as_slice() == &keys[..count] && *cached_dsv == dsv_key)
            {
                return;
            }
            let cached = self.host_targets.get_or_insert_default();
            cached.0.clear();
            cached.0.extend_from_slice(&keys[..count]);
            cached.1 = dsv_key;
            let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_RTV];
            for i in 0..count {
                rtvs[i] = host.rtv(textures[i], descs[i].as_ref());
            }
            let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.raw().OMSetRenderTargets(
                    count as u32,
                    (count > 0).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
            return;
        }

        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let raw = texture.as_raw() as usize;
            views.push((Some(texture), record.desc()));
            keys.push((raw, record.key()));
        }
        let now = (keys, dsv_key);
        if use_cache && self.host_targets.as_ref() == Some(&now) {
            return;
        }
        self.host_targets = Some(now);
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.raw().OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.given = [Vec::new(), Vec::new()];
        self.last_bind = None;
        self.quiet = false;
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.recording = 0;
        self.entry_memo.clear();
        self.view_memo.clear();
        self.bump_cache_gen();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some((heap, _)) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        // The console grid of a packed program: the dispatch sets it (`pack_of`).
        if is_pack_word(kind) {
            return 0;
        }
        if kind == victory_shader::emit::USER_BVH_EMPTY {
            let empty = !crate::pipeline::builder_runs();
            if empty {
                PROBE_EMPTY.fetch_add(1, Ordering::Relaxed);
            }
            return u32::from(empty);
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle` and `handle`'s descriptor index in it.
    fn heap_of(&self, handle: u64) -> Option<(&'static crate::descriptor::Heap, u32)> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find_map(|heap| heap.index(handle).map(|index| (heap, index)))
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        let _active_pipe = crate::telemetry::ActiveGuard::new(self.pipeline);
        #[cfg(feature = "diagnostics")]
        if crate::resource::e5_meter() {
            for (i, &t) in self.targets.iter().enumerate() {
                if crate::resource::e5_stand_in(t as This) {
                    crate::resource::e5_draw(&crate::pipeline::label(self.pipeline as This), i);
                }
            }
        }
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        // Depth plane twin written earlier in this list: refresh into depth
        // target before binding (`HostList::plane_before_use`,
        // provenance: Corgansm/victory-corgi 8b6671cc2, GPL-3.0).
        if self.depth != 0 {
            list.plane_before_use(self.depth as This);
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = list.list.raw();
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            if list.take_state_lost() {
                self.replay(list);
                if !self.bind_rest(list, p, false) {
                    return false;
                }
            }
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    /// (`VICTORY_BIND_FILTER`) Whether root parameter `param` holds `value`
    /// on the host list; noted as what it holds if not (the caller sets it).
    fn same_root(&mut self, compute: bool, param: u32, value: GivenRoot) -> bool {
        if !bind_filter() {
            if bind_same() == 2 {
                let roots = &mut self.given[usize::from(compute)];
                let p = param as usize;
                if roots.len() <= p {
                    roots.resize(p + 1, GivenRoot::None);
                }
                if roots[p] != value {
                    roots[p] = value;
                    ROOT_DIFFS.set(ROOT_DIFFS.get() + 1);
                }
            }
            return false;
        }
        let roots = &mut self.given[usize::from(compute)];
        let p = param as usize;
        if roots.len() <= p {
            roots.resize(p + 1, GivenRoot::None);
        }
        let same = roots[p] == value;
        if !same {
            roots[p] = value;
        }
        filtered(same);
        same
    }

    /// [`State::same_root`] for root constants given whole.
    fn same_words(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        if !bind_filter() {
            if bind_same() == 2 {
                let roots = &mut self.given[usize::from(compute)];
                let p = param as usize;
                if roots.len() <= p {
                    roots.resize(p + 1, GivenRoot::None);
                }
                if !matches!(&roots[p], GivenRoot::Words(w) if w.as_slice() == values) {
                    roots[p] = GivenRoot::Words(values.to_vec());
                    ROOT_DIFFS.set(ROOT_DIFFS.get() + 1);
                }
            }
            return false;
        }
        let roots = &mut self.given[usize::from(compute)];
        let p = param as usize;
        if roots.len() <= p {
            roots.resize(p + 1, GivenRoot::None);
        }
        let same = matches!(&roots[p], GivenRoot::Words(w) if w.as_slice() == values);
        if !same {
            match &mut roots[p] {
                GivenRoot::Words(w) => {
                    w.clear();
                    w.extend_from_slice(values);
                }
                r => *r = GivenRoot::Words(values.to_vec()),
            }
        }
        filtered(same);
        same
    }

    fn collect_compute_upcoming(
        &self,
        p: &HostPipeline,
        indirect_bufs: &[usize],
    ) -> crate::host::hazard::AccessSummary {
        use crate::host::hazard::AccessSummary;
        use victory_shader::emit::{
            SLOT_CODE_TABLE, SLOT_FAULTS, SLOT_MEMORY, SLOT_REMAP, SLOT_STRIDES,
            SLOT_TABLE_STRIDES, SLOT_WALK,
        };
        if crate::pipeline::is_builder(self.pipeline as This) {
            return AccessSummary::opaque();
        }
        let mut summary = AccessSummary::empty();
        for &raw in indirect_bufs {
            summary.reads.insert_buf(raw);
        }
        let roots = self.roots_ref(true);
        let record_view = |summary: &mut AccessSummary,
                           view: &View,
                           is_uav: bool,
                           written_buf_uav: bool,
                           image_stores: bool| {
            if let View::Constant(address, size) = view {
                if !summary.reads.opaque_buf
                    && let Some(shadow) = crate::shadow::find(*address, u64::from(*size).max(1))
                {
                    let raw = shadow.buffer.as_raw() as usize;
                    let off = address.saturating_sub(shadow.span().0);
                    let end = off.saturating_add(u64::from(*size).max(1));
                    summary.reads.insert_buf_range(raw, off, end);
                }
            } else if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(view) {
                let raw = shadow.buffer.as_raw() as usize;
                let off = addr.saturating_sub(shadow.span().0);
                let end = off.saturating_add(len.max(1));
                if !summary.reads.opaque_buf {
                    summary.reads.insert_buf_range(raw, off, end);
                }
                if written_buf_uav {
                    summary.writes.insert_buf_range(raw, off, end);
                }
                if let View::Unordered(_, counter, _) = view
                    && *counter != 0
                    && let Some((cptr, csize)) = crate::resource::buffer_bytes(*counter as This)
                    && let Some(cs) = crate::shadow::find(cptr as u64, csize.max(4))
                {
                    let craw = cs.buffer.as_raw() as usize;
                    let coff = (cptr as u64).saturating_sub(cs.span().0);
                    let cend = coff.saturating_add(csize.max(4));
                    if !summary.reads.opaque_buf {
                        summary.reads.insert_buf_range(craw, coff, cend);
                    }
                    if written_buf_uav {
                        summary.writes.insert_buf_range(craw, coff, cend);
                    }
                }
            } else if let View::Unordered(resource, _, _) = view {
                if let Some((raw, plane)) =
                    crate::resource::writable_texture_raws(*resource as This)
                {
                    summary.reads.insert_tex(raw);
                    if image_stores {
                        summary.writes.insert_tex(raw);
                    }
                    if plane != 0 {
                        summary.reads.insert_tex(plane);
                        if image_stores {
                            summary.writes.insert_tex(plane);
                        }
                    }
                }
            } else if let View::Shader(resource, _) = view {
                if !summary.reads.opaque_tex
                    && let Some((raw, plane)) =
                        crate::resource::writable_texture_raws(*resource as This)
                {
                    summary.reads.insert_tex(raw);
                    if plane != 0 {
                        summary.reads.insert_tex(plane);
                    }
                }
            } else if is_uav && matches!(view, View::Placed(..)) {
                summary.reads.opaque_tex = true;
                if image_stores {
                    summary.writes.opaque_tex = true;
                }
            } else if let View::Placed(false, res_words, desc_words) = view
                && res_words[0] != 1
                && !summary.reads.opaque_tex
            {
                let address = u64::from(desc_words[10]) | u64::from(desc_words[11]) << 32;
                if let Some((raw, plane)) = crate::resource::placed_target_raws(address) {
                    summary.reads.insert_tex(raw);
                    if plane != 0 {
                        summary.reads.insert_tex(plane);
                    }
                }
            }
        };
        for stage in &p.stages {
            let t = stage.translated();
            let dynamic_table_reads = t
                .host
                .table_reads
                .as_deref()
                .is_none_or(|rs| rs.iter().any(|&(_, k)| k == u32::MAX));
            let writes_opaque_buf = t.stores_by_address
                || t.host.root_uavs.contains(&SLOT_WALK)
                || (t.stores
                    && matches!(t.uav_writes, crate::pipeline::uav_writes::UavWritePlan::All))
                || (t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks))
                || (t.stores
                    && matches!(
                        &t.uav_writes,
                        crate::pipeline::uav_writes::UavWritePlan::Known(k)
                            if k.table_dynamic_slots != 0
                    ))
                || (t.stores
                    && (t.uses_heap_buffers
                        || !t.host.root_indexed_views.is_empty()
                        || dynamic_table_reads));
            let writes_opaque_tex = t.image_stores
                && (t.uses_heap_textures
                    || !t.host.root_indexed_views.is_empty()
                    || dynamic_table_reads);
            let reads_opaque_buf = t.uses_heap_buffers
                || !t.host.root_indexed_views.is_empty()
                || dynamic_table_reads
                || t.host
                    .root_srvs
                    .iter()
                    .any(|&s| s == SLOT_MEMORY || s == SLOT_STRIDES);
            let reads_opaque_tex = t.uses_heap_textures
                || !t.host.root_indexed_views.is_empty()
                || dynamic_table_reads;
            if reads_opaque_buf {
                summary.reads.opaque_buf = true;
            }
            if reads_opaque_tex {
                summary.reads.opaque_tex = true;
            }
            if writes_opaque_buf {
                summary.writes.opaque_buf = true;
            }
            if writes_opaque_tex {
                summary.writes.opaque_tex = true;
            }
            if summary.is_opaque() {
                return summary;
            }
            if !summary.reads.opaque_buf {
                for (views, is_srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                    for &(slot, _) in views {
                        if is_srv
                            && (slot == SLOT_TABLE_STRIDES
                                || slot == SLOT_REMAP
                                || slot == SLOT_CODE_TABLE)
                        {
                            continue;
                        }
                        if let Some(&Root::View(address)) = roots.get(usize::from(slot))
                            && let Some(shadow) = crate::shadow::find(address, 1)
                        {
                            // Unsized root CBV/SRV: spans from `address - shadow.span().0` to end of shadow.
                            let off = address.saturating_sub(shadow.span().0);
                            summary
                                .reads
                                .insert_buf_range(shadow.buffer.as_raw() as usize, off, u64::MAX);
                            if summary.is_opaque() {
                                return summary;
                            }
                        }
                    }
                }
            }
            for &(slot, _) in &stage.root_uavs {
                if slot == SLOT_FAULTS {
                    continue;
                }
                let (slot_writes, _) = t.uav_writes.root_uav_plan(t.stores, true, slot);
                if summary.reads.opaque_buf && (!slot_writes || summary.writes.opaque_buf) {
                    continue;
                }
                if let Some(&Root::View(address)) = roots.get(usize::from(slot))
                    && let Some(shadow) = crate::shadow::find(address, 1)
                {
                    // Unsized root UAV: spans from `address - shadow.span().0` to end of shadow.
                    let raw = shadow.buffer.as_raw() as usize;
                    let off = address.saturating_sub(shadow.span().0);
                    if !summary.reads.opaque_buf {
                        summary.reads.insert_buf_range(raw, off, u64::MAX);
                    }
                    if slot_writes {
                        summary.writes.insert_buf_range(raw, off, u64::MAX);
                    }
                    if summary.is_opaque() {
                        return summary;
                    }
                }
            }
            if summary.reads.is_fully_opaque()
                && ((!t.stores || summary.writes.opaque_buf)
                    && (!t.image_stores || summary.writes.opaque_tex))
            {
                continue;
            }
            for group in &t.tables.groups {
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    continue;
                };
                if table == 0 {
                    continue;
                };
                let Some(named) = &group.named else {
                    summary.reads.set_opaque();
                    if t.stores {
                        summary.writes.opaque_buf = true;
                    }
                    if t.image_stores {
                        summary.writes.opaque_tex = true;
                    }
                    if summary.is_opaque() {
                        return summary;
                    }
                    continue;
                };
                if group.entries.iter().any(|e| !e.table_offset_dwords.is_multiple_of(8)) {
                    summary.reads.set_opaque();
                    if t.stores {
                        summary.writes.opaque_buf = true;
                    }
                    if t.image_stores {
                        summary.writes.opaque_tex = true;
                    }
                    if summary.is_opaque() {
                        return summary;
                    }
                    continue;
                }
                for &k in named {
                    let entry = group.entry(k);
                    if summary.reads.is_fully_opaque()
                        && let Some(e) = entry
                        && (e.kind != ResourceType::Uav || (!e.statically_written && !t.image_stores))
                    {
                        continue;
                    }
                    let Some(handle) = table.checked_add(u64::from(k) * 32) else {
                        continue;
                    };
                    let Some((heap, _)) = self.heap_of(handle) else {
                        continue;
                    };
                    if heap.samplers() {
                        continue;
                    }
                    let view = match crate::descriptor::record_at(handle) {
                        Some(w) => crate::descriptor::view_words(w),
                        None => crate::descriptor::view(handle),
                    };
                    let Some(view) = view else {
                        continue;
                    };
                    let is_uav = entry.is_some_and(|e| e.kind == ResourceType::Uav)
                        || matches!(&view, View::Unordered(..) | View::Placed(true, ..));
                    if summary.reads.is_fully_opaque() && !is_uav {
                        continue;
                    }
                    let written_buf_uav = is_uav
                        && t.stores
                        && match entry {
                            Some(e) => e.statically_written,
                            None => group.is_descriptor_written(k),
                        };
                    record_view(&mut summary, &view, is_uav, written_buf_uav, t.image_stores);
                    if summary.is_opaque() {
                        return summary;
                    }
                }
            }
            if let Some(rs) = t.host.table_reads.as_deref() {
                for &(slot, k) in rs {
                    if k == u32::MAX || t.tables.groups.iter().any(|g| g.slot == slot) {
                        continue;
                    }
                    let Some(&Root::Table(table)) = roots.get(usize::from(slot)) else {
                        continue;
                    };
                    if table == 0 {
                        continue;
                    }
                    let Some(handle) = table.checked_add(u64::from(k) * 32) else {
                        continue;
                    };
                    let Some((heap, _)) = self.heap_of(handle) else {
                        continue;
                    };
                    if heap.samplers() {
                        continue;
                    }
                    let view = match crate::descriptor::record_at(handle) {
                        Some(w) => crate::descriptor::view_words(w),
                        None => crate::descriptor::view(handle),
                    };
                    let Some(view) = view else {
                        continue;
                    };
                    let is_uav = matches!(&view, View::Unordered(..) | View::Placed(true, ..));
                    let written_buf_uav = is_uav
                        && t.stores
                        && t.uav_writes.is_table_uav_written(slot, k.saturating_mul(8));
                    record_view(&mut summary, &view, is_uav, written_buf_uav, t.image_stores);
                    if summary.is_opaque() {
                        return summary;
                    }
                }
            }
        }
        summary
    }

    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_with_indirect(list, p, compute, &[], false)
    }

    fn bind_compute(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indirect_bufs: &[usize],
        fetch: bool,
    ) -> bool {
        self.bind_with_indirect(list, p, true, indirect_bufs, fetch)
    }

    fn bind_with_indirect(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        indirect_bufs: &[usize],
        fetch: bool,
    ) -> bool {
        if list.take_state_lost() {
            self.replay(list);
        }
        let defer_sync_after_bind = crate::host::hazard::p8_tex_uav_elide()
            && crate::host::hazard::p8_tex_targeted();
        if !defer_sync_after_bind {
            if compute {
                if crate::host::hazard::defer_dispatch_barriers_active()
                    && crate::host::narrow::kept()
                    && list.list.needs_upcoming(fetch)
                {
                    let summary = self.collect_compute_upcoming(p, indirect_bufs);
                    list.list.set_upcoming(summary);
                }
                if fetch {
                    list.list.before_dispatch_indirect();
                } else {
                    list.list.before_dispatch();
                }
            } else {
                list.list.before_draw(false, pipeline_writes_uav(p));
            }
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`), primed before `early_textures` so
        // the pass reads it with the draw it belongs to.
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // (Fox T, `VICTORY_BIND_SAME`) The same bind as the last one, with
        // nothing changed in the list since: nothing to record.
        let key = if bind_same() != 0 { self.bind_key(list, p, compute) } else { None };
        let done = if let Some(k) = key {
            same_count(0);
            if let Some((last, tested)) = self.last_bind
                && last == k
            {
                same_count(1);
                if bind_same() == 1 {
                    TESTED_DEPTH.set(tested);
                    STORES.set(true);
                    list.twins_written();
                    true
                } else {
                    let (copies, dynamic) = (
                        list.deferred_steps(),
                        (self.dynamic.len(), self.slab.map(|s| (s.3, s.5))),
                    );
                    ROOT_DIFFS.set(0);
                    let done = self.bind_rest(list, p, compute);
                    if list.epoch() != k.epoch {
                        same_count(2);
                    }
                    if list.deferred_steps() != copies {
                        same_count(3);
                    }
                    if (self.dynamic.len(), self.slab.map(|s| (s.3, s.5))) != dynamic {
                        same_count(4);
                    }
                    if ROOT_DIFFS.get() != 0 {
                        same_count(5);
                    }
                    self.remember_bind(list, p, compute, done);
                    done
                }
            } else {
                let done = self.bind_rest(list, p, compute);
                self.remember_bind(list, p, compute, done);
                done
            }
        } else {
            if bind_same() != 0 {
                same_count(0);
                same_count(6);
            }
            let done = self.bind_rest(list, p, compute);
            if bind_same() != 0 {
                self.remember_bind(list, p, compute, done);
            }
            done
        };
        if defer_sync_after_bind && done {
            // `bind_rest` just ran `ensure_state` transitions, retiring any pending
            // `UAV -> SRV/RTV/COPY` barriers already satisfied by a D3D12 transition.
            // Now emit any remaining conflicting targeted/global barriers right before
            // the action command executes.
            if compute {
                if crate::host::hazard::defer_dispatch_barriers_active()
                    && crate::host::narrow::kept()
                    && list.list.needs_upcoming(fetch)
                {
                    let summary = self.collect_compute_upcoming(p, indirect_bufs);
                    list.list.set_upcoming(summary);
                }
                if fetch {
                    list.list.before_dispatch_indirect();
                } else {
                    list.list.before_dispatch();
                }
            } else {
                list.list.before_draw(false, pipeline_writes_uav(p));
            }
        }
        done
    }

    /// (Fox T, `VICTORY_BIND_SAME`) Cache last bind's key and `TESTED_DEPTH`.
    fn remember_bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool, done: bool) {
        self.last_bind = if done {
            self.bind_key(list, p, compute).map(|k| (k, TESTED_DEPTH.get()))
        } else {
            None
        };
    }

    /// (Fox T, `VICTORY_BIND_SAME`) Build cache key for `bind` if this draw is cacheable.
    fn bind_key(&self, list: &HostList, p: &HostPipeline, compute: bool) -> Option<BindKey> {
        use victory_shader::emit::{SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES, USER_BVH_EMPTY, USER_VIEW_BIAS};
        if crate::pipeline::is_builder(self.pipeline as This) {
            return None;
        }
        let pso = match &p.amplified {
            Some(a) if AMPLIFIED.get() => &a.pso,
            _ => &p.pso,
        };
        if self.host_pipeline != pso.as_raw() as usize
            || self.host_roots[usize::from(compute)] != p.root.as_raw() as usize
            || !self.host_heaps_set
            || self.host_heaps != self.heaps
        {
            return None;
        }
        let mut descriptors = 0xcbf2_9ce4_8422_2325u64;
        for stage in &p.stages {
            let t = stage.translated();
            let h = &t.host;
            if h.root_srvs.iter().any(|&s| s == SLOT_MEMORY || s == SLOT_STRIDES || s == SLOT_TABLE_STRIDES)
                || h.root_uavs.contains(&victory_shader::emit::SLOT_WALK)
                || !h.root_indexed_views.is_empty()
                || h.user_data.iter().any(|u| matches!(u.root, RootType::Other(k) if k == USER_BVH_EMPTY || k == USER_VIEW_BIAS))
                || stage.shader.ambient.is_some()
                || (t.stores && crate::picked::on())
            {
                return None;
            }
            for group in &t.tables.groups {
                if !group.indexed.is_empty() {
                    return None;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
                    mix(&mut descriptors, 0);
                    continue;
                };
                if table == 0 {
                    return None;
                }
                mix(&mut descriptors, table);
                if table_named_only() == 1
                    && let Some(named) = &group.named
                {
                    for &k in named {
                        let at = table + u64::from(k) * 32;
                        // SAFETY: `table` is live and `k` is within the descriptor table read by `tables`.
                        let words = unsafe { (at as *const [u64; 4]).read_unaligned() };
                        words.iter().for_each(|&w| mix(&mut descriptors, w));
                    }
                } else {
                    for k in 0..=u64::from(group.max_dword / 8) {
                        let at = table + k * 32;
                        // SAFETY: `table` is live descriptor memory up to `group.max_dword`.
                        let words = unsafe { (at as *const [u64; 4]).read_unaligned() };
                        words.iter().for_each(|&w| mix(&mut descriptors, w));
                    }
                }
            }
        }
        let mut roots = 0xcbf2_9ce4_8422_2325u64;
        for r in self.roots_ref(compute) {
            match r {
                Root::None => mix(&mut roots, 1),
                Root::Table(a) => {
                    mix(&mut roots, 2);
                    mix(&mut roots, *a);
                }
                Root::Constants(v) => {
                    mix(&mut roots, 3);
                    mix(&mut roots, v.len() as u64);
                    v.iter().for_each(|&w| mix(&mut roots, u64::from(w)));
                }
                Root::View(a) => {
                    mix(&mut roots, 4);
                    mix(&mut roots, *a);
                }
            }
        }
        Some(BindKey {
            epoch: list.epoch(),
            pso: pso.as_raw() as usize,
            compute,
            uav_write_mask: uav_write_mask(),
            heaps: self.heaps,
            view_bank: self.view_bank,
            depth: self.depth,
            depth_state: self.depth_state,
            roots,
            descriptors,
        })
    }

    fn bind_rest(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = list.list.raw();
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            let mut chosen_bank = self.view_bank;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        let bank = match chosen_bank {
                            Some((prev_h, b)) if prev_h == h => b,
                            _ => host_heap.pick_bank(),
                        };
                        chosen_bank = Some((h, bank));
                        view_heap = Some(host_heap.heap_for(bank).clone());
                    }
                }
            }
            self.view_bank = chosen_bank;
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut count = 0usize;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[count] = Some(h);
                count += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[count] = Some(h);
                count += 1;
            }
            if count > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..count]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
            self.given = [Vec::new(), Vec::new()];
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // (`VICTORY_BIND_FILTER`) The host list's root arguments of this kind are gone.
            self.given[usize::from(compute)].clear();
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        // A mesh draw through the twin with an amplification stage
        // (`State::amplified`) sets that twin; the two share the root
        // signature, so the bindings below serve either.
        let pso = match &p.amplified {
            Some(a) if AMPLIFIED.get() => &a.pso,
            _ => &p.pso,
        };
        if self.host_pipeline != pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(pso) };
            self.host_pipeline = pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, pso, &p.root);
        }
        // Stages reading different lengths of the same native table share
        // its largest snapshot. Resource readiness remains stage-specific.
        clear_draw_wrote_textures();
        let extents = if p.stages.len() > 1 {
            self.table_extents(p.stages.iter().map(|stage| &stage.translated().tables), compute)
        } else {
            Few::default()
        };
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables_with_extents(list, &t.tables, compute, &extents);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                if !self.same_words(compute, param, values) {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            if !self.same_root(compute, param, GivenRoot::View(1, m.directory)) {
                                // SAFETY: an open list; the directory lives as
                                // long as the process and the list holds it.
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, m.directory);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, m.directory);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        match self.heap_strides(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_CODE_TABLE {
                        // Ours: the program's constant table, made with the
                        // pipeline and kept for the process
                        // (provenance: DoubleGhosty/cool_fox 1178d2eaa, zeeboguy, GPL-3.0-or-later).
                        if !self.same_root(compute, param, GivenRoot::View(1, stage.code_table)) {
                            // SAFETY: an open list; the table is never freed.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, stage.code_table);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, stage.code_table);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_REMAP {
                        // Ours (`VICTORY_SLOT_REMAP=1`): virtual-to-physical
                        // descriptor index table for the active view heap.
                        let gpu = self.heap_remap(list).or_else(|| {
                            let h = crate::host::host()?;
                            let (gpu, buf) = h.fallback_remap_gpu()?;
                            if list.first_use(gpu as usize | 4) {
                                list.keep(buf);
                            }
                            Some(gpu)
                        });
                        match gpu {
                            // SAFETY: an open list; the table buffer is kept by `list` or `Host`.
                            Some(gpu) => {
                                if !self.same_root(compute, param, GivenRoot::View(1, gpu)) {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("SLOT_REMAP shader without remap table"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view_memo(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    if self.same_root(compute, param, GivenRoot::View(u8::from(srv), gpu)) {
                        continue;
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            let root_mask_on = uav_write_mask() && write_skip();
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                let (slot_writes, write_max) =
                    t.uav_writes.root_uav_plan(writes, root_mask_on, slot);
                if !self.root_uav(
                    list,
                    address,
                    param,
                    compute,
                    slot_writes,
                    write_max,
                    writes && !slot_writes,
                ) {
                    return false;
                }
            }
        }
        // Depth plane read by this draw/dispatch was drawn from its twin
        // during descriptor binding (`HostList::twin_use`): restore state
        // (provenance: Corgansm/victory-corgi 8b6671cc2, GPL-3.0).
        if list.take_state_lost() {
            self.replay(list);
            return self.bind_rest(list, p, compute);
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three), except when
    /// `write_max` narrows `shader_writes` via `VICTORY_UAV_WRITE_MASK`.
    #[allow(clippy::too_many_arguments)]
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
        write_max: Option<u32>,
        skipped_by_mask: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find_writable(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                let write_len = match write_max {
                    Some(max_end) => {
                        let bounded = len.min(u64::from(max_end));
                        ROOT_BOUNDED.fetch_add(1, Ordering::Relaxed);
                        ROOT_BYTES_SAVED.fetch_add(len.saturating_sub(bounded), Ordering::Relaxed);
                        bounded
                    }
                    None => len,
                };
                if write_len > 0 {
                    s.shader_writes(list, a, write_len, pipeline);
                }
            } else if skipped_by_mask {
                ROOT_SKIPPED.fetch_add(1, Ordering::Relaxed);
                ROOT_BYTES_SAVED.fetch_add(len, Ordering::Relaxed);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.raw().SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.raw().SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let bank = self.view_bank_for(key.0);
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, heap.id, bank, host, 1) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle_in(bank, index);
        if self.same_root(compute, param, GivenRoot::Table(handle.ptr)) {
            return true;
        }
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.raw().SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.raw().SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let bank = self.view_bank_for(key.0);
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, heap.id, bank, host, 1) else {
                    return false;
                };
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle_in(bank, index);
        if self.same_root(compute, param, GivenRoot::Table(handle.ptr)) {
            return true;
        }
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.raw().SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.raw().SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    fn view_bank_for(&self, heap: usize) -> usize {
        self.view_bank.filter(|&(h, _)| h == heap).map_or(0, |(_, b)| b)
    }

    fn heap_remap(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let (gpu, buffer) = host.remap_gpu()?;
        if list.first_use(gpu as usize | 4) {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        LAST_WORLD_HEAP_TEX_FRAME.store(frame, Ordering::Relaxed);
        if !crate::heap_worker::kick(heap) {
            let _ = Self::heap_textures(TextureTarget::List(list), heap, host, None);
        }
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`VICTORY_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`VICTORY_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain()
            + crate::host::host().map_or(0, crate::heap_worker::drain_for_bake);
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let texture = crate::resource::host_resource(resource);
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        // (C3, `VICTORY_BAKE_DELTA=1`) A texture whose host copy holds
                        // what its memory holds now (`unchanged`) is not re-uploaded
                        // once submitted work has been settled.
                        let held_already = sync.is_some()
                            && title_fills
                            && crate::texture::bake_delta_on()
                            && !crate::texture::ahead::there(resource)
                            && crate::texture::unchanged(resource, first);
                        if held_already {
                            if !settled {
                                settled = true;
                                crate::host::settle_for_fence();
                            }
                            crate::texture::BAKE_SKIPPED[2].fetch_add(1, Ordering::Relaxed);
                        }
                        if title_fills
                            && !held_already
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.known_bake {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `VICTORY_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let is_bake = bake_ms > 0 && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let last_world = LAST_WORLD_HEAP_TEX_FRAME.load(Ordering::Relaxed);
        let world_pass_active = last_world != u64::MAX && frame <= last_world.saturating_add(2);
        if !is_bake && !(first && early_ms > 0 && !world_pass_active) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let _pass = crate::heap_worker::on().then(crate::heap_worker::urgent);
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                crate::texture::BAKING.set(exact);
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (VICTORY_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = Self::heap_textures(
                        TextureTarget::List(bake_list),
                        heap,
                        host,
                        Some(&mut sync),
                    );
                    PASS_BUDGET.set(None);
                }
                crate::texture::BAKING.set(false);
                if bake_list.has_recorded_work() {
                    bake_list.close();
                    gpu.execute_sync_internal(bake_list);
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                for (index, handle, key) in sync.publish {
                    let _ = host.publish_uploaded_slot(index, handle, key);
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = Self::heap_textures(TextureTarget::List(list), heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        if crate::heap_worker::kick(heap) {
            return;
        }
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = Self::heap_textures(TextureTarget::List(list), heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) => crate::resource::hold(object as This)
                    .filter(|_| crate::resource::title_fills(object as This))
                    .and_then(|_held| crate::resource::copy_state(object as This)),
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    pub(crate) fn heap_textures(
        mut into: TextureTarget<'_>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        let park = crate::pool::park_on();
        if park {
            crate::pool::park_card_room(room, memory);
        }
        let mut park_bytes = 0u64;
        const PARK_PER_PASS: u64 = 512 << 20;
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room && !park {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again (or L0 texture parking active): slots held back while the
        // card was full are due now (`full_card_pass`).
        if room || park {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        let baking = crate::texture::BAKING.get();
        if baking {
            host.texture_slots_bake_written(frame);
        }
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let (mut due, census) = host.texture_slots_due_meta(frame, if baking { 1 << 16 } else { 4096 });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|s| s.index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due_meta(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|s| !known.contains(&s.index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        let worker = matches!(into, TextureTarget::Ahead(_));
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let took = if worker { took.max(100) } else { took };
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let default_ms = if frame > 180 { 24 } else { 120 };
        let span = std::time::Duration::from_millis(
            SPAN_MS
                .get_or_init(|| std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()))
                .unwrap_or(default_ms),
        );
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let pressured = crate::residency::texture_pressured();
        let catchup_active = catchup && on_time >= 1024 && room && !pressured;
        let (per_frame, span) = if catchup_active { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let frame_pass = !required && asked.is_none();
        let bytes_at_most = if !frame_pass {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                pressured,
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        // Cap cumulative per-frame texture pass time (`VICTORY_TEXSPK_PASS_MS`).
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|m| m[0]);
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                let cap = texspk_cap_ms(cap, vram_budget, room, pressured, catchup_active);
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };

        let began = std::time::Instant::now();
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        use crate::descriptor::host::TexSlotUpdate;
        struct FlushSlotUpdates<'a> {
            host: &'a crate::descriptor::host::HostHeap,
            updates: Vec<TexSlotUpdate>,
        }
        impl Drop for FlushSlotUpdates<'_> {
            fn drop(&mut self) {
                self.host.apply_texture_slot_updates(&self.updates);
            }
        }
        let mut flush = FlushSlotUpdates {
            host,
            updates: Vec::with_capacity(due.len().min(512)),
        };
        let mut served = true;
        for slot in due {
            let (index, write, checked, prev_mapped) = (slot.index, slot.write, slot.checked, slot.mapped);
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                break;
            }
            if worker && crate::heap_worker::make_way() {
                served = false;
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            if let Some((at, len, print, looks, uploaded)) = checked {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            flush.updates.push(TexSlotUpdate::Recheck {
                                index,
                                write,
                                due: frame + wait,
                                at: (at, len),
                                print,
                                looks: looks + 1,
                                uploaded,
                            });
                        }
                        // g6-vt2: looked at for good, every last interval
                        // (`VICTORY_HEAP_RECHECK_LONG=0`: done after the
                        // last look, as before). G6 fills parts of large
                        // textures (skin) long after their first upload;
                        // the host copy kept blocks of the old contents on
                        // faces and arms for the rest of the run.
                        None if recheck_long() => {
                            flush.updates.push(TexSlotUpdate::Recheck {
                                index,
                                write,
                                due: frame + RECHECK_FRAMES[RECHECK_FRAMES.len() - 1],
                                at: (at, len),
                                print,
                                looks,
                                uploaded,
                            });
                        }
                        None => flush.updates.push(TexSlotUpdate::Done { index, write, again: None }),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let raw_handle = heap.handle(index);
            let record = raw_handle.and_then(|handle| {
                host.prepare_texture_slot(index, handle)
                    .map(|(view, key)| (handle, view, key))
            });
            if record.is_none() {
                if let Some(handle) = raw_handle {
                    host.texture_slot_here(index);
                    let _ = host.mirror(index, handle, true);
                }
                flush.updates.push(TexSlotUpdate::Done { index, write, again: None });
                continue;
            }
            let _held = match &record {
                Some((handle, View::Shader(object, _), _)) if worker => {
                    let held = crate::resource::hold(*object as This);
                    if held.is_none() {
                        host.clear_dead_resource_slot(index, *handle, *object);
                        flush.updates.push(TexSlotUpdate::Done { index, write, again: None });
                        continue;
                    }
                    held
                }
                _ => None,
            };
            if let Some((_, View::Placed(false, resource, desc), _)) = &record {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    flush.updates.push(TexSlotUpdate::Later { index, write, frame, most });
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= prev_mapped {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        flush.updates.push(TexSlotUpdate::Later { index, write, frame, most });
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some((_, View::Shader(object, _), _)) = &record
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                flush.updates.push(TexSlotUpdate::Done { index, write, again: None });
                continue;
            }
            if !room {
                let has_its_texture = reupload_when_full()
                    && record
                        .as_ref()
                        .is_some_and(|&(handle, _, _)| host.texture_slot_made_from(index, handle));
                let park_pass_open = park && park_bytes < PARK_PER_PASS;
                let admitted = park_pass_open
                    && !has_its_texture
                    && match &record {
                        Some((_, View::Shader(object, _), _)) => {
                            crate::resource::park_admit(*object as This)
                        }
                        Some((_, View::Placed(false, resource_words, desc), _))
                            if resource_words[0] != 1 =>
                        {
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            crate::resource::park_admit_placed(address, resource_words)
                        }
                        _ => false,
                    };
                if admitted {
                    // Placed into an existing card hole if open, else parked in L0 (`pool::texture`).
                } else if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        flush.updates.push(TexSlotUpdate::Held { index, write, due: frame + most });
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                } else {
                    let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(500) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            "a texture already on the card is brought up to date although the card has no room for new ones"
                        );
                    }
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            let shows_other = !worker
                && !baking
                && !sync_bake
                && crate::resource::held_only()
                && record
                    .as_ref()
                    .is_some_and(|&(handle, _, _)| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let show_after_slot = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && record
                    .as_ref()
                    .is_some_and(|&(handle, _, _)| !host.texture_slot_made_from(index, handle));
            let late = !worker && show_after_slot;
            let (view, upload_key) = if worker || sync_bake || shows_other || late {
                match &record {
                    Some((_, view, key)) => (Some(view.clone()), Some(*key)),
                    None => (None, None),
                }
            } else {
                (
                    record
                        .as_ref()
                        .and_then(|&(handle, _, _)| host.mirror(index, handle, true)),
                    None,
                )
            };
            let at_once = || {
                if (late || (sync_bake && upload_key.is_some()))
                    && let Some(&(handle, _, _)) = record.as_ref()
                {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    if worker {
                        if let Some(handle) = raw_handle {
                            let _ = host.mirror(index, handle, true);
                        }
                    } else {
                        at_once();
                    }
                    flush.updates.push(TexSlotUpdate::Done { index, write, again: None });
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                if let TextureTarget::Ahead(batch) = &mut into {
                    if texture.is_some()
                        && let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key)
                        && !host.texture_slot_made_from(index, handle)
                    {
                        batch.publish(index, handle, key);
                    }
                } else {
                    at_once();
                }
                // a render target, a depth or unordered access texture: the host's own
                flush.updates.push(TexSlotUpdate::Done { index, write, again: None });
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let unchanged_span = (!tabled)
                .then(|| crate::texture::unchanged_span(resource, first))
                .flatten();
            if let Some(span_mem) = unchanged_span {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if let (Some(sync), Some(key), Some(&(handle, _, _))) =
                    (sync.as_deref_mut(), upload_key, record.as_ref())
                {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else if let TextureTarget::Ahead(batch) = &mut into {
                    if let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key)
                        && !host.texture_slot_made_from(index, handle)
                    {
                        batch.publish(index, handle, key);
                    }
                } else if let TextureTarget::List(list) = &into {
                    if shows_other && let Some(&(handle, _, _)) = record.as_ref() {
                        let _ = host.mirror(index, handle, true);
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key) {
                            host.texture_slot_show_after(list, index, handle, key);
                        }
                    } else {
                        at_once();
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { Some(span_mem) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        flush.updates.push(TexSlotUpdate::Recheck {
                            index,
                            write,
                            due: frame + again_in,
                            at: (at, len),
                            print,
                            looks: 0,
                            uploaded: frame,
                        });
                    }
                    None => flush.updates.push(TexSlotUpdate::Done { index, write, again }),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if show_after_slot && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key) {
                    host.texture_slot_show_ahead(job, index, handle, key);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            if let Some(view) = &view
                && ahead.is_none()
            {
                let list = match &mut into {
                    TextureTarget::List(list) => *list,
                    TextureTarget::Ahead(batch) => match batch.list() {
                        Some(list) => list,
                        None => return false,
                    },
                };
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if ahead.is_none()
                && let TextureTarget::Ahead(batch) = &mut into
                && let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key)
                && !host.texture_slot_made_from(index, handle)
            {
                batch.publish(index, handle, key);
            }
            if let (Some(sync), Some(key), Some(&(handle, _, _))) =
                (sync.as_deref_mut(), upload_key, record.as_ref())
            {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if let TextureTarget::List(list) = &into {
                if shows_other
                    && let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key)
                {
                    host.texture_slot_flip(list, index, handle, key);
                }
                if late
                    && let (Some(&(handle, _, _)), Some(key)) = (record.as_ref(), upload_key)
                {
                    host.texture_slot_show_after(list, index, handle, key);
                }
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && ahead.is_none()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
                && let Some(list) = match &into {
                    TextureTarget::List(list) => Some(*list),
                    TextureTarget::Ahead(batch) => batch.open_list(),
                }
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                flush.updates.push(TexSlotUpdate::Done { index, write, again });
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            if ahead.is_none()
                && let TextureTarget::Ahead(batch) = &mut into
            {
                batch.uploaded(bytes);
            }
            if !room && park {
                park_bytes = park_bytes.saturating_add(bytes);
            }
            since_asked += bytes;
            if (room || park) && since_asked >= 32 << 20 {
                since_asked = 0;
                let mem_now = crate::host::host().and_then(|h| h.video_memory());
                room = crate::resource::room(mem_now);
                if park {
                    crate::pool::park_card_room(room, mem_now);
                }
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    flush.updates.push(TexSlotUpdate::Recheck {
                        index,
                        write,
                        due: frame + again_in,
                        at: (at, len),
                        print,
                        looks: 0,
                        uploaded: frame,
                    });
                }
                None => flush.updates.push(TexSlotUpdate::Done { index, write, again }),
            }
        }
        drop(flush);
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        let _active_pipe = crate::telemetry::ActiveGuard::new(self.pipeline);
        // It may write the arguments a window holds clamped.
        self.window = None;
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::note_drop_policy();
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::note_drop_policy();
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            let summary = crate::pipeline::failure_summary(self.pipeline as This);
            once!(
                pipeline = %summary,
                groups = ?[x, y, z],
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::record_pipeline_drop(self.pipeline as This, "dispatch");
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if self.sky_miss_left_out(p) {
            crate::telemetry::note_drop_policy();
            return;
        }
        self.march(list, p);
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::note_drop_failed(self.pipeline as This, "dispatch_bind");
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if pack_broken(p) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // A program translated to run several console groups to a host group (`VICTORY_GROUP_PACK`):
        // the host runs the groups in fewer, told the console's grid.
        let [x, y, z] = match pack_of(p) {
            Some(pack) => {
                let (host, words) = victory_shader::emit::pack_grid([x, y, z], pack.k);
                for (word, value) in pack.words.into_iter().zip(words) {
                    // SAFETY: an open list; the root signature has the word.
                    unsafe { list.list.raw().SetComputeRoot32BitConstant(pack.param, value, word) };
                }
                if let Some(g) = self.given[1].get_mut(pack.param as usize) {
                    *g = GivenRoot::None;
                }
                host
            }
            None => [x, y, z],
        };
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.raw().SetComputeRoot32BitConstant(param, threads[0], word) };
                // (`VICTORY_BIND_FILTER`) Set outside the record.
                if let Some(g) = self.given[1].get_mut(param as usize) {
                    *g = GivenRoot::None;
                }
            }
        }
        // SAFETY: an open list with everything set.
        let timed = title_span(list, p);
        unsafe { list.list.raw().Dispatch(x, y, z) };
        crate::host::passtime::end(list.list.raw(), timed, 1);
        self.buffers_written();
        list.mark_uav_dirty();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        use crate::ambient::{Dispatched, Role, note_reflect};
        let reflect = p.stages.first().and_then(|s| s.shader.ambient) == Some(Role::Reflect);
        if reflect && (x == 0 || y == 0 || z == 0) {
            if crate::ambient::holds() {
                note_reflect(Dispatched::Empty);
            }
        } else if self.after_dispatch(list, p, None) == Some(Role::Reflect) {
            note_reflect(Dispatched::Direct);
        }
    }

    fn miss_layer(&self, p: &HostPipeline) -> Option<u32> {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants(c)) => c.first().copied(),
                _ => None,
            })
    }

    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        let role = p.stages.first().and_then(|s| s.shader.ambient);
        crate::ambient::sky_miss_left_out(role, self.miss_layer(p))
    }

    fn after_dispatch(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indirect: Option<crate::ambient::IndirectHold<'_>>,
    ) -> Option<crate::ambient::Role> {
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role, indirect)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.given[1].clear();
            self.last_bind = None;
            return Some(role);
        }
        None
    }

    /// Before a dispatch of `p` that reads the in-scatter marched along rays
    /// (`crate::ambient::MARCH`), with `VICTORY_AMBIENT_MARCH` on: that image
    /// held to the light of the room. Every such dispatch, not once a frame:
    /// the clamp changes nothing the second time, and a frame may gather
    /// twice. The list then has our heap, root signature and pipeline, so
    /// `bind` sets the title's again.
    fn march(&mut self, list: &HostList, p: &HostPipeline) {
        use crate::ambient::{MARCH, Role};
        let Some(s) = p.stages.first().filter(|s| s.shader.ambient == Some(Role::March)) else {
            return;
        };
        if crate::ambient::march() == 0.0 || !crate::ambient::on() {
            return;
        }
        let mut any = false;
        for (slot, offset) in MARCH {
            let reads = s.translated().used.iter().any(|u| {
                u.kind == ResourceType::Srv && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            });
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                continue;
            };
            if reads
                && let Some(View::Shader(r, _)) = crate::descriptor::view(table + u64::from(offset) * 4)
                && r != 0
            {
                any |= crate::ambient::clear_march(list, r as This);
            }
        }
        if any {
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.given = [Vec::new(), Vec::new()];
            self.last_bind = None;
            self.host_heaps_set = false;
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(
        &self,
        list: &HostList,
        p: &HostPipeline,
        role: crate::ambient::Role,
        indirect: Option<crate::ambient::IndirectHold<'_>>,
    ) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, REFLECTIONS, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let bank = self.view_bank.map_or(0, |(_, b)| b);
            Some((desc, heap.gpu_handle_in(bank, (start + offset * 4) / 32)))
        };
        let image = match role {
            Role::Resolve => entry(ResourceType::Uav, LIGHT),
            Role::Radiance => entry(ResourceType::Uav, RADIANCE),
            Role::Air => entry(ResourceType::Uav, AIR),
            Role::Reflect => REFLECTIONS.iter().find_map(|&at| {
                entry(ResourceType::Uav, at).filter(|(d, _)| {
                    d.Format.0 == 42 && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                })
            }),
            Role::March | Role::Miss => return false,
        };
        let Some((of, image)) = image else {
            once!(?role, "no stand-in for the indirect light: missing image UAV");
            return false;
        };
        let depth = if role == Role::Resolve {
            let Some((seen, depth)) = entry(ResourceType::Srv, DEPTH) else {
                once!(?role, "no stand-in for the indirect light: missing depth SRV");
                return false;
            };
            if seen.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || seen.SampleDesc.Count != 1
                || (seen.Width, seen.Height) != (of.Width, of.Height)
            {
                once!(?role, "no stand-in for the indirect light: depth dimensions differ");
                return false;
            }
            Some(depth)
        } else {
            None
        };
        let format = match role {
            Role::Resolve | Role::Reflect => 42,
            Role::Radiance | Role::Air | Role::March | Role::Miss => 26,
        };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(
            list,
            role,
            &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
            },
            indirect,
        )
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// A mesh draw through the pipeline's twin with an amplification stage
    /// (`crate::pipeline::host::Amplified`): the title's record at `record`
    /// (a host copy and its offset), bounded and charged to the list's
    /// budget by the stage, or `direct` groups. False if it cannot run so
    /// (no twin, an unaligned record, no budget): the caller goes the
    /// plain way
    /// (provenance: Biskwit/VIctory-reloaded 9e9415830, Biskwit, GPL-3.0-or-later).
    fn amplified(
        &mut self,
        list: &HostList,
        record: Option<(&ID3D12Resource, u64)>,
        direct: u32,
    ) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let Some(a) = &p.amplified else {
            return false;
        };
        if record.is_some_and(|(_, offset)| !offset.is_multiple_of(4)) {
            return false;
        }
        let Some(budget) = list.budget() else {
            return false;
        };
        if let Some((buffer, _)) = record
            && !crate::host::narrow::kept()
            && list.is_uav_dirty()
            && (crate::list::barrier_test() & 2 == 0)
        {
            if crate::list::native_barriers() {
                // SAFETY: live argument buffer; NVAPI read-only `UPLOAD` windows cannot be UAV-written.
                let can_uav = unsafe { buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
                if can_uav {
                    let b = [crate::host::uav_barrier_for(buffer)];
                    crate::list::count_barrier_targeted(1);
                    // SAFETY: open command list and live argument buffer.
                    unsafe { list.list.barriers(&b) };
                } else {
                    crate::list::count_barrier_elided(1);
                }
            } else {
                let null = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                };
                // SAFETY: open command list.
                unsafe { list.list.barriers(&[null]) };
                list.clear_uav_dirty();
            }
        }
        struct ResetAmplified;
        impl Drop for ResetAmplified {
            fn drop(&mut self) {
                AMPLIFIED.set(false);
            }
        }
        AMPLIFIED.set(true);
        let guard = ResetAmplified;
        let prepared = self.prepare_for(list, false, true);
        drop(guard);
        if !prepared {
            return false;
        }
        if record.is_some() {
            list.list.before_draw(true, pipeline_writes_uav(p));
        }
        let Some(l6) = list.list.list6() else {
            return false;
        };
        // SAFETY: a live buffer (`args.refresh` or `budget_resource` holds it on `list`).
        let at = record.map_or(budget, |(buffer, offset)| unsafe {
            buffer.GetGPUVirtualAddress() + offset
        });
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("mesh {direct} amplified"), false));
        #[cfg(feature = "diagnostics")]
        {
            let (kind, count) = if record.is_some() {
                (10, 1)
            } else {
                (crate::host::indirects::DIRECT, direct)
            };
            list.ran_indirect(a.pso.as_raw() as usize, &p.name, kind, count, &self.user);
        }
        self.mesh_scissor(list, true);
        let timed = draw_span(list, Some(p));
        let l = list.list.raw();
        // SAFETY: an open list with graphics root signature and amplified mesh PSO
        // set; `a.record`, `a.budget`, and `a.direct` belong to the shared root
        // signature (`AMPLIFY_SPACE`); `args` and `budget` are kept alive by `list`.
        unsafe {
            l.SetGraphicsRootShaderResourceView(a.record, at);
            l.SetGraphicsRootUnorderedAccessView(a.budget, budget);
            l.SetGraphicsRoot32BitConstant(a.direct, direct, 0);
            l6.DispatchMesh(1, 1, 1);
        }
        crate::host::passtime::end(l, timed, 1);
        self.mesh_scissor(list, false);
        self.drew(list, Some(p));
        DRAWN.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        // (0 groups go the plain way: to the stage, 0 means a record.)
        if x != 0
            && crate::pipeline::host::amplify_takes().0
            && mesh_test() != 1
            && mesh_kept(self.pipeline)
        {
            if x > 65_535 {
                once!(x, "a mesh dispatch of more groups than the host takes: cut");
            }
            if self.amplified(list, None, x) {
                return;
            }
        }
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.list6() {
                Some(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    let p_opt = crate::pipeline::host_pipeline(self.pipeline as This);
                    let timed = draw_span(list, p_opt);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    crate::host::passtime::end(list.list.raw(), timed, 1);
                    self.drew(list, p_opt);
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                None => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::record_pipeline_drop(self.pipeline as This, "mesh");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn entry_begin(
        &mut self,
        list: &HostList,
        handle: u64,
        kind: ResourceType,
        written: bool,
        write_max: Option<u32>,
    ) -> EntryMemo {
        if table_memo() == 0 {
            return EntryMemo::Off;
        }
        // SAFETY: a descriptor slot in title memory, as `tables` reads it.
        let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
        let tested = TESTED_DEPTH.get();
        let key = (handle, bytes, kind, written, write_max, tested.0);
        let epoch = list.write_epoch();
        memo_count(0);
        let (hit, depth_hit) = match self.entry_memo.get(&key) {
            None => {
                memo_count(9);
                (false, false)
            }
            Some(&(e, _, _)) if e != epoch => {
                memo_count(10);
                (false, false)
            }
            Some(&(_, depth, seen)) if copy_stands(seen, handle) => (true, depth),
            Some(_) => {
                memo_count(11);
                (false, false)
            }
        };
        if hit {
            memo_count(1);
            if table_memo() == 1 {
                if depth_hit {
                    TESTED_DEPTH.set((tested.0, true));
                }
                return EntryMemo::Skip;
            }
        }
        TESTED_DEPTH.set((tested.0, false));
        EntryMemo::Do { key, hit, epoch, depth_before: tested, depth_hit }
    }

    fn entry_end(&mut self, list: &HostList, memo: EntryMemo, view: Option<&crate::descriptor::View>) {
        let EntryMemo::Do { key, hit, epoch, depth_before, depth_hit } = memo else {
            return;
        };
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
        let now_epoch = list.write_epoch();
        if hit {
            if now_epoch != epoch {
                memo_count(2);
            }
            if depth != depth_hit {
                memo_count(4);
            }
        }
        if self.entry_memo.len() >= 1 << 16 {
            self.entry_memo.clear();
        }
        match view.and_then(memo_copy) {
            Some(seen) => {
                self.entry_memo.insert(key, (now_epoch, depth, seen));
            }
            None => {
                memo_count(12);
                self.entry_memo.remove(&key);
            }
        }
    }

    fn root_view_memo(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        if table_memo() == 0 {
            return root_view(list, address, srv);
        }
        let key = (address, u8::from(srv));
        let epoch = list.write_epoch();
        memo_count(5);
        let known = self.view_memo.get(&key).copied().filter(|&(e, _)| e == epoch);
        if let Some((_, gpu)) = known {
            memo_count(6);
            if table_memo() == 1 {
                return gpu;
            }
        }
        let gpu = root_view(list, address, srv);
        let now_epoch = list.write_epoch();
        if let Some((_, was)) = known {
            if now_epoch != epoch {
                memo_count(7);
            }
            if was != gpu {
                memo_count(8);
            }
        }
        if self.view_memo.len() >= 1 << 14 {
            self.view_memo.clear();
        }
        self.view_memo.insert(key, (now_epoch, gpu));
        gpu
    }

    #[inline]
    fn ensure_cache_gen(&mut self) -> u32 {
        if self.cache_gen == 0 {
            self.cache_gen = 1;
        }
        self.cache_gen
    }

    #[inline]
    fn srv_readable_hit(&self, words: [u32; 3], tested_depth: usize, w_epoch: u64, ro_epoch: u64) -> Option<bool> {
        if words[0] != crate::descriptor::VIEW_TAG || self.cache_gen == 0 {
            return None;
        }
        let buf = self.srv_readable.as_deref()?;
        let idx = (words[1] as usize).wrapping_mul(0x9e37_79b9) & (SRV_READABLE_CAP - 1);
        let e = &buf[idx];
        if e.cgen == self.cache_gen
            && e.words == words
            && e.tested_depth == tested_depth
            && (if e.ro_ok { e.epoch == ro_epoch } else { e.epoch == w_epoch })
            && crate::descriptor::is_view_live(words[1], words[2])
        {
            Some(e.depth_hit)
        } else {
            None
        }
    }

    #[inline]
    fn note_srv_readable(&mut self, words: [u32; 3], tested_depth: usize, epoch: u64, ro_ok: bool, depth_hit: bool) {
        if words[0] != crate::descriptor::VIEW_TAG {
            return;
        }
        let cgen = self.ensure_cache_gen();
        let buf = self.srv_readable.get_or_insert_with(|| {
            vec![SrvReadableEntry::default(); SRV_READABLE_CAP].into_boxed_slice()
        });
        let idx = (words[1] as usize).wrapping_mul(0x9e37_79b9) & (SRV_READABLE_CAP - 1);
        buf[idx] = SrvReadableEntry {
            cgen,
            depth_hit,
            ro_ok,
            words,
            tested_depth,
            epoch,
        };
    }

    fn table_entry(&mut self, list: &HostList, u: &TableEntry, compute: bool, mask_on: bool, clamp_on: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some((heap, index)) = self.heap_of(handle) else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let same = table_same() && u.kind != ResourceType::Uav;
        let tested_before = TESTED_DEPTH.get();
        let mut same_record = None;
        if same {
            // SAFETY: `heap.index(handle)` validated that `handle` lies inside the mapped title heap.
            let record = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let epoch = list.epoch();
            let hit = SAME_ENTRIES.with(|cell| {
                let (at, mut entries) = cell.take();
                if at != epoch {
                    entries.clear();
                }
                let hit = entries
                    .iter()
                    .find(|&&(h, hp, k, r, td, _)| {
                        h == handle && hp == heap_ptr && k == u.kind && r == record && td == tested_before.0
                    })
                    .map(|&e| e.5);
                cell.set((epoch, entries));
                hit
            });
            if let Some(depth_hit) = hit {
                if depth_hit {
                    TESTED_DEPTH.set((tested_before.0, true));
                }
                return;
            }
            same_record = Some((handle, heap_ptr, u.kind, record, tested_before.0));
        }
        if u.kind == ResourceType::Srv && table_memo() == 0 {
            let words = match same_record {
                Some((_, _, _, r, _)) => [r[0] as u32, (r[0] >> 32) as u32, r[1] as u32],
                // SAFETY: `heap.index(handle)` validated that `handle` lies inside the mapped title heap.
                None => unsafe { (handle as *const [u32; 3]).read_unaligned() },
            };
            if words[0] == crate::descriptor::VIEW_TAG {
                let cgen = self.ensure_cache_gen();
                let tested = TESTED_DEPTH.get();
                let w_epoch = list.write_epoch();
                let ro_epoch = list.ro_tex_epoch();
                let cache_idx = ((handle >> 5) as usize ^ (words[1] as usize).wrapping_mul(0x9e37_79b9)) & (DIRECT_SRV_CAP - 1);
                if let Some(buf) = self.direct_srv.as_deref() {
                    let e = &buf[cache_idx];
                    if e.cgen == cgen
                        && e.handle == handle
                        && e.words == words
                        && e.tested_depth == tested.0
                        && (if e.ro_ok { e.epoch == ro_epoch } else { e.epoch == w_epoch })
                        && host.is_quick_made(index, words)
                    {
                        if e.depth_hit {
                            TESTED_DEPTH.set((tested.0, true));
                        }
                        if e.is_tex {
                            host.texture_slot_tabled(index, true);
                        } else {
                            host.slot_tabled(index);
                        }
                        remember_same_entry(list.epoch(), same_record, e.depth_hit);
                        return;
                    }
                }
                let Some(view) = host.mirror(index, handle, true) else {
                    return;
                };
                let is_tex = crate::descriptor::host::is_texture_view(&view);
                let is_placed = matches!(&view, View::Placed(..));
                let aliased = aliased_view(&view);
                if !aliased
                    && !is_placed
                    && let Some(depth_hit) = self.srv_readable_hit(words, tested.0, w_epoch, ro_epoch)
                {
                    if depth_hit {
                        TESTED_DEPTH.set((tested.0, true));
                    }
                    if is_tex {
                        host.texture_slot_tabled(index, true);
                    } else {
                        host.slot_tabled(index);
                    }
                    let ro_ok = is_pure_ro_srv(&view);
                    let epoch = if ro_ok { ro_epoch } else { w_epoch };
                    let buf = self.direct_srv.get_or_insert_with(|| {
                        vec![DirectSrvEntry::default(); DIRECT_SRV_CAP].into_boxed_slice()
                    });
                    buf[cache_idx] = DirectSrvEntry {
                        cgen,
                        depth_hit,
                        ro_ok,
                        is_tex,
                        words,
                        handle,
                        tested_depth: tested.0,
                        epoch,
                    };
                    remember_same_entry(list.epoch(), same_record, depth_hit);
                    return;
                }
                let _ = crate::residency::take_staging_deferred();
                TESTED_DEPTH.set((tested.0, false));
                let pure_ro = readable(list, u.kind, &view);
                let depth_hit = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || depth_hit));
                if is_tex {
                    host.texture_slot_tabled(index, true);
                } else {
                    host.slot_tabled(index);
                }
                let ok_stage = !crate::residency::take_staging_deferred() && !crate::residency::upload_refused();
                if ok_stage {
                    remember_same_entry(list.epoch(), same_record, depth_hit);
                }
                if !aliased && !is_placed && ok_stage {
                    let epoch = if pure_ro { list.ro_tex_epoch() } else { list.write_epoch() };
                    self.note_srv_readable(words, tested.0, epoch, pure_ro, depth_hit);
                    let buf = self.direct_srv.get_or_insert_with(|| {
                        vec![DirectSrvEntry::default(); DIRECT_SRV_CAP].into_boxed_slice()
                    });
                    buf[cache_idx] = DirectSrvEntry {
                        cgen,
                        depth_hit,
                        ro_ok: pure_ro,
                        is_tex,
                        words,
                        handle,
                        tested_depth: tested.0,
                        epoch,
                    };
                }
                return;
            }
        }
        let baseline_writes = STORES.get();
        let written = if mask_on { u.statically_written } else { baseline_writes };
        let write_max = if clamp_on && u.statically_written { u.write_max } else { None };
        let memo = self.entry_begin(list, handle, u.kind, written, write_max);
        if matches!(memo, EntryMemo::Skip) {
            return;
        }
        let skipped_by_mask = baseline_writes && !written && write_skip();
        let _ = crate::residency::take_staging_deferred();
        TESTED_DEPTH.set((tested_before.0, false));
        let view = self.table_entry_whole(list, u, handle, host, index, written, write_max, skipped_by_mask);
        let depth_hit = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested_before.0, tested_before.1 || depth_hit));
        if view.is_some() && !crate::residency::take_staging_deferred() && !crate::residency::upload_refused() {
            remember_same_entry(list.epoch(), same_record, depth_hit);
        }
        self.entry_end(list, memo, view.as_ref());
    }

    #[allow(clippy::too_many_arguments)]
    fn table_entry_whole(
        &self,
        list: &HostList,
        u: &TableEntry,
        handle: u64,
        host: &'static crate::descriptor::host::HostHeap,
        index: u32,
        written: bool,
        write_max: Option<u32>,
        skipped_by_mask: bool,
    ) -> Option<View> {
        let view = host.mirror(index, handle, true)?;
        readable_with(list, u.kind, &view, written, write_max, skipped_by_mask);
        // Up to date by this draw: not the texture pass's to make.
        if crate::descriptor::host::is_texture_view(&view) {
            host.texture_slot_tabled(index, true);
        } else {
            host.slot_tabled(index);
        }
        Some(view)
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    /// Only valid fresh ranges participate: direct heap users keep their
    /// original binding, and an invalid stage cannot enlarge another stage.
    fn table_extents<'a>(
        &self,
        plans: impl IntoIterator<Item = &'a TablePlan>,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let mut extents: Few<(u8, u32), 16> = Few::default();
        for group in plans.into_iter().flat_map(|plan| &plan.groups) {
            if !group.snapshot_required(self, compute) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else { continue };
            let Some((heap, _)) = self.heap_of(table) else { continue };
            if heap.samplers() || !(table - heap.start).is_multiple_of(32) || heap.host().is_none() {
                continue;
            }
            let n = group.snapshot_count(self, compute);
            if n > crate::descriptor::host::DYNAMIC
                || table.checked_add(u64::from(n - 1) * 32).and_then(|handle| heap.index(handle)).is_none()
            {
                continue;
            }
            if let Some((_, count)) = extents.iter_mut().find(|(slot, _)| *slot == group.slot) {
                *count = (*count).max(n);
            } else {
                extents.push((group.slot, n));
            }
        }
        extents
    }

    #[cfg(test)]
    fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        self.tables_with_extents(list, plan, compute, &[])
    }

    fn tables_with_extents(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        extents: &[(u8, u32)],
    ) -> Few<(u8, u32), 16> {
        let mask_on = uav_write_mask();
        let clamp_on = table_write_clamp_on(mask_on) && write_skip();
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            if group.snapshot_required(self, compute) {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if !selected_slot(&fresh, group.slot) {
                self.table_entry(list, &group.entries[e], compute, mask_on, clamp_on);
            }
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some((heap, title_index)) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| group.indexed_descriptor(self, compute, index))
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let own_count = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let n = extents.iter().find(|(s, _)| *s == slot).map_or(own_count, |(_, n)| own_count.max(*n));
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words), keyed by `mask_on`
            // so `VICTORY_AB` phase toggles never reuse stale write state.
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                fresh_table_key(table, n, h.0, mask_on)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), mask_on, clamp_on, TESTED_DEPTH.get().0);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // (Fox T, `VICTORY_TABLE_NAMED_ONLY`) Slots this program reads
                // that the table was made without: made now (verify: only noted,
                // the table has all).
                let mut fill: Vec<u32> = Vec::new();
                if table_named_only() != 0
                    && let Some(built) = known.built.as_mut()
                {
                    let mut missing: Vec<u32> = Vec::new();
                    match named_need(group, n) {
                        Some(need) => {
                            for &k in need {
                                if !bit(built, k) {
                                    missing.push(k);
                                }
                            }
                        }
                        None => {
                            for k in 0..n {
                                if !bit(built, k) {
                                    missing.push(k);
                                }
                            }
                        }
                    }
                    if !missing.is_empty() {
                        for &k in &missing {
                            set_bit(built, k);
                        }
                        named_count(1, 1);
                        named_count(2, missing.len() as u64);
                        if table_named_only() == 1 {
                            fill = missing;
                        }
                    }
                }
                let title_first = (title_index + own_count <= host.count()).then_some(title_index);
                if !fill.is_empty() {
                    let (add_r, add_ro, add_d) = self.build_slots(list, heap, host, table, first, slot, group, &selected, title_first, own_count, &fill, mask_on, clamp_on);
                    if let Some(known) = self.fresh_tables.get_mut(&key)
                        && known.tested_depth == TESTED_DEPTH.get().0
                    {
                        if known.epoch == list.write_epoch() {
                            for w in 0..4 {
                                known.ready_srv[w] |= add_r[w];
                                known.depth_srv[w] |= add_d[w];
                            }
                        }
                        if known.ro_epoch == list.ro_tex_epoch() {
                            for w in 0..4 {
                                known.ro_ready_srv[w] |= add_ro[w];
                                known.depth_srv[w] |= add_d[w];
                            }
                        }
                    }
                }
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                let w_epoch = list.write_epoch();
                let ro_epoch = list.ro_tex_epoch();
                let depth_before = TESTED_DEPTH.get();
                let (full_hit, hit_prev_depth, mut ready_srv, mut ro_ready_srv, mut depth_srv, missing_mask) = {
                    let Some(known) = self.fresh_tables.get_mut(&key) else { continue };
                    if table_named_only() == 2
                        && let Some(built) = known.built.as_ref()
                    {
                        // Every slot this program names ready, whatever path follows.
                        let short = match named_need(group, n) {
                            Some(need) => need.iter().filter(|&&k| !bit(built, k)).count(),
                            None => (0..n).filter(|&k| !bit(built, k)).count(),
                        };
                        named_count(3, short as u64);
                    }
                    if once {
                        if known.tested_depth != depth_before.0 {
                            known.tested_depth = depth_before.0;
                            known.ready_srv = [0; 4];
                            known.ro_ready_srv = [0; 4];
                            known.depth_srv = [0; 4];
                            known.ready.clear();
                        }
                        if known.ro_epoch != ro_epoch {
                            known.ro_epoch = ro_epoch;
                            known.ro_ready_srv = [0; 4];
                        }
                        if known.epoch != w_epoch {
                            known.epoch = w_epoch;
                            known.ready_srv = [0; 4];
                            known.ready.clear();
                        }
                        let covered: [u64; 4] = std::array::from_fn(|w| known.ready_srv[w] | known.ro_ready_srv[w]);
                        let missing: [u64; 4] = std::array::from_fn(|w| group.srv_mask[w] & !covered[w]);
                        let prev_depth = (0..4).any(|w| (group.srv_mask[w] & covered[w] & known.depth_srv[w]) != 0);
                        if missing == [0; 4] && group.non_mask_entries.is_empty() {
                            (true, prev_depth, known.ready_srv, known.ro_ready_srv, known.depth_srv, missing)
                        } else if let Some(&(_, depth)) = known.ready.iter().find(|(r, _)| *r == reader) {
                            (true, depth, known.ready_srv, known.ro_ready_srv, known.depth_srv, [0; 4])
                        } else {
                            (false, prev_depth, known.ready_srv, known.ro_ready_srv, known.depth_srv, missing)
                        }
                    } else {
                        (false, false, [0; 4], [0; 4], [0; 4], group.srv_mask)
                    }
                };
                if full_hit {
                    if hit_prev_depth {
                        TESTED_DEPTH.set((depth_before.0, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                TESTED_DEPTH.set((depth_before.0, hit_prev_depth));
                if let Some(title) = title_first {
                    if own_count <= 64 {
                        for k in 0..own_count {
                            host.slot_tabled(title + k);
                        }
                    } else {
                        for (w, &bits) in missing_mask.iter().enumerate() {
                            let mut m = bits;
                            while m != 0 {
                                let k = (w * 64 + m.trailing_zeros() as usize) as u32;
                                m &= m - 1;
                                if k < own_count {
                                    host.slot_tabled(title + k);
                                }
                            }
                        }
                        for &e_idx in &group.non_mask_entries {
                            let k = group.entries[e_idx as usize].table_offset_dwords / 8;
                            if k < own_count {
                                host.slot_tabled(title + k);
                            }
                        }
                    }
                }
                let mut read_view = |this: &mut Self, handle: u64, k_slot: Option<usize>, kind: ResourceType, statically_written: bool, raw_write_max: Option<u32>, words: Option<[u32; 3]>, view: &View| {
                    let slot_before = TESTED_DEPTH.get();
                    let aliased = aliased_view(view);
                    let is_placed = matches!(view, View::Placed(..));
                    if kind == ResourceType::Srv
                        && !aliased
                        && !is_placed
                        && table_memo() == 0
                        && let Some(words) = words
                        && let Some(d_hit) = this.srv_readable_hit(words, slot_before.0, list.write_epoch(), list.ro_tex_epoch())
                    {
                        if d_hit {
                            TESTED_DEPTH.set((slot_before.0, true));
                        }
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(view)
                        {
                            let k = ((handle - table) / 32) as u32;
                            if k < own_count {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_after(list, title + k, handle);
                            }
                        }
                        if let Some(k) = k_slot {
                            let bit_mask = 1u64 << (k & 63);
                            if is_pure_ro_srv(view) {
                                ro_ready_srv[k >> 6] |= bit_mask;
                            }
                            ready_srv[k >> 6] |= bit_mask;
                            if d_hit {
                                depth_srv[k >> 6] |= bit_mask;
                            }
                        }
                        return;
                    }
                    let baseline_writes = STORES.get();
                    let written = if mask_on { statically_written } else { baseline_writes };
                    let write_max = if clamp_on && statically_written { raw_write_max } else { None };
                    let memo = if table_memo_slots() {
                        this.entry_begin(list, handle, kind, written, write_max)
                    } else {
                        EntryMemo::Off
                    };
                    if matches!(memo, EntryMemo::Skip) {
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(view)
                        {
                            let k = ((handle - table) / 32) as u32;
                            if k < own_count {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_after(list, title + k, handle);
                            }
                        }
                        return;
                    }
                    let _ = crate::residency::take_staging_deferred();
                    let pre_depth = TESTED_DEPTH.get();
                    TESTED_DEPTH.set((pre_depth.0, false));
                    let skipped_by_mask = baseline_writes && !written && write_skip();
                    let pure_ro = readable_with(list, kind, view, written, write_max, skipped_by_mask);
                    let d_hit = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((pre_depth.0, pre_depth.1 || d_hit));
                    if let Some(title) = title_first
                        && crate::descriptor::host::is_texture_view(view)
                    {
                        let k = ((handle - table) / 32) as u32;
                        if k < own_count {
                            host.texture_slot_tabled(title + k, true);
                            host.mirror_after(list, title + k, handle);
                        }
                    }
                    let ok_cache = kind == ResourceType::Srv
                        && !aliased
                        && !crate::residency::take_staging_deferred()
                        && !crate::residency::upload_refused();
                    if ok_cache {
                        if !is_placed && let Some(words) = words {
                            let ep = if pure_ro { list.ro_tex_epoch() } else { list.write_epoch() };
                            this.note_srv_readable(words, pre_depth.0, ep, pure_ro, d_hit);
                        }
                        if let Some(k) = k_slot {
                            let bit_mask = 1u64 << (k & 63);
                            if pure_ro {
                                ro_ready_srv[k >> 6] |= bit_mask;
                            }
                            ready_srv[k >> 6] |= bit_mask;
                            if d_hit {
                                depth_srv[k >> 6] |= bit_mask;
                            }
                        }
                    }
                    this.entry_end(list, memo, Some(view));
                };
                for (w, &bits) in missing_mask.iter().enumerate() {
                    let mut m = bits;
                    while m != 0 {
                        let k = w * 64 + m.trailing_zeros() as usize;
                        m &= m - 1;
                        let handle = table + (k as u64) * 32;
                        let words = crate::descriptor::record_at(handle);
                        let view = match words {
                            Some(w_rec) => crate::descriptor::view_words(w_rec),
                            None => crate::descriptor::view(handle),
                        };
                        if let Some(view) = view {
                            read_view(self, handle, Some(k), ResourceType::Srv, false, None, words, &view);
                        }
                    }
                }
                for &e_idx in &group.non_mask_entries {
                    let u = &entries[e_idx as usize];
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let words = crate::descriptor::record_at(handle);
                    let view = match words {
                        Some(w_rec) => crate::descriptor::view_words(w_rec),
                        None => crate::descriptor::view(handle),
                    };
                    if let Some(view) = view {
                        read_view(self, handle, None, u.kind, u.statically_written, u.write_max, words, &view);
                    }
                }
                for k in selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        let (sw, wm) = if kind == ResourceType::Uav {
                            group.descriptor_write_plan(k)
                        } else {
                            (false, None)
                        };
                        read_view(self, handle, None, kind, sw, wm, crate::descriptor::record_at(handle), &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    let now_w = list.write_epoch();
                    let now_ro = list.ro_tex_epoch();
                    known.tested_depth = depth_before.0;
                    known.epoch = now_w;
                    known.ro_epoch = now_ro;
                    if now_w == w_epoch {
                        known.ready_srv = ready_srv;
                        if !group.non_mask_entries.is_empty() && known.ready.len() < 16 {
                            known.ready.push((reader, depth));
                        }
                    } else {
                        known.ready_srv = [0; 4];
                        known.ready.clear();
                    }
                    known.ro_ready_srv = if now_ro == ro_epoch { ro_ready_srv } else { [0; 4] };
                    known.depth_srv = if now_w == w_epoch && now_ro == ro_epoch {
                        depth_srv
                    } else {
                        [0; 4]
                    };
                }
                made.push((slot, first * 32));
                continue;
            }
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let bank = self.view_bank_for(heap_ptr);
            let Some(first) = self.alloc_dynamic(heap_ptr, heap.id, bank, host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            // (Fox T, `VICTORY_TABLE_NAMED_ONLY`) The slots made (as if, verify).
            let built = match named_need(group, n) {
                Some(need) if table_named_only() != 0 => {
                    let mut bits = vec![0u64; n.div_ceil(64) as usize];
                    for &k in need {
                        set_bit(&mut bits, k);
                    }
                    named_count(6, 1);
                    // (Verify) What the code reads past the table's slots (never
                    // made, as before), and what it reads that the used-resource
                    // list does not name.
                    if table_named_only() == 2
                        && let Some(named) = &group.named
                    {
                        named_count(4, named.iter().filter(|&&k| k >= n).count() as u64);
                        named_count(5, need.iter().filter(|&&k| group.entry(k).is_none()).count() as u64);
                        named_count(0, u64::from(n) - need.len() as u64);
                    }
                    Some(bits)
                }
                _ => None,
            };
            named_count(7, 1);
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = (title_index + own_count <= host.count()).then_some(title_index);
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                if own_count <= 64 {
                    for k in 0..own_count {
                        host.slot_tabled(title + k);
                    }
                } else {
                    for &(k, _) in &group.by_descriptor {
                        if k < own_count {
                            host.slot_tabled(title + k);
                        }
                    }
                }
            }
            static ALL_SLOTS: [u32; 256] = {
                let mut a = [0u32; 256];
                let mut i = 0;
                while i < 256 {
                    a[i] = i as u32;
                    i += 1;
                }
                a
            };
            let all: Vec<u32>;
            let ks: &[u32] = match named_need(group, n) {
                Some(need) if table_named_only() == 1 => {
                    named_count(0, u64::from(n) - need.len() as u64);
                    need
                }
                _ if (n as usize) <= ALL_SLOTS.len() => &ALL_SLOTS[..n as usize],
                _ => {
                    all = (0..n).collect();
                    &all
                }
            };
            let tested_at_build = TESTED_DEPTH.get().0;
            let pre_w = list.write_epoch();
            let pre_ro = list.ro_tex_epoch();
            let (init_ready_srv, init_ro_ready_srv, init_depth_srv) =
                self.build_slots(list, heap, host, table, first, slot, group, &selected, title_first, own_count, ks, mask_on, clamp_on);
            let can_seed = ready_once() && selected.is_empty() && !group.has_uav;
            let post_w = list.write_epoch();
            let post_ro = list.ro_tex_epoch();
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    epoch: if can_seed { post_w } else { 0 },
                    ro_epoch: if can_seed { post_ro } else { 0 },
                    tested_depth: tested_at_build,
                    ready_srv: if can_seed && post_w == pre_w { init_ready_srv } else { [0; 4] },
                    ro_ready_srv: if can_seed && post_ro == pre_ro { init_ro_ready_srv } else { [0; 4] },
                    depth_srv: if can_seed && post_w == pre_w && post_ro == pre_ro {
                        init_depth_srv
                    } else {
                        [0; 4]
                    },
                    ready: Vec::new(),
                    built,
                },
            );
            // (`VICTORY_TABLE_NAMED_ONLY=1`) The slots left as they are: of a
            // big table, a texture view's title slot is a table's all the
            // same, as building it says (`texture_slot_tabled`, not read).
            if ks.len() as u32 != n
                && own_count > 64
                && let Some(title) = title_first
            {
                for k in (0..own_count).filter(|k| ks.binary_search(k).is_err()) {
                    if crate::descriptor::view(table + u64::from(k) * 32)
                        .is_some_and(|v| crate::descriptor::host::is_texture_view(&v))
                    {
                        host.texture_slot_tabled(title + k, false);
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The slots `ks` of the table at `table` made afresh at dynamic slot
    /// `first` (`State::tables_with_extents`): views copied or made, and what
    /// the draw reads of them made readable. Returns `(ready_srv, ro_ready_srv, depth_srv)`
    /// bitmasks over slots `0..256`.
    #[allow(clippy::too_many_arguments)]
    fn build_slots(
        &mut self,
        list: &HostList,
        heap: &'static crate::descriptor::Heap,
        host: &'static crate::descriptor::host::HostHeap,
        table: u64,
        first: u32,
        slot: u8,
        group: &TableGroup,
        selected: &[u32],
        title_first: Option<u32>,
        own_count: u32,
        ks: &[u32],
        mask_on: bool,
        clamp_on: bool,
    ) -> ([u64; 4], [u64; 4], [u64; 4]) {
        let list_views = crate::descriptor::host::list_views();
        if self.recording == 0 {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        let recording = self.recording;
        let hold = crate::descriptor::host::list_hold();
        let mut batch = std::mem::take(&mut self.copy_batch);
        batch.dst.clear();
        batch.src.clear();
        batch.now = false;
        let mut ready_srv = [0u64; 4];
        let mut ro_ready_srv = [0u64; 4];
        let mut depth_srv = [0u64; 4];
        let note_mask = |k: u32, pure_ro: bool, depth: bool, r: &mut [u64; 4], ro: &mut [u64; 4], d: &mut [u64; 4]| {
            if k < 256 {
                let ku = k as usize;
                let bit_mask = 1u64 << (ku & 63);
                r[ku >> 6] |= bit_mask;
                if pure_ro {
                    ro[ku >> 6] |= bit_mask;
                }
                if depth {
                    d[ku >> 6] |= bit_mask;
                }
            }
        };
        crate::descriptor::host::with_list_views(recording, host.has_raw_twins(), |mut lv_opt| {
            let mut remaining = group.by_descriptor.as_slice();
            // The whole range unless `ks` says otherwise
            // (`VICTORY_TABLE_NAMED_ONLY`): a shader may index past the entries
            // its used-resource list names (descriptor arrays).
            for &k in ks {
                while let Some(&(slot, _)) = remaining.first()
                    && slot < k
                {
                    remaining = &remaining[1..];
                }
                let entry = match remaining.split_first() {
                    Some((&(slot, i), tail)) if slot == k => {
                        remaining = tail;
                        Some(&group.entries[i])
                    }
                    _ => None,
                };
                let index = first + k;
                let handle = table + u64::from(k) * 32;
                let words = crate::descriptor::record_at(handle);
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                // Skip `ListViews` lookup for `View::Constant` records which are
                // never cached there (avoids a guaranteed map miss + double decode).
                if list_views
                    && let Some(lv) = lv_opt.as_deref_mut()
                    && let Some(words) = words.filter(|&w| !crate::descriptor::is_constant_record(w))
                    && let Some((wkey, mut listed, view)) = host.make_listed_with(
                        lv,
                        words,
                        index,
                        if hold { Some(&mut batch) } else { None },
                    )
                {
                    let kind = entry
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.ro_ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        let w_epoch = list.write_epoch();
                        let ro_epoch = list.ro_tex_epoch();
                        let aliased = aliased_view(view);
                        if kind == ResourceType::Srv
                            && !aliased
                            && listed.ro_ready.0 != 0
                            && listed.ro_ready.0 == ro_epoch
                            && listed.ro_ready.1 == tested.0
                        {
                            if listed.ro_ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                            note_mask(k, true, listed.ro_ready.2, &mut ready_srv, &mut ro_ready_srv, &mut depth_srv);
                        } else if kind == ResourceType::Srv
                            && aliased
                            && list_alias_exact()
                            && listed.ready.0 != 0
                            && listed.ready.0 == w_epoch
                            && listed.ready.1 == tested.0
                        {
                            let (epoch, steps) = (list.write_epoch(), list.deferred_steps());
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            LIST_ALIAS[0].fetch_add(1, Ordering::Relaxed);
                            if list.write_epoch() != epoch || list.deferred_steps() != steps {
                                // The skip would have read stale texels.
                                LIST_ALIAS[1].fetch_add(1, Ordering::Relaxed);
                                listed.ready = (list.write_epoch(), tested.0, depth);
                                static SAID: AtomicU64 = AtomicU64::new(0);
                                if SAID.fetch_add(1, Ordering::Relaxed) < 30 {
                                    let pipeline = crate::pipeline::label_compact(self.pipeline as This);
                                    let view_desc = alias_label(view);
                                    crate::telemetry::note_view_anomaly("aliased_texture_redo", &view_desc);
                                    tracing::warn!(
                                        view = %view_desc,
                                        %pipeline,
                                        "an aliased texture's copy redone where the list's views took it as ready (VICTORY_LIST_ALIAS_EXACT): without it this draw reads the copy as it was"
                                    );
                                }
                            }
                        } else if kind == ResourceType::Srv
                            && listed.ready.0 != 0
                            && listed.ready.0 == w_epoch
                            && listed.ready.1 == tested.0
                        {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                            if !aliased {
                                note_mask(k, false, listed.ready.2, &mut ready_srv, &mut ro_ready_srv, &mut depth_srv);
                            }
                        } else {
                            // (Fox T, `VICTORY_TABLE_MEMO_SLOTS`) The same entry made
                            // readable earlier in the list, nothing changed since.
                            let (statically_written, raw_write_max) = match entry {
                                Some(u) => (u.statically_written, u.write_max),
                                None if kind == ResourceType::Uav => group.descriptor_write_plan(k),
                                None => (false, None),
                            };
                            let baseline_writes = STORES.get();
                            let written = if mask_on { statically_written } else { baseline_writes };
                            let write_max = if clamp_on && statically_written { raw_write_max } else { None };
                            let handle = table + u64::from(k) * 32;
                            let memo = if table_memo_slots() {
                                self.entry_begin(list, handle, kind, written, write_max)
                            } else {
                                EntryMemo::Off
                            };
                            if !matches!(memo, EntryMemo::Skip) {
                                let _ = crate::residency::take_staging_deferred();
                                TESTED_DEPTH.set((tested.0, false));
                                let skipped_by_mask = baseline_writes && !written && write_skip();
                                let pure_ro = readable_with(list, kind, view, written, write_max, skipped_by_mask);
                                let depth = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                if kind == ResourceType::Srv
                                    && !crate::residency::take_staging_deferred()
                                    && !crate::residency::upload_refused()
                                {
                                    let now_w = list.write_epoch();
                                    listed.ready = (now_w, tested.0, depth);
                                    if pure_ro {
                                        let now_ro = list.ro_tex_epoch();
                                        listed.ro_ready = (now_ro, tested.0, depth);
                                    }
                                    if !aliased {
                                        let ep = if pure_ro { list.ro_tex_epoch() } else { now_w };
                                        self.note_srv_readable(words, tested.0, ep, pure_ro, depth);
                                        note_mask(k, pure_ro, depth, &mut ready_srv, &mut ro_ready_srv, &mut depth_srv);
                                    }
                                }
                                self.entry_end(list, memo, Some(view));
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && k < own_count
                        && listed.texture
                        && listed.tabled != Some((title + k, kind.is_some()))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.ro_ready, listed.tabled) {
                        lv.set_listed(wkey, listed);
                    }
                    continue;
                }
                let used = entry;
                let resolved_view = words.and_then(crate::descriptor::view_words);
                match resolved_view {
                    Some(View::Constant(address, size)) => {
                        // Renderer port 5: title memory in place is the
                        // card's to read where it is; nothing is copied.
                        if crate::port_cbv::in_place_on() {
                            match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                Some(shadow) => {
                                    if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                                        crate::port_cbv::in_place(size);
                                        continue;
                                    }
                                    crate::port_cbv::copied(false);
                                }
                                None => crate::port_cbv::copied(true),
                            }
                        }
                        let forwarded_src = list.forward_fill_addr(address as usize, size as usize);
                        if forwarded_src == address as usize
                            && let Some((buffer, gpu)) = list.place_fill_from_card(address as usize, size as usize)
                        {
                            host.constant_at(index, &buffer, gpu, size, !hold);
                            continue;
                        }
                        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        list.defer_constants_resolved(to, forwarded_src, size as usize, slot);
                        host.constant_at(index, &buffer, gpu, size, !hold);
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            let (statically_written, raw_write_max) = match used {
                                Some(u) => (u.statically_written, u.write_max),
                                None if kind == ResourceType::Uav => group.descriptor_write_plan(k),
                                None => (false, None),
                            };
                            let baseline_writes = STORES.get();
                            let written = if mask_on { statically_written } else { baseline_writes };
                            let write_max = if clamp_on && statically_written { raw_write_max } else { None };
                            let memo = if table_memo_slots() {
                                self.entry_begin(list, handle, kind, written, write_max)
                            } else {
                                EntryMemo::Off
                            };
                            if !matches!(memo, EntryMemo::Skip) {
                                let _ = crate::residency::take_staging_deferred();
                                let tested = TESTED_DEPTH.get();
                                TESTED_DEPTH.set((tested.0, false));
                                let skipped_by_mask = baseline_writes && !written && write_skip();
                                let pure_ro = readable_with(list, kind, &view, written, write_max, skipped_by_mask);
                                let depth = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                if kind == ResourceType::Srv
                                    && !aliased_view(&view)
                                    && !crate::residency::take_staging_deferred()
                                    && !crate::residency::upload_refused()
                                {
                                    if let Some(w_rec) = words {
                                        let ep = if pure_ro { list.ro_tex_epoch() } else { list.write_epoch() };
                                        self.note_srv_readable(w_rec, tested.0, ep, pure_ro, depth);
                                    }
                                    note_mask(k, pure_ro, depth, &mut ready_srv, &mut ro_ready_srv, &mut depth_srv);
                                }
                                self.entry_end(list, memo, Some(&view));
                            }
                        }
                        if let Some(title) = title_first
                            && k < own_count
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, handle);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
        });
        host.flush_copy_batch(&mut batch);
        if hold {
            for resource in batch.keep.drain(..) {
                list.keep(&resource);
            }
        }
        self.copy_batch = batch;
        (ready_srv, ro_ready_srv, depth_srv)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 {
                self.native_frontend_viewport()
            } else {
                None
            };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let p_opt = crate::pipeline::host_pipeline(self.pipeline as This);
            let timed = draw_span(list, p_opt);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .raw()
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            crate::host::passtime::end(list.list.raw(), timed, 1);
            self.drew(list, p_opt);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::record_pipeline_drop(self.pipeline as This, "draw");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// With a 1440p output (`VICTORY_NATIVE_1440P=1`): fixes legacy 3840x2160
    /// frontend canvas projection onto the 2560x1440 target.
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height)
            != (0.0, 0.0, 2560.0, 1440.0)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix
            .as_chunks::<4>()
            .0
            .iter()
            .zip(legacy_projection)
            .all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target")
        });
        Some(D3D12_VIEWPORT {
            Width: 3840.0,
            Height: 2160.0,
            ..*viewport
        })
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.raw().IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            let p_opt = crate::pipeline::host_pipeline(self.pipeline as This);
            let timed = draw_span(list, p_opt);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .raw()
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            crate::host::passtime::end(list.list.raw(), timed, 1);
            self.drew(list, p_opt);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::telemetry::record_pipeline_drop(self.pipeline as This, "draw_indexed");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

#[inline]
fn pipeline_writes_uav(p: &HostPipeline) -> bool {
    p.stages.iter().any(|stage| {
        let t = stage.translated();
        t.stores || t.image_stores
    })
}

pub(crate) fn quiet_waits() -> bool {
    crate::toggled!("VICTORY_QUIET_WAITS")
}

impl State {
    /// Something that writes GPU memory (copy, clear, resolve, or UAV shader) ran.
    pub(crate) fn wrote(&mut self) {
        self.quiet = false;
    }

    pub(crate) fn wrote_since_wait(&mut self, list: &HostList) -> bool {
        const QUIET_USE: usize = usize::MAX - 0x76;
        if list.first_use(QUIET_USE) {
            self.quiet = false;
        }
        !self.quiet
    }

    pub(crate) fn mark_waited(&mut self) {
        self.quiet = true;
    }

    /// Whether a full wait on `list` has work to order (`VICTORY_QUIET_WAITS`),
    /// marking `self.quiet = true` when it does.
    pub(crate) fn wait_needed(&mut self, list: &HostList) -> bool {
        if !self.wrote_since_wait(list) && quiet_waits() {
            return false;
        }
        self.quiet = true;
        true
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.quiet = false;
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers, plus texture UAV dirty tracking for
    /// `image_store`/`image_atomic`).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.quiet = false;
            self.batch = None;
            list.mark_uav_dirty();
        } else if p.is_some_and(|p| p.stages.iter().any(|stage| stage.translated().image_stores)) {
            self.quiet = false;
            list.mark_uav_dirty();
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.quiet = false;
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
        pack: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place_packed(id, offset, kind, pack)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let native = crate::list::native_barriers();
        let wait = if native {
            self.wrote_since_wait(list) || !quiet_waits()
        } else {
            self.wait_needed(list)
        };
        let Some((mut table, scratch)) =
            crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args), wait)
        else {
            if !native && wait {
                self.quiet = false;
            }
            return None;
        };
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.given[1].clear();
        let at = table.place_packed(id, offset, kind, pack)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        if kind == DISPATCH && self.sky_miss_left_out(p) {
            return false;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        // A program run several console groups to a host group takes the console's grid from
        // root constants the records carry (`crate::indirect::bound_packed`).
        if kind == DISPATCH && pack_broken(p) {
            why("a packed program whose grid words cannot be set");
            return false;
        }
        let pack = if kind == DISPATCH { pack_of(p) } else { None };
        let pack_k = pack.map_or(0, |pack| pack.k);
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| match pack {
                Some(pack) => pack_signature(&p.root, pack),
                None => host_signature(kind, stride),
            })
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A mesh draw of one record through the pipeline's amplified twin:
        // the record is read, bounded and charged where the title keeps it,
        // with no clamp pass of ours ahead of the draw
        // (provenance: Biskwit/VIctory-reloaded 9e9415830, Biskwit, GPL-3.0-or-later).
        if kind == MESH
            && max == 1
            && count.is_none()
            && stride >= 12
            && crate::pipeline::host::amplify_takes().1
            && p.amplified.is_some()
        {
            let offset = args.offset(arguments);
            if offset.is_multiple_of(4)
                && offset.checked_add(12).is_some_and(|end| end <= args.width())
            {
                self.synced();
                list.list.before_draw(true, pipeline_writes_uav(p));
                args.refresh(list, arguments, len);
                self.march(list, p);
                if self.amplified(list, Some((&args.buffer, offset)), 0) {
                    self.window = None;
                    return true;
                }
            }
        }
        if kind == MESH && max == 1 && count.is_none() && mesh_direct() {
            let offset = args.offset(arguments);
            if offset.is_multiple_of(4) {
                let writes_uav = pipeline_writes_uav(p);
                list.list.before_draw(true, writes_uav);
                args.refresh(list, arguments, len);
                self.march(list, p);
                if !self.prepare_for(list, false, true) {
                    why("prepare failed");
                    return false;
                }
                list.list.before_draw(true, writes_uav);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), false)
                });
                #[cfg(feature = "diagnostics")]
                list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
                self.mesh_scissor(list, true);
                let timed = draw_span(list, Some(p));
                // SAFETY: open list with graphics root signature, mesh PSO, and
                // narrowed indirect-fetch barrier set; `args.refresh` holds `args`.
                unsafe {
                    list.list.raw().ExecuteIndirect(
                        signature,
                        1,
                        &args.buffer,
                        offset,
                        None::<&ID3D12Resource>,
                        0,
                    );
                }
                crate::host::passtime::end(list.list.raw(), timed, 1);
                self.mesh_scissor(list, false);
                self.drew(list, Some(p));
                DRAWN.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        if kind == DISPATCH
            && max == 1
            && count.is_none()
            && pack.is_none()
            && direct_dispatch_indirect()
            && crate::host::narrow::kept()
            && !is_wide_tile_dispatch(p)
            && !(p.stages.first().and_then(|s| s.shader.ambient)
                == Some(crate::ambient::Role::Reflect)
                && crate::ambient::on())
        {
            let offset = args.offset(arguments);
            if offset.is_multiple_of(4) {
                args.refresh(list, arguments, len);
                self.march(list, p);
                let arg_raw = args.buffer.as_raw() as usize;
                if !self.bind_compute(list, p, &[arg_raw], true) {
                    why("prepare failed");
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), true)
                });
                #[cfg(feature = "diagnostics")]
                list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
                let timed = title_span(list, p);
                // SAFETY: open list with compute root signature, compute PSO, and
                // narrowed indirect-fetch barrier set; `args.refresh` holds `args`.
                unsafe {
                    list.list.raw().ExecuteIndirect(
                        signature,
                        1,
                        &args.buffer,
                        offset,
                        None::<&ID3D12Resource>,
                        0,
                    );
                }
                crate::host::passtime::end(list.list.raw(), timed, 1);
                self.buffers_written();
                list.mark_uav_dirty();
                DISPATCHED.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        if (kind == DRAW || kind == INDEXED)
            && max == 1
            && count.is_none()
            && direct_draw_indirect()
            && crate::host::narrow::kept()
        {
            let offset = args.offset(arguments);
            if direct_draw_indirect_args_ok(kind, stride, offset, args.len()) {
                let writes_uav = pipeline_writes_uav(p);
                args.refresh(list, arguments, len);
                list.list.before_draw(true, writes_uav);
                self.march(list, p);
                if !self.prepare(list, kind == INDEXED) {
                    why("prepare failed");
                    return false;
                }
                list.list.before_draw(true, writes_uav);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), false)
                });
                #[cfg(feature = "diagnostics")]
                list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
                let timed = draw_span(list, Some(p));
                // SAFETY: open list with graphics root signature, PSO, vertex/index
                // buffers, and narrowed indirect-fetch barrier set; `args.refresh` holds `args`.
                unsafe {
                    list.list.raw().ExecuteIndirect(
                        signature,
                        1,
                        &args.buffer,
                        offset,
                        None::<&ID3D12Resource>,
                        0,
                    );
                }
                crate::host::passtime::end(list.list.raw(), timed, 1);
                self.drew(list, Some(p));
                DRAWN.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        // Renderer port 1: arguments (or their count) in the title's memory
        // read in place ([`in_place_order`]): clamped alone, right before
        // their execution, after a wait for every earlier shader write.
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        if in_place {
            in_place_indirect(arguments, kind);
        }
        let ordered = in_place && in_place_order();
        // Alone (`VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`): no batch at all.
        // Else a batch that a shader writing buffers was recorded after is
        // not used: a new one is opened here, after it (what
        // `VICTORY_INDIRECT_BATCH=1` does for every batch).
        let alone = ordered && in_place_alone();
        if ordered {
            if alone || self.batch.as_ref().is_some_and(|b| b.wrote) {
                self.batch = None;
            }
            self.window = None;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if !alone && batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind, pack_k)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && !ordered
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let native = crate::list::native_barriers();
                let wait = if native {
                    self.wrote_since_wait(list) || !quiet_waits()
                } else {
                    self.wait_needed(list)
                };
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records), wait)
                } else {
                    crate::indirect::bound_packed(list, (&args.buffer, offset), count_arg, (kind, step, records), wait, pack_k)
                };
                let Some(bounded) = bounded else {
                    if !native && wait {
                        self.quiet = false;
                    }
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.given[1].clear();
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        if kind != DISPATCH {
            list.list.before_draw(false, pipeline_writes_uav(p));
        }
        // (After the clamp of the arguments, which has its own pipeline.)
        self.march(list, p);
        let indirect_raws = [
            args.buffer.as_raw() as usize,
            bounded.as_raw() as usize,
            counter.as_ref().map_or(0, |(s, _)| s.buffer.as_raw() as usize),
        ];
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind_compute(list, p, &indirect_raws, false),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        let timed = if kind == DISPATCH {
            title_span(list, p)
        } else {
            draw_span(list, Some(p))
        };
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.raw().ExecuteIndirect(
                signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        crate::host::passtime::end(list.list.raw(), timed, max);
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            if let Some(pack) = pack
                && let Some(g) = self.given[1].get_mut(pack.param as usize)
            {
                *g = GivenRoot::None;
            }
            self.buffers_written();
            list.mark_uav_dirty();
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            use crate::ambient::{Dispatched, IndirectHold, Role, note_reflect};
            if p.stages.first().and_then(|s| s.shader.ambient) == Some(Role::Reflect) {
                if counter.is_some() {
                    if crate::ambient::on() && crate::ambient::holds() {
                        note_reflect(Dispatched::Counted);
                    }
                } else if max == 1 {
                    if let Ok(at) = u32::try_from(at)
                        && self.after_dispatch(list, p, Some(IndirectHold { buffer: &bounded, at }))
                            == Some(Role::Reflect)
                    {
                        note_reflect(Dispatched::Indirect);
                    }
                } else if max > 1 && crate::ambient::on() && crate::ambient::holds() {
                    note_reflect(Dispatched::Multiple);
                }
            }
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

#[inline]
fn title_span(list: &HostList, p: &HostPipeline) -> Option<crate::host::passtime::Mark> {
    if crate::host::multi_queue::profile_on()
        && list.title_kind() == 2
        && (crate::host::passtime::level() & crate::host::passtime::OURS) != 0
        && !crate::host::passtime::title()
    {
        return crate::host::passtime::begin(
            list.list.raw(),
            crate::host::passtime::Key::Ours(crate::host::passtime::Kind::TitleComputeQueue),
        );
    }
    if !crate::host::passtime::title() {
        return None;
    }
    let hash = p.stages.first().map_or("0", |s| s.shader.hash.as_str());
    crate::host::passtime::begin(list.list.raw(), crate::host::passtime::title_key(hash))
}

#[inline]
fn draw_span(list: &HostList, p: Option<&HostPipeline>) -> Option<crate::host::passtime::Mark> {
    if !crate::host::passtime::draws() {
        return None;
    }
    let p = p?;
    let first = p.stages.first().map_or("0", |s| s.shader.hash.as_str());
    let last = p.stages.last().map_or("0", |s| s.shader.hash.as_str());
    crate::host::passtime::begin(list.list.raw(), crate::host::passtime::draw_key(first, last))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

/// Whether `kind` is one of the three dwords of a packed program's console grid.
fn is_pack_word(kind: u32) -> bool {
    use victory_shader::emit::{USER_PACK_GROUPS, USER_PACK_X, USER_PACK_Y};
    kind == USER_PACK_X || kind == USER_PACK_Y || kind == USER_PACK_GROUPS
}

/// A compute program translated to run `k` console groups to a host group
/// (`victory_shader::emit::USER_PACK_X`, `VICTORY_GROUP_PACK`): where its console grid goes.
/// From ProjectLeonida/mandy (GPL-3.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackWords {
    pub k: u32,
    /// The root parameter of the user data.
    pub param: u32,
    /// The dwords in it of the grid's X, Y and groups in all.
    pub words: [u32; 3],
}

/// The packing of the compute pipeline `p`'s program, if it has one.
pub(crate) fn pack_of(p: &HostPipeline) -> Option<PackWords> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let t = stage.translated();
    let (param, _) = stage.user_data?;
    let pack = t.pack?;
    if !t.pack_logged.swap(true, Ordering::Relaxed) {
        tracing::info!(pipeline = %p.name, k = pack.k, param, words = ?pack.words, "a packed program is bound (VICTORY_GROUP_PACK)");
    }
    Some(PackWords { param, ..pack })
}

/// Whether the compute pipeline `p`'s program is packed (it carries the console grid's words) but its
/// dispatches cannot tell it the grid, so that every thread of it would leave at once: it is not run.
/// Logged once for each pipeline.
fn pack_broken(p: &HostPipeline) -> bool {
    let Some(stage) = p.stages.first().filter(|_| p.compute) else {
        return false;
    };
    let t = stage.translated();
    if !has_pack_words(&t.host.user_data) || pack_of(p).is_some() {
        return false;
    }
    if !t.pack_logged.swap(true, Ordering::Relaxed) {
        tracing::warn!(pipeline = %p.name, user_data = stage.user_data.is_some(), "a packed program whose grid words cannot be set: its dispatches are dropped (VICTORY_GROUP_PACK)");
    }
    true
}

/// Whether the user data has any of a packed program's grid words.
pub(crate) fn has_pack_words(user_data: &[victory_shader::emit::UserData]) -> bool {
    user_data.iter().any(|u| matches!(u.root, RootType::Other(kind) if is_pack_word(kind)))
}

/// The packing of a program with these user-data words, found once (its parameter is the
/// pipeline's: [`pack_of`]).
pub(crate) fn pack_in(user_data: &[victory_shader::emit::UserData]) -> Option<PackWords> {
    use victory_shader::emit::{USER_PACK_GROUPS, USER_PACK_X, USER_PACK_Y};
    pack_words(user_data, 0, [USER_PACK_X, USER_PACK_Y, USER_PACK_GROUPS])
}

/// [`pack_of`] for a program's user-data words (`kinds`: the three codes, in the order of
/// [`PackWords::words`]); `k` is the metadata `dword` all three carry. Pure.
fn pack_words(user_data: &[victory_shader::emit::UserData], param: u32, kinds: [u32; 3]) -> Option<PackWords> {
    let find = |kind: u32| user_data.iter().find(|u| u.root == RootType::Other(kind));
    let [x, y, all] = kinds.map(find);
    let (x, y, all) = (x?, y?, all?);
    (all.dword >= 2).then_some(PackWords { k: all.dword, param, words: [x.index, y.index, all.index] })
}

/// The host command signature of an indirect dispatch of a program run `pack.k` console groups
/// to a host group: the three dwords of the console's grid set as root constants (`pack.words`,
/// consecutive in the program's user data: the translator makes them so), then the dispatch,
/// [`crate::indirect::PACKED`] bytes a record. One for each root signature and place of the
/// words, made once; `None` where they are not consecutive or the host refuses it.
fn pack_signature(root: &ID3D12RootSignature, pack: PackWords) -> Option<&'static ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((usize, u32, u32), ID3D12RootSignature, &'static ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let [x, y, all] = pack.words;
    if y != x + 1 || all != y + 1 {
        once!(?pack, "the words of a packed program's console grid are not consecutive: its indirect dispatches are dropped");
        return None;
    }
    let key = (root.as_raw() as usize, pack.param, x);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, s)) = made.iter().find(|(k, ..)| *k == key) {
        return Some(s);
    }
    let arguments = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: pack.param,
                    DestOffsetIn32BitValues: x,
                    Num32BitValuesToSet: 3,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: crate::indirect::PACKED,
        NumArgumentDescs: arguments.len() as u32,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of two arguments that outlives the call; the root signature is the
    // pipeline's, which the root constants named are a parameter of.
    let result = unsafe { crate::host::host()?.device.CreateCommandSignature(&desc, root, &mut signature) };
    if let Err(e) = result {
        once!(error = %e, ?pack, "host command signature of a packed dispatch refused");
        return None;
    }
    let signature: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
    // (the root signature is kept: the key is its address)
    made.push((key, root.clone(), signature));
    Some(signature)
}

#[cfg(test)]
mod pack_tests {
    use super::*;
    use victory_shader::emit::{USER_PACK_GROUPS, USER_PACK_X, USER_PACK_Y, UserData, pack_grid};

    fn word(kind: u32, index: u32, dword: u32) -> UserData {
        UserData { index, slot: 0, root: RootType::Other(kind), dword }
    }

    const KINDS: [u32; 3] = [USER_PACK_X, USER_PACK_Y, USER_PACK_GROUPS];

    #[test]
    fn a_packed_programs_grid_words_are_found_in_its_user_data() {
        let words = [word(USER_PACK_X, 5, 4), word(USER_PACK_Y, 6, 4), word(USER_PACK_GROUPS, 7, 4)];
        assert_eq!(pack_words(&words, 3, KINDS), Some(PackWords { k: 4, param: 3, words: [5, 6, 7] }));
        assert!(has_pack_words(&words));
        // one of them missing, or no packing in it: not packed
        assert_eq!(pack_words(&words[..2], 3, KINDS), None);
        assert_eq!(pack_words(&[word(USER_PACK_X, 5, 1), word(USER_PACK_Y, 6, 1), word(USER_PACK_GROUPS, 7, 1)], 3, KINDS), None);
        assert!(!has_pack_words(&[word(victory_shader::emit::USER_DISPATCH_THREADS_X, 0, 32)]));
        // what the direct dispatch sets and runs for a packed program
        assert_eq!(pack_grid([5, 3, 1], 4), ([4, 1, 1], [5, 3, 15]));
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and served lock-free without COM refcount churn.
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    const FAST_SLOTS: usize = 16;
    static FAST: [std::sync::OnceLock<((u32, u32), &'static ID3D12CommandSignature)>; FAST_SLOTS] =
        [const { std::sync::OnceLock::new() }; FAST_SLOTS];
    for slot in &FAST {
        let Some(&(k, sig)) = slot.get() else {
            break;
        };
        if k == (kind, stride) {
            return Some(sig);
        }
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), &'static ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let leaked: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
    made.push(((kind, stride), leaked));
    for slot in &FAST {
        if slot.set(((kind, stride), leaked)).is_ok() {
            break;
        }
    }
    Some(leaked)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

#[inline]
fn fresh_table_key(table: u64, n: u32, hash: u64, mask_on: bool) -> (u64, u32, u64, bool) {
    (table, n, hash, mask_on)
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's write-epoch ([`HostList::write_epoch`]) and read-only texture
    /// epoch ([`HostList::ro_tex_epoch`]) at which SRV slots in `ready_srv` /
    /// `ro_ready_srv` were brought up to date under `tested_depth`.
    epoch: u64,
    ro_epoch: u64,
    tested_depth: usize,
    ready_srv: [u64; 4],
    ro_ready_srv: [u64; 4],
    depth_srv: [u64; 4],
    ready: Vec<((usize, usize, bool, bool, bool, usize), bool)>,
    /// (Fox T, `VICTORY_TABLE_NAMED_ONLY`) Its slots made, one bit each
    /// (`None`: all `n`).
    built: Option<Vec<u64>>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

#[inline]
fn is_pure_ro_srv(view: &View) -> bool {
    if matches!(view, View::Placed(..)) || crate::descriptor::host::buffer_copy(view).is_some() {
        return false;
    }
    match view {
        View::Shader(resource, _) => {
            crate::resource::alias_of(*resource as This).is_none()
                && !crate::resource::is_castable_e5_resource(*resource as This)
                && crate::resource::twin(*resource as This).is_none()
                && crate::resource::host_copy(*resource as This).is_some_and(|t| t.flags() & 0x7 == 0)
        }
        _ => false,
    }
}

/// Frame and cumulative nanoseconds spent across bindless texture passes
/// (`VICTORY_TEXSPK_PASS_MS`).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// Cumulative per-frame cap in milliseconds for bindless texture passes
/// (`VICTORY_TEXSPK_PASS_MS=<n>`, 1..=1000; unset/0 disables).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

fn texspk_cap_ms(
    base_cap_ms: u64,
    vram_budget: Option<u64>,
    room: bool,
    pressured: bool,
    catchup_active: bool,
) -> u64 {
    const GIB: u64 = 1 << 30;
    if !room || pressured {
        return base_cap_ms;
    }
    let scaled = if catchup_active {
        base_cap_ms.saturating_mul(3)
    } else if vram_budget.is_some_and(|b| b > 12 * GIB) {
        base_cap_ms.saturating_mul(2)
    } else {
        base_cap_ms
    };
    scaled.min(1000)
}

/// Brings `view` up to date for `kind`; returns `true` when `view` is a pure
/// read-only non-aliased `flags & 0x7 == 0` texture SRV (no buffer copy, no
/// RT/DS/UAV writes), whose readiness stays valid across `ro_tex_epoch`.
fn readable(list: &HostList, kind: ResourceType, view: &View) -> bool {
    readable_with(list, kind, view, STORES.get(), None, false)
}

fn readable_with(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    written: bool,
    write_max: Option<u32>,
    skipped_by_mask: bool,
) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let mut has_buffer = false;
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        has_buffer = true;
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader (or UAV slot under `VICTORY_UAV_WRITE_MASK`) that cannot
            // store to this buffer leaves the range as the title has it.
            if written || !write_skip() {
                let write_len = match write_max {
                    Some(max_end) if max_end > 0 && written && write_skip() => {
                        let bounded = len.min(u64::from(max_end));
                        if bounded < len {
                            TABLE_BOUNDED.fetch_add(1, Ordering::Relaxed);
                            TABLE_BYTES_SAVED.fetch_add(len - bounded, Ordering::Relaxed);
                        }
                        bounded
                    }
                    _ => len,
                };
                shadow.shader_writes(list, address, write_len, 0);
            } else {
                if skipped_by_mask {
                    TABLE_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    TABLE_BYTES_SAVED.fetch_add(len, Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    let mut pure_ro_tex = false;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let has_alias = crate::resource::alias_of(*resource as This);
            let aliased = has_alias
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                if placed.is_none()
                    && !has_buffer
                    && has_alias.is_none()
                    && !crate::resource::is_castable_e5_resource(*resource as This)
                    && crate::resource::twin(*resource as This).is_none()
                {
                    pure_ro_tex = true;
                }
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            note_draw_wrote_texture(*resource);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
    pure_ro_tex
}

thread_local! {
    static DRAW_WROTE_TEX: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
}

fn clear_draw_wrote_textures() {
    DRAW_WROTE_TEX.set([0; 4]);
}

fn note_draw_wrote_texture(resource: usize) {
    let mut cur = DRAW_WROTE_TEX.get();
    for slot in &mut cur {
        if *slot == resource {
            return;
        }
        if *slot == 0 {
            *slot = resource;
            DRAW_WROTE_TEX.set(cur);
            return;
        }
    }
}

pub(crate) fn draw_wrote_texture(resource: usize) -> bool {
    resource != 0 && DRAW_WROTE_TEX.get().contains(&resource)
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw().RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.raw().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.raw().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Some(l1) = list.list.raw_list1()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// (Fox T, `VICTORY_TABLE_NAMED_ONLY`) A table's named slots: what the code reads
    /// and what the used-resource list names; any when read at a computed place.
    #[test]
    fn named_slots_join_code_reads_and_the_used_list() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let used = |slot, at| UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let plan = super::TablePlan::new(&[used(1, 0), used(1, 24), used(2, 0)], &[], Some(&[(1, 5), (1, 3), (2, u32::MAX)]));
        assert_eq!(plan.groups[0].named.as_deref(), Some([0, 3, 5].as_slice()));
        assert_eq!(super::named_need(&plan.groups[0], 4), Some([0, 3].as_slice()));
        assert_eq!(plan.groups[1].named, None);
        let unknown = super::TablePlan::new(&[used(1, 0)], &[], None);
        assert_eq!(unknown.groups[0].named, None);
        let mut bits = vec![0u64; 2];
        super::set_bit(&mut bits, 70);
        assert!(super::bit(&bits, 70) && !super::bit(&bits, 6));
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

#[cfg(test)]
mod shared_table_tests {
    use super::*;
    use windows::core::s;

    fn cbv(slot: u8, descriptor: u32) -> UsedResource {
        UsedResource {
            kind: ResourceType::Cbv, root: RootType::Table,
            table_offset_dwords: descriptor * 8, lower_bound: descriptor,
            stride: 8, dwords: 4, user_data: 0, slot,
        }
    }

    /// Different stage extents formerly exhausted a heap with 130 slots
    /// left (6 + 128). Both now read the original slots from one snapshot,
    /// including constants written between recording and submission.
    #[test]
    fn stages_share_a_snapshot_under_descriptor_pressure() {
        let host = crate::host::host().expect("D3D12 device required for this regression");
        let mut title: This = std::ptr::null_mut();
        let desc = [0u32, 128, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(std::ptr::null_mut(), desc.as_ptr().cast(), &iid, &mut title), 0);
        struct Title(This);
        impl Drop for Title { fn drop(&mut self) { crate::object::release(self.0); } }
        let _title = Title(title);
        let heap = crate::descriptor::heap(title);
        let h = heap.host().unwrap();
        let reserved = h.dynamic_capacity() - 130;
        let first = h.dynamic(reserved).unwrap();
        struct Reservation<'a>(&'a crate::descriptor::host::HostHeap, u32, u32);
        impl Drop for Reservation<'_> { fn drop(&mut self) { self.0.release(self.1, self.2); } }
        let _reservation = Reservation(h, first, reserved);
        #[repr(C, align(256))]
        struct Constants([u32; 64]);
        let mut a = Box::new(Constants([0; 64]));
        let mut b = Box::new(Constants([0; 64]));
        for (slot, data) in [(5, &a.0), (127, &b.0)] {
            let address = data.as_ptr() as u64;
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[address as u32, (address >> 32) as u32, 256, 0], heap.start + slot * 32);
        }
        let vs = TablePlan::new(&[cbv(0, 5)], &[], None);
        let ps = TablePlan::new(&[cbv(0, 127)], &[], None);
        let mut state = State::default();
        state.heaps = [title as usize, 0];
        state.graphics = vec![Root::Table(heap.start)];
        // Establish the old separate-allocation failure without dispatching it.
        {
            let list = host.new_list().unwrap();
            let mut separate = State::default();
            separate.heaps = state.heaps;
            separate.graphics = state.graphics.clone();
            assert_ne!(separate.tables(&list, &vs, false)[0].1, u32::MAX);
            assert_eq!(separate.tables(&list, &ps, false)[0].1, u32::MAX);
        }
        let extents = state.table_extents([&vs, &ps], false);
        assert_eq!(&*extents, &[(0, 128)]);
        // A stage bound directly into title slots needs no snapshot and
        // must not enlarge another stage's allocation.
        let mut direct = cbv(0, 127);
        direct.kind = ResourceType::Srv;
        let direct = TablePlan::new(&[direct], &[], None);
        assert_eq!(&*state.table_extents([&vs, &direct], false), &[(0, 6)]);
        let invalid = TablePlan::new(&[cbv(0, 128)], &[], None);
        assert_eq!(&*state.table_extents([&vs, &invalid], false), &[(0, 6)]);
        // Dynamic descriptor offsets use the currently bound constants.
        state.graphics.push(Root::Constants(vec![127]));
        let indexed = TablePlan::new(&[cbv(0, 5)], &[RootIndexedView {
            table_slot: 0, constant_slot: 1, constant_dword: 0, byte_offset: 0, shift: 5,
        }], None);
        assert_eq!(&*state.table_extents([&vs, &indexed], false), &[(0, 128)]);
        state.graphics[1] = Root::Constants(vec![128]);
        assert_eq!(&*state.table_extents([&vs, &indexed], false), &[(0, 6)]);
        let list = host.new_list().unwrap();
        let v = state.tables_with_extents(&list, &vs, false, &extents);
        let p = state.tables_with_extents(&list, &ps, false, &extents);
        assert_eq!(&*v, &*p);
        assert_ne!(v[0].1, u32::MAX);
        state.flush_slab();
        assert_eq!(state.dynamic.len(), 1);
        assert_eq!(state.dynamic[0].3, 128);

        const SOURCE: &str = r#"
#define RS "DescriptorTable(CBV(b0, numDescriptors=128)), UAV(u0)"
cbuffer A : register(b5) { uint a; };
cbuffer B : register(b127) { uint b; };
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1,1,1)]
void main() { output.Store(0, a); output.Store(4, b); }
"#;
        let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: compiled code and resources live until GPU completion.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root = host.device.CreateRootSignature(0, &code).unwrap();
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).unwrap();
            (root, pso)
        };
        let output = host.uav_buffer(256).unwrap();
        let readback = host.read_back_buffer(256).unwrap();
        // SAFETY: open list, valid root arguments and resources.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(h.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootDescriptorTable(0, h.gpu_handle(v[0].1 / 32));
            list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&readback, 0, &output, 0, 8);
            list.list.Close().unwrap();
        }
        a.0[0] = 0x12345678;
        b.0[0] = 0xabcdef01;
        host.execute_sync_internal(&list);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: completed readback, reading its first two dwords.
        unsafe {
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 8 }), Some(&mut mapped)).unwrap();
            assert_eq!(std::slice::from_raw_parts(mapped.cast::<u32>(), 2), &[a.0[0], b.0[0]]);
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        state.tables_done();
    }

    #[test]
    fn wide_tile_dispatch_hashes_are_excluded_from_direct_indirect() {
        assert!(super::is_wide_tile_dispatch_hash("2dc364df5d3278b8"));
        assert!(super::is_wide_tile_dispatch_hash("940c2635dc1312f4"));
        assert!(!super::is_wide_tile_dispatch_hash("0602c2384acbb3b2"));
    }

    #[test]
    fn direct_draw_indirect_validates_alignment_stride_and_bounds() {
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;

        // Valid DRAW (stride >= 16) and INDEXED (stride >= 20) at aligned in-bounds offsets.
        assert!(super::direct_draw_indirect_args_ok(DRAW, 16, 0, 16));
        assert!(super::direct_draw_indirect_args_ok(DRAW, 24, 64, 88));
        assert!(super::direct_draw_indirect_args_ok(INDEXED, 20, 0, 20));
        assert!(super::direct_draw_indirect_args_ok(INDEXED, 32, 128, 160));

        // Unaligned offsets rejected.
        assert!(!super::direct_draw_indirect_args_ok(DRAW, 16, 2, 64));
        assert!(!super::direct_draw_indirect_args_ok(INDEXED, 20, 1, 64));

        // Undersized strides rejected.
        assert!(!super::direct_draw_indirect_args_ok(DRAW, 12, 0, 64));
        assert!(!super::direct_draw_indirect_args_ok(INDEXED, 16, 0, 64));

        // Out-of-bounds, overflowing, and non-draw kinds rejected.
        assert!(!super::direct_draw_indirect_args_ok(DRAW, 16, 52, 64));
        assert!(!super::direct_draw_indirect_args_ok(INDEXED, 20, 48, 64));
        assert!(!super::direct_draw_indirect_args_ok(DRAW, 16, u64::MAX - 3, u64::MAX));
        assert!(!super::direct_draw_indirect_args_ok(DISPATCH, 16, 0, 64));
    }

    #[test]
    fn table_plan_tracks_uav_write_attribution_and_fresh_keys_split_by_mask() {
        use crate::pipeline::uav_writes::{KnownUavWrites, UavWritePlan};
        let entry_decl = |kind, slot, offset_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: offset_dwords,
            lower_bound: offset_dwords / 8,
            stride: 8,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let mut known = KnownUavWrites::default();
        known.table_exact.insert((1, 16), Some(12));
        known.table_dynamic_slots = 1u64 << 2;
        let uav_plan = UavWritePlan::Known(known);

        let used = [
            entry_decl(ResourceType::Uav, 1, 8),
            entry_decl(ResourceType::Uav, 1, 16),
            entry_decl(ResourceType::Uav, 2, 0),
            entry_decl(ResourceType::Srv, 2, 8),
        ];
        let plan = TablePlan::with_uav_writes(&used, &[], None, &uav_plan);
        assert!(!plan.groups[0].entry(1).unwrap().statically_written);
        assert_eq!(plan.groups[0].entry(1).unwrap().write_max, None);
        assert!(plan.groups[0].entry(2).unwrap().statically_written);
        assert_eq!(plan.groups[0].entry(2).unwrap().write_max, Some(12));
        assert!(!plan.groups[0].is_descriptor_written(1));
        assert!(plan.groups[0].is_descriptor_written(2));
        assert_eq!(plan.groups[0].descriptor_write_plan(2), (true, Some(12)));
        assert!(plan.groups[1].entry(0).unwrap().statically_written);
        assert_eq!(plan.groups[1].entry(0).unwrap().write_max, None);
        assert!(!plan.groups[1].entry(1).unwrap().statically_written);
        assert!(plan.groups[1].is_descriptor_written(5));

        let fallback = TablePlan::with_uav_writes(&used, &[], None, &UavWritePlan::All);
        assert!(fallback.groups[0].entry(1).unwrap().statically_written);
        assert_eq!(fallback.groups[0].entry(1).unwrap().write_max, None);
        assert!(fallback.groups[0].entry(2).unwrap().statically_written);
        assert_eq!(fallback.groups[0].entry(2).unwrap().write_max, None);

        // `fresh_tables` cache keys must never collide across `VICTORY_AB` phase toggles.
        assert_ne!(
            super::fresh_table_key(0x1000, 16, 0xdead_beef, false),
            super::fresh_table_key(0x1000, 16, 0xdead_beef, true),
        );
    }
}
