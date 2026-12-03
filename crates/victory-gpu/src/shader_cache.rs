//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&victory_shader::TRANSLATOR_VERSION.max(19).to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_F16_NEAREST",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_BVH_MISS",
            "VICTORY_BVH_PAGE_REUSE",
            "VICTORY_HOIST_LOADS",
            "VICTORY_ONE_MODE_PER_REGISTER",
            "VICTORY_SPILL_STRICT",
            "VICTORY_RDNA_FLOAT",
            "VICTORY_HOST_FLOAT",
            "VICTORY_WAVE_WIDE_LAST",
            "VICTORY_UINT_LIGHTS",
            "VICTORY_WAVE_NATIVE",
            "VICTORY_EXPORT_CLAMP",
            "VICTORY_WAVE_PAIRS",
            "VICTORY_WAVE_PAIRS_ONLY",
            "VICTORY_WAVE_FOLDED",
            "VICTORY_WAVE_FOLDED_ONLY",
            "VICTORY_WAVE_FOLDED_SKIP",
            "VICTORY_LOOPS_WAVE",
            "VICTORY_LDS_BOUNDS",
            "VICTORY_LDS_FIRST_INIT",
            "VICTORY_CODE_TABLE_PRIVATE",
            "VICTORY_CODE_TABLE_MIN_DWORDS",
            "VICTORY_OPT_MESH_COUNTS",
            "VICTORY_OPT_MESH_UNIFORM",
            "VICTORY_OPT_MESH_EXCHANGE",
            "VICTORY_LEGACY_SHORT",
            "VICTORY_OPT_NARROW64_BITS",
            "VICTORY_OPT_DEAD_LDS_BARRIERS",
            "VICTORY_OPT_CBV_DYNAMIC_ROWS",
            "VICTORY_OPT_NORM_FIRST_BIT",
            "VICTORY_MS_EXCHANGE",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // P6a/P6b shader passes (default on unless `0`): hash boolean state so unset and `=1`
        // share the exact same shader cache key.
        bytes.extend_from_slice(if victory_shader::emit::opt_mesh_hoist_on() {
            b"VICTORY_OPT_MESH_HOIST=1\0"
        } else {
            b"VICTORY_OPT_MESH_HOIST=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_sink_inputs_on() {
            b"VICTORY_OPT_SINK_INPUTS=1\0"
        } else {
            b"VICTORY_OPT_SINK_INPUTS=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p6b_on() {
            b"VICTORY_OPT_P6B=1\0"
        } else {
            b"VICTORY_OPT_P6B=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p7c_on() {
            b"VICTORY_OPT_P7C=1\0"
        } else {
            b"VICTORY_OPT_P7C=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p8_on() {
            b"VICTORY_OPT_P8=1\0"
        } else {
            b"VICTORY_OPT_P8=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p9_on() {
            b"VICTORY_OPT_P9=1\0"
        } else {
            b"VICTORY_OPT_P9=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p10_on() {
            b"VICTORY_OPT_P10=1\0"
        } else {
            b"VICTORY_OPT_P10=0\0"
        });
        // NaN/infinity scrub (`VICTORY_NAN_SCRUB`, on unless `0`): hashed by
        // its boolean decision so unset and `=1` share the same cache key.
        bytes.extend_from_slice(
            if std::env::var_os("VICTORY_NAN_SCRUB").is_none_or(|v| v != "0") {
                b"VICTORY_NAN_SCRUB=1\0"
            } else {
                b"VICTORY_NAN_SCRUB=0\0"
            },
        );
        bytes.extend_from_slice(
            if victory_shader::emit::fast_wave_base() {
                b"VICTORY_FAST_WAVE_BASE=1\0"
            } else {
                b"VICTORY_FAST_WAVE_BASE=0\0"
            },
        );
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes.push(victory_shader::emit::speed::passes());
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if victory_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        if victory_shader::emit::slot_remap() {
            bytes.extend_from_slice(b"VICTORY_SLOT_REMAP=1");
            if let Some(lay) = victory_shader::emit::slot_remap_dyn_layout() {
                bytes.extend_from_slice(b"VICTORY_DIRECT_CBV_TABLES=1:");
                bytes.extend_from_slice(&lay.virt_base.to_le_bytes());
                bytes.extend_from_slice(&lay.title_cap.to_le_bytes());
                bytes.extend_from_slice(&lay.dyn_per_bank.to_le_bytes());
                bytes.extend_from_slice(&lay.banks.to_le_bytes());
                bytes.extend_from_slice(&lay.null_slot.to_le_bytes());
                bytes.push(0);
            } else {
                bytes.extend_from_slice(b"VICTORY_DIRECT_CBV_TABLES=0\0");
            }
        }
        bytes.extend_from_slice(if victory_shader::emit::opt_vec_load_on() {
            b"VICTORY_OPT_VEC_LOAD=1\0"
        } else {
            b"VICTORY_OPT_VEC_LOAD=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p11c_on() {
            b"VICTORY_OPT_P11C=1\0"
        } else {
            b"VICTORY_OPT_P11C=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_hoist_loops_only() {
            b"VICTORY_HOIST_LOOPS_ONLY=1\0"
        } else {
            b"VICTORY_HOIST_LOOPS_ONLY=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::paired_known_on() {
            b"VICTORY_PAIRED_KNOWN=1\0"
        } else {
            b"VICTORY_PAIRED_KNOWN=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_waterfall_shape_on() {
            b"VICTORY_WATERFALL_SHAPE=1\0"
        } else {
            b"VICTORY_WATERFALL_SHAPE=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::one_d_wave_base_on() {
            b"VICTORY_1D_WAVE_BASE=1\0"
        } else {
            b"VICTORY_1D_WAVE_BASE=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_interp_live_on() {
            b"VICTORY_OPT_INTERP_LIVE=1\0"
        } else {
            b"VICTORY_OPT_INTERP_LIVE=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_p11i_on() {
            b"VICTORY_OPT_P11I=1\0"
        } else {
            b"VICTORY_OPT_P11I=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_guard_liveness_on() {
            b"VICTORY_OPT_GUARD_LIVENESS=1\0"
        } else {
            b"VICTORY_OPT_GUARD_LIVENESS=0\0"
        });
        bytes.extend_from_slice(if victory_shader::emit::opt_lds_batch_on() {
            b"VICTORY_OPT_LDS_BATCH=1\0"
        } else {
            b"VICTORY_OPT_LDS_BATCH=0\0"
        });
        bytes.extend_from_slice(b"VICTORY_EXCHANGE_SITES=");
        bytes.extend_from_slice(&victory_shader::emit::exchange_sites().to_le_bytes());
        bytes.push(0);
        if victory_shader::emit::probe_rays() {
            bytes.extend_from_slice(b"VICTORY_PROBE_RAYS=1\0");
        }
        // Ray-tracing node tests answering no hit (`VICTORY_BVH_NO_HIT=1`,
        // opt-in; off by default and never active with `VICTORY_BVH_BUILDER=1`).
        // Keyed only when active so default full-traversal caches stay valid.
        if victory_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"VICTORY_BVH_NO_HIT=1\0");
        }
        // Every `VICTORY_*` switch the translator's own source reads
        // (`victory-shader`'s build script finds them) plus translator source
        // hash and host facts, so new switches (`VICTORY_HOST_FLOAT`,
        // `VICTORY_WATERFALL_SHAPE`, `VICTORY_GROUP_PACK`,
        // `VICTORY_PACK_BARRIERS`, `VICTORY_LDS_BOUNDS_EXEMPT`, etc.)
        // automatically separate cached translations.
        bytes.extend_from_slice(&victory_shader::emit::translation_fingerprint());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => cached(cache, &build(), container, translate),
        None => translate(container),
    }
}

/// [`host_shader`] with float exports held at ±65504
/// ([`victory_shader::emit::with_export_clamp`]), cached apart from it.
pub(crate) fn host_shader_clamped(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        victory_shader::emit::with_export_clamp(|| victory_shader::emit::translate(c))
            .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => {
            let mut hash = blake3::Hasher::new();
            hash.update(&build());
            hash.update(b"exports clamped at 65504");
            cached(cache, hash.finalize().as_bytes(), container, translate)
        }
        None => translate(container),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning; bumped when
        // the on-disk record format (`MAGIC`) adds fields.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        crate::pipeline::samplers::know(&shader.static_samplers);
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // (Fox T, `VICTORY_TABLE_NAMED_ONLY`) The table descriptors the code reads; u32::MAX: not known.
    match &s.table_reads {
        None => word(&mut out, u32::MAX),
        Some(reads) => {
            word(&mut out, reads.len() as u32);
            for &(slot, k) in reads {
                word(&mut out, u32::from(slot));
                word(&mut out, k);
            }
        }
    }
    // Last, and only when there is one: entries written before it existed
    // still read (provenance: DoubleGhosty/cool_fox 1178d2eaa, zeeboguy, GPL-3.0-or-later).
    if !s.code_table.is_empty() {
        word(&mut out, s.code_table.len() as u32);
        for &v in &s.code_table {
            word(&mut out, v);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()?;
    let table_reads = if n == u32::MAX {
        None
    } else {
        let mut reads = Vec::with_capacity((n as usize).min(1024));
        for _ in 0..n {
            reads.push((u8::try_from(r.word()?).ok()?, r.word()?));
        }
        Some(reads)
    };
    let mut code_table = Vec::new();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        code_table.reserve(n.min(1 << 16));
        for _ in 0..n {
            code_table.push(r.word()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        table_reads,
        code_table,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            table_reads: Some(vec![(1, 0), (1, 3), (2, u32::MAX)]),
            code_table: vec![7, 0xdead_beef],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let s = shader();
        let bytes = encode(&s);
        assert_eq!(decode(&bytes), Some(s.clone()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH1"), None);
        assert_eq!(decode(b"VSH0"), None);

        let none = HostShader {
            table_reads: None,
            code_table: Vec::new(),
            ..s
        };
        let none_bytes = encode(&none);
        assert_eq!(decode(&none_bytes), Some(none));
    }

    /// Toggling `VICTORY_BVH_NO_HIT` or `VICTORY_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |no_hit: Option<&str>, builder: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_NO_HIT")
            .env_remove("VICTORY_BVH_BUILDER");
            if let Some(v) = no_hit {
                cmd.env("VICTORY_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("VICTORY_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
        assert_eq!(default_key, builder_on, "default shares key with VICTORY_BVH_BUILDER=1");
        assert_eq!(
            default_key, builder_overrides_no_hit,
            "VICTORY_BVH_BUILDER=1 disables VICTORY_BVH_NO_HIT=1"
        );
        assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
        assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");
    }
}
