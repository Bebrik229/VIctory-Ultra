//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// The layout of the first console texture plane, moved from the full layout.
#[cfg(windows)]
pub(crate) fn first_texture_plane_layout(desc: &ResourceDesc) -> Option<texture::Layout> {
    texture_layout(desc)?.planes.into_iter().next().map(|plane| plane.layout)
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// (Fox T) Whether `this` is a title R9G9B9E5 texture (67) whose host copy is
/// the 16-bit float RGBA stand-in ([`target_format`]).
#[cfg(windows)]
pub(crate) fn e5_stand_in(this: This) -> bool {
    !this.is_null() && pc_format(resource(this).desc.format) == 67 && stands_in(this)
}

/// (Fox T, `VICTORY_E5_ALPHA_ONE=1`, default off) A shader view of an R9G9B9E5
/// target's stand-in reads alpha as 1, as a read of the console's format does
/// (it has no alpha; the stand-in keeps what the pixel shader exported there).
pub(crate) fn e5_alpha_one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_E5_ALPHA_ONE").is_some_and(|v| v == "1"))
}

/// (Fox T, diagnostics) `VICTORY_E5_METER=1`: draws into R9G9B9E5 stand-in
/// targets per frame, by pipeline and target index; line 'R9G9B9E5 targets'.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn e5_meter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_E5_METER").is_some_and(|v| v == "1"))
}

static E5_DRAWS: std::sync::Mutex<Option<std::collections::HashMap<(std::sync::Arc<str>, usize), u64>>> =
    std::sync::Mutex::new(None);
/// (`VICTORY_E5_ALPHA_ONE`) Views made with alpha read as 1, and of them
/// with no description of the title's (left as they were).
pub(crate) static E5_VIEWS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A draw of `pipeline` into an R9G9B9E5 stand-in at target `index`.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn e5_draw(pipeline: &std::sync::Arc<str>, index: usize) {
    let mut m = E5_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    *m.get_or_insert_with(Default::default).entry((pipeline.clone(), index)).or_insert(0) += 1;
}

/// For the frame lines.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn e5_line(frames: f64) {
    let f = frames.max(1.0);
    if e5_alpha_one() {
        use std::sync::atomic::Ordering::Relaxed;
        let [a, b] = [0, 1].map(|i| E5_VIEWS[i].swap(0, Relaxed));
        tracing::info!("R9G9B9E5 stand-in views (VICTORY_E5_ALPHA_ONE=1): {a} made with alpha read as 1, {b} without a description left as they were (since the last line)");
    }
    if !e5_meter() {
        return;
    }
    let m = E5_DRAWS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let total: u64 = m.values().sum();
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = v.iter().take(16).map(|((p, i), n)| format!("{p} (target {i}) {:.1}", *n as f64 / f)).collect();
    tracing::info!(
        "R9G9B9E5 targets (VICTORY_E5_METER, stand-in R16G16B16A16_FLOAT) per frame: {:.1} draws into them, {} pipelines; top: {}",
        total as f64 / f,
        v.len(),
        top.join("; ")
    );
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// Both the host copy and optional colour twin of title texture `this` in one lock.
#[cfg(windows)]
pub(crate) fn host_or_twin_copy(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

/// Exact bytes a texture-to-buffer readback changes inside the full native
/// staging footprint. Offsets are relative to that footprint and to the
/// title buffer's footprint, respectively. (From AScriver/Vice-Tay a7c4396,
/// g6-vt4: before it, a readback landed its whole footprint in title memory,
/// over texels the copy never touched.)
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadBackRegion {
    pub staging_offset: usize,
    pub destination_offset: u64,
    pub row_bytes: usize,
    pub rows: usize,
    pub slices: usize,
    pub staging_row_pitch: usize,
    pub staging_slice_pitch: usize,
    pub destination_row_pitch: usize,
    pub destination_slice_pitch: usize,
    pub destination_span: usize,
}

#[cfg(windows)]
impl ReadBackRegion {
    /// Last byte touched, relative to `dst` (the first byte).
    pub(crate) fn destination_span(self) -> u64 {
        self.destination_span as u64
    }
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block).checked_mul(u64::from(self.depth))?;
        let last = u64::from(self.width).div_ceil(block).checked_mul(element)?;
        u64::from(self.row_pitch).checked_mul(lines.saturating_sub(1))?.checked_add(last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block).checked_mul(u64::from(self.depth))?.max(1);
        let row = u64::from(self.width).div_ceil(block).checked_mul(element)?;
        let pitch = row.max(1).checked_add(255)? / 256 * 256;
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch.checked_mul(lines)?, row, lines, u64::from(self.row_pitch)]))
    }

    /// Region copied from a selected native source subresource. Native copy
    /// still uses the full staging footprint and the caller's original box.
    /// Compressed texels count in source blocks; each block maps to one
    /// destination block of the same byte size (which may be one texel).
    #[cfg(windows)]
    pub(crate) fn readback_region(
        &self,
        source_format: u32,
        source_extent: [u32; 3],
        source_box: Option<[u32; 6]>,
        corner: [u32; 3],
        staging_row_pitch: u64,
        staging_size: u64,
    ) -> Option<ReadBackRegion> {
        let (source_bytes, source_block) = element(source_format)?;
        let (destination_bytes, destination_block) = element(self.format)?;
        if source_bytes != destination_bytes || self.width == 0 || self.height == 0 || self.depth == 0 {
            return None;
        }
        let [left, top, front, right, bottom, back] = source_box.unwrap_or([
            0, 0, 0, source_extent[0], source_extent[1], source_extent[2],
        ]);
        if left >= right
            || top >= bottom
            || front >= back
            || right > source_extent[0]
            || bottom > source_extent[1]
            || back > source_extent[2]
            || u64::from(left) % source_block != 0
            || u64::from(top) % source_block != 0
        {
            return None;
        }
        let [x, y, z] = corner.map(u64::from);
        if x % destination_block != 0 || y % destination_block != 0 {
            return None;
        }
        let columns = u64::from(right - left).div_ceil(source_block);
        let rows = u64::from(bottom - top).div_ceil(source_block);
        let slices = u64::from(back - front);
        let dst_rows = u64::from(self.height).div_ceil(destination_block);
        let dst_columns = u64::from(self.width).div_ceil(destination_block);
        let dst_x = x / destination_block;
        let dst_y = y / destination_block;
        if dst_x.checked_add(columns)? > dst_columns
            || dst_y.checked_add(rows)? > dst_rows
            || z.checked_add(slices)? > u64::from(self.depth)
        {
            return None;
        }
        let row_bytes = columns.checked_mul(source_bytes)?;
        let full_row = dst_columns.checked_mul(destination_bytes)?;
        let destination_row_pitch = u64::from(self.row_pitch);
        if destination_row_pitch < full_row || staging_row_pitch < full_row {
            return None;
        }
        let staging_slice_pitch = staging_row_pitch.checked_mul(dst_rows)?;
        let destination_slice_pitch = destination_row_pitch.checked_mul(dst_rows)?;
        let staging_offset = z
            .checked_mul(staging_slice_pitch)?
            .checked_add(dst_y.checked_mul(staging_row_pitch)?)?
            .checked_add(dst_x.checked_mul(destination_bytes)?)?;
        let destination_offset = z
            .checked_mul(destination_slice_pitch)?
            .checked_add(dst_y.checked_mul(destination_row_pitch)?)?
            .checked_add(dst_x.checked_mul(destination_bytes)?)?;
        let staging_span = (slices - 1)
            .checked_mul(staging_slice_pitch)?
            .checked_add((rows - 1).checked_mul(staging_row_pitch)?)?
            .checked_add(row_bytes)?;
        let destination_span = (slices - 1)
            .checked_mul(destination_slice_pitch)?
            .checked_add((rows - 1).checked_mul(destination_row_pitch)?)?
            .checked_add(row_bytes)?;
        let staging_end = staging_offset.checked_add(staging_span)?;
        let destination_end = destination_offset.checked_add(destination_span)?;
        if staging_end > staging_size || destination_end > self.bytes()? {
            return None;
        }
        usize::try_from(staging_end).ok()?;
        usize::try_from(destination_end).ok()?;
        Some(ReadBackRegion {
            staging_offset: usize::try_from(staging_offset).ok()?,
            destination_offset,
            row_bytes: usize::try_from(row_bytes).ok()?,
            rows: usize::try_from(rows).ok()?,
            slices: usize::try_from(slices).ok()?,
            staging_row_pitch: usize::try_from(staging_row_pitch).ok()?,
            staging_slice_pitch: usize::try_from(staging_slice_pitch).ok()?,
            destination_row_pitch: usize::try_from(destination_row_pitch).ok()?,
            destination_slice_pitch: usize::try_from(destination_slice_pitch).ok()?,
            destination_span: usize::try_from(destination_span).ok()?,
        })
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

#[cfg(all(test, windows))]
#[path = "resource/readback_region_tests.rs"]
mod readback_region_tests;

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// Immutable mip-zero UAV used by the ambient march pass, made only when bound.
    march_uav: std::sync::OnceLock<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap>,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Created via `ID3D12Device10::CreateCommittedResource3` with
    /// `[R32_UINT, R9G9B9E5_SHAREDEXP]` castable formats (`VICTORY_CAST_E5`).
    pub(crate) castable_e5: bool,
    /// Submission-ordered write counter incremented whenever a list writes this
    /// target/UAV texture (`VICTORY_ALIAS_SYNC`).
    pub(crate) write_epoch: std::sync::atomic::AtomicU64,
    /// Last `source.write_epoch` copied into this placed alias texture (`VICTORY_ALIAS_SYNC`).
    pub(crate) synced_epoch: std::sync::atomic::AtomicU64,
}

#[cfg(windows)]
const CASTABLE_E5_SLOTS: usize = 2048;

#[cfg(windows)]
static CASTABLE_E5_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
static CASTABLE_E5_SLOTS_ARR: [std::sync::atomic::AtomicUsize; CASTABLE_E5_SLOTS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; CASTABLE_E5_SLOTS];

#[cfg(windows)]
static CASTABLE_E5_OVERFLOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
static CASTABLE_E5_COM_FALLBACK: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
static CASTABLE_E5_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
#[inline]
fn castable_e5_hash(raw: usize) -> usize {
    ((raw as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 53) as usize
}

#[cfg(windows)]
fn castable_e5_insert(raw: usize) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if raw == 0 || raw == usize::MAX {
        return;
    }
    let _guard = CASTABLE_E5_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let start = castable_e5_hash(raw);
    let mut first_tombstone = None;
    for step in 0..CASTABLE_E5_SLOTS {
        let idx = (start + step) & (CASTABLE_E5_SLOTS - 1);
        let v = CASTABLE_E5_SLOTS_ARR[idx].load(Relaxed);
        if v == raw {
            return;
        }
        if v == 0 {
            let slot = first_tombstone.unwrap_or(idx);
            CASTABLE_E5_SLOTS_ARR[slot].store(raw, Release);
            CASTABLE_E5_COUNT.fetch_add(1, Release);
            return;
        }
        if v == usize::MAX && first_tombstone.is_none() {
            first_tombstone = Some(idx);
        }
    }
    if let Some(slot) = first_tombstone {
        CASTABLE_E5_SLOTS_ARR[slot].store(raw, Release);
        CASTABLE_E5_COUNT.fetch_add(1, Release);
        return;
    }
    if CASTABLE_E5_COM_FALLBACK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(raw)
    {
        CASTABLE_E5_OVERFLOW.fetch_add(1, Release);
        CASTABLE_E5_COUNT.fetch_add(1, Release);
    }
}

#[cfg(windows)]
fn castable_e5_remove(raw: usize) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    if raw == 0 || raw == usize::MAX {
        return;
    }
    let _guard = CASTABLE_E5_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let start = castable_e5_hash(raw);
    for step in 0..CASTABLE_E5_SLOTS {
        let idx = (start + step) & (CASTABLE_E5_SLOTS - 1);
        let v = CASTABLE_E5_SLOTS_ARR[idx].load(Relaxed);
        if v == raw {
            CASTABLE_E5_SLOTS_ARR[idx].store(usize::MAX, Release);
            CASTABLE_E5_COUNT.fetch_sub(1, Release);
            return;
        }
        if v == 0 {
            break;
        }
    }
    if CASTABLE_E5_OVERFLOW.load(Acquire) != 0
        && CASTABLE_E5_COM_FALLBACK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&raw)
    {
        CASTABLE_E5_OVERFLOW.fetch_sub(1, Release);
        CASTABLE_E5_COUNT.fetch_sub(1, Release);
    }
}

/// Fast relaxed check for whether any `VICTORY_CAST_E5` host textures are alive.
#[cfg(windows)]
#[inline]
pub(crate) fn any_castable_e5() -> bool {
    CASTABLE_E5_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// Whether raw COM pointer `raw` (`ID3D12Resource::as_raw() as usize`) was
/// created via `CreateCommittedResource3` (`VICTORY_CAST_E5`).
#[cfg(windows)]
#[inline]
pub(crate) fn is_castable_e5_raw(raw: usize) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if raw == 0 || raw == usize::MAX || !any_castable_e5() {
        return false;
    }
    let start = castable_e5_hash(raw);
    for step in 0..CASTABLE_E5_SLOTS {
        let v = CASTABLE_E5_SLOTS_ARR[(start + step) & (CASTABLE_E5_SLOTS - 1)].load(Acquire);
        if v == raw {
            return true;
        }
        if v == 0 {
            break;
        }
    }
    CASTABLE_E5_OVERFLOW.load(Relaxed) != 0
        && CASTABLE_E5_COM_FALLBACK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&raw)
}

/// Whether `R32_UINT` UAV textures are created with `R9G9B9E5_SHAREDEXP` in
/// their castable format list (`VICTORY_CAST_E5`, default ON when the adapter
/// supports relaxed format casting + `ID3D12Device10` + Enhanced Barriers; set
/// `VICTORY_CAST_E5=0` to fall back to `VICTORY_DIRECT_ALIAS_COPY` copies).
#[cfg(windows)]
pub(crate) fn cast_e5() -> bool {
    let hw_ok = || {
        crate::host::host().is_some_and(|h| h.casts_relaxed_formats && h.device10.is_some())
            && crate::host::narrow::kept()
    };
    if let Some(on) = crate::ab::pick("VICTORY_CAST_E5") {
        return on && hw_ok();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAST_E5").is_none_or(|v| v != "0")) && hw_ok()
}

/// Whether `texture` was created as castable between `R32_UINT` and
/// `R9G9B9E5_SHAREDEXP`.
#[cfg(windows)]
pub(crate) fn is_castable_e5(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    use windows::core::Interface;
    cast_e5() && is_castable_e5_raw(texture.as_raw() as usize)
}

/// Whether title resource `this` is a castable `R32_UINT <-> R9G9B9E5` target.
#[cfg(windows)]
pub(crate) fn is_castable_e5_resource(this: This) -> bool {
    !this.is_null() && cast_e5() && resource(this).host.castable_e5.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// Holds title texture `this` alive for work on a background worker thread;
/// returns `None` if `this` is not a live texture or is already being released.
#[cfg(windows)]
pub(crate) fn hold(this: This) -> Option<Held> {
    let all = textures();
    (all.contains(&(this as usize)) && crate::object::add_ref_alive(this)).then(|| Held(this))
}

/// Returns an existing `R32_UINT` UAV target at `address` with matching shape
/// when it supports zero-copy `R9G9B9E5_SHAREDEXP` SRV casting (`VICTORY_CAST_E5`).
#[cfg(windows)]
pub(crate) fn castable_e5_target(address: u64, desc: &[u32; 14]) -> Option<This> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    const DENY_SHADER_RESOURCE: u32 = 0x8;
    const R32_UINT: u32 = 42;
    if address == 0 || !cast_e5() {
        return None;
    }
    // SAFETY: 56 bytes in ResourceDesc layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER || d.sample_count > 1 || d.mip_levels == 0 || d.depth_or_array_size == 0 {
        return None;
    }
    let held = {
        let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
        let &other = targets.get(&address)?;
        let other = other as This;
        let o = resource(other);
        let matches = o.desc.dimension == d.dimension
            && o.desc.width == d.width
            && o.desc.height == d.height
            && o.desc.mip_levels == d.mip_levels
            && o.desc.depth_or_array_size == d.depth_or_array_size
            && o.desc.sample_count <= 1
            && o.desc.flags & (DEPTH | UNORDERED | DENY_SHADER_RESOURCE) == UNORDERED
            && target_format(pc_format(o.desc.format)) == R32_UINT;
        if !matches {
            return None;
        }
        if o.host.raw_texture.load(Acquire) != 0 {
            if !o.host.castable_e5.load(Acquire) {
                return None;
            }
            let now = crate::host::moment();
            if o.host.used.load(Relaxed) != now {
                o.host.used.store(now, Relaxed);
            }
            return Some(other);
        }
        if o.host.refused.load(Relaxed) || !crate::object::add_ref_alive(other) {
            return None;
        }
        Held(other)
    };
    let (host, _) = hosted(held.0, true)?;
    if !host.castable_e5 {
        return None;
    }
    static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = HITS.fetch_add(1, Relaxed) + 1;
    if n == 1 || n == 32 {
        tracing::info!(
            n,
            width = d.width,
            height = d.height,
            mips = d.mip_levels,
            layers = d.depth_or_array_size,
            "VICTORY_CAST_E5: bound R9G9B9E5 SRV directly onto castable R32_UINT target (zero alias copy)"
        );
    }
    Some(held.0)
}

/// Lock-free raw COM pointer pair `(primary_or_twin, optional_twin_plane)` for
/// GPU-writable textures (`flags & 0x7 != 0` or placed alias targets); returns
/// `None` immediately for pure title-filled read-only asset textures.
#[cfg(windows)]
pub(crate) fn writable_texture_raws(this: This) -> Option<(usize, usize)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    if fills(&r.desc) {
        if r.host.placed.load(Relaxed) {
            return placed_target_raws(r.data() as u64);
        }
        return None;
    }
    let tex = r.host.raw_texture.load(Acquire);
    if tex != 0 {
        let tw = r.host.raw_twin.load(Relaxed);
        let pl = r.host.raw_twin_plane.load(Relaxed);
        return Some((if tw != 0 { tw } else { tex }, pl));
    }
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let (host, twin) = hosted(this, true)?;
    use windows::core::Interface;
    match twin {
        Some(t) => Some((
            t.colour.texture.as_raw() as usize,
            t.plane.as_ref().map_or(0, |p| p.texture.as_raw() as usize),
        )),
        None => Some((host.texture.as_raw() as usize, 0)),
    }
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UavHazardTex {
    SkipReadOnly,
    NeedGlobal,
    Raws {
        primary: usize,
        plane: usize,
        alias_primary: usize,
        alias_plane: usize,
    },
}

#[cfg(windows)]
pub(crate) enum UavHazardRes {
    SkipReadOnly,
    NeedGlobal,
    Resources([Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>; 4], usize),
}

/// Resolves a title texture handle to all UAV-capable host `ID3D12Resource`s
/// (`primary`/colour-twin, optional twin plane, optional placed-target aliases) for
/// deferred targeted texture UAV barrier emission (`VICTORY_P8_TEX_TARGETED`).
#[cfg(windows)]
pub(crate) fn uav_hazard_texture_resources(
    list: Option<&crate::host::HostList>,
    this: This,
) -> UavHazardRes {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12Resource,
    };
    use windows::core::Interface;
    if this.is_null() {
        return UavHazardRes::NeedGlobal;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return UavHazardRes::NeedGlobal;
    }
    let mut out: [Option<ID3D12Resource>; 4] = [const { None }; 4];
    let mut len = 0usize;
    let mut push = |res: &ID3D12Resource| {
        let raw = res.as_raw();
        if out[..len]
            .iter()
            .any(|slot| slot.as_ref().is_some_and(|x| x.as_raw() == raw))
        {
            return;
        }
        if len < out.len() {
            out[len] = Some(res.clone());
            len += 1;
        }
    };
    let uav_flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    let push_placed_alias = |addr: u64,
                             out: &mut [Option<ID3D12Resource>; 4],
                             len: &mut usize|
     -> bool {
        if addr == 0 {
            return false;
        }
        let held = {
            let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
            let Some(&other) = targets.get(&addr) else {
                return false;
            };
            let other = other as This;
            if resource(other).host.refused.load(Relaxed) || !crate::object::add_ref_alive(other) {
                return false;
            }
            Held(other)
        };
        let Some((copy, twin)) = hosted(held.0, true) else {
            return false;
        };
        let mut added = false;
        let mut add = |res: &ID3D12Resource| {
            let raw = res.as_raw();
            if out[..*len]
                .iter()
                .any(|slot| slot.as_ref().is_some_and(|x| x.as_raw() == raw))
            {
                added = true;
                return;
            }
            if *len < out.len() {
                out[*len] = Some(res.clone());
                *len += 1;
                added = true;
            }
        };
        if let Some(t) = twin {
            add(&t.colour.texture);
            if let Some(p) = &t.plane
                && (p.flags() & uav_flag) != 0
            {
                add(&p.texture);
            }
        } else if (copy.flags() & uav_flag) != 0 {
            add(&copy.texture);
        }
        added
    };
    if fills(&r.desc) {
        if push_placed_alias(r.data() as u64, &mut out, &mut len) {
            return UavHazardRes::Resources(out, len);
        }
        return UavHazardRes::SkipReadOnly;
    }
    if r.host.refused.load(Relaxed) {
        return UavHazardRes::NeedGlobal;
    }
    let Some((copy, twin)) = hosted(this, true) else {
        return UavHazardRes::NeedGlobal;
    };
    if let Some(t) = twin {
        push(&t.colour.texture);
        if let Some(p) = &t.plane
            && (p.flags() & uav_flag) != 0
        {
            push(&p.texture);
        }
    } else if (copy.flags() & uav_flag) != 0 {
        if copy.castable_e5 {
            if !(crate::host::hazard::defer_dispatch_barriers_active() && crate::host::narrow::kept())
            {
                return UavHazardRes::NeedGlobal;
            }
            if let Some(list) = list {
                crate::list::ensure_state(list, this, 0x8);
            }
            crate::host::hazard::count(crate::host::hazard::Count::CastE5Targeted);
        }
        push(&copy.texture);
    }
    if (r.desc.flags & 0x4) == 0 {
        let _ = push_placed_alias(r.data() as u64, &mut out, &mut len);
    }
    if len == 0 {
        return UavHazardRes::NeedGlobal;
    }
    UavHazardRes::Resources(out, len)
}

/// Resolves a title texture handle in a barrier to raw `ID3D12Resource` pointer(s)
/// for lock-free `HazardState` latching (`VICTORY_DEFER_TEXTURE_UAV_BARRIERS`).
#[cfg(windows)]
pub(crate) fn uav_hazard_texture_raws(this: This) -> UavHazardTex {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if this.is_null() {
        return UavHazardTex::NeedGlobal;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return UavHazardTex::NeedGlobal;
    }
    if fills(&r.desc) {
        if let Some((raw, plane)) = placed_target_raws(r.data() as u64) {
            return UavHazardTex::Raws {
                primary: raw,
                plane,
                alias_primary: 0,
                alias_plane: 0,
            };
        }
        return UavHazardTex::SkipReadOnly;
    }
    let (alias_primary, alias_plane) = if (r.desc.flags & 0x4) == 0 {
        placed_target_raws(r.data() as u64).unwrap_or((0, 0))
    } else {
        (0, 0)
    };
    let tex = r.host.raw_texture.load(Acquire);
    if tex != 0 {
        let tw = r.host.raw_twin.load(Relaxed);
        let pl = r.host.raw_twin_plane.load(Relaxed);
        return UavHazardTex::Raws {
            primary: if tw != 0 { tw } else { tex },
            plane: pl,
            alias_primary,
            alias_plane,
        };
    }
    if r.host.refused.load(Relaxed) {
        return UavHazardTex::NeedGlobal;
    }
    let Some((host, twin)) = hosted(this, true) else {
        return UavHazardTex::NeedGlobal;
    };
    use windows::core::Interface;
    match twin {
        Some(t) => UavHazardTex::Raws {
            primary: t.colour.texture.as_raw() as usize,
            plane: t.plane.as_ref().map_or(0, |p| p.texture.as_raw() as usize),
            alias_primary,
            alias_plane,
        },
        None => UavHazardTex::Raws {
            primary: host.texture.as_raw() as usize,
            plane: 0,
            alias_primary,
            alias_plane,
        },
    }
}

/// Lock-free lookup of a GPU-written target texture at `address` (`TARGETS_AT`)
/// for placed SRV hazard tracking without touching `PLACED_TEXTURES`.
#[cfg(windows)]
pub(crate) fn placed_target_raws(address: u64) -> Option<(usize, usize)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if address == 0 {
        return None;
    }
    let held = {
        let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
        let &other = targets.get(&address)?;
        let other = other as This;
        let o = resource(other);
        let tex = o.host.raw_texture.load(Acquire);
        if tex != 0 {
            let tw = o.host.raw_twin.load(Relaxed);
            let pl = o.host.raw_twin_plane.load(Relaxed);
            return Some((if tw != 0 { tw } else { tex }, pl));
        }
        if o.host.refused.load(Relaxed) || !crate::object::add_ref_alive(other) {
            return None;
        }
        Held(other)
    };
    writable_texture_raws(held.0)
}

/// What a host copy was filled with last: the first level of it and the
/// byte count and hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, usize, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`placed_textures_map`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// Host copy was created with `VICTORY_CAST_E5` (`R32_UINT <-> R9G9B9E5`).
    castable_e5: std::sync::atomic::AtomicBool,
    /// Cached raw COM pointers (`ID3D12Resource::as_raw() as usize`) of `made`
    /// (`raw_texture` published with `Release` last, cleared on `made.take()`).
    raw_texture: std::sync::atomic::AtomicUsize,
    raw_twin: std::sync::atomic::AtomicUsize,
    raw_twin_plane: std::sync::atomic::AtomicUsize,
    /// Protection timestamp (`crate::host::moment`) when remade after `slot_evict`.
    slot_protected: std::sync::atomic::AtomicU64,
}

/// Since the start, with `VICTORY_TEX_PARK=1` (`crate::pool::park_on`):
/// textures the card had no room for whose whole copy was let be made (in a
/// card hole, else parked); and those that could not be ([`park_admit`]).
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) static PARK_ADMITS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether title texture `this`, which the card has no room for, may have its
/// whole host copy made now with `VICTORY_TEX_PARK=1`: one the texture pool
/// places (`crate::pool::texture`), so that what fits no card hole is parked in
/// L0 host memory and nothing falls back to a committed resource on the card.
#[cfg(windows)]
pub(crate) fn park_admit(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let ok = !this.is_null() && crate::pool::on() && {
        let r = resource(this);
        parkable(&r.desc, r.host.clear.is_some(), crate::tiles::wanted())
    };
    PARK_ADMITS[usize::from(!ok)].fetch_add(1, Relaxed);
    ok
}

/// Checks whether a placed title texture at `address` with raw descriptor words
/// `words` can be parked in `L0` when local VRAM has no room, registering its
/// lightweight CPU `Resource` entry on first sight if needed.
#[cfg(windows)]
pub(crate) fn park_admit_placed(address: u64, words: &[u32; 14]) -> bool {
    let tex = placed_known(address, words).or_else(|| texture_at(address, words));
    match tex {
        Some(t) => park_admit(t),
        None => {
            PARK_ADMITS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        }
    }
}

#[cfg(windows)]
#[allow(dead_code)]
fn parkable(desc: &ResourceDesc, clear: bool, tiles: bool) -> bool {
    fills(desc)
        && desc.sample_count <= 1
        && !clear
        && !tiles
        && footprint(desc).is_some_and(|f| f.size <= 64 << 20)
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0"))
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(windows)]
static RO_COPY_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
#[inline]
pub(crate) fn ro_copy_epoch() -> u64 {
    RO_COPY_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        r.host.raw_texture.store(0, std::sync::atomic::Ordering::Release);
        r.host.raw_twin.store(0, std::sync::atomic::Ordering::Release);
        r.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Release);
        r.host.castable_e5.store(false, std::sync::atomic::Ordering::Release);
        RO_COPY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
type TargetsAtMap = std::collections::HashMap<
    u64,
    usize,
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

#[cfg(windows)]
static TARGETS_AT: std::sync::LazyLock<std::sync::RwLock<TargetsAtMap>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(TargetsAtMap::default()));

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Read-only textures over title-mapped memory can have a sparse mip chain
/// whether the title provided a resource object or only a placed view.
/// Committed copies and textures the GPU writes retain their existing path.
#[cfg(windows)]
fn streamed_mip_levels(r: &Resource) -> Option<u32> {
    const TEXTURE_2D: u32 = 3;
    let levels = mip_count(&r.desc);
    (fills(&r.desc) && r.desc.dimension == TEXTURE_2D
        && r.desc.depth_or_array_size == 1 && levels > 1 && r.desc.sample_count <= 1
        && (r.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            || matches!(&r.backing, Backing::Address(_))))
        .then_some(levels)
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        let placed = shape_fits && r.host.placed.load(Relaxed);
        let start = r.data() as u64;
        let viewed = if placed {
            crate::descriptor::host::first_viewed(start)
        } else {
            None
        };
        let compact = placed && held_only();
        let sparse_levels = streamed_mip_levels(r).filter(|_| crate::tiles::wanted());
        let can_stream = (compact || sparse_levels.is_some()) && alias_of(this).is_none();
        // If every known view starts at a coarser level, build a compact host
        // copy first so upload-buffer footprint shrinks and shares `pool::texture`.
        let mut base = 0;
        if can_stream && compact {
            let first = r.host.wanted.load(Relaxed).min(viewed.unwrap_or(u32::MAX));
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
        }
        if can_stream
            && base == 0
            && let Some(levels) = sparse_levels
        {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let readable = texture_layout(&r.desc)
                .is_some_and(|t| t.planes.len() == 1 && !t.planes[0].layout.desc.swizzle.xor());
            let reserved = if bytes >= crate::tiles::floor() && readable {
                host_texture_as(&r.desc, r.host.state, clear, true).map(|(t, _)| t)
            } else {
                None
            };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, levels));
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        let (texture, cast_state) = match texture {
            Some(texture) => (Some(texture), None),
            None => match host_texture_as(&r.desc.from_level(base), r.host.state, clear, false) {
                Some((t, s)) => (Some(t), s),
                None => (None, None),
            },
        };
        let Some(texture) = texture else {
            r.host.refused.store(true, Relaxed);
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = cast_state
            .unwrap_or_else(|| crate::host::legal_state(&texture, crate::host::texture_state(r.host.state)));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        use windows::core::Interface;
        let raw_tex = host.texture.as_raw() as usize;
        if cast_state.is_some() {
            host.castable_e5 = true;
            castable_e5_insert(raw_tex);
            r.host.castable_e5.store(true, std::sync::atomic::Ordering::Release);
        }
        host.base = base;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
            r.host.slot_protected.store(crate::host::moment().max(1), Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        let (raw_tw, raw_tw_plane) = match &twin {
            Some(t) => (
                t.colour.texture.as_raw() as usize,
                t.plane.as_ref().map_or(0, |p| p.texture.as_raw() as usize),
            ),
            None => (0, 0),
        };
        r.host.raw_twin.store(raw_tw, Relaxed);
        r.host.raw_twin_plane.store(raw_tw_plane, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        r.host
            .raw_texture
            .store(raw_tex, std::sync::atomic::Ordering::Release);
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    texture_room(memory, || crate::pool::texture_room().saturating_add(crate::tiles::free_bytes())) != 0
}

#[cfg(windows)]
fn texture_budget_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb.saturating_mul(1 << 20))
    })
}

#[cfg(windows)]
fn texture_room(memory: Option<[u64; 4]>, reusable: impl FnOnce() -> u64) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = texture_budget_limit() {
        return limit.saturating_sub(filled);
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    match memory {
        Some([budget, used, ..]) => {
            let used = used
                .saturating_sub(reusable())
                .saturating_add(crate::shadow::card_room_kept())
                .saturating_add(targets_room_kept());
            texture_line(budget).saturating_sub(used).max(floor.saturating_sub(filled))
        }
        None => WITHOUT_BUDGET.saturating_sub(filled),
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: sized to `1.5x` the peak render-target bytes observed this
/// run (at least 256 MiB, capped at `VICTORY_CARD_ROOM_FOR_TARGETS_MB`,
/// default 3,072 MiB; setting that switch explicitly keeps a flat cap), less
/// what such copies hold now.
///
/// Once the world's render targets hold at least `(most / 4).min(1 GiB)` and
/// have not grown by 64 MiB for `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS`
/// (20,000; 0: never settles), the remaining reserve is released to `0` and
/// logged; growth of 64 MiB in a new scene restores it for another settle
/// window.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let flat = *FLAT.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_TARGETS_MB").is_some());
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    // The most the targets have held this run: what the room is sized by
    // (`targets_kept_from_peak`), unless the switch above set it flat.
    static PEAK: AtomicU64 = AtomicU64::new(0);
    let peak = PEAK.fetch_max(targets, Relaxed).max(targets);
    // The targets' bytes at their last change of 64 MiB or more, and when
    // they last grew by that much.
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = (GREW[0].load(Relaxed), GREW[1].load(Relaxed));
    let (last, since) = targets_seen(last, since, targets, now);
    GREW[0].store(last, Relaxed);
    GREW[1].store(since, Relaxed);
    let still_ms = now.saturating_sub(since);
    let settled = targets_settled(most, targets, still_ms, settle);
    static SETTLED: AtomicBool = AtomicBool::new(false);
    if settled != SETTLED.swap(settled, Relaxed) {
        let base_kept = if flat {
            most.saturating_sub(targets)
        } else {
            targets_kept_from_peak(most, targets, peak)
        };
        if settled {
            tracing::info!(
                targets_mib = targets >> 20,
                peak_mib = peak >> 20,
                released_mib = base_kept >> 20,
                settle_ms = settle,
                "render-target reserve settled; releasing reserve to texture budget"
            );
        } else {
            tracing::info!(
                targets_mib = targets >> 20,
                peak_mib = peak >> 20,
                kept_mib = base_kept >> 20,
                "render-target growth resumed; restoring render-target reserve"
            );
        }
    }
    if flat {
        targets_kept(most, targets, still_ms, settle)
    } else if settled {
        0
    } else {
        targets_kept_from_peak(most, targets, peak)
    }
}

/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(any(windows, test))]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// Whether world render targets have reached `(most / 4).min(1 GiB)` and
/// gone `settle` ms without growing by 64 MiB (`settle` 0: never settles).
#[cfg(any(windows, test))]
fn targets_settled(most: u64, targets: u64, still_ms: u64, settle: u64) -> bool {
    let world_floor = (most / 4).min(1 << 30);
    settle > 0 && most > 0 && targets >= world_floor && still_ms >= settle
}

/// What [`targets_room_kept`] keeps of a flat `most`: what the targets do not
/// hold yet, or nothing once [`targets_settled`] holds.
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if targets_settled(most, targets, still_ms, settle) {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`targets_room_kept`] keeps of `most` without the flat switch: half
/// as much again as the targets have held at their most (`peak`), and at
/// least 256 MiB, never more than `most`.
#[cfg(any(windows, test))]
fn targets_kept_from_peak(most: u64, targets: u64, peak: u64) -> u64 {
    const LEAST: u64 = 256 << 20;
    peak.saturating_add(peak / 2).max(LEAST).min(most).saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(91, |percent| percent.clamp(50, 97))
    })
}

/// The bytes of a local VRAM budget of `budget` up to which [`room`] admits
/// new game-filled host textures (before host-commit step-down).
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    budget / 100 * room_percent()
}

/// Host-commit floor (`VICTORY_TEXTURE_COMMIT_FLOOR_MB`, default `4096`; `0` disables)
/// ported from `trustno1-coder/darner` (`resource.rs`, GPL-3.0-or-later).
/// On NVIDIA/WDDM, 64 MiB VRAM texture blocks map write-combined pages into host commit;
/// when available commit drops below 4 GiB on 32 GiB RAM, the texture line steps down
/// smoothly (`256 MiB/s` max, up to 25% of VRAM budget, pausing while pool holes >= 512 MiB).
#[cfg(windows)]
fn commit_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_COMMIT_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(COMMIT_FLOOR_MB)
            << 20
    })
}

#[cfg(any(windows, test))]
const COMMIT_FLOOR_MB: u64 = 4096;
#[cfg(any(windows, test))]
const CUT_DOWN_STEP: u64 = 256 << 20;
#[cfg(any(windows, test))]
const CUT_UP_STEP: u64 = 128 << 20;
#[cfg(any(windows, test))]
const CUT_HYSTERESIS: u64 = 1 << 30;
#[cfg(any(windows, test))]
const CUT_HOLES: u64 = 2 * CUT_DOWN_STEP;

#[cfg(windows)]
static COMMIT_CUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static COMMIT_CUT_SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[derive(Clone, Copy, Debug)]
#[cfg(any(windows, test))]
struct CutInputs {
    floor: u64,
    headroom: u64,
    counted: u64,
    line: u64,
    slack: u64,
    most: u64,
    holes: u64,
}

#[cfg(any(windows, test))]
fn next_cut(cut: u64, t: CutInputs) -> u64 {
    if t.floor == 0 {
        return 0;
    }
    let cut = cut.min(t.most);
    if t.headroom >= t.floor + CUT_HYSTERESIS {
        return cut.saturating_sub(CUT_UP_STEP);
    }
    if t.headroom >= t.floor
        || t.counted > t.line.saturating_sub(cut) + t.slack
        || t.holes >= CUT_HOLES
    {
        return cut;
    }
    (cut + (t.floor - t.headroom).min(CUT_DOWN_STEP)).min(t.most)
}

#[cfg(windows)]
pub(crate) fn commit_cut() -> u64 {
    COMMIT_CUT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
pub(crate) fn texture_line(budget: u64) -> u64 {
    room_line(budget).saturating_sub(commit_cut())
}

#[cfg(windows)]
pub(crate) fn commit_cut_tick(memory: Option<[u64; 4]>) {
    use std::sync::atomic::Ordering::Relaxed;
    let floor = commit_floor();
    let Some([budget, used, ..]) = memory else { return };
    let Some(status) = crate::residency::memory_status() else {
        return;
    };
    let avail_commit = crate::residency::available_commit(&status);
    let total_commit = status.ullTotalPageFile;
    let reusable = crate::pool::texture_room().saturating_add(crate::tiles::free_bytes());
    let counted = used
        .saturating_sub(reusable)
        .saturating_add(crate::shadow::card_room_kept())
        .saturating_add(targets_room_kept());
    let line = room_line(budget);
    let inputs = CutInputs {
        floor,
        headroom: avail_commit,
        counted,
        line,
        slack: budget / 50,
        most: (budget / 4).min(line.saturating_sub(texture_floor_bytes(Some(budget)))),
        holes: crate::pool::texture_room(),
    };
    let was = COMMIT_CUT.load(Relaxed);
    let cut = next_cut(was, inputs);
    COMMIT_CUT.store(cut, Relaxed);
    if cut > 0 {
        COMMIT_CUT_SEEN[0].fetch_add(1, Relaxed);
        COMMIT_CUT_SEEN[1].fetch_max(cut, Relaxed);
    }
    static SAID_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let started_or_ended = (was == 0) != (cut == 0);
    if started_or_ended || (cut > 0 && now >= SAID_AT.load(Relaxed) + 30_000) {
        SAID_AT.store(now, Relaxed);
        tracing::info!(
            "texture line under host commit (VICTORY_TEXTURE_COMMIT_FLOOR_MB={}): {} MB down ({} MB max), line {} MB; commit left {} / {} MB; card {} / {} MB ({} MB pool holes); active {} s, peak {} MB",
            floor >> 20,
            cut >> 20,
            inputs.most >> 20,
            line.saturating_sub(cut) >> 20,
            avail_commit >> 20,
            total_commit >> 20,
            used >> 20,
            budget >> 20,
            inputs.holes >> 20,
            COMMIT_CUT_SEEN[0].load(Relaxed),
            COMMIT_CUT_SEEN[1].load(Relaxed) >> 20,
        );
    }
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_textures_map().read().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.held_bytes(), memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = first_texture_plane_layout(&desc) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(any(windows, test))]
fn sweep_batch(all: &std::collections::BTreeSet<usize>, from: usize, limit: usize) -> impl Iterator<Item = usize> + '_ {
    // The last batch can end exactly at the final address, or the
    // remaining textures can be released between passes. A cursor with
    // nothing after it starts again at the first address.
    let tail = all.range(from..);
    let batch = if from != 0 && tail.clone().next().is_none() { all.range(..) } else { tail };
    batch.take(limit).copied()
}

/// `VICTORY_TEXTURE_SOFT_MB`: past this many bytes of host copies of
/// textures the title fills, the sweep lets go of those idle
/// [`SOFT_IDLE_MS`] and more down to it ([`soft_keep`]). Unset: none.
/// Unlike `VICTORY_TEXTURE_BUDGET_MB` it never refuses a new copy.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn soft_budget() -> Option<u64> {
    static SOFT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SOFT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_SOFT_MB").ok()?.trim().parse::<u64>().ok()?;
        (mb > 0).then_some(mb << 20)
    })
}

/// Idle time of a copy that may go past the soft budget.
#[cfg(any(windows, test))]
const SOFT_IDLE_MS: u64 = 5_000;

/// Sweeps that went past the soft budget ([`soft_budget`]), since the start.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) static SOFT_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The sweep's idle time and bytes at most (`kept`) with `filled` bytes of
/// copies against a soft budget of `soft`: under it as they are; over it,
/// the copies idle [`SOFT_IDLE_MS`] go down to it at least, and what the
/// card's own rule lets go as well.
#[cfg(any(windows, test))]
fn soft_keep(filled: u64, soft: u64, kept: (u64, u64)) -> (u64, u64) {
    let (idle_ms, most) = kept;
    if filled <= soft {
        return kept;
    }
    let over = filled - soft;
    if idle_ms > SOFT_IDLE_MS {
        (SOFT_IDLE_MS, over)
    } else {
        (idle_ms, most.max(over))
    }
}

/// Idle window (1-5 s) after which placed host textures whose title pages were
/// completely unmapped are reclaimed under host memory or VRAM pressure instead
/// of staying resident for 600 s (`VICTORY_HOST_TEXTURE_SWEEP=0` disables).
#[cfg(windows)]
fn unmapped_texture_idle_ms(memory: Option<[u64; 4]>) -> Option<u64> {
    if !crate::residency::host_texture_sweep_on() {
        return None;
    }
    let host_ms = crate::residency::host_texture_idle_ms();
    let vram_ms = memory.and_then(|[budget, used, ..]| {
        if budget == 0 {
            return None;
        }
        let weighed = used.saturating_sub(crate::pool::texture_room())
            + crate::shadow::card_room_kept()
            + targets_room_kept();
        let line = budget / 100 * room_percent();
        if weighed >= line || used >= budget {
            Some(1_000)
        } else if weighed >= budget / 4 * 3 {
            Some(5_000)
        } else {
            None
        }
    });
    match (host_ms, vram_ms) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = match memory {
        // Always govern mapped textures by `vram_keep_line(..., texture_line(budget))`
        // (stepped down smoothly by `commit_cut` when host commit < 4 GiB), while
        // `unmapped_texture_idle_ms` reclaims unmapped placed textures in 1-5 s.
        // Removing `!residency::pressured()` stops 32 GiB RAM hosts (`physical <= 3 GiB`)
        // from falling into `most = u64::MAX` and evicting active world/car textures every 1-2.5 s.
        Some([budget, used, ..]) if keep => {
            let used = used
                .saturating_sub(crate::pool::texture_room().saturating_add(crate::tiles::free_bytes()))
                .saturating_add(crate::shadow::card_room_kept())
                .saturating_add(targets_room_kept());
            crate::host::vram_keep_line(budget, used, texture_line(budget))
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // Past the soft budget the copies idle for a while go down to it, as on
    // a full card; nothing is refused for it ([`room`] stands).
    let (idle_ms, most) = match soft_budget() {
        Some(soft) => {
            let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
            let kept = soft_keep(filled, soft, (idle_ms, most));
            if kept != (idle_ms, most) {
                SOFT_SWEEPS.fetch_add(1, Relaxed);
            }
            kept
        }
        None => (idle_ms, most),
    };
    // Copies of title buffers made past the card's room line
    // (`VICTORY_CARD_BUFFERS_FIRST=1`): that many bytes of the textures idle
    // longest go now, those idle a second and more.
    let wanted = room_wanted();
    let (idle_ms, most) = if wanted > 0 {
        (idle_ms.min(1_000), wanted.max(if most == u64::MAX { 0 } else { most }))
    } else {
        (idle_ms, most)
    };
    // Under host memory or VRAM pressure, placed textures whose title memory is
    // no longer mapped at all are reclaimed after 1-5 s without disturbing
    // mapped, hot textures' 600 s cache or starving VRAM `most` eviction.
    let unmapped_idle = unmapped_texture_idle_ms(memory);
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut card_bytes, mut first) = (0u64, 0u64, 0u64, None);
    let all = textures();
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| {
        std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole")
            || std::env::var_os("VICTORY_SWEEP_WHOLE").is_some_and(|v| v == "1")
    });
    // With a limit, the longest idle first. g6-vt4: of a part of the table at
    // each look, the next part at the next (as without a limit below): the
    // whole table (over 100,000 textures in the world) took 8 ms a second on
    // the submitting thread with this lock held, which every texture the title
    // makes or looks up waits for (run sweep-time-20261127-201912: average 8.0,
    // at most 13.8 ms; the card at 88-95 % of its budget, so every second).
    const AGE_PART: usize = 16384;
    static AGE_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        let (from, limit) = if whole { (0, usize::MAX) } else { (AGE_FROM.load(Relaxed), AGE_PART) };
        let mut seen = 0;
        let mut last = 0;
        for at in sweep_batch(&all, from, limit) {
            seen += 1;
            last = at;
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        if !whole {
            AGE_FROM.store(if seen == AGE_PART { last + 1 } else { 0 }, Relaxed);
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let part = if most != u64::MAX {
        if unmapped_idle.is_some() { PART } else { 0 }
    } else if whole || (idle_ms < 60_000 && unmapped_idle.is_none()) {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let began = std::time::Instant::now();
    for (from_batch, at) in sweep_batch(&all, from, part)
        .map(|at| (true, at))
        .chain(by_age.iter().map(|&(_, at)| (false, at)))
    {
        if !from_batch && card_bytes >= most {
            break;
        }
        if from_batch && card_bytes >= most && unmapped_idle.is_none() {
            break;
        }
        if from_batch {
            looked += 1;
            if part == PART {
                FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
            }
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || crate::texture::host_wrote(at) {
            continue;
        }
        let card_eligible = (!from_batch || most == u64::MAX)
            && card_bytes < most
            && crate::host::long_ago(used, idle_ms, IDLE_FRAMES);
        let unmapped_eligible = !card_eligible
            && unmapped_idle.is_some_and(|u_ms| {
                // All of the placed texture's range, not just its first page:
                // a smaller-but-mapped part would be lost with the copy. With
                // neither end committed this is two queries and no walk
                // (`texture::mapped_bytes`); a mapped first page answers at once.
                crate::host::long_ago(used, u_ms, IDLE_FRAMES)
                    && r.host.placed.load(Relaxed)
                    && footprint(&r.desc).is_some_and(|f| {
                        f.size > 0 && crate::texture::mapped_bytes(r.data().cast_const(), f.size as usize) == 0
                    })
            });
        if !card_eligible && !unmapped_eligible {
            continue;
        }
        let min_idle_ms = if card_eligible {
            idle_ms
        } else {
            unmapped_idle.unwrap_or(idle_ms)
        };
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), min_idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded"), and
                // clearing `used` keeps future sweeps from re-querying it.
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                r.host.used.store(0, Relaxed);
                r.host.raw_texture.store(0, std::sync::atomic::Ordering::Release);
                r.host.raw_twin.store(0, std::sync::atomic::Ordering::Release);
                r.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Release);
                r.host.castable_e5.store(false, std::sync::atomic::Ordering::Release);
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            let held = host.held_bytes();
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(held, Relaxed);
            went += 1;
            bytes += held;
            if card_eligible {
                card_bytes += held;
            }
            if unmapped_eligible {
                HOST_PRESSURE[0].fetch_add(1, Relaxed);
                HOST_PRESSURE[1].fetch_add(held, Relaxed);
            }
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    if wanted > 0 {
        room_given(bytes);
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAID.fetch_add(1, Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(
                wanted_mb = wanted >> 20,
                let_go_mb = bytes >> 20,
                textures = went,
                "textures let go for copies of title buffers made past the card's room line (VICTORY_CARD_BUFFERS_FIRST=1)"
            );
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    drop(all);
    reclaim_pending_tiles();
    crate::host::sweeper::slice("dead render-target reclamation");
    reclaim_dead_render_targets();
    crate::host::sweeper::slice("table-slot texture eviction");
    slot_evict(memory, idle_ms, IDLE_FRAMES);
    if went > 0 {
        RO_COPY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Bytes the card is over its room line for buffer copies made past it
/// (`VICTORY_CARD_BUFFERS_FIRST=1`): what [`let_go_idle`] is to let go.
#[cfg(windows)]
pub(crate) static ROOM_WANTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
pub(crate) fn room_wanted() -> u64 {
    ROOM_WANTED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
pub(crate) fn room_given(bytes: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let _ = ROOM_WANTED.fetch_update(Relaxed, Relaxed, |w| Some(w.saturating_sub(bytes)));
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Host copies of unmapped placed textures the sweep let go early under host
/// or VRAM pressure, and their bytes, since the start.
#[cfg(windows)]
static HOST_PRESSURE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn host_pressure_reclaimed() -> [u64; 2] {
    [
        HOST_PRESSURE[0].load(std::sync::atomic::Ordering::Relaxed),
        HOST_PRESSURE[1].load(std::sync::atomic::Ordering::Relaxed),
    ]
}

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    /// The march clamp has a fixed format and subresource. A recorded list can
    /// be submitted repeatedly, so its slot is never rewritten for another copy.
    pub(crate) fn march_uav(
        &self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ) -> windows::core::Result<&windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap> {
        use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT};
        if let Some(view) = self.march_uav.get() {
            return Ok(view);
        }
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        // SAFETY: the live texture has the clamp's RGBA16F format and allows UAVs.
        let heap: ID3D12DescriptorHeap = unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            device.CreateUnorderedAccessView(&self.texture, None::<&ID3D12Resource>, Some(&desc),
                heap.GetCPUDescriptorHandleForHeapStart());
            heap
        };
        // Concurrent first recordings may each create a heap. Only the published one is bound.
        Ok(self.march_uav.get_or_init(|| heap))
    }

    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Physical video memory held by this host texture right now: `self.bytes`
    /// for committed/pooled textures, or the mapped tile bytes for reserved
    /// (`on_demand`) textures.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.tiled.as_ref().map_or(self.bytes, crate::tiles::Tiled::given_bytes)
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            march_uav: Default::default(),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            castable_e5: false,
            write_epoch: std::sync::atomic::AtomicU64::new(1),
            synced_epoch: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            march_uav: Default::default(),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            castable_e5: false,
            write_epoch: std::sync::atomic::AtomicU64::new(1),
            synced_epoch: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(tiled) = self.tiled.as_mut() {
            let lease = tiled.take_lease();
            crate::tiles::retire_when_released(&self.texture, lease);
        }
        if self.castable_e5 {
            use windows::core::Interface;
            castable_e5_remove(self.texture.as_raw() as usize);
        }
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    placed_textures_map().read().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// Snapshot of a `View::Shader` resource's host state in one lookup (`buffer` vs
/// host `texture` vs deferred `waits`), avoiding repeated `resource()` and `made` locks.
#[cfg(windows)]
pub(crate) struct ShaderSrvState {
    pub(crate) is_buffer: bool,
    pub(crate) texture: Option<std::sync::Arc<HostTexture>>,
    pub(crate) waits: bool,
}

#[cfg(windows)]
pub(crate) fn shader_srv_state(this: This, for_draw: bool) -> ShaderSrvState {
    if this.is_null() {
        return ShaderSrvState {
            is_buffer: false,
            texture: None,
            waits: false,
        };
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return ShaderSrvState {
            is_buffer: true,
            texture: None,
            waits: false,
        };
    }
    let make = for_draw || !lazy();
    if let Some((copy, _)) = hosted(this, make) {
        return ShaderSrvState {
            is_buffer: false,
            texture: Some(copy),
            waits: false,
        };
    }
    let waits = !for_draw
        && lazy()
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed);
    ShaderSrvState {
        is_buffer: false,
        texture: None,
        waits,
    }
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Returns `(resource, Some(state))` when created via `CreateCommittedResource3`
/// as `R32_UINT <-> R9G9B9E5` castable (`VICTORY_CAST_E5`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Option<u32>)> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    // A request for a reserved mip chain must reach CreateReservedResource;
    // a pooled committed texture would allocate every level and make the
    // sparse path fall back before it can map any tiles.
    if !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some((t, None));
    }
    if !reserved && fills(desc) && crate::pool::park_on() && !room_lately() {
        // Never fall back to a committed local-VRAM resource for a streamed title
        // texture while the card is full under `VICTORY_TEX_PARK=1`; keep local
        // VRAM headroom strictly for render targets, depth, and UAVs.
        crate::pool::PARK[crate::pool::PARK_CARD_REFUSED]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    const R32_UINT: u32 = 42;
    if !reserved
        && !fills(desc)
        && d.format == R32_UINT
        && d.flags & (DEPTH | UNORDERED | DENY_SHADER_RESOURCE) == UNORDERED
        && d.sample_count <= 1
        && cast_e5()
        && let Some(device10) = &host.device10
    {
        let legal = crate::host::legal_for(d.flags, crate::host::texture_state(state));
        let (initial_layout, initial_state) = match legal {
            0 => (D3D12_BARRIER_LAYOUT_COMMON, 0),
            0x4 => (D3D12_BARRIER_LAYOUT_RENDER_TARGET, 0x4),
            0x8 => (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, 0x8),
            0x40 | 0x80 | 0xc0 => (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, 0xc0),
            0x400 => (D3D12_BARRIER_LAYOUT_COPY_DEST, 0x400),
            0x800 => (D3D12_BARRIER_LAYOUT_COPY_SOURCE, 0x800),
            _ => (D3D12_BARRIER_LAYOUT_COMMON, 0),
        };
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
            Alignment: d.alignment,
            Width: d.width,
            Height: d.height,
            DepthOrArraySize: d.depth_or_array_size,
            MipLevels: d.mip_levels,
            Format: DXGI_FORMAT(d.format as i32),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: d.sample_count,
                Quality: d.sample_quality,
            },
            Layout: D3D12_TEXTURE_LAYOUT(d.layout as i32),
            Flags: D3D12_RESOURCE_FLAGS(d.flags as i32),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        };
        let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: valid device10, description, castable formats list, and out pointer.
        let made = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                crate::host::not_resident(),
                &desc1,
                initial_layout,
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None,
                Some(&castable),
                &mut texture,
            )
        };
        match (made, texture) {
            (Ok(()), Some(t)) => {
                if let Err(e) = crate::host::resident(&host.device, &t)
                    .and_then(|()| crate::host::mapped(&host.device))
                {
                    tracing::warn!(error = %e, desc = ?d, "castable R32_UINT host texture is not resident");
                    return None;
                }
                crate::host::name(&t, || {
                    format!("texture {}x{} f42 castable(e5) flags {:#x}", d.width, d.height, d.flags)
                });
                return Some((t, Some(initial_state)));
            }
            (Err(e), _) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        error = %e,
                        desc = ?d,
                        "CreateCommittedResource3(R32_UINT/R9G9B9E5) failed; falling back to alias copy"
                    );
                });
            }
            _ => {}
        }
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture.map(|t| (t, None))
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// Tiled host textures that have unheld standard mip levels waiting out the
/// reclaim hysteresis window (`crate::tiles::Tiled::reclaim_unheld`).
#[cfg(windows)]
static PENDING_TILE_RECLAIM: std::sync::Mutex<Vec<std::sync::Weak<HostTexture>>> =
    std::sync::Mutex::new(Vec::new());

/// Sweeps [`PENDING_TILE_RECLAIM`] outside `TEXTURES` and `r.host.made` locks,
/// unmapping any standard mip levels that have stayed unheld past hysteresis.
#[cfg(windows)]
fn reclaim_pending_tiles() {
    let entries = {
        let mut queue = PENDING_TILE_RECLAIM.lock().unwrap_or_else(|e| e.into_inner());
        if queue.is_empty() {
            return;
        }
        std::mem::take(&mut *queue)
    };
    let mut keep = Vec::new();
    for weak in entries {
        let Some(host) = weak.upgrade() else {
            continue;
        };
        let Some(tiled) = &host.tiled else {
            continue;
        };
        tiled.reclaim_unheld(&host.texture);
        if tiled.finish_reclaim_sweep() {
            keep.push(weak);
        }
    }
    if !keep.is_empty() {
        PENDING_TILE_RECLAIM
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(keep);
    }
}

#[cfg(windows)]
const SUPERSEDED_IDLE_MS: u64 = 10_000;
#[cfg(windows)]
const UNMAPPED_RT_IDLE_MS: u64 = 15_000;
#[cfg(windows)]
const RT_IDLE_FRAMES: u64 = 60;
#[cfg(windows)]
const SLOT_PROTECT_MS: u64 = 60_000;
#[cfg(windows)]
const SLOT_LOOK_PART: usize = 4096;

#[cfg(windows)]
fn record_frame_ring(frame: u64, now_ms: u64, idle_ms: u64) -> Option<u64> {
    static RING: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
        ring.push_back((frame, now_ms));
    }
    while ring.len() > 120 {
        ring.pop_front();
    }
    let target = now_ms.saturating_sub(idle_ms);
    ring.iter().rev().find(|&&(_, ms)| ms <= target).map(|&(f, _)| f)
}

/// Reclaims dead render-target / UAV host copies (unmapped or superseded in
/// `TARGETS_AT`) AND unmapped placed game-filled textures still pinned by stale
/// title descriptor slots (`trustno1-coder/darner` + cursor-sliced outside
/// `TEXTURES`, GPL-3.0-or-later).
#[cfg(windows)]
fn reclaim_dead_render_targets() {
    use std::sync::atomic::Ordering::Relaxed;
    const BATCH: usize = 16_384;
    const UNMAPPED_PLACED_MS: u64 = 5_000;
    const UNMAPPED_PLACED_FRAMES: u64 = 120;
    static NEXT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let now_ms = crate::host::now_ms();
    let next = NEXT_MS.load(Relaxed);
    if now_ms < next
        || NEXT_MS
            .compare_exchange(next, now_ms.saturating_add(2_000), Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let batch: Vec<(usize, Held)> = {
        let all = textures();
        let from = CURSOR.load(Relaxed);
        let mut out = Vec::with_capacity(BATCH.min(all.len()));
        let mut seen = 0usize;
        let mut last = 0usize;
        for &at in all.range(from..).take(BATCH) {
            seen += 1;
            last = at;
            if crate::object::add_ref_alive(at as This) {
                out.push((at, Held(at as This)));
            }
        }
        CURSOR.store(
            if seen == BATCH { last.saturating_add(1) } else { 0 },
            Relaxed,
        );
        out
    };
    if batch.is_empty() {
        return;
    }
    let newest = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner()).clone();
    let mut unmapped_rts = 0u64;
    let mut superseded_rts = 0u64;
    let mut unmapped_placed = 0u64;
    let mut slot_rts = 0u64;
    let mut dead_bytes = 0u64;
    // (at, Held, raw, refs, min_idle_ms, is_filled_placed, is_superseded)
    let mut slot_candidates: Vec<(usize, Held, usize, u32, u64, bool, bool)> = Vec::new();
    for (idx, (at, held)) in batch.into_iter().enumerate() {
        if idx > 0 && idx % 2048 == 0 {
            crate::host::sweeper::slice("dead resource batch");
        }
        // SAFETY: `held` owns a live reference to `at`.
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        if used == 0 {
            continue;
        }
        let is_filled = fills(&r.desc);
        if is_filled {
            if !r.host.placed.load(Relaxed)
                || crate::texture::host_wrote(at)
                || r.host.raw_texture.load(Relaxed) == 0
                || !crate::host::long_ago(used, UNMAPPED_PLACED_MS, UNMAPPED_PLACED_FRAMES)
            {
                continue;
            }
            let is_unmapped = footprint(&r.desc).is_some_and(|f| {
                f.size > 0 && crate::texture::mapped_bytes(r.data().cast_const(), f.size as usize) == 0
            });
            if !is_unmapped {
                continue;
            }
            let Ok(made) = r.host.made.try_lock() else { continue };
            if let Some((host, _)) = made.as_ref()
                && std::sync::Arc::strong_count(host) == 1
            {
                let refs = crate::host::references(&host.texture);
                if refs > 1 {
                    let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                    drop(made);
                    slot_candidates.push((at, held, raw, refs, UNMAPPED_PLACED_MS, true, false));
                }
            }
            continue;
        }
        let data = r.data() as u64;
        if data == 0 || !crate::host::long_ago(used, SUPERSEDED_IDLE_MS, RT_IDLE_FRAMES) {
            continue;
        }
        let is_superseded = newest.get(&data).is_some_and(|&cur| cur != at);
        let idle_unmapped = crate::host::long_ago(used, UNMAPPED_RT_IDLE_MS, RT_IDLE_FRAMES);
        let is_unmapped = !is_superseded
            && idle_unmapped
            && footprint(&r.desc).is_some_and(|f| {
                f.size > 0 && crate::texture::mapped_bytes(r.data().cast_const(), f.size as usize) == 0
            });
        if !is_superseded && !is_unmapped {
            continue;
        }
        let min_idle_ms = if is_superseded { SUPERSEDED_IDLE_MS } else { UNMAPPED_RT_IDLE_MS };
        let (gone, slot_raw) = {
            let Ok(mut made) = r.host.made.try_lock() else { continue };
            let mut pinned_raw = None;
            let idle = made.as_ref().is_some_and(|(host, twin)| {
                let basic = crate::host::long_ago(r.host.used.load(Relaxed), min_idle_ms, RT_IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && twin.as_ref().is_none_or(|t| {
                        std::sync::Arc::strong_count(&t.colour) == 1
                            && crate::host::references(&t.colour.texture) == 1
                    });
                if !basic {
                    return false;
                }
                let refs = crate::host::references(&host.texture);
                if refs == 1 {
                    true
                } else {
                    pinned_raw = Some((windows::core::Interface::as_raw(&host.texture) as usize, refs));
                    false
                }
            });
            if idle {
                r.host.used.store(0, Relaxed);
                r.host.raw_texture.store(0, std::sync::atomic::Ordering::Release);
                r.host.raw_twin.store(0, std::sync::atomic::Ordering::Release);
                r.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Release);
                r.host.castable_e5.store(false, std::sync::atomic::Ordering::Release);
                (made.take(), None)
            } else {
                (None, pinned_raw)
            }
        };
        if let Some((host, twin)) = gone {
            if is_superseded {
                superseded_rts += 1;
            } else {
                unmapped_rts += 1;
            }
            dead_bytes += host.held_bytes() + twin.as_ref().map_or(0, |t| t.colour.bytes);
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        } else if let Some((raw, refs)) = slot_raw {
            slot_candidates.push((at, held, raw, refs, min_idle_ms, false, is_superseded));
        }
    }
    if !slot_candidates.is_empty() {
        let frame = crate::frame::current();
        if let Some(cutoff) = record_frame_ring(frame, now_ms, UNMAPPED_PLACED_MS) {
            let raws: std::collections::HashMap<usize, usize> =
                slot_candidates.iter().map(|&(at, _, raw, ..)| (raw, at)).collect();
            let slots = crate::descriptor::evictable_dead_rt_slots(&raws, frame, cutoff);
            crate::host::sweeper::slice("dead resource slot apply");
            for (at, held_guard, raw, refs, min_idle_ms, is_filled_placed, is_superseded) in slot_candidates {
                let Some(evict) = slots.get(&at) else { continue };
                if evict.is_empty() || refs as usize != 1 + evict.len() {
                    continue;
                }
                // SAFETY: `held_guard` keeps `at` alive.
                let r = unsafe { &*(at as *const Resource) };
                if is_filled_placed {
                    let still_unmapped = footprint(&r.desc).is_some_and(|f| {
                        f.size > 0 && crate::texture::mapped_bytes(r.data().cast_const(), f.size as usize) == 0
                    });
                    if !still_unmapped {
                        continue;
                    }
                }
                let (reset, busy) = crate::descriptor::evict_dead_rt_slots(at, raw, evict, frame, cutoff);
                if busy {
                    if reset > 0 {
                        crate::descriptor::texture_made(at);
                    }
                    continue;
                }
                let min_frames = if is_filled_placed { UNMAPPED_PLACED_FRAMES } else { RT_IDLE_FRAMES };
                let gone = {
                    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = made.as_ref().is_some_and(|(host, twin)| {
                        windows::core::Interface::as_raw(&host.texture) as usize == raw
                            && crate::host::long_ago(r.host.used.load(Relaxed), min_idle_ms, min_frames)
                            && std::sync::Arc::strong_count(host) == 1
                            && twin.as_ref().is_none_or(|t| {
                                std::sync::Arc::strong_count(&t.colour) == 1
                                    && crate::host::references(&t.colour.texture) == 1
                            })
                    });
                    if idle {
                        if is_filled_placed {
                            crate::texture::unstage(at as This);
                            r.host.wanted.store(u32::MAX, Relaxed);
                            r.host.gone.store(true, Relaxed);
                        }
                        r.host.used.store(0, Relaxed);
                        r.host.raw_texture.store(0, std::sync::atomic::Ordering::Release);
                        r.host.raw_twin.store(0, std::sync::atomic::Ordering::Release);
                        r.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Release);
                        r.host.castable_e5.store(false, std::sync::atomic::Ordering::Release);
                        made.take()
                    } else {
                        None
                    }
                };
                match gone {
                    Some((host, twin)) => {
                        let held_b = host.held_bytes();
                        if is_filled_placed {
                            unmapped_placed += 1;
                            KINDS[2].fetch_add(1, Relaxed);
                            KINDS[3].fetch_add(held_b, Relaxed);
                            HOST_PRESSURE[0].fetch_add(1, Relaxed);
                            HOST_PRESSURE[1].fetch_add(held_b, Relaxed);
                        } else if is_superseded {
                            superseded_rts += 1;
                        } else {
                            unmapped_rts += 1;
                        }
                        slot_rts += 1;
                        dead_bytes += held_b + twin.as_ref().map_or(0, |t| t.colour.bytes);
                        crate::host::retire(host);
                        if let Some(twin) = twin {
                            crate::host::retire(twin);
                        }
                    }
                    None if reset > 0 => crate::descriptor::texture_made(at),
                    None => {}
                }
                drop(held_guard);
            }
        }
    }
    if unmapped_rts + superseded_rts + unmapped_placed > 0 {
        RO_COPY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        tracing::info!(
            unmapped_rts,
            superseded_rts,
            unmapped_placed,
            slot_rts,
            freed_mb = dead_bytes >> 20,
            "reclaimed dead/unmapped slot-pinned resources"
        );
    }
}

/// Evicts cold table-pinned game-filled textures when VRAM crosses `85%` of
/// `texture_line` down to `77%` (`VICTORY_SLOT_EVICT=0` disables; default ON;
/// ported from `skornuta/victory-memory-stack` `57fb136` + `trustno1-coder/darner`,
/// GPL-3.0-or-later). Bindless-only textures are never touched so world props never
/// turn black while VRAM stays below the `room_line` spill ceiling!
#[cfg(windows)]
fn slot_evict_settings() -> Option<(u64, u64, u64)> {
    static S: std::sync::OnceLock<Option<(u64, u64, u64)>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        if std::env::var_os("VICTORY_SLOT_EVICT").is_some_and(|v| v == "0") {
            return None;
        }
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let high = num("VICTORY_SLOT_EVICT_PERCENT").unwrap_or(85).clamp(50, 97);
        let low = num("VICTORY_SLOT_EVICT_LOW_PERCENT")
            .unwrap_or(high.saturating_sub(8))
            .clamp(40, high - 1);
        let cap = num("VICTORY_SLOT_EVICT_MB").unwrap_or(384).clamp(32, 2048) << 20;
        Some((high, low, cap))
    })
}

#[cfg(windows)]
fn slot_evict_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SLOT_EVICT_KEPT").map_or(true, |v| v.trim() != "0"))
}

#[cfg(any(windows, test))]
fn slot_plan(evicting: bool, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= high {
        return (false, 0);
    }
    match used.saturating_sub(low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

#[cfg(any(windows, test))]
fn slot_plan_for_queue(
    evicting: bool,
    budget: u64,
    counted: u64,
    (high, low, cap): (u64, u64, u64),
    line: u64,
    align: bool,
) -> (bool, u64) {
    let percent = budget / 100;
    let (high, low) = if align && line > 0 {
        let high = (percent * high).min(line - 1);
        let low = (percent * low).min(high.saturating_sub(percent * 6));
        (high, low)
    } else {
        let line_pct = (line * 100 / budget.max(1)).clamp(50, 97);
        let high = high.min(line_pct);
        let low = low.min(high.saturating_sub(6).max(40));
        (percent * high, percent * low)
    };
    slot_plan(evicting, counted, high, low, cap)
}

/// Empty passes (when bindless or active table-kept textures block eviction)
/// back off for 15 s so descriptor-heap scans do not stall every second for zero gain.
#[cfg(any(windows, test))]
fn slot_evict_backoff_ms(evicted: u64, over_budget: bool) -> u64 {
    if evicted == 0 {
        15_000
    } else if over_budget {
        2_000
    } else {
        5_000
    }
}

#[cfg(windows)]
fn slot_evict(video: Option<[u64; 4]>, idle_ms: u64, frames: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static NEXT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static EVICTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let now_ms = crate::host::now_ms();
    let frame = crate::frame::current();
    let over_budget = video.is_some_and(|[budget, used, ..]| used >= budget);
    let evict_idle_ms = if over_budget {
        3_000
    } else {
        idle_ms.clamp(4_000, 15_000)
    };
    let cutoff = record_frame_ring(frame, now_ms, evict_idle_ms);
    let Some(((high_pct, low_pct, cap), [budget, used, ..])) = slot_evict_settings().zip(video) else {
        return;
    };
    if budget == 0 {
        return;
    }
    let count_kept = slot_evict_kept();
    let reusable = crate::pool::texture_room().saturating_add(crate::tiles::free_bytes());
    let counted = if count_kept {
        used.saturating_sub(reusable)
            .saturating_add(crate::shadow::card_room_kept())
            .saturating_add(targets_room_kept())
    } else {
        used.saturating_sub(reusable)
    };
    let line = texture_line(budget);
    let cap = if over_budget { cap.max(768 << 20) } else { cap };
    let align = count_kept
        && texture_budget_limit().is_none()
        && KINDS[1].load(Relaxed) + crate::tiles::given_total() >= texture_floor_bytes(Some(budget));
    let (on, need) =
        slot_plan_for_queue(EVICTING.load(Relaxed), budget, counted, (high_pct, low_pct, cap), line, align);
    EVICTING.store(on, Relaxed);
    if need == 0 || now_ms < NEXT_MS.load(Relaxed) {
        return;
    }
    let Some(cutoff) = cutoff else { return };
    let protect_ms = if over_budget { 10_000 } else { SLOT_PROTECT_MS };

    // Scan `textures()` in 4,096-entry slices so title threads never stall on `TEXTURES`.
    let mut copies: Vec<(usize, u64, u64, u32)> = Vec::new();
    let mut raws: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut from = 0usize;
    loop {
        let all = textures();
        let part: Vec<usize> = all.range(from..).take(SLOT_LOOK_PART).copied().collect();
        let next = match part.last() {
            Some(&last) if part.len() == SLOT_LOOK_PART => last.checked_add(1),
            _ => None,
        };
        for &at in &part {
            // SAFETY: `all` (`TEXTURES`) is held.
            let r = unsafe { &*(at as *const Resource) };
            // Placed world textures are 99.99% bindless (`stamp == 0`) and reclaimed
            // on unmapping / dead-SRV cleanup rather than table-slot eviction.
            if !fills(&r.desc) || r.host.placed.load(Relaxed) || crate::texture::host_wrote(at) {
                continue;
            }
            let prot = r.host.slot_protected.load(Relaxed);
            if prot != 0 && !crate::host::long_ago(prot, protect_ms, 0) {
                continue;
            }
            let stamp = r.host.used.load(Relaxed);
            if stamp == 0 || !crate::host::long_ago(stamp, evict_idle_ms, frames) {
                continue;
            }
            if r.host.raw_texture.load(Relaxed) == 0 {
                continue;
            }
            let Ok(made) = r.host.made.try_lock() else { continue };
            if let Some((host, _)) = made.as_ref()
                && std::sync::Arc::strong_count(host) == 1
            {
                let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                let refs = crate::host::references(&host.texture);
                copies.push((at, stamp & 0xffff_ffff, host.held_bytes(), refs));
                raws.insert(raw, at);
            }
        }
        drop(all);
        crate::host::sweeper::slice("slot eviction look");
        match next {
            Some(n) => from = n,
            None => break,
        }
    }
    if copies.is_empty() {
        NEXT_MS.store(now_ms.saturating_add(slot_evict_backoff_ms(0, over_budget)), Relaxed);
        return;
    }
    let (mut slot_map, kept_cnt, blocked_cnt) = crate::descriptor::evictable_slots(&raws, frame, cutoff);
    crate::host::sweeper::slice("slot eviction apply");
    let raw_of: std::collections::HashMap<usize, usize> = raws.into_iter().map(|(raw, at)| (at, raw)).collect();
    // Only take textures whose total COM reference count equals `1 + slots.len()`
    // (proving zero external/dynamic/flip references exist anywhere!).
    copies.retain(|&(at, _, _, refs)| {
        slot_map
            .get(&at)
            .is_some_and(|s| !s.is_empty() && refs as usize == 1 + s.len())
    });
    copies.sort_unstable_by_key(|&(_, used, ..)| used);
    let mut evicted_n = 0u64;
    let mut evicted_bytes = 0u64;
    for (at, _, _, _) in copies {
        if evicted_bytes >= need {
            break;
        }
        let (Some(&raw), Some(slots)) = (raw_of.get(&at), slot_map.remove(&at)) else {
            continue;
        };
        let (reset, changed) = crate::descriptor::evict_slots(at, raw, &slots, frame, cutoff);
        if changed {
            if reset > 0 {
                crate::descriptor::texture_made(at);
            }
            continue;
        }
        let outcome = {
            let all = textures();
            if !all.contains(&at) {
                None
            } else {
                // SAFETY: `all` is held and contains `at`.
                let r = unsafe { &*(at as *const Resource) };
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let idle = made.as_ref().is_some_and(|(host, _)| {
                    crate::host::long_ago(r.host.used.load(Relaxed), evict_idle_ms, frames)
                        && std::sync::Arc::strong_count(host) == 1
                        && windows::core::Interface::as_raw(&host.texture) as usize == raw
                });
                if idle {
                    crate::texture::unstage(at as This);
                    r.host.wanted.store(u32::MAX, Relaxed);
                    r.host.used.store(0, Relaxed);
                    r.host.raw_texture.store(0, std::sync::atomic::Ordering::Release);
                    r.host.raw_twin.store(0, std::sync::atomic::Ordering::Release);
                    r.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Release);
                    r.host.castable_e5.store(false, std::sync::atomic::Ordering::Release);
                    r.host.gone.store(true, Relaxed);
                    Some(made.take())
                } else {
                    Some(None)
                }
            }
        };
        match outcome {
            Some(Some((host, _))) => {
                let held = host.held_bytes();
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(held, Relaxed);
                evicted_n += 1;
                evicted_bytes += held;
                crate::host::retire(host);
            }
            Some(None) => crate::descriptor::texture_made(at),
            None => {}
        }
    }
    NEXT_MS.store(
        now_ms.saturating_add(slot_evict_backoff_ms(evicted_n, over_budget)),
        Relaxed,
    );
    if evicted_n > 0 {
        RO_COPY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        tracing::info!(
            evicted = evicted_n,
            freed_mb = evicted_bytes >> 20,
            kept_table = kept_cnt,
            blocked_bindless = blocked_cnt,
            counted_mb = counted >> 20,
            line_mb = line >> 20,
            "slot eviction reclaimed cold table-pinned textures (VICTORY_SLOT_EVICT=1)"
        );
    }
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Standard held levels get tiles only while the card has room ([`room`]);
    /// when out of room, tiny packed tail levels can still draw from existing
    /// free tiles in the tile pool.
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, first: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let allowance = texture_room(crate::host::host().and_then(|h| h.video_memory()), crate::tiles::free_bytes);
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, first, allowance);
        if tiled.try_queue_reclaim() {
            PENDING_TILE_RECLAIM
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(std::sync::Arc::downgrade(&self.0));
        }
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            castable_e5: std::sync::atomic::AtomicBool::new(false),
            raw_texture: std::sync::atomic::AtomicUsize::new(0),
            raw_twin: std::sync::atomic::AtomicUsize::new(0),
            raw_twin_plane: std::sync::atomic::AtomicUsize::new(0),
            slot_protected: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            TARGETS_AT
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.write().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        self.host.raw_texture.store(0, std::sync::atomic::Ordering::Relaxed);
        self.host.raw_twin.store(0, std::sync::atomic::Ordering::Relaxed);
        self.host.raw_twin_plane.store(0, std::sync::atomic::Ordering::Relaxed);
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            RO_COPY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use
/// (provenance: ToLIManl/VIctory-Hydra#23 01d93eaa1, justadudeinbulgaria, GPL-3.0-or-later).
#[cfg(windows)]
type PlacedTextureMap = std::collections::HashMap<
    (u64, [u32; 14]),
    usize,
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

#[cfg(windows)]
fn placed_textures_map() -> &'static std::sync::RwLock<PlacedTextureMap> {
    static MAP: std::sync::OnceLock<std::sync::RwLock<PlacedTextureMap>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| std::sync::RwLock::new(PlacedTextureMap::default()))
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: nothing outside `copystat` (itself diagnostics-only) consumes
/// [`placed_filler_twins`], so a build without that feature carries
/// neither this set nor its own mutex, nor the per-call tracking in
/// [`texture_at`] that would otherwise take it on every placed-texture
/// lookup, hit or not.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds
/// only; see [`PLACED_RAW`].
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// buffers, multi-plane textures, and layouts we cannot address.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [mut plane]: [_; 1] = t.planes.try_into().ok()?;
    let at = r.data() as usize;
    const R32_FLOAT: u32 = 41;
    if r.desc.format == R32_FLOAT && at.is_multiple_of(65536) {
        use victory_formats::texture::RenderPipeConfig;
        let pipes = match crate::console::current() {
            crate::console::Console::SeriesS => RenderPipeConfig::Pipes8Packers4,
            crate::console::Console::SeriesX => RenderPipeConfig::Pipes32Packers8,
        };
        plane.layout.configure_render_xor(pipes);
    }
    if !plane.layout.addressable() {
        // Recording and waiting for a GPU copy cannot produce a CPU-visible
        // plane if the console's address equation is unavailable.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(width = r.desc.width, height = r.desc.height,
            format = r.desc.format, swizzle = plane.layout.desc.swizzle.0,
            "water readback skipped before GPU copy: unsupported console layout"));
        return None;
    }
    Some((plane.layout, at, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_textures_map().read().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    made_copy(resource)?
        .holds
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .map(|(first, _, hash)| (first, hash))
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Only the diagnostics-only filler-twins tracking below reads `raw`;
    // the functional cache key is `key` alone.
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    // Per-thread L2-resident direct-mapped cache (2,048 entries = 144 KB) so
    // `victory-list-*` and `sync_heaps` threads resolve repeated placed textures
    // without contending on the global `PLACED_TEXTURES` mutex.
    const RECENT_CAP: usize = 2048;
    type RecentEntry = (u64, [u32; 14], usize);
    thread_local! {
        static RECENT: std::cell::RefCell<Option<Box<[RecentEntry]>>> =
            const { std::cell::RefCell::new(None) };
    }
    let recent_slot = ((address >> 8)
        ^ (address >> 19)
        ^ (u64::from(desc[4]) << 3)
        ^ u64::from(desc[8])) as usize
        & (RECENT_CAP - 1);
    #[cfg(not(feature = "diagnostics"))]
    {
        let cached = RECENT.with(|cell| {
            let borrow = cell.borrow();
            borrow.as_ref().and_then(|arr| {
                let e = &arr[recent_slot];
                (e.0 == address && e.1 == *desc && e.2 != 0).then_some(e.2 as This)
            })
        });
        if let Some(object) = cached {
            return Some(object);
        }
    }
    #[cfg(feature = "diagnostics")]
    if raw == key {
        let cached = RECENT.with(|cell| {
            let borrow = cell.borrow();
            borrow.as_ref().and_then(|arr| {
                let e = &arr[recent_slot];
                (e.0 == address && e.1 == *desc && e.2 != 0).then_some(e.2 as This)
            })
        });
        if let Some(object) = cached {
            return Some(object);
        }
    }
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only: without
    // that feature this whole block -- its mutex, its set, and its O(seen
    // so far at this address) scan on every new raw description -- does
    // not exist, not just "does nothing"; see `PLACED_RAW`.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    // Fast read-lock O(1) hit path (unconditional across diagnostics and release):
    // avoids exclusive lock contention on placed-texture lookups once created
    // (provenance: ToLIManl/VIctory-Hydra#23 01d93eaa1, justadudeinbulgaria, GPL-3.0-or-later).
    {
        let map = placed_textures_map().read().unwrap_or_else(|e| e.into_inner());
        if let Some(&r) = map.get(&(address, *desc)) {
            drop(map);
            RECENT.with(|cell| {
                let mut borrow = cell.borrow_mut();
                let arr = borrow.get_or_insert_with(|| {
                    vec![(0u64, [0u32; 14], 0usize); RECENT_CAP].into_boxed_slice()
                });
                arr[recent_slot] = (address, *desc, r);
            });
            return Some(r as This);
        }
    }
    let mut map = placed_textures_map().write().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        drop(map);
        RECENT.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let arr = borrow.get_or_insert_with(|| {
                vec![(0u64, [0u32; 14], 0usize); RECENT_CAP].into_boxed_slice()
            });
            arr[recent_slot] = (address, *desc, r);
        });
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Release);
    drop(map);
    RECENT.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let arr = borrow.get_or_insert_with(|| {
            vec![(0u64, [0u32; 14], 0usize); RECENT_CAP].into_boxed_slice()
        });
        arr[recent_slot] = (address, *desc, out as usize);
    });
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "real GPU integration; run with VICTORY_LEVELS_ON_DEMAND=1"]
    fn address_backed_readonly_texture_keeps_unmapped_mips_unallocated() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RESERVE, MEM_COMMIT, MEM_RELEASE, PAGE_READWRITE};
        assert!(crate::tiles::wanted(), "requires sparse texture support and VICTORY_LEVELS_ON_DEMAND=1");
        for (levels, all_mapped, flags) in [(12, false, 0), (0, false, 0), (12, true, 0), (12, false, 4)] {
            let mut desc = texture(2048, 2048, 28, levels);
            desc.flags = flags;
            let size = footprint(&desc).unwrap().size as usize;
            // Only the tail is mapped, as with a streamed console texture.
            let address = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) };
            assert!(!address.is_null());
            struct Pages(*mut std::ffi::c_void);
            impl Drop for Pages { fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } } }
            let _pages = Pages(address);
            let mapped = if all_mapped { size } else { 65536 };
            assert!(!unsafe { VirtualAlloc(address, mapped, MEM_COMMIT, PAGE_READWRITE) }.is_null());
            unsafe { std::ptr::write_bytes(address.cast::<u8>(), 0x5a, mapped); }
            let mut title = std::ptr::null();
            assert_eq!(create_at_address(std::ptr::null(), address as u64, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut title), S_OK);
            struct Object(This);
            impl Drop for Object { fn drop(&mut self) { crate::object::release(self.0); } }
            let _title = Object(title);
            let r = resource(title);
            assert!(!r.host.placed.load(std::sync::atomic::Ordering::Relaxed), "ordinary title resource object");
            assert_eq!(streamed_mip_levels(r), if flags == 0 { Some(12) } else { None });
            let host = host_resource(title).unwrap();
            let of = unsafe { host.GetDesc() };
            assert_eq!(of.MipLevels, 12);
            assert_eq!((of.Width, of.Height), (2048, 2048));
            let made = r.host.made.lock().unwrap();
            if all_mapped || flags != 0 {
                assert_eq!(of.Layout, D3D12_TEXTURE_LAYOUT_UNKNOWN);
                assert!(made.as_ref().unwrap().0.tiled.is_none(), "fully mapped and GPU-written textures retain their original allocation path");
                continue;
            }
            assert_eq!(of.Layout, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
            let held = made.as_ref().unwrap().0.clone();
            drop(made);
            let tiled = held.tiled.as_ref().expect("reserved mip chain");
            assert_eq!(tiled.given_bytes(), 0, "unmapped mip levels consume no physical tiles");
            let gpu = crate::host::host().unwrap();
            let list = gpu.new_list().unwrap();
            crate::texture::upload(&list, title, host);
            list.close();
            gpu.execute_sync_internal(&list);
            assert!(tiled.given_bytes() > 0, "mapped tail is uploaded and given physical tiles: mips={levels}");
            assert!(tiled.given_bytes() < size as u64, "unmapped large levels still consume no tiles after upload");
            unsafe { assert!(gpu.device.GetDeviceRemovedReason().is_ok()); }
        }
    }

    #[test]
    #[cfg(windows)]
    fn water_readback_requires_an_addressable_console_plane() {
        for (swizzle, bias, supported) in [(0x105, 0, true), (0x11b, 0, true),
            (0x11b, 256, false), (0x119, 0, false)] {
            let desc = ResourceDesc { layout: swizzle, flags: 4, ..texture(256, 256, 41, 1) };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 65536 + bias];
            let at = (memory.as_ptr() as usize).next_multiple_of(65536) + bias;
            let mut r = std::ptr::null();
            assert_eq!(create_at_address(std::ptr::null(), at as u64, &desc, 0,
                std::ptr::null(), &PAGEABLE_IIDS[0], &mut r), object::S_OK);
            let destination = title_texture(r).map(|(_, base, extent)| (base, extent));
            assert_eq!(destination, supported.then_some((at, bytes)));
            assert_eq!(resource_release(r), 0);
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.barriers(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// A UAV barrier the title records on a depth-stencil texture is on both
    /// of its twins: the tiled lighting writes its material classes through
    /// unordered access to the depth plane's twin, and the mask to the
    /// stencil plane's. Left on the stencil plane's alone, nothing waits for
    /// the classes: the next pass reads them while they are still being written.
    /// (Provenance: KyleS98/VIctory-Neo d533ce6 / Corgansm/victory-corgi 485a82309, GPL-3.0-or-later.)
    #[cfg(windows)]
    #[test]
    fn a_uav_barrier_on_a_depth_stencil_texture_waits_for_both_plane_twins() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host;
        let null = std::ptr::null();
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                0x10,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let Some(stencil) = twin_resource(depth) else {
            return; // these twins are turned off
        };
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        let targets = crate::list::uav_barrier_targets(depth);
        assert_eq!(targets.len(), 2, "not both plane twins waited for: {targets:?}");
        use windows::core::Interface;
        assert!(
            targets.contains(&(stencil.as_raw() as usize)),
            "the stencil plane's twin is not waited for"
        );
        assert!(
            targets.contains(&(plane.as_raw() as usize)),
            "the depth plane's twin is not waited for"
        );
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn idle_sweep_restarts_after_a_full_last_batch() {
        let all = std::collections::BTreeSet::from([1, 3, 5, 7]);
        assert_eq!(super::sweep_batch(&all, 0, 2).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(super::sweep_batch(&all, 4, 2).collect::<Vec<_>>(), [5, 7]);
        assert_eq!(super::sweep_batch(&all, 8, 2).collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn idle_sweep_restarts_if_the_remaining_textures_were_released() {
        let mut all = std::collections::BTreeSet::from([1, 3, 5]);
        assert_eq!(super::sweep_batch(&all, 0, 2).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(super::sweep_batch(&all, 4, 2).collect::<Vec<_>>(), [5]);
        all.remove(&5);
        assert_eq!(super::sweep_batch(&all, 4, 2).collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    #[test]
    fn room_for_targets_is_sized_by_peak_and_given_up_once_settled() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // Series S / 720p profile: targets stay at 390 MB, keeping 195 MB (1.5x peak - targets).
        assert_eq!(targets_kept_from_peak(most, 390 * MIB, 390 * MIB), 195 * MIB);
        assert_eq!(targets_kept_from_peak(most, 650 * MIB, 650 * MIB), 325 * MIB);
        assert_eq!(targets_kept_from_peak(most, 2900 * MIB, 2900 * MIB), 172 * MIB);
        assert_eq!(targets_kept_from_peak(most, 0, 2900 * MIB), most);
        assert_eq!(targets_kept_from_peak(most, 0, 0), 256 * MIB);

        // Before the world (< (most / 4).min(1 GiB) = 768 MiB): never settles prematurely.
        assert!(!targets_settled(most, 652 * MIB, 300_000, 20_000));
        assert_eq!(targets_kept(most, 652 * MIB, 300_000, 20_000), 2420 * MIB);
        // World render targets at DLSS / 1080p / 1440p (>= 768 MiB) settle after 20 s.
        assert_eq!(targets_kept(most, 1185 * MIB, 25_000, 20_000), 0);
        assert_eq!(targets_kept(most, 2083 * MIB, 5_000, 20_000), 989 * MIB);
        assert_eq!(targets_kept(most, 2432 * MIB, 20_000, 20_000), 0);
        assert_eq!(targets_kept(most, 2432 * MIB, 600_000, 0), 640 * MIB);

        // Growth of 64 MiB restarts the settle clock; smaller jitter does not.
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2050 * MIB, 9_000), (2000 * MIB, 1_000));
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2064 * MIB, 9_000), (2064 * MIB, 9_000));
        let (last, since) = targets_seen(2400 * MIB, 1_000, 1000 * MIB, 9_000);
        assert_eq!((last, since), (1000 * MIB, 1_000));
        assert_eq!(targets_seen(last, since, 2400 * MIB, 30_000), (2400 * MIB, 30_000));
    }

    #[test]
    fn past_the_soft_budget_idle_copies_go_down_to_it() {
        let gb = 1u64 << 30;
        assert_eq!(soft_keep(6 * gb, 7 * gb, (600_000, u64::MAX)), (600_000, u64::MAX));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (600_000, u64::MAX)), (SOFT_IDLE_MS, 2 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (1_500, 3 * gb)), (1_500, 3 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (5_000, gb)), (5_000, 2 * gb));
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[cfg(windows)]
    #[test]
    fn alias_sync_skips_redundant_copies_in_list_and_across_lists() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return;
        };
        static TITLE_BYTES: [u8; 4096] = [0; 4096];
        let address = TITLE_BYTES.as_ptr() as u64;
        let mut target_desc = texture(4, 4, 42, 1);
        target_desc.flags = 0x4; // UNORDERED R32_UINT
        let mut writer: This = std::ptr::null();
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                address,
                &target_desc,
                0x8,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut writer,
            ),
            S_OK
        );
        let rgb9e5_res = [3u32, 0, 0, 0, 4, 0, 4, 0x1_0001, 67, 1, 0, 0, 0, 0];
        let placed = texture_at(address, &rgb9e5_res).unwrap();
        assert_eq!(alias_of(placed), Some(writer));

        let writer_tex = host_resource(writer).unwrap();
        let placed_tex = host_resource(placed).unwrap();
        let (upload, up_ptr) = host.upload_buffer(1024).unwrap();
        let readback = host.read_back_buffer(1024).unwrap();
        let pattern1 = 0x7901_0100u32;
        let pattern2 = 0x7c40_8210u32;
        unsafe { std::slice::from_raw_parts_mut(up_ptr.cast::<u32>(), 256).fill(pattern1) };

        let buf_loc = |buf: &ID3D12Resource, format| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(buf) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let tex_loc = |t: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(t) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        for s in &crate::texture::ALIAS_STATS {
            s.store(0, Relaxed);
        }

        // List 1: writes `writer`, then reads `placed` 3 times in-list -> 1 inline copy, 2 skipped in-list.
        let list1 = host.new_list().unwrap();
        crate::list::ensure_state(&list1, writer, 0x400);
        unsafe {
            list1.list.CopyTextureRegion(
                &tex_loc(writer_tex),
                0,
                0,
                0,
                &buf_loc(&upload, DXGI_FORMAT_R32_UINT),
                None,
            );
        }
        assert!(crate::texture::alias(&list1, placed, writer));
        crate::list::ensure_state(&list1, placed, 0xc0);
        assert!(crate::texture::alias(&list1, placed, writer));
        assert!(crate::texture::alias(&list1, placed, writer));
        list1.close();

        // List 2: reads `placed` without `writer` changing -> 0 prelude copies, 1 skipped across lists!
        let list2 = host.new_list().unwrap();
        assert!(crate::texture::alias(&list2, placed, writer));
        crate::list::ensure_state(&list2, placed, 0x800);
        unsafe {
            list2.list.CopyTextureRegion(
                &buf_loc(&readback, DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
                0,
                0,
                0,
                &tex_loc(placed_tex),
                None,
            );
        }
        list2.close();
        host.execute(&[&list1, &list2]);

        let got1 = unsafe {
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let w = *ptr.cast::<u32>();
            readback.Unmap(0, None);
            w
        };
        assert_eq!(got1, pattern1);
        assert_eq!(crate::texture::ALIAS_STATS[0].load(Relaxed), 1, "expected 1 inline copy");
        assert_eq!(crate::texture::ALIAS_STATS[1].load(Relaxed), 0, "expected 0 prelude copies");
        assert_eq!(crate::texture::ALIAS_STATS[2].load(Relaxed), 2, "expected 2 in-list skips");
        assert_eq!(crate::texture::ALIAS_STATS[3].load(Relaxed), 1, "expected 1 cross-list skip");

        // List 3 writes `writer` (no alias read); List 4 reads `placed` -> 1 prelude copy!
        unsafe { std::slice::from_raw_parts_mut(up_ptr.cast::<u32>(), 256).fill(pattern2) };
        let list3 = host.new_list().unwrap();
        crate::list::ensure_state(&list3, writer, 0x400);
        unsafe {
            list3.list.CopyTextureRegion(
                &tex_loc(writer_tex),
                0,
                0,
                0,
                &buf_loc(&upload, DXGI_FORMAT_R32_UINT),
                None,
            );
        }
        list3.close();

        let list4 = host.new_list().unwrap();
        assert!(crate::texture::alias(&list4, placed, writer));
        crate::list::ensure_state(&list4, placed, 0x800);
        unsafe {
            list4.list.CopyTextureRegion(
                &buf_loc(&readback, DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
                0,
                0,
                0,
                &tex_loc(placed_tex),
                None,
            );
        }
        list4.close();
        host.execute(&[&list3, &list4]);

        let got2 = unsafe {
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let w = *ptr.cast::<u32>();
            readback.Unmap(0, None);
            w
        };
        assert_eq!(got2, pattern2, "prelude copy must update placed after cross-list write");
        assert_eq!(crate::texture::ALIAS_STATS[1].load(Relaxed), 1, "expected 1 prelude copy");
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(resource_release(writer), 0);
    }

    #[cfg(windows)]
    #[test]
    fn castable_e5_lockfree_table_handles_collisions_and_tombstones() {
        let base = 0x7ff0_1234_0000usize;
        let bucket = castable_e5_hash(base);
        let mut colliding = vec![base];
        let mut candidate = base + 8;
        while colliding.len() < 4 {
            if castable_e5_hash(candidate) == bucket {
                colliding.push(candidate);
            }
            candidate += 8;
        }
        for &ptr in &colliding {
            castable_e5_insert(ptr);
        }
        for &ptr in &colliding {
            assert!(is_castable_e5_raw(ptr));
        }
        castable_e5_remove(colliding[1]);
        assert!(!is_castable_e5_raw(colliding[1]));
        assert!(is_castable_e5_raw(colliding[2]));
        assert!(is_castable_e5_raw(colliding[3]));
        castable_e5_insert(colliding[1]);
        assert!(is_castable_e5_raw(colliding[1]));
        for &ptr in &colliding {
            castable_e5_remove(ptr);
            assert!(!is_castable_e5_raw(ptr));
        }
    }

    #[test]
    fn commit_cut_steps_down_under_floor_pauses_on_holes_and_recovers() {
        let base = CutInputs {
            floor: 4096 << 20,
            headroom: 2048 << 20,
            counted: 9000 << 20,
            line: 9600 << 20,
            slack: 200 << 20,
            most: 2400 << 20,
            holes: 128 << 20,
        };
        let c1 = next_cut(0, base);
        assert_eq!(c1, 256 << 20);
        // Pauses when texture-pool holes >= 512 MiB:
        let c2 = next_cut(c1, CutInputs { holes: 512 << 20, ..base });
        assert_eq!(c2, c1);
        // Recovers by 128 MiB/s once headroom >= floor + 1 GiB:
        let c3 = next_cut(c1, CutInputs { headroom: 5500 << 20, ..base });
        assert_eq!(c3, 128 << 20);
    }

    #[test]
    fn slot_evict_plan_and_empty_pass_backoff() {
        assert_eq!(slot_evict_backoff_ms(0, false), 15_000);
        assert_eq!(slot_evict_backoff_ms(0, true), 15_000);
        assert_eq!(slot_evict_backoff_ms(4, true), 2_000);
        assert_eq!(slot_evict_backoff_ms(4, false), 5_000);

        let budget = 8000 << 20;
        let line = 5272 << 20;
        // Aligned queue plan triggers before the queue's byte line when kept reserves push `counted` above `line - 1`.
        let (on, need) = slot_plan_for_queue(false, budget, 5365 << 20, (85, 77, 384 << 20), line, true);
        assert!(on);
        assert_eq!(need, 384 << 20);
    }
}

#[cfg(all(test, windows))]
mod march_view_tests;
