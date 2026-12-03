//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target / SRV formats: D3D12 cannot blend into them.
pub(crate) fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// `blend` as the host takes it: blending off on integer render targets and
/// on targets past slot 0 when dual-source blending is active or a second-source
/// factor is named, while preserving shared logic ops on all-integer targets.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let active = &targets.RTFormats[..count];
    let integer = |i: usize| i < count && integer_format(targets.RTFormats[i]);
    let any_integer = active.iter().enumerate().any(|(i, _)| integer(i));
    let any_blendable = active
        .iter()
        .enumerate()
        .any(|(i, &f)| f != DXGI_FORMAT_UNKNOWN && !integer(i));
    let second = |rt: &D3D12_RENDER_TARGET_BLEND_DESC| {
        [rt.SrcBlend, rt.DestBlend, rt.SrcBlendAlpha, rt.DestBlendAlpha]
            .iter()
            .any(|b| (D3D12_BLEND_SRC1_COLOR.0..=D3D12_BLEND_INV_SRC1_ALPHA.0).contains(&b.0))
    };
    let reset_blend = |rt: &mut D3D12_RENDER_TARGET_BLEND_DESC| {
        rt.BlendEnable = false.into();
        (rt.SrcBlend, rt.DestBlend, rt.BlendOp) =
            (D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD);
        (rt.SrcBlendAlpha, rt.DestBlendAlpha, rt.BlendOpAlpha) =
            (rt.SrcBlend, rt.DestBlend, rt.BlendOp);
    };
    let first = blend.RenderTarget[0];
    let first_on = first.BlendEnable.as_bool() || first.LogicOpEnable.as_bool();
    let shared_dual_mrt =
        !blend.IndependentBlendEnable.as_bool() && first.BlendEnable.as_bool() && second(&first) && count > 1;
    let mut host = *blend;

    if (!host.IndependentBlendEnable.as_bool() && any_integer && any_blendable && first_on)
        || shared_dual_mrt
    {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [first; 8];
    } else if !host.IndependentBlendEnable.as_bool() && any_integer && !any_blendable {
        reset_blend(&mut host.RenderTarget[0]);
    }

    let dual = host.RenderTarget[0].BlendEnable.as_bool() && second(&host.RenderTarget[0]);
    if host.IndependentBlendEnable.as_bool() {
        for target in &mut host.RenderTarget {
            target.LogicOpEnable = false.into();
        }
        for (i, target) in host.RenderTarget.iter_mut().enumerate() {
            let inactive = i >= count || targets.RTFormats[i] == DXGI_FORMAT_UNKNOWN;
            if inactive || integer(i) || (i > 0 && (dual || second(target))) {
                reset_blend(target);
            }
        }
    }
    host
}

impl GraphicsState {
    /// Whether the draws are a pass over the screen: no vertex input, no
    /// depth or stencil, a target. Such passes fill tables once; their shaders
    /// are few. (After Belobug/VIctory-Belobug-AMD 18e57db8.)
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool() && !self.depth.StencilEnable.as_bool())
            && self.targets.NumRenderTargets > 0
            && self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    let count = (self.targets.NumRenderTargets as usize).min(8);
                    self.targets.NumRenderTargets = count as u32;
                    for (i, f) in self.targets.RTFormats.iter_mut().enumerate() {
                        if i < count {
                            f.0 = crate::resource::target_format(crate::resource::pc_format(
                                f.0 as u32,
                            )) as i32;
                        } else {
                            *f = DXGI_FORMAT_UNKNOWN;
                        }
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// The state of a pipeline the console's driver compiled ahead (device
    /// method 0x1c8), from its packed `state` and `layout` blocks.
    #[allow(dead_code)]
    pub(crate) fn from_console(state: &[u8], layout: &[u8]) -> Option<GraphicsState> {
        let st = |at: usize| {
            state
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap_or_default()))
        };
        let ly = |at: usize| {
            layout
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap_or_default()))
        };
        let mut g = GraphicsState::default();
        let known = |f: u32| {
            let ok = f <= 132;
            if !ok {
                tracing::warn!(format = f, "a precompiled pipeline names no known format: refused");
            }
            ok
        };
        let targets = 8;
        let mut count = 0;
        for i in 0..targets {
            let f = u32::from(*layout.get(0x10 + i as usize)?);
            if !known(f) {
                return None;
            }
            if f != 0 {
                g.targets.RTFormats[i as usize] =
                    DXGI_FORMAT(crate::resource::target_format(crate::resource::pc_format(f)) as i32);
                count = i + 1;
            }
        }
        g.targets.NumRenderTargets = count;
        g.sample_mask = ly(0x1c)?;
        let packed = ly(0x24)?;
        let depth_format = packed & 0xff;
        if !known(depth_format) || (packed >> 16) & 0xf > 4 {
            return None;
        }
        g.depth_format = DXGI_FORMAT(crate::resource::pc_format(depth_format) as i32);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(((packed >> 16) & 0xf) as i32);
        g.samples = DXGI_SAMPLE_DESC {
            Count: ly(0x28)?.max(1),
            Quality: ly(0x2c)?,
        };
        let elements = ly(0x4c)?.min(32) as usize;
        let mut at = 0x50;
        let mut raw = Vec::new();
        for _ in 0..elements {
            let len = ly(at)? as usize;
            let name = layout.get(at + 4..at + 4 + len)?;
            let name = CStr::from_bytes_until_nul(name).ok()?.to_owned();
            at += 4 + len;
            let f: Vec<u32> = (0..6).map(|k| ly(at + 4 * k)).collect::<Option<_>>()?;
            at += 24;
            if !known(f[1]) || f[4] > 1 {
                return None;
            }
            raw.push((name, f));
        }
        g.names = raw.iter().map(|(n, _)| n.clone()).collect();
        g.inputs = raw
            .iter()
            .zip(&g.names)
            .map(|((_, f), name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
        let b8 = st(0xb8)?;
        let depth = match b8 {
            b8 if b8 & 2 != 0 => b8 & 0x76,
            b8 => {
                let d = st(0x0c)?;
                let d = if d & 4 != 0 { d | 2 } else { d };
                if d & 0x70 == 0 { d | (b8 & 0x70) } else { d }
            }
        };
        let func = D3D12_COMPARISON_FUNC(((depth >> 4) & 7) as i32 + 1);
        g.depth.DepthEnable = (depth & 2 != 0 && depth_format != 0).into();
        g.depth.DepthWriteMask = if depth & 4 != 0 {
            D3D12_DEPTH_WRITE_MASK_ALL
        } else {
            D3D12_DEPTH_WRITE_MASK_ZERO
        };
        g.depth.DepthFunc = func;
        let control = st(0xb8)?;
        let ops = st(0xbc)?;
        let masks = st(0xc0)?;
        let stencil_op = |n: u32| {
            D3D12_STENCIL_OP(match n & 0xf {
                1 => 2,
                2 | 3 | 4 => 3,
                5 => 4,
                6 => 5,
                7 => 6,
                8 => 7,
                9 => 8,
                _ => 1,
            })
        };
        let face = |func: u32, ops: u32| D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: stencil_op(ops),
            StencilPassOp: stencil_op(ops >> 4),
            StencilDepthFailOp: stencil_op(ops >> 8),
            StencilFunc: D3D12_COMPARISON_FUNC((func & 7) as i32 + 1),
        };
        g.depth.StencilEnable = (control & 1 != 0 && depth_format != 0).into();
        g.depth.StencilReadMask = ((masks >> 8) & 0xff) as u8;
        g.depth.StencilWriteMask = ((masks >> 16) & 0xff) as u8;
        g.depth.FrontFace = face(control >> 8, ops);
        g.depth.BackFace = if control & 1 << 7 != 0 {
            face(control >> 20, ops >> 12)
        } else {
            g.depth.FrontFace
        };
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        let mask = st(0x78)?;
        let colour = (st(0x7c)? >> 4) & 7 != 0;
        for (i, rt) in g.blend.RenderTarget.iter_mut().enumerate() {
            let c = st(0xd0 + 4 * i)?;
            let factor = |n: u32| {
                D3D12_BLEND(match n {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    3 => 4,
                    4 => 5,
                    5 => 6,
                    6 => 7,
                    7 => 8,
                    8 => 9,
                    9 => 10,
                    10 => 11,
                    13 => 14,
                    14 => 15,
                    15 => 16,
                    16 => 17,
                    17 => 18,
                    18 => 19,
                    19 => 14,
                    20 => 15,
                    _ => 2,
                })
            };
            let op = |n: u32| {
                D3D12_BLEND_OP(match n {
                    1 => 2,
                    2 => 4,
                    3 => 5,
                    4 => 3,
                    _ => 1,
                })
            };
            rt.BlendEnable = (c & 1 << 30 != 0).into();
            rt.SrcBlend = factor(c & 0x1f);
            rt.BlendOp = op((c >> 5) & 7);
            rt.DestBlend = factor((c >> 8) & 0x1f);
            if c & 1 << 29 != 0 {
                rt.SrcBlendAlpha = factor((c >> 16) & 0x1f);
                rt.BlendOpAlpha = op((c >> 21) & 7);
                rt.DestBlendAlpha = factor((c >> 24) & 0x1f);
            } else {
                (rt.SrcBlendAlpha, rt.BlendOpAlpha, rt.DestBlendAlpha) =
                    (rt.SrcBlend, rt.BlendOp, rt.DestBlend);
            }
            rt.RenderTargetWriteMask = if colour { ((mask >> (4 * i)) & 0xf) as u8 } else { 0 };
        }
        g.blend.IndependentBlendEnable = true.into();
        Some(g)
    }

    /// The same state for the console's rectangles: the host pipeline made
    /// from it gets the geometry stage that completes them.
    #[allow(dead_code)]
    pub(crate) fn as_rectangles(&self) -> GraphicsState {
        let names = self.names.clone();
        let inputs = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*e
            })
            .collect();
        GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE(RECTANGLES),
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// GPU address of the host copy of its constant table
    /// (`victory_shader::emit::SLOT_CODE_TABLE`), 0 when it reads none.
    pub(crate) code_table: u64,
}

/// Host copies of translated shaders' constant tables
/// (`victory_shader::emit::SLOT_CODE_TABLE`): upload buffers the tables are
/// written into once, each table once whatever pipelines share it, kept for
/// the life of the process like the shaders. Returns the table's GPU address
/// (provenance: DoubleGhosty/cool_fox 1178d2eaa, zeeboguy, GPL-3.0-or-later).
fn code_table_address(host: &crate::host::Host, words: &[u32]) -> Option<u64> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    const CHUNK: u64 = 4 << 20;
    struct Pool {
        /// Buffers made, kept alive.
        chunks: Vec<ID3D12Resource>,
        /// The current chunk's mapping and GPU address at its free part, and
        /// the bytes left there.
        at: *mut u8,
        gpu: u64,
        left: u64,
        by: HashMap<Vec<u32>, u64>,
    }
    // SAFETY: the mapping is only written under the lock.
    unsafe impl Send for Pool {}
    static POOL: Mutex<Option<Pool>> = Mutex::new(None);
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = guard.get_or_insert_with(|| Pool {
        chunks: Vec::new(),
        at: std::ptr::null_mut(),
        gpu: 0,
        left: 0,
        by: HashMap::new(),
    });
    if let Some(&gpu) = pool.by.get(words) {
        return Some(gpu);
    }
    let bytes = (words.len() as u64 * 4).next_multiple_of(256);
    if bytes > pool.left {
        let size = bytes.max(CHUNK);
        let (buffer, at) = host
            .mapped_card_buffer(size, false)
            .or_else(|| host.upload_buffer(size))?;
        // SAFETY: a buffer just made.
        pool.gpu = unsafe { buffer.GetGPUVirtualAddress() };
        pool.at = at;
        pool.left = size;
        pool.chunks.push(buffer);
        tracing::debug!(chunks = pool.chunks.len(), "constant-table buffer made");
    }
    // SAFETY: `left` bytes are mapped at `at`, and `bytes` of them are taken.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), pool.at.cast::<u32>(), words.len());
        pool.at = pool.at.add(bytes as usize);
    }
    let gpu = pool.gpu;
    pool.gpu += bytes;
    pool.left -= bytes;
    pool.by.insert(words.to_vec(), gpu);
    Some(gpu)
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Cached at creation: whether any bound stage is a known bake shader
    /// (`crate::draw::bake_shader`).
    pub(crate) known_bake: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// A mesh pipeline's twin with an amplification stage ([`amplify`]).
    pub(crate) amplified: Option<Amplified>,
}

/// The twin of a mesh pipeline whose amplification stage launches the
/// title's mesh groups (`amplify.hlsl`): the root signature (which the
/// pipeline shares) has the stage's three parameters
/// (provenance: Biskwit/VIctory-reloaded 9e9415830 & 8dc9413a8, Biskwit, GPL-3.0-or-later).
pub(crate) struct Amplified {
    pub(crate) pso: ID3D12PipelineState,
    /// Root parameters: the record (a shader resource view of its three
    /// group counts), the list's budget (an unordered access view), and a
    /// direct dispatch's group count (one constant; 0 for a record).
    pub(crate) record: u32,
    pub(crate) budget: u32,
    pub(crate) direct: u32,
}

/// Whether mesh pipelines get a twin with an amplification stage, through
/// which a title's indirect mesh draw of one record runs without the
/// argument clamp's pass before it (opt-in via `VICTORY_MESH_AMPLIFY=1`,
/// `=direct`, or `=indirect`; off by default because `VICTORY_MESH_DIRECT`
/// executes hardware `ExecuteIndirect(DispatchMesh)` without `as_6_5` stage
/// launch or shared budget UAV atomic contention on RTX 5070, [`amplify_takes`]).
pub(crate) fn amplify() -> bool {
    !AMPLIFY_DXIL.is_empty() && amplify_takes() != (false, false)
}

/// Which mesh draws go through the amplified twin: (direct dispatches,
/// indirect draws of one record). Off by default (`(false, false)`);
/// `VICTORY_MESH_AMPLIFY=1` enables both, `=direct` or `=indirect` one kind.
pub(crate) fn amplify_takes() -> (bool, bool) {
    if AMPLIFY_DXIL.is_empty() {
        return (false, false);
    }
    if let Some(on) = crate::ab::pick("VICTORY_MESH_AMPLIFY") {
        return (on, on);
    }
    static TAKES: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *TAKES.get_or_init(|| match std::env::var("VICTORY_MESH_AMPLIFY").as_deref() {
        Ok("1") | Ok("both") => (true, true),
        Ok("direct") => (true, false),
        Ok("indirect") => (false, true),
        _ => (false, false),
    })
}

/// The amplification stage's code: `amplify.hlsl`, compiled and signed by
/// the build script (empty without a compiler, and then no twin is made).
const AMPLIFY_DXIL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/amplify.dxil"));

/// The register space of the amplification stage's parameters.
const AMPLIFY_SPACE: u32 = 900;

/// D3D12 root signatures hold at most 64 DWORDs; [`amplify_params`] adds 5
/// (SRV root descriptor = 2, UAV root descriptor = 2, 1x32-bit constant = 1).
const MAX_ROOT_DWORDS: u32 = 64;
const AMPLIFY_ROOT_DWORDS: u32 = 5;

fn root_param_dwords(p: &D3D12_ROOT_PARAMETER1) -> u32 {
    match p.ParameterType {
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
            // SAFETY: `ParameterType` selects the `Constants` union arm.
            unsafe { p.Anonymous.Constants.Num32BitValues }
        }
        D3D12_ROOT_PARAMETER_TYPE_CBV
        | D3D12_ROOT_PARAMETER_TYPE_SRV
        | D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
        _ => 2,
    }
}

fn can_append_amplify_params(params: &[D3D12_ROOT_PARAMETER1]) -> bool {
    params
        .iter()
        .map(root_param_dwords)
        .try_fold(0u32, u32::checked_add)
        .and_then(|cost| cost.checked_add(AMPLIFY_ROOT_DWORDS))
        .is_some_and(|total| total <= MAX_ROOT_DWORDS)
}

/// The amplification stage's root parameters, in [`Amplified`]'s order:
/// the record, the budget, the direct group count.
fn amplify_params() -> [D3D12_ROOT_PARAMETER1; 3] {
    let descriptor = |kind| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: AMPLIFY_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
    };
    [
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV),
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: AMPLIFY_SPACE,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
        },
    ]
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let host = host()?;

        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        // Older runtimes may not recognize OPTIONS19; that means no support.
        let aniso_point_mip_supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool();

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            let t = &shader.translated()?.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                code_table: 0,
            };
            if !t.code_table.is_empty() {
                stage.code_table = code_table_address(host, &t.code_table)?;
            }
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address, constant tables, and fault notes.
                    let ours = if uav {
                        slot == victory_shader::emit::SLOT_FAULTS
                    } else {
                        slot == victory_shader::emit::SLOT_STRIDES
                            || slot == victory_shader::emit::SLOT_TABLE_STRIDES
                            || slot == victory_shader::emit::SLOT_REMAP
                            || slot == victory_shader::emit::SLOT_MEMORY
                            || slot == victory_shader::emit::SLOT_CODE_TABLE
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded_root_srvs() {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            super::samplers::know(&t.static_samplers);
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip_supported) as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        // The amplification stage's parameters, after the title's, when the
        // 64-DWORD root signature budget has 5 DWORDs left.
        let amplified_params = if mesh.is_some() && amplify() {
            if can_append_amplify_params(&params) {
                let at = params.len() as u32;
                params.extend(amplify_params());
                Some((at, at + 1, at + 2))
            } else {
                tracing::debug!(
                    ?shaders,
                    "mesh root signature lacks 5-dword room for amplification stage; keeping plain mesh PSO"
                );
                None
            }
        } else {
            None
        };
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        // (Fox T, `VICTORY_SAMPLERS_MADE`) Whether it has static samplers
        // (`library::with_static_samplers`).
        let _samplers = super::library::with_static_samplers(!samplers.is_empty());
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                known_bake: false,
                state: String::new(),
                amplified: None,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.describe();
        // `VICTORY_EXPORT_CLAMP=1`: the pixel shader translated with its float
        // exports held at ±65504, unless a target is a 32-bit float one.
        let float32 = g.targets.RTFormats[..(g.targets.NumRenderTargets as usize).min(8)]
            .iter()
            .any(|f| matches!(f.0, 2 | 6 | 16 | 41));
        let clamped_ps = (super::export_clamp_on() && !float32)
            .then(|| stages.get(1).and_then(|(s, _)| s.translated_clamped()))
            .flatten();
        let plain = code;
        let code = |i: usize| match (i, clamped_ps) {
            (1, Some(t)) => D3D12_SHADER_BYTECODE {
                pShaderBytecode: t.host.dxil.as_ptr().cast(),
                BytecodeLength: t.host.dxil.len(),
            },
            _ => plain(i),
        };
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let ms_bytes = code_bytes(&code(0));
            let ps_bytes = code_bytes(&code(1));
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&ms_bytes, &ps_bytes],
                &state,
            );
            let pso = match mesh_pipeline(&host.device, &root, None, code(0), code(1), g, depth_bounds, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            // Its twin with the amplification stage; without one its draws
            // go the plain way.
            let amplified = amplified_params.and_then(|(record, budget, direct)| {
                let amplify = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: AMPLIFY_DXIL.as_ptr().cast(),
                    BytecodeLength: AMPLIFY_DXIL.len(),
                };
                let amp_name = super::library::name(
                    "mesh triangles amplified",
                    &root_blob,
                    &[AMPLIFY_DXIL, &ms_bytes, &ps_bytes],
                    &state,
                );
                match mesh_pipeline(&host.device, &root, Some(amplify), code(0), code(1), g, depth_bounds, &amp_name) {
                    Ok(pso) => {
                        crate::host::name(&pso, || format!("{shaders:?} amplified"));
                        Some(Amplified { pso, record, budget, direct })
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            ?shaders,
                            "host mesh pipeline with an amplification stage refused"
                        );
                        host.log_messages();
                        None
                    }
                }
            });
            let known_bake = bound.iter().any(|s| crate::draw::bake_shader(&s.shader));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                known_bake,
                state: String::new(),
                amplified,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        let known_bake = bound.iter().any(|s| crate::draw::bake_shader(&s.shader));
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            known_bake,
            amplified: None,
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
///
/// `amplify`: the amplification stage of a mesh pipeline's twin
/// ([`Amplified`]), a subobject ahead of the others.
#[allow(clippy::too_many_arguments)]
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    amplify: Option<D3D12_SHADER_BYTECODE>,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    #[repr(C)]
    struct AmplifiedStream<D> {
        amplify: Sub<D3D12_SHADER_BYTECODE>,
        rest: Stream<D>,
    }
    fn build<D>(
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        amplify: Option<D3D12_SHADER_BYTECODE>,
        ms: D3D12_SHADER_BYTECODE,
        ps: D3D12_SHADER_BYTECODE,
        g: &GraphicsState,
        depth: Sub<D>,
        name: &str,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        match amplify {
            Some(code) => {
                let mut amplified = AmplifiedStream {
                    amplify: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, code),
                    rest: stream,
                };
                stream_pipeline(device, &mut amplified, name)
            }
            None => stream_pipeline(device, &mut stream, name),
        }
    }
    if depth_bounds {
        build(
            device,
            root,
            amplify,
            ms,
            ps,
            g,
            Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            name,
        )
    } else {
        build(
            device,
            root,
            amplify,
            ms,
            ps,
            g,
            Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
            name,
        )
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

/// Whether host pipelines with identical root-signature descriptions on the
/// same device share one `ID3D12RootSignature` and serialized blob
/// (`VICTORY_ROOT_CACHE`, default on unless `0`, A/B-able via `VICTORY_AB`).
fn root_cache_on() -> bool {
    crate::toggled!("VICTORY_ROOT_CACHE")
}

/// Every field of `D3D12_STATIC_SAMPLER_DESC` is encoded into [`root_sig_key`].
const _: () = assert!(size_of::<D3D12_STATIC_SAMPLER_DESC>() == 13 * 4);

struct RootSigKeyBuf {
    inline: [u32; 256],
    len: usize,
    spill: Vec<u32>,
}

impl RootSigKeyBuf {
    fn new() -> Self {
        Self {
            inline: [0; 256],
            len: 0,
            spill: Vec::new(),
        }
    }

    fn push(&mut self, word: u32) {
        if self.spill.is_empty() {
            if self.len < self.inline.len() {
                self.inline[self.len] = word;
                self.len += 1;
                return;
            }
            self.spill.reserve(self.inline.len() * 2);
            self.spill.extend_from_slice(&self.inline);
        }
        self.spill.push(word);
    }

    fn extend<const N: usize>(&mut self, words: [u32; N]) {
        for w in words {
            self.push(w);
        }
    }

    fn as_slice(&self) -> &[u32] {
        if self.spill.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }

    fn into_boxed_slice(self) -> Box<[u32]> {
        if self.spill.is_empty() {
            self.inline[..self.len].into()
        } else {
            self.spill.into_boxed_slice()
        }
    }
}

fn root_sig_key_raw(
    device_raw: usize,
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
) -> Option<RootSigKeyBuf> {
    let mut key = RootSigKeyBuf::new();
    let raw = device_raw as u64;
    key.extend([
        raw as u32,
        (raw >> 32) as u32,
        flags.0 as u32,
        params.len() as u32,
    ]);
    for p in params {
        key.extend([p.ParameterType.0 as u32, p.ShaderVisibility.0 as u32]);
        match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                // SAFETY: `ParameterType` selects `Constants`.
                let c = unsafe { p.Anonymous.Constants };
                key.extend([c.ShaderRegister, c.RegisterSpace, c.Num32BitValues]);
            }
            D3D12_ROOT_PARAMETER_TYPE_CBV
            | D3D12_ROOT_PARAMETER_TYPE_SRV
            | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                // SAFETY: `ParameterType` selects `Descriptor`.
                let d = unsafe { p.Anonymous.Descriptor };
                key.extend([d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32]);
            }
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                // SAFETY: `ParameterType` selects `DescriptorTable`.
                let t = unsafe { p.Anonymous.DescriptorTable };
                if t.NumDescriptorRanges > 0 && t.pDescriptorRanges.is_null() {
                    return None;
                }
                key.push(t.NumDescriptorRanges);
                if t.NumDescriptorRanges > 0 {
                    // SAFETY: caller supplies `NumDescriptorRanges` live ranges.
                    let ranges = unsafe {
                        std::slice::from_raw_parts(t.pDescriptorRanges, t.NumDescriptorRanges as usize)
                    };
                    for r in ranges {
                        key.extend([
                            r.RangeType.0 as u32,
                            r.NumDescriptors,
                            r.BaseShaderRegister,
                            r.RegisterSpace,
                            r.Flags.0 as u32,
                            r.OffsetInDescriptorsFromTableStart,
                        ]);
                    }
                }
            }
            _ => return None,
        }
    }
    key.push(samplers.len() as u32);
    for s in samplers {
        key.extend([
            s.Filter.0 as u32,
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
            s.MipLODBias.to_bits(),
            s.MaxAnisotropy,
            s.ComparisonFunc.0 as u32,
            s.BorderColor.0 as u32,
            s.MinLOD.to_bits(),
            s.MaxLOD.to_bits(),
            s.ShaderRegister,
            s.RegisterSpace,
            s.ShaderVisibility.0 as u32,
        ]);
    }
    Some(key)
}

struct CachedRootSig {
    _device: ID3D12Device,
    root: ID3D12RootSignature,
    blob: Arc<[u8]>,
}

// SAFETY: D3D12 devices and root signatures are free-threaded COM objects;
// `blob` is an immutable `Arc<[u8]>`.
unsafe impl Send for CachedRootSig {}
// SAFETY: as above; concurrent readers only clone `root` and `blob`.
unsafe impl Sync for CachedRootSig {}

type RootSigMap = std::collections::HashMap<Box<[u32]>, CachedRootSig>;

static ROOT_SIGNATURES: std::sync::RwLock<Option<RootSigMap>> = std::sync::RwLock::new(None);

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    root_signature_in(device, params, samplers, compute, root_cache_on(), &ROOT_SIGNATURES)
}

fn root_signature_in(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    cached: bool,
    cache: &std::sync::RwLock<Option<RootSigMap>>,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    use windows::core::Interface;
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let flags = input
        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    let key = cached
        .then(|| root_sig_key_raw(device.as_raw() as usize, flags, params, samplers))
        .flatten();
    if let Some(key) = &key
        && let Some(entry) = cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(key.as_slice()))
    {
        return Ok((entry.root.clone(), entry.blob.clone()));
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let (root, blob) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let made: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        (made, Arc::<[u8]>::from(bytes))
    };
    if let Some(key) = key {
        let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard
            .get_or_insert_with(std::collections::HashMap::new)
            .entry(key.into_boxed_slice())
            .or_insert_with(|| CachedRootSig {
                _device: device.clone(),
                root: root.clone(),
                blob: blob.clone(),
            });
        return Ok((entry.root.clone(), entry.blob.clone()));
    }
    Ok((root, blob))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";
    /// `MS` with the 4-byte payload it is handed (and does not read).
    const MS_PAYLOAD: &str = "struct V { float4 p : SV_Position; };
        struct P { uint unused; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(in payload P pl, out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A name the library does not have is `E_INVALIDARG`, the code the trail now calls
    /// "not in it yet" (it was read as the library refusing the pipeline).
    #[test]
    fn a_name_the_library_lacks_is_invalid_arg() {
        use windows::core::Interface;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Ok(device) = host.device.cast::<ID3D12Device1>() else {
            return;
        };
        let (root, _) = root_signature(&host.device, &[], &[], true).unwrap();
        // SAFETY: an empty library (no blob at all, which every runtime takes), then a
        // lookup of a name never stored with a description that names a live root signature.
        unsafe {
            let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
            (Interface::vtable(&device).CreatePipelineLibrary)(
                device.as_raw(),
                std::ptr::null(),
                0,
                &ID3D12PipelineLibrary::IID,
                &mut raw,
            )
            .ok()
            .expect("an empty pipeline library");
            let library = ID3D12PipelineLibrary::from_raw(raw);
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                ..Default::default()
            };
            let got = library.LoadComputePipeline::<_, ID3D12PipelineState>(windows::core::w!("never stored"), &desc);
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            assert_eq!(got.err().map(|e| e.code()), Some(windows::Win32::Foundation::E_INVALIDARG));
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, None, code(&ms), code(&ps), &g, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, None, code(&ms), code(&ps), &g, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    #[test]
    fn amplify_root_params_respect_64_dword_limit() {
        let amp = amplify_params();
        let amp_dwords: u32 = amp.iter().map(root_param_dwords).sum();
        assert_eq!(amp_dwords, AMPLIFY_ROOT_DWORDS);
        let constants = |n| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: n,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
        };
        let table = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1::default(),
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
        };
        // 58 constants + 1 table = 59 DWORDs: 59 + 5 == 64 fits.
        assert!(can_append_amplify_params(&[constants(58), table]));
        // 58 constants + 1 root SRV = 60 DWORDs: 60 + 5 == 65 exceeds 64.
        assert!(!can_append_amplify_params(&[constants(58), amp[0]]));
    }

    /// A mesh shader with a 4-byte payload (as the translation makes them)
    /// takes the amplification stage ahead of it, on a root signature with
    /// the stage's parameters; the plain pipeline shares that signature.
    #[test]
    fn a_mesh_pipeline_has_an_amplified_twin() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        assert!(
            !AMPLIFY_DXIL.is_empty(),
            "the build script compiles the stage where dxc is"
        );
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &amplify_params(), &[], false).unwrap();
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, None, code(&ms), code(&ps), &g, false, &name).expect("plain");
        let with_payload = compile(&dxc, dir.path(), MS_PAYLOAD, "ms_6_5");
        mesh_pipeline(
            &host.device,
            &root,
            None,
            code(&with_payload),
            code(&ps),
            &g,
            false,
            &format!("{name} payload"),
        )
        .expect("payload without AS");
        let amp_name = super::super::library::name(
            "mesh test amplified",
            &root_blob,
            &[AMPLIFY_DXIL, &with_payload, &ps],
            &g.describe(),
        );
        mesh_pipeline(
            &host.device,
            &root,
            Some(code(AMPLIFY_DXIL)),
            code(&with_payload),
            code(&ps),
            &g,
            false,
            &amp_name,
        )
        .expect("amplified");
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The unblended target's factors are plain; the others' the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_ONE);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_keep_active_targets() {
        // No integer target: one description for every target stays shared
        // (the host reads only slot 0 of it).
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        let host = host_blend(&b, &t);
        assert!(!host.IndependentBlendEnable.as_bool());
        assert!(host.RenderTarget[0].BlendEnable.as_bool());

        // With a description per target, unused slots are made inert.
        let host = host_blend(&blending(true), &t);
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        assert!(host.RenderTarget[1].BlendEnable.as_bool());
        assert!(host.RenderTarget[2..].iter().all(|t| !t.BlendEnable.as_bool()));

        // An integer target that does not blend is unchanged on active slots.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        let host = host_blend(&b, &t);
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        assert!(!host.RenderTarget[1].BlendEnable.as_bool());

        // Integer formats past the targets in use are ignored.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        let host = host_blend(&blending(false), &t);
        assert!(!host.IndependentBlendEnable.as_bool());
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        let host = host_blend(&blending(true), &t);
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        assert!(host.RenderTarget[1..].iter().all(|t| !t.BlendEnable.as_bool()));
    }

    #[test]
    fn independent_blend_clears_logic_ops_and_integer_target_blending() {
        let mut b = GraphicsState::default().blend;
        b.RenderTarget[0].BlendEnable = true.into();
        b.RenderTarget[0].LogicOpEnable = true.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UINT]);
        let host = host_blend(&b, &t);
        assert!(host.IndependentBlendEnable.as_bool());
        assert!(host.RenderTarget.iter().all(|t| !t.LogicOpEnable.as_bool()));
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        assert!(!host.RenderTarget[1].BlendEnable.as_bool());
    }

    #[test]
    fn all_integer_targets_disable_shared_blend_and_logic_op() {
        let mut b = GraphicsState::default().blend;
        b.RenderTarget[0].BlendEnable = true.into();
        b.RenderTarget[0].LogicOpEnable = true.into();
        let t = targets(&[DXGI_FORMAT_R8_UINT]);
        let host = host_blend(&b, &t);
        assert!(!host.IndependentBlendEnable.as_bool());
        assert!(!host.RenderTarget[0].BlendEnable.as_bool());
        assert!(host.RenderTarget[0].LogicOpEnable.as_bool());
    }

    #[test]
    fn dual_source_blending_stays_on_target_zero() {
        let rt = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_SRC1_COLOR,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_SRC1_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0xf,
            ..Default::default()
        };
        let blend = D3D12_BLEND_DESC {
            IndependentBlendEnable: true.into(),
            RenderTarget: [rt; 8],
            ..Default::default()
        };
        for target_set in [
            targets(&[DXGI_FORMAT_R16G16B16A16_FLOAT]),
            targets(&[DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT]),
        ] {
            let b = host_blend(&blend, &target_set);
            assert_eq!(b.RenderTarget[0], rt);
            for t in &b.RenderTarget[1..] {
                assert!(!t.BlendEnable.as_bool());
                assert_eq!(
                    (t.SrcBlend, t.DestBlend, t.DestBlendAlpha),
                    (D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_ZERO)
                );
                assert_eq!(t.RenderTargetWriteMask, 0xf);
            }
        }
    }

    #[test]
    fn render_target_formats_are_clamped_and_unused_slots_cleared() {
        #[repr(C)]
        struct Sub15(u32, D3D12_RT_FORMAT_ARRAY);
        let mut targets = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: 1,
            ..Default::default()
        };
        targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        targets.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        targets.RTFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let sub = Sub15(15, targets);
        let mut g = GraphicsState::default();
        unsafe { g.read(15, (&raw const sub).cast()) };
        assert_eq!(g.targets.NumRenderTargets, 1);
        assert_eq!(g.targets.RTFormats[1], DXGI_FORMAT_UNKNOWN);
        assert_eq!(g.targets.RTFormats[2], DXGI_FORMAT_UNKNOWN);
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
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
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    #[test]
    fn root_sig_key_distinguishes_flags_ranges_and_samplers() {
        let range_a = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let mut range_b = range_a;
        range_b.RegisterSpace = 1;
        let p_a = [D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range_a,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }];
        let p_b = [D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range_b,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }];
        let k1 = root_sig_key_raw(0x1000, D3D12_ROOT_SIGNATURE_FLAG_NONE, &p_a, &[]).unwrap();
        let k2 = root_sig_key_raw(0x1000, D3D12_ROOT_SIGNATURE_FLAG_NONE, &p_a, &[]).unwrap();
        let k3 = root_sig_key_raw(0x1000, D3D12_ROOT_SIGNATURE_FLAG_NONE, &p_b, &[]).unwrap();
        let k4 = root_sig_key_raw(
            0x1000,
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
            &p_a,
            &[],
        )
        .unwrap();
        assert_eq!(k1.as_slice(), k2.as_slice());
        assert_ne!(k1.as_slice(), k3.as_slice());
        assert_ne!(k1.as_slice(), k4.as_slice());
    }
}
