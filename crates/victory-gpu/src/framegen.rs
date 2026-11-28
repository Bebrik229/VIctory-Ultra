//! Stubbed host frame-generation surface for builds where AMD FSR3 frame
//! generation is inactive (NVIDIA DLSS Super Resolution runs without it).

use std::path::Path;

use windows::Win32::Graphics::Direct3D12::{ID3D12GraphicsCommandList, ID3D12Resource};

use crate::object::This;

/// Depth, motion and camera data from the title's successful upscaler call.
#[allow(dead_code)]
pub struct Inputs<'a> {
    pub depth: &'a ID3D12Resource,
    pub motion: &'a ID3D12Resource,
    pub depth_desc: [u32; 8],
    pub motion_desc: [u32; 8],
    pub depth_state: u32,
    pub motion_state: u32,
    pub max_render: [u32; 2],
    pub render_size: [u32; 2],
    pub upscale_flags: u32,
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub frame_ms: f32,
    pub reset: bool,
    pub camera: [f32; 4],
}

/// Whether host frame generation was requested for this run.
pub fn requested() -> bool {
    false
}

/// Configures the directory searched for optional frame-generation providers.
pub fn set_dir(_dir: &Path) {}

/// Releases any active frame-generation swap-chain or context state.
pub fn shut_down() {}

pub(crate) fn prepare(
    _list: &ID3D12GraphicsCommandList,
    _title_list: This,
    _input: Inputs<'_>,
) -> Option<()> {
    None
}
