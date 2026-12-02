//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(windows)]
#[allow(dead_code)]
mod capture;
#[cfg(windows)]
mod compose;
#[cfg(windows)]
mod copy_ahead;
pub mod console;
pub mod streamline;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod copystep;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
pub mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(windows)]
pub mod framegen;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod heap_worker;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod nvapi;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod port_rt;
mod land;
pub mod list;
#[cfg(windows)]
mod masked;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
#[cfg(windows)]
mod reaper;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod gpu_ro;
#[cfg(windows)]
mod subrange;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod stamp;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(windows)]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod telemetry;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod trim;

/// The F1 settings menu is shown (`host/menu.rs`): meanwhile the title gets no
/// keyboard, stand-in pad or mouse look (read by the HLE input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The keys `VICTORY_KEYS` holds down now, as virtual-key codes: set by the
/// HLE input module when it reads that script, so the settings menu sees
/// scripted keys too (its own thread only sees the real keyboard).
pub static SCRIPTED_KEYS: std::sync::OnceLock<fn() -> Vec<u8>> = std::sync::OnceLock::new();

#[cfg(windows)]
pub use external::{panel_upscaled, panel_upscaler};
#[cfg(windows)]
pub use host::on_failure;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(windows)]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use gpu_ro::{title_memory_gpu_readonly, title_memory_gpu_writable};
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use shadow::title_memory_write_combined;
#[cfg(windows)]
pub use subrange::{title_memory_region, title_memory_region_cleared};
#[cfg(windows)]
pub use watch::{
    Remapping, kernel_writing, set_range_lock, title_memory_allocated, title_memory_by_range, title_memory_freed,
    title_memory_reading, title_memory_reading_of, title_memory_reading_of_now, title_memory_remapped,
    title_memory_remapping, title_memory_remapping_of, title_memory_splitting, title_memory_unmapping,
    title_memory_written, writing as kernel_will_write,
};
