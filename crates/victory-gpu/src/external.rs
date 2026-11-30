//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX or NVIDIA DLSS upscaler):
//! the host device, a title texture's host copy in the state the library is
//! told, and the host list itself.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::This;

static PANEL_LABEL: OnceLock<Mutex<String>> = OnceLock::new();
static PANEL_KIND: AtomicU8 = AtomicU8::new(0);
static PANEL_RENDER: AtomicU64 = AtomicU64::new(0);
static PANEL_OUTPUT: AtomicU64 = AtomicU64::new(0);

/// Names the active host upscaler for the F3 diagnostics panel.
pub fn panel_upscaler(name: String) {
    let sanitized: String = name
        .chars()
        .map(|c| {
            let up = c.to_ascii_uppercase();
            if up.is_ascii_alphanumeric() || matches!(up, '.' | '/' | '-' | ' ') {
                up
            } else {
                ' '
            }
        })
        .collect();
    *PANEL_LABEL
        .get_or_init(|| Mutex::new(String::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = sanitized;
}

/// Records the most recent render and output sizes upscaled on the host.
pub fn panel_upscaled(by: &'static str, render: [u32; 2], output: [u32; 2]) {
    let kind = match by {
        "DLSS" => 1,
        "FSR" => 2,
        "NATIVE" => 4,
        _ => 3,
    };
    PANEL_KIND.store(kind, Ordering::Relaxed);
    PANEL_RENDER.store(
        (u64::from(render[0]) << 32) | u64::from(render[1]),
        Ordering::Relaxed,
    );
    PANEL_OUTPUT.store(
        (u64::from(output[0]) << 32) | u64::from(output[1]),
        Ordering::Relaxed,
    );
}

/// Formats a single-line upscaler summary (`<= 40` panel glyphs) for `host::panel`.
pub(crate) fn upscaler_panel_line() -> String {
    let label = PANEL_LABEL
        .get()
        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default();
    let render = PANEL_RENDER.load(Ordering::Relaxed);
    let output = PANEL_OUTPUT.load(Ordering::Relaxed);
    let (rw, rh) = ((render >> 32) as u32, render as u32);
    let (ow, oh) = ((output >> 32) as u32, output as u32);
    let prefix = if !label.is_empty() {
        label.as_str()
    } else {
        match PANEL_KIND.load(Ordering::Relaxed) {
            1 => "DLSS",
            2 => "FSR",
            3 => "HOST",
            4 => "NATIVE",
            _ => "",
        }
    };
    let mut line = if rw != 0 && rh != 0 && ow != 0 && oh != 0 {
        let base = if prefix.is_empty() { "UPSCALE" } else { prefix };
        format!("{base} {rw}X{rh}-{ow}X{oh}")
    } else if !prefix.is_empty() {
        format!("UPSCALER {prefix}")
    } else {
        String::from("UPSCALER TITLE")
    };
    line.truncate(40);
    line
}

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// The active host list for one synchronous external recording call.
pub struct Recording<'a> {
    host: &'a crate::host::HostList,
    title_list: This,
}

impl Recording<'_> {
    /// The backing and its last state on this list, without recording a barrier.
    pub fn texture_binding(&self, resource: This) -> Option<(usize, Option<u32>)> {
        let copy = crate::resource::host_copy(resource)?;
        Some(self.host.texture_binding(&copy))
    }

    /// A failed external recording must not allocate a missing backing on rollback.
    pub fn existing_texture_binding(&self, resource: This) -> Option<(usize, Option<u32>)> {
        let copy = crate::resource::made_copy(resource)?;
        Some(self.host.texture_binding(&copy))
    }

    /// Move a title texture to the state the provider will see. The list
    /// holds the backing resource through submission.
    pub fn texture(&self, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?.clone();
        crate::list::ensure_state(self.host, resource, state);
        let state = crate::host::legal_state(&texture, state);
        Some((texture, state))
    }

    /// Prepare aliases, mip uploads and depth twins like a compute SRV.
    pub fn prepare_input(&self, resource: This) -> Option<()> {
        let texture = crate::resource::host_resource(resource)?;
        let aliased = crate::resource::alias_of(resource)
            .is_some_and(|source| crate::texture::alias(self.host, resource, source));
        if !aliased && crate::texture::title_written(texture) {
            crate::texture::upload_from(self.host, resource, 0);
        }
        self.host.twin_use(resource, false, false);
        Some(())
    }

    /// Holds a reference to `object` (what the provider recorded uses, such
    /// as a DLSS feature) until the host list is reset, after its last
    /// submission has run.
    pub fn keep(&self, object: Arc<dyn std::any::Any + Send + Sync>) {
        self.host.defer_host(move || {
            let _ = &object;
        });
    }

    /// Access flushes any pending host barriers before the provider runs.
    pub fn commands(&self) -> &ID3D12GraphicsCommandList {
        &self.host.list
    }

    /// Record AMD's preparation after the upscaler, on the same host list.
    pub fn prepare_framegen(&self, input: crate::framegen::Inputs<'_>) {
        let _ = crate::framegen::prepare(self.commands(), self.title_list, input);
    }

    /// Note depth, motion vectors, and camera on this host list for Streamline
    /// DLSS Multi-Frame Generation or FSR 3 Frame Generation.
    pub fn note_streamline_framegen(&self, up: &crate::streamline::Upscale) {
        crate::streamline::note_for_host_list(self.host, up);
    }
}

/// The producer recorded its output on the host's command list.
pub fn output_written(resource: This) {
    crate::texture::host_written(resource);
}

/// Settle submitted title work before releasing a provider's private GPU resources.
pub fn finish_submitted() {
    crate::queue::before_sync();
    crate::host::settle_for_fence();
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(list: This, f: impl FnOnce(&Recording<'_>) -> R) -> Option<R> {
    let recording = crate::list::thin::for_external(list)?;
    let mut out = None;
    crate::list::with_state(recording, |host, state| {
        let recording = Recording {
            host,
            title_list: list,
        };
        out = Some(f(&recording));
        state.external_compute();
    });
    out
}

/// A title texture's host copy, moved to the host resource `state` in
/// `list`, and the state it is in (`crate::streamline`).
pub(crate) fn host_texture(
    list: &crate::host::HostList,
    resource: This,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(list, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Prepares a title-authored input with the alias, upload and depth twin
/// rules a compute shader's resource view has in the renderer (`crate::streamline`).
pub(crate) fn prepare_input(list: &crate::host::HostList, resource: This) -> Option<()> {
    let texture = crate::resource::host_resource(resource)?;
    let aliased = crate::resource::alias_of(resource)
        .is_some_and(|source| crate::texture::alias(list, resource, source));
    if !aliased && crate::texture::title_written(texture) {
        crate::texture::upload_from(list, resource, 0);
    }
    list.twin_use(resource, false, false);
    Some(())
}
