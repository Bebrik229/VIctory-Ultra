//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX or NVIDIA DLSS upscaler):
//! the host device, a title texture's host copy in the state the library is
//! told, and the host list itself.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::This;

/// Per-host-list state tracker for textures bound through [`Recording`].
/// Cleared automatically whenever a [`crate::host::HostList`] resets (its
/// epoch advances or `has_recorded_work()` is false).
static TRACKED_STATES: OnceLock<Mutex<HashMap<usize, (u64, HashMap<usize, u32>)>>> =
    OnceLock::new();

fn states_map() -> &'static Mutex<HashMap<usize, (u64, HashMap<usize, u32>)>> {
    TRACKED_STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn host_list_key(host: &crate::host::HostList) -> usize {
    std::ptr::from_ref(host) as usize
}

fn sync_tracked_list(host: &crate::host::HostList) {
    let key = host_list_key(host);
    let epoch = host.epoch();
    let empty = !host.has_recorded_work();
    let mut all = states_map().lock().unwrap_or_else(|e| e.into_inner());
    match all.get_mut(&key) {
        Some((saved_epoch, map)) if *saved_epoch != epoch || empty => {
            *saved_epoch = epoch;
            map.clear();
        }
        None => {
            all.insert(key, (epoch, HashMap::new()));
        }
        Some(_) => {}
    }
}

fn tracked_state(host: &crate::host::HostList, backing: usize) -> Option<u32> {
    let key = host_list_key(host);
    let epoch = host.epoch();
    if !host.has_recorded_work() {
        return None;
    }
    let all = states_map().lock().unwrap_or_else(|e| e.into_inner());
    all.get(&key)
        .filter(|(saved_epoch, _)| *saved_epoch == epoch)
        .and_then(|(_, map)| map.get(&backing).copied())
}

fn record_tracked_state(host: &crate::host::HostList, backing: usize, state: u32) {
    let key = host_list_key(host);
    let epoch = host.epoch();
    let mut all = states_map().lock().unwrap_or_else(|e| e.into_inner());
    let entry = all.entry(key).or_insert_with(|| (epoch, HashMap::new()));
    if entry.0 != epoch {
        entry.0 = epoch;
        entry.1.clear();
    }
    entry.1.insert(backing, state);
}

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
        let key = Arc::as_ptr(&copy) as usize;
        Some((key, tracked_state(self.host, key)))
    }

    /// A failed external recording must not allocate a missing backing on rollback.
    pub fn existing_texture_binding(&self, resource: This) -> Option<(usize, Option<u32>)> {
        let copy = crate::resource::made_copy(resource)?;
        let key = Arc::as_ptr(&copy) as usize;
        Some((key, tracked_state(self.host, key)))
    }

    /// Move a title texture to the state the provider will see. The list
    /// holds the backing resource through submission.
    pub fn texture(&self, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?.clone();
        crate::list::ensure_state(self.host, resource, state);
        let state = crate::host::legal_state(&texture, state);
        if let Some(copy) = crate::resource::made_copy(resource) {
            record_tracked_state(self.host, Arc::as_ptr(&copy) as usize, state);
        }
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
/// recording); `None` without one.
pub fn record<R>(list: This, f: impl FnOnce(&Recording<'_>) -> R) -> Option<R> {
    let host = crate::list::host_list(list)?;
    sync_tracked_list(host);
    let recording = Recording {
        host,
        title_list: list,
    };
    Some(f(&recording))
}
