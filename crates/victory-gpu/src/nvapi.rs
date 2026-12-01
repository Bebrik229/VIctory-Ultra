//! NVIDIA NVAPI CPU-visible VRAM (`NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM` /
//! `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM`) fallback for Windows builds where
//! `D3D12_FEATURE_DATA_D3D12_OPTIONS16::GPUUploadHeapSupported` is `false`
//! (e.g. Windows 11 23H2 / WDDM 3.1) despite Resizable BAR1 being active.
//!
//! Dynamically loads `nvapi64.dll` via `LoadLibraryA` + `nvapi_QueryInterface`
//! with zero static link dependencies; gracefully returns `None` on non-NVIDIA
//! hardware or when `VICTORY_NVAPI_REBAR=0`.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, Interface};

const NVAPI_ID_INITIALIZE: u32 = 0x0150_e828;
const NVAPI_ID_D3D12_QUERY_CPU_VISIBLE_VIDMEM: u32 = 0x2632_2bc3;
const NVAPI_ID_D3D12_CREATE_COMMITTED_RESOURCE: u32 = 0x027e_98ae;
const NVAPI_ID_D3D12_CREATE_HEAP2: u32 = 0x924b_e9d6;

const NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM: u32 = 2;
const NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM: u32 = 1;

const MIN_TOTAL_BYTES: u64 = 1 << 30; // Require >= 1 GiB BAR1 (Resizable BAR active)
const MIN_FREE_RESERVE: u64 = 512 << 20; // Always leave >= 512 MiB free in BAR1

#[repr(C)]
struct NvResourceParamsV1 {
    version: u32,
    nv_resource_flags: u32,
}

#[repr(C)]
struct NvHeapParamsV1 {
    version: u32,
    nv_heap_flags: u32,
}

const fn make_nvapi_version(size: usize, ver: u32) -> u32 {
    (size as u32) | (ver << 16)
}

type FnQueryInterface = unsafe extern "C" fn(u32) -> *const c_void;
type FnInitialize = unsafe extern "C" fn() -> i32;
type FnQueryCpuVisibleVidmem = unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64) -> i32;
type FnCreateCommittedResource = unsafe extern "C" fn(
    *mut c_void,
    *const D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_FLAGS,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const D3D12_CLEAR_VALUE,
    *const NvResourceParamsV1,
    *const GUID,
    *mut *mut c_void,
    *mut bool,
) -> i32;
type FnCreateHeap2 = unsafe extern "C" fn(
    *mut c_void,
    *const D3D12_HEAP_DESC,
    *const NvHeapParamsV1,
    *const GUID,
    *mut *mut c_void,
) -> i32;

struct Api {
    query_cpu_visible_vidmem: FnQueryCpuVisibleVidmem,
    create_committed_resource: FnCreateCommittedResource,
    create_heap2: FnCreateHeap2,
}

// SAFETY: NVAPI function pointers loaded from process-lifetime `nvapi64.dll` are
// immutable and safe to call from any thread once `NvAPI_Initialize` succeeds.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// Cumulative stats: `[buffers, buffer_bytes, heaps, heap_bytes, windows, window_bytes]`.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `VICTORY_NVAPI_REBAR=0` disables NVAPI CPU-visible GDDR7 fallback (on by default).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NVAPI_REBAR").is_none_or(|v| v != "0"))
}

/// `VICTORY_NVAPI_POOL=0` disables NVAPI CPU-visible GDDR7 for `pool::CpuBuffer::Upload`
/// blocks while keeping `SLOT_CODE_TABLE` / `mapped_card_buffer(size, false)` active.
pub(crate) fn pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var_os("VICTORY_NVAPI_POOL").is_none_or(|v| v != "0"))
}

/// `VICTORY_NVAPI_WINDOWS=0` disables NVAPI CPU-visible GDDR7 for read-only `LOOSE`
/// title-memory windows while keeping upload buffers/pools active.
pub(crate) fn window_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var_os("VICTORY_NVAPI_WINDOWS").is_none_or(|v| v != "0"))
}

fn api() -> Option<&'static Api> {
    if !enabled() {
        return None;
    }
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // SAFETY: null-terminated ASCII library and symbol names; handle stays loaded for process lifetime.
        unsafe {
            let dll = LoadLibraryA(b"nvapi64.dll\0".as_ptr());
            if dll.is_null() {
                return None;
            }
            let qi_raw = GetProcAddress(dll, b"nvapi_QueryInterface\0".as_ptr())?;
            let qi: FnQueryInterface = std::mem::transmute(qi_raw);
            let init_ptr = qi(NVAPI_ID_INITIALIZE);
            if init_ptr.is_null() {
                return None;
            }
            let init: FnInitialize = std::mem::transmute(init_ptr);
            if init() != 0 {
                return None;
            }
            let q_ptr = qi(NVAPI_ID_D3D12_QUERY_CPU_VISIBLE_VIDMEM);
            let r_ptr = qi(NVAPI_ID_D3D12_CREATE_COMMITTED_RESOURCE);
            let h_ptr = qi(NVAPI_ID_D3D12_CREATE_HEAP2);
            if q_ptr.is_null() || r_ptr.is_null() || h_ptr.is_null() {
                return None;
            }
            Some(Api {
                query_cpu_visible_vidmem: std::mem::transmute(q_ptr),
                create_committed_resource: std::mem::transmute(r_ptr),
                create_heap2: std::mem::transmute(h_ptr),
            })
        }
    })
    .as_ref()
}

/// Queries `(total_bytes, free_bytes)` of NVIDIA CPU-visible VRAM.
pub(crate) fn query_vidmem(device: &ID3D12Device) -> Option<(u64, u64)> {
    let api = api()?;
    let (mut total, mut free) = (0u64, 0u64);
    // SAFETY: live D3D12 device pointer and valid output pointers.
    let st = unsafe { (api.query_cpu_visible_vidmem)(device.as_raw(), &mut total, &mut free) };
    (st == 0).then_some((total, free))
}

/// Whether NVIDIA Resizable BAR CPU-visible VRAM (`>= 1 GiB`) is available on `device`.
pub(crate) fn available(device: &ID3D12Device) -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let Some((total, free)) = query_vidmem(device) else {
            return false;
        };
        let ok = total >= MIN_TOTAL_BYTES;
        tracing::info!(
            supported = ok,
            total_mib = total >> 20,
            free_mib = free >> 20,
            "NVAPI CPU-visible GDDR7 (VICTORY_NVAPI_REBAR=0: off, VICTORY_NVAPI_POOL=0: pools off)"
        );
        ok
    })
}

/// Checks local VRAM headroom (`used + size <= budget * 88%`) and NVAPI free BAR1 (`>= size + 512 MiB`)
/// so CPU-visible GDDR7 upload allocations never evict render targets or hot textures.
fn has_room(device: &ID3D12Device, size: u64) -> bool {
    if !available(device) {
        return false;
    }
    if let Some([budget, used, ..]) = crate::host::host().and_then(|h| h.video_memory())
        && budget > 0
        && used.saturating_add(size) > budget / 100 * 88
    {
        return false;
    }
    query_vidmem(device).is_some_and(|(_, free)| free >= size.saturating_add(MIN_FREE_RESERVE))
}

/// Sets `D3D12_RESIDENCY_PRIORITY_HIGH` on an NVAPI GDDR7 upload object so WDDM keeps
/// active CBV/code-table pools in GDDR7 ahead of idle texture pages.
fn prioritize_high(device: &ID3D12Device, object: &impl Interface) {
    if let (Ok(device1), Ok(pageable)) = (device.cast::<ID3D12Device1>(), object.cast::<ID3D12Pageable>()) {
        // SAFETY: live pageable object and valid priority pointer.
        let _ = unsafe { device1.SetResidencyPriority(1, &Some(pageable), &D3D12_RESIDENCY_PRIORITY_HIGH) };
    }
}

/// Allocates a read-only (`D3D12_HEAP_TYPE_UPLOAD`, `D3D12_RESOURCE_STATE_GENERIC_READ`,
/// `D3D12_RESOURCE_FLAG_NONE`) CPU-mapped buffer in NVIDIA GDDR7 via NVAPI.
pub(crate) fn create_upload_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let size = size.max(1);
    if !has_room(device, size) {
        return None;
    }
    let made = create_upload_buffer_raw(device, size)?;
    let n = STATS[0].fetch_add(1, Relaxed) + 1;
    let total = STATS[1].fetch_add(size, Relaxed) + size;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            buffers = n,
            total_mib = total >> 20,
            "NVAPI CPU-visible GDDR7 upload buffers allocated"
        );
    }
    Some(made)
}

/// Allocates a read-only CPU-mapped GDDR7 buffer for a `LOOSE` title-memory window.
/// Local VRAM headroom is enforced by `shadow::window_mapped_for` (which accounts for
/// reusable `pool::texture_room() + tiles::free_bytes()`); this checks only BAR1 reserve.
pub(crate) fn create_window_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let size = size.max(1);
    if !window_enabled() || !available(device) {
        return None;
    }
    if !query_vidmem(device).is_some_and(|(_, free)| free >= size.saturating_add(MIN_FREE_RESERVE)) {
        return None;
    }
    let made = create_upload_buffer_raw(device, size)?;
    let n = STATS[4].fetch_add(1, Relaxed) + 1;
    let total = STATS[5].fetch_add(size, Relaxed) + size;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            windows = n,
            total_mib = total >> 20,
            "NVAPI CPU-visible GDDR7 LOOSE window buffers allocated"
        );
    }
    Some(made)
}

fn create_upload_buffer_raw(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let api = api()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let params = NvResourceParamsV1 {
        version: make_nvapi_version(size_of::<NvResourceParamsV1>(), 1),
        nv_resource_flags: NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM,
    };
    let mut raw: *mut c_void = std::ptr::null_mut();
    let mut supported = false;
    // SAFETY: live device, valid descriptors/params, `raw` receives a fresh owning COM ref on st == 0.
    let st = unsafe {
        (api.create_committed_resource)(
            device.as_raw(),
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            std::ptr::null(),
            &params,
            &ID3D12Resource::IID,
            &mut raw,
            &mut supported,
        )
    };
    if st != 0 || raw.is_null() {
        return None;
    }
    // SAFETY: `raw` is a valid newly-created `ID3D12Resource` COM pointer owned by us.
    let buffer = unsafe { ID3D12Resource::from_raw(raw) };
    prioritize_high(device, &buffer);
    let mut data = std::ptr::null_mut();
    // SAFETY: newly created mapped upload buffer.
    if let Err(e) = unsafe { buffer.Map(0, None, Some(&mut data)) } {
        tracing::warn!(error = %e, size, "NVAPI CPU-visible GDDR7 buffer map failed");
        return None;
    }
    Some((buffer, data.cast()))
}

/// Allocates a `D3D12_HEAP_TYPE_UPLOAD` buffer heap in NVIDIA GDDR7 via `NvAPI_D3D12_CreateHeap2`
/// (used by `pool::CpuBuffer::Upload` for `list` scratch CBVs and dynamic buffers).
pub(crate) fn create_upload_heap(device: &ID3D12Device, size: u64) -> Option<ID3D12Heap> {
    if !pool_enabled() || !has_room(device, size) {
        return None;
    }
    let api = api()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let params = NvHeapParamsV1 {
        version: make_nvapi_version(size_of::<NvHeapParamsV1>(), 1),
        nv_heap_flags: NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM,
    };
    let mut raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: live device, valid heap desc/params, `raw` receives a fresh owning COM ref on st == 0.
    let st = unsafe { (api.create_heap2)(device.as_raw(), &desc, &params, &ID3D12Heap::IID, &mut raw) };
    if st != 0 || raw.is_null() {
        return None;
    }
    // SAFETY: `raw` is a valid newly-created `ID3D12Heap` COM pointer owned by us.
    let heap = unsafe { ID3D12Heap::from_raw(raw) };
    prioritize_high(device, &heap);
    let n = STATS[2].fetch_add(1, Relaxed) + 1;
    let total = STATS[3].fetch_add(size, Relaxed) + size;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            heaps = n,
            total_mib = total >> 20,
            "NVAPI CPU-visible GDDR7 upload heaps allocated (pool::CpuBuffer::Upload)"
        );
    }
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::*;

    #[test]
    fn nvapi_cpu_visible_gddr7_buffer_and_placed_heap_land_in_local_vram() {
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1() }.expect("DXGI factory");
        let mut idx = 0;
        let mut nv_adapter = None;
        while let Ok(a) = unsafe { factory.EnumAdapters1(idx) } {
            if unsafe { a.GetDesc1() }.is_ok_and(|d| d.VendorId == 0x10de) {
                nv_adapter = Some(a);
                break;
            }
            idx += 1;
        }
        let Some(adapter1) = nv_adapter else {
            return; // Non-NVIDIA host
        };
        let adapter3: IDXGIAdapter3 = adapter1.cast().unwrap();
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(&adapter1, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
        let device = device.unwrap();
        if !available(&device) {
            return;
        }

        let query = || {
            let (mut l, mut nl) = (
                DXGI_QUERY_VIDEO_MEMORY_INFO::default(),
                DXGI_QUERY_VIDEO_MEMORY_INFO::default(),
            );
            unsafe {
                let _ = adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut l);
                let _ = adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut nl);
            }
            (l.CurrentUsage, nl.CurrentUsage)
        };

        // Warm up D3D12/driver first-allocation per-device metadata before measuring deltas.
        let warm = create_upload_buffer(&device, 64 << 10).expect("NVAPI warm buffer");
        drop(warm);

        // 1. Committed upload buffer lands in LOCAL VRAM, 0 NON_LOCAL
        let (l0, nl0) = query();
        let (buf, ptr) = create_upload_buffer(&device, 64 << 20).expect("NVAPI upload buffer");
        unsafe { std::ptr::write_bytes(ptr, 0x5A, 4096) };
        let (l1, nl1) = query();
        assert!(l1.saturating_sub(l0) >= (64 << 20), "buffer must land in local VRAM: {l0} -> {l1}");
        assert_eq!(nl1.saturating_sub(nl0), 0, "buffer must not consume shared sysmem");
        drop(buf);

        // 2. Upload heap + placed buffer lands in LOCAL VRAM, 0 NON_LOCAL
        let (l2, nl2) = query();
        let heap = create_upload_heap(&device, 64 << 20).expect("NVAPI upload heap");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 << 20,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut placed: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut placed)
                .expect("CreatePlacedResource on NVAPI upload heap");
        }
        let placed = placed.unwrap();
        let mut pptr = std::ptr::null_mut();
        unsafe { placed.Map(0, None, Some(&mut pptr)) }.expect("Map placed resource");
        unsafe { std::ptr::write_bytes(pptr.cast::<u8>(), 0xA5, 4096) };
        let (l3, nl3) = query();
        assert!(l3.saturating_sub(l2) >= (64 << 20), "heap must land in local VRAM: {l2} -> {l3}");
        assert_eq!(nl3.saturating_sub(nl2), 0, "heap must not consume shared sysmem");
        drop(placed);
        drop(heap);

        // 3. Measure GPU read bandwidth: DEFAULT vs NVAPI UPLOAD vs standard SYSMEM UPLOAD.
        let bytes = 128u64 << 20;
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&qdesc) }.unwrap();
        let freq = unsafe { queue.GetTimestampFrequency() }.unwrap() as f64;
        let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let qh_desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 8,
            NodeMask: 0,
        };
        let mut qh: Option<ID3D12QueryHeap> = None;
        unsafe { device.CreateQueryHeap(&qh_desc, &mut qh) }.unwrap();
        let qh = qh.unwrap();
        let make_buf = |ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, sz: u64| -> ID3D12Resource {
            let hp = D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() };
            let bd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: sz,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, state, None, &mut r) }.unwrap();
            r.unwrap()
        };
        let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, bytes);
        let src_def = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_SOURCE, bytes);
        let src_sys = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, bytes);
        let (src_nv, _) = create_upload_buffer(&device, bytes).expect("NVAPI 128 MiB");
        let rb = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 64);

        unsafe {
            // Warm up GPU clocks
            list.CopyBufferRegion(&dst, 0, &src_def, 0, bytes);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for _ in 0..4 {
                list.CopyBufferRegion(&dst, 0, &src_def, 0, bytes);
            }
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            for _ in 0..4 {
                list.CopyBufferRegion(&dst, 0, &src_nv, 0, bytes);
            }
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            for _ in 0..4 {
                list.CopyBufferRegion(&dst, 0, &src_sys, 0, bytes);
            }
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 3);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, &rb, 0);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let ts = std::slice::from_raw_parts(p.cast::<u64>(), 4);
            let gbps = |dt: u64| ((bytes as f64 * 4.0) / 1e9) / (dt as f64 / freq);
            eprintln!(
                "NVAPI GPU copy BW (4x128 MiB): DEFAULT={:.1} GB/s, NVAPI_UPLOAD={:.1} GB/s, SYSMEM_UPLOAD={:.1} GB/s",
                gbps(ts[1].saturating_sub(ts[0])),
                gbps(ts[2].saturating_sub(ts[1])),
                gbps(ts[3].saturating_sub(ts[2])),
            );
            assert!(
                gbps(ts[2].saturating_sub(ts[1])) > gbps(ts[3].saturating_sub(ts[2])) * 3.0,
                "NVAPI UPLOAD must be much faster than PCIe SYSMEM"
            );
        }
    }
}
