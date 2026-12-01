//! Reclaims resident working-set bloat from NVIDIA/AMD driver shader-cache
//! file mappings (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`, typically 6-9 GB)
//! via gentle 64 MiB `VirtualUnlock` steps (`VICTORY_TRIM_DRIVER_CACHE`, default ON;
//! provenance: Corgansm/victory-corgi 8d943d4f8, Corgan, GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetMappedFileNameW, K32QueryWorkingSetEx};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Host allocations and driver mappings lie at or above 1 TiB; title's below.
const HOST: usize = 1 << 40;
const STEP: usize = 64 << 20;

fn on() -> bool {
    std::env::var_os("VICTORY_TRIM_DRIVER_CACHE").is_none_or(|v| v != "0")
}

static MAPPED: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);
static TOTAL_TRIMMED: AtomicU64 = AtomicU64::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);

/// Runs a single boot-time driver-cache working-set trim pass at `t=25s`
/// (before world entry) and exits, avoiding periodic `VmWorkingSetMutex`
/// contention with `GetWriteWatch` / `MapViewOfFile3` during gameplay.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-dxcache-trim".into())
            .spawn(|| {
                // Wait 25s for device + cached PSO warm-up, completing well before world entry (~75s).
                std::thread::sleep(std::time::Duration::from_secs(25));
                let found = mappings();
                MAPPED.store(found.iter().map(|r| r.1 as u64).sum(), Relaxed);
                let mut trimmed = 0u64;
                for &(base, size) in &found {
                    trimmed += trim(base, size);
                }
                TRIMMED.store(trimmed, Relaxed);
                TOTAL_TRIMMED.fetch_add(trimmed, Relaxed);
                PASSES.fetch_add(1, Relaxed);
                tracing::info!(
                    regions = found.len(),
                    mapped_mb = MAPPED.load(Relaxed) >> 20,
                    trimmed_mb = trimmed >> 20,
                    "driver shader cache trimmed once at boot (VICTORY_TRIM_DRIVER_CACHE)"
                );
            });
        if let Err(e) = spawned {
            tracing::warn!(%e, "no thread to trim driver shader cache");
        }
    });
}

pub(crate) fn line() {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    if !on() || PASSES.load(Relaxed) == 0 {
        return;
    }
    // SAFETY: plain POD struct filled by GlobalMemoryStatusEx.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: valid sized struct pointer.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    tracing::info!(
        "driver shader cache (VICTORY_TRIM_DRIVER_CACHE): {} MB mapped, {} MB trimmed total ({} MB last pass, {} passes); PC available RAM {} MB",
        MAPPED.load(Relaxed) >> 20,
        TOTAL_TRIMMED.load(Relaxed) >> 20,
        TRIMMED.load(Relaxed) >> 20,
        PASSES.load(Relaxed),
        m.ullAvailPhys >> 20
    );
}

fn mappings() -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut at = HOST;
    let mut name = vec![0u16; 1024];
    loop {
        // SAFETY: plain POD struct filled by VirtualQuery.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer and size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        if size == 0 {
            break;
        }
        if info.State == MEM_COMMIT && info.Type == MEM_MAPPED {
            // SAFETY: current process pseudo-handle and owned UTF-16 buffer.
            let n = unsafe {
                K32GetMappedFileNameW(
                    GetCurrentProcess(),
                    base as *const _,
                    name.as_mut_ptr(),
                    name.len() as u32,
                )
            };
            if n != 0 && is_driver_cache(&String::from_utf16_lossy(&name[..n as usize])) {
                found.push((base, size));
            }
        }
        match base.checked_add(size) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    found
}

fn is_driver_cache(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    (path.contains("\\nvidia\\dxcache\\") && path.ends_with(".nvph"))
        || path.contains("\\amd\\dxcache\\")
}

fn trim(base: usize, size: usize) -> u64 {
    let mut resident = 0u64;
    let mut at = base;
    let end = base + size;
    while at < end {
        let n = STEP.min(end - at);
        resident += resident_of(at, n);
        // SAFETY: VirtualUnlock on unlocked file-mapped pages moves clean pages to standby list without unmapping.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::yield_now();
    }
    resident
}

fn resident_of(at: usize, len: usize) -> u64 {
    const SAMPLE: usize = 64 << 10;
    let mut asked: Vec<[usize; 2]> = (0..len.div_ceil(SAMPLE))
        .map(|i| [at + i * SAMPLE, 0])
        .collect();
    if asked.is_empty() {
        return 0;
    }
    // SAFETY: current process pseudo-handle; each entry is `PSAPI_WORKING_SET_EX_INFORMATION` (2 usizes).
    let ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            asked.as_mut_ptr().cast(),
            (asked.len() * 16) as u32,
        )
    } != 0;
    if !ok {
        return 0;
    }
    asked.iter().filter(|a| a[1] & 1 != 0).count() as u64 * SAMPLE as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_cache_paths_matched_accurately() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\User\AppData\Local\NVIDIA\DXCache\fc52a9ddd953f4b6.nvph"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume2\victory-perf\cache\pipelines\host-pipelines.bin"
        ));
    }
}
