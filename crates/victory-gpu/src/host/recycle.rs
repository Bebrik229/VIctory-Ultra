//! Per-recording CPU-mapped buffer recycler for [`super::HostList::upload`]
//! (`VICTORY_UPLOAD_RECYCLE=1`, on by default).
//!
//! Keeps already-created, already-resident, already-mapped `(ID3D12Resource, *mut u8)`
//! buffers across command-list resets by power-of-two size class (`64 KiB ..= 8 MiB`).
//! Once only our pool's COM reference remains (`super::references(&k.buffer) == 1`,
//! meaning the owning `HostList` has completed its GPU fence and cleared `Deferred`)
//! and [`REST_MS`] has elapsed, the buffer is handed out again with zero WDDM
//! residency/mapping syscalls, zero zero-fill traffic, and zero `victory-reaper`
//! `ID3D12Resource::Release` overhead.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_RECYCLE").is_none_or(|v| v != "0"))
}

const REST_MS: u64 = 32;
const LARGEST: u64 = 8 << 20;
const LARGEST_UAV: u64 = 2 << 20;
const MOST: u64 = 256 << 20;
const MOST_UAV: u64 = 96 << 20;
const IDLE_MS: u64 = 10_000;

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Shared = 0,
    Upload = 1,
    Uav = 2,
}

struct Kept {
    buffer: ID3D12Resource,
    data: usize,
    class: u64,
    unheld_since: u64,
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent CPU mapping.
unsafe impl Send for Kept {}

struct Pool {
    kept: Vec<Kept>,
    bytes: u64,
}

static POOLS: [Mutex<Pool>; 3] = [const { Mutex::new(Pool { kept: Vec::new(), bytes: 0 }) }; 3];
static COUNTS: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];

pub(crate) fn class(size: u64) -> Option<u64> {
    (size <= LARGEST).then(|| size.max(1 << 16).next_power_of_two())
}

pub(crate) fn recycled(
    kind: Kind,
    size: u64,
    make: impl FnOnce(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<(ID3D12Resource, *mut u8)> {
    let Some(cls) = class(size).filter(|_| on()) else {
        return make(size);
    };
    if let Some(taken) = take(kind, cls) {
        return Some(taken);
    }
    let (buffer, data) = make(cls)?;
    keep(kind, cls, &buffer, data);
    Some((buffer, data))
}

/// Recycles small device-local `D3D12_HEAP_TYPE_DEFAULT` UAV buffers (such as
/// `card_make_before` piece-hash buffers) so `victory-submit` avoids synchronous
/// WDDM `CreateCommittedResource` + `NtGdiDdDDIWaitForSynchronizationObjectFromCpu` stalls.
pub(crate) fn recycled_uav(
    size: u64,
    mut make: impl FnMut(u64) -> Option<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    let Some(cls) = class(size).filter(|&c| c <= LARGEST_UAV && on()) else {
        return make(size);
    };
    static WARMED: std::sync::Once = std::sync::Once::new();
    if cls == (1 << 16) {
        WARMED.call_once(|| {
            let now = super::now_ms().saturating_sub(REST_MS + 1);
            let mut pre = Vec::with_capacity(16);
            for _ in 0..16 {
                if let Some(buf) = make(1 << 16) {
                    pre.push(buf);
                } else {
                    break;
                }
            }
            if !pre.is_empty() {
                let mut pool = POOLS[Kind::Uav as usize].lock().unwrap_or_else(|e| e.into_inner());
                for buf in pre {
                    if pool.bytes + (1 << 16) <= MOST_UAV {
                        pool.bytes += 1 << 16;
                        pool.kept.push(Kept {
                            buffer: buf,
                            data: 0,
                            class: 1 << 16,
                            unheld_since: now,
                        });
                    }
                }
            }
        });
    }
    if let Some((buf, _)) = take(Kind::Uav, cls) {
        return Some(buf);
    }
    let buffer = make(cls)?;
    keep(Kind::Uav, cls, &buffer, std::ptr::null_mut());
    Some(buffer)
}

fn take(kind: Kind, cls: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let now = super::now_ms();
    let mut pool = POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    let mut found = None;
    let mut evicted = Vec::new();
    let mut gone = 0u64;
    let mut i = 0;
    while i < pool.kept.len() {
        let k = &mut pool.kept[i];
        if super::references(&k.buffer) > 1 {
            k.unheld_since = 0;
            i += 1;
            continue;
        }
        if k.unheld_since == 0 {
            k.unheld_since = now;
        } else if now.saturating_sub(k.unheld_since) >= IDLE_MS {
            let k = pool.kept.swap_remove(i);
            gone += k.class;
            evicted.push(k.buffer);
            COUNTS[kind as usize][3].fetch_add(1, Relaxed);
            continue;
        } else if found.is_none() && k.class == cls && now.saturating_sub(k.unheld_since) >= REST_MS {
            k.unheld_since = 0;
            found = Some((k.buffer.clone(), k.data as *mut u8));
        }
        i += 1;
    }
    pool.bytes = pool.bytes.saturating_sub(gone);
    drop(pool);
    for buf in evicted {
        crate::reaper::dispose(buf);
    }
    if found.is_some() {
        let n = COUNTS[kind as usize][0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() && n >= 128 {
            say(kind);
        }
    }
    found
}

fn keep(kind: Kind, cls: u64, buffer: &ID3D12Resource, data: *mut u8) {
    let most = if matches!(kind, Kind::Uav) { MOST_UAV } else { MOST };
    let mut pool = POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    if pool.bytes + cls > most {
        COUNTS[kind as usize][2].fetch_add(1, Relaxed);
        return;
    }
    pool.bytes += cls;
    pool.kept.push(Kept {
        buffer: buffer.clone(),
        data: data as usize,
        class: cls,
        unheld_since: 0,
    });
    COUNTS[kind as usize][1].fetch_add(1, Relaxed);
}

fn say(kind: Kind) {
    let c = &COUNTS[kind as usize];
    let pool = POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        kind = ["shared", "upload", "uav"][kind as usize],
        again = c[0].load(Relaxed),
        made = c[1].load(Relaxed),
        not_kept = c[2].load(Relaxed),
        let_go = c[3].load(Relaxed),
        kept = pool.kept.len(),
        kept_mb = pool.bytes >> 20,
        "list upload buffers recycled across resets (VICTORY_UPLOAD_RECYCLE)"
    );
}

#[cfg(test)]
mod tests {
    use super::class;

    #[test]
    fn sizes_go_to_powers_of_two_from_64_kib() {
        assert_eq!(class(1), Some(1 << 16));
        assert_eq!(class(1 << 16), Some(1 << 16));
        assert_eq!(class((1 << 16) + 1), Some(1 << 17));
        assert_eq!(class(8 << 20), Some(8 << 20));
        assert_eq!(class((8 << 20) + 1), None);
    }
}
