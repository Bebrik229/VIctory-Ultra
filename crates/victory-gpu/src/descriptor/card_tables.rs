//! Device-local GDDR7 mirrors for host-maintained descriptor lookup tables
//! (`SLOT_REMAP` and `SLOT_STRIDES`).
//!
//! Shaders consult `SLOT_REMAP` (`t251`) and `SLOT_STRIDES` (`t255` / `t252`)
//! on bindless and root-table resource accesses across thousands of draws and
//! dispatches per frame. Leaving those `8 MiB` tables in `D3D12_HEAP_TYPE_UPLOAD`
//! (`MEMORY_POOL_L0` system memory) forced dependent indirection loads across
//! PCIe whenever L2 evicted lines. Keeping CPU writes in mapped staging while
//! copying only dirty `4 KiB` chunks into `D3D12_HEAP_TYPE_DEFAULT` before
//! `ExecuteCommandLists` keeps both tables resident in GDDR7 and L2 cache
//! without changing shader signatures or PSO hashes.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{Host, name};

const CHUNK_BYTES: usize = 4096;
const CHUNK_WORDS_SHIFT: usize = 10; // 1024 u32 words = 4096 bytes

/// Whether `SLOT_STRIDES` (and `SLOT_REMAP`) mirror into device-local `DEFAULT`
/// memory (`VICTORY_CARD_TABLES=1`; off by default on 48 MB L2 GPUs because
/// `SLOT_STRIDES` updates every submission and the resulting `COPY_DEST -> SRV`
/// transitions flush read caches 17x/frame).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_TABLES").is_some_and(|v| v == "1"))
}

/// Whether `SLOT_REMAP` (`t251`, `8 MiB`, 99.99% static in steady state)
/// mirrors into device-local `DEFAULT` GDDR7 memory (`VICTORY_CARD_REMAP_MIRROR=1`,
/// opt-in off by default on 48 MB L2 GPUs, live-toggleable via `VICTORY_AB`).
pub(crate) fn remap_on() -> bool {
    if on() {
        return true;
    }
    if let Some(ab) = crate::ab::pick("VICTORY_CARD_REMAP_MIRROR") {
        return ab;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REMAP_MIRROR").is_some_and(|v| v == "1"))
}

/// Whether `SLOT_REMAP` allocates a `DEFAULT` mirror buffer at heap creation
/// (true when enabled or when `VICTORY_AB` toggles `VICTORY_CARD_REMAP_MIRROR`).
pub(crate) fn remap_configured() -> bool {
    remap_on() || crate::ab::bit("VICTORY_CARD_REMAP_MIRROR").is_some()
}

pub(crate) fn any_configured() -> bool {
    on() || remap_configured()
}

pub(crate) struct DirtyChunks {
    bytes: u64,
    words: Box<[AtomicU64]>,
}

impl DirtyChunks {
    pub(crate) fn new(bytes: u64, initially_dirty: bool) -> Self {
        let chunks = (bytes as usize).div_ceil(CHUNK_BYTES);
        let word_count = chunks.div_ceil(64);
        let mut words = Vec::with_capacity(word_count);
        for w in 0..word_count {
            let init = if !initially_dirty {
                0
            } else if (w + 1) * 64 <= chunks {
                !0u64
            } else {
                let rem = chunks - w * 64;
                (1u64 << rem) - 1
            };
            words.push(AtomicU64::new(init));
        }
        Self {
            bytes,
            words: words.into_boxed_slice(),
        }
    }

    #[inline]
    pub(crate) fn mark_word(&self, word_index: u32) {
        let chunk = (word_index as usize) >> CHUNK_WORDS_SHIFT;
        if let Some(slot) = self.words.get(chunk >> 6) {
            slot.fetch_or(1u64 << (chunk & 63), Ordering::Release);
        }
    }

    pub(crate) fn take_ranges(&self, out: &mut Vec<(u64, u64)>) {
        out.clear();
        if self.bytes == 0 {
            return;
        }
        let mut open: Option<(usize, usize)> = None;
        for (w_idx, slot) in self.words.iter().enumerate() {
            if slot.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut bits = slot.swap(0, Ordering::AcqRel);
            let base = w_idx * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let ones = (bits >> tz).trailing_ones() as usize;
                let lo = base + tz;
                let hi = lo + ones;
                match &mut open {
                    Some((_, prev_hi)) if *prev_hi == lo => *prev_hi = hi,
                    Some((prev_lo, prev_hi)) => {
                        push_clamped(*prev_lo, *prev_hi, self.bytes, out);
                        open = Some((lo, hi));
                    }
                    None => open = Some((lo, hi)),
                }
                bits = if tz + ones >= 64 {
                    0
                } else {
                    bits & !(((1u64 << ones) - 1) << tz)
                };
            }
        }
        if let Some((lo, hi)) = open {
            push_clamped(lo, hi, self.bytes, out);
        }
    }
}

#[inline]
fn push_clamped(lo_chunk: usize, hi_chunk: usize, total_bytes: u64, out: &mut Vec<(u64, u64)>) {
    let off = (lo_chunk * CHUNK_BYTES) as u64;
    let end = ((hi_chunk * CHUNK_BYTES) as u64).min(total_bytes);
    if end > off {
        out.push((off, end - off));
    }
}

pub(crate) struct CardTable {
    pub(crate) staging: ID3D12Resource,
    staging_gpu: u64,
    pub(crate) card: Option<ID3D12Resource>,
    pub(crate) gpu: u64,
    pub(crate) data: usize,
    dirty: DirtyChunks,
}

impl CardTable {
    pub(crate) fn new(
        host: &Host,
        bytes: u64,
        mirror: bool,
        label: &str,
        init: impl FnOnce(*mut u8, usize),
    ) -> Option<Self> {
        let (staging, ptr) = if !mirror {
            host.mapped_card_buffer(bytes, false)
                .or_else(|| host.upload_buffer(bytes))?
        } else {
            host.upload_buffer(bytes)?
        };
        init(ptr, bytes as usize);
        let card = if mirror { host.uav_buffer(bytes) } else { None };
        // SAFETY: live D3D12 buffer resources.
        let (staging_gpu, gpu) = unsafe {
            let s_gpu = staging.GetGPUVirtualAddress();
            let c_gpu = card.as_ref().map_or(s_gpu, |c| c.GetGPUVirtualAddress());
            (s_gpu, c_gpu)
        };
        if let Some(c) = &card {
            name(&staging, || format!("{label} (staging)"));
            name(c, || label.to_owned());
        } else {
            name(&staging, || label.to_owned());
        }
        let has_card = card.is_some();
        Some(Self {
            staging,
            staging_gpu,
            card,
            gpu,
            data: ptr as usize,
            dirty: DirtyChunks::new(bytes, has_card),
        })
    }

    #[inline]
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        self.card.as_ref().unwrap_or(&self.staging)
    }

    #[inline]
    pub(crate) fn active(&self, use_card: bool) -> (u64, &ID3D12Resource) {
        if use_card && let Some(card) = &self.card {
            (self.gpu, card)
        } else {
            (self.staging_gpu, &self.staging)
        }
    }

    #[inline]
    pub(crate) fn write_u32(&self, index: u32, word: u32) {
        // SAFETY: callers validate `index` against the table's word count; single
        // aligned 32-bit write to write-combine staging before setting dirty bit.
        unsafe { (self.data as *mut u32).add(index as usize).write_volatile(word) };
        if self.card.is_some() {
            self.dirty.mark_word(index);
        }
    }

    pub(crate) fn take_dirty(
        &self,
        ranges: &mut Vec<(u64, u64)>,
    ) -> Option<(&ID3D12Resource, &ID3D12Resource)> {
        let card = self.card.as_ref()?;
        self.dirty.take_ranges(ranges);
        if ranges.is_empty() {
            None
        } else {
            Some((&self.staging, card))
        }
    }
}

struct SyncSlot {
    done_fence: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    kept: Vec<ID3D12Resource>,
}

static POOL: Mutex<VecDeque<SyncSlot>> = Mutex::new(VecDeque::new());

/// Records coalesced `CopyBufferRegion` updates and `COPY_DEST -> ALL_SHADER_RESOURCE`
/// barriers for dirty `CardTable` chunks across `tables`. Returns `None` when no
/// chunks were modified since the previous submission.
pub(crate) fn record_table_copies<'a>(
    device: &ID3D12Device,
    fence: &ID3D12Fence,
    signal_fence: u64,
    tables: impl IntoIterator<Item = &'a CardTable>,
) -> Option<ID3D12CommandList> {
    let mut pending: Vec<(ID3D12Resource, ID3D12Resource, Vec<(u64, u64)>)> = Vec::new();
    for table in tables {
        let mut ranges = Vec::new();
        if let Some((staging, card)) = table.take_dirty(&mut ranges) {
            pending.push((staging.clone(), card.clone(), ranges));
        }
    }
    if pending.is_empty() {
        return None;
    }

    // SAFETY: `GetCompletedValue` is free-threaded on a live fence.
    let completed = unsafe { fence.GetCompletedValue() };
    let reused = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.front().is_some_and(|s| completed >= s.done_fence) {
            pool.pop_front()
        } else {
            None
        }
    };

    // SAFETY: reusing a fence-completed command allocator/list or creating a fresh pair.
    let (allocator, list, mut kept) = unsafe {
        match reused {
            Some(mut slot) => {
                slot.kept.clear();
                if slot.allocator.Reset().is_err() || slot.list.Reset(&slot.allocator, None).is_err() {
                    return None;
                }
                (slot.allocator, slot.list, slot.kept)
            }
            None => {
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                name(&list, || "victory: descriptor card tables sync".to_owned());
                (allocator, list, Vec::with_capacity(4))
            }
        }
    };

    let read_states =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    let mut barriers = Vec::with_capacity(pending.len());
    // SAFETY: open direct command list; ranges clamped to buffer sizes; resources kept through `signal_fence`.
    unsafe {
        for (staging, card, ranges) in pending {
            for (off, len) in ranges {
                list.CopyBufferRegion(&card, off, &staging, off, len);
            }
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&card),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: read_states,
                    }),
                },
            });
            kept.push(staging);
            kept.push(card);
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
        if list.Close().is_err() {
            return None;
        }
    }

    let raw_list: ID3D12CommandList = list.cast().ok()?;
    POOL.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(SyncSlot {
            done_fence: signal_fence,
            allocator,
            list,
            kept,
        });
    Some(raw_list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_dirty_coalesces_entire_8mib_into_single_copy() {
        let bytes = 8 * 1024 * 1024;
        let dirty = DirtyChunks::new(bytes, true);
        let mut ranges = Vec::new();
        dirty.take_ranges(&mut ranges);
        assert_eq!(ranges, vec![(0, bytes)]);

        // Immediately clean until written again.
        dirty.take_ranges(&mut ranges);
        assert!(ranges.is_empty());
    }

    #[test]
    fn dirty_chunks_coalesce_across_word_boundaries_and_clamp_tail() {
        let bytes = 65 * 4096 + 1024; // 66 chunks, last chunk partial (1024 B)
        let dirty = DirtyChunks::new(bytes, false);
        let mut ranges = Vec::new();
        dirty.take_ranges(&mut ranges);
        assert!(ranges.is_empty());

        // Mark chunk 63 (last bit of word 0) and chunk 64 (first bit of word 1): must coalesce!
        dirty.mark_word(63 * 1024 + 511);
        dirty.mark_word(64 * 1024);
        // Also mark final partial chunk 65 (separated ONLY if we leave a gap, so test gap + tail separately).
        dirty.take_ranges(&mut ranges);
        assert_eq!(ranges, vec![(63 * 4096, 2 * 4096)]);

        // Mark isolated chunk 2 and final partial chunk 65.
        dirty.mark_word(2 * 1024 + 7);
        dirty.mark_word(65 * 1024 + 3);
        dirty.take_ranges(&mut ranges);
        assert_eq!(ranges, vec![(2 * 4096, 4096), (65 * 4096, 1024)]);
    }
}
