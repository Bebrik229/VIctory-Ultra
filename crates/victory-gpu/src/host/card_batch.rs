//! Multi-buffer batched piece-table variant of [`super::CARD_COMPARE`]:
//! collapses scattered 64 KiB piece runs across up to [`SLOTS`] `(now, hashes)`
//! carded buffers and comparison modes into a single compute dispatch.

use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, ID3D12GraphicsCommandList,
};

/// Maximum `(now, hashes)` buffer pairs bound per [`CARD_COMPARE_BATCH`] dispatch.
pub(crate) const SLOTS: usize = 8;

/// Maximum piece index addressable in 27 bits (`2^27 * 64 KiB = 8 TiB`).
pub(crate) const PIECE_LIMIT: u32 = 1 << 27;

/// Packs `(slot: 0..8, mode: 0..3, piece: 0..2^27)` into `job.x`.
#[inline]
pub(crate) const fn pack_job(slot: usize, mode: u32, piece: u32) -> u32 {
    debug_assert!(slot < SLOTS && mode <= 2 && piece < PIECE_LIMIT);
    ((slot as u32) << 29) | ((mode & 3) << 27) | (piece & (PIECE_LIMIT - 1))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SlotBind {
    pub(crate) buf_gpu: u64,
    pub(crate) before_gpu: u64,
    pub(crate) skew: u32,
    pub(crate) size: u32,
}

/// Multi-buffer batched piece-table variant of [`super::CARD_COMPARE`]: one
/// dispatch processes an arbitrary list of `(packed_job, out_at_bytes)` entries
/// across up to 8 `(now, hashes)` buffer pairs (`t0..t7`, `u0..u7`), with `jobs`
/// at `t8` and `differs` at `u8`. Produces bit-identical hashes and `differs`
/// dwords to [`super::CARD_COMPARE`].
pub(crate) const CARD_COMPARE_BATCH: &str = r#"
#define RS "RootConstants(num32BitConstants=17, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), UAV(u8)"
cbuffer Batch : register(b0) {
    uint4 meta0;   // (skew0, size0, skew1, size1)
    uint4 meta1;   // (skew2, size2, skew3, size3)
    uint4 meta2;   // (skew4, size4, skew5, size5)
    uint4 meta3;   // (skew6, size6, skew7, size7)
    uint job_base; // byte offset of first uint2(packed_job, out_at_bytes) in `jobs`
};
ByteAddressBuffer now0 : register(t0);
ByteAddressBuffer now1 : register(t1);
ByteAddressBuffer now2 : register(t2);
ByteAddressBuffer now3 : register(t3);
ByteAddressBuffer now4 : register(t4);
ByteAddressBuffer now5 : register(t5);
ByteAddressBuffer now6 : register(t6);
ByteAddressBuffer now7 : register(t7);
ByteAddressBuffer jobs : register(t8);
RWByteAddressBuffer hashes0 : register(u0);
RWByteAddressBuffer hashes1 : register(u1);
RWByteAddressBuffer hashes2 : register(u2);
RWByteAddressBuffer hashes3 : register(u3);
RWByteAddressBuffer hashes4 : register(u4);
RWByteAddressBuffer hashes5 : register(u5);
RWByteAddressBuffer hashes6 : register(u6);
RWByteAddressBuffer hashes7 : register(u7);
RWByteAddressBuffer differs : register(u8);
groupshared uint4 parts[64];

uint2 slot_meta(uint s) {
    [branch] switch (s) {
        case 0u: return meta0.xy;
        case 1u: return meta0.zw;
        case 2u: return meta1.xy;
        case 3u: return meta1.zw;
        case 4u: return meta2.xy;
        case 5u: return meta2.zw;
        case 6u: return meta3.xy;
        default: return meta3.zw;
    }
}

uint4 load_hash(uint s, uint off) {
    [branch] switch (s) {
        case 0u: return hashes0.Load4(off);
        case 1u: return hashes1.Load4(off);
        case 2u: return hashes2.Load4(off);
        case 3u: return hashes3.Load4(off);
        case 4u: return hashes4.Load4(off);
        case 5u: return hashes5.Load4(off);
        case 6u: return hashes6.Load4(off);
        default: return hashes7.Load4(off);
    }
}

void store_hash(uint s, uint off, uint4 val) {
    [branch] switch (s) {
        case 0u: hashes0.Store4(off, val); break;
        case 1u: hashes1.Store4(off, val); break;
        case 2u: hashes2.Store4(off, val); break;
        case 3u: hashes3.Store4(off, val); break;
        case 4u: hashes4.Store4(off, val); break;
        case 5u: hashes5.Store4(off, val); break;
        case 6u: hashes6.Store4(off, val); break;
        default: hashes7.Store4(off, val); break;
    }
}

#define HASH_NOW(BUF) \
    [loop] \
    for (; at + 7168u < hi; at += 8192u) { \
        uint4 v0 = BUF.Load4(at + 0u); \
        uint4 v1 = BUF.Load4(at + 1024u); \
        uint4 v2 = BUF.Load4(at + 2048u); \
        uint4 v3 = BUF.Load4(at + 3072u); \
        uint4 v4 = BUF.Load4(at + 4096u); \
        uint4 v5 = BUF.Load4(at + 5120u); \
        uint4 v6 = BUF.Load4(at + 6144u); \
        uint4 v7 = BUF.Load4(at + 7168u); \
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
    } \
    [loop] \
    for (; at < hi; at += 1024u) { \
        h = (h ^ BUF.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); \
        h = h.yzwx ^ (h >> 15); \
    }

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint2 job = jobs.Load2(job_base + id.x * 8u);
    uint slot = job.x >> 29u;
    uint compare = (job.x >> 27u) & 3u;
    uint piece = job.x & 0x07FFFFFFu;
    uint out_at = job.y;
    uint2 meta = slot_meta(slot);
    uint skew = meta.x;
    uint size = meta.y;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    [branch] switch (slot) {
        case 0u: { HASH_NOW(now0) break; }
        case 1u: { HASH_NOW(now1) break; }
        case 2u: { HASH_NOW(now2) break; }
        case 3u: { HASH_NOW(now3) break; }
        case 4u: { HASH_NOW(now4) break; }
        case 5u: { HASH_NOW(now5) break; }
        case 6u: { HASH_NOW(now6) break; }
        default: { HASH_NOW(now7) break; }
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (thread < s) {
            uint4 x = (parts[thread] ^ parts[thread + s]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            parts[thread] = x.yzwx ^ (x >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
    uint hash_off = piece * 16u;
    if (compare != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at, (folded << 1u) | (any(h != load_hash(slot, hash_off)) ? 1u : 0u));
        if (compare == 2u) store_hash(slot, hash_off, h);
    } else {
        store_hash(slot, hash_off, h);
    }
}
"#;

/// Whether multi-buffer rehash and compare passes on carded copies are batched
/// through [`CARD_COMPARE_BATCH`] (`VICTORY_CARD_BATCH=0`: off, per-span
/// `card_pass` as before).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BATCH").is_none_or(|v| v != "0"))
}

/// Binds up to [`SLOTS`] `(now, hashes)` buffers and dispatches `count`
/// pre-written `[packed_job, out_at_bytes]` entries starting at `first_job`.
/// `jobs` (`param 9`) and `differs` (`param 18`) must already be bound on `list`.
///
/// # Safety
/// Open list with `batch_root`, `batch_pso`, `jobs`, and `differs` bound; all
/// `slots` and job entries lie within their respective live buffers.
pub(crate) unsafe fn pass(
    list: &ID3D12GraphicsCommandList,
    slots: &[SlotBind],
    primed: &mut bool,
    first_job: u32,
    count: u32,
) -> u64 {
    debug_assert!(!slots.is_empty() && slots.len() <= SLOTS);
    if count == 0 || slots.is_empty() {
        return 0;
    }
    let mut constants = [0u32; 17];
    let pad = slots[0];
    // SAFETY: caller guarantees open list with `batch_root` bound.
    unsafe {
        for (i, slot) in slots.iter().enumerate() {
            constants[i * 2] = slot.skew;
            constants[i * 2 + 1] = slot.size;
            list.SetComputeRootShaderResourceView(1 + i as u32, slot.buf_gpu);
            list.SetComputeRootUnorderedAccessView(10 + i as u32, slot.before_gpu);
        }
        if !*primed {
            for i in slots.len()..SLOTS {
                list.SetComputeRootShaderResourceView(1 + i as u32, pad.buf_gpu);
                list.SetComputeRootUnorderedAccessView(10 + i as u32, pad.before_gpu);
            }
            *primed = true;
        }
    }
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0u32;
    let mut dispatches = 0u64;
    while done < count {
        let n = (count - done).min(MOST);
        constants[16] = (first_job + done) * 8;
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 17, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
        dispatches += 1;
    }
    dispatches
}
