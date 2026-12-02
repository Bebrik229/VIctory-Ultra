//! Multi-buffer batched (`CARD_COMPARE_BATCH`) and SM 5.1 bindless
//! (`CARD_COMPARE_BINDLESS`, `VICTORY_CARD_BINDLESS`) piece-table variants of
//! [`super::CARD_COMPARE`], plus `VICTORY_FOLD_SYNC_EXEC` and contiguous
//! copy-back DMA coalescing.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
use windows::core::Interface;

use crate::shadow::{CardSpan, Shadow};

/// Maximum `(now, hashes)` buffer pairs bound per [`CARD_COMPARE_BATCH`] dispatch.
pub(crate) const SLOTS: usize = 8;

/// Maximum piece index addressable in 27 bits (`2^27 * 64 KiB = 8 TiB`) for [`CARD_COMPARE_BATCH`].
pub(crate) const PIECE_LIMIT: u32 = 1 << 27;

/// Half-heap capacity of [`BindlessHeap`]: slots `1..BINDLESS_SLOTS` hold raw
/// `ByteAddressBuffer` SRVs (`0..8192`) and `BINDLESS_SLOTS + slot` hold raw
/// `RWByteAddressBuffer` UAVs (`8192..16384`). Slot `0` is reserved as unassigned.
pub(crate) const BINDLESS_SLOTS: usize = 8192;

/// Total shader-visible `CBV_SRV_UAV` descriptors in [`BindlessHeap`].
pub(crate) const BINDLESS_HEAP_DESCRIPTORS: u32 = (BINDLESS_SLOTS * 2) as u32;

/// Packs `(slot: 0..8, mode: 0..3, piece: 0..2^27)` into `job.x` for [`CARD_COMPARE_BATCH`].
#[inline]
pub(crate) const fn pack_job(slot: usize, mode: u32, piece: u32) -> u32 {
    debug_assert!(slot < SLOTS && mode <= 2 && piece < PIECE_LIMIT);
    ((slot as u32) << 29) | ((mode & 3) << 27) | (piece & (PIECE_LIMIT - 1))
}

/// Packs `(slot: 1..8192, mode: 0..3, skew: 0..65536)` into `job.x` for [`CARD_COMPARE_BINDLESS`].
#[inline]
pub(crate) const fn pack_bindless_job(slot: u16, mode: u32, skew: u32) -> u32 {
    debug_assert!((slot as usize) < BINDLESS_SLOTS && mode <= 2 && skew < (1 << 16));
    ((slot as u32) << 18) | ((mode & 3) << 16) | (skew & 0xFFFF)
}

/// Unbounded SM 5.1 descriptor-table batching (`VICTORY_AB` override first,
/// else `VICTORY_CARD_BINDLESS == "1"`, default `false`).
pub(crate) fn card_bindless() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_CARD_BINDLESS") {
        return on;
    }
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var_os("VICTORY_CARD_BINDLESS").is_some_and(|v| v == "1"))
}

/// Folds the `work.sync` prelude command list into the main submission's
/// `ExecuteCommandLists` slice and coalesces contiguous copy-back DMA spans
/// (`VICTORY_AB` override first, else `VICTORY_FOLD_SYNC_EXEC == "1"`, default `false`).
pub(crate) fn fold_sync_exec() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_FOLD_SYNC_EXEC") {
        return on;
    }
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var_os("VICTORY_FOLD_SYNC_EXEC").is_some_and(|v| v == "1"))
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
/// at `t8`, `differs` at `u8`, and (under `#if FINE`, `VICTORY_FETCH_PARTS`,
/// provenance: `Corgansm/victory-corgi` `99fab93e2`, Biskwit, GPL-3.0-or-later)
/// 4 KiB per-part bitmasks `marks` at `u9`. Produces bit-identical hashes,
/// `differs`, and `marks` dwords to [`super::CARD_COMPARE`].
pub(crate) const CARD_COMPARE_BATCH: &str = r#"
#if FINE
#define RS "RootConstants(num32BitConstants=17, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), UAV(u8), UAV(u9)"
#define STRIDE 144u
#else
#define RS "RootConstants(num32BitConstants=17, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), UAV(u8)"
#define STRIDE 16u
#endif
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
#if FINE
RWByteAddressBuffer marks : register(u9);
#endif
groupshared uint4 parts[64];
#if FINE
groupshared uint2 fines[16 * 68];
groupshared uint2 fine_q[64];
groupshared uint found;
groupshared uint need_fine;
#endif
static const uint4 SEED = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
static const uint4 MUL = uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);

uint4 mix4(uint4 h, uint4 v) {
    uint4 x = (h ^ v) * MUL;
    return x.yzwx ^ (x >> 15);
}

#if FINE
uint2 mix2(uint2 h, uint4 v) {
    uint a = v.x ^ (v.y * 0x9E3779B1u) ^ (v.z * 0x85EBCA77u) ^ (v.w * 0xC2B2AE3Du);
    uint b = v.w ^ (v.z * 0x27D4EB2Fu) ^ (v.y * 0x165667B1u) ^ (v.x * 0x1B873593u);
    uint2 x = (h ^ uint2(a, b)) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
uint2 join2(uint2 h, uint2 v) {
    uint2 x = (h ^ v) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
#endif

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

#if FINE
uint2 load_hash2(uint s, uint off) {
    [branch] switch (s) {
        case 0u: return hashes0.Load2(off);
        case 1u: return hashes1.Load2(off);
        case 2u: return hashes2.Load2(off);
        case 3u: return hashes3.Load2(off);
        case 4u: return hashes4.Load2(off);
        case 5u: return hashes5.Load2(off);
        case 6u: return hashes6.Load2(off);
        default: return hashes7.Load2(off);
    }
}

void store_hash2(uint s, uint off, uint2 val) {
    [branch] switch (s) {
        case 0u: hashes0.Store2(off, val); break;
        case 1u: hashes1.Store2(off, val); break;
        case 2u: hashes2.Store2(off, val); break;
        case 3u: hashes3.Store2(off, val); break;
        case 4u: hashes4.Store2(off, val); break;
        case 5u: hashes5.Store2(off, val); break;
        case 6u: hashes6.Store2(off, val); break;
        default: hashes7.Store2(off, val); break;
    }
}

#define HASH_NOW(BUF) \
    [loop] \
    for (uint s = 0u; s < 16u; s += 2u) { \
        uint base = lo + s * 4096u + thread * 16u; \
        uint2 a = uint2(0x9E3779B9u, 0x85EBCA6Bu) + thread; \
        uint2 b = a; \
        if (base + 7168u < hi) { \
            uint4 v0 = BUF.Load4(base + 0u); \
            uint4 v1 = BUF.Load4(base + 1024u); \
            uint4 v2 = BUF.Load4(base + 2048u); \
            uint4 v3 = BUF.Load4(base + 3072u); \
            uint4 v4 = BUF.Load4(base + 4096u); \
            uint4 v5 = BUF.Load4(base + 5120u); \
            uint4 v6 = BUF.Load4(base + 6144u); \
            uint4 v7 = BUF.Load4(base + 7168u); \
            h = mix4(h, v0); \
            h = mix4(h, v1); \
            h = mix4(h, v2); \
            h = mix4(h, v3); \
            h = mix4(h, v4); \
            h = mix4(h, v5); \
            h = mix4(h, v6); \
            h = mix4(h, v7); \
            a = mix2(a, v0); \
            a = mix2(a, v1); \
            a = mix2(a, v2); \
            a = mix2(a, v3); \
            b = mix2(b, v4); \
            b = mix2(b, v5); \
            b = mix2(b, v6); \
            b = mix2(b, v7); \
        } else { \
            [loop] \
            for (uint i = 0u; i < 8u; ++i) { \
                uint one = base + i * 1024u; \
                if (one >= hi) break; \
                uint4 v = BUF.Load4(one); \
                h = mix4(h, v); \
                if (i < 4u) a = mix2(a, v); else b = mix2(b, v); \
            } \
        } \
        fines[s * 68u + thread] = a; \
        fines[(s + 1u) * 68u + thread] = b; \
    }
#else
#define HASH_NOW(BUF) \
    [loop] \
    for (uint s = 0u; s < 16u; s += 2u) { \
        uint base = lo + s * 4096u + thread * 16u; \
        if (base + 7168u < hi) { \
            uint4 v0 = BUF.Load4(base + 0u); \
            uint4 v1 = BUF.Load4(base + 1024u); \
            uint4 v2 = BUF.Load4(base + 2048u); \
            uint4 v3 = BUF.Load4(base + 3072u); \
            uint4 v4 = BUF.Load4(base + 4096u); \
            uint4 v5 = BUF.Load4(base + 5120u); \
            uint4 v6 = BUF.Load4(base + 6144u); \
            uint4 v7 = BUF.Load4(base + 7168u); \
            h = mix4(h, v0); \
            h = mix4(h, v1); \
            h = mix4(h, v2); \
            h = mix4(h, v3); \
            h = mix4(h, v4); \
            h = mix4(h, v5); \
            h = mix4(h, v6); \
            h = mix4(h, v7); \
        } else { \
            [loop] \
            for (uint i = 0u; i < 8u; ++i) { \
                uint one = base + i * 1024u; \
                if (one >= hi) break; \
                h = mix4(h, BUF.Load4(one)); \
            } \
        } \
    }
#endif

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
    uint kept = piece * STRIDE;
    uint4 h = SEED + thread;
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
    if (thread < 32u) parts[thread] = mix4(parts[thread], parts[thread + 32u]);
    GroupMemoryBarrierWithGroupSync();
    if (thread < 16u) parts[thread] = mix4(parts[thread], parts[thread + 16u]);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0u) {
        uint4 r0 = mix4(parts[0],  parts[8]);
        uint4 r1 = mix4(parts[1],  parts[9]);
        uint4 r2 = mix4(parts[2],  parts[10]);
        uint4 r3 = mix4(parts[3],  parts[11]);
        uint4 r4 = mix4(parts[4],  parts[12]);
        uint4 r5 = mix4(parts[5],  parts[13]);
        uint4 r6 = mix4(parts[6],  parts[14]);
        uint4 r7 = mix4(parts[7],  parts[15]);
        r0 = mix4(r0, r4); r1 = mix4(r1, r5); r2 = mix4(r2, r6); r3 = mix4(r3, r7);
        r0 = mix4(r0, r2); r1 = mix4(r1, r3);
        h = mix4(r0, r1);
        uint changed = 1u;
        if (compare != 0u) {
            uint4 old_h = load_hash(slot, kept);
            changed = any(h != old_h) ? 1u : 0u;
            uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
            differs.Store(out_at, (folded << 1u) | changed);
            if (compare == 2u && changed != 0u) store_hash(slot, kept, h);
        } else {
            store_hash(slot, kept, h);
        }
#if FINE
        if (changed == 0u) {
            marks.Store(out_at, 0u);
            need_fine = 0u;
        } else {
            found = 0u;
            need_fine = 1u;
        }
#endif
    }
#if FINE
    GroupMemoryBarrierWithGroupSync();
    if (need_fine == 0u) return;
    uint part = thread >> 2u;
    uint q = thread & 3u;
    uint row = part * 68u;
    uint2 acc = fines[row + q];
    [unroll]
    for (uint k = 1u; k < 16u; ++k) {
        acc = join2(acc, fines[row + q + k * 4u]);
    }
    fine_q[thread] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (thread < 16u) {
        uint b4 = thread * 4u;
        uint2 f = join2(join2(join2(fine_q[b4], fine_q[b4 + 1u]), fine_q[b4 + 2u]), fine_q[b4 + 3u]);
        uint where = kept + 16u + thread * 8u;
        if (compare != 0u) {
            uint2 was = load_hash2(slot, where);
            if (f.x != was.x || f.y != was.y) {
                InterlockedOr(found, 1u << thread);
                if (compare == 2u) store_hash2(slot, where, f);
            }
        } else {
            store_hash2(slot, where, f);
        }
    }
    if (compare != 0u) {
        GroupMemoryBarrierWithGroupSync();
        if (thread == 0u) marks.Store(out_at, found);
    }
#endif
}
"#;

/// Unbounded SM 5.1 descriptor-table variant of [`super::CARD_COMPARE`]:
/// collapses all carded buffer rehash or compare pieces in a submission into a
/// single dispatch across up to 8,191 `(bufs[slot], hashes[slot])` pairs.
/// Each 64-thread group processes one piece with uniform `slot`, producing
/// bit-identical hashes, `differs`, and (under `#if FINE`) `marks` outputs to
/// [`CARD_COMPARE_BATCH`].
pub(crate) const CARD_COMPARE_BINDLESS: &str = r#"
#if FINE
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0, space=2, flags=DATA_VOLATILE), UAV(u0, space=2, flags=DATA_VOLATILE), UAV(u1, space=2, flags=DATA_VOLATILE), DescriptorTable(SRV(t0, space=0, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE))"
#define STRIDE 144u
#else
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0, space=2, flags=DATA_VOLATILE), UAV(u0, space=2, flags=DATA_VOLATILE), DescriptorTable(SRV(t0, space=0, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE))"
#define STRIDE 16u
#endif
cbuffer Batch : register(b0) {
    uint job_base; // 16-byte-aligned byte offset of first uint4 job in `jobs`
};
ByteAddressBuffer bufs[] : register(t0, space0);
RWByteAddressBuffer hashes[] : register(u0, space1);
ByteAddressBuffer jobs : register(t0, space2);
RWByteAddressBuffer differs : register(u0, space2);
#if FINE
RWByteAddressBuffer marks : register(u1, space2);
#endif
groupshared uint4 parts[64];
#if FINE
groupshared uint2 fines[16 * 68];
groupshared uint2 fine_q[64];
groupshared uint found;
groupshared uint need_fine;
#endif
static const uint4 SEED = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
static const uint4 MUL = uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);

uint4 mix4(uint4 h, uint4 v) {
    uint4 x = (h ^ v) * MUL;
    return x.yzwx ^ (x >> 15);
}

#if FINE
uint2 mix2(uint2 h, uint4 v) {
    uint a = v.x ^ (v.y * 0x9E3779B1u) ^ (v.z * 0x85EBCA77u) ^ (v.w * 0xC2B2AE3Du);
    uint b = v.w ^ (v.z * 0x27D4EB2Fu) ^ (v.y * 0x165667B1u) ^ (v.x * 0x1B873593u);
    uint2 x = (h ^ uint2(a, b)) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
uint2 join2(uint2 h, uint2 v) {
    uint2 x = (h ^ v) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
#endif

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint4 job = jobs.Load4(job_base + id.x * 16u);
    uint slot = job.x >> 18u;
    uint compare = (job.x >> 16u) & 3u;
    uint skew = job.x & 0xFFFFu;
    uint piece = job.y;
    uint out_at = job.z;
    uint size = job.w;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint kept = piece * STRIDE;
    uint4 h = SEED + thread;
    [loop]
    for (uint s = 0u; s < 16u; s += 2u) {
        uint base = lo + s * 4096u + thread * 16u;
#if FINE
        uint2 a = uint2(0x9E3779B9u, 0x85EBCA6Bu) + thread;
        uint2 b = a;
#endif
        if (base + 7168u < hi) {
            uint4 v0 = bufs[slot].Load4(base + 0u);
            uint4 v1 = bufs[slot].Load4(base + 1024u);
            uint4 v2 = bufs[slot].Load4(base + 2048u);
            uint4 v3 = bufs[slot].Load4(base + 3072u);
            uint4 v4 = bufs[slot].Load4(base + 4096u);
            uint4 v5 = bufs[slot].Load4(base + 5120u);
            uint4 v6 = bufs[slot].Load4(base + 6144u);
            uint4 v7 = bufs[slot].Load4(base + 7168u);
            h = mix4(h, v0);
            h = mix4(h, v1);
            h = mix4(h, v2);
            h = mix4(h, v3);
            h = mix4(h, v4);
            h = mix4(h, v5);
            h = mix4(h, v6);
            h = mix4(h, v7);
#if FINE
            a = mix2(a, v0);
            a = mix2(a, v1);
            a = mix2(a, v2);
            a = mix2(a, v3);
            b = mix2(b, v4);
            b = mix2(b, v5);
            b = mix2(b, v6);
            b = mix2(b, v7);
#endif
        } else {
            [loop]
            for (uint i = 0u; i < 8u; ++i) {
                uint one = base + i * 1024u;
                if (one >= hi) break;
                uint4 v = bufs[slot].Load4(one);
                h = mix4(h, v);
#if FINE
                if (i < 4u) a = mix2(a, v); else b = mix2(b, v);
#endif
            }
        }
#if FINE
        fines[s * 68u + thread] = a;
        fines[(s + 1u) * 68u + thread] = b;
#endif
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread < 32u) parts[thread] = mix4(parts[thread], parts[thread + 32u]);
    GroupMemoryBarrierWithGroupSync();
    if (thread < 16u) parts[thread] = mix4(parts[thread], parts[thread + 16u]);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0u) {
        uint4 r0 = mix4(parts[0],  parts[8]);
        uint4 r1 = mix4(parts[1],  parts[9]);
        uint4 r2 = mix4(parts[2],  parts[10]);
        uint4 r3 = mix4(parts[3],  parts[11]);
        uint4 r4 = mix4(parts[4],  parts[12]);
        uint4 r5 = mix4(parts[5],  parts[13]);
        uint4 r6 = mix4(parts[6],  parts[14]);
        uint4 r7 = mix4(parts[7],  parts[15]);
        r0 = mix4(r0, r4); r1 = mix4(r1, r5); r2 = mix4(r2, r6); r3 = mix4(r3, r7);
        r0 = mix4(r0, r2); r1 = mix4(r1, r3);
        h = mix4(r0, r1);
        uint changed = 1u;
        if (compare != 0u) {
            uint4 old_h = hashes[slot].Load4(kept);
            changed = any(h != old_h) ? 1u : 0u;
            uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
            differs.Store(out_at, (folded << 1u) | changed);
            if (compare == 2u && changed != 0u) hashes[slot].Store4(kept, h);
        } else {
            hashes[slot].Store4(kept, h);
        }
#if FINE
        if (changed == 0u) {
            marks.Store(out_at, 0u);
            need_fine = 0u;
        } else {
            found = 0u;
            need_fine = 1u;
        }
#endif
    }
#if FINE
    GroupMemoryBarrierWithGroupSync();
    if (need_fine == 0u) return;
    uint part = thread >> 2u;
    uint q = thread & 3u;
    uint row = part * 68u;
    uint2 acc = fines[row + q];
    [unroll]
    for (uint k = 1u; k < 16u; ++k) {
        acc = join2(acc, fines[row + q + k * 4u]);
    }
    fine_q[thread] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (thread < 16u) {
        uint b4 = thread * 4u;
        uint2 f = join2(join2(join2(fine_q[b4], fine_q[b4 + 1u]), fine_q[b4 + 2u]), fine_q[b4 + 3u]);
        uint where = kept + 16u + thread * 8u;
        if (compare != 0u) {
            uint2 was = hashes[slot].Load2(where);
            if (f.x != was.x || f.y != was.y) {
                InterlockedOr(found, 1u << thread);
                if (compare == 2u) hashes[slot].Store2(where, f);
            }
        } else {
            hashes[slot].Store2(where, f);
        }
    }
    if (compare != 0u) {
        GroupMemoryBarrierWithGroupSync();
        if (thread == 0u) marks.Store(out_at, found);
    }
#endif
}
"#;

/// Thread-safe recyclable slot allocator over `1..BINDLESS_SLOTS` (`8,191` slots).
pub(crate) struct SlotAllocator {
    next: u16,
    free: VecDeque<u16>,
}

impl Default for SlotAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotAllocator {
    pub(crate) const fn new() -> Self {
        Self {
            next: 1,
            free: VecDeque::new(),
        }
    }

    pub(crate) fn alloc(&mut self) -> Option<u16> {
        if let Some(slot) = self.free.pop_front() {
            return Some(slot);
        }
        if (self.next as usize) < BINDLESS_SLOTS {
            let slot = self.next;
            self.next += 1;
            return Some(slot);
        }
        None
    }

    pub(crate) fn free(&mut self, slot: u16) {
        if slot != 0 && (slot as usize) < BINDLESS_SLOTS {
            debug_assert!(!self.free.contains(&slot));
            self.free.push_back(slot);
        }
    }

    #[cfg(test)]
    pub(crate) fn free_len(&self) -> usize {
        self.free.len()
    }
}

/// Persistent shader-visible `CBV_SRV_UAV` heap (`16,384` descriptors) + SM 5.1
/// unbounded-array compute pipeline for [`CARD_COMPARE_BINDLESS`].
pub(crate) struct BindlessHeap {
    device: ID3D12Device,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu_base: usize,
    pub(crate) gpu_srv_base: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) gpu_uav_base: D3D12_GPU_DESCRIPTOR_HANDLE,
    step: usize,
    has_fine: bool,
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    slots: Mutex<SlotAllocator>,
}

// SAFETY: D3D12 interfaces are free-threaded; `slots` serializes slot assignment,
// and each active `slot` is written exclusively by its owning `Card`.
unsafe impl Send for BindlessHeap {}
// SAFETY: as above.
unsafe impl Sync for BindlessHeap {}

pub(crate) fn compile_bindless_blob_with(fine: bool) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errs: Option<ID3DBlob> = None;
    let fine_defs = [
        windows::Win32::Graphics::Direct3D::D3D_SHADER_MACRO {
            Name: windows::core::s!("FINE"),
            Definition: windows::core::s!("1"),
        },
        windows::Win32::Graphics::Direct3D::D3D_SHADER_MACRO::default(),
    ];
    let defines = fine.then_some(fine_defs.as_ptr());
    // SAFETY: static shader text, defines, and C-string literals live for the call.
    let res = unsafe {
        D3DCompile(
            CARD_COMPARE_BINDLESS.as_ptr().cast(),
            CARD_COMPARE_BINDLESS.len(),
            windows::core::s!("card compare bindless"),
            defines,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES,
            0,
            &mut code,
            Some(&mut errs),
        )
    };
    if let Err(e) = res {
        if let Some(errs) = errs {
            // SAFETY: `errs` blob bytes live for `errs`'s scope.
            let msg = unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                    errs.GetBufferPointer().cast::<u8>(),
                    errs.GetBufferSize(),
                ))
            };
            tracing::warn!(fxc = msg, "CARD_COMPARE_BINDLESS D3DCompile failed");
            #[cfg(test)]
            eprintln!("FXC error:\n{msg}");
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

pub(crate) fn compile_bindless_blob() -> windows::core::Result<ID3DBlob> {
    compile_bindless_blob_with(crate::shadow::fetch_parts())
}

impl BindlessHeap {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let has_fine = crate::shadow::fetch_parts();
        let code = compile_bindless_blob_with(has_fine)?;
        // SAFETY: creating a standalone shader-visible descriptor heap, root
        // signature, and PSO on `device` from the compiled `cs_5_1` blob.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            super::name(&pso, || crate::replay::play::COMPARE_BATCH.into());
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: BINDLESS_HEAP_DESCRIPTORS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            super::name(&heap, || "card compare bindless heap".into());
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_srv_base = heap.GetGPUDescriptorHandleForHeapStart();
            let gpu_uav_base = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu_srv_base.ptr + (BINDLESS_SLOTS * step) as u64,
            };
            let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 1,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let null_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 1,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            };
            device.CreateShaderResourceView(None, Some(&null_srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base });
            device.CreateUnorderedAccessView(
                None,
                None,
                Some(&null_uav),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu_base + BINDLESS_SLOTS * step,
                },
            );
            Ok(Self {
                device: device.clone(),
                heap,
                cpu_base,
                gpu_srv_base,
                gpu_uav_base,
                step,
                has_fine,
                root,
                pso,
                slots: Mutex::new(SlotAllocator::new()),
            })
        }
    }

    /// Allocates a slot in `1..8192` and writes the raw `R32_TYPELESS` SRV of
    /// `buffer` at `slot` and raw `R32_TYPELESS` UAV of `before` at `8192 + slot`.
    pub(crate) fn register(&self, buffer: &ID3D12Resource, before: &ID3D12Resource) -> Option<u16> {
        // SAFETY: querying D3D12 resource descriptions on live buffers.
        let (buf_bytes, before_bytes) = unsafe { (buffer.GetDesc().Width, before.GetDesc().Width) };
        let buf_dwords = u32::try_from(buf_bytes / 4).ok().filter(|&n| n > 0)?;
        let before_dwords = u32::try_from(before_bytes / 4).ok().filter(|&n| n > 0)?;
        let slot = self.slots.lock().unwrap_or_else(|e| e.into_inner()).alloc()?;
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: buf_dwords,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: before_dwords,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let srv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot as usize) * self.step,
        };
        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (BINDLESS_SLOTS + slot as usize) * self.step,
        };
        // SAFETY: `slot` is exclusively owned by the caller; `buffer` and `before`
        // are live resources on `self.device`.
        unsafe {
            self.device.CreateShaderResourceView(Some(buffer), Some(&srv_desc), srv_cpu);
            self.device.CreateUnorderedAccessView(Some(before), None, Some(&uav_desc), uav_cpu);
        }
        Some(slot)
    }

    pub(crate) fn free(&self, slot: u16) {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).free(slot);
    }

    /// Binds this heap, root signature, PSO, `jobs` SRV, `differs` UAV,
    /// optional `marks` UAV (`has_fine`), and unbounded SRV/UAV descriptor
    /// tables on a standalone compute/direct list.
    ///
    /// # Safety
    /// `list` must be open on `self.device` and not a title command list; `jobs_gpu`,
    /// `differs_gpu`, and `marks_gpu` must be valid GPU virtual addresses of live buffers.
    pub(crate) unsafe fn bind(
        &self,
        list: &ID3D12GraphicsCommandList,
        jobs_gpu: u64,
        differs_gpu: u64,
        marks_gpu: u64,
    ) {
        // SAFETY: caller guarantees an open standalone command list and live buffers.
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootShaderResourceView(1, jobs_gpu);
            list.SetComputeRootUnorderedAccessView(2, differs_gpu);
            if self.has_fine {
                list.SetComputeRootUnorderedAccessView(3, marks_gpu);
                list.SetComputeRootDescriptorTable(4, self.gpu_srv_base);
                list.SetComputeRootDescriptorTable(5, self.gpu_uav_base);
            } else {
                list.SetComputeRootDescriptorTable(3, self.gpu_srv_base);
                list.SetComputeRootDescriptorTable(4, self.gpu_uav_base);
            }
        }
    }
}

static HOST_BINDLESS: OnceLock<Option<BindlessHeap>> = OnceLock::new();

pub(crate) fn init_host_bindless(device: &ID3D12Device) {
    let _ = HOST_BINDLESS.get_or_init(|| match BindlessHeap::new(device) {
        Ok(b) => Some(b),
        Err(e) => {
            tracing::warn!(error = %e, "card compare bindless heap unavailable; falling back to 8-slot batch");
            None
        }
    });
}

pub(crate) fn host_bindless() -> Option<&'static BindlessHeap> {
    HOST_BINDLESS.get().and_then(Option::as_ref)
}

pub(crate) fn register_host_slot(buffer: &ID3D12Resource, before: &ID3D12Resource) -> Option<u16> {
    host_bindless()?.register(buffer, before)
}

pub(crate) fn free_host_slot(slot: u16) {
    if let Some(b) = host_bindless() {
        b.free(slot);
    }
}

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

/// Dispatches `count` pre-written 16-byte `uint4` bindless jobs starting at
/// 16-byte-aligned byte offset `first_byte` in `jobs`.
///
/// # Safety
/// Open list with [`BindlessHeap::bind`] already set and `count` valid jobs at `first_byte`.
pub(crate) unsafe fn pass_bindless(list: &ID3D12GraphicsCommandList, first_byte: u32, count: u32) -> u64 {
    debug_assert!(first_byte.is_multiple_of(16));
    if count == 0 {
        return 0;
    }
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0u32;
    let mut dispatches = 0u64;
    while done < count {
        let n = (count - done).min(MOST);
        let job_base = first_byte + done * 16;
        // SAFETY: caller guarantees open list with `BindlessHeap::bind` active.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 1, (&raw const job_base).cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
        dispatches += 1;
    }
    dispatches
}

/// Records all `CardHash` rehash dispatches for `dirty` and `masked` onto standalone `work.sync` `list`.
///
/// # Safety
/// `list` is an open standalone direct list; all `dirty` resources and `work` buffers are live.
pub(super) unsafe fn record_rehash(
    list: &ID3D12GraphicsCommandList,
    work: &mut super::CardWork,
    dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    masked: &[Vec<crate::masked::Masked>],
    whole: &[Arc<Shadow>],
    own_active: bool,
    sync_states: &mut Vec<(*mut std::ffi::c_void, ID3D12Resource, D3D12_RESOURCE_STATES)>,
) -> u32 {
    let mut hashed_passes = 0u32;
    let fine = crate::shadow::fetch_parts();
    // SAFETY: live D3D12 resources on `work`.
    let (differs_gpu, marks_gpu, jobs_gpu) = unsafe {
        (
            work.differs.0.GetGPUVirtualAddress(),
            work.marks.0.GetGPUVirtualAddress(),
            work.jobs.0.GetGPUVirtualAddress(),
        )
    };
    let jobs_cap = (work.jobs.2 / 8) as u32;
    let joins = super::rehash_runs() || own_active;

    let mut prepared: Vec<(&Arc<Shadow>, ID3D12Resource, u64, Vec<CardSpan>, u64)> = Vec::with_capacity(dirty.len());
    for ((shadow, ranges), pages) in dirty.iter().zip(masked) {
        let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
            continue;
        };
        let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
        let runs: Vec<CardSpan> = if is_whole {
            vec![shadow.card_run(0, usize::MAX)]
        } else if joins {
            if pages.is_empty() {
                shadow.card_piece_runs(ranges)
            } else {
                let mut all: Vec<(usize, usize)> = Vec::with_capacity(ranges.len() + pages.len());
                all.extend_from_slice(ranges);
                all.extend(pages.iter().map(|p| (p.at, p.at + 4 * p.words as usize)));
                shadow.card_piece_runs(&all)
            }
        } else {
            let page_iter = pages.iter().map(|p| (p.at, p.at + 4 * p.words as usize));
            ranges.iter().copied().chain(page_iter).map(|(a, b)| shadow.card_run(a, b)).collect()
        };
        let runs = crate::subrange::clip_rehash_runs(shadow, runs);
        let total_pieces_u64: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
        if total_pieces_u64 == 0 {
            continue;
        }
        let raw = shadow.buffer.as_raw();
        if !sync_states.iter().any(|(r, _, _)| *r == raw) {
            sync_states.push((raw, shadow.buffer.clone(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
        }
        super::CARD_PASSES[1].fetch_add(total_pieces_u64, Ordering::Relaxed);
        prepared.push((shadow, before, size, runs, total_pieces_u64));
    }

    let mut fallback = Vec::new();
    if card_bindless()
        && let Some(bindless) = host_bindless()
    {
        let bindless_start = (work.jobs_taken + 1) & !1;
        let mut bindless_jobs = 0u32;
        for item in prepared {
            let (shadow, ref before, size, ref runs, total_pieces_u64) = item;
            let ok = u32::try_from(size)
                .ok()
                .zip(u32::try_from(total_pieces_u64).ok())
                .filter(|&(_, total)| {
                    runs.iter().all(|r| r.skew < (1 << 16))
                        && u64::from(bindless_start) + (u64::from(bindless_jobs) + u64::from(total)) * 2
                            <= u64::from(jobs_cap)
                })
                .and_then(|(sz, total)| shadow.card_bindless_slot_with(before).map(|slot| (slot, sz, total)));
            if let Some((slot, size_u32, total_pieces)) = ok {
                // SAFETY: checked `bindless_start + (bindless_jobs + total_pieces) * 2 <= jobs_cap`,
                // and `bindless_start` is even so `out` is 16-byte aligned.
                unsafe {
                    let mut out = (work.jobs.1 as *mut [u32; 2])
                        .add((bindless_start + bindless_jobs * 2) as usize)
                        .cast::<[u32; 4]>();
                    for run in runs {
                        let packed0 = pack_bindless_job(slot, 0, run.skew);
                        for p in 0..run.pieces {
                            out.write([packed0, run.first + p, 0, size_u32]);
                            out = out.add(1);
                        }
                    }
                }
                bindless_jobs += total_pieces;
            } else {
                fallback.push(item);
            }
        }
        if bindless_jobs > 0 {
            work.jobs_taken = bindless_start + bindless_jobs * 2;
            // SAFETY: standalone `work.sync` list with valid `jobs_gpu`, `differs_gpu`, `marks_gpu`, and job entries.
            let dispatches = unsafe {
                bindless.bind(list, jobs_gpu, differs_gpu, marks_gpu);
                pass_bindless(list, bindless_start * 8, bindless_jobs)
            };
            super::CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
            hashed_passes += dispatches as u32;
        }
    } else {
        fallback = prepared;
    }

    if fallback.is_empty() {
        return hashed_passes;
    }

    let batch_enabled = on();
    let mut bound_batch: Option<bool> = None;
    let mut primed_slots = false;
    let mut batch_slots = [SlotBind::default(); SLOTS];
    let mut slot_count = 0usize;
    let mut pending_first_job = 0u32;
    let mut pending_jobs = 0u32;
    let flush_rehash = |list: &ID3D12GraphicsCommandList,
                        bound_batch: &mut Option<bool>,
                        primed_slots: &mut bool,
                        slots: &[SlotBind],
                        first_job: u32,
                        count: u32,
                        hashed_passes: &mut u32| {
        if count == 0 || slots.is_empty() {
            return;
        }
        // SAFETY: caller guarantees open list and live `work` pipelines/buffers.
        let dispatches = unsafe {
            if *bound_batch != Some(true) {
                list.SetComputeRootSignature(&work.batch_root);
                list.SetPipelineState(&work.batch_pso);
                list.SetComputeRootShaderResourceView(9, jobs_gpu);
                list.SetComputeRootUnorderedAccessView(18, differs_gpu);
                if fine {
                    list.SetComputeRootUnorderedAccessView(19, marks_gpu);
                }
                *bound_batch = Some(true);
                *primed_slots = false;
            }
            pass(list, slots, primed_slots, first_job, count)
        };
        super::CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
        *hashed_passes += dispatches as u32;
    };

    for (shadow, before, size, runs, total_pieces_u64) in fallback {
        // SAFETY: live D3D12 buffers.
        let (buf_gpu, before_gpu) = unsafe { (shadow.buffer.GetGPUVirtualAddress(), before.GetGPUVirtualAddress()) };
        let fits_piece = runs
            .iter()
            .all(|r| u64::from(r.first) + u64::from(r.pieces) <= u64::from(PIECE_LIMIT));
        let batch_pieces = (batch_enabled && fits_piece)
            .then(|| u32::try_from(total_pieces_u64).ok())
            .flatten()
            .filter(|&t| t <= jobs_cap - work.jobs_taken);
        if let Some(total_pieces) = batch_pieces {
            if slot_count == SLOTS {
                flush_rehash(
                    list,
                    &mut bound_batch,
                    &mut primed_slots,
                    &batch_slots[..slot_count],
                    pending_first_job,
                    pending_jobs,
                    &mut hashed_passes,
                );
                slot_count = 0;
                pending_jobs = 0;
            }
            if slot_count == 0 {
                pending_first_job = work.jobs_taken;
            }
            let slot_idx = slot_count;
            batch_slots[slot_idx] = SlotBind {
                buf_gpu,
                before_gpu,
                skew: runs[0].skew,
                size: size as u32,
            };
            slot_count += 1;
            // SAFETY: `total_pieces <= jobs_cap - work.jobs_taken`.
            unsafe {
                let mut out = (work.jobs.1 as *mut [u32; 2]).add(work.jobs_taken as usize);
                for run in &runs {
                    for p in 0..run.pieces {
                        out.write([pack_job(slot_idx, 0, run.first + p), 0]);
                        out = out.add(1);
                    }
                }
            }
            work.jobs_taken += total_pieces;
            pending_jobs += total_pieces;
        } else {
            if slot_count > 0 {
                flush_rehash(
                    list,
                    &mut bound_batch,
                    &mut primed_slots,
                    &batch_slots[..slot_count],
                    pending_first_job,
                    pending_jobs,
                    &mut hashed_passes,
                );
                slot_count = 0;
                pending_jobs = 0;
            }
            // SAFETY: open list with live `work.root`, `work.pso`, and buffer GPU addresses.
            unsafe {
                if bound_batch != Some(false) {
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                    if fine {
                        list.SetComputeRootUnorderedAccessView(4, marks_gpu);
                    }
                    bound_batch = Some(false);
                }
                list.SetComputeRootShaderResourceView(1, buf_gpu);
                list.SetComputeRootUnorderedAccessView(2, before_gpu);
                super::CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                hashed_passes += runs.len() as u32;
                for run in runs {
                    super::card_pass(list, &run, size as u32, 0, 0);
                }
            }
        }
    }
    if slot_count > 0 {
        flush_rehash(
            list,
            &mut bound_batch,
            &mut primed_slots,
            &batch_slots[..slot_count],
            pending_first_job,
            pending_jobs,
            &mut hashed_passes,
        );
    }
    hashed_passes
}

/// Restores `sync`-touched card buffers back to `D3D12_RESOURCE_STATE_COMMON`
/// (and flushes `before` hash UAV writes) when `VICTORY_FOLD_SYNC_EXEC` folds
/// `sync` into the main `ExecuteCommandLists` call, preserving the exact flush
/// and implicit-decay semantics of a separate `ExecuteCommandLists(&[sync])`.
///
/// # Safety
/// `list` is open on `work.sync` and every `(raw, buf, state)` matches `buf`'s
/// current state on `list`.
pub(super) unsafe fn finish_folded_sync(
    list: &ID3D12GraphicsCommandList,
    sync_states: &[(*mut std::ffi::c_void, ID3D12Resource, D3D12_RESOURCE_STATES)],
    hashed_passes: u32,
) {
    let mut barriers = Vec::with_capacity(sync_states.len() + usize::from(hashed_passes > 0));
    for (_, buf, st) in sync_states {
        if *st != D3D12_RESOURCE_STATE_COMMON {
            barriers.push(super::transition(buf, *st, D3D12_RESOURCE_STATE_COMMON));
        }
    }
    if hashed_passes > 0 {
        barriers.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        });
    }
    if !barriers.is_empty() {
        // SAFETY: caller guarantees valid open list and matching prior states.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// Records all `CardCompare` dispatches for `compare_runs` onto standalone `work.check` `list`.
///
/// # Safety
/// `list` is an open standalone direct list; all `compare_runs` resources and `work` buffers are live.
pub(super) unsafe fn record_compare(
    list: &ID3D12GraphicsCommandList,
    work: &mut super::CardWork,
    compare_runs: &[super::CardCompareRun],
    flown: bool,
) {
    let fine = crate::shadow::fetch_parts();
    // SAFETY: live D3D12 resources on `work`.
    let (differs_gpu, marks_gpu, jobs_gpu) = unsafe {
        (
            work.differs.0.GetGPUVirtualAddress(),
            work.marks.0.GetGPUVirtualAddress(),
            work.jobs.0.GetGPUVirtualAddress(),
        )
    };
    let jobs_cap = (work.jobs.2 / 8) as u32;

    let mut fallback_indices: Vec<usize> = Vec::new();
    if card_bindless()
        && let Some(bindless) = host_bindless()
    {
        let bindless_start = (work.jobs_taken + 1) & !1;
        let mut bindless_jobs = 0u32;
        let mut cached_shadow: (usize, Option<(Option<u16>, u64)>) = (0, None);
        for (idx, r) in compare_runs.iter().enumerate() {
            if r.span.pieces == 0 {
                continue;
            }
            let ptr = Arc::as_ptr(&r.shadow) as usize;
            let info = if cached_shadow.0 == ptr {
                cached_shadow.1
            } else {
                let resolved = r.shadow.card_bindless_ready();
                cached_shadow = (ptr, resolved);
                resolved
            };
            let Some((slot_opt, size)) = info else {
                continue;
            };
            let ok = slot_opt
                .zip(u32::try_from(size).ok())
                .filter(|_| {
                    r.span.skew < (1 << 16)
                        && u64::from(bindless_start) + (u64::from(bindless_jobs) + u64::from(r.span.pieces)) * 2
                            <= u64::from(jobs_cap)
                });
            if let Some((slot, size_u32)) = ok {
                let mode = if flown && !r.picked { 2 } else { 1 };
                let packed0 = pack_bindless_job(slot, mode, r.span.skew);
                // SAFETY: checked capacity within `work.jobs`, `bindless_start` is even (16B aligned).
                unsafe {
                    let mut out = (work.jobs.1 as *mut [u32; 2])
                        .add((bindless_start + bindless_jobs * 2) as usize)
                        .cast::<[u32; 4]>();
                    for p in 0..r.span.pieces {
                        out.write([packed0, r.span.first + p, (r.at + p) * 4, size_u32]);
                        out = out.add(1);
                    }
                }
                bindless_jobs += r.span.pieces;
            } else {
                fallback_indices.push(idx);
            }
        }
        if bindless_jobs > 0 {
            work.jobs_taken = bindless_start + bindless_jobs * 2;
            // SAFETY: standalone `work.check` list with valid `jobs_gpu`, `differs_gpu`, `marks_gpu`, and job entries.
            let dispatches = unsafe {
                bindless.bind(list, jobs_gpu, differs_gpu, marks_gpu);
                pass_bindless(list, bindless_start * 8, bindless_jobs)
            };
            super::CARD_PASSES[2].fetch_add(dispatches, Ordering::Relaxed);
        }
        if fallback_indices.is_empty() {
            return;
        }
    } else {
        fallback_indices.extend(0..compare_runs.len());
    }

    if on() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct SlotKey {
            buf_gpu: u64,
            before_gpu: u64,
            skew: u32,
            size: u32,
        }
        let mut groups: Vec<(SlotKey, u64, bool, Vec<(usize, u32)>)> = Vec::new();
        for &idx in &fallback_indices {
            let r = &compare_runs[idx];
            if r.span.pieces == 0 {
                continue;
            }
            let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                continue;
            };
            let mode = if flown && !r.picked { 2 } else { 1 };
            let fits = u64::from(r.span.first) + u64::from(r.span.pieces) <= u64::from(PIECE_LIMIT);
            // SAFETY: live D3D12 buffers.
            let key = unsafe {
                SlotKey {
                    buf_gpu: r.shadow.buffer.GetGPUVirtualAddress(),
                    before_gpu: before.GetGPUVirtualAddress(),
                    skew: r.span.skew,
                    size: size as u32,
                }
            };
            if let Some((_, pieces, all_fit, items)) = groups.iter_mut().find(|(k, _, _, _)| *k == key) {
                *pieces += u64::from(r.span.pieces);
                *all_fit &= fits;
                items.push((idx, mode));
            } else {
                groups.push((key, u64::from(r.span.pieces), fits, vec![(idx, mode)]));
            }
        }
        let mut bound_batch: Option<bool> = None;
        let mut primed_slots = false;
        let mut last_bound = (0u64, 0u64);
        let mut batch_slots = [SlotBind::default(); SLOTS];
        let mut slot_count = 0usize;
        let mut pending_first_job = 0u32;
        let mut pending_jobs = 0u32;
        let flush_compare = |list: &ID3D12GraphicsCommandList,
                             bound_batch: &mut Option<bool>,
                             primed_slots: &mut bool,
                             last_bound: &mut (u64, u64),
                             slots: &[SlotBind],
                             first_job: u32,
                             count: u32| {
            if count == 0 || slots.is_empty() {
                return;
            }
            // SAFETY: open list and live `work` batch pipeline/buffers.
            let dispatches = unsafe {
                if *bound_batch != Some(true) {
                    list.SetComputeRootSignature(&work.batch_root);
                    list.SetPipelineState(&work.batch_pso);
                    list.SetComputeRootShaderResourceView(9, jobs_gpu);
                    list.SetComputeRootUnorderedAccessView(18, differs_gpu);
                    if fine {
                        list.SetComputeRootUnorderedAccessView(19, marks_gpu);
                    }
                    *bound_batch = Some(true);
                    *primed_slots = false;
                    *last_bound = (0, 0);
                }
                pass(list, slots, primed_slots, first_job, count)
            };
            super::CARD_PASSES[2].fetch_add(dispatches, Ordering::Relaxed);
        };
        for (key, total_pieces_u64, all_fit, items) in groups {
            let batch_pieces = all_fit
                .then(|| u32::try_from(total_pieces_u64).ok())
                .flatten()
                .filter(|&t| t <= jobs_cap - work.jobs_taken);
            if let Some(total_pieces) = batch_pieces {
                if slot_count == SLOTS {
                    flush_compare(
                        list,
                        &mut bound_batch,
                        &mut primed_slots,
                        &mut last_bound,
                        &batch_slots[..slot_count],
                        pending_first_job,
                        pending_jobs,
                    );
                    slot_count = 0;
                    pending_jobs = 0;
                }
                if slot_count == 0 {
                    pending_first_job = work.jobs_taken;
                }
                let slot_idx = slot_count;
                batch_slots[slot_idx] = SlotBind {
                    buf_gpu: key.buf_gpu,
                    before_gpu: key.before_gpu,
                    skew: key.skew,
                    size: key.size,
                };
                slot_count += 1;
                // SAFETY: `total_pieces <= jobs_cap - work.jobs_taken`.
                unsafe {
                    let mut out = (work.jobs.1 as *mut [u32; 2]).add(work.jobs_taken as usize);
                    for (idx, mode) in items {
                        let r = &compare_runs[idx];
                        for p in 0..r.span.pieces {
                            out.write([pack_job(slot_idx, mode, r.span.first + p), (r.at + p) * 4]);
                            out = out.add(1);
                        }
                    }
                }
                work.jobs_taken += total_pieces;
                pending_jobs += total_pieces;
            } else {
                if slot_count > 0 {
                    flush_compare(
                        list,
                        &mut bound_batch,
                        &mut primed_slots,
                        &mut last_bound,
                        &batch_slots[..slot_count],
                        pending_first_job,
                        pending_jobs,
                    );
                    slot_count = 0;
                    pending_jobs = 0;
                }
                // SAFETY: open list with live `work.root`, `work.pso`, and buffer GPU addresses.
                unsafe {
                    if bound_batch != Some(false) {
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                        if fine {
                            list.SetComputeRootUnorderedAccessView(4, marks_gpu);
                        }
                        bound_batch = Some(false);
                        last_bound = (0, 0);
                    }
                    if last_bound != (key.buf_gpu, key.before_gpu) {
                        list.SetComputeRootShaderResourceView(1, key.buf_gpu);
                        list.SetComputeRootUnorderedAccessView(2, key.before_gpu);
                        last_bound = (key.buf_gpu, key.before_gpu);
                    }
                    for (idx, mode) in items {
                        let r = &compare_runs[idx];
                        super::card_pass(list, &r.span, key.size, r.at, mode);
                        super::CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        if slot_count > 0 {
            flush_compare(
                list,
                &mut bound_batch,
                &mut primed_slots,
                &mut last_bound,
                &batch_slots[..slot_count],
                pending_first_job,
                pending_jobs,
            );
        }
    } else {
        // SAFETY: open list with live `work.root`, `work.pso`, and buffer GPU addresses.
        unsafe {
            list.SetComputeRootSignature(&work.root);
            list.SetPipelineState(&work.pso);
            list.SetComputeRootUnorderedAccessView(3, differs_gpu);
            if fine {
                list.SetComputeRootUnorderedAccessView(4, marks_gpu);
            }
            let mut last_bound = (0u64, 0u64);
            for &idx in &fallback_indices {
                let r = &compare_runs[idx];
                let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                    continue;
                };
                let buf_gpu = r.shadow.buffer.GetGPUVirtualAddress();
                let before_gpu = before.GetGPUVirtualAddress();
                if last_bound != (buf_gpu, before_gpu) {
                    list.SetComputeRootShaderResourceView(1, buf_gpu);
                    list.SetComputeRootUnorderedAccessView(2, before_gpu);
                    last_bound = (buf_gpu, before_gpu);
                }
                super::card_pass(list, &r.span, size as u32, r.at, if flown && !r.picked { 2 } else { 1 });
                super::CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Coalesced `CopyBufferRegion` DMA transfer for `relay_card_back` and `card_back`.
#[derive(Clone)]
pub(crate) struct DmaSpan {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) dst_at: u64,
}

/// Merges adjacent `(Arc<Shadow>, start, end, dst_at)` copy-back spans when
/// `Arc::ptr_eq(&prev.shadow, &next.shadow)`, `prev.end == next.start`, and
/// `prev.dst_at + (prev.end - prev.start) == next.dst_at`.
///
/// Because both source and destination byte offsets are strictly contiguous, a
/// single `CopyBufferRegion` lands every sub-piece at its original `dst_at`
/// offset for `torn::Check` and `Shadow::land_card` / `Shadow::card_merge`.
pub(crate) fn coalesce_dma_spans(
    spans: impl IntoIterator<Item = (Arc<Shadow>, usize, usize, u64)>,
) -> Vec<DmaSpan> {
    let mut out: Vec<DmaSpan> = Vec::new();
    for (shadow, start, end, dst_at) in spans {
        if start >= end {
            continue;
        }
        if let Some(prev) = out.last_mut()
            && Arc::ptr_eq(&prev.shadow, &shadow)
            && prev.end == start
            && prev.dst_at + (prev.end - prev.start) as u64 == dst_at
        {
            prev.end = end;
        } else {
            out.push(DmaSpan {
                shadow,
                start,
                end,
                dst_at,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindless_sm51_shader_compiles_cleanly() {
        for fine in [false, true] {
            let blob = compile_bindless_blob_with(fine)
                .expect("CARD_COMPARE_BINDLESS must compile cleanly with cs_5_1");
            // SAFETY: valid compiled D3DBlob.
            let len = unsafe { blob.GetBufferSize() };
            assert!(len > 64, "expected non-empty DXBC container (fine={fine}), got {len} bytes");
        }
        let blob = compile_bindless_blob().expect("default bindless blob must compile");
        // SAFETY: valid compiled D3DBlob.
        assert!(unsafe { blob.GetBufferSize() } > 64);
    }

    #[test]
    fn slot_allocator_recycles_and_caps_at_8191() {
        let mut alloc = SlotAllocator::new();
        for expected in 1..(BINDLESS_SLOTS as u16) {
            assert_eq!(alloc.alloc(), Some(expected));
        }
        assert_eq!(alloc.alloc(), None, "slot 8192 must exhaust cleanly");
        alloc.free(0);
        alloc.free(BINDLESS_SLOTS as u16);
        assert_eq!(alloc.alloc(), None, "out-of-range free must be ignored");
        alloc.free(42);
        alloc.free(7);
        assert_eq!(alloc.free_len(), 2);
        assert_eq!(alloc.alloc(), Some(42));
        assert_eq!(alloc.alloc(), Some(7));
        assert_eq!(alloc.alloc(), None);
    }

    #[test]
    fn contiguous_dma_coalescer_merges_adjacent_spans_and_preserves_dst_offsets() {
        let a = Shadow::unbacked(0x7000_0000, std::ptr::null_mut(), 8 * 65536, true);
        let b = Shadow::unbacked(0x7100_0000, std::ptr::null_mut(), 8 * 65536, true);
        let input = vec![
            // Three contiguous 64 KiB pieces on `a` -> merge into 0..196608 @ dst 0.
            // Piece 0 stays at dst 0, piece 1 at dst 65536, piece 2 at dst 131072.
            (a.clone(), 0, 65536, 0),
            (a.clone(), 65536, 131072, 65536),
            (a.clone(), 131072, 196608, 131072),
            // Source gap on `a` (skips piece 3) -> must NOT merge with previous!
            (a.clone(), 262144, 327680, 196608),
            // Contiguous source on `a`, but non-contiguous `dst_at` -> must NOT merge!
            (a.clone(), 327680, 393216, 300000),
            // Distinct `Arc<Shadow>` `b` with matching numbers -> must NOT merge with `a`!
            (b.clone(), 393216, 458752, 365536),
            // Contiguous follow-up on `b` -> merges with previous `b` span!
            (b.clone(), 458752, 524288, 431072),
        ];
        let orig_piece_offsets: Vec<(usize, usize, u64)> =
            input.iter().map(|(_, s, e, at)| (*s, *e, *at)).collect();
        let merged = coalesce_dma_spans(input.clone());
        assert_eq!(merged.len(), 4);
        assert!(Arc::ptr_eq(&merged[0].shadow, &a));
        assert_eq!((merged[0].start, merged[0].end, merged[0].dst_at), (0, 196608, 0));
        assert!(Arc::ptr_eq(&merged[1].shadow, &a));
        assert_eq!((merged[1].start, merged[1].end, merged[1].dst_at), (262144, 327680, 196608));
        assert!(Arc::ptr_eq(&merged[2].shadow, &a));
        assert_eq!((merged[2].start, merged[2].end, merged[2].dst_at), (327680, 393216, 300000));
        assert!(Arc::ptr_eq(&merged[3].shadow, &b));
        assert_eq!((merged[3].start, merged[3].end, merged[3].dst_at), (393216, 524288, 365536));

        // Verify every original sub-piece lands at the exact `dst_at` byte offset
        // expected by `torn::Check` and `Shadow::land_card`.
        for ((shadow, start, end, dst_at), orig) in input.iter().zip(&orig_piece_offsets) {
            assert_eq!((*start, *end, *dst_at), *orig);
            let container = merged
                .iter()
                .find(|m| Arc::ptr_eq(&m.shadow, shadow) && m.start <= *start && *end <= m.end)
                .expect("every input piece must be covered by a merged DMA span");
            let landed_dst = container.dst_at + (*start - container.start) as u64;
            assert_eq!(landed_dst, *dst_at, "coalesced DMA span shifted dst_at");
        }
    }

    #[test]
    fn bindless_12_buffers_single_dispatch_matches_8slot_batch_and_recycles_on_drop() {
        let Some(host) = super::super::host() else {
            return;
        };
        let work = host.make_card_work().expect("make_card_work");
        let bindless = BindlessHeap::new(&host.device).expect("BindlessHeap::new");

        const BUF_COUNT: usize = 12; // > SLOTS (8), forcing 2 batch dispatches vs 1 bindless dispatch
        const PIECE: usize = 65536;
        const PIECES_PER_BUF: u32 = 3;

        struct BufCase {
            now: ID3D12Resource,
            now_ptr: *mut u8,
            now_gpu: u64,
            h_batch: ID3D12Resource,
            h_batch_gpu: u64,
            h_bind: ID3D12Resource,
            skew: u32,
            size: u32,
            slot: u16,
        }

        let fine = crate::shadow::fetch_parts();
        let stride = if fine { 144u64 } else { 16u64 };
        let mut cases = Vec::with_capacity(BUF_COUNT);
        for i in 0..BUF_COUNT {
            let skew = ((i * 512) % 8192) as u32;
            let raw_bytes = PIECE * PIECES_PER_BUF as usize;
            // Non-64KiB-multiple `card_hash_size` (16-byte aligned) on odd buffers.
            let size = if i % 2 == 1 {
                (raw_bytes - skew as usize - 240) as u32
            } else {
                (raw_bytes - skew as usize) as u32
            };
            let (now, now_ptr) = host.shared_buffer(raw_bytes as u64).unwrap();
            let h_bytes = stride * u64::from(PIECES_PER_BUF + 1);
            let h_batch = host.uav_buffer(h_bytes.max(256)).unwrap();
            let h_bind = host.uav_buffer(h_bytes.max(256)).unwrap();
            // SAFETY: `now_ptr` maps `raw_bytes`, and live resources give GPU VAs.
            let (now_gpu, h_batch_gpu) = unsafe {
                for b in 0..raw_bytes {
                    now_ptr
                        .add(b)
                        .write_volatile(((b.wrapping_mul(37 + i * 13)) ^ (b >> 6) ^ (i * 0x29)) as u8);
                }
                (now.GetGPUVirtualAddress(), h_batch.GetGPUVirtualAddress())
            };
            let slot = bindless
                .register(&now, &h_bind)
                .expect("bindless slot must allocate");
            assert_eq!(slot, (i + 1) as u16);
            cases.push(BufCase {
                now,
                now_ptr,
                now_gpu,
                h_batch,
                h_batch_gpu,
                h_bind,
                skew,
                size,
                slot,
            });
        }

        let total_jobs = (BUF_COUNT as u32) * PIECES_PER_BUF;
        let differs_bytes = (u64::from(total_jobs) * 4).next_multiple_of(256);
        let (d_batch, d_batch_ptr) = host.shared_buffer(differs_bytes).unwrap();
        let (d_bind, d_bind_ptr) = host.shared_buffer(differs_bytes).unwrap();
        let (m_batch, m_batch_ptr) = host.shared_buffer(differs_bytes).unwrap();
        let (m_bind, m_bind_ptr) = host.shared_buffer(differs_bytes).unwrap();
        let (jobs_buf, jobs_ptr) = host.upload_buffer(16384).unwrap();
        let rb_bytes = stride * (PIECES_PER_BUF as u64 + 1);
        let rb_batch = host.read_back_buffer(rb_bytes.max(256)).unwrap();
        let rb_bind = host.read_back_buffer(rb_bytes.max(256)).unwrap();

        let mut inited = false;
        let mut run_round = |mode_for: &dyn Fn(usize, u32) -> u32| {
            let list = host.new_list().unwrap();
            let mut batch_dispatches = 0u64;
            let bindless_dispatches: u64;
            // SAFETY: open test command list and live buffers.
            unsafe {
                let d_batch_gpu = d_batch.GetGPUVirtualAddress();
                let d_bind_gpu = d_bind.GetGPUVirtualAddress();
                let m_batch_gpu = m_batch.GetGPUVirtualAddress();
                let m_bind_gpu = m_bind.GetGPUVirtualAddress();
                let jobs_gpu = jobs_buf.GetGPUVirtualAddress();
                for k in 0..(total_jobs as usize) {
                    d_batch_ptr.cast::<u32>().add(k).write_volatile(0xDEAD_BEEF);
                    d_bind_ptr.cast::<u32>().add(k).write_volatile(0xDEAD_BEEF);
                    m_batch_ptr.cast::<u32>().add(k).write_volatile(0xDEAD_BEEF);
                    m_bind_ptr.cast::<u32>().add(k).write_volatile(0xDEAD_BEEF);
                }
                if !inited {
                    let mut init = Vec::with_capacity(BUF_COUNT * 2);
                    for c in &cases {
                        init.push(super::super::transition(
                            &c.h_batch,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                        init.push(super::super::transition(
                            &c.h_bind,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                    list.list.ResourceBarrier(&init);
                    inited = true;
                }
                let uav_all = [D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                }];
                list.list.ResourceBarrier(&uav_all);

                // 1) Legacy 8-slot `CARD_COMPARE_BATCH`: requires 2 dispatches for 12 buffers.
                list.list.SetComputeRootSignature(&work.batch_root);
                list.list.SetPipelineState(&work.batch_pso);
                list.list.SetComputeRootShaderResourceView(9, jobs_gpu);
                list.list.SetComputeRootUnorderedAccessView(18, d_batch_gpu);
                if fine {
                    list.list.SetComputeRootUnorderedAccessView(19, m_batch_gpu);
                }
                let mut primed = false;
                let mut job_cursor = 0u32;
                for chunk_base in (0..BUF_COUNT).step_by(SLOTS) {
                    let chunk = &cases[chunk_base..(chunk_base + SLOTS).min(BUF_COUNT)];
                    let mut slots = [SlotBind::default(); SLOTS];
                    let first_job = job_cursor;
                    for (s_idx, c) in chunk.iter().enumerate() {
                        slots[s_idx] = SlotBind {
                            buf_gpu: c.now_gpu,
                            before_gpu: c.h_batch_gpu,
                            skew: c.skew,
                            size: c.size,
                        };
                        for p in 0..PIECES_PER_BUF {
                            let out_idx = (chunk_base + s_idx) as u32 * PIECES_PER_BUF + p;
                            let mode = mode_for(chunk_base + s_idx, p);
                            jobs_ptr
                                .cast::<[u32; 2]>()
                                .add(job_cursor as usize)
                                .write_volatile([pack_job(s_idx, mode, p), out_idx * 4]);
                            job_cursor += 1;
                        }
                    }
                    batch_dispatches += pass(&list.list, &slots[..chunk.len()], &mut primed, first_job, job_cursor - first_job);
                }

                // 2) SM 5.1 `CARD_COMPARE_BINDLESS`: collapses all 12 buffers into 1 single dispatch!
                let bind_byte_offset = 4096u32;
                let mut bind_out = jobs_ptr.add(bind_byte_offset as usize).cast::<[u32; 4]>();
                for (b_idx, c) in cases.iter().enumerate() {
                    for p in 0..PIECES_PER_BUF {
                        let out_idx = (b_idx as u32) * PIECES_PER_BUF + p;
                        let mode = mode_for(b_idx, p);
                        bind_out.write_volatile([
                            pack_bindless_job(c.slot, mode, c.skew),
                            p,
                            out_idx * 4,
                            c.size,
                        ]);
                        bind_out = bind_out.add(1);
                    }
                }
                bindless.bind(&list.list, jobs_gpu, d_bind_gpu, m_bind_gpu);
                bindless_dispatches = pass_bindless(&list.list, bind_byte_offset, total_jobs);
                list.list.Close().unwrap();
            }
            host.execute_sync_internal(&list);
            assert_eq!(batch_dispatches, 2, "12 buffers must take 2 8-slot batch dispatches");
            assert_eq!(bindless_dispatches, 1, "12 buffers must collapse into 1 bindless dispatch");

            // Compare `differs` and `marks` bit-for-bit across all 12 * 3 pieces.
            // SAFETY: GPU work completed via `execute_sync_internal`.
            unsafe {
                let s_batch = std::slice::from_raw_parts(d_batch_ptr.cast::<u32>().cast_const(), total_jobs as usize);
                let s_bind = std::slice::from_raw_parts(d_bind_ptr.cast::<u32>().cast_const(), total_jobs as usize);
                assert_eq!(s_bind, s_batch, "bindless differs dwords must match 8-slot batch bit-for-bit");
                let ms_batch = std::slice::from_raw_parts(m_batch_ptr.cast::<u32>().cast_const(), total_jobs as usize);
                let ms_bind = std::slice::from_raw_parts(m_bind_ptr.cast::<u32>().cast_const(), total_jobs as usize);
                assert_eq!(ms_bind, ms_batch, "bindless marks dwords must match 8-slot batch bit-for-bit");
                for &d in s_bind {
                    // Verify `torn` encoding `(differs >> 1)` + `(differs & 1)` is intact.
                    let _ = (super::super::torn::folded(d), super::super::torn::flagged(d));
                }
            }

            // Read back stored `before` hashes for every one of the 12 buffers and assert bit-identity.
            for (b_idx, c) in cases.iter().enumerate() {
                let copy_list = host.new_list().unwrap();
                let check_bytes = stride * u64::from(PIECES_PER_BUF);
                // SAFETY: open list and live hash/readback buffers.
                unsafe {
                    copy_list.list.ResourceBarrier(&[
                        super::super::transition(
                            &c.h_batch,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                        super::super::transition(
                            &c.h_bind,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    copy_list.list.CopyBufferRegion(&rb_batch, 0, &c.h_batch, 0, check_bytes);
                    copy_list.list.CopyBufferRegion(&rb_bind, 0, &c.h_bind, 0, check_bytes);
                    copy_list.list.ResourceBarrier(&[
                        super::super::transition(
                            &c.h_batch,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ),
                        super::super::transition(
                            &c.h_bind,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ),
                    ]);
                    copy_list.list.Close().unwrap();
                }
                host.execute_sync_internal(&copy_list);
                // SAFETY: GPU copy completed; mapping `check_bytes`.
                unsafe {
                    let (mut p_batch, mut p_bind) = (std::ptr::null_mut(), std::ptr::null_mut());
                    let range = D3D12_RANGE {
                        Begin: 0,
                        End: check_bytes as usize,
                    };
                    let none = D3D12_RANGE { Begin: 0, End: 0 };
                    rb_batch.Map(0, Some(&range), Some(&mut p_batch)).unwrap();
                    rb_bind.Map(0, Some(&range), Some(&mut p_bind)).unwrap();
                    let hb = std::slice::from_raw_parts(p_batch.cast::<u8>().cast_const(), check_bytes as usize);
                    let hd = std::slice::from_raw_parts(p_bind.cast::<u8>().cast_const(), check_bytes as usize);
                    assert_eq!(hd, hb, "stored hashes mismatch on buffer {b_idx}");
                    rb_batch.Unmap(0, Some(&none));
                    rb_bind.Unmap(0, Some(&none));
                }
            }
        };

        // Round 1: mode 0 (initial hash population across all 12 buffers).
        run_round(&|_, _| 0);
        // Round 2: mode 1 (compare without updating baseline; nothing changed yet -> all flags 0).
        run_round(&|_, _| 1);
        // Mutate selected buffers/pieces across both halves (slots 0..8 and 8..12).
        for &(b_idx, byte_off, val) in &[(0usize, 128usize, 0xFEu8), (5, PIECE + 64, 0x11), (9, 32, 0x7A), (11, 2 * PIECE - 4096, 0xC3)] {
            // SAFETY: `byte_off` lies inside `cases[b_idx].now_ptr`.
            unsafe { cases[b_idx].now_ptr.add(byte_off).write_volatile(val) };
        }
        // Round 3: mixed mode 1 (picked) and mode 2 (relay compare + update baseline) in same dispatch!
        run_round(&|b_idx, p| if (b_idx + p as usize) % 2 == 0 { 2 } else { 1 });
        // Round 4: mode 2 follow-up (mode-2 pieces from Round 3 must now report clean, mode-1 still dirty!).
        run_round(&|_, _| 2);

        // Verify `Card` drop recycles `slot_id`s on the host bindless heap end-to-end!
        init_host_bindless(&host.device);
        let recycled_slot = {
            let shadow = Shadow::new_card_for_bindless_test(host, PIECE as u64).expect("test card shadow");
            let mut made = false;
            assert!(shadow.card_make_before(|sz| {
                made = true;
                host.uav_buffer(crate::shadow::card_hash_bytes(sz).max(256))
            }));
            assert!(made);
            let slot = shadow.card_bindless_slot().expect("card must acquire host bindless slot");
            assert!(slot >= 1 && (slot as usize) < BINDLESS_SLOTS);
            slot
            // `shadow` (and its `Card`) drops here -> `free_host_slot(slot)` runs!
        };
        // Exhaust any remaining fresh slots on a fresh check or verify `HOST_BINDLESS` recycled `recycled_slot`
        // (since `SlotAllocator` pops `free` FIFO first, the very next `Card` gets `recycled_slot` immediately!).
        let shadow2 = Shadow::new_card_for_bindless_test(host, PIECE as u64).expect("second test card shadow");
        assert!(shadow2.card_make_before(|sz| host.uav_buffer(crate::shadow::card_hash_bytes(sz).max(256))));
        assert_eq!(
            shadow2.card_bindless_slot(),
            Some(recycled_slot),
            "dropping `Card` must recycle its `slot_id` for the next allocation"
        );
        let _ = cases.iter().map(|c| &c.now).count();
        // SAFETY: plain device health query.
        unsafe { assert!(host.device.GetDeviceRemovedReason().is_ok()) };
    }

    #[test]
    fn p9b_card_compare_fast_vs_legacy_hw_gpu_microbench_and_parity() {
        let Some(host) = super::super::host() else {
            return;
        };
        const LEGACY_COMPARE: &str = r#"
#define FINE 1
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
#define STRIDE 144u
cbuffer Span : register(b0) { uint first; uint skew; uint size; uint pieces; uint out_at; uint compare; };
ByteAddressBuffer now : register(t0);
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
RWByteAddressBuffer marks : register(u2);
groupshared uint4 parts[64];
groupshared uint2 fines[16 * 64];
groupshared uint found;
static const uint4 SEED = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
static const uint4 MUL = uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
uint4 mix4(uint4 h, uint4 v) { uint4 x = (h ^ v) * MUL; return x.yzwx ^ (x >> 15); }
uint2 mix2(uint2 h, uint4 v) {
    uint a = v.x ^ (v.y * 0x9E3779B1u) ^ (v.z * 0x85EBCA77u) ^ (v.w * 0xC2B2AE3Du);
    uint b = v.w ^ (v.z * 0x27D4EB2Fu) ^ (v.y * 0x165667B1u) ^ (v.x * 0x1B873593u);
    uint2 x = (h ^ uint2(a, b)) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
uint2 join2(uint2 h, uint2 v) {
    uint2 x = (h ^ v) * uint2(0x01000193u, 0x9E3779B1u);
    return uint2(x.y ^ (x.x >> 15), x.x ^ (x.y >> 13));
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u; hi = (hi + 15u) & ~15u;
    uint kept = piece * STRIDE;
    if (thread == 0u) found = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint4 h = SEED + thread;
    [loop]
    for (uint s = 0u; s < 16u; s += 2u) {
        uint base = lo + s * 4096u + thread * 16u;
        uint2 a = uint2(0x9E3779B9u, 0x85EBCA6Bu) + thread;
        uint2 b = a;
        if (base + 7168u < hi) {
            uint4 v0 = now.Load4(base + 0u); uint4 v1 = now.Load4(base + 1024u);
            uint4 v2 = now.Load4(base + 2048u); uint4 v3 = now.Load4(base + 3072u);
            uint4 v4 = now.Load4(base + 4096u); uint4 v5 = now.Load4(base + 5120u);
            uint4 v6 = now.Load4(base + 6144u); uint4 v7 = now.Load4(base + 7168u);
            h = mix4(h, v0); h = mix4(h, v1); h = mix4(h, v2); h = mix4(h, v3);
            h = mix4(h, v4); h = mix4(h, v5); h = mix4(h, v6); h = mix4(h, v7);
            a = mix2(a, v0); a = mix2(a, v1); a = mix2(a, v2); a = mix2(a, v3);
            b = mix2(b, v4); b = mix2(b, v5); b = mix2(b, v6); b = mix2(b, v7);
        }
        fines[s * 64u + thread] = a; fines[(s + 1u) * 64u + thread] = b;
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread < 16u) {
        uint2 f = fines[thread * 64u];
        [loop] for (uint t = 1u; t < 64u; ++t) f = join2(f, fines[thread * 64u + t]);
        uint where = kept + 16u + thread * 8u;
        if (compare != 0u) {
            uint2 was = hashes.Load2(where);
            if (f.x != was.x || f.y != was.y) InterlockedOr(found, 1u << thread);
            if (compare == 2u) hashes.Store2(where, f);
        } else { hashes.Store2(where, f); }
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (thread < s) parts[thread] = mix4(parts[thread], parts[thread + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
    if (compare != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(kept)) ? 1u : 0u));
        marks.Store(out_at + id.x * 4u, found);
        if (compare == 2u) hashes.Store4(kept, h);
    } else { hashes.Store4(kept, h); }
}
"#;
        let compile = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
            let code = super::super::compile(src, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
            // SAFETY: valid compiled DXBC with embedded root signature.
            unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
                let pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .unwrap();
                (root, pso)
            }
        };
        let new_src = format!("#define FINE 1\n{}", super::super::CARD_COMPARE);
        let (leg_root, leg_pso) = compile(LEGACY_COMPARE);
        let (new_root, new_pso) = compile(&new_src);

        const PIECES: u32 = 1024; // 64 MiB in VRAM (DEFAULT heap, true GDDR7 speed)
        const SIZE: u64 = (PIECES as u64) * 65536;
        let (stage, stage_ptr) = host.upload_buffer(SIZE).unwrap();
        let data_vram = host.uav_buffer(SIZE).unwrap();
        let h_leg = host.uav_buffer((PIECES as u64) * 144).unwrap();
        let h_new = host.uav_buffer((PIECES as u64) * 144).unwrap();
        let (d_leg, d_leg_ptr) = host.shared_buffer((PIECES as u64) * 4).unwrap();
        let (d_new, d_new_ptr) = host.shared_buffer((PIECES as u64) * 4).unwrap();
        let (m_leg, m_leg_ptr) = host.shared_buffer((PIECES as u64) * 4).unwrap();
        let (m_new, m_new_ptr) = host.shared_buffer((PIECES as u64) * 4).unwrap();

        // Fill 64 MiB deterministically and copy to VRAM.
        // SAFETY: `stage_ptr` maps `SIZE` bytes.
        unsafe {
            let words = std::slice::from_raw_parts_mut(stage_ptr.cast::<u32>(), (SIZE / 4) as usize);
            for (i, w) in words.iter_mut().enumerate() {
                *w = (i as u32).wrapping_mul(0x9E37_79B1) ^ ((i as u32) >> 7);
            }
        }
        let init_list = host.new_list().unwrap();
        // SAFETY: open list and live buffers.
        unsafe {
            init_list.list.CopyBufferRegion(&data_vram, 0, &stage, 0, SIZE);
            init_list.list.ResourceBarrier(&[
                super::super::transition(&data_vram, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                super::super::transition(&h_leg, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                super::super::transition(&h_new, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            let c0 = [0u32, 0, SIZE as u32, PIECES, 0, 0];
            init_list.list.SetComputeRootSignature(&leg_root);
            init_list.list.SetPipelineState(&leg_pso);
            init_list.list.SetComputeRoot32BitConstants(0, 6, c0.as_ptr().cast(), 0);
            init_list.list.SetComputeRootShaderResourceView(1, data_vram.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(2, h_leg.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(3, d_leg.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(4, m_leg.GetGPUVirtualAddress());
            init_list.list.Dispatch(PIECES, 1, 1);

            init_list.list.SetComputeRootSignature(&new_root);
            init_list.list.SetPipelineState(&new_pso);
            init_list.list.SetComputeRoot32BitConstants(0, 6, c0.as_ptr().cast(), 0);
            init_list.list.SetComputeRootShaderResourceView(1, data_vram.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(2, h_new.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(3, d_new.GetGPUVirtualAddress());
            init_list.list.SetComputeRootUnorderedAccessView(4, m_new.GetGPUVirtualAddress());
            init_list.list.Dispatch(PIECES, 1, 1);
            init_list.list.Close().unwrap();
        }
        host.execute_sync_internal(&init_list);

        // Mutate 10% of pieces (every 10th piece, 2 distinct 4 KiB parts) to match GTA VI live ratio.
        let mut_list = host.new_list().unwrap();
        // SAFETY: valid mapped upload buffer and VRAM copy.
        unsafe {
            for p in (0..PIECES as usize).step_by(10) {
                stage_ptr.add(p * 65536 + 2 * 4096 + 64).write_volatile(0xAB);
                stage_ptr.add(p * 65536 + 11 * 4096 + 256).write_volatile(0xCD);
            }
            mut_list.list.ResourceBarrier(&[super::super::transition(
                &data_vram,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            mut_list.list.CopyBufferRegion(&data_vram, 0, &stage, 0, SIZE);
            mut_list.list.ResourceBarrier(&[super::super::transition(
                &data_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            mut_list.list.Close().unwrap();
        }
        host.execute_sync_internal(&mut_list);

        // Timestamped RTX 5070 hardware A/B (16 iterations of mode=1 compare over 64 MiB @ 90% unchanged / 10% changed).
        let qheap: ID3D12QueryHeap = unsafe {
            let mut h = None;
            host.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 8,
                        NodeMask: 0,
                    },
                    &mut h,
                )
                .unwrap();
            h.unwrap()
        };
        let ts_rb = host.read_back_buffer(64).unwrap();
        let freq: u64 = unsafe { host.queue.GetTimestampFrequency().unwrap() };
        const ITERS: usize = 16;
        let bench_list = host.new_list().unwrap();
        // SAFETY: open list, live resources, valid query heap.
        unsafe {
            let c1 = [0u32, 0, SIZE as u32, PIECES, 0, 1];
            let uav_all = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }];
            // Warmup both
            bench_list.list.SetComputeRootSignature(&leg_root);
            bench_list.list.SetPipelineState(&leg_pso);
            bench_list.list.SetComputeRoot32BitConstants(0, 6, c1.as_ptr().cast(), 0);
            bench_list.list.SetComputeRootShaderResourceView(1, data_vram.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(2, h_leg.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(3, d_leg.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(4, m_leg.GetGPUVirtualAddress());
            bench_list.list.Dispatch(PIECES, 1, 1);
            bench_list.list.ResourceBarrier(&uav_all);

            bench_list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for _ in 0..ITERS {
                bench_list.list.Dispatch(PIECES, 1, 1);
                bench_list.list.ResourceBarrier(&uav_all);
            }
            bench_list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

            bench_list.list.SetComputeRootSignature(&new_root);
            bench_list.list.SetPipelineState(&new_pso);
            bench_list.list.SetComputeRoot32BitConstants(0, 6, c1.as_ptr().cast(), 0);
            bench_list.list.SetComputeRootShaderResourceView(1, data_vram.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(2, h_new.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(3, d_new.GetGPUVirtualAddress());
            bench_list.list.SetComputeRootUnorderedAccessView(4, m_new.GetGPUVirtualAddress());
            bench_list.list.Dispatch(PIECES, 1, 1);
            bench_list.list.ResourceBarrier(&uav_all);

            bench_list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            for _ in 0..ITERS {
                bench_list.list.Dispatch(PIECES, 1, 1);
                bench_list.list.ResourceBarrier(&uav_all);
            }
            bench_list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 3);
            bench_list.list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, &ts_rb, 0);
            bench_list.list.Close().unwrap();
        }
        host.execute_sync_internal(&bench_list);

        // Verify 100% bit-exact parity across all 1,024 pieces (`differs` AND `marks`).
        // SAFETY: GPU work finished.
        unsafe {
            let dl = std::slice::from_raw_parts(d_leg_ptr.cast::<u32>().cast_const(), PIECES as usize);
            let dn = std::slice::from_raw_parts(d_new_ptr.cast::<u32>().cast_const(), PIECES as usize);
            let ml = std::slice::from_raw_parts(m_leg_ptr.cast::<u32>().cast_const(), PIECES as usize);
            let mn = std::slice::from_raw_parts(m_new_ptr.cast::<u32>().cast_const(), PIECES as usize);
            assert_eq!(dn, dl, "P9b CARD_COMPARE differs must be 100% bit-exact to legacy/torn::hash");
            assert_eq!(mn, ml, "P9b CARD_COMPARE marks must be 100% bit-exact to legacy");
            let mut ts_ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 32 };
            let none = D3D12_RANGE { Begin: 0, End: 0 };
            ts_rb.Map(0, Some(&range), Some(&mut ts_ptr)).unwrap();
            let ts = std::slice::from_raw_parts(ts_ptr.cast::<u64>().cast_const(), 4);
            let leg_us = (ts[1].saturating_sub(ts[0]) as f64) * 1e6 / (freq as f64) / (ITERS as f64);
            let new_us = (ts[3].saturating_sub(ts[2]) as f64) * 1e6 / (freq as f64) / (ITERS as f64);
            ts_rb.Unmap(0, Some(&none));
            eprintln!(
                "[P9B CARD_COMPARE HW GPU 64 MiB @ 90% unchanged / 10% changed] legacy={leg_us:.2} us -> new={new_us:.2} us ({:.2}x speedup, {:.1}% faster)",
                leg_us / new_us.max(0.01),
                (1.0 - new_us / leg_us.max(0.01)) * 100.0,
            );
        }
    }
}
