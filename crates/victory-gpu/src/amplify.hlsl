// The amplification stage of a title mesh pipeline (`crate::pipeline`):
// launches the title's mesh groups for a draw, so that an indirect draw of
// one record needs no pass of ours before it. Compiled with the Windows
// SDK's compiler by the crate's build script (build.rs), which embeds the
// result; nothing compiled is kept in the repository.
// (provenance: Biskwit/VIctory-reloaded 9e9415830 & 8dc9413a8, Biskwit;
// Marvisak/VIctory#3871 d57725820, CQ187901, GPL-3.0-or-later)
//
// `direct` nonzero: a direct mesh dispatch of that many groups. Else the
// record (three group counts) where the title keeps it is bounded as the
// argument clamp bounds a mesh record (`crate::indirect`), and charged to
// the list's budget in the same words.
cbuffer Draw : register(b0, space900) {
    uint direct;
};
ByteAddressBuffer record : register(t0, space900);
RWByteAddressBuffer budget : register(u0, space900);

static const uint BUDGET = 1u << 27;

struct Payload {
    uint unused;
};
groupshared Payload payload;

[numthreads(1, 1, 1)]
void main() {
    uint3 g = uint3(min(direct, 65535u), 1u, 1u);
    if (direct == 0u) {
        g = record.Load3(0);
        if ((g.x == 0xffffffffu && g.y == 0xffffffffu && g.z == 0xffffffffu) || g.x > 65535u) {
            g = uint3(0u, 0u, 0u);
        } else {
            // Translated mesh shaders index groups via `SV_GroupID.x`. Run
            // (x, y, z) grids whose product fits `65,535` whole as
            // `(x * y * z, 1, 1)` (Marvisak/VIctory#3871 d57725820).
            bool whole = g.y != 0u && g.z != 0u
                && g.x <= 65535u / g.y && g.x * g.y <= 65535u / g.z;
            uint flat = whole ? (g.x * g.y * g.z) : g.x;
            g = uint3(flat, min(g.y, 1u), min(g.z, 1u));
            if (g.x == 0u || g.y == 0u || g.z == 0u) {
                g = uint3(0u, 0u, 0u);
            }
        }
        uint asked = g.x;
        uint cost = g.x * g.y * g.z * 128u;
        uint fit = 1u;
        if (cost > 0u) {
            uint before;
            budget.InterlockedOr(0, 0, before);
            [allow_uav_condition]
            while (before < BUDGET) {
                if (BUDGET - before < cost) {
                    break;
                }
                uint next = before + cost;
                uint prev;
                budget.InterlockedCompareExchange(0, before, next, prev);
                if (prev == before) {
                    break;
                }
                before = prev;
            }
            fit = (before < BUDGET && BUDGET - before >= cost) ? 1u : 0u;
            uint told;
            if (fit == 0u) {
                budget.InterlockedAdd(12, 1u, told);
            }
            if (cost >= (1u << 22)) {
                budget.InterlockedMax(16, cost, told);
            }
        }
        if (asked > 0u) {
            uint was;
            budget.InterlockedMax(4, asked, was);
            budget.InterlockedAdd(8, min(asked, 1u << 24), was);
        }
        if (fit == 0u) {
            g = uint3(0u, 0u, 0u);
        }
    }
    payload.unused = 0u;
    DispatchMesh(g.x, g.y, g.z, payload);
}
