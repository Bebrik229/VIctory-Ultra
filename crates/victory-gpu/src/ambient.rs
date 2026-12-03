//! A stand-in for the indirect light and reflections the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! `VICTORY_AMBIENT`:
//! - `0`/`off`: the title's own output.
//! - unset: `0.8` of the estimate (`G6_AMBIENT`).
//! - a number: that share of the estimate (`1`: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `VICTORY_AMBIENT_SETTLE=<ms>[,<jump>[,<fresh>]]` has the slow mean follow by
//! the clock (`250,3` when unset).
//! `VICTORY_AMBIENT_AIR` bounds what the air scatters (`2` when unset).
//! `VICTORY_AMBIENT_MARCH=<multiple>` holds the marched in-scatter image before
//! `CS_ReconstructRaymarchClassified*` reads it.
//! `VICTORY_AMBIENT_REFLECT=<multiple>` (`1` when unset) and
//! `VICTORY_AMBIENT_REFLECT_IN=<text>[,<text>]`
//! (`CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha` when unset) scrub
//! magenta/stale trace garbage and clamp resolved reflections to that multiple
//! of the light around each texel (ported from Serph91P's
//! avatarmanz/VIctory-7900XTX#314 and TaynanGT/Vice-Tay, GPL-3.0).

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};
use crate::object::This;

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters.
    Air,
    /// Rebuilds the in-scatter marched along rays from its gathered image:
    /// followed before it runs, not after ([`clear_march`]).
    March,
    /// Resolves the traced reflections (`CS_TemporalResolve2_Opaque`,
    /// `CS_TemporalResolve1_Alpha`).
    Reflect,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    role_in(container, reflect_in())
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 8).enumerate().any(|(i, w)| {
        w.starts_with(NAME)
            && w[NAME.len()..].iter().all(u8::is_ascii_hexdigit)
            && !container
                .get(i + NAME.len() + 8)
                .is_some_and(|b| b.is_ascii_alphabetic() && !b.is_ascii_hexdigit())
    })
}

/// [`role`], with the texts that name the reflections' resolves (looked
/// for last, so that no text takes a program of the other roles).
fn role_in(container: &[u8], reflect_in: &[String]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if has(b"CS_ReconstructRaymarchClassified") {
        Some(Role::March)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else if reflect_in.iter().any(|name| has(name.as_bytes())) {
        Some(Role::Reflect)
    } else {
        None
    }
}

/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

fn raymiss_keep() -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    *KEEP.get_or_init(|| std::env::var_os("VICTORY_RAYMISS_KEEP").is_some_and(|v| v == "1"))
}

const fn sky_miss_left_out_for(
    role: Option<Role>,
    builder_runs: bool,
    keep: bool,
    first_constant: Option<u32>,
) -> bool {
    matches!(role, Some(Role::Miss))
        && !builder_runs
        && !keep
        && matches!(first_constant, Some(MISS_OPAQUE | MISS_ALPHA))
}

/// Whether a dispatch of `role` with `first_constant` is the reflections' miss
/// program (`sr_tracing:CS_RayMiss`) for opaque (`0`) or transparent (`1`)
/// surfaces without ray-tracing structures, which is left out unless
/// `VICTORY_RAYMISS_KEEP=1`. Water's dispatches still run.
pub(crate) fn sky_miss_left_out(role: Option<Role>, first_constant: Option<u32>) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static SKIPPED: AtomicU64 = AtomicU64::new(0);
    if !sky_miss_left_out_for(
        role,
        crate::pipeline::builder_runs(),
        raymiss_keep(),
        first_constant,
    ) {
        return false;
    }
    if SKIPPED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            first_constant,
            "reflections' miss program left out for opaque and transparent surfaces (VICTORY_RAYMISS_KEEP=1 runs it)"
        );
    }
    true
}

/// Root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
pub(crate) const AIR: (u8, u32) = (1, 32);
pub(crate) const MARCH: [(u8, u32); 2] = [(1, 96), (1, 112)];
/// Where the reflections' resolves write them: opaque at `(1, 128)`, alpha at `(1, 136)`.
pub(crate) const REFLECTIONS: [(u8, u32); 2] = [(1, 128), (1, 136)];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    if set == "off" || set == "0" {
        return Set::Off;
    }
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

const G6_AMBIENT: &str = "0.8";
const G6_AIR: &str = "2";
const G6_REFLECT: &str = "1";
const G6_REFLECT_IN: &str = "CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha";

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT").unwrap_or_else(|_| G6_AMBIENT.to_owned());
        let val = if raw.trim().is_empty() { G6_AMBIENT } else { raw.as_str() };
        match parse(val) {
            Set::Off => rt_band().map_or(Set::Off, |b| Set::Estimate(b.level)),
            s => s,
        }
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Band {
    least: f32,
    most: f32,
    level: f32,
}

pub(crate) fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let band = parse_band(&std::env::var("VICTORY_AMBIENT_RT").ok()?)?;
        tracing::info!(
            least = band.least,
            most = band.most,
            level = band.level,
            "the stand-in keeps the traced indirect light in a band (VICTORY_AMBIENT_RT)"
        );
        Some(band)
    })
}

fn parse_band(set: &str) -> Option<Band> {
    let mut parts = set
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    let level = parts.next().flatten().filter(|v| *v > 0.0).unwrap_or(0.8);
    Some(Band { least, most, level })
}

/// Whether the stand-in is on: set, and the title's rays find nothing (or
/// the band is asked for with them).
pub(crate) fn on() -> bool {
    set() != Set::Off && (rt_band().is_some() || !crate::pipeline::builder_runs())
}

fn most_default() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default();
        set.trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v > 0.0)
            .unwrap_or(4.0)
    })
}

fn bounds() -> (f32, f32) {
    match rt_band() {
        Some(b) if crate::pipeline::builder_runs() => (b.least, b.most),
        _ => (1.0, most_default()),
    }
}

fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_else(|_| G6_AIR.to_owned());
        set.trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

fn multiple(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// The most the in-scatter marched along rays holds, as a multiple of the
/// room's slow mean (`VICTORY_AMBIENT_MARCH=<multiple>`; unset or 0: off).
pub(crate) fn march() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| multiple(&std::env::var("VICTORY_AMBIENT_MARCH").unwrap_or_default()))
}

/// The most a reflection may hold, as a multiple of the light around
/// (`VICTORY_AMBIENT_REFLECT=<multiple>`; default `1`, `0`/`off` disables).
fn reflect() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_REFLECT").unwrap_or_else(|_| G6_REFLECT.to_owned());
        let val = if raw.trim().is_empty() { G6_REFLECT } else { raw.as_str() };
        parse_reflect(val)
    })
}

fn parse_reflect(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn reflect_in() -> &'static [String] {
    static SET: OnceLock<Vec<String>> = OnceLock::new();
    SET.get_or_init(|| {
        let held = reflect();
        if held == 0.0 {
            return Vec::new();
        }
        let text = std::env::var("VICTORY_AMBIENT_REFLECT_IN")
            .unwrap_or_else(|_| G6_REFLECT_IN.to_owned());
        let names = parse_reflect_in(&text);
        if names.is_empty() {
            tracing::warn!(
                "VICTORY_AMBIENT_REFLECT without VICTORY_AMBIENT_REFLECT_IN: no reflections are held"
            );
        } else if set() != Set::Off {
            tracing::info!(
                held,
                count = names.len(),
                "reflections held to a multiple of the light around (VICTORY_AMBIENT_REFLECT)"
            );
        }
        names
    })
}

fn parse_reflect_in(set: &str) -> Vec<String> {
    set.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn parse_settle(set: &str) -> Option<Settle> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
    let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
    let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
    let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
    Some(Settle { ms, jump, fresh })
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let s = parse_settle(&raw)?;
        tracing::info!(
            ms = s.ms,
            jump = s.jump,
            fresh = s.fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(s)
    })
}

fn follow(role: Role) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-frame_ms(role) / settle.ms).exp(),
        _ => 0.04,
    }
}

fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#ifdef HOLD_INDIRECT
#define RS "RootConstants(num32BitConstants=17, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3), SRV(t1)"
#elif defined(PLACE) || defined(GATHER) || defined(GATHER_WIDE) || defined(RAISE)
#define RESOLVE_DEPTH
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3), DescriptorTable(SRV(t0))"
#else
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3)"
#endif
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define SHARES (2 * CELLS + 1)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; uint probe;
    float jump; float fresh; float dt; float least;
#ifdef HOLD_INDIRECT
    uint indirect_at;
#endif
};
RWStructuredBuffer<float4> cells : register(u1);
RWStructuredBuffer<float4> points : register(u2);
RWByteAddressBuffer stats : register(u3);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

#ifdef RESOLVE_DEPTH
Texture2D<float> depth : register(t0);
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}
#endif

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        if (c.g < 0.78 * min(c.r, c.b)) c = dot(c, LUMA).xxx;
        c /= max(1.0, dot(c, LUMA) / 20.0);
#ifdef ONCE_BOUNCE
        float4 sh = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        if (sh.y > 0.0) c *= saturate(sh.x);
#endif
        sum += c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef GATHER_WIDE
#define WP 32
#define WS 8
groupshared float4 tile_at[WP * WS];
groupshared float4 tile_light[WP * WS];
groupshared float4 sums[4][WP * WS];
[RootSignature(RS)]
[numthreads(WP, WS, 1)]
void gather_wide(uint3 group : SV_GroupID, uint3 t : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint n = group.x * WP + t.x;
    uint2 at = uint2(n % PX, n / PX);
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint base = 0; base < CELLS; base += WP * WS) {
        tile_at[gi] = cells[CELLS + 1 + base + gi];
        tile_light[gi] = cells[base + gi];
        GroupMemoryBarrierWithGroupSync();
        for (uint k = t.y; k < WP * WS; k += WS) {
            float4 c = tile_at[k];
            float3 L = tile_light[k].rgb;
            float3 d = c.xyz - p;
            float dd = dot(d, d);
            float w = c.w / (dd + r2);
            float3 dir = d / sqrt(dd + 0.25 * r2);
            whole += w;
            toward += w * dir;
            light += w * L;
            red += w * L.r * dir;
            green += w * L.g * dir;
            blue += w * L.b * dir;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    sums[0][gi] = float4(toward, whole);
    sums[1][gi] = float4(light, red.x);
    sums[2][gi] = float4(red.yz, green.xy);
    sums[3][gi] = float4(green.z, blue);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint half_ = WS / 2; half_ > 0; half_ >>= 1) {
        if (t.y < half_) {
            [unroll]
            for (uint k = 0; k < 4; k++) sums[k][gi] += sums[k][gi + half_ * WP];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t.y != 0) return;
    float4 a = sums[0][t.x], b = sums[1][t.x], c = sums[2][t.x], e = sums[3][t.x];
    whole = max(a.w, 1e-6);
    light = b.xyz / whole;
    toward = a.xyz / whole;
    red = float3(b.w, c.xy);
    green = float3(c.zw, e.x);
    blue = e.yzw;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float cap;
    if (constant > 0.0) {
        cap = air * constant;
    } else {
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        float far = float(at.z) / float(d);
        cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
    }
    float3 c = scattered[at];
    if (any((asuint(c) & 0x7f800000u) == 0x7f800000u)) { scattered[at] = float3(0.0, 0.0, 0.0); return; }
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef MARCH
RWTexture2D<float4> marched : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clear_march(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    marched.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 c = marched[at.xy];
    if (any((asuint(c.rgb) & 0x7f800000u) == 0x7f800000u)) { marched[at.xy] = float4(0.0, 0.0, 0.0, c.a); return; }
    float cap = air * dot(cells[CELLS].rgb, LUMA);
    float has = dot(c.rgb, LUMA);
    if (has > cap) marched[at.xy] = float4(c.rgb * (cap / has), c.a);
}
#endif

#if defined(RAISE) || defined(HOLD) || defined(HOLD_INDIRECT)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
bool probe_garbage(float3 c) {
    if (c.g < 0.78 * min(c.r, c.b) && max(c.r, c.b) > 0.008) return true;
    if (c.b > 2.0 * c.g && c.b > c.r && c.b > 0.01) return true;
#ifdef CHROMA_SCRUB
    if (c.g > 2.2 * max(c.r, c.b) && c.g > 0.01) return true;
    if (c.r < 0.35 * min(c.g, c.b) && max(c.g, c.b) > 0.015) return true;
    if (max(c.g, c.b) < 0.18 * c.r && c.r > 0.015) return true;
#endif
    return false;
}
#endif

#if defined(HOLD) || defined(HOLD_INDIRECT)
#ifdef HOLD_INDIRECT
ByteAddressBuffer bounded : register(t1);
#endif
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
#ifdef HOLD_INDIRECT
    if (any(bounded.Load3(indirect_at) == 0)) return;
#endif
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 around = float3(1.0, 0.98, 0.94) * constant;
    if (constant <= 0.0) {
        float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        around = 0;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
            float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
            uint at0 = (q.y * PX + q.x) * 3;
            around += b.x * b.y * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        }
        around = lerp(around, cells[CELLS].rgb, 0.2);
    }
    float top = most * dot(around, LUMA);
    float3 base = min(around, around * most);
    float3 c = unpack(light[at.xy]);
    if (any((asuint(c) & 0x7f800000u) == 0x7f800000u) || probe_garbage(c)) {
        light[at.xy] = pack(base);
        return;
    }
    float has = dot(c, LUMA);
    if (has > top) c *= top / max(has, 1e-6);
    light[at.xy] = pack(lerp(base, max(c, 0.0), 0.20));
}
#endif

#ifdef RAISE
#ifndef RAISE_X
#define RAISE_X 8
#define RAISE_Y 8
#endif
#if RAISE_X == 32 && RAISE_Y == 32
groupshared float4 gs_canopy[81];
groupshared float gs_canopy_nz[81];
#endif
[RootSignature(RS)]
[numthreads(RAISE_X, RAISE_Y, 1)]
void raise(
    uint3 at : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint gi : SV_GroupIndex
) {
    float2 size = float2(width, height);
#if RAISE_X == 32 && RAISE_Y == 32
    if (gi < 81u) {
        int gx = int(gi % 9u);
        int gy = int(gi / 9u);
        int2 gp = clamp(
            int2(gid.xy) * 32 + int2(gx * 4, gy * 4),
            int2(0, 0),
            int2(max(int(width) - 1, 0), max(int(height) - 1, 0))
        );
        float g_canopy = 1.0;
        float gz = 1e6;
        float3 gn = float3(0.0, 0.0, -1.0);
        if (width > 0u && height > 0u && strength > 0.0) {
            float3 gc = seen(gp, size);
            gz = gc.z;
            if (gz < 400.0) {
                float3 gl = seen(gp + int2(-1, 0), size), gr = seen(gp + int2(1, 0), size);
                float3 gu = seen(gp + int2(0, -1), size), gd = seen(gp + int2(0, 1), size);
                float3 gdx = abs(gl.z - gz) < abs(gr.z - gz) ? gc - gl : gr - gc;
                float3 gdy = abs(gu.z - gz) < abs(gd.z - gz) ? gc - gu : gd - gc;
                gn = normalize(cross(gdy, gdx) + float3(0, 0, -1e-9));
                if (dot(gn, gc) > 0.0) gn = -gn;
                const float wide_r = 3.0;
                float g_wide_px = min(wide_r * size.y / (2.0 * tan_y * gz), 192.0);
                if (g_wide_px >= 4.0) {
                    float g_noise = frac(52.9829189 * frac(dot(float2(gp), float2(0.06711056, 0.00583715))));
                    float gwsum = 0.0;
                    const int GNW = 6;
                    for (int can_j = 0; can_j < GNW; can_j++) {
                        float ga = can_j * 2.399963 + g_noise * 6.2831853 + 1.1;
                        float2 gdir = float2(cos(ga), -abs(sin(ga)) * 0.75 - 0.15);
                        float2 go = gdir * (sqrt((can_j + 0.5) / GNW) * g_wide_px);
                        float3 gv = seen(gp + int2(round(go)), size) - gc;
                        float gvv = dot(gv, gv);
                        float gn_over = dot(gv, gn) - 0.008 * gz - 0.02;
                        gwsum += max(gn_over, 0.0) / sqrt(gvv + 1e-6) * saturate(1.0 - gvv / (wide_r * wide_r));
                    }
                    g_canopy = saturate(1.0 - strength * 1.5 * gwsum / GNW);
                }
            }
        }
        gs_canopy[gi] = float4(g_canopy, gz, gn.x, gn.y);
        gs_canopy_nz[gi] = gn.z;
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float open = 1.0;
    float sky_open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
#if RAISE_X == 32 && RAISE_Y == 32
        int2 lt = int2(gtid.xy);
        int gx0 = lt.x >> 2;
        int gy0 = lt.y >> 2;
        float2 cf = float2(lt.x & 3, lt.y & 3) * 0.25;
        float csum = 0.0;
        float cwsum = 0.0;
        for (int can_m = 0; can_m < 4; can_m++) {
            int gxi = gx0 + (can_m & 1);
            int gyi = gy0 + (can_m >> 1);
            uint gidx = uint(gyi * 9 + gxi);
            float4 g4 = gs_canopy[gidx];
            float3 gn_k = float3(g4.zw, gs_canopy_nz[gidx]);
            float2 cb = float2((can_m & 1) ? cf.x : 1.0 - cf.x, (can_m >> 1) ? cf.y : 1.0 - cf.y);
            float wz = 1.0 / (0.02 + abs(g4.y - c.z) / max(c.z, 0.1));
            float nd = saturate(dot(gn_k, n));
            float wn = nd * nd + 0.01;
            float cw = cb.x * cb.y * wz * wn + 1e-5;
            csum += cw * g4.x;
            cwsum += cw;
        }
        float canopy = saturate(csum / max(cwsum, 1e-5));
        sky_open = open * lerp(0.40, 1.0, canopy);
#else
        const float wide_r = 3.0;
        float wide_px = min(wide_r * size.y / (2.0 * tan_y * c.z), 192.0);
        if (wide_px >= 4.0) {
            float wsum = 0.0;
            const int NW = 8;
            for (int j = 0; j < NW; j++) {
                float a = j * 2.399963 + noise * 6.2831853 + 1.1;
                float2 dir2 = float2(cos(a), -abs(sin(a)) * 0.75 - 0.15);
                float2 o = dir2 * (sqrt((j + 0.5) / NW) * wide_px);
                float3 v = seen(p + int2(round(o)), size) - c;
                float vv = dot(v, v);
                float n_over = dot(v, n) - 0.008 * c.z - 0.02;
                wsum += max(n_over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (wide_r * wide_r));
            }
            float canopy = saturate(1.0 - strength * 1.5 * wsum / NW);
            sky_open = open * lerp(0.40, 1.0, canopy);
        } else {
            sky_open = open;
        }
#endif
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    float3 base_est = lerp(found, cells[CELLS].rgb, 0.2) * level;
    base_est = any((asuint(base_est) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(base_est, 0.0);
    if (base_est.g < 0.78 * min(base_est.r, base_est.b)) base_est = dot(base_est, LUMA).xxx;
    found = base_est * open;
    float3 was = unpack(light[p]);
    was = any((asuint(was) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(was, 0.0);
    if (probe_garbage(was)) was = 0.0;
    was *= sky_open;
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(base_est, LUMA) * bound * sky_open, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 written = max(was, found * least);
    light[p] = pack(written);
#ifdef ONCE_BOUNCE
    float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
    uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
    uint2 sub_k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
    uint2 sub_q = uint2((float2(cell) + (float2(sub_k) + 0.5) / 5.0) * size / float2(CX, CY));
    if (sub_q.x == uint(p.x) && sub_q.y == uint(p.y)) {
        float share = dot(was, LUMA) / max(dot(written, LUMA), 1e-6);
        cells[SHARES + (cell.y * CX + cell.x) * 25 + sub_k.y * 5 + sub_k.x] = float4(share, 1.0, 0.0, 0.0);
    }
#endif
}
#endif
"#;

const POINTS: u32 = 160 * 90;
const FAST_RAISE: u32 = 32;

/// Whether `gather_wide` (`32x8` shared-memory tiled cell gather) and `32x32`
/// `raise` groups are used (`VICTORY_AMBIENT_FAST=0` disables; on by default).
fn fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_FAST").is_none_or(|v| v != "0"))
}

/// Scrubs violet, acid-green, electric-cyan, and monochromatic laser-red
/// screen-probe/reflection garbage spikes (`VICTORY_AMBIENT_CHROMA_SCRUB=0` disables;
/// on by default, ported from `trustno1-coder/darner`, GPL-3.0-or-later).
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_CHROMA_SCRUB").is_none_or(|v| v != "0"))
}

/// Single-bounce indirect estimate (`VICTORY_AMBIENT_ONCE=0` disables; on by default,
/// ported from `trustno1-coder/darner`, GPL-3.0-or-later) preventing multi-frame
/// self-illumination washout on white clothing, walls, and covered walkways.
fn once_bounce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_none_or(|v| v != "0"))
}

const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;

struct Pass {
    root: ID3D12RootSignature,
    resolve_root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    gather_wide: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    raise_fast: ID3D12PipelineState,
    air: ID3D12PipelineState,
    march: Option<ID3D12PipelineState>,
    hold: Option<ID3D12PipelineState>,
    hold_indirect: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    stats: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
    reflection_hold: bool,
) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut resolve_root: Option<ID3D12RootSignature> = None;
    let mut indirect_root: Option<ID3D12RootSignature> = None;
    let scrub_def = if chroma_scrub() { "#define CHROMA_SCRUB 1\n" } else { "" };
    let once_def = if once_bounce() { "#define ONCE_BOUNCE 1\n" } else { "" };
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("{scrub_def}{once_def}#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        let target_root = match part {
            "PLACE" | "GATHER" | "GATHER_WIDE" | "RAISE" => &mut resolve_root,
            s if s.starts_with("RAISE\n") => &mut resolve_root,
            "HOLD_INDIRECT" => &mut indirect_root,
            _ => &mut root,
        };
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if target_root.is_none() {
                *target_root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(target_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let gather_wide = pipeline("GATHER_WIDE", s!("gather_wide"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let raise_fast = pipeline(
        &format!("RAISE\n#define RAISE_X {FAST_RAISE}\n#define RAISE_Y {FAST_RAISE}"),
        s!("raise"),
    )?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let march_pso = (march() > 0.0)
        .then(|| pipeline("MARCH", s!("clear_march")))
        .and_then(|made| {
            made.inspect_err(|e| tracing::warn!(error = %e, "no clamp of the marched in-scatter"))
                .ok()
        });
    let hold = if reflection_hold {
        pipeline("HOLD", s!("hold"))
            .inspect_err(|e| tracing::warn!(%e, "no hold of the reflections"))
            .ok()
    } else {
        None
    };
    let hold_indirect = if reflection_hold {
        pipeline("HOLD_INDIRECT", s!("hold"))
            .inspect_err(|e| tracing::warn!(%e, "no hold after indirect reflection resolves"))
            .ok()
    } else {
        None
    };
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        resolve_root: resolve_root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        gather_wide,
        raise,
        raise_fast,
        air,
        march: march_pso,
        hold,
        hold_indirect: indirect_root.zip(hold_indirect),
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        stats: made(256)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes), !reflect_in().is_empty())
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn compute_uav_barrier(
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
) {
    if let Some(l7) = list7
        && crate::host::narrow::on()
    {
        let global = [D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        }];
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: global.as_ptr(),
            },
        };
        // SAFETY: open command list; `global` lives across the call.
        unsafe { l7.Barrier(&[group]) };
        return;
    }
    uav_barrier(list);
}

/// How a resolve of the reflections was dispatched.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dispatched {
    Direct,
    Indirect,
    Counted,
    Empty,
    Multiple,
}

static BY_DISPATCH: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn holds() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let constant = match set() {
        Set::Off => return false,
        Set::Estimate(_) => false,
        Set::Constant(_) => true,
    };
    pass().is_some_and(|p| p.hold.is_some() || p.hold_indirect.is_some())
        && !crate::pipeline::builder_runs()
        && (constant || KEPT.load(Relaxed))
}

const COUNTS_FIRST: u64 = 100;
const COUNTS_EVERY: u64 = 1000;

pub(crate) fn note_reflect(how: Dispatched) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    if how == Dispatched::Counted {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("reflections not held after a counted indirect dispatch");
        }
    }
    if how == Dispatched::Empty {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("reflections not held after a dispatch of no groups");
        }
    }
    BY_DISPATCH[how as usize].fetch_add(1, Relaxed);
    static DUE: Mutex<Option<(u64, u64)>> = Mutex::new(None);
    let frames = counts_due(
        crate::frame::current(),
        &mut DUE.lock().unwrap_or_else(|e| e.into_inner()),
    );
    if let Some(frames) = frames {
        let [direct, indirect_gated, counted, empty, multiple] =
            BY_DISPATCH.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(
            frames,
            direct,
            indirect_gated,
            counted,
            empty,
            multiple,
            "reflections' resolves: direct holds, GPU-gated indirect holds recorded, \
             and counted, empty direct, or multiple-record indirect resolves left alone"
        );
    }
}

fn counts_due(now: u64, at: &mut Option<(u64, u64)>) -> Option<u64> {
    let (first, next) = *at.get_or_insert((now, now + COUNTS_FIRST));
    if now < next {
        return None;
    }
    *at = Some((first, now + COUNTS_EVERY));
    Some(now - first)
}

static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) struct Views {
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct IndirectHold<'a> {
    pub(crate) buffer: &'a ID3D12Resource,
    pub(crate) at: u32,
}

impl IndirectHold<'_> {
    fn run(
        self,
        list: &ID3D12GraphicsCommandList,
        list7: Option<&ID3D12GraphicsCommandList7>,
        pso: &ID3D12PipelineState,
        groups: [u32; 2],
    ) {
        let arguments = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        let readable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        // SAFETY: the open list owns the buffer, and the clamp left it in
        // INDIRECT_ARGUMENT. Restore that state for reuse and list teardown.
        unsafe {
            list.ResourceBarrier(&[transition(self.buffer, arguments, readable)]);
            list.SetComputeRoot32BitConstant(0, self.at, 16);
            list.SetComputeRootShaderResourceView(5, self.buffer.GetGPUVirtualAddress());
            list.SetPipelineState(pso);
            list.Dispatch(groups[0], groups[1], 1);
            list.ResourceBarrier(&[transition(self.buffer, readable, arguments)]);
        }
        compute_uav_barrier(list, list7);
    }
}

pub(crate) fn after(
    list: &HostList,
    role: Role,
    views: &Views,
    indirect: Option<IndirectHold<'_>>,
) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0f32),
        Set::Constant(level) => (0.0, level),
    };
    if role != Role::Radiance && constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    if role == Role::March || role == Role::Miss || role == Role::Air && air() == 0.0 {
        return false;
    }
    if role == Role::Reflect {
        let can_hold = if indirect.is_some() {
            pass.hold_indirect.is_some()
        } else {
            pass.hold.is_some()
        };
        if !can_hold || crate::pipeline::builder_runs() {
            return false;
        }
        static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !HELD.swap(true, Ordering::Relaxed) {
            tracing::info!(size = ?views.size, "the reflection hold is enabled");
        }
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 4 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 16];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    words[8] = follow(role).to_bits();
    let (least, most) = match role {
        Role::Reflect => (0.0, reflect()),
        _ => bounds(),
    };
    words[9] = most.to_bits();
    words[15] = least.to_bits();
    words[10] = air().to_bits();
    words[11] = 0;
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    list.list.before_dispatch();
    let l = list.list.raw();
    let l7 = list.list.list7();
    use crate::host::passtime::{Key, Kind};
    let kind = match role {
        Role::Radiance => Kind::AmbientRadiance,
        Role::Air => Kind::AmbientAir,
        Role::Resolve => Kind::AmbientResolve,
        Role::Miss => Kind::AmbientMiss,
        Role::March => Kind::AmbientMarch,
        Role::Reflect => Kind::ReflectHold,
    };
    let mark = crate::host::passtime::begin(l, Key::Ours(kind));
    let mut dispatches = 0u32;
    let indirect = indirect
        .and_then(|args| pass.hold_indirect.as_ref().map(|(root, pso)| (args, root, pso)));
    let root = if views.depth.is_some() {
        &pass.resolve_root
    } else {
        indirect.map_or(&pass.root, |(_, root, _)| root)
    };
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used the bound views, so the textures are in the
    // states these views need; buffers the list keeps.
    unsafe {
        compute_uav_barrier(l, l7);
        l.SetComputeRootSignature(root);
        l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.stats.GetGPUVirtualAddress());
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(5, depth);
        }
        let mut run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            compute_uav_barrier(l, l7);
            dispatches += 1;
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air => run(
                &pass.air,
                views.size[0].div_ceil(8),
                views.size[1].div_ceil(8),
                views.slices.div_ceil(2),
            ),
            Role::March | Role::Miss => {}
            Role::Reflect => {
                let groups = views.size.map(|size| size.div_ceil(8));
                if let Some((args, _, pso)) = indirect {
                    args.run(l, l7, pso, groups);
                    dispatches += 1;
                } else if let Some(hold) = &pass.hold {
                    run(hold, groups[0], groups[1], 1);
                }
            }
            Role::Resolve => {
                let use_fast = fast();
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    if use_fast {
                        run(&pass.gather_wide, POINTS / 32, 1, 1);
                    } else {
                        run(&pass.gather, 20, 45, 1);
                    }
                }
                if use_fast {
                    run(
                        &pass.raise_fast,
                        views.size[0].div_ceil(FAST_RAISE),
                        views.size[1].div_ceil(FAST_RAISE),
                        1,
                    );
                } else {
                    run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            }
        }
        if l7.is_none() || !crate::host::narrow::on() {
            list.clear_uav_dirty();
        }
    }
    crate::host::passtime::end(l, mark, dispatches.max(1));
    true
}

/// Holds `image` (the gathered in-scatter a reconstruct is about to read:
/// to unordered access, clamped, back) to [`march`] times the slow mean's
/// luminance, hue kept. Sets the list's view heap and replaces its compute
/// root signature and pipeline; false if it recorded nothing.
pub(crate) fn clear_march(list: &HostList, image: This) -> bool {
    use std::sync::atomic::Ordering;
    let (Some(pass), Some(host)) = (pass(), host()) else {
        return false;
    };
    let Some(clamp) = &pass.march else {
        return false;
    };
    if !matches!(set(), Set::Estimate(_)) || !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    let Some(copy) = crate::resource::host_copy(image) else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Format.0 != 10
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                format = d.Format.0,
                flags = d.Flags.0,
                width = d.Width,
                "marched in-scatter: an image that cannot be clamped"
            );
        });
        return false;
    }
    let views = match copy.march_uav(&host.device) {
        Ok(views) => views,
        Err(e) => {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| tracing::warn!(error = %e, "no UAV for the marched in-scatter"));
            return false;
        }
    };
    const WRITTEN: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
    const READ: u32 = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32;
    list.settle(&copy, WRITTEN);
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let mut words = [0u32; 16];
    words[10] = march().to_bits();
    list.list.before_dispatch();
    let l = list.list.raw();
    let l7 = list.list.list7();
    let mark = crate::host::passtime::begin(
        l,
        crate::host::passtime::Key::Ours(crate::host::passtime::Kind::AmbientMarch),
    );
    compute_uav_barrier(l, l7);
    // SAFETY: the list's texture state holds this exact copy and its immutable heap until reset.
    unsafe {
        let gpu = views.GetGPUDescriptorHandleForHeapStart();
        l.SetDescriptorHeaps(&[Some(views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, gpu);
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.stats.GetGPUVirtualAddress());
        l.SetPipelineState(clamp);
        l.Dispatch((d.Width as u32).div_ceil(8), d.Height.div_ceil(8), 1);
    }
    compute_uav_barrier(l, l7);
    crate::host::passtime::end(l, mark, 1);
    list.settle(&copy, READ);
    #[cfg(feature = "diagnostics")]
    {
        crate::capture::note_target(image);
        list.note_op(|| format!("ambient March target={image:p}"));
    }
    static TOLD: Mutex<u32> = Mutex::new(0);
    let mut said = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if *said < 4 {
        *said += 1;
        tracing::info!(
            width = d.Width,
            height = d.Height,
            most = march(),
            "the marched in-scatter is held to the light of the room"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_settle(""), None);
        assert_eq!(parse_settle("0"), None);
        assert_eq!(
            parse_settle("250"),
            Some(Settle { ms: 250.0, jump: 3.0, fresh: 0.0 })
        );
        assert_eq!(
            parse_settle("250, 0, 1.5"),
            Some(Settle { ms: 250.0, jump: 0.0, fresh: 1.5 })
        );
        assert_eq!(parse_reflect(""), 0.0);
        assert_eq!(parse_reflect("off"), 0.0);
        assert_eq!(parse_reflect("0"), 0.0);
        assert_eq!(parse_reflect("-1"), 0.0);
        assert_eq!(parse_reflect("nan"), 0.0);
        assert_eq!(parse_reflect("1.5"), 1.5);
        assert!(parse_reflect_in("").is_empty());
        assert!(parse_reflect_in(" , ,").is_empty());
        assert_eq!(parse_reflect_in("Ab, Cd ,"), ["Ab", "Cd"]);
    }

    #[test]
    fn the_band_with_rays() {
        assert_eq!(
            parse_band("0.5,1.5"),
            Some(Band { least: 0.5, most: 1.5, level: 0.8 })
        );
        assert_eq!(
            parse_band("1,1,0.6"),
            Some(Band { least: 1.0, most: 1.0, level: 0.6 })
        );
        assert_eq!(
            parse_band("2,1"),
            Some(Band { least: 2.0, most: 2.0, level: 0.8 })
        );
        assert_eq!(
            parse_band("0.7"),
            Some(Band { least: 0.7, most: 4.0, level: 0.8 })
        );
        assert_eq!(parse_band(""), None);
        assert_eq!(parse_band("x,1"), None);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(
            role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."),
            Some(Role::Resolve)
        );
        assert_eq!(
            role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."),
            Some(Role::Radiance)
        );
        assert_eq!(
            role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"),
            Some(Role::Air)
        );
        assert_eq!(
            role(b"..CS_ReconstructRaymarchClassifiedFull_2d384eab_Wrapped.."),
            Some(Role::March)
        );
        assert_eq!(
            role(b"CS_ReconstructRaymarchClassifiedNoAlpha_2d384eab"),
            Some(Role::March)
        );
        assert_eq!(
            role(b"..CS_RayMiss_de6b91a6_Wrapped.."),
            Some(Role::Miss)
        );
        assert_eq!(
            role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."),
            None
        );
        assert_eq!(
            role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."),
            None
        );
        assert!(sky_miss_left_out_for(Some(Role::Miss), false, false, Some(0)));
        assert!(sky_miss_left_out_for(Some(Role::Miss), false, false, Some(1)));
        assert!(!sky_miss_left_out_for(Some(Role::Miss), false, false, Some(2)));
        assert!(!sky_miss_left_out_for(Some(Role::Miss), false, false, None));
        assert!(!sky_miss_left_out_for(Some(Role::Miss), true, false, Some(0)));
        assert!(!sky_miss_left_out_for(Some(Role::Miss), false, true, Some(0)));
        assert!(!sky_miss_left_out_for(Some(Role::Resolve), false, false, Some(0)));
        let reflect = ["ResolveA".to_owned(), "ResolveB".to_owned()];
        assert_eq!(role_in(b"..ResolveA_1..", &reflect), Some(Role::Reflect));
        assert_eq!(role_in(b"..ResolveB..", &reflect), Some(Role::Reflect));
        assert_eq!(role_in(b"..ResolveA..", &[]), None);
        assert_eq!(role_in(b"..ResolveC..", &reflect), None);
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes), true).expect("the passes");
        crate::host::compile(&format!("#define MARCH\n{SOURCE}"), s!("clear_march"), s!("cs_5_1"))
            .expect("the march clamp");
    }

    #[test]
    fn the_hold_compiles() {
        let source = format!("#define HOLD\n{SOURCE}");
        let code = crate::host::compile(&source, s!("hold"), s!("cs_5_1")).expect("the hold");
        assert!(!code.is_empty());
    }

    #[test]
    fn indirect_hold_only_changes_the_texture_after_nonempty_dispatches() {
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};

        let mut warp = WarpHarness::new().expect("a D3D12 WARP adapter");
        let pass = make(&warp.device, |bytes| Some(warp.default_uav(bytes)), true).unwrap();
        let (root, pso) = pass.hold_indirect.as_ref().expect("the guarded hold PSO");
        let (initial, initial_bytes, _) = warp.shared_buffer(256);
        let (readback, readback_bytes, _) = warp.shared_buffer(256);
        let (records, records_bytes, _) = warp.shared_buffer(64);
        let (oversized, oversized_bytes, _) = warp.shared_buffer(12);
        let (_budget, budget_bytes, budget) = warp.shared_buffer(256);
        let clamped = warp.default_uav(12);
        let mut words = [0u32; 16];
        words[1] = 1.0f32.to_bits();
        words[9] = 0.25f32.to_bits();
        const BRIGHT: u32 = (31 << 27) | 511;

        // SAFETY: plain D3D12 resource/descriptor creation and mapped test
        // buffers. Every command list is submitted before its resources drop.
        unsafe {
            initial_bytes.cast::<u32>().write_volatile(BRIGHT);
            std::ptr::copy_nonoverlapping([65535u32, 65535, 1].as_ptr(), oversized_bytes.cast(), 3);
            std::ptr::write_bytes(budget_bytes, 0, 256);
            let mut texture = None;
            warp.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 1,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R32_UINT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let heap: ID3D12DescriptorHeap = warp
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            warp.device.CreateUnorderedAccessView(
                &texture,
                None::<&ID3D12Resource>,
                None,
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let placed = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(resource),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32_UINT,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let image = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            for dimensions in [
                Some([1u32, 1, 1]),
                Some([0, 1, 1]),
                Some([1, 0, 1]),
                Some([1, 1, 0]),
                None,
            ] {
                let (buffer, at) = if let Some(dimensions) = dimensions {
                    let alternate = if dimensions.contains(&0) { [1u32; 3] } else { [0u32; 3] };
                    std::ptr::copy_nonoverlapping(alternate.as_ptr(), records_bytes.cast(), 3);
                    std::ptr::copy_nonoverlapping(
                        dimensions.as_ptr(),
                        records_bytes.add(32).cast(),
                        3,
                    );
                    warp.list.ResourceBarrier(&[transition(
                        &records,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    )]);
                    (records.clone(), 32)
                } else {
                    warp.clamp_dispatch(&oversized, budget, &clamped);
                    (clamped.clone(), 0)
                };
                let args = IndirectHold { buffer: &buffer, at };
                let list = &warp.list;
                list.CopyTextureRegion(&image, 0, 0, 0, &placed(&initial), None);
                list.ResourceBarrier(&[transition(
                    &texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(root);
                list.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
                list.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, pass.stats.GetGPUVirtualAddress());
                args.run(list, None, pso, [1, 1]);
                list.ResourceBarrier(&[transition(
                    &texture,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyTextureRegion(&placed(&readback), 0, 0, 0, &image, None);
                if dimensions.is_none() {
                    list.ResourceBarrier(&[transition(
                        &buffer,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&readback, 16, &buffer, 0, 12);
                }
                list.ResourceBarrier(&[transition(
                    &texture,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                warp.submit_and_wait();
                let texel = readback_bytes.cast::<u32>().read_volatile();
                let empty = dimensions.is_none_or(|d| d.contains(&0));
                assert_eq!(texel == BRIGHT, empty, "dispatch dimensions {dimensions:?}");
                if dimensions.is_none() {
                    let clamped =
                        std::slice::from_raw_parts(readback_bytes.add(16).cast::<u32>(), 3);
                    assert_eq!(clamped, [0; 3], "the GPU clamp zeroed the input grid");
                }
            }
        }
    }

    #[test]
    fn counts_by_dispatch_are_due_after_the_first_note_then_every_so_often() {
        let mut at = None;
        assert_eq!(counts_due(50, &mut at), None);
        assert_eq!(counts_due(50 + COUNTS_FIRST - 1, &mut at), None);
        assert_eq!(counts_due(50 + COUNTS_FIRST, &mut at), Some(COUNTS_FIRST));
        assert_eq!(counts_due(50 + COUNTS_FIRST + 1, &mut at), None);
        let later = 50 + COUNTS_FIRST + COUNTS_EVERY;
        assert_eq!(counts_due(later, &mut at), Some(COUNTS_FIRST + COUNTS_EVERY));
        assert_eq!(counts_due(later + 1, &mut at), None);
    }

    #[test]
    fn ambient_fast_pipelines_compile_on_gpu() {
        let Some(host) = host() else {
            return;
        };
        let made = make(&host.device, |bytes| host.uav_buffer(bytes), true)
            .expect("ambient pipelines including gather_wide and raise_fast compile");
        let _ = (&made.gather_wide, &made.raise_fast);
    }
}
