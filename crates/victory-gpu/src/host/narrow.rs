//! Narrowed D3D12 Enhanced Global Barriers for the title's `barrier_groups`
//! (`VICTORY_NARROW_WAITS`, on by default when `EnhancedBarriersSupported` is
//! available; `VICTORY_NARROW_WAITS=0` restores legacy null UAV barriers).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Compute shader stages after a barrier ([`Scope::after`]).
pub(crate) const COMPUTE: u8 = 1;
/// Vertex, mesh, amplification and pixel shader stages, plus IA vertex/index input.
pub(crate) const GRAPHICS: u8 = 2;
/// Indirect command argument fetch (`D3D12_BARRIER_SYNC_EXECUTE_INDIRECT`).
pub(crate) const FETCH: u8 = 4;

/// One barrier synthesized from the title's held waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scope {
    /// Whether graphics shader stages before the barrier must also be waited for
    /// (compute shaders are always waited for).
    pub(crate) drawn: bool,
    /// Stages waiting after the barrier ([`COMPUTE`], [`GRAPHICS`], [`FETCH`]).
    pub(crate) after: u8,
}

/// Which prior shader stages a title barrier asks to synchronize before.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum WaitKind {
    /// Only `COMPUTE_SHADING` / `EXECUTE_INDIRECT` in `SyncBefore`.
    ComputeOnly = 0,
    /// Graphics shader stages in `SyncBefore`, `AccessBefore == UNORDERED_ACCESS` only.
    GraphicsUav = 1,
    /// Graphics stages in `SyncBefore` with non-UAV `AccessBefore` (e.g. SRV/VB/IB/COMMON WAR) or legacy wait.
    GraphicsAll = 2,
}

impl WaitKind {
    #[inline]
    pub(crate) fn merge(self, other: Self) -> Self {
        if (other as u8) > (self as u8) {
            other
        } else {
            self
        }
    }
}

/// Upcoming command kind on a [`crate::host::HostList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// Title compute dispatch (`wide`: keep all shader stages after the wait;
    /// `fetch`: indirect dispatch reading title-written arguments directly).
    Dispatch { wide: bool, fetch: bool },
    /// Title draw (`fetch`: indirect draw reading title-written arguments directly;
    /// `writes_uav`: whether any bound graphics shader stage stores to buffer/image UAVs).
    Draw { fetch: bool, writes_uav: bool },
    /// Any other command recorded onto the list.
    Other,
}

const PENDING: u8 = 1;
const PENDING_DRAWN: u8 = 1 << 1;
const DRAWN: u8 = 1 << 2;
const OWED_GRAPHICS: u8 = 1 << 3;
const OWED_GRAPHICS_DRAWN: u8 = 1 << 4;
const OWED_FETCH: u8 = 1 << 5;
const OWED_FETCH_DRAWN: u8 = 1 << 6;
const DRAWN_READ: u8 = 1 << 7;

/// Per-list barrier narrowing state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct State(pub(crate) u8);

impl State {
    /// Initial state at list creation and after reset when `VICTORY_P8_CLOSE_FLUSH_OWED=0`:
    /// earlier lists on the queue may have drawn and left graphics stages or indirect fetch owed.
    pub(crate) const START: Self = Self(
        DRAWN
            | DRAWN_READ
            | OWED_GRAPHICS
            | OWED_GRAPHICS_DRAWN
            | OWED_FETCH
            | OWED_FETCH_DRAWN,
    );

    /// Initial state at list creation and after reset when `VICTORY_P8_CLOSE_FLUSH_OWED=1`:
    /// every preceding list finishes all `PENDING | OWED_GRAPHICS | OWED_FETCH` waits inside
    /// `HostList::close()` (`on_close()`), so new lists start with zero phantom owed barriers
    /// while still conservatively assuming an earlier list may have drawn (`DRAWN | DRAWN_READ`).
    pub(crate) const START_CLEAN: Self = Self(DRAWN | DRAWN_READ);

    #[inline]
    pub(crate) fn initial() -> Self {
        if p8_close_flush_owed() {
            Self::START_CLEAN
        } else {
            Self::START
        }
    }

    fn has(self, bits: u8) -> bool {
        self.0 & bits != 0
    }

    #[inline]
    pub(crate) fn has_unfinished_wait(self) -> bool {
        self.has(PENDING | OWED_GRAPHICS | OWED_FETCH)
    }

    pub(crate) fn pending(self) -> bool {
        self.has(PENDING)
    }

    pub(crate) fn pending_drawn(self) -> bool {
        self.has(PENDING_DRAWN)
    }

    pub(crate) fn owed_fetch(self) -> bool {
        self.has(OWED_FETCH)
    }

    /// Whether any graphics draw (UAV-writing or read-only) may have executed
    /// without a subsequent wait ordering its shader accesses.
    pub(crate) fn drawn_since_wait(self) -> bool {
        self.has(DRAWN | DRAWN_READ | PENDING_DRAWN)
    }

    /// Whether a UAV-writing graphics draw may have executed without a
    /// subsequent wait ordering its UAV writes (`DRAWN | PENDING_DRAWN`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn uav_drawn_since_wait(self) -> bool {
        self.has(DRAWN | PENDING_DRAWN)
    }

    /// Holds a title wait of `kind`; returns `(next_state, joined_existing_pending)`.
    pub(crate) fn wait_kind(self, kind: WaitKind) -> (Self, bool) {
        let drawn = match kind {
            WaitKind::ComputeOnly => 0,
            WaitKind::GraphicsUav => {
                if self.has(DRAWN) {
                    PENDING_DRAWN
                } else {
                    0
                }
            }
            WaitKind::GraphicsAll => {
                if self.has(DRAWN | DRAWN_READ) {
                    PENDING_DRAWN
                } else {
                    0
                }
            }
        };
        (Self(self.0 | PENDING | drawn), self.has(PENDING))
    }

    /// Holds a title wait scoped to `sync_graphics_before` (`false` = compute-only).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn wait_scoped(self, sync_graphics_before: bool) -> (Self, bool) {
        self.wait_kind(if sync_graphics_before {
            WaitKind::GraphicsAll
        } else {
            WaitKind::ComputeOnly
        })
    }

    /// Holds a title wait; returns `(next_state, joined_existing_pending)`.
    pub(crate) fn wait(self) -> (Self, bool) {
        self.wait_kind(WaitKind::GraphicsAll)
    }

    /// Computes the barrier (if any) required immediately before recording `what`.
    pub(crate) fn before(self, what: Use) -> (Self, Option<Scope>) {
        let s = self.0;
        let pending = self.has(PENDING);
        match what {
            Use::Other if pending => {
                let drawn =
                    self.has(PENDING_DRAWN | DRAWN | DRAWN_READ) || self.has(OWED_GRAPHICS_DRAWN);
                let mut n = s
                    & !(PENDING
                        | PENDING_DRAWN
                        | DRAWN
                        | DRAWN_READ
                        | OWED_GRAPHICS
                        | OWED_GRAPHICS_DRAWN);
                n |= OWED_FETCH | if drawn { OWED_FETCH_DRAWN } else { 0 };
                (Self(n), Some(Scope { drawn, after: COMPUTE | GRAPHICS }))
            }
            Use::Other => (self, None),
            Use::Dispatch { wide, fetch } => {
                let fetch_due = fetch && self.has(PENDING | OWED_FETCH);
                if !pending && !fetch_due {
                    return (self, None);
                }
                if !pending {
                    let drawn = self.has(OWED_FETCH_DRAWN);
                    let n = s & !(OWED_FETCH | OWED_FETCH_DRAWN);
                    return (Self(n), Some(Scope { drawn, after: FETCH }));
                }
                if wide {
                    let mut drawn = self.has(PENDING_DRAWN) || self.has(OWED_GRAPHICS_DRAWN);
                    let mut after = COMPUTE | GRAPHICS;
                    if fetch_due {
                        drawn |= self.has(OWED_FETCH_DRAWN);
                        after |= FETCH;
                    }
                    let mut n =
                        s & !(PENDING | PENDING_DRAWN | OWED_GRAPHICS | OWED_GRAPHICS_DRAWN);
                    if drawn {
                        n &= !(DRAWN | DRAWN_READ);
                    }
                    if fetch_due {
                        n &= !(OWED_FETCH | OWED_FETCH_DRAWN);
                    } else {
                        n |= OWED_FETCH | if drawn { OWED_FETCH_DRAWN } else { 0 };
                    }
                    (Self(n), Some(Scope { drawn, after }))
                } else {
                    let pending_drawn = self.has(PENDING_DRAWN);
                    let mut drawn = pending_drawn;
                    let mut after = COMPUTE;
                    if fetch_due {
                        drawn |= self.has(OWED_FETCH_DRAWN);
                        after |= FETCH;
                    }
                    let mut n = s & !(PENDING | PENDING_DRAWN);
                    if drawn {
                        n &= !(DRAWN | DRAWN_READ);
                    }
                    n |= OWED_GRAPHICS;
                    if drawn {
                        n |= OWED_GRAPHICS_DRAWN;
                    }
                    if fetch_due {
                        n &= !(OWED_FETCH | OWED_FETCH_DRAWN);
                    } else {
                        n |= OWED_FETCH;
                        if drawn {
                            n |= OWED_FETCH_DRAWN;
                        }
                    }
                    (Self(n), Some(Scope { drawn, after }))
                }
            }
            Use::Draw { fetch, writes_uav } => {
                let mark_drawn = if writes_uav {
                    DRAWN | DRAWN_READ
                } else {
                    DRAWN_READ
                };
                let fetch_due = fetch && self.has(PENDING | OWED_FETCH);
                let owed = self.has(OWED_GRAPHICS);
                if !pending && !owed && !fetch_due {
                    return (Self(s | mark_drawn), None);
                }
                let mut drawn = owed && self.has(OWED_GRAPHICS_DRAWN);
                let mut after = 0;
                if pending {
                    drawn |= self.has(PENDING_DRAWN);
                    after |= COMPUTE | GRAPHICS;
                }
                if owed {
                    after |= GRAPHICS;
                }
                if fetch_due {
                    drawn |= self.has(OWED_FETCH_DRAWN);
                    after |= FETCH;
                }
                let mut n = s & !(PENDING | PENDING_DRAWN | OWED_GRAPHICS | OWED_GRAPHICS_DRAWN);
                if pending && drawn {
                    n &= !(DRAWN | DRAWN_READ);
                }
                if pending && !fetch_due {
                    n |= OWED_FETCH | if drawn { OWED_FETCH_DRAWN } else { 0 };
                }
                if fetch_due {
                    n &= !(OWED_FETCH | OWED_FETCH_DRAWN);
                }
                (Self(n | mark_drawn), Some(Scope { drawn, after }))
            }
        }
    }

    /// Flushes any remaining `PENDING`, `OWED_GRAPHICS`, or `OWED_FETCH` barrier
    /// immediately before `Close()` (`VICTORY_P8_CLOSE_FLUSH_OWED`), guaranteeing
    /// subsequent command lists on the queue inherit zero owed waits.
    pub(crate) fn on_close(self) -> (Self, Option<Scope>) {
        let pending = self.has(PENDING);
        let owed_g = self.has(OWED_GRAPHICS);
        let owed_f = self.has(OWED_FETCH);
        if !pending && !owed_g && !owed_f {
            return (self, None);
        }
        let drawn = (pending && self.has(PENDING_DRAWN))
            || (owed_g && self.has(OWED_GRAPHICS_DRAWN))
            || (owed_f && self.has(OWED_FETCH_DRAWN));
        let mut after = 0u8;
        if pending {
            after |= COMPUTE | GRAPHICS | FETCH;
        } else {
            if owed_g {
                after |= GRAPHICS;
            }
            if owed_f {
                after |= FETCH;
            }
        }
        let mut n = self.0
            & !(PENDING
                | PENDING_DRAWN
                | OWED_GRAPHICS
                | OWED_GRAPHICS_DRAWN
                | OWED_FETCH
                | OWED_FETCH_DRAWN);
        if pending && drawn {
            n &= !(DRAWN | DRAWN_READ);
        }
        (Self(n), Some(Scope { drawn, after }))
    }

    /// Notes a legacy null-UAV barrier (`ResourceBarrier`) recorded directly.
    /// Since a legacy UAV barrier orders shader stages (`COMPUTE | GRAPHICS`)
    /// but not `EXECUTE_INDIRECT` unless `fetch` is true, `OWED_FETCH` is set
    /// when `fetch` is false so a later direct mesh indirect draw still syncs.
    pub(crate) fn full(self, fetch: bool) -> (Self, bool) {
        let absorbed = self.has(PENDING);
        let drawn = self.has(PENDING_DRAWN | DRAWN | DRAWN_READ);
        let mut n = self.0
            & !(PENDING
                | PENDING_DRAWN
                | DRAWN
                | DRAWN_READ
                | OWED_GRAPHICS
                | OWED_GRAPHICS_DRAWN);
        if fetch {
            n &= !(OWED_FETCH | OWED_FETCH_DRAWN);
        } else {
            n |= OWED_FETCH;
            if drawn {
                n |= OWED_FETCH_DRAWN;
            }
        }
        (Self(n), absorbed)
    }
}

/// Builds the `D3D12_GLOBAL_BARRIER` for `scope`.
pub(crate) fn global(scope: Scope) -> D3D12_GLOBAL_BARRIER {
    let mut sync_before = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    if scope.drawn {
        sync_before |= D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING;
    }
    let mut sync_after = D3D12_BARRIER_SYNC_NONE;
    let mut access_after = D3D12_BARRIER_ACCESS_COMMON;
    let shaders = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER;
    if scope.after & COMPUTE != 0 {
        sync_after |= D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        access_after |= shaders;
    }
    if scope.after & GRAPHICS != 0 {
        sync_after |= D3D12_BARRIER_SYNC_INDEX_INPUT
            | D3D12_BARRIER_SYNC_VERTEX_SHADING
            | D3D12_BARRIER_SYNC_PIXEL_SHADING;
        access_after |=
            shaders | D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_INDEX_BUFFER;
    }
    if scope.after & FETCH != 0 {
        sync_after |= D3D12_BARRIER_SYNC_EXECUTE_INDIRECT;
        access_after |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
    }
    D3D12_GLOBAL_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: access_after,
    }
}

/// Execution-only compute->compute global barrier for pure Write-After-Read
/// hazards: drains prior compute shader reads without flushing or invalidating
/// GPU L1/L2 caches (`AccessBefore = AccessAfter = NO_ACCESS`).
pub(crate) fn global_war_exec() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_NO_ACCESS,
    }
}

/// Whether the host D3D12 device supports Enhanced Barriers.
pub(crate) fn supported() -> Option<bool> {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return Some(on);
    }
    let host = crate::host::host_made()?;
    Some(*ON.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: valid feature query buffer.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        let on = known.is_ok() && o.EnhancedBarriersSupported.as_bool();
        if !on {
            tracing::warn!(
                "the host has no enhanced barriers: the title's waits are recorded whole (VICTORY_NARROW_WAITS)"
            );
        }
        on
    }))
}

fn switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NARROW_WAITS").is_none_or(|v| v != "0"))
}

/// Whether lists track narrowed barrier state.
pub(crate) fn kept() -> bool {
    static KEPT: OnceLock<bool> = OnceLock::new();
    if let Some(&kept) = KEPT.get() {
        return kept;
    }
    if !(cfg!(test) || switch_on()) {
        return *KEPT.get_or_init(|| false);
    }
    match supported() {
        Some(on) => *KEPT.get_or_init(|| on),
        None => false,
    }
}

/// Whether the title's `barrier_groups` waits are narrowed (`VICTORY_NARROW_WAITS=0`: off).
pub(crate) fn on() -> bool {
    kept() && switch_on()
}

/// `VICTORY_NARROW_WAITS_WIDE_AFTER=1` (default off): keep all shader stages after dispatches.
pub(crate) fn wide_after() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NARROW_WAITS_WIDE_AFTER").is_some_and(|v| v == "1"))
}

/// `VICTORY_P8_CLOSE_FLUSH_OWED` (default on unless `"0"`): flush any remaining
/// `PENDING | OWED_GRAPHICS | OWED_FETCH` waits in `before_close()` so new/reset
/// command lists start with [`State::START_CLEAN`] (zero phantom `OwedOnly` drains).
#[inline]
pub(crate) fn p8_close_flush_owed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_P8_CLOSE_FLUSH_OWED").is_none_or(|v| v != "0"))
}

static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

#[derive(Clone, Copy)]
pub(crate) enum Count {
    Held,
    Joined,
    Absorbed,
    AtDispatch,
    AtDraw,
    AtOther,
    AtClose,
    OwedOnly,
    Legacy,
}

pub(crate) fn count(what: Count) {
    COUNTS[what as usize].fetch_add(1, Relaxed);
}

static BY_SCOPE: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

pub(crate) fn made(scope: Scope) {
    BY_SCOPE[usize::from(scope.drawn) * 8 + usize::from(scope.after & 7)].fetch_add(1, Relaxed);
}

fn named(drawn: bool, after: u8) -> String {
    let before = if drawn { "shaders" } else { "compute" };
    let mut to = match after & (COMPUTE | GRAPHICS) {
        COMPUTE => "compute",
        GRAPHICS => "draws",
        0 => "",
        _ => "shaders",
    }
    .to_owned();
    if after & FETCH != 0 {
        to.push_str(if to.is_empty() { "fetch" } else { "+fetch" });
    }
    format!("{before}->{to}")
}

pub(crate) fn line(frames: f64) {
    let counts = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let scopes = BY_SCOPE.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    if counts[Count::Held as usize] == 0.0 && scopes.iter().all(|&n| n == 0.0) {
        return;
    }
    let made: f64 = scopes.iter().sum();
    let by: Vec<String> = scopes
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n > 0.0)
        .map(|(i, &n)| format!("{} {n:.0}", named(i >= 8, (i % 8) as u8)))
        .collect();
    tracing::info!(
        "the title's waits narrowed per frame (VICTORY_NARROW_WAITS: now {}, wide after {}, close flush owed {}): {:.0} held, {:.0} joined to one \
         held, {:.0} recorded whole by another wait; {made:.0} barriers made: {:.0} at its dispatches, {:.0} at draws, {:.0} at \
         other uses, {:.0} at close, {:.0} for owed stages alone, {:.0} as null barriers; by scope (before->after): {}",
        if on() { "on" } else { "off" },
        if wide_after() { "on" } else { "off" },
        if p8_close_flush_owed() { "on" } else { "off" },
        counts[Count::Held as usize],
        counts[Count::Joined as usize],
        counts[Count::Absorbed as usize],
        counts[Count::AtDispatch as usize],
        counts[Count::AtDraw as usize],
        counts[Count::AtOther as usize],
        counts[Count::AtClose as usize],
        counts[Count::OwedOnly as usize],
        counts[Count::Legacy as usize],
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u8 = COMPUTE | GRAPHICS;

    fn scope(drawn: bool, after: u8) -> Option<Scope> {
        Some(Scope { drawn, after })
    }

    fn run(start: State, steps: &[Use]) -> (State, Vec<Option<Scope>>) {
        let mut s = start;
        let mut out = Vec::new();
        for &u in steps {
            let (n, b) = s.before(u);
            s = n;
            out.push(b);
        }
        (s, out)
    }

    #[test]
    fn a_wait_is_recorded_before_the_next_command_with_the_scopes_it_needs() {
        const DISPATCH: Use = Use::Dispatch { wide: false, fetch: false };
        const WIDE: Use = Use::Dispatch { wide: true, fetch: false };
        const DISPATCH_FETCH: Use = Use::Dispatch { wide: false, fetch: true };
        const WIDE_FETCH: Use = Use::Dispatch { wide: true, fetch: true };
        const DRAW: Use = Use::Draw { fetch: false, writes_uav: true };
        const FETCHED: Use = Use::Draw { fetch: true, writes_uav: true };
        let cases: &[(bool, &[Use], &[Option<Scope>])] = &[
            (false, &[DISPATCH], &[scope(false, COMPUTE)]),
            (true, &[DISPATCH], &[scope(true, COMPUTE)]),
            (false, &[DISPATCH_FETCH], &[scope(false, COMPUTE | FETCH)]),
            (true, &[DISPATCH_FETCH], &[scope(true, COMPUTE | FETCH)]),
            (false, &[WIDE_FETCH, DRAW], &[scope(false, ALL | FETCH), None]),
            (false, &[DISPATCH, DISPATCH_FETCH, DRAW], &[scope(false, COMPUTE), scope(false, FETCH), scope(false, GRAPHICS)]),
            (true, &[DISPATCH_FETCH, DISPATCH_FETCH, DRAW], &[scope(true, COMPUTE | FETCH), None, scope(true, GRAPHICS)]),
            (false, &[DISPATCH, DRAW, DRAW], &[scope(false, COMPUTE), scope(false, GRAPHICS), None]),
            (true, &[DISPATCH, DRAW], &[scope(true, COMPUTE), scope(true, GRAPHICS)]),
            (false, &[WIDE, DRAW], &[scope(false, ALL), None]),
            (false, &[DRAW, FETCHED], &[scope(false, ALL), scope(false, FETCH)]),
            (false, &[FETCHED], &[scope(false, ALL | FETCH)]),
            (true, &[FETCHED, FETCHED], &[scope(true, ALL | FETCH), None]),
            (false, &[DISPATCH, FETCHED], &[scope(false, COMPUTE), scope(false, GRAPHICS | FETCH)]),
            (false, &[Use::Other, Use::Other, DRAW], &[scope(false, ALL), None, None]),
            (true, &[Use::Other], &[scope(true, ALL)]),
            (false, &[DISPATCH, Use::Other, DISPATCH], &[scope(false, COMPUTE), None, None]),
        ];
        for (i, &(drawn, steps, expected)) in cases.iter().enumerate() {
            let start = if drawn { State::START } else { State(0) };
            let (held, joined) = start.wait();
            assert!(!joined && held.pending(), "case {i}");
            let (_, got) = run(held, steps);
            assert_eq!(got, expected, "case {i}: {steps:?}");
        }
    }

    #[test]
    fn a_list_starts_owing_the_draws_and_the_fetch() {
        let (s, b) = State::START.before(Use::Dispatch { wide: false, fetch: false });
        assert_eq!(b, None);
        let (s, b) = s.before(Use::Draw { fetch: false, writes_uav: true });
        assert_eq!(b, scope(true, GRAPHICS));
        let (s, b) = s.before(Use::Draw { fetch: false, writes_uav: true });
        assert_eq!(b, None);
        let (s, b) = s.before(Use::Draw { fetch: true, writes_uav: true });
        assert_eq!(b, scope(true, FETCH));
        assert_eq!(s.before(Use::Draw { fetch: true, writes_uav: true }).1, None);
        let (s, _) = State::START.wait();
        assert_eq!(s.before(Use::Draw { fetch: true, writes_uav: true }).1, scope(true, ALL | FETCH));

        // Direct indirect dispatch at list start consumes owed FETCH without clearing owed GRAPHICS.
        let (s, b) = State::START.before(Use::Dispatch { wide: false, fetch: true });
        assert_eq!(b, scope(true, FETCH));
        assert_eq!(s.before(Use::Dispatch { wide: false, fetch: true }).1, None);
        assert_eq!(s.before(Use::Draw { fetch: true, writes_uav: true }).1, scope(true, GRAPHICS));

        // `drawn_since_wait` tracks un-waited graphics draws and clears after a flushed wait or full barrier.
        assert!(State::START.drawn_since_wait());
        let (held, _) = State::START.wait();
        assert!(held.drawn_since_wait());
        let (after_dispatch, _) = held.before(Use::Dispatch { wide: false, fetch: false });
        assert!(!after_dispatch.drawn_since_wait());
        let (after_draw, _) = after_dispatch.before(Use::Draw { fetch: false, writes_uav: true });
        assert!(after_draw.drawn_since_wait());
        assert!(after_draw.uav_drawn_since_wait());
        let (after_full, _) = after_draw.full(false);
        assert!(!after_full.drawn_since_wait());
        assert!(!after_full.uav_drawn_since_wait());
    }

    #[test]
    fn non_uav_draw_consumes_pending_and_owed_without_setting_uav_drawn() {
        let rtv_draw = Use::Draw {
            fetch: false,
            writes_uav: false,
        };
        let cs_dispatch = Use::Dispatch {
            wide: false,
            fetch: false,
        };

        // From clean state: RTV-only draw does NOT set `DRAWN` (`uav_drawn_since_wait == false`),
        // so both `ComputeOnly` and `GraphicsUav` barriers stay `drawn == false` (`compute->compute`),
        // while `GraphicsAll` (WAR) still remembers `DRAWN_READ` (`drawn == true`).
        let (s, b) = State(0).before(rtv_draw);
        assert_eq!(b, None);
        assert!(!s.uav_drawn_since_wait());
        assert!(s.drawn_since_wait());

        let (held_cs, _) = s.wait_scoped(false);
        let (s_after_cs, b_cs) = held_cs.before(cs_dispatch);
        assert_eq!(b_cs, scope(false, COMPUTE));

        // Consumes `OWED_GRAPHICS` before RTV draw without setting `DRAWN`.
        let (s_after_rtv2, b_owed) = s_after_cs.before(rtv_draw);
        assert_eq!(b_owed, scope(false, GRAPHICS));
        assert!(!s_after_rtv2.uav_drawn_since_wait());

        let (held_uav, _) = s_after_rtv2.wait_kind(WaitKind::GraphicsUav);
        let (s_after_uav, b_uav) = held_uav.before(cs_dispatch);
        assert_eq!(b_uav, scope(false, COMPUTE));

        let (held_all, _) = s_after_uav.wait_scoped(true);
        let (s_after_all, b_all) = held_all.before(cs_dispatch);
        assert_eq!(b_all, scope(true, COMPUTE));
        assert!(!s_after_all.drawn_since_wait());
    }

    #[test]
    fn scopes_become_the_sync_and_access_bits_they_name() {
        let g = global(Scope { drawn: false, after: COMPUTE });
        assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        let g_fetch = global(Scope { drawn: false, after: FETCH });
        assert_eq!(g_fetch.SyncAfter, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(g_fetch.AccessAfter, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        let g_dispatch_fetch = global(Scope { drawn: false, after: COMPUTE | FETCH });
        assert_eq!(
            g_dispatch_fetch.SyncAfter,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
        );
        assert_ne!(
            g_dispatch_fetch.AccessAfter & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            D3D12_BARRIER_ACCESS_COMMON
        );
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step {
        Dispatch(bool, bool),
        Draw(bool),
        Other,
        Wait,
        Full(bool),
    }

    const C: u8 = COMPUTE;
    const G: u8 = GRAPHICS;
    const F: u8 = FETCH;

    #[test]
    fn narrowed_waits_order_what_the_full_ones_did() {
        const STEPS: [Step; 10] = [
            Step::Dispatch(false, false),
            Step::Dispatch(true, false),
            Step::Dispatch(false, true),
            Step::Dispatch(true, true),
            Step::Draw(false),
            Step::Draw(true),
            Step::Other,
            Step::Wait,
            Step::Full(false),
            Step::Full(true),
        ];
        let mut seq = [Step::Wait; 5];
        for len in 1..=seq.len() {
            let total = STEPS.len().pow(len as u32);
            for n in 0..total {
                let mut k = n;
                for slot in seq.iter_mut().take(len) {
                    *slot = STEPS[k % STEPS.len()];
                    k /= STEPS.len();
                }
                for start_drawn in [false, true] {
                    check(&seq[..len], start_drawn);
                }
            }
        }
    }

    fn check(seq: &[Step], start_drawn: bool) {
        let mut s = if start_drawn { State::START } else { State(0) };
        let mut barriers: Vec<(usize, u8, u8)> = Vec::new();
        let record = |barriers: &mut Vec<(usize, u8, u8)>, at: usize, scope: Option<Scope>| {
            if let Some(scope) = scope {
                barriers.push((at, C | if scope.drawn { G } else { 0 }, scope.after));
            }
        };
        let mut work: Vec<(usize, u8, u8)> = Vec::new();
        let mut waits: Vec<(usize, u8)> = Vec::new();
        if start_drawn {
            work.push((0, G, 0));
            work.push((0, C, 0));
            barriers.push((1, C | G, C));
            waits.push((1, C | G | F));
        }
        for (i, &step) in seq.iter().enumerate() {
            let at = i + 2;
            let (use_, stage, stages) = match step {
                Step::Dispatch(wide, fetch) => (Use::Dispatch { wide, fetch }, C, C | if fetch { F } else { 0 }),
                Step::Draw(fetch) => (Use::Draw { fetch, writes_uav: true }, G, G | if fetch { F } else { 0 }),
                Step::Other => (Use::Other, C, C),
                Step::Wait => {
                    s = s.wait().0;
                    waits.push((at, C | G | F));
                    continue;
                }
                Step::Full(fetch) => {
                    s = s.full(fetch).0;
                    let after = C | G | if fetch { F } else { 0 };
                    barriers.push((at, C | G, after));
                    waits.push((at, after));
                    continue;
                }
            };
            let (n, b) = s.before(use_);
            s = n;
            record(&mut barriers, at, b);
            work.push((at, stage, stages));
        }
        let (_, b) = s.before(Use::Other);
        record(&mut barriers, seq.len() + 2, b);
        for &(x, x_stage, _) in &work {
            for &(w, ordered) in waits.iter().filter(|&&(w, _)| w > x) {
                for &(y, _, y_stages) in work.iter().filter(|&&(y, _, _)| y > w) {
                    for stage in [C, G, F].into_iter().filter(|&st| y_stages & ordered & st != 0) {
                        let done = barriers
                            .iter()
                            .any(|&(at, before, after)| at > x && at <= y && before & x_stage != 0 && after & stage != 0);
                        assert!(
                            done,
                            "{seq:?} (start drawn {start_drawn}): work at {x} not ordered before stage {stage} at {y} (wait {w}); barriers {barriers:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn start_clean_emits_zero_barriers_on_waitless_lists() {
        let steps = [
            Use::Draw { fetch: false, writes_uav: false },
            Use::Draw { fetch: true, writes_uav: true },
            Use::Dispatch { wide: false, fetch: false },
            Use::Dispatch { wide: false, fetch: true },
            Use::Other,
        ];
        let (end, got) = run(State::START_CLEAN, &steps);
        assert!(got.iter().all(Option::is_none), "waitless list emitted barriers: {got:?}");
        assert!(!end.has_unfinished_wait());
        let (closed, close_b) = end.on_close();
        assert_eq!(close_b, None);
        assert!(!closed.has_unfinished_wait());
    }

    #[test]
    fn on_close_flushes_exact_pending_and_owed_stages() {
        // Pending wait after draw -> on_close flushes COMPUTE | GRAPHICS | FETCH with drawn=true.
        let (s, _) = State::START_CLEAN.wait();
        let (closed, b) = s.on_close();
        assert_eq!(b, scope(true, ALL | FETCH));
        assert!(!closed.has_unfinished_wait());
        assert!(!closed.drawn_since_wait());

        // Compute-only wait, then dispatch -> leaves OWED_GRAPHICS | OWED_FETCH (drawn=false).
        let (s, _) = State(0).wait_kind(WaitKind::ComputeOnly);
        let (s, b1) = s.before(Use::Dispatch { wide: false, fetch: false });
        assert_eq!(b1, scope(false, COMPUTE));
        let (closed, b2) = s.on_close();
        assert_eq!(b2, scope(false, GRAPHICS | FETCH));
        assert!(!closed.has_unfinished_wait());

        // Compute wait -> indirect dispatch -> leaves OWED_GRAPHICS only.
        let (s, _) = State(0).wait_kind(WaitKind::ComputeOnly);
        let (s, b1) = s.before(Use::Dispatch { wide: false, fetch: true });
        assert_eq!(b1, scope(false, COMPUTE | FETCH));
        let (closed, b2) = s.on_close();
        assert_eq!(b2, scope(false, GRAPHICS));
        assert!(!closed.has_unfinished_wait());

        // Legacy full(false) leaves OWED_FETCH only; on_close flushes FETCH.
        let (s, _) = State::START_CLEAN.full(false);
        let (closed, b) = s.on_close();
        assert_eq!(b, scope(true, FETCH));
        assert!(!closed.has_unfinished_wait());
        assert!(!closed.drawn_since_wait());
    }

    #[test]
    fn start_clean_and_on_close_order_all_two_list_sequences() {
        // Exhaustively verify every 2-list sequence `[L1 steps] -> on_close -> [L2 steps] -> on_close`
        // where both L1 and L2 start from `START_CLEAN` (modeling two sequential command lists on
        // the same D3D12 queue). Also verify `inherit_narrow` (cut-list handoff) between L1 and L2.
        const MINI_STEPS: [Step; 7] = [
            Step::Dispatch(false, false),
            Step::Dispatch(false, true),
            Step::Draw(false),
            Step::Draw(true),
            Step::Other,
            Step::Wait,
            Step::Full(false),
        ];
        let mut seq = [Step::Wait; 4];
        let total = MINI_STEPS.len().pow(seq.len() as u32);
        for n in 0..total {
            let mut k = n;
            for slot in &mut seq {
                *slot = MINI_STEPS[k % MINI_STEPS.len()];
                k /= MINI_STEPS.len();
            }
            for split in 1..seq.len() {
                for inherit in [false, true] {
                    check_two_lists(&seq[..split], &seq[split..], inherit);
                }
            }
        }
    }

    fn check_two_lists(l1: &[Step], l2: &[Step], inherit: bool) {
        let mut barriers: Vec<(usize, u8, u8)> = Vec::new();
        let record = |barriers: &mut Vec<(usize, u8, u8)>, at: usize, scope: Option<Scope>| {
            if let Some(scope) = scope {
                barriers.push((at, C | if scope.drawn { G } else { 0 }, scope.after));
            }
        };
        let mut work: Vec<(usize, u8, u8)> = Vec::new();
        let mut waits: Vec<(usize, u8)> = Vec::new();
        // Prior work before L1 started (un-waited draw & compute on an earlier list).
        work.push((0, G, 0));
        work.push((0, C, 0));

        let mut at = 1usize;
        let mut s = State::START_CLEAN;
        for (list_idx, steps) in [l1, l2].into_iter().enumerate() {
            if list_idx == 1 {
                s = if inherit { s } else { State::START_CLEAN };
            }
            for &step in steps {
                let (use_, stage, stages) = match step {
                    Step::Dispatch(wide, fetch) => (Use::Dispatch { wide, fetch }, C, C | if fetch { F } else { 0 }),
                    Step::Draw(fetch) => (Use::Draw { fetch, writes_uav: true }, G, G | if fetch { F } else { 0 }),
                    Step::Other => (Use::Other, C, C),
                    Step::Wait => {
                        s = s.wait().0;
                        waits.push((at, C | G | F));
                        at += 1;
                        continue;
                    }
                    Step::Full(fetch) => {
                        s = s.full(fetch).0;
                        let after = C | G | if fetch { F } else { 0 };
                        barriers.push((at, C | G, after));
                        waits.push((at, after));
                        at += 1;
                        continue;
                    }
                };
                let (n, b) = s.before(use_);
                s = n;
                record(&mut barriers, at, b);
                work.push((at, stage, stages));
                at += 1;
            }
            let (closed, close_b) = s.on_close();
            s = closed;
            assert!(!s.has_unfinished_wait());
            record(&mut barriers, at, close_b);
            at += 1;
        }
        // Final consumer after L2 closes (modeling a subsequent list L3).
        work.push((at, G, C | G | F));

        for &(x, x_stage, _) in &work {
            for &(w, ordered) in waits.iter().filter(|&&(w, _)| w > x) {
                for &(y, _, y_stages) in work.iter().filter(|&&(y, _, _)| y > w) {
                    for stage in [C, G, F].into_iter().filter(|&st| y_stages & ordered & st != 0) {
                        let done = barriers
                            .iter()
                            .any(|&(bat, before, after)| bat > x && bat <= y && before & x_stage != 0 && after & stage != 0);
                        assert!(
                            done,
                            "L1={l1:?} L2={l2:?} (inherit={inherit}): work at {x} not ordered before stage {stage} at {y} (wait {w}); barriers {barriers:?}"
                        );
                    }
                }
            }
        }
    }
}
