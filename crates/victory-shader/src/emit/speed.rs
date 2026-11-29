//! Translation passes that make the title's programs cheaper on the host,
//! after the vendor-neutral ones of maren-halv/VIctory-Fast (the fork's names
//! are given with each). Each is on by default (`=0` disables it) and joins
//! the shader cache key (`victory-gpu`'s `shader_cache`). A program whose
//! translation fails with one of them on is translated once more with all of
//! them off ([`super::translate`]).
//!
//! - [`NARROW_BARRIER`] (`VICTORY_NARROW_BARRIER`, `compute_barrier_modes`):
//!   a compute `s_barrier` that no UAV write still pending can reach, or that
//!   no UAV access follows, fences only the group's shared memory; one whose
//!   pending writes the group alone needs to see fences UAVs for the group
//!   only.
//! - [`HOIST`] (`VICTORY_SHADER_HOIST`, descriptor hoisting + `licm` +
//!   immutable `SLOT_REMAP` / `SLOT_STRIDES` / `SLOT_TABLE_STRIDES` CSE &
//!   loop hoisting): a descriptor's handle, its `SLOT_REMAP` lookup, and the
//!   word the host keeps for a view (stride, format kind), are made once at
//!   the end of the dominating block that loaded the descriptor instead of
//!   again in each block that uses them; and reads of immutable host root SRV
//!   tables anywhere in a loop, or of a read-only view in the guaranteed entry
//!   of a loop that writes no resource memory, move to the loop's preheader
//!   (`bitcode::opt`).
//! - [`BOUNDED_LOOPS`] (`VICTORY_BOUNDED_LOOPS`, `is_provably_bounded_loop`):
//!   a loop whose iteration count is a constant below the stage's limit gets
//!   no iteration counter.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// [`NARROW_BARRIER`] and the others: bits of [`passes`].
pub const NARROW_BARRIER: u8 = 1;
pub const HOIST: u8 = 2;
pub const BOUNDED_LOOPS: u8 = 4;
pub const ALL: u8 = 7;

/// Each pass's switch, in bit order.
pub const SWITCHES: [(u8, &str); 3] = [
    (NARROW_BARRIER, "VICTORY_NARROW_BARRIER"),
    (HOIST, "VICTORY_SHADER_HOIST"),
    (BOUNDED_LOOPS, "VICTORY_BOUNDED_LOOPS"),
];

/// The passes enabled by the environment (each on unless explicitly `=0`).
pub fn passes() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        SWITCHES
            .iter()
            .filter(|(_, name)| std::env::var_os(name).is_none_or(|v| v != "0"))
            .fold(0, |all, (bit, _)| all | bit)
    })
}

thread_local! {
    /// Passes left out on this thread (the second try of a program that
    /// failed with them).
    static LEFT_OUT: Cell<u8> = const { Cell::new(0) };
    /// A test's choice of passes, for its thread only.
    static FOR_TESTS: Cell<Option<u8>> = const { Cell::new(None) };
    /// Sites each pass changed on this thread since the last [`take_sites`],
    /// by bit order, and second tries without the passes.
    static SITES: Cell<([u32; 3], u32)> = const { Cell::new(([0; 3], 0)) };
}

/// Programs translated once more with the passes left out, since the start.
static FELL_BACK: AtomicU64 = AtomicU64::new(0);

/// Whether `pass` runs for the program this thread translates.
pub(crate) fn on(pass: u8) -> bool {
    let set = FOR_TESTS.with(Cell::get).unwrap_or_else(passes);
    set & !LEFT_OUT.with(Cell::get) & pass != 0
}

/// Whether any pass runs for the program this thread translates.
pub(crate) fn any() -> bool {
    on(ALL)
}

/// `f` with every pass left out (a program's second try).
pub(crate) fn without<T>(f: impl FnOnce() -> T) -> T {
    FELL_BACK.fetch_add(1, Ordering::Relaxed);
    SITES.with(|s| {
        let (sites, tries) = s.get();
        s.set((sites, tries + 1));
    });
    let before = LEFT_OUT.with(|l| l.replace(ALL));
    let out = f();
    LEFT_OUT.with(|l| l.set(before));
    out
}

/// `f` with `passes` as the switches' choice, on this thread (tests, and
/// census tools that compare the passes' translations with today's).
pub fn with<T>(passes: u8, f: impl FnOnce() -> T) -> T {
    let before = FOR_TESTS.with(|t| t.replace(Some(passes)));
    let out = f();
    FOR_TESTS.with(|t| t.set(before));
    out
}

/// One more site `pass` changed.
pub(crate) fn count(pass: u8) {
    let k = pass.trailing_zeros() as usize;
    SITES.with(|s| {
        let (mut v, tries) = s.get();
        v[k] += 1;
        s.set((v, tries));
    });
}

/// Sites each pass changed on this thread since the last call (in the
/// order of [`SWITCHES`]): a diagnostic for census tools. A program emitted
/// in several forms counts each form.
pub fn take_sites() -> [u32; 3] {
    take_sites_and_tries().0
}

/// [`take_sites`], and the programs this thread translated once more
/// without the passes since the last call.
pub fn take_sites_and_tries() -> ([u32; 3], u32) {
    SITES.with(|s| s.replace(([0; 3], 0)))
}

/// Programs translated once more without the passes since the start.
pub fn fell_back() -> u64 {
    FELL_BACK.load(Ordering::Relaxed)
}
