//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept above 85 % VRAM use.
const SPARE: usize = 2;
/// Empty texture blocks kept by default while the card has room ([`room`]):
/// 256 MiB (`VICTORY_SPARE_BLOCKS`, clamped up to [`SPARE_MAX`]).
const DEFAULT_SPARE_KEPT: usize = 4;
/// Upper bound on empty texture blocks kept (`VICTORY_SPARE_BLOCKS`): 4 GiB.
const SPARE_MAX: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Drops evicted pool backing blocks on the background reaper outside the pool mutex.
fn dispose_evicted<B: 'static>(evicted: Vec<B>) {
    for memory in evicted {
        crate::reaper::dispose(memory);
    }
}

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`spare_kept`] below 85 % ([`crate::host::keep_freed`]), `0` when host
/// headroom is tight ([`crate::residency::host_room_low`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::texture_pressured();
    let critical = crate::residency::critical_commit();
    let limit = if critical {
        0
    } else if crate::residency::limited_host_ram() {
        spares(memory, crate::host::keep_freed() && !pressure).min(2)
    } else {
        spares(memory, crate::host::keep_freed() && !pressure)
    };
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    let texture_limit = if park_on() && CARD_OVER.load(Ordering::Relaxed) { 0 } else { limit };
    let evicted_textures = match TEXTURES.try_lock() {
        Ok(mut pool) => pool.reclaim(tick, texture_limit, true),
        Err(_) => Vec::new(),
    };
    dispose_evicted(evicted_textures);
    let evicted_parked = match PARKED.try_lock() {
        Ok(mut pool) => pool.reclaim(tick, if critical || pressure { 0 } else { PARK_SPARE }, true),
        Err(_) => Vec::new(),
    };
    dispose_evicted(evicted_parked);
    let evicted_staging = match STAGING.try_lock() {
        Ok(mut pool) => {
            let staging_limit = if critical {
                0
            } else if pressure {
                1
            } else if crate::residency::limited_host_ram() {
                2
            } else {
                STAGING_KEPT.min(limit)
            };
            pool.reclaim(tick, staging_limit, true)
        }
        Err(_) => Vec::new(),
    };
    dispose_evicted(evicted_staging);
    let buffers_limit = if critical {
        0
    } else if pressure {
        1
    } else if crate::residency::limited_host_ram() {
        2
    } else {
        BUFFERS_KEPT
    };
    for buffers in [&UPLOADS, &SHARED] {
        let evicted = match buffers.try_lock() {
            Ok(mut pool) => pool.reclaim(tick, buffers_limit, true),
            Err(_) => Vec::new(),
        };
        dispose_evicted(evicted);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    spares_with(memory, keep, spare_kept())
}

fn spares_with(memory: Option<[u64; 4]>, keep: bool, kept: usize) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => kept,
        _ => SPARE.min(kept),
    }
}

/// [`DEFAULT_SPARE_KEPT`] (4 = 256 MiB), or `VICTORY_SPARE_BLOCKS` (0..=[`SPARE_MAX`]):
/// the empty blocks of textures kept while the card has room. They are the
/// card's memory, which the system also counts against the PC's commit.
fn spare_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        std::env::var("VICTORY_SPARE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(DEFAULT_SPARE_KEPT, |n| n.min(SPARE_MAX))
    })
}

/// How many empty blocks of textures are kept now, for the log.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spares_now() -> usize {
    SPARES.load(Ordering::Relaxed)
}

/// Empty blocks let go to Windows, and their bytes, since the start (both
/// pools: a texture block and a staging block are the PC's memory alike).
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn let_go() -> [u64; 2] {
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed)]
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Whether small textures may lie at multiples of 4 KiB in their block
/// (`VICTORY_POOL_SMALL=0`: off, at 64 KiB as every other texture; default ON
/// on 12 GB+ GPUs where 4 KiB suballocation saves ~300 MB VRAM and ~660 MB
/// shared memory).
fn small_placement() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges {
    by_start: BTreeMap<u64, u64>,
    free_bytes: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges {
            by_start: BTreeMap::from([(0, size)]),
            free_bytes: size,
        }
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.by_start.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.by_start.remove(&start);
        if at > start {
            self.by_start.insert(start, at - start);
        }
        if at + len < start + size {
            self.by_start.insert(at + len, start + size - at - len);
        }
        self.free_bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        self.free_bytes += len;
        if let Some((&before, &size)) = self.by_start.range(..start).next_back()
            && before + size == start
        {
            self.by_start.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.by_start.remove(&(start + len)) {
            len += size;
        }
        self.by_start.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.free_bytes == size
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// Whether pieces up to [`BLOCK`] are placed even when `ripe.ahead == 0`.
    allow_whole: bool,
    retry_growth_at: u64,
    /// Blocks being made ahead by a thread outside the lock ([`take_from`]),
    /// counted as empty ones so that no two threads make the same one.
    making_ahead: usize,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            allow_whole: false,
            retry_growth_at: 0,
            making_ahead: 0,
        }
    }

    const fn new_parked(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            allow_whole: true,
            retry_growth_at: 0,
            making_ahead: 0,
        }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    /// (`make` runs with the pool borrowed; the pools of the process are
    /// taken from with [`take_from`], which makes blocks with their lock let go.)
    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    #[cfg(test)]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        let (cut, _evicted) = self.cut(len, align, now, ripe);
        let (i, start) = match cut? {
            Some(found) => found,
            None => {
                if !self.may_grow(now) {
                    return None;
                }
                let Some(memory) = make() else {
                    self.failed_growth(now);
                    return None;
                };
                self.add_and_cut(memory, ripe.started, len, align)?
            }
        };
        if self.short_ahead(now, ripe) {
            match make() {
                Some(memory) => {
                    self.add(memory, ripe.started);
                }
                None => self.failed_growth(now),
            }
        }
        self.taken(i, start, len, ripe)
    }

    /// Where a piece of `len` bytes was cut from an existing block (`None` if
    /// never pooled, `Some(None)` if no block has room), plus any empty blocks
    /// evicted while reclaiming rested pieces so callers drop them unlocked.
    fn cut(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> (Option<Option<(usize, u64)>>, Vec<B>) {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 || self.allow_whole { BLOCK } else { BLOCK / 2 } {
            return (None, Vec::new());
        }
        let evicted = self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
        let mut found = None;
        let mut empty = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let Some(block) = block.as_mut().filter(|b| ripe.is(b)) else {
                continue;
            };
            // Filling a partially used block first keeps whole 64 MiB blocks free to trim.
            if block.free.whole(BLOCK) {
                empty.get_or_insert(i);
            } else if let Some(start) = block.free.take(len, align) {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none()
            && let Some(i) = empty
        {
            found = self.blocks[i]
                .as_mut()
                .and_then(|b| b.free.take(len, align))
                .map(|start| (i, start));
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        (Some(found), evicted)
    }

    /// Whether a block may be made now: a failed 64 MiB block must not
    /// trigger another driver call for each small texture. Existing free
    /// ranges remain usable during backoff.
    fn may_grow(&self, now: u64) -> bool {
        now >= self.retry_growth_at
    }

    fn failed_growth(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(500);
    }

    /// Adds a block just made and cuts the piece from it.
    fn add_and_cut(&mut self, memory: B, made: u64, len: u64, align: u64) -> Option<(usize, u64)> {
        let i = self.add(memory, made);
        Some((i, self.blocks[i].as_mut()?.free.take(len, align)?))
    }

    /// Whether a block is to be made ahead: fewer are empty (or being made)
    /// than are wanted.
    fn short_ahead(&self, now: u64, ripe: Ripe) -> bool {
        ripe.ahead > 0
            && self.may_grow(now)
            && self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count() + self.making_ahead < ripe.ahead
    }

    /// The piece cut at `start` of block `i`, its memory, and whether it was
    /// used before.
    fn taken(&mut self, i: usize, start: u64, len: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        let block = self.blocks[i].as_mut()?;
        if ripe.ahead > 0 && !ripe.is(block) {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(BLOCK), used_to: 0, made, since: crate::host::now_ms() });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARES`].
    #[cfg(test)]
    fn rested(&mut self, now: u64) {
        let _ = self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    #[must_use]
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) -> Vec<B> {
        let mut evicted = Vec::new();
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(BLOCK);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    spare += 1;
                    if spare > most
                        && let Some(gone) = block.take()
                    {
                        evicted.push(gone.memory);
                        LET_GO[0].fetch_add(1, Ordering::Relaxed);
                        LET_GO[1].fetch_add(BLOCK, Ordering::Relaxed);
                    }
                }
            }
        }
        evicted
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

/// Empty parked blocks kept in the PC's L0 memory.
const PARK_SPARE: usize = 1;
/// Blocks of parked textures made ahead at most ([`Ripe`]).
const PARK_AHEAD: usize = 1;

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_MAX));
static PARKED: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_parked(PARK_SPARE));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));
static UPLOADS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(BUFFERS_KEPT));
static SHARED: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(BUFFERS_KEPT));

// Parked textures (`VICTORY_TEX_PARK=1`; default ON unless `"0"`, ported from
// `trustno1-coder/darner`, GPL-3.0-or-later).

/// Whether host copies of title textures the card has no room for are made
/// whole in the PC's L0 memory ("parked") instead of stalling or allocating
/// committed resources on the card, and whether texture blocks on the card
/// grow only while the card has room.
pub(crate) fn park_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_TEX_PARK").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "texture park: a texture the card has no room for is made whole in the PC's memory; \
                 texture blocks on the card are made only while the card has room and is under {} MB (VICTORY_TEX_PARK=0: off)",
                park_card_target() >> 20
            );
        }
        on
    })
}

/// The card's budget as the last texture pass had it; 0 before the first pass.
static CARD_BUDGET: AtomicU64 = AtomicU64::new(0);
static PARK_SEEDED: AtomicBool = AtomicBool::new(false);
static CARD_ROOM: AtomicBool = AtomicBool::new(true);
static CARD_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static CARD_OVER: AtomicBool = AtomicBool::new(false);

/// Counters of [`park_on`], since the start.
#[allow(dead_code)]
pub(crate) static PARK: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const PARK_MADE: usize = 0;
pub(crate) const PARK_MADE_BYTES: usize = 1;
pub(crate) const PARK_GONE: usize = 2;
pub(crate) const PARK_GONE_BYTES: usize = 3;
pub(crate) const PARK_CARD_REFUSED: usize = 4;
pub(crate) const PARK_BLOCKS_MADE: usize = 5;
pub(crate) const PARK_HOLE_USED: usize = 6;
pub(crate) const PARK_HOLE_SHUT: usize = 7;

#[allow(dead_code)]
pub(crate) fn park_target_of(budget: u64, limit_mb: Option<u64>, given_mb: Option<u64>) -> u64 {
    park_target_with(budget, limit_mb, given_mb, 90)
}

#[allow(dead_code)]
pub(crate) fn park_target_with(
    budget: u64,
    limit_mb: Option<u64>,
    given_mb: Option<u64>,
    percent: u64,
) -> u64 {
    if let Some(mb) = given_mb {
        return mb.max(1024) << 20;
    }
    let percent = percent.clamp(50, 90);
    let of_limit = limit_mb.map(|mb| (mb * percent / 100) << 20);
    let of_budget = (budget != 0).then(|| budget / 100 * percent);
    match (of_budget, of_limit) {
        (Some(b), Some(l)) => b.min(l),
        (Some(b), None) => b,
        (None, Some(l)) => l.min(9600 << 20),
        (None, None) => 9600 << 20,
    }
    .max(1024 << 20)
}

fn fg_env_requested() -> bool {
    std::env::var("VICTORY_FRAMEGEN")
        .is_ok_and(|v| matches!(v.trim(), "1" | "2" | "3" | "4" | "5" | "6"))
        || std::env::var("VICTORY_FSR_FRAMEGEN")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

pub(crate) fn park_card_target() -> u64 {
    static SET: std::sync::OnceLock<(Option<u64>, Option<u64>, Option<u64>, bool)> =
        std::sync::OnceLock::new();
    let &(limit, given, env_percent, fg_env) = SET.get_or_init(|| {
        let mb = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|mb| *mb > 0)
        };
        let env_percent = mb("VICTORY_TEX_PARK_PERCENT").or_else(|| mb("VICTORY_TEXTURE_ROOM_PERCENT"));
        (
            mb("VICTORY_VRAM_BUDGET_MB"),
            mb("VICTORY_TEX_PARK_CARD_MB"),
            env_percent,
            fg_env_requested(),
        )
    });
    let fg_active = fg_env || crate::framegen::requested() || crate::streamline::framegen_live();
    let percent = env_percent.unwrap_or(if fg_active { 82 } else { 90 });
    park_target_with(CARD_BUDGET.load(Ordering::Relaxed), limit, given, percent)
}

#[allow(dead_code)]
pub(crate) fn park_target_less_kept(target: u64, kept: u64) -> u64 {
    target.saturating_sub(kept).max(1024 << 20)
}

#[allow(dead_code)]
pub(crate) fn card_may_grow(room: bool, memory: Option<[u64; 4]>, target: u64) -> bool {
    room && memory.is_none_or(|[_, used, ..]| used.saturating_add(BLOCK) <= target)
}

#[allow(dead_code)]
pub(crate) fn card_headroom(room: bool, memory: Option<[u64; 4]>, target: u64) -> u64 {
    match memory {
        _ if !room => 0,
        None => u64::MAX,
        Some([_, used, ..]) => target.saturating_sub(used),
    }
}

fn take_headroom(headroom: &AtomicU64) -> bool {
    headroom
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| match left {
            u64::MAX => Some(u64::MAX),
            left if left >= BLOCK => Some(left - BLOCK),
            _ => None,
        })
        .is_ok()
}

#[allow(dead_code)]
pub(crate) fn card_over(memory: Option<[u64; 4]>, target: u64) -> bool {
    memory.is_some_and(|[_, used, ..]| used > target)
}

fn park_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_PARK_HOLES").map_or(true, |v| v.trim() != "0"))
}

fn card_block_allowed() -> bool {
    if !park_on() {
        return crate::resource::room_lately();
    }
    if !PARK_SEEDED.load(Ordering::Relaxed) {
        return crate::resource::room_lately();
    }
    CARD_ROOM.load(Ordering::Relaxed) && take_headroom(&CARD_HEADROOM)
}

fn card_hole_allowed() -> bool {
    !park_on() || park_holes() || !CARD_OVER.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub(crate) fn parked_now() -> [u64; 2] {
    let n = |i: usize| PARK[i].load(Ordering::Relaxed);
    [
        n(PARK_MADE).saturating_sub(n(PARK_GONE)),
        n(PARK_MADE_BYTES).saturating_sub(n(PARK_GONE_BYTES)),
    ]
}

#[allow(dead_code)]
pub(crate) fn park_blocks() -> [u64; 4] {
    let figures = |pool: &'static Mutex<Pool<ID3D12Heap>>| {
        let p = lock(pool);
        let mut blocks = 0u64;
        let mut free = 0u64;
        for b in p.blocks.iter().flatten() {
            blocks += 1;
            free += b.free.free_bytes;
        }
        [blocks, free]
    };
    let [pb, pf] = figures(&PARKED);
    let [cb, cf] = figures(&TEXTURES);
    [pb, pf, cb, cf]
}

/// The texture pass's word on card blocks ([`card_may_grow`]).
#[allow(dead_code)]
pub(crate) fn park_card_room(room: bool, memory: Option<[u64; 4]>) {
    if let Some([budget, ..]) = memory {
        CARD_BUDGET.store(budget, Ordering::Relaxed);
    }
    let raw_target = park_card_target();
    let target = park_target_less_kept(raw_target, crate::shadow::card_room_kept());
    PARK_SEEDED.store(true, Ordering::Relaxed);
    CARD_ROOM.store(card_may_grow(room, memory, target), Ordering::Relaxed);
    CARD_HEADROOM.store(card_headroom(room, memory, target), Ordering::Relaxed);
    CARD_OVER.store(card_over(memory, target), Ordering::Relaxed);

    static LAST_REPORT_FRAME: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let prev = LAST_REPORT_FRAME.load(Ordering::Relaxed);
    if frame >= prev.saturating_add(600)
        && PARK[PARK_MADE].load(Ordering::Relaxed) > 0
        && LAST_REPORT_FRAME
            .compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let [parked, parked_bytes] = parked_now();
        let [pb, pf, cb, cf] = park_blocks();
        let (budget, used) = memory.map_or((0, 0), |[b, u, ..]| (b, u));
        tracing::info!(
            frame,
            card_used_mb = used >> 20,
            card_budget_mb = budget >> 20,
            target_mb = target >> 20,
            card_blocks = cb,
            card_free_mb = cf >> 20,
            parked_textures = parked,
            parked_mb = parked_bytes >> 20,
            parked_blocks = pb,
            parked_free_mb = pf >> 20,
            hole_used = PARK[PARK_HOLE_USED].load(Ordering::Relaxed),
            card_refused = PARK[PARK_CARD_REFUSED].load(Ordering::Relaxed),
            admitted = crate::resource::PARK_ADMITS[0].load(Ordering::Relaxed),
            "texture park status (VICTORY_TEX_PARK=1)"
        );
    }
}

fn park_ripe() -> Ripe {
    let r = Ripe::now();
    Ripe {
        ahead: r.ahead.min(PARK_AHEAD),
        ..r
    }
}

fn card_block(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, "no block of texture memory");
    }
    if let Some(h) = &heap
        && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
    {
        tracing::warn!(error = %e, "a block of texture memory is not resident");
        return None;
    }
    heap
}

fn parked_properties(page_property: D3D12_CPU_PAGE_PROPERTY) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: page_property,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

fn parked_heap(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident();
    let mut heap: Option<ID3D12Heap> = None;
    let mut last_err = None;
    for prop in [
        D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
        D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
    ] {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: parked_properties(prop),
            Alignment: 0,
            Flags: flags,
        };
        // SAFETY: plain creation.
        match unsafe { device.CreateHeap(&desc, &mut heap) } {
            Ok(()) if heap.is_some() => {
                last_err = None;
                break;
            }
            Err(e) => last_err = Some(e),
            _ => {}
        }
    }
    if let Some(e) = &last_err {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, "no block of the PC's memory for parked textures");
    }
    if heap.is_some() {
        PARK[PARK_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(h) = &heap
        && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
    {
        tracing::warn!(error = %e, "a block of parked textures is not resident");
        return None;
    }
    heap
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Pool::take_ripe`] of a pool behind a lock, with blocks made while the
/// lock is let go and any evicted blocks disposed via [`crate::reaper`].
/// Making a 64 MiB heap or upload buffer, making it resident, and waiting
/// until mapped can exceed a second near the card's budget; under the lock
/// every thread taking or returning a piece waited behind it.
///
/// `allow_grow` is checked outside the lock before creating any new block
/// (needed or ahead), so over-budget callers still suballocate existing free
/// ranges without calling `CreateHeap(64 MiB)`.
fn take_from<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    len: u64,
    align: u64,
    allow_grow: impl Fn() -> bool,
    ripe: impl Fn() -> Ripe,
    mut make: impl FnMut() -> Option<B>,
) -> Option<(Piece, B, bool)> {
    let first = ripe();
    let mut p = lock(pool);
    let (cut, mut evicted) = p.cut(len, align, now(), first);
    let Some(found) = cut else {
        drop(p);
        dispose_evicted(evicted);
        return None;
    };
    let (i, start) = match found {
        Some(found) => found,
        None => {
            if !p.may_grow(now()) {
                drop(p);
                dispose_evicted(evicted);
                return None;
            }
            drop(p);
            dispose_evicted(std::mem::take(&mut evicted));
            if !allow_grow() {
                return None;
            }
            let made = make();
            let mark = ripe().started;
            p = lock(pool);
            let Some(memory) = made else {
                p.failed_growth(now());
                return None;
            };
            p.add_and_cut(memory, mark, len, align)?
        }
    };
    let want_ahead = p.short_ahead(now(), first);
    let taken = p.taken(i, start, len, first);
    drop(p);
    dispose_evicted(evicted);
    if want_ahead && allow_grow() {
        let reserve_ahead = {
            let mut p = lock(pool);
            if p.short_ahead(now(), first) {
                p.making_ahead += 1;
                true
            } else {
                false
            }
        };
        if reserve_ahead {
            /// Counts the block as made (or not) even if `make` unwinds.
            struct Making<B: Clone + 'static>(&'static Mutex<Pool<B>>);
            impl<B: Clone + 'static> Drop for Making<B> {
                fn drop(&mut self) {
                    let mut p = lock(self.0);
                    p.making_ahead = p.making_ahead.saturating_sub(1);
                }
            }
            let making = Making(pool);
            let made = make();
            let mark = ripe().started;
            let mut p = lock(pool);
            // Counted off under the same lock the block is added under.
            std::mem::forget(making);
            p.making_ahead = p.making_ahead.saturating_sub(1);
            match made {
                Some(memory) => {
                    p.add(memory, mark);
                }
                None => p.failed_growth(now()),
            }
        }
    }
    taken
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// The widest free range of the texture blocks now: a texture no wider is
/// placed without a new block. Unlike [`texture_room`], pieces that rest are
/// not in it, nor is free space split into ranges too small to use.
#[allow(dead_code)]
pub(crate) fn texture_widest_free() -> u64 {
    lock(&TEXTURES)
        .blocks
        .iter()
        .flatten()
        .flat_map(|b| b.free.by_start.values())
        .copied()
        .max()
        .unwrap_or(0)
}

/// Whether an existing texture block currently has a contiguous free range of
/// at least `bytes`, so placing `bytes` will not allocate a new 64 MiB heap.
#[allow(dead_code)]
pub(crate) fn fits_existing_free_range(bytes: u64) -> bool {
    bytes > 0 && bytes <= BLOCK && bytes <= texture_widest_free()
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = take_from(
        &STAGING,
        bytes,
        512,
        || true,
        || Ripe::ALL,
        || {
            // Only gate speculative bindless prefetch on staging-pool growth
            // headroom; table-bound textures and decoration bakes are sampled
            // immediately and would otherwise read uninitialized/reused VRAM.
            let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
            if speculative && !crate::residency::allow_staging_growth(false) {
                return None;
            }
            let (buffer, data) = host.upload_buffer_own(BLOCK)?;
            crate::host::name(&buffer, || "staging of textures (a block)".into());
            Some(Upload(buffer, data))
        },
    )?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture or buffer holds and releases when it goes:
/// its piece is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    to: &'static Mutex<Pool<ID3D12Heap>>,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if std::ptr::eq(gone.to, &TEXTURES) {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            } else if std::ptr::eq(gone.to, &PARKED) {
                PARK[PARK_GONE].fetch_add(1, Ordering::Relaxed);
                PARK[PARK_GONE_BYTES].fetch_add(gone.piece.len, Ordering::Relaxed);
            }
            lock(gone.to).give(gone.piece, now());
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    while recent.front().is_some_and(|r| r.1 + 1000 < now) {
        recent.pop_front();
    }
    recent.push_back((texture.as_raw() as usize, now));
}

/// The private data a resource cut from a block holds ([`Reclaim`]).
const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `resource` is a placed resource cut from one of our 64 MiB blocks
/// (`CreatePlacedResource` with [`Reclaim`] private data; `false` for committed
/// resources, on which `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` is invalid and
/// poisons command-list `Close()` with `E_INVALIDARG` `0x80070057`).
pub(crate) fn in_block(resource: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: asks only the size of the private data, if there is any.
    unsafe { resource.GetPrivateData(&KEY, &mut size, None) }.is_ok() && size > 0
}

/// Makes `texture` give `piece` back to [`TEXTURES`] when the last reference to it goes.
#[cfg(test)]
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    give_back_to(texture, piece, &TEXTURES);
}

/// Makes `resource` give `piece` back to `to` when the last reference to it goes.
fn give_back_to(resource: &ID3D12Resource, piece: Piece, to: &'static Mutex<Pool<ID3D12Heap>>) {
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        to,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the resource takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a resource that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it and
    // [`small_placement`] says so (the top mip is 64 KiB at most): 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let (len, align) = (info.SizeInBytes, info.Alignment.max(1));
    let on_card = if !card_hole_allowed() {
        PARK[PARK_HOLE_SHUT].fetch_add(1, Ordering::Relaxed);
        None
    } else {
        take_from(
            &TEXTURES,
            len,
            align,
            || {
                let ok = card_block_allowed();
                if !ok && park_on() {
                    PARK[PARK_CARD_REFUSED].fetch_add(1, Ordering::Relaxed);
                }
                ok
            },
            Ripe::now,
            || card_block(device),
        )
    };
    let parked = on_card.is_none() && park_on();
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (pool, (piece, heap, again)) = match on_card {
        Some(taken) => {
            if park_on() && PARK_SEEDED.load(Ordering::Relaxed) && !CARD_ROOM.load(Ordering::Relaxed) {
                PARK[PARK_HOLE_USED].fetch_add(1, Ordering::Relaxed);
            }
            (&TEXTURES, taken)
        }
        None if parked => (
            &PARKED,
            take_from(
                &PARKED,
                len,
                align,
                || !crate::residency::critical_commit(),
                park_ripe,
                || parked_heap(device),
            )?,
        ),
        None => return None,
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            if parked {
                PARK[PARK_MADE].fetch_add(1, Ordering::Relaxed);
                PARK[PARK_MADE_BYTES].fetch_add(piece.len, Ordering::Relaxed);
            } else {
                HELD.fetch_add(piece.len, Ordering::Relaxed);
            }
            give_back_to(&made, piece, pool);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || {
                    if parked {
                        "a parked texture in a block".into()
                    } else {
                        "a texture in a block".into()
                    }
                });
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(pool).give(piece, now());
            None
        }
    }
}

/// Whether upload buffers and shared buffers up to [`BUFFER_MOST`] are cut from
/// 64 MiB blocks (`VICTORY_BUFFER_POOL=0` disables; on by default).
pub(crate) fn buffers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFER_POOL").is_none_or(|v| v != "0"))
}

/// Largest buffer [`cpu_buffer`] cuts from a 64 MiB block.
const BUFFER_MOST: u64 = 4 << 20;

/// Empty blocks of upload/shared buffers kept by [`room`].
const BUFFERS_KEPT: usize = 1;

fn buffer_piece(size: u64) -> Option<u64> {
    (size <= BUFFER_MOST).then(|| {
        size.max(1)
            .next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
    })
}

/// Kind of CPU-mapped buffer placed by [`cpu_buffer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CpuBuffer {
    Upload,
    #[allow(dead_code)]
    Shared,
}

pub(crate) static CUT_BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Places a CPU-mapped upload or shared buffer of `size` bytes inside a pooled
/// 64 MiB `ID3D12Heap` (lock-free across WDDM heap creation via [`take_from`],
/// evicted blocks disposed via `victory-reaper`). Reused pieces are zeroed
/// before return.
pub(crate) fn cpu_buffer(device: &ID3D12Device, kind: CpuBuffer, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !buffers_on() {
        return None;
    }
    const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let len = buffer_piece(size)?;
    let pool = match kind {
        CpuBuffer::Upload => &UPLOADS,
        CpuBuffer::Shared => &SHARED,
    };
    let (piece, heap, again) = take_from(
        pool,
        len,
        ALIGN,
        || true,
        || Ripe::ALL,
        || {
            if kind == CpuBuffer::Upload
                && let Some(heap) = crate::nvapi::create_upload_heap(device, BLOCK)
            {
                let _ = crate::host::mapped(device);
                return Some(heap);
            }
            let properties = match kind {
                CpuBuffer::Upload => D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                },
                CpuBuffer::Shared => D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
            };
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: properties,
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain heap creation.
            if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, ?kind, "no block of buffers");
                return None;
            }
            let heap = heap?;
            let waited = crate::host::resident(device, &heap).and_then(|()| match kind {
                CpuBuffer::Upload => Ok(()),
                CpuBuffer::Shared => crate::host::mapped(device),
            });
            if let Err(e) = waited {
                tracing::warn!(error = %e, ?kind, "a block of buffers is not resident");
                return None;
            }
            Some(heap)
        },
    )?;
    let (flags, state) = match kind {
        CpuBuffer::Upload => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
        CpuBuffer::Shared => (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: exclusive piece inside a live heap.
    let placed = unsafe { device.CreatePlacedResource(&heap, piece.start, &desc, state, None, &mut made) };
    let Some(made) = placed.ok().and(made) else {
        lock(pool).give(piece, now());
        return None;
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: CPU-visible buffer mapping.
    if unsafe { made.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
        lock(pool).give(piece, now());
        return None;
    }
    if again {
        // SAFETY: `size` bytes owned exclusively by this buffer.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, size as usize) };
    }
    give_back_to(&made, piece, pool);
    CUT_BUFFERS[kind as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::book::made(&made, || match kind {
        CpuBuffer::Upload => "an upload buffer in a block".into(),
        CpuBuffer::Shared => "a shared buffer in a block".into(),
    });
    Some((made, data.cast()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_park_leaves_the_room_kept_for_buffer_copies() {
        const GIB: u64 = 1 << 30;
        assert_eq!(park_target_less_kept(10 * GIB, 0), 10 * GIB);
        assert_eq!(park_target_less_kept(10 * GIB, GIB), 9 * GIB);
        assert_eq!(park_target_less_kept(GIB + 5, GIB), GIB);
    }

    #[test]
    fn the_parks_card_target_follows_the_cards_budget() {
        const MB: u64 = 1 << 20;
        assert_eq!(park_target_of(0, None, None), 9600 * MB);
        assert_eq!(park_target_of(14_600 * MB, None, None), 14_600 * MB / 10 * 9);
        assert_eq!(park_target_of(5_000 * MB, None, None), 5_000 * MB / 10 * 9);
        assert_eq!(park_target_of(14_600 * MB, Some(8192), None), (8192 * 9 / 10) * MB);
        assert_eq!(park_target_of(0, Some(8192), None), (8192 * 9 / 10) * MB);
        assert_eq!(park_target_of(14_600 * MB, Some(8192), Some(12_000)), 12_000 * MB);
        assert_eq!(park_target_of(500 * MB, None, None), 1024 * MB);
        assert_eq!(park_target_with(10_800 * MB, None, None, 82), 10_800 * MB / 100 * 82);
        assert_eq!(park_target_with(10_800 * MB, None, None, 100), 10_800 * MB / 100 * 90);
        assert_eq!(park_target_with(10_800 * MB, Some(8192), None, 82), (8192 * 82 / 100) * MB);
    }

    #[test]
    fn card_headroom_caps_blocks_between_passes() {
        let h = AtomicU64::new(card_headroom(true, Some([10 * BLOCK, 8 * BLOCK, 0, 0]), 9 * BLOCK + 1024));
        assert!(take_headroom(&h));
        assert!(!take_headroom(&h));
        assert_eq!(card_headroom(false, Some([10 * BLOCK, 0, 0, 0]), 9 * BLOCK), 0);
        let unlimited = AtomicU64::new(card_headroom(true, None, 9 * BLOCK));
        assert!(take_headroom(&unlimited));
    }

    #[test]
    fn buffers_up_to_four_mib_are_cut_at_multiples_of_64_kib() {
        assert_eq!(buffer_piece(0), Some(64 << 10));
        assert_eq!(buffer_piece(1), Some(64 << 10));
        assert_eq!(buffer_piece(64 << 10), Some(64 << 10));
        assert_eq!(buffer_piece((64 << 10) + 1), Some(128 << 10));
        assert_eq!(buffer_piece(BUFFER_MOST), Some(BUFFER_MOST));
        assert_eq!(buffer_piece(BUFFER_MOST + 1), None);
        assert_eq!(buffer_piece(64 << 20), None);
        let _ = in_block;
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(DEFAULT_SPARE_KEPT, 4);
        assert_eq!(spares_with(Some([100, 84, 0, 0]), true, DEFAULT_SPARE_KEPT), 4);
        assert_eq!(spares_with(Some([100, 85, 0, 0]), true, DEFAULT_SPARE_KEPT), SPARE);
        assert_eq!(spares_with(Some([100, 10, 0, 0]), false, DEFAULT_SPARE_KEPT), SPARE);
        assert_eq!(spares_with(None, true, DEFAULT_SPARE_KEPT), SPARE);
        assert_eq!(spares_with(Some([100, 84, 0, 0]), true, 0), 0);
        assert_eq!(spares_with(Some([100, 84, 0, 0]), false, 1), 1);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        let evicted = pool.reclaim(0, SPARE_MAX, true);
        assert_eq!(evicted.len(), 12 - STAGING_KEPT);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        let evicted = pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(evicted.len(), STAGING_KEPT - SPARE);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        let evicted = pool.reclaim(REST, 0, true);
        assert_eq!(evicted.len(), SPARE);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        let evicted = pool.reclaim(2 * REST, 0, true);
        assert_eq!(evicted.len(), 1);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    /// A block is made with the pool's lock let go (making one waits for
    /// residency, up to a second near the card's budget), it is marked with
    /// the submissions begun after its making, and a block made ahead is
    /// counted off again whether it was made or not.
    #[test]
    fn blocks_are_made_with_the_pool_let_go() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE_MAX));
        let made = std::cell::Cell::new(0u64);
        let make = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Ten more submissions begun for every block made: a mark taken
        // before a making would be ten lower.
        let ripe = || Ripe { started: made.get() * 10, finished: 0, ahead: 2 };
        let (piece, memory, again) = take_from(&POOL, BLOCK / 2, 65536, || true, ripe, make).unwrap();
        assert_eq!((piece.start, memory, again), (0, 1, false));
        assert_eq!(made.get(), 2, "one more made ahead");
        {
            let p = lock(&POOL);
            let marks: Vec<u64> = p.blocks.iter().flatten().map(|b| b.made).collect();
            assert_eq!(marks, [10, 20]);
            assert_eq!(p.making_ahead, 0);
        }
        // Block 2 is empty, so one more is made ahead; then that one fails.
        assert_eq!(take_from(&POOL, BLOCK / 2, 65536, || true, ripe, make).unwrap().1, 1);
        assert_eq!(made.get(), 3);
        let refuse = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            None
        };
        let full = || Ripe { started: 100, finished: 100, ahead: 4 };
        assert!(take_from(&POOL, BLOCK / 2, 65536, || true, full, refuse).is_some(), "cut from a block there is");
        let p = lock(&POOL);
        assert_eq!(p.making_ahead, 0, "a block not made is counted off");
        assert!(!p.may_grow(now()), "and blocks are not asked for again at once");
    }

    #[test]
    fn over_room_line_suballocates_existing_free_range_without_creating_blocks() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE_MAX));
        let made = std::cell::Cell::new(0u64);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Seed one 64 MiB block and take 2 x 24 MiB, leaving 16 MiB free.
        let _ = take_from(&POOL, 24 << 20, 65536, || true, || Ripe::ALL, make).unwrap();
        let _ = take_from(&POOL, 24 << 20, 65536, || true, || Ripe::ALL, make).unwrap();
        assert_eq!(made.get(), 1);
        // Over the room line (`allow_grow` false): a 16 MiB texture fits in the
        // existing free range without creating a block or ahead block; a second
        // 16 MiB texture finds no room and returns `None` without calling `make`
        // or entering failure backoff.
        let ripe_ahead = || Ripe { started: 5, finished: 5, ahead: 4 };
        assert!(take_from(&POOL, 16 << 20, 65536, || false, ripe_ahead, make).is_some());
        assert_eq!(made.get(), 1);
        assert!(take_from(&POOL, 16 << 20, 65536, || false, ripe_ahead, make).is_none());
        assert_eq!(made.get(), 1);
        assert!(lock(&POOL).may_grow(now()));
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_MAX);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// Milliseconds calls took, summed up: mean, median, 99th percentile,
    /// longest.
    fn spread(mut ms: Vec<f64>) -> String {
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
        format!(
            "{} calls: mean {:.3} ms, median {:.3}, 99th {:.3}, longest {:.3}",
            ms.len(),
            ms.iter().sum::<f64>() / ms.len() as f64,
            at(0.5),
            at(0.99),
            ms[ms.len() - 1]
        )
    }

    /// A texture of `side` x `side` RGBA8, one level: 4 x side^2 bytes.
    fn square(side: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: side,
            Height: side as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    /// Bench (`--ignored --nocapture`, with `VICTORY_RIPE_BLOCKS=0`): a
    /// thread places textures of 256 KiB, which blocks with pieces have
    /// room for, while another places textures of 24 MiB, which need a new
    /// block every second one.
    #[test]
    #[ignore]
    fn bench_textures_placed_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let (small, big) = (square(256), square(2560));
        let stop = std::sync::atomic::AtomicBool::new(false);
        // SAFETY: valid descriptions, here and below.
        let mut keep: Vec<ID3D12Resource> =
            (0..4).filter_map(|_| unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) }).collect();
        let mut ms = Vec::new();
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(unsafe { texture(&host.device, &big, D3D12_RESOURCE_STATE_COMMON) });
                    if held.len() > 16 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) });
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "textures of 256 KiB placed while another thread makes blocks: {}",
            spread(ms)
        );
    }

    /// Bench (`--ignored --nocapture`): a thread stages pieces of 64 KiB
    /// while another stages pieces of 8 MiB and keeps them, so that new
    /// staging blocks are made.
    #[test]
    #[ignore]
    fn bench_staging_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut ms = Vec::new();
        let mut keep = Vec::new();
        keep.extend(staging(host, 64 << 10));
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(staging(host, 8 << 20));
                    if held.len() > 64 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(staging(host, 64 << 10));
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "staging of 64 KiB while another thread makes staging blocks: {}",
            spread(ms)
        );
    }

    /// Threads that place textures at once, some of them making new blocks
    /// (outside the pool's lock, [`take_from`]), get every texture,
    /// each in a piece of its own.
    #[test]
    fn threads_that_place_textures_at_once_make_blocks_and_keep_their_pieces_apart() {
        let Some(host) = crate::host::host() else { return };
        // 4 MiB each: 16 to a block, so 8 threads of 24 need new blocks
        // while others place theirs.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let made: Vec<ID3D12Resource> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..24)
                            // SAFETY: a valid description.
                            .filter_map(|_| unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(made.len(), 8 * 24, "every texture was placed");
        assert!(fits_existing_free_range(4 << 20) || texture_widest_free() <= BLOCK);
        // Each texture's piece is its own: no two of a block overlap.
        let pool = lock(&TEXTURES);
        let mut taken: Vec<(usize, u64, u64)> = Vec::new();
        for (i, block) in pool.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            let mut at = 0;
            for (&start, &len) in &block.free.by_start {
                if start > at {
                    taken.push((i, at, start));
                }
                at = start + len;
            }
            if at < BLOCK {
                taken.push((i, at, BLOCK));
            }
        }
        let held: u64 = taken.iter().map(|&(_, a, b)| b - a).sum();
        drop(pool);
        assert!(held >= 8 * 24 * (4 << 20), "the pieces held cover every texture");
        drop(made);
        // SAFETY: plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
    }

    /// Threads that stage at once, some making new staging blocks (outside
    /// the pool's lock), each get pieces of their own that begin as zeros.
    #[test]
    fn threads_that_stage_at_once_get_zeroed_pieces_of_their_own() {
        let Some(host) = crate::host::host() else { return };
        const BYTES: usize = 8 << 20;
        // Bytes looked at: upload memory is write-combined, and the CPU
        // reads it slowly. One in every 4 KiB, and the last.
        let looked = |data: *mut u8| (0..BYTES).step_by(4096).chain([BYTES - 1]).map(move |i| unsafe { *data.add(i) });
        std::thread::scope(|s| {
            for t in 0..8u8 {
                s.spawn(move || {
                    // 8 of 8 MiB a thread: 64 MiB each, so new blocks are made.
                    let pieces: Vec<_> = (0..8).filter_map(|_| staging(host, BYTES as u64)).collect();
                    assert_eq!(pieces.len(), 8);
                    for (_, _, _, data) in &pieces {
                        // SAFETY: the piece's mapping, ours alone.
                        unsafe {
                            assert!(looked(*data).all(|b| b == 0), "a piece is not zeros");
                            std::ptr::write_bytes(*data, t + 1, BYTES);
                        }
                    }
                    for (_, _, _, data) in &pieces {
                        assert!(looked(*data).all(|b| b == t + 1), "another thread wrote this piece");
                    }
                });
            }
        });
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn aliasing_barrier_requires_in_block_placed_texture() {
        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let Some(device) = device else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut committed: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut committed,
                )
                .unwrap();
        }
        let committed = committed.unwrap();
        assert!(!in_block(&committed));

        let check_close = |res: &ID3D12Resource| unsafe {
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        pResourceAfter: std::mem::transmute_copy(res),
                    }),
                },
            };
            list.ResourceBarrier(&[b]);
            list.Close()
        };
        let bad = check_close(&committed);
        assert_eq!(bad.unwrap_err().code().0 as u32, 0x8007_0057);

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 << 20,
            Properties: default_heap,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let mut placed: Option<ID3D12Resource> = None;
        unsafe { device.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed) }.unwrap();
        let placed = placed.unwrap();
        give_back_with(&placed, Piece { block: usize::MAX, start: 0, len: 65536 });
        assert!(in_block(&placed));
        assert!(check_close(&placed).is_ok());
        std::mem::forget(placed);
    }

    #[test]
    fn parked_heap_places_texture_on_host_device() {
        let Some(host) = crate::host::host() else { return };
        for (label, page_prop) in [
            ("NOT_AVAILABLE", D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE),
            ("WRITE_COMBINE", D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE),
            ("WRITE_BACK", D3D12_CPU_PAGE_PROPERTY_WRITE_BACK),
        ] {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: 4 << 20,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: page_prop,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    CreationNodeMask: 0,
                    VisibleNodeMask: 0,
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            let hr = unsafe { host.device.CreateHeap(&desc, &mut heap) };
            println!("L0 CreateHeap({label}): {hr:?}");
            if let (Ok(()), Some(h)) = (hr, heap) {
                let res_hr = crate::host::resident(&host.device, &h).and_then(|()| crate::host::mapped(&host.device));
                println!("  MakeResident({label}): {res_hr:?}");
                let tex_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 256,
                    Height: 256,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let mut tex: Option<ID3D12Resource> = None;
                let tex_hr = unsafe {
                    host.device.CreatePlacedResource(&h, 0, &tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
                };
                println!("  CreatePlacedResource({label}): {tex_hr:?}");
            }
        }
    }
}
