//! Console thread-group packing (`VICTORY_GROUP_PACK`, `VICTORY_PACK_BARRIERS`):
//! runs `k` (2, 4, or 8) console groups of 32 or 64 threads (or paired single-wave
//! Wave64 groups) inside one host group of `size * k` threads, with power-of-two
//! group-shared memory slice wrapping so out-of-bounds LDS stays within each slice.

use super::*;

/// `VICTORY_GROUP_PACK=<K>`: the most console groups a host group runs (2, 4 or 8;
/// 0, 1 or unset: one to a group, as the console does). Part of the translation
/// (shader cache key), and the host divides its dispatches by it
/// ([`crate::emit::shader::pack_grid`]).
pub fn group_pack() -> u32 {
    #[cfg(test)]
    if let Some(k) = TEST_GROUP_PACK.get() {
        return k;
    }
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| parse_group_pack(std::env::var("VICTORY_GROUP_PACK").ok().as_deref()))
}

/// [`group_pack`]'s value: the largest of 8, 4 and 2 not above the number given, else 0.
pub(in crate::emit) fn parse_group_pack(value: Option<&str>) -> u32 {
    let n: u32 = value.and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    [8, 4, 2].into_iter().find(|&k| n >= k).unwrap_or(0)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`group_pack`], for its thread only.
    pub(in crate::emit) static TEST_GROUP_PACK: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    /// A test's choice for [`pack_barriers`], for its thread only.
    pub(in crate::emit) static TEST_PACK_BARRIERS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Why the last lowering on this thread did not pack its program (see [`take_pack_why`]).
    static PACK_WHY: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Why the last program lowered on this thread was not packed (`VICTORY_GROUP_PACK` set), which
/// it forgets; `None` when it was, or the switch is off.
pub fn take_pack_why() -> Option<&'static str> {
    PACK_WHY.take()
}

/// `VICTORY_PACK_BARRIERS=1`: [`group_pack`] packs programs with group barriers too (the
/// title's `s_barrier`, and the paired form's meetings around LDS). Off by default unless `=1`:
/// D3D12 leaves a barrier some threads of the group never reach undefined; NVIDIA releases it
/// once exited threads have left, whereas other hosts may hang. Part of the translation.
pub fn pack_barriers() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PACK_BARRIERS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PACK_BARRIERS").is_ok_and(|v| v.trim() == "1"))
}

/// The dwords of group-shared memory a packed console group's slice takes: its own, rounded up
/// to a power of two, so that an address past them can be wrapped inside the slice rather than
/// reaching a packed neighbour's slice.
pub(super) fn pack_slice(dwords: u32) -> u32 {
    if dwords == 0 {
        0
    } else {
        dwords.next_power_of_two()
    }
}

/// The console groups of a program run in the host groups of `Pack::k` of them (see
/// [`group_pack`]); the host thread `t` of a group is the console thread `t % size` of the group
/// slot `t / size`, and the group's number is the host group's, times `k`, plus the slot.
pub(super) struct Pack {
    pub(super) k: u32,
    /// Host threads of one console group: 32 or 64, the console group's own; in the paired
    /// form, 32 for a group of one console wave of 64 (each host thread two console lanes).
    pub(super) size: u32,
    /// The console group's shape (its sides powers of two).
    pub(super) console: [u32; 3],
    /// Dwords of group-shared memory of one console group's slice ([`pack_slice`]: its own,
    /// rounded up to a power of two): slot `s` has the dwords from `s` times this.
    pub(super) lds: u32,
    /// The host thread's flat id in the group, once asked for.
    pub(super) flat: Option<V>,
    /// The thread's component ids in its console group.
    pub(super) thread: [Option<V>; 3],
    /// The console grid's X and Y (dwords the host sets) and this thread's group's number in
    /// the grid: all made in the block the thread enters.
    pub(super) grid: Option<(V, V, V)>,
    /// The console group's component ids.
    pub(super) group: [Option<V>; 3],
    /// Where this thread's slice of group-shared memory begins.
    pub(super) base: Option<V>,
}

pub(super) fn choose_pack(
    x: &Parts<'_>,
    s: &mut Shader,
    counted: bool,
    paired: bool,
    has_barrier: bool,
    lds_meet: bool,
    own_lds: bool,
) -> Option<Pack> {
    PACK_WHY.set(None);
    let StageIo::Cs(cs) = x.native.io else {
        return None;
    };
    if group_pack() < 2 {
        return None;
    }
    let found: Result<(u32, u32), &'static str> = (|| {
        if counted {
            return Err("a dispatch counted in threads");
        }
        let threads = cs.threads.iter().product::<u32>();
        // the paired form: a group of one console wave of 64 (or part of one) is one
        // host wave of 32, two console lanes a thread
        let one_pair = paired && threads <= 64;
        let size = if one_pair { 32 } else { threads };
        if !matches!(size, 32 | 64) || !cs.threads.iter().all(|t| t.is_power_of_two()) {
            return Err("a group of other than 32 or 64 threads");
        }
        if host_max_wave() != 32 {
            return Err("a host whose waves are not 32 lanes");
        }
        if (has_barrier || lds_meet) && !pack_barriers() {
            return Err("a group barrier");
        }
        if own_lds {
            return Err("group-shared memory of the translation's own");
        }
        let mut k = group_pack();
        // D3D12's 32 KiB of group-shared memory, and 64 K registers a group (the
        // paired form holds two console lanes in each host thread)
        let lanes = if one_pair { 64 } else { size };
        let slice = pack_slice(s.lds_dwords);
        while k > 1
            && (k * slice > 8192 || k * lanes * u32::from(x.native.vgprs).max(1) > 32768)
        {
            k /= 2;
        }
        if k < 2 {
            return Err("group-shared memory or registers for no more than one group");
        }
        Ok((k, size))
    })();
    match found {
        Ok((k, size)) => {
            let lds = pack_slice(s.lds_dwords);
            s.threads = Some([size * k, 1, 1]);
            s.lds_dwords = lds * k;
            Some(Pack {
                k,
                size,
                console: cs.threads,
                lds,
                flat: None,
                thread: [None; 3],
                grid: None,
                group: [None; 3],
                base: None,
            })
        }
        Err(why) => {
            PACK_WHY.set(Some(why));
            None
        }
    }
}

impl Lower<'_> {
    /// A packed program's first code (`Pack`): the host thread's console group, found from the
    /// host group and the slot, and the tail of the grid leaving at once. The console's grid
    /// comes in three dwords the host sets (`USER_PACK_X`, `USER_PACK_Y`, `USER_PACK_GROUPS`,
    /// whose metadata `dword` is `k`).
    pub(super) fn pack_prelude(&mut self) {
        use crate::emit::shader::{PACK_FOLD, USER_PACK_GROUPS, USER_PACK_X, USER_PACK_Y};
        let (k, size) = self.pack.as_ref().map(|p| (p.k, p.size)).expect("packed");
        let original = self.s.entry;
        let gx = self.host_word(RootType::Other(USER_PACK_X), 0, k);
        let gy = self.host_word(RootType::Other(USER_PACK_Y), 0, k);
        let total = self.host_word(RootType::Other(USER_PACK_GROUPS), 0, k);
        let (Val::I32(hx), Val::I32(hy)) = (
            self.compute_id("groupId.i32", 94, 0),
            self.compute_id("groupId.i32", 94, 1),
        ) else {
            unreachable!()
        };
        let flat = self.pack_flat();
        let m = &mut self.s.m;
        let fold = m.i32(PACK_FOLD);
        let rows = m.bin(original, Bin::Mul, hy, fold);
        let number = m.bin(original, Bin::Add, hx, rows);
        let shift = m.i32(k.trailing_zeros());
        let first = m.bin(original, Bin::Shl, number, shift);
        let bits = m.i32(size.trailing_zeros());
        let slot = m.bin(original, Bin::LShr, flat, bits);
        let lin = m.bin(original, Bin::Add, first, slot);
        let runs = m.cmp(original, pred::IULT, lin, total);
        let (body, done) = (m.new_block(), m.new_block());
        m.terminate(original, Term::CondBr(runs, body, done));
        m.terminate(done, Term::Ret);
        self.s.entry = body;
        self.pack.as_mut().expect("packed").grid = Some((gx, gy, lin));
    }

    /// The thread's flat id in its host group.
    pub(super) fn pack_flat(&mut self) -> V {
        if let Some(f) = self.pack.as_ref().and_then(|p| p.flat) {
            return f;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self
            .s
            .op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        self.pack.as_mut().expect("packed").flat = Some(f);
        f
    }

    /// Component `c` of the thread's id in its console group: the host thread's flat id in its
    /// slice (the low five or six bits), taken apart by the console group's shape. (Not in the
    /// paired form, whose threads find their console lanes from the host lane.)
    pub(super) fn pack_thread(&mut self, c: u8) -> V {
        let c = usize::from(c).min(2);
        if let Some(v) = self.pack.as_ref().and_then(|p| p.thread[c]) {
            return v;
        }
        let (console, size) = self
            .pack
            .as_ref()
            .map(|p| (p.console, p.size))
            .expect("packed");
        let flat = self.pack_flat();
        let e = self.s.entry;
        let (low, zero) = (self.s.m.i32(size - 1), self.s.m.i32(0));
        let local = self.s.m.bin(e, Bin::And, flat, low);
        // (every side divides the slice: a power of two)
        let below: u32 = console[..c].iter().product();
        let v = if console[c] == 1 {
            zero
        } else {
            let shifted = if below > 1 {
                let s = self.s.m.i32(below.trailing_zeros());
                self.s.m.bin(e, Bin::LShr, local, s)
            } else {
                local
            };
            if below * console[c] >= size {
                shifted
            } else {
                let mask = self.s.m.i32(console[c] - 1);
                self.s.m.bin(e, Bin::And, shifted, mask)
            }
        };
        self.pack.as_mut().expect("packed").thread[c] = Some(v);
        v
    }

    /// Component `c` of the console group's id: the group's number along X, Y, Z in turn
    /// taken apart by the console's grid.
    pub(super) fn pack_group(&mut self, c: u8) -> V {
        let c = usize::from(c).min(2);
        if let Some(v) = self.pack.as_ref().and_then(|p| p.group[c]) {
            return v;
        }
        let (gx, gy, lin) = self
            .pack
            .as_ref()
            .and_then(|p| p.grid)
            .expect("the prelude ran");
        let e = self.s.entry;
        let v = match c {
            0 => self.s.m.bin(e, Bin::URem, lin, gx),
            1 => {
                let row = self.s.m.bin(e, Bin::UDiv, lin, gx);
                self.s.m.bin(e, Bin::URem, row, gy)
            }
            _ => {
                let row = self.s.m.bin(e, Bin::UDiv, lin, gx);
                self.s.m.bin(e, Bin::UDiv, row, gy)
            }
        };
        self.pack.as_mut().expect("packed").group[c] = Some(v);
        v
    }

    /// A packed program: the dword where this thread's console group's group-shared memory
    /// begins (its slot, one or two host waves, times the console group's slice dwords).
    pub(super) fn pack_lds_base(&mut self) -> Option<V> {
        let (lds, base, size) = self.pack.as_ref().map(|p| (p.lds, p.base, p.size))?;
        if let Some(b) = base {
            return Some(b);
        }
        let flat = self.pack_flat();
        let e = self.s.entry;
        let bits = self.s.m.i32(size.trailing_zeros());
        let slot = self.s.m.bin(e, Bin::LShr, flat, bits);
        let width = self.s.m.i32(lds);
        let b = self.s.m.bin(e, Bin::Mul, slot, width);
        self.pack.as_mut().expect("packed").base = Some(b);
        Some(b)
    }
}
