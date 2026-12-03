//! Scalar `dx.op.rawBufferLoad` -> `Load2`/`Load3`/`Load4` (`LDG.64`/`96`/`128`)
//! vector coalescing (`VICTORY_OPT_VEC_LOAD`, default on unless `0`).
//!
//! Within each basic block and buffer-memory epoch, coalesces tight clusters
//! (within `MAX_WINDOW` instructions) of adjacent `+4`-byte scalar (`mask == 1`,
//! `elementOffset == undef`, `align >= 4`) read-only `ByteAddressBuffer` SRV
//! loads sharing the same handle, return type, and base address into a single
//! 2/3/4-dword `rawBufferLoad` (`mask == 3 | 7 | 15`).
//!
//! Soundness invariants:
//! - Only read-only raw buffer SRVs (`kind & 0x1000 == 0 && (kind & 0xFF) == 11`),
//!   excluding host root remap/stride/code tables (`t249`/`t251`/`t252`/`t255`).
//! - Never crosses a buffer-writing call, atomic, barrier, or `discard`.
//! - Only coalesces loads whose sole uses in the entire module are
//!   `ExtractValue(load, 0)` (lane 4 residency status is never observed).
//! - Offsets are non-negative `4`-byte-aligned `u32` offsets `< 0x7FFF_FFE0`,
//!   strictly contiguous (`min_off, min_off+4, ...`), up to 4 dwords.
//! - The coalesced load is placed at the earliest constituent load's position
//!   (where both `handle` and `base` already dominate), synthesizing
//!   `add(base, min_off)` only if the lowest-offset SSA operand was defined later.

use std::collections::HashMap;

use super::opt::{Effect, dominates, effect_with, map_operands};
use super::{Bin, Const, Inst, Module, Op, Term, V, for_each_operand};

/// Maximum instruction distance in a basic block from the first load in a
/// coalesced cluster to the last, preventing VGPR live-range expansion.
const MAX_WINDOW: usize = 48;
const MAX_WINDOW_P11C: usize = 128;

/// Upper bound on non-negative constant offset (bytes) so `off + 12` stays
/// strictly below `i32::MAX` and never wraps.
const MAX_BYTE_OFF: i64 = 0x7FFF_FFE0;

#[derive(Clone, Copy)]
struct CandLoad {
    pos: usize,
    id: u32,
    func: u32,
    handle: V,
    off_v: V,
    base: Option<V>,
    byte_off: u32,
    lanes: u32,
    align: u32,
}

impl Module {
    /// Bitmask of bits guaranteed to be `0` in a 32-bit integer value `v`.
    fn known_zero_bits_u32(&self, v: V, depth: u32) -> u32 {
        if let Some(k) = self.int_value(v) {
            return !(k as u32);
        }
        let V::Inst(id) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else { return 0 };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, b) => {
                if let Some(s) = self.int_value(b)
                    && (1..32).contains(&s)
                {
                    (1u32 << (s as u32)) - 1
                } else {
                    0
                }
            }
            Op::Bin(Bin::LShr, _, b) => {
                if let Some(s) = self.int_value(b)
                    && (1..32).contains(&s)
                {
                    !((1u32 << (32 - s as u32)) - 1)
                } else {
                    0
                }
            }
            Op::Bin(Bin::And, a, b) => {
                self.known_zero_bits_u32(a, next) | self.known_zero_bits_u32(b, next)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.known_zero_bits_u32(a, next) & self.known_zero_bits_u32(b, next)
            }
            Op::Bin(Bin::Add, a, b) => {
                // Addition preserves common low zero bits (no carry can enter bits below the lowest possible 1-bit).
                let za = self.known_zero_bits_u32(a, next).trailing_ones();
                let zb = self.known_zero_bits_u32(b, next).trailing_ones();
                let low = za.min(zb);
                if low >= 32 {
                    u32::MAX
                } else if low > 0 {
                    (1u32 << low) - 1
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Whether `h` is an annotated read-only title `ByteAddressBuffer` SRV
    /// (`kind & 0x1000 == 0 && (kind & 0xFF) == 11`) and NOT one of the host's
    /// internal root tables (`t249`/`t251`/`t252`/`t255`).
    fn is_title_raw_srv_handle(&self, h: V) -> bool {
        let (is_ro_buf, is_host_table) = self.read_only_view(h);
        if !is_ro_buf || is_host_table {
            return false;
        }
        let V::Inst(a) = h else { return false };
        let Op::Call(_, args) = &self.insts[a as usize].op else {
            return false;
        };
        let Some(V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*props as usize].1 else {
            return false;
        };
        let Some(&c0) = fields.first() else {
            return false;
        };
        let Const::Int(kind) = self.consts[c0 as usize].1 else {
            return false;
        };
        (kind & 0x1000) == 0 && (kind & 0xFF) == 11
    }

    /// Decomposes a byte-offset operand into `(base_opt, byte_off)` where
    /// `byte_off` is a non-negative 4-byte-aligned constant `< MAX_BYTE_OFF`.
    /// Under `VICTORY_OPT_P11C`, also decomposes disjoint `Bin::Or(base, k)`
    /// whenever `known_zero_bits_u32(base)` covers every 1-bit of `k` (`base | k == base + k`).
    fn decompose_byte_offset(&self, v: V, allow_disjoint_or: bool) -> Option<(Option<V>, u32)> {
        if let Some(k) = self.int_value(v) {
            if (0..=MAX_BYTE_OFF).contains(&k) && (k as u32).is_multiple_of(4) {
                return Some((None, k as u32));
            }
            return None;
        }
        if let V::Inst(id) = v {
            match self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some(k) = self.int_value(b)
                        && (0..=MAX_BYTE_OFF).contains(&k)
                        && (k as u32).is_multiple_of(4)
                    {
                        return Some((Some(a), k as u32));
                    }
                    if let Some(k) = self.int_value(a)
                        && (0..=MAX_BYTE_OFF).contains(&k)
                        && (k as u32).is_multiple_of(4)
                    {
                        return Some((Some(b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b) if allow_disjoint_or => {
                    if let Some(k) = self.int_value(b)
                        && (0..=MAX_BYTE_OFF).contains(&k)
                        && (k as u32).is_multiple_of(4)
                        && (self.known_zero_bits_u32(a, 6) & (k as u32)) == (k as u32)
                    {
                        return Some((Some(a), k as u32));
                    }
                    if let Some(k) = self.int_value(a)
                        && (0..=MAX_BYTE_OFF).contains(&k)
                        && (k as u32).is_multiple_of(4)
                        && (self.known_zero_bits_u32(b, 6) & (k as u32)) == (k as u32)
                    {
                        return Some((Some(b), k as u32));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    /// Coalesces adjacent and overlapping same-block, same-epoch `dx.op.rawBufferLoad`
    /// calls into 2/3/4-dword vector loads (`LDG.64`/`96`/`128`).
    pub(super) fn coalesce_raw_buffer_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        let p11c = crate::emit::opt_p11c_on();
        let max_window = if p11c { MAX_WINDOW_P11C } else { MAX_WINDOW };
        let max_extract_lane = if p11c { 4 } else { 1 };

        // Precompute which instructions are ONLY used by `Extract(_, lane)` (`lane < max_extract_lane`,
        // so lane 4 residency status is never observed).
        let n_insts = self.insts.len();
        let mut only_extract_data = vec![true; n_insts];
        let mut extract_users: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for blk in &self.blocks {
            for &pid in &blk.phis {
                for_each_operand(&self.insts[pid as usize].op, |v| {
                    if let V::Inst(u) = v {
                        only_extract_data[u as usize] = false;
                    }
                });
            }
            for &uid in &blk.body {
                match &self.insts[uid as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < max_extract_lane => {
                        extract_users.entry(*src).or_default().push((uid, *lane));
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(u) = v {
                                only_extract_data[u as usize] = false;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                only_extract_data[u as usize] = false;
            }
        }

        let effects: Vec<Effect> = self.funcs.iter().map(|f| effect_with(f, true)).collect();
        let i32t = self.int(32);

        let mut any_changed = false;
        // Global extract rewrites: `extract_inst_id -> (new_load_id, lane)`.
        let mut extract_rewrites: Vec<(u32, u32, u32)> = Vec::new();

        for b in 0..self.blocks.len() {
            let body_len = self.blocks[b].body.len();
            if body_len < 2 {
                continue;
            }
            let mut def_in_block: HashMap<u32, usize> = HashMap::with_capacity(body_len);
            let mut epoch: u32 = 0;
            let mut groups: HashMap<(u32, u32, V, Option<V>), Vec<CandLoad>> = HashMap::new();

            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_in_block.insert(id, pos);
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if effects[f as usize] == Effect::Writes {
                    let name = self.funcs[f as usize].name.as_str();
                    let (writes_buf, _) = self.resource_write_domains(f, args, true);
                    if writes_buf || name == "dx.op.discard" {
                        epoch = epoch.wrapping_add(1);
                    }
                    continue;
                }
                let fname = self.funcs[f as usize].name.as_str();
                if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                if args.len() != 6 || !only_extract_data[id as usize] {
                    continue;
                }
                if !extract_users.contains_key(&id) {
                    continue;
                }
                if !matches!(args[3], V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)) {
                    continue;
                }
                if self.int_value(args[0]) != Some(139) {
                    continue;
                }
                let lanes: u32 = match self.int_value(args[4]) {
                    Some(1) => 1,
                    Some(3) if p11c => 2,
                    Some(7) if p11c => 3,
                    Some(15) if p11c => 4,
                    _ => continue,
                };
                let Some(align_i) = self.int_value(args[5]) else {
                    continue;
                };
                if align_i < 4 {
                    continue;
                }
                if !self.is_title_raw_srv_handle(args[1]) {
                    continue;
                }
                let Some((base, byte_off)) = self.decompose_byte_offset(args[2], p11c) else {
                    continue;
                };
                // Keep highest loaded byte strictly below `i32::MAX`.
                if i64::from(byte_off) + i64::from(lanes * 4) > MAX_BYTE_OFF + 16 {
                    continue;
                }
                groups
                    .entry((epoch, f, args[1], base))
                    .or_default()
                    .push(CandLoad {
                        pos,
                        id,
                        func: f,
                        handle: args[1],
                        off_v: args[2],
                        base,
                        byte_off,
                        lanes,
                        align: align_i as u32,
                    });
            }

            if groups.is_empty() {
                continue;
            }

            // Insertions to splice before `pos` in block `b`.
            let mut insertions: HashMap<usize, Vec<u32>> = HashMap::new();
            let mut block_changed = false;

            // Process groups in deterministic order of their earliest load position.
            let mut ordered_groups: Vec<Vec<CandLoad>> = groups
                .into_values()
                .filter(|v| v.len() >= 2)
                .collect();
            ordered_groups.sort_by_key(|v| v[0].pos);

            for items in ordered_groups {
                let mut used = vec![false; items.len()];
                for i in 0..items.len() {
                    if used[i] {
                        continue;
                    }
                    let seed = items[i];
                    let mut cands: Vec<usize> = vec![i];
                    for j in (i + 1)..items.len() {
                        if used[j] {
                            continue;
                        }
                        if items[j].pos - seed.pos > max_window {
                            break;
                        }
                        cands.push(j);
                    }
                    if cands.len() < 2 {
                        continue;
                    }

                    // Greedily merge overlapping/contiguous loads around `seed` into a single
                    // hole-free 1..=4-dword span `[lo, hi)` (`hi - lo <= 16`).
                    let mut lo = seed.byte_off;
                    let mut hi = seed.byte_off + seed.lanes * 4;
                    let mut cluster: Vec<usize> = vec![i];
                    let mut in_cluster = vec![false; items.len()];
                    in_cluster[i] = true;
                    loop {
                        let mut grew = false;
                        for &j in &cands {
                            if in_cluster[j] {
                                continue;
                            }
                            let c_lo = items[j].byte_off;
                            let c_hi = c_lo + items[j].lanes * 4;
                            // Overlapping or immediately adjacent (zero holes).
                            if c_lo <= hi && c_hi >= lo {
                                let new_lo = lo.min(c_lo);
                                let new_hi = hi.max(c_hi);
                                if new_hi - new_lo <= 16
                                    && i64::from(new_lo) <= MAX_BYTE_OFF
                                {
                                    lo = new_lo;
                                    hi = new_hi;
                                    in_cluster[j] = true;
                                    cluster.push(j);
                                    grew = true;
                                }
                            }
                        }
                        if !grew {
                            break;
                        }
                    }
                    if cluster.len() < 2 {
                        continue;
                    }

                    let total_lanes = (hi - lo) / 4;
                    debug_assert!((1..=4).contains(&total_lanes));
                    let mut first_pos = usize::MAX;
                    let mut min_align = u32::MAX;
                    let mut min_item = items[cluster[0]];
                    let mut found_lo_item = false;
                    for &idx in &cluster {
                        used[idx] = true;
                        first_pos = first_pos.min(items[idx].pos);
                        min_align = min_align.min(items[idx].align);
                        if items[idx].byte_off == lo && (!found_lo_item || items[idx].pos < min_item.pos) {
                            min_item = items[idx];
                            found_lo_item = true;
                        }
                    }

                    let mut pre_insts: Vec<u32> = Vec::new();
                    // Obtain an offset SSA value valid strictly before `first_pos`.
                    let load_off_v = match seed.base {
                        None => self.i32(lo),
                        Some(base_v) => {
                            let off_ready = found_lo_item
                                && match min_item.off_v {
                                    V::Inst(oid) => def_in_block
                                        .get(&oid)
                                        .is_none_or(|&dpos| dpos < first_pos),
                                    _ => true,
                                };
                            if off_ready {
                                min_item.off_v
                            } else if lo == 0 {
                                base_v
                            } else {
                                let k = self.i32(lo);
                                let add_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32t,
                                    op: Op::Bin(Bin::Add, base_v, k),
                                });
                                pre_insts.push(add_id);
                                V::Inst(add_id)
                            }
                        }
                    };

                    let mask_bits: u8 = match total_lanes {
                        1 => 1,
                        2 => 3,
                        3 => 7,
                        4 => 15,
                        _ => unreachable!(),
                    };
                    let eff_align: u32 = if seed.base.is_none() {
                        if total_lanes == 4 && lo.is_multiple_of(16) {
                            16
                        } else if total_lanes >= 2 && lo.is_multiple_of(8) {
                            8
                        } else {
                            4
                        }
                    } else {
                        min_align.min(4)
                    };

                    let op_k = self.i32(139);
                    let undef_i32 = self.undef(i32t);
                    let mask_v = self.i8(mask_bits);
                    let align_v = self.i32(eff_align);
                    let ret_ty = self.insts[seed.id as usize].ty;
                    let new_load_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ret_ty,
                        op: Op::Call(
                            seed.func,
                            vec![op_k, seed.handle, load_off_v, undef_i32, mask_v, align_v],
                        ),
                    });
                    pre_insts.push(new_load_id);
                    insertions.entry(first_pos).or_default().extend(pre_insts);

                    for &idx in &cluster {
                        let old_id = items[idx].id;
                        let lane_base = (items[idx].byte_off - lo) / 4;
                        if let Some(users) = extract_users.get(&old_id) {
                            for &(uid, src_lane) in users {
                                extract_rewrites.push((uid, new_load_id, lane_base + src_lane));
                            }
                        }
                    }
                    block_changed = true;
                }
            }

            if block_changed {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut rebuilt = Vec::with_capacity(old.len() + insertions.len() * 2);
                for (pos, uid) in old.into_iter().enumerate() {
                    if let Some(pre) = insertions.remove(&pos) {
                        rebuilt.extend(pre);
                    }
                    rebuilt.push(uid);
                }
                self.blocks[b].body = rebuilt;
                any_changed = true;
            }
        }

        if any_changed {
            for (uid, new_load_id, lane) in extract_rewrites {
                self.insts[uid as usize].op = Op::Extract(V::Inst(new_load_id), lane);
            }
        }
        any_changed
    }

    /// Deduplicates identical read-only `dx.op.rawBufferLoad` calls across sibling
    /// basic blocks (and dominated blocks whose address `add`/`and`/`UMin`/`shl`
    /// expression was recomputed locally) by hoisting one load to their lowest
    /// common dominator `lcd`.
    ///
    /// Soundness invariants:
    /// - Only runs when the entire module contains zero buffer-writing calls or atomics.
    /// - Never hoists into a block that executes `dx.op.discard`.
    /// - For immutable `SLOT_REMAP` (`t251`) loads: always bound & `UMin`-clamped;
    ///   safe whenever the inner index operand dominates `lcd`.
    /// - For title read-only `ByteAddressBuffer` SRV loads: safe whenever `handle`
    ///   and `base` dominate `lcd` AND `handle` already has a `rawBufferLoad` in a
    ///   block dominating `lcd` (proving `handle` is live/valid on every path to `lcd`).
    pub(super) fn hoist_sibling_ro_loads(&mut self) -> bool {
        if self.blocks.len() < 3 {
            return false;
        }
        let effects: Vec<Effect> = self.funcs.iter().map(|f| effect_with(f, true)).collect();
        let tree = self.dominator_tree();

        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut has_discard = vec![false; self.blocks.len()];
        let mut handle_loaded_blocks: HashMap<V, Vec<usize>> = HashMap::new();

        for &b in &tree.order {
            for &pid in &self.blocks[b].phis {
                def_block[pid as usize] = b;
            }
            for &id in &self.blocks[b].body {
                def_block[id as usize] = b;
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let fname = self.funcs[f as usize].name.as_str();
                if fname == "dx.op.discard" {
                    has_discard[b] = true;
                }
                if effects[f as usize] == Effect::Writes
                    && self.resource_write_domains(f, args, true).0
                {
                    return false;
                }
                if (fname == "dx.op.rawBufferLoad.f32" || fname == "dx.op.rawBufferLoad.i32")
                    && args.len() == 6
                {
                    handle_loaded_blocks.entry(args[1]).or_default().push(b);
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum RemapIdx {
            Direct(V),
            AndConst(V, u32),
            LShrConst(V, u32),
            AddLShrConst(V, u32, u32),
        }

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum HoistKey {
            Remap {
                func: u32,
                handle: V,
                idx: RemapIdx,
                mask: u8,
                umin_fn: u32,
                limit: u32,
            },
            TitleSrv {
                func: u32,
                handle: V,
                base: Option<V>,
                byte_off: u32,
                mask: u8,
            },
        }

        #[derive(Clone, Copy)]
        struct Occ {
            block: usize,
            pos: usize,
            id: u32,
            align: u32,
        }

        let match_remap_idx = |m: &Self, off_v: V| -> Option<(RemapIdx, u32, u32)> {
            // `shl(UMin(raw, limit), 2)`
            let V::Inst(shl_id) = off_v else { return None };
            let Op::Bin(Bin::Shl, umin_v, s2) = m.insts[shl_id as usize].op else {
                return None;
            };
            if m.int_value(s2) != Some(2) {
                return None;
            }
            let V::Inst(umin_id) = umin_v else { return None };
            let Op::Call(umin_fn, ref uargs) = m.insts[umin_id as usize].op else {
                return None;
            };
            if uargs.len() != 3 || m.int_value(uargs[0]) != Some(40) {
                return None;
            }
            let (raw_idx, limit) = if let Some(k) = m.int_value(uargs[2])
                && k > 0
                && k <= i64::from(u32::MAX)
            {
                (uargs[1], k as u32)
            } else if let Some(k) = m.int_value(uargs[1])
                && k > 0
                && k <= i64::from(u32::MAX)
            {
                (uargs[2], k as u32)
            } else {
                return None;
            };
            let key = if let V::Inst(rid) = raw_idx {
                match m.insts[rid as usize].op {
                    Op::Bin(Bin::And, a, b) => {
                        if let Some(k) = m.int_value(b) {
                            RemapIdx::AndConst(a, k as u32)
                        } else if let Some(k) = m.int_value(a) {
                            RemapIdx::AndConst(b, k as u32)
                        } else {
                            RemapIdx::Direct(raw_idx)
                        }
                    }
                    Op::Bin(Bin::LShr, a, b) => {
                        if let Some(s) = m.int_value(b) {
                            let s = s as u32;
                            if let V::Inst(aid) = a
                                && let Op::Bin(Bin::Add, x, y) = m.insts[aid as usize].op
                            {
                                if let Some(ak) = m.int_value(y) {
                                    RemapIdx::AddLShrConst(x, ak as u32, s)
                                } else if let Some(ak) = m.int_value(x) {
                                    RemapIdx::AddLShrConst(y, ak as u32, s)
                                } else {
                                    RemapIdx::LShrConst(a, s)
                                }
                            } else {
                                RemapIdx::LShrConst(a, s)
                            }
                        } else {
                            RemapIdx::Direct(raw_idx)
                        }
                    }
                    _ => RemapIdx::Direct(raw_idx),
                }
            } else {
                RemapIdx::Direct(raw_idx)
            };
            Some((key, umin_fn, limit))
        };

        let mut groups: HashMap<HoistKey, Vec<Occ>> = HashMap::new();
        for &b in &tree.order {
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if args.len() != 6 || self.int_value(args[0]) != Some(139) {
                    continue;
                }
                let fname = self.funcs[f as usize].name.as_str();
                if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                if !matches!(args[3], V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
                {
                    continue;
                }
                let Some(mask_i) = self.int_value(args[4]) else {
                    continue;
                };
                if !matches!(mask_i, 1 | 3 | 7 | 15) {
                    continue;
                }
                let Some(align_i) = self.int_value(args[5]) else {
                    continue;
                };
                if align_i < 4 {
                    continue;
                }
                let mask = mask_i as u8;
                let align = align_i as u32;
                let key = if self.is_slot_remap_load(f, args) {
                    let Some((idx, umin_fn, limit)) = match_remap_idx(self, args[2]) else {
                        continue;
                    };
                    HoistKey::Remap {
                        func: f,
                        handle: args[1],
                        idx,
                        mask,
                        umin_fn,
                        limit,
                    }
                } else if self.is_title_raw_srv_handle(args[1]) {
                    let Some((base, byte_off)) = self.decompose_byte_offset(args[2], true) else {
                        continue;
                    };
                    HoistKey::TitleSrv {
                        func: f,
                        handle: args[1],
                        base,
                        byte_off,
                        mask,
                    }
                } else {
                    continue;
                };
                groups.entry(key).or_default().push(Occ {
                    block: b,
                    pos,
                    id,
                    align,
                });
            }
        }

        let mut ordered: Vec<(HoistKey, Vec<Occ>)> = groups
            .into_iter()
            .filter(|(_, occs)| occs.len() >= 2)
            .collect();
        ordered.sort_by_key(|(_, occs)| (occs[0].block, occs[0].pos, occs[0].id));

        let mut rpo_num = vec![usize::MAX; self.blocks.len()];
        for (idx, &b) in tree.order.iter().enumerate() {
            rpo_num[b] = idx;
        }
        let lca = |mut a: usize, mut b: usize| -> usize {
            while a != b {
                if rpo_num[a] > rpo_num[b] {
                    a = tree.idom[a];
                } else {
                    b = tree.idom[b];
                }
            }
            a
        };
        let val_dom = |v: V, target: usize| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(id) => {
                    let db = def_block[id as usize];
                    db != usize::MAX && dominates(&tree.idom, db, target)
                }
            }
        };

        let i32t = self.int(32);
        let mut repl: HashMap<u32, V> = HashMap::new();
        for (key, occs) in ordered {
            let mut lcd = occs[0].block;
            for occ in &occs[1..] {
                lcd = lca(lcd, occ.block);
            }
            if has_discard[lcd] {
                continue;
            }
            let (handle, root_v, is_title_srv) = match key {
                HoistKey::Remap { handle, idx, .. } => {
                    let rv = match idx {
                        RemapIdx::Direct(v)
                        | RemapIdx::AndConst(v, _)
                        | RemapIdx::LShrConst(v, _)
                        | RemapIdx::AddLShrConst(v, _, _) => Some(v),
                    };
                    (handle, rv, false)
                }
                HoistKey::TitleSrv { handle, base, .. } => (handle, base, true),
            };
            if !val_dom(handle, lcd) || root_v.is_some_and(|rv| !val_dom(rv, lcd)) {
                continue;
            }
            if is_title_srv {
                let live_at_lcd = handle_loaded_blocks
                    .get(&handle)
                    .is_some_and(|blks| blks.iter().any(|&hb| dominates(&tree.idom, hb, lcd)));
                if !live_at_lcd {
                    continue;
                }
            }

            // If an occurrence is already in `lcd`, reuse the earliest one in `lcd`.
            if let Some(dom_occ) = occs
                .iter()
                .filter(|o| o.block == lcd)
                .min_by_key(|o| o.pos)
                .copied()
            {
                let mut reused = false;
                for occ in &occs {
                    if occ.id != dom_occ.id {
                        repl.insert(occ.id, V::Inst(dom_occ.id));
                        reused = true;
                    }
                }
                if reused {
                    continue;
                }
            }

            let min_align = occs.iter().map(|o| o.align).min().unwrap_or(4);
            let ret_ty = self.insts[occs[0].id as usize].ty;
            let (func, off_v, mask) = match key {
                HoistKey::Remap {
                    func,
                    idx,
                    mask,
                    umin_fn,
                    limit,
                    ..
                } => {
                    let raw_idx = match idx {
                        RemapIdx::Direct(v) => v,
                        RemapIdx::AndConst(v, k) => {
                            let kv = self.i32(k);
                            self.bin(lcd, Bin::And, v, kv)
                        }
                        RemapIdx::LShrConst(v, s) => {
                            let sv = self.i32(s);
                            self.bin(lcd, Bin::LShr, v, sv)
                        }
                        RemapIdx::AddLShrConst(v, ak, s) => {
                            let akv = self.i32(ak);
                            let sum = self.bin(lcd, Bin::Add, v, akv);
                            let sv = self.i32(s);
                            self.bin(lcd, Bin::LShr, sum, sv)
                        }
                    };
                    let k40 = self.i32(40);
                    let klim = self.i32(limit);
                    let umin_v = self.call(lcd, V::Func(umin_fn), vec![k40, raw_idx, klim]);
                    let k2 = self.i32(2);
                    let shl_v = self.bin(lcd, Bin::Shl, umin_v, k2);
                    (func, shl_v, mask)
                }
                HoistKey::TitleSrv {
                    func,
                    base,
                    byte_off,
                    mask,
                    ..
                } => {
                    let off_v = match base {
                        None => self.i32(byte_off),
                        Some(bv) if byte_off == 0 => bv,
                        Some(bv) => {
                            let kv = self.i32(byte_off);
                            self.bin(lcd, Bin::Add, bv, kv)
                        }
                    };
                    (func, off_v, mask)
                }
            };
            let op_k = self.i32(139);
            let undef_i32 = self.undef(i32t);
            let mask_v = self.i8(mask);
            let align_v = self.i32(min_align);
            let new_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ret_ty,
                op: Op::Call(func, vec![op_k, handle, off_v, undef_i32, mask_v, align_v]),
            });
            self.blocks[lcd].body.push(new_id);
            for occ in &occs {
                repl.insert(occ.id, V::Inst(new_id));
            }
        }

        if repl.is_empty() {
            return false;
        }
        let sub = |v: V| -> V {
            if let V::Inst(id) = v
                && let Some(&nv) = repl.get(&id)
            {
                nv
            } else {
                v
            }
        };
        for b in 0..self.blocks.len() {
            for &pid in &self.blocks[b].phis {
                map_operands(&mut self.insts[pid as usize].op, sub);
            }
            for &id in &self.blocks[b].body {
                map_operands(&mut self.insts[id as usize].op, sub);
            }
            if let Some(Term::CondBr(ref mut c, _, _)) = self.blocks[b].term {
                *c = sub(*c);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Op, Term, V};

    fn make_raw_srv_test_module() -> (Module, usize, V, V, V, V, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let i8p = m.ptr(i8t);
        let hty = m.named_struct("dx.types.Handle", vec![i8p]);
        let rp_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let t_chh = m.func_ty(hty, vec![i32t, i32t, i1t, i1t]);
        let t_ah = m.func_ty(hty, vec![i32t, hty, rp_ty]);
        let t_rbl = m.func_ty(ret_ty, vec![i32t, hty, i32t, i32t, i8t, i32t]);
        let t_rbs = m.func_ty(void, vec![i32t, hty, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
        let t_cb = m.func_ty(i32t, vec![i32t]);

        let chh = m.function("dx.op.createHandleFromHeap", t_chh, Some(Attr::ReadNone), false);
        let ah = m.function("dx.op.annotateHandle", t_ah, Some(Attr::ReadNone), false);
        let rbl = m.function("dx.op.rawBufferLoad.f32", t_rbl, Some(Attr::ReadOnly), false);
        let rbs = m.function("dx.op.rawBufferStore.f32", t_rbs, Some(Attr::NoUnwind), false);
        let cb = m.function("dx.op.cbufferLoadLegacy.i32", t_cb, Some(Attr::ReadOnly), false);

        let b0 = m.new_block();
        let k218 = m.i32(218);
        let k216 = m.i32(216);
        let k0 = m.i32(0);
        let k11 = m.i32(11);
        let kfalse = m.bool(false);
        let props = m.aggregate(rp_ty, &[k11, k0]);
        let raw_h = m.call(b0, chh, vec![k218, k0, kfalse, kfalse]);
        let srv_h = m.call(b0, ah, vec![k216, raw_h, props]);
        let base = m.call(b0, cb, vec![k0]);
        (m, b0, srv_h, rbl, rbs, base, k0)
    }

    #[test]
    fn coalesces_four_const_scalar_loads_into_vec4() {
        let (mut m, b0, srv_h, rbl, rbs, _, _) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let m15 = m.i8(15);
        let a4 = m.i32(4);

        let mut vals = Vec::new();
        for off in [16u32, 20, 24, 28] {
            let ko = m.i32(off);
            let r = m.call(b0, rbl, vec![k139, srv_h, ko, undef, m1, a4]);
            vals.push(m.extract(b0, r, 0));
        }
        m.call(b0, rbs, vec![k140, srv_h, a4, undef, vals[0], vals[1], vals[2], vals[3], m15, a4]);
        m.terminate(b0, Term::Ret);

        assert!(m.coalesce_raw_buffer_loads());
        m.drop_dead_insts();

        let loads: Vec<(u32, i64, i64)> = m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((id, m.int_value(args[4]).unwrap(), m.int_value(args[5]).unwrap()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(loads.len(), 1, "4 scalar loads must merge into 1 vec4 load");
        assert_eq!(loads[0].1, 15, "mask must be 15 (Load4)");
        assert_eq!(loads[0].2, 16, "16-byte aligned constant Load4 gets align=16");
    }

    #[test]
    fn coalesces_out_of_order_dynamic_add_loads_and_preserves_ssa() {
        let (mut m, b0, srv_h, rbl, rbs, base, _) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let m15 = m.i8(15);
        let a4 = m.i32(4);

        // Emit base+8 BEFORE base+4 (and define add(base,4) AFTER load(base+8)!).
        let k8 = m.i32(8);
        let o8 = m.bin(b0, Bin::Add, base, k8);
        let r8 = m.call(b0, rbl, vec![k139, srv_h, o8, undef, m1, a4]);
        let v8 = m.extract(b0, r8, 0);

        let k4 = m.i32(4);
        let o4 = m.bin(b0, Bin::Add, base, k4);
        let r4 = m.call(b0, rbl, vec![k139, srv_h, o4, undef, m1, a4]);
        let v4 = m.extract(b0, r4, 0);

        let r0 = m.call(b0, rbl, vec![k139, srv_h, base, undef, m1, a4]);
        let v0 = m.extract(b0, r0, 0);

        m.call(b0, rbs, vec![k140, srv_h, a4, undef, v0, v4, v8, v0, m15, a4]);
        m.terminate(b0, Term::Ret);

        assert!(m.coalesce_raw_buffer_loads());
        m.drop_dead_insts();

        let loads: Vec<(i64, V)> = m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((m.int_value(args[4]).unwrap(), args[2]))
                }
                _ => None,
            })
            .collect();
        assert_eq!(loads.len(), 1, "3 dynamic loads (+8, +4, +0) must merge into 1 Load3");
        assert_eq!(loads[0].0, 7, "mask must be 7 (Load3)");
        assert_eq!(loads[0].1, base, "lowest offset +0 reuses `base` directly");

        // Verify all operands in block 0 are defined before use.
        let mut seen = std::collections::HashSet::new();
        for &id in &m.blocks[b0].body {
            super::for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(u) = v {
                    assert!(seen.contains(&u), "SSA violation: %{u} used before def by %{id}");
                }
            });
            seen.insert(id);
        }
    }

    #[test]
    fn respects_buffer_store_epoch_boundary() {
        let (mut m, b0, srv_h, rbl, rbs, _, _) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let a4 = m.i32(4);
        let k0 = m.i32(0);

        let r0 = m.call(b0, rbl, vec![k139, srv_h, k0, undef, m1, a4]);
        let v0 = m.extract(b0, r0, 0);
        // Buffer write between +0 and +4 breaks coalescing epoch.
        m.call(b0, rbs, vec![k140, srv_h, a4, undef, v0, v0, v0, v0, m1, a4]);
        let r1 = m.call(b0, rbl, vec![k139, srv_h, a4, undef, m1, a4]);
        let v1 = m.extract(b0, r1, 0);
        m.call(b0, rbs, vec![k140, srv_h, k0, undef, v1, v1, v1, v1, m1, a4]);
        m.terminate(b0, Term::Ret);

        assert!(!m.coalesce_raw_buffer_loads(), "must not coalesce across rawBufferStore");
    }

    #[test]
    fn coalesces_disjoint_or_offsets_and_rejects_ambiguous_or() {
        let (mut m, b0, srv_h, rbl, rbs, base, _) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let m15 = m.i8(15);
        let a4 = m.i32(4);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k12 = m.i32(12);

        // `aligned = base << 4` has low 4 bits proven zero -> `aligned | 4/8/12` == `+4/+8/+12`.
        let aligned = m.bin(b0, Bin::Shl, base, k4);
        let o4 = m.bin(b0, Bin::Or, aligned, k4);
        let o8 = m.bin(b0, Bin::Or, aligned, k8);
        let o12 = m.bin(b0, Bin::Or, aligned, k12);
        let r0 = m.call(b0, rbl, vec![k139, srv_h, aligned, undef, m1, a4]);
        let r4 = m.call(b0, rbl, vec![k139, srv_h, o4, undef, m1, a4]);
        let r8 = m.call(b0, rbl, vec![k139, srv_h, o8, undef, m1, a4]);
        let r12 = m.call(b0, rbl, vec![k139, srv_h, o12, undef, m1, a4]);
        let (v0, v4, v8, v12) = (
            m.extract(b0, r0, 0),
            m.extract(b0, r4, 0),
            m.extract(b0, r8, 0),
            m.extract(b0, r12, 0),
        );
        m.call(b0, rbs, vec![k140, srv_h, a4, undef, v0, v4, v8, v12, m15, a4]);
        m.terminate(b0, Term::Ret);

        assert!(m.coalesce_raw_buffer_loads());
        m.drop_dead_insts();
        let loads: Vec<i64> = m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    m.int_value(args[4])
                }
                _ => None,
            })
            .collect();
        assert_eq!(loads, vec![15], "disjoint shl+or loads must coalesce into 1 Load4");

        // Negative control: `base | 4` with arbitrary unknown `base` must NOT coalesce with `base`.
        let (mut m2, b2, srv2, rbl2, rbs2, base2, _) = make_raw_srv_test_module();
        let i32t2 = m2.int(32);
        let k139_2 = m2.i32(139);
        let k140_2 = m2.i32(140);
        let undef2 = m2.undef(i32t2);
        let m1_2 = m2.i8(1);
        let m15_2 = m2.i8(15);
        let a4_2 = m2.i32(4);
        let amb_or = m2.bin(b2, Bin::Or, base2, a4_2);
        let ra = m2.call(b2, rbl2, vec![k139_2, srv2, base2, undef2, m1_2, a4_2]);
        let rb = m2.call(b2, rbl2, vec![k139_2, srv2, amb_or, undef2, m1_2, a4_2]);
        let (va, vb) = (m2.extract(b2, ra, 0), m2.extract(b2, rb, 0));
        m2.call(b2, rbs2, vec![k140_2, srv2, a4_2, undef2, va, vb, va, vb, m15_2, a4_2]);
        m2.terminate(b2, Term::Ret);
        assert!(!m2.coalesce_raw_buffer_loads(), "ambiguous Bin::Or must not coalesce");
    }

    #[test]
    fn coalesces_multilane_and_subsumed_overlapping_loads() {
        let (mut m, b0, srv_h, rbl, rbs, base, _) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let m3 = m.i8(3);
        let m15 = m.i8(15);
        let a4 = m.i32(4);
        let k8 = m.i32(8);

        // Load2 at base+0, duplicate scalar Load1 at base+0, and adjacent scalar Load1 at base+8 -> single Load3!
        let r01 = m.call(b0, rbl, vec![k139, srv_h, base, undef, m3, a4]);
        let r0_dup = m.call(b0, rbl, vec![k139, srv_h, base, undef, m1, a4]);
        let o8 = m.bin(b0, Bin::Add, base, k8);
        let r2 = m.call(b0, rbl, vec![k139, srv_h, o8, undef, m1, a4]);
        let (v0, v1, v0d, v2) = (
            m.extract(b0, r01, 0),
            m.extract(b0, r01, 1),
            m.extract(b0, r0_dup, 0),
            m.extract(b0, r2, 0),
        );
        m.call(b0, rbs, vec![k140, srv_h, a4, undef, v0, v1, v0d, v2, m15, a4]);
        m.terminate(b0, Term::Ret);

        assert!(m.coalesce_raw_buffer_loads());
        m.drop_dead_insts();
        let loads: Vec<i64> = m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    m.int_value(args[4])
                }
                _ => None,
            })
            .collect();
        assert_eq!(loads, vec![7], "Load2(+0) + dup Load1(+0) + Load1(+8) must merge into 1 Load3");
        let lanes: Vec<u32> = [v0, v1, v0d, v2]
            .into_iter()
            .map(|v| match v {
                V::Inst(id) => match m.insts[id as usize].op {
                    Op::Extract(_, lane) => lane,
                    _ => panic!("expected Extract"),
                },
                _ => panic!("expected Inst"),
            })
            .collect();
        assert_eq!(lanes, vec![0, 1, 0, 2]);
    }

    #[test]
    fn hoist_sibling_ro_loads_deduplicates_across_branches_and_enables_vec_load() {
        let (mut m, b0, srv_h, rbl, _, base, k0) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let k139 = m.i32(139);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let a4 = m.i32(4);
        let k4 = m.i32(4);
        let out_ty = m.func_ty(void, vec![i32t, f32t]);
        let out_fn = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);

        // Block 0: proves `srv_h` is validly dereferenced at base+0, then branches to b1 / b2.
        let r0 = m.call(b0, rbl, vec![k139, srv_h, base, undef, m1, a4]);
        let v0 = m.extract(b0, r0, 0);
        let cond = m.cmp(b0, super::super::pred::NE, base, k0);
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        m.terminate(b0, Term::CondBr(cond, b1, b2));

        // Block 1 and Block 2 both independently compute `base + 4` and load `srv_h[base + 4]`.
        let o4_a = m.bin(b1, Bin::Add, base, k4);
        let r4_a = m.call(b1, rbl, vec![k139, srv_h, o4_a, undef, m1, a4]);
        let v4_a = m.extract(b1, r4_a, 0);
        m.terminate(b1, Term::Br(b3));

        let o4_b = m.bin(b2, Bin::Add, base, k4);
        let r4_b = m.call(b2, rbl, vec![k139, srv_h, o4_b, undef, m1, a4]);
        let v4_b = m.extract(b2, r4_b, 0);
        m.terminate(b2, Term::Br(b3));

        let p = m.phi(b3, f32t);
        m.set_phi(p, vec![(v4_a, b1), (v4_b, b2)]);
        let sum = m.bin(b3, Bin::Add, v0, p);
        m.call(b3, out_fn, vec![k0, sum]);
        m.terminate(b3, Term::Ret);

        assert!(m.hoist_sibling_ro_loads(), "sibling srv[base+4] must hoist to b0");
        m.drop_dead_insts();
        assert!(m.coalesce_raw_buffer_loads(), "hoisted base+4 must coalesce with base+0 into Load2");
        m.drop_dead_insts();

        let mut total_loads = Vec::new();
        for (bi, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Op::Call(f, args) = &m.insts[id as usize].op
                    && m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                {
                    total_loads.push((bi, m.int_value(args[4]).unwrap()));
                }
            }
        }
        assert_eq!(total_loads, vec![(b0, 3)], "3 scalar loads across 3 blocks must collapse into 1 Load2 in b0");
    }

    #[test]
    fn hoist_sibling_ro_loads_skips_when_buffer_write_present() {
        let (mut m, b0, srv_h, rbl, rbs, base, k0) = make_raw_srv_test_module();
        let i32t = m.int(32);
        let k139 = m.i32(139);
        let k140 = m.i32(140);
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let a4 = m.i32(4);
        let k4 = m.i32(4);

        let r0 = m.call(b0, rbl, vec![k139, srv_h, base, undef, m1, a4]);
        let v0 = m.extract(b0, r0, 0);
        let cond = m.cmp(b0, super::super::pred::NE, base, k0);
        let b1 = m.new_block();
        let b2 = m.new_block();
        m.terminate(b0, Term::CondBr(cond, b1, b2));

        m.call(b1, rbs, vec![k140, srv_h, a4, undef, v0, v0, v0, v0, m1, a4]);
        let o4_a = m.bin(b1, Bin::Add, base, k4);
        let _r4_a = m.call(b1, rbl, vec![k139, srv_h, o4_a, undef, m1, a4]);
        m.terminate(b1, Term::Ret);

        let o4_b = m.bin(b2, Bin::Add, base, k4);
        let _r4_b = m.call(b2, rbl, vec![k139, srv_h, o4_b, undef, m1, a4]);
        m.terminate(b2, Term::Ret);

        assert!(!m.hoist_sibling_ro_loads(), "must not hoist when module has a buffer store");
    }
}
