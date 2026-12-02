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

use super::opt::{Effect, effect_with};
use super::{Bin, Const, Inst, Module, Op, Term, V, for_each_operand};

/// Maximum instruction distance in a basic block from the first load in a
/// coalesced cluster to the last, preventing VGPR live-range expansion.
const MAX_WINDOW: usize = 48;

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
    align: u32,
}

impl Module {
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
    fn decompose_byte_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some(k) = self.int_value(v) {
            if (0..=MAX_BYTE_OFF).contains(&k) && (k as u32).is_multiple_of(4) {
                return Some((None, k as u32));
            }
            return None;
        }
        if let V::Inst(id) = v
            && let Op::Bin(Bin::Add, a, b) = self.insts[id as usize].op
        {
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
        Some((Some(v), 0))
    }

    /// Coalesces adjacent same-block, same-epoch scalar `dx.op.rawBufferLoad`
    /// calls into 2/3/4-dword vector loads (`LDG.64`/`96`/`128`).
    pub(super) fn coalesce_raw_buffer_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        // Precompute which instructions are ONLY used by `Extract(_, 0)`.
        let n_insts = self.insts.len();
        let mut only_extract0 = vec![true; n_insts];
        let mut extract0_users: HashMap<u32, Vec<u32>> = HashMap::new();
        for blk in &self.blocks {
            for &pid in &blk.phis {
                for_each_operand(&self.insts[pid as usize].op, |v| {
                    if let V::Inst(u) = v {
                        only_extract0[u as usize] = false;
                    }
                });
            }
            for &uid in &blk.body {
                match &self.insts[uid as usize].op {
                    Op::Extract(V::Inst(src), 0) => {
                        extract0_users.entry(*src).or_default().push(uid);
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(u) = v {
                                only_extract0[u as usize] = false;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                only_extract0[u as usize] = false;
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
                if args.len() != 6 || !only_extract0[id as usize] {
                    continue;
                }
                if !extract0_users.contains_key(&id) {
                    continue;
                }
                if !matches!(args[3], V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)) {
                    continue;
                }
                if self.int_value(args[0]) != Some(139) || self.int_value(args[4]) != Some(1) {
                    continue;
                }
                let Some(align_i) = self.int_value(args[5]) else {
                    continue;
                };
                if align_i < 4 {
                    continue;
                }
                if !self.is_title_raw_srv_handle(args[1]) {
                    continue;
                }
                let Some((base, byte_off)) = self.decompose_byte_offset(args[2]) else {
                    continue;
                };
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
                    let mut by_off: HashMap<u32, Vec<usize>> = HashMap::new();
                    by_off.entry(seed.byte_off).or_default().push(i);
                    for j in (i + 1)..items.len() {
                        if used[j] {
                            continue;
                        }
                        if items[j].pos - seed.pos > MAX_WINDOW {
                            break;
                        }
                        by_off.entry(items[j].byte_off).or_default().push(j);
                    }
                    if by_off.len() < 2 {
                        continue;
                    }

                    // Expand left up to 3 dwords while keeping `seed.byte_off` in the 4-dword run.
                    let mut lo = seed.byte_off;
                    while lo >= 4
                        && by_off.contains_key(&(lo - 4))
                        && (seed.byte_off - (lo - 4)) / 4 < 3
                    {
                        lo -= 4;
                    }
                    let mut run_offs: Vec<u32> = Vec::with_capacity(4);
                    let mut cur = lo;
                    while run_offs.len() < 4 && by_off.contains_key(&cur) {
                        run_offs.push(cur);
                        cur = match cur.checked_add(4) {
                            Some(next) if i64::from(next) <= MAX_BYTE_OFF + 4 => next,
                            _ => break,
                        };
                    }
                    if run_offs.len() < 2 {
                        continue;
                    }

                    let mut run_indices: Vec<(u32, usize)> = Vec::new();
                    let mut first_pos = usize::MAX;
                    let mut min_align = u32::MAX;
                    for (lane, &off) in run_offs.iter().enumerate() {
                        for &idx in &by_off[&off] {
                            used[idx] = true;
                            first_pos = first_pos.min(items[idx].pos);
                            min_align = min_align.min(items[idx].align);
                            run_indices.push((lane as u32, idx));
                        }
                    }

                    let min_off = run_offs[0];
                    let min_item = items[by_off[&min_off][0]];
                    let mut pre_insts: Vec<u32> = Vec::new();

                    // Obtain an offset SSA value valid strictly before `first_pos`.
                    let load_off_v = match min_item.base {
                        None => self.i32(min_off),
                        Some(base_v) => {
                            let off_ready = match min_item.off_v {
                                V::Inst(oid) => def_in_block
                                    .get(&oid)
                                    .is_none_or(|&dpos| dpos < first_pos),
                                _ => true,
                            };
                            if off_ready {
                                min_item.off_v
                            } else if min_off == 0 {
                                base_v
                            } else {
                                let k = self.i32(min_off);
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

                    let mask_bits: u8 = match run_offs.len() {
                        2 => 3,
                        3 => 7,
                        4 => 15,
                        _ => unreachable!(),
                    };
                    let eff_align: u32 = if min_item.base.is_none() {
                        if run_offs.len() == 4 && min_off.is_multiple_of(16) {
                            16
                        } else if run_offs.len() >= 2 && min_off.is_multiple_of(8) {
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

                    for (lane, idx) in run_indices {
                        let old_id = items[idx].id;
                        if let Some(users) = extract0_users.get(&old_id) {
                            for &uid in users {
                                extract_rewrites.push((uid, new_load_id, lane));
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
}
