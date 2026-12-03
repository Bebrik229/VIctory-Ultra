//! Bit-exact Blackwell register-pressure and mesh-output passes over DXIL bitcode:
//!
//! 1. `fold_mesh_count_ranges`: unsigned interval propagation (`And`/`LShr`/`Add`/
//!    `UMin`/`Select`/`WaveReadLaneFirst`) that folds provably constant empty-meshlet
//!    checks and redundant `UMin(..., max)` clamps.
//! 2. `hoist_mesh_outputs`: hoists `dx.op.setMeshOutputCounts` (plus its pure/
//!    `WaveReadLaneFirst` count slice) up to the earliest safe dominating uniform
//!    block, then moves `dx.op.storeVertexOutput.*` calls (and their tiny unpack
//!    chains) directly into the vertex-computing spine immediately after each
//!    attribute is produced — eliminating dozens of live-out PHI registers held
//!    across 2,000+ instructions of vertex math.
//! 3. `sink_shader_inputs`: sinks `dx.op.attributeAtVertex.*` and `dx.op.loadInput.*`
//!    (`Attr::ReadNone`) down to the lowest common dominator block (outside deeper
//!    loops, and preserving post-dominance when feeding quad/wave ops) immediately
//!    before their first consumer.

use std::collections::{HashMap, HashSet};

use super::opt::{Effect, Tree, canonical_cmp, dominates, opposite};
use super::{Bin, Cast, Const, Inst, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};

fn for_each_operand_mut(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) | Op::VolatileLoad(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|(v, _)| f(v)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

fn rewrite_op(op: &Op, map: &HashMap<u32, V>) -> Op {
    let mut cloned = op.clone();
    for_each_operand_mut(&mut cloned, |v| {
        if let V::Inst(id) = *v
            && let Some(&rep) = map.get(&id)
        {
            *v = rep;
        }
    });
    cloned
}

/// Computes natural-loop nesting depth per block (0 = outside all loops).
fn loop_depths(m: &Module, tree: &Tree) -> Vec<u32> {
    let n = m.blocks.len();
    let mut depths = vec![0u32; n];
    let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
    for &b in &tree.order {
        for &s in successors(m.blocks[b].term).iter() {
            if dominates(&tree.idom, s, b) {
                latches_by_header.entry(s).or_default().push(b);
            }
        }
    }
    for (header, latches) in latches_by_header {
        let mut in_loop = vec![false; n];
        in_loop[header] = true;
        let mut work = Vec::new();
        for latch in latches {
            if !in_loop[latch] {
                in_loop[latch] = true;
                work.push(latch);
            }
        }
        while let Some(b) = work.pop() {
            for &p in &tree.preds[b] {
                if !in_loop[p] {
                    in_loop[p] = true;
                    work.push(p);
                }
            }
        }
        for b in 0..n {
            if in_loop[b] {
                depths[b] += 1;
            }
        }
    }
    depths
}

/// Returns `postdom[b] == true` iff every path from `b` to any `Term::Ret`
/// passes through `wall` (i.e. `wall` post-dominates `b`, assuming termination).
fn postdominated_by(m: &Module, tree: &Tree, wall: usize) -> Vec<bool> {
    let n = m.blocks.len();
    let mut can_bypass = vec![false; n];
    let mut work = Vec::new();
    for &b in &tree.order {
        if b != wall && matches!(m.blocks[b].term, Some(Term::Ret)) {
            can_bypass[b] = true;
            work.push(b);
        }
    }
    while let Some(b) = work.pop() {
        for &p in &tree.preds[b] {
            if p != wall && !can_bypass[p] {
                can_bypass[p] = true;
                work.push(p);
            }
        }
    }
    let mut out = vec![false; n];
    for &b in &tree.order {
        out[b] = !can_bypass[b];
    }
    out
}

fn dom_depths(tree: &Tree) -> Vec<u32> {
    let mut depth = vec![0u32; tree.idom.len()];
    for &b in &tree.order {
        if b != 0 && tree.idom[b] != usize::MAX {
            depth[b] = depth[tree.idom[b]] + 1;
        }
    }
    depth
}

fn lca_dom(idom: &[usize], depth: &[u32], mut a: usize, mut b: usize) -> usize {
    if a == usize::MAX || b == usize::MAX {
        return usize::MAX;
    }
    while depth[a] > depth[b] {
        a = idom[a];
        if a == usize::MAX {
            return usize::MAX;
        }
    }
    while depth[b] > depth[a] {
        b = idom[b];
        if b == usize::MAX {
            return usize::MAX;
        }
    }
    while a != b {
        a = idom[a];
        b = idom[b];
        if a == usize::MAX || b == usize::MAX {
            return usize::MAX;
        }
    }
    a
}

fn is_i32_ty(m: &Module, v: V) -> bool {
    m.types[m.type_of(v).0 as usize] == TypeDef::Int(32)
}

fn const_u32(m: &Module, v: V) -> Option<u32> {
    let V::Const(c) = v else { return None };
    let (ty, Const::Int(x)) = &m.consts[c as usize] else {
        return None;
    };
    (m.types[ty.0 as usize] == TypeDef::Int(32)).then_some(*x as u32)
}

fn is_mesh_output_call(name: &str) -> bool {
    name.starts_with("dx.op.storeVertexOutput")
        || name.starts_with("dx.op.storePrimitiveOutput")
        || name == "dx.op.emitIndices"
}

fn is_quad_or_wave_op(name: &str) -> bool {
    let short = name.strip_prefix("dx.op.").unwrap_or(name);
    short.starts_with("deriv")
        || short.starts_with("wave")
        || short.starts_with("quad")
        || short.starts_with("sample.")
        || short.starts_with("sampleBias")
        || short.starts_with("sampleCmp.")
        || short.starts_with("calculateLOD")
}

fn bool_equiv(m: &Module, a: V, b: V, same_polarity: bool) -> bool {
    if same_polarity && a == b {
        return true;
    }
    // Unwrap `xor(x, true)` on either side.
    if let V::Inst(ai) = a
        && let Op::Bin(Bin::Xor, x, y) = m.insts[ai as usize].op
    {
        if m.int_value(y) == Some(-1) {
            return bool_equiv(m, x, b, !same_polarity);
        }
        if m.int_value(x) == Some(-1) {
            return bool_equiv(m, y, b, !same_polarity);
        }
    }
    if let V::Inst(bi) = b
        && let Op::Bin(Bin::Xor, x, y) = m.insts[bi as usize].op
    {
        if m.int_value(y) == Some(-1) {
            return bool_equiv(m, a, x, !same_polarity);
        }
        if m.int_value(x) == Some(-1) {
            return bool_equiv(m, a, y, !same_polarity);
        }
    }
    if let (V::Inst(ai), V::Inst(bi)) = (a, b)
        && let (Op::Cmp(pa, xa, ya), Op::Cmp(pb, xb, yb)) =
            (m.insts[ai as usize].op.clone(), m.insts[bi as usize].op.clone())
    {
        let p_want = if same_polarity { pa } else { opposite(pa) };
        return canonical_cmp(p_want, xa, ya) == canonical_cmp(pb, xb, yb);
    }
    false
}

impl Module {
    /// Pass 1: unsigned + non-negative signed `[lo, hi]` interval propagation over
    /// `i32` values (with dominating `CondBr` narrowing, bounded/dead-backedge loop
    /// induction PHIs, and exact magic-multiply division/remainder under `opt_p8`)
    /// to fold provably constant empty-meshlet checks, branched LDS bounds checks,
    /// redundant `UMin`/`UMax` clamps, and constant `WaveReadLaneFirst`.
    pub(super) fn fold_mesh_count_ranges(
        &mut self,
        threads: Option<[u32; 3]>,
        opt_p7c: bool,
        opt_p8: bool,
        opt_p9: bool,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut ranges: Vec<(u32, u32)> = vec![(0, u32::MAX); self.insts.len()];
        let get_range = |m: &Module, ranges: &[(u32, u32)], v: V| -> (u32, u32) {
            if let Some(k) = const_u32(m, v) {
                return (k, k);
            }
            if let V::Inst(id) = v {
                return ranges[id as usize];
            }
            (0, u32::MAX)
        };
        let max_flat_tid = threads
            .and_then(|[x, y, z]| x.checked_mul(y)?.checked_mul(z))
            .filter(|&n| n > 0)
            .map(|n| n - 1);

        let mut replace: HashMap<u32, V> = HashMap::new();
        let resolve = |replace: &HashMap<u32, V>, mut v: V| -> V {
            for _ in 0..8 {
                if let V::Inst(id) = v
                    && let Some(&next) = replace.get(&id)
                {
                    v = next;
                } else {
                    break;
                }
            }
            v
        };

        let k_true = self.bool(true);
        let k_false = self.bool(false);
        let k_zero = self.i32(0);
        let bool_k = |m: &Module, v: V| -> Option<bool> {
            if v == k_true {
                return Some(true);
            }
            if v == k_false {
                return Some(false);
            }
            if m.types[m.type_of(v).0 as usize] == TypeDef::Int(1) {
                match m.int_value(v) {
                    Some(0) => Some(false),
                    Some(_) => Some(true),
                    None => None,
                }
            } else {
                None
            }
        };

        // Exact magic-multiply division metadata: `inst_id -> (dividend_v, mult_u64, total_shift)`
        // where `inst == floor((dividend as u64 * mult) / 2^total_shift)` for `dividend >= 0`.
        let mut magic_div: HashMap<u32, (V, u64, u32)> = HashMap::new();

        // Extract `CondBr` constraint `(v_id, is_signed, pred, k)` normalized so `v_id` is on LHS.
        let cmp_const_constraint = |m: &Module, cond: V, taken_true: bool| -> Option<(u32, u8, u32)> {
            let mut c = cond;
            let mut pol = taken_true;
            for _ in 0..4 {
                if let Some(inner) = m.is_bool_not_public(c) {
                    c = inner;
                    pol = !pol;
                } else {
                    break;
                }
            }
            let V::Inst(ci) = c else { return None };
            let Op::Cmp(p, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            if !is_i32_ty(m, lhs) || !is_i32_ty(m, rhs) {
                return None;
            }
            let eff_p = if pol { p } else { opposite(p) };
            match (lhs, const_u32(m, rhs), const_u32(m, lhs), rhs) {
                (V::Inst(vid), Some(k), None, _) => Some((vid, eff_p, k)),
                (_, None, Some(k), V::Inst(vid)) => {
                    let swapped = match eff_p {
                        pred::IULT => pred::IUGT,
                        pred::IULE => pred::IUGE,
                        pred::IUGT => pred::IULT,
                        pred::IUGE => pred::IULE,
                        pred::SLT => pred::SGT,
                        pred::SLE => pred::SGE,
                        pred::SGT => pred::SLT,
                        pred::SGE => pred::SLE,
                        pred::EQ | pred::NE => eff_p,
                        _ => return None,
                    };
                    Some((vid, swapped, k))
                }
                _ => None,
            }
        };

        // Convert `(pred, k)` on `v` into an unsigned interval `(lo, hi)` (returning `None`
        // when the constraint is empty or needs two disjoint unsigned intervals).
        let unsigned_interval_for = |p: u8, k: u32, cur_hi: u32| -> Option<(u32, u32)> {
            match p {
                pred::EQ => Some((k, k)),
                pred::IULT => k.checked_sub(1).map(|hi| (0, hi)),
                pred::IULE => Some((0, k)),
                pred::IUGT => k.checked_add(1).map(|lo| (lo, u32::MAX)),
                pred::IUGE => Some((k, u32::MAX)),
                pred::SGT if k < 0x7FFF_FFFF => Some((k + 1, 0x7FFF_FFFF)),
                pred::SGE if k <= 0x7FFF_FFFF => Some((k, 0x7FFF_FFFF)),
                pred::SLT if k <= 0x7FFF_FFFF && cur_hi <= 0x7FFF_FFFF => {
                    k.checked_sub(1).map(|hi| (0, hi))
                }
                pred::SLE if k <= 0x7FFF_FFFF && cur_hi <= 0x7FFF_FFFF => Some((0, k)),
                _ => None,
            }
        };

        // Collect all dominating edge guards `(cond, taken_true)` required to traverse `latch -> header`.
        let collect_latch_guards = |m: &Module, header: usize, latch: usize| -> Vec<(V, bool)> {
            let mut guards = Vec::new();
            if let Some(Term::CondBr(c, t, f)) = m.blocks[latch].term
                && (t == header) != (f == header)
            {
                guards.push((c, t == header));
            }
            let mut cur = latch;
            for _ in 0..16 {
                if cur == header || tree.preds[cur].len() != 1 {
                    break;
                }
                let pred_b = tree.preds[cur][0];
                if let Some(Term::CondBr(c, t, f)) = m.blocks[pred_b].term
                    && (t == cur) != (f == cur)
                {
                    guards.push((c, t == cur));
                }
                if pred_b == header {
                    break;
                }
                cur = pred_b;
            }
            guards
        };

        enum Step {
            Enter(usize),
            Leave(Option<(u32, (u32, u32))>),
        }
        let mut stack = vec![Step::Enter(0)];

        while let Some(step) = stack.pop() {
            let b = match step {
                Step::Leave(saved) => {
                    if let Some((vid, prev)) = saved {
                        ranges[vid as usize] = prev;
                    }
                    continue;
                }
                Step::Enter(b) => b,
            };

            let mut saved_range: Option<(u32, (u32, u32))> = None;
            if opt_p8
                && tree.preds[b].len() == 1
                && let Some(Term::CondBr(cond, t, f)) = self.blocks[tree.preds[b][0]].term
                && t != f
                && (t == b || f == b)
                && let Some((vid, p, k)) = cmp_const_constraint(self, cond, t == b)
            {
                let cur = ranges[vid as usize];
                if let Some((glo, ghi)) = unsigned_interval_for(p, k, cur.1) {
                    let nlo = cur.0.max(glo);
                    let nhi = cur.1.min(ghi);
                    if nlo <= nhi && (nlo, nhi) != cur {
                        saved_range = Some((vid, cur));
                        ranges[vid as usize] = (nlo, nhi);
                    }
                }
            }

            if opt_p8 && !self.blocks[b].phis.is_empty() {
                let is_loop_hdr = tree.preds[b].iter().any(|&p| dominates(&tree.idom, b, p));
                if !is_loop_hdr {
                    for &pid in &self.blocks[b].phis {
                        if self.types[self.insts[pid as usize].ty.0 as usize] != TypeDef::Int(32) {
                            continue;
                        }
                        if let Op::Phi(ref inc) = self.insts[pid as usize].op
                            && !inc.is_empty()
                        {
                            let mut lo = u32::MAX;
                            let mut hi = 0u32;
                            for &(arg, _) in inc {
                                let (alo, ahi) = get_range(self, &ranges, resolve(&replace, arg));
                                lo = lo.min(alo);
                                hi = hi.max(ahi);
                            }
                            if lo <= hi {
                                ranges[pid as usize] = (lo, hi);
                            }
                        }
                    }
                } else if tree.preds[b].len() == 2 {
                    let (p0, p1) = (tree.preds[b][0], tree.preds[b][1]);
                    let pair = if dominates(&tree.idom, b, p1) && !dominates(&tree.idom, b, p0) {
                        Some((p0, p1))
                    } else if dominates(&tree.idom, b, p0) && !dominates(&tree.idom, b, p1) {
                        Some((p1, p0))
                    } else {
                        None
                    };
                    if let Some((pre, latch)) = pair {
                        let guards = collect_latch_guards(self, b, latch);
                        for &pid in &self.blocks[b].phis {
                            if self.types[self.insts[pid as usize].ty.0 as usize]
                                != TypeDef::Int(32)
                            {
                                continue;
                            }
                            let Op::Phi(ref inc) = self.insts[pid as usize].op else {
                                continue;
                            };
                            if inc.len() != 2 {
                                continue;
                            }
                            let (Some(&(init_v, _)), Some(&(next_v, _))) = (
                                inc.iter().find(|&&(_, pr)| pr == pre),
                                inc.iter().find(|&&(_, pr)| pr == latch),
                            ) else {
                                continue;
                            };
                            let (ilo, ihi) = get_range(self, &ranges, resolve(&replace, init_v));
                            let mut deduced: Option<(u32, u32)> = None;

                            // Case A: dead backedge induction — entry range is disjoint from
                            // the backedge's required range on `pid`, so iter 0 never loops.
                            for &(gcond, gpol) in &guards {
                                if let Some((vid, gp, gk)) = cmp_const_constraint(self, gcond, gpol)
                                    && vid == pid
                                    && let Some((glo, ghi)) = unsigned_interval_for(gp, gk, ihi)
                                    && (ihi < glo || ghi < ilo)
                                {
                                    deduced = Some((ilo, ihi));
                                    break;
                                }
                            }

                            // Case B: bounded monotone induction `next = pid + step` (`step > 0`)
                            // guarded on `latch` by `next <= K` (unsigned or non-negative signed).
                            if deduced.is_none()
                                && let V::Inst(next_id) = next_v
                                && let Op::Bin(Bin::Add, a, b_op) = self.insts[next_id as usize].op
                            {
                                let step = if a == V::Inst(pid) {
                                    const_u32(self, b_op)
                                } else if b_op == V::Inst(pid) {
                                    const_u32(self, a)
                                } else {
                                    None
                                };
                                if let Some(step) = step
                                    && step > 0
                                    && step <= 0x7FFF_FFFF
                                {
                                    for &(gcond, gpol) in &guards {
                                        let Some((vid, gp, gk)) =
                                            cmp_const_constraint(self, gcond, gpol)
                                        else {
                                            continue;
                                        };
                                        if vid == next_id {
                                            let ub = match gp {
                                                pred::IULT => gk.checked_sub(1).map(|k| (k, false)),
                                                pred::IULE => Some((gk, false)),
                                                pred::SLT if gk <= 0x7FFF_FFFF => {
                                                    gk.checked_sub(1).map(|k| (k, true))
                                                }
                                                pred::SLE if gk <= 0x7FFF_FFFF => Some((gk, true)),
                                                _ => None,
                                            };
                                            if let Some((k_ub, signed_cmp)) = ub {
                                                let max_limit =
                                                    if signed_cmp { 0x7FFF_FFFF } else { u32::MAX };
                                                if ihi <= k_ub
                                                    && k_ub
                                                        .checked_add(step)
                                                        .is_some_and(|s| s <= max_limit)
                                                {
                                                    deduced = Some((ilo, k_ub));
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if let Some(r) = deduced {
                                ranges[pid as usize] = r;
                            }
                        }
                    }
                }
            }

            for &id in &self.blocks[b].body {
                let op = self.insts[id as usize].op.clone();
                let ty = self.insts[id as usize].ty;
                let is_i32 = self.types[ty.0 as usize] == TypeDef::Int(32);
                let is_i1 = self.types[ty.0 as usize] == TypeDef::Int(1);
                match op {
                    Op::Bin(bin, a, b_op) if is_i1 => {
                        let a = resolve(&replace, a);
                        let b_op = resolve(&replace, b_op);
                        let (ba, bb) = (bool_k(self, a), bool_k(self, b_op));
                        let folded = match bin {
                            Bin::Or => match (ba, bb) {
                                (Some(true), _) | (_, Some(true)) => Some(k_true),
                                (Some(false), _) => Some(b_op),
                                (_, Some(false)) => Some(a),
                                _ => None,
                            },
                            Bin::And => match (ba, bb) {
                                (Some(false), _) | (_, Some(false)) => Some(k_false),
                                (Some(true), _) => Some(b_op),
                                (_, Some(true)) => Some(a),
                                _ => None,
                            },
                            Bin::Xor => match (ba, bb) {
                                (Some(x), Some(y)) => Some(if x ^ y { k_true } else { k_false }),
                                (Some(false), _) => Some(b_op),
                                (_, Some(false)) => Some(a),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(v) = folded {
                            replace.insert(id, v);
                        }
                    }
                    Op::Cast(Cast::Trunc, V::Inst(src_id)) if opt_p8 && is_i32 => {
                        // Recognize magic-multiply high-word extraction:
                        // `trunc(lshr/ashr(mul(sext/zext(x), M), 32) to i32)` for `x >= 0`.
                        if let Op::Bin(Bin::LShr | Bin::AShr, V::Inst(mul_id), sh_v) =
                            self.insts[src_id as usize].op
                            && self.int_k(sh_v).is_some_and(|(_, s)| s == 32)
                            && let Op::Bin(Bin::Mul, ma, mb) = self.insts[mul_id as usize].op
                        {
                            let pair = match (self.int_k(ma), self.int_k(mb)) {
                                (Some((_, m)), None) => Some((m, mb)),
                                (None, Some((_, m))) => Some((m, ma)),
                                _ => None,
                            };
                            if let Some((mult, V::Inst(ext_id))) = pair
                                && mult > 0
                                && mult <= u64::from(u32::MAX)
                                && let Op::Cast(ck @ (Cast::SExt | Cast::ZExt), x_raw) =
                                    self.insts[ext_id as usize].op
                                && is_i32_ty(self, x_raw)
                            {
                                let x = resolve(&replace, x_raw);
                                let (xlo, xhi) = get_range(self, &ranges, x);
                                if ck == Cast::ZExt || xhi <= 0x7FFF_FFFF {
                                    let qlo = ((u64::from(xlo) * mult) >> 32) as u32;
                                    let qhi = ((u64::from(xhi) * mult) >> 32) as u32;
                                    ranges[id as usize] = (qlo, qhi);
                                    magic_div.insert(id, (x, mult, 32));
                                }
                            }
                        }
                    }
                    Op::Bin(bin, a, b_op) if is_i32 => {
                        let a = resolve(&replace, a);
                        let b_op = resolve(&replace, b_op);
                        let (alo, ahi) = get_range(self, &ranges, a);
                        let (blo, bhi) = get_range(self, &ranges, b_op);
                        ranges[id as usize] = match bin {
                            Bin::And => {
                                if opt_p7c {
                                    if let Some(mask) = const_u32(self, b_op) {
                                        let tz = mask.trailing_zeros();
                                        if mask == 0 || (tz > 0 && tz < 32 && ahi < (1u32 << tz)) {
                                            replace.insert(id, k_zero);
                                            (0, 0)
                                        } else if (mask & mask.wrapping_add(1)) == 0 && ahi <= mask {
                                            replace.insert(id, a);
                                            (alo, ahi)
                                        } else {
                                            (0, ahi.min(mask))
                                        }
                                    } else if let Some(mask) = const_u32(self, a) {
                                        let tz = mask.trailing_zeros();
                                        if mask == 0 || (tz > 0 && tz < 32 && bhi < (1u32 << tz)) {
                                            replace.insert(id, k_zero);
                                            (0, 0)
                                        } else if (mask & mask.wrapping_add(1)) == 0 && bhi <= mask {
                                            replace.insert(id, b_op);
                                            (blo, bhi)
                                        } else {
                                            (0, bhi.min(mask))
                                        }
                                    } else {
                                        (0, ahi.min(bhi))
                                    }
                                } else {
                                    (0, ahi.min(bhi))
                                }
                            }
                            Bin::Add => {
                                if opt_p8 && const_u32(self, b_op) == Some(0) {
                                    replace.insert(id, a);
                                    if let V::Inst(ai) = a
                                        && let Some(&md) = magic_div.get(&ai)
                                    {
                                        magic_div.insert(id, md);
                                    }
                                    (alo, ahi)
                                } else if opt_p8 && const_u32(self, a) == Some(0) {
                                    replace.insert(id, b_op);
                                    if let V::Inst(bi) = b_op
                                        && let Some(&md) = magic_div.get(&bi)
                                    {
                                        magic_div.insert(id, md);
                                    }
                                    (blo, bhi)
                                } else {
                                    match (alo.checked_add(blo), ahi.checked_add(bhi)) {
                                        (Some(lo), Some(hi)) => (lo, hi),
                                        _ => (0, u32::MAX),
                                    }
                                }
                            }
                            Bin::Sub if opt_p8 => {
                                // Check exact magic-division remainder `x - (q * C)` -> `[0, C - 1]`.
                                let mut rem_range = None;
                                if let Some((q_id, c_div)) = linear_scale_u32(self, b_op, 3)
                                    && c_div >= 2
                                    && let Some(&(mx, mult, sh)) = magic_div.get(&q_id)
                                    && mx == a
                                    && ahi <= 0x7FFF_FFFF
                                    && sh < 64
                                {
                                    let denom = 1u128 << sh;
                                    let prod = u128::from(mult) * u128::from(c_div);
                                    if prod >= denom
                                        && (prod - denom).saturating_mul(u128::from(ahi)) < denom
                                    {
                                        rem_range = Some((0, (c_div - 1).min(ahi)));
                                    }
                                }
                                if let Some(r) = rem_range {
                                    r
                                } else if alo >= bhi {
                                    (alo - bhi, ahi - blo)
                                } else {
                                    (0, u32::MAX)
                                }
                            }
                            Bin::Mul if opt_p8 => match (alo.checked_mul(blo), ahi.checked_mul(bhi))
                            {
                                (Some(lo), Some(hi)) => (lo, hi),
                                _ => (0, u32::MAX),
                            },
                            Bin::LShr => match const_u32(self, b_op) {
                                Some(s) if s < 32 => {
                                    let r = (alo >> s, ahi >> s);
                                    if opt_p8 && r == (0, 0) {
                                        replace.insert(id, k_zero);
                                    }
                                    if opt_p8
                                        && let V::Inst(ai) = a
                                        && let Some(&(mx, mult, sh)) = magic_div.get(&ai)
                                        && sh + s < 64
                                    {
                                        magic_div.insert(id, (mx, mult, sh + s));
                                    }
                                    r
                                }
                                _ => (0, ahi),
                            },
                            Bin::AShr if opt_p8 => match const_u32(self, b_op) {
                                Some(s) if s < 32 && ahi <= 0x7FFF_FFFF => {
                                    let r = (alo >> s, ahi >> s);
                                    if r == (0, 0) {
                                        replace.insert(id, k_zero);
                                    }
                                    if let V::Inst(ai) = a
                                        && let Some(&(mx, mult, sh)) = magic_div.get(&ai)
                                        && sh + s < 64
                                    {
                                        magic_div.insert(id, (mx, mult, sh + s));
                                    }
                                    r
                                }
                                _ => (0, u32::MAX),
                            },
                            Bin::Shl => match const_u32(self, b_op) {
                                Some(s) if s < 32 && (u64::from(ahi) << s) <= u64::from(u32::MAX) => {
                                    (alo << s, ahi << s)
                                }
                                _ => (0, u32::MAX),
                            },
                            Bin::Or => {
                                let max_bits = ahi | bhi;
                                let hi = if max_bits == 0 {
                                    0
                                } else {
                                    u32::MAX >> max_bits.leading_zeros()
                                };
                                (alo.max(blo), hi)
                            }
                            _ => (0, u32::MAX),
                        };
                    }
                    Op::Select(cond, a, b_op) => {
                        let cond = resolve(&replace, cond);
                        let a = resolve(&replace, a);
                        let b_op = resolve(&replace, b_op);
                        match bool_k(self, cond) {
                            Some(true) => {
                                replace.insert(id, a);
                                if is_i32 {
                                    ranges[id as usize] = get_range(self, &ranges, a);
                                }
                            }
                            Some(false) => {
                                replace.insert(id, b_op);
                                if is_i32 {
                                    ranges[id as usize] = get_range(self, &ranges, b_op);
                                }
                            }
                            None if is_i32 => {
                                let (alo, ahi) = get_range(self, &ranges, a);
                                let (blo, bhi) = get_range(self, &ranges, b_op);
                                ranges[id as usize] = (alo.min(blo), ahi.max(bhi));
                            }
                            None => {}
                        }
                    }
                    Op::Call(f, ref args) => {
                        let fname = self.funcs[f as usize].name.as_str();
                        if fname == "dx.op.flattenedThreadIdInGroup.i32"
                            && let Some(hi) = max_flat_tid
                        {
                            ranges[id as usize] = (0, hi);
                        } else if opt_p7c
                            && fname == "dx.op.threadIdInGroup.i32"
                            && args.len() == 2
                            && let (Some(th), Some(axis)) = (threads, const_u32(self, args[1]))
                            && (axis as usize) < 3
                            && th[axis as usize] > 0
                        {
                            ranges[id as usize] = (0, th[axis as usize] - 1);
                        } else if opt_p7c && fname == "dx.op.waveGetLaneIndex" {
                            let max_lane = max_flat_tid.map_or(63, |m| m.min(63));
                            ranges[id as usize] = (0, max_lane);
                        } else if opt_p9 && fname == "dx.op.legacyF32ToF16" {
                            ranges[id as usize] = (0, 0xFFFF);
                        } else if fname == "dx.op.waveReadLaneFirst.i32" && args.len() == 2 {
                            let arg = resolve(&replace, args[1]);
                            // Only fold a dynamically-computed input that just collapsed to a constant
                            // (e.g. an always-false meshlet check). Preserve literal `WaveReadLaneFirst(-1)`
                            // barriers intentionally emitted by `lds_subtract` to prevent NVIDIA's DXIL
                            // compiler from collapsing `x * -1` into `atomicrmw add (0 - x)` (`E_OUTOFMEMORY`).
                            if arg != args[1] && matches!(arg, V::Const(_)) {
                                replace.insert(id, arg);
                            }
                            ranges[id as usize] = get_range(self, &ranges, arg);
                        } else if fname == "dx.op.binary.i32" && args.len() == 3 {
                            let opcode = const_u32(self, args[0]);
                            let a = resolve(&replace, args[1]);
                            let b_op = resolve(&replace, args[2]);
                            let (alo, ahi) = get_range(self, &ranges, a);
                            let (blo, bhi) = get_range(self, &ranges, b_op);
                            if opcode == Some(40) {
                                // UMin
                                ranges[id as usize] = (alo.min(blo), ahi.min(bhi));
                                if ahi <= blo {
                                    replace.insert(id, a);
                                } else if bhi <= alo {
                                    replace.insert(id, b_op);
                                }
                            } else if opcode == Some(39) {
                                // UMax
                                ranges[id as usize] = (alo.max(blo), ahi.max(bhi));
                                if alo >= bhi {
                                    replace.insert(id, a);
                                } else if blo >= ahi {
                                    replace.insert(id, b_op);
                                }
                            }
                        }
                    }
                    Op::Cmp(p, a, b_op) if is_i32_ty(self, a) && is_i32_ty(self, b_op) => {
                        let a = resolve(&replace, a);
                        let b_op = resolve(&replace, b_op);
                        let (alo, ahi) = get_range(self, &ranges, a);
                        let (blo, bhi) = get_range(self, &ranges, b_op);
                        let signed_iv = |lo: u32, hi: u32| -> Option<(i32, i32)> {
                            if hi <= 0x7FFF_FFFF || lo >= 0x8000_0000 {
                                Some((lo as i32, hi as i32))
                            } else {
                                None
                            }
                        };
                        let folded = match p {
                            pred::EQ => {
                                if ahi < blo || bhi < alo {
                                    Some(false)
                                } else if alo == ahi && blo == bhi && alo == blo {
                                    Some(true)
                                } else {
                                    None
                                }
                            }
                            pred::NE => {
                                if ahi < blo || bhi < alo {
                                    Some(true)
                                } else if alo == ahi && blo == bhi && alo == blo {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            pred::IULT => {
                                if ahi < blo {
                                    Some(true)
                                } else if alo >= bhi {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            pred::IULE => {
                                if ahi <= blo {
                                    Some(true)
                                } else if alo > bhi {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            pred::IUGT => {
                                if alo > bhi {
                                    Some(true)
                                } else if ahi <= blo {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            pred::IUGE => {
                                if alo >= bhi {
                                    Some(true)
                                } else if ahi < blo {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            pred::SLT | pred::SLE | pred::SGT | pred::SGE if opt_p8 => {
                                if let (Some((salo, sahi)), Some((sblo, sbhi))) =
                                    (signed_iv(alo, ahi), signed_iv(blo, bhi))
                                {
                                    match p {
                                        pred::SLT => {
                                            if sahi < sblo {
                                                Some(true)
                                            } else if salo >= sbhi {
                                                Some(false)
                                            } else {
                                                None
                                            }
                                        }
                                        pred::SLE => {
                                            if sahi <= sblo {
                                                Some(true)
                                            } else if salo > sbhi {
                                                Some(false)
                                            } else {
                                                None
                                            }
                                        }
                                        pred::SGT => {
                                            if salo > sbhi {
                                                Some(true)
                                            } else if sahi <= sblo {
                                                Some(false)
                                            } else {
                                                None
                                            }
                                        }
                                        _ => {
                                            if salo >= sbhi {
                                                Some(true)
                                            } else if sahi < sblo {
                                                Some(false)
                                            } else {
                                                None
                                            }
                                        }
                                    }
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(val) = folded {
                            replace.insert(id, if val { k_true } else { k_false });
                        }
                    }
                    _ => {}
                }
            }

            stack.push(Step::Leave(saved_range));
            for &child in tree.children[b].iter().rev() {
                stack.push(Step::Enter(child));
            }
        }

        if replace.is_empty() {
            return false;
        }
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                    *v = resolve(&replace, *v);
                });
            }
            if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term {
                *cond = resolve(&replace, *cond);
            }
        }
        true
    }

    /// Pass 2: hoists `dx.op.setMeshOutputCounts` to the earliest safe uniform
    /// dominating block, then hoists `dx.op.storeVertexOutput.*` into the vertex
    /// computation spine immediately after each attribute's definition.
    pub(super) fn hoist_mesh_outputs(&mut self) -> bool {
        let mut changed = self.hoist_set_mesh_output_counts();
        changed |= self.hoist_store_vertex_outputs();
        changed
    }

    fn hoist_set_mesh_output_counts(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let depths = loop_depths(self, &tree);

        let mut set_calls: Vec<(usize, u32)> = Vec::new();
        let mut output_blocks: Vec<usize> = Vec::new();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                def_block[id as usize] = b;
            }
            for &id in &self.blocks[b].body {
                def_block[id as usize] = b;
                if let Op::Call(f, _) = self.insts[id as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.setMeshOutputCounts" {
                        set_calls.push((b, id));
                    } else if is_mesh_output_call(name) {
                        output_blocks.push(b);
                    }
                }
            }
        }
        let [(b_set, inst_set)] = set_calls[..] else {
            return false;
        };
        let Op::Call(_, args) = self.insts[inst_set as usize].op.clone() else {
            return false;
        };
        if args.len() < 3 {
            return false;
        }

        // Collect backward hoistable slice of `(v_out, p_out)` and its non-hoistable leaves.
        let is_hoistable = |id: u32| -> bool {
            match self.insts[id as usize].op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Call(f, _) => {
                    effects[f as usize] == Effect::Pure
                        || self.funcs[f as usize]
                            .name
                            .starts_with("dx.op.waveReadLaneFirst")
                }
                _ => false,
            }
        };

        let mut slice: HashSet<u32> = HashSet::new();
        let mut leaves: Vec<u32> = Vec::new();
        let mut uses_wave_op = false;
        let mut stack: Vec<V> = vec![args[1], args[2]];
        let mut visited: HashSet<u32> = HashSet::new();
        while let Some(v) = stack.pop() {
            let V::Inst(id) = v else { continue };
            if !visited.insert(id) {
                continue;
            }
            if def_block[id as usize] == usize::MAX {
                return false;
            }
            if is_hoistable(id) {
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && self.funcs[f as usize]
                        .name
                        .starts_with("dx.op.waveReadLaneFirst")
                {
                    uses_wave_op = true;
                }
                slice.insert(id);
                for_each_operand(&self.insts[id as usize].op, |op_v| stack.push(op_v));
            } else {
                leaves.push(id);
            }
        }

        let postdom_set = postdominated_by(self, &tree, b_set);

        // Walk UP `b_set`'s dominator chain to find the earliest valid target block.
        let mut best: Option<usize> = None;
        let mut cur = tree.idom[b_set];
        while cur != usize::MAX {
            let leaves_ok = leaves
                .iter()
                .all(|&u| dominates(&tree.idom, def_block[u as usize], cur));
            if !leaves_ok {
                break;
            }
            let no_prior_output = output_blocks
                .iter()
                .all(|&ob| ob != cur && !dominates(&tree.idom, ob, cur));
            let wave_ok = !uses_wave_op || postdominated_by(self, &tree, cur)[0];
            if depths[cur] == 0 && postdom_set[cur] && no_prior_output && wave_ok {
                best = Some(cur);
            }
            if cur == 0 {
                break;
            }
            cur = tree.idom[cur];
        }

        let Some(b_target) = best else {
            return false;
        };

        // Collect instructions to move in valid RPO + body order (strictly preserving SSA order).
        let mut move_set: HashSet<u32> = HashSet::new();
        for &id in &slice {
            if !dominates(&tree.idom, def_block[id as usize], b_target) {
                move_set.insert(id);
            }
        }
        move_set.insert(inst_set);

        let mut ordered_moves: Vec<u32> = Vec::with_capacity(move_set.len());
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                if move_set.contains(&id) {
                    ordered_moves.push(id);
                }
            }
        }
        for &b in &tree.order {
            self.blocks[b].body.retain(|id| !move_set.contains(id));
        }
        self.blocks[b_target].body.extend(ordered_moves);
        true
    }

    fn hoist_store_vertex_outputs(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let ldepths = loop_depths(self, &tree);
        let ddepths = dom_depths(&tree);

        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut b_set: Option<usize> = None;
        let mut exp_blocks: HashSet<usize> = HashSet::new();
        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                def_block[id as usize] = b;
            }
            for &id in &self.blocks[b].body {
                def_block[id as usize] = b;
                if let Op::Call(f, _) = self.insts[id as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.setMeshOutputCounts" {
                        b_set = Some(b);
                    } else if name.starts_with("dx.op.storeVertexOutput") {
                        exp_blocks.insert(b);
                    }
                }
            }
        }
        let Some(b_set) = b_set else {
            return false;
        };
        if exp_blocks.len() != 1 {
            return false;
        }
        let b_exp = *exp_blocks.iter().next().expect("checked");
        if !self.blocks[b_exp].phis.is_empty() || tree.preds[b_exp].len() != 1 {
            return false;
        }
        // `b_exp` must contain only `storeVertexOutput` calls and pure value ops.
        let b_exp_clean = self.blocks[b_exp].body.iter().all(|&id| match self.insts[id as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                effects[f as usize] == Effect::Pure
                    || self.funcs[f as usize]
                        .name
                        .starts_with("dx.op.storeVertexOutput")
            }
            _ => false,
        });
        if !b_exp_clean {
            return false;
        }
        let b_guard = tree.preds[b_exp][0];
        let Some(Term::CondBr(guard_val, gt, gf)) = self.blocks[b_guard].term else {
            return false;
        };
        if gt == gf || (gt != b_exp && gf != b_exp) {
            return false;
        }
        let exp_when_guard_true = gt == b_exp;

        // Find a vertex-computation diamond `(b_branch -> b_vtx_entry..b_vtx_exit & b_skip -> b_join)`
        // dominated by `b_set` whose condition exactly matches `b_guard -> b_exp`.
        let mut match_diamond = None;
        for &b_branch in &tree.order {
            if !dominates(&tree.idom, b_set, b_branch) || ldepths[b_branch] != 0 {
                continue;
            }
            let Some(Term::CondBr(cond_vtx, t_blk, f_blk)) = self.blocks[b_branch].term else {
                continue;
            };
            if t_blk == f_blk {
                continue;
            }
            for (b_vtx_entry, b_skip, vtx_when_cond_true) in
                [(t_blk, f_blk, true), (f_blk, t_blk, false)]
            {
                let same_pol = exp_when_guard_true == vtx_when_cond_true;
                if !bool_equiv(self, guard_val, cond_vtx, same_pol) {
                    continue;
                }
                if tree.preds[b_vtx_entry] != [b_branch] || ldepths[b_vtx_entry] != 0 {
                    continue;
                }
                let (b_join, b_skip_pred) = if tree.preds[b_skip] == [b_branch]
                    && self.blocks[b_skip].phis.is_empty()
                    && self.blocks[b_skip].body.is_empty()
                    && let Some(Term::Br(j)) = self.blocks[b_skip].term
                {
                    (j, b_skip)
                } else if tree.preds[b_skip].len() == 2 && tree.preds[b_skip].contains(&b_branch) {
                    (b_skip, b_branch)
                } else {
                    continue;
                };
                if tree.preds[b_join].len() != 2 || self.blocks[b_join].phis.is_empty() {
                    continue;
                }
                let Some(&b_vtx_exit) = tree.preds[b_join].iter().find(|&&p| p != b_skip_pred)
                else {
                    continue;
                };
                if !dominates(&tree.idom, b_vtx_entry, b_vtx_exit)
                    || ldepths[b_vtx_exit] != 0
                    || !dominates(&tree.idom, b_join, b_guard)
                {
                    continue;
                }
                if !postdominated_by(self, &tree, b_vtx_exit)[b_vtx_entry]
                    || !postdominated_by(self, &tree, b_guard)[b_join]
                {
                    continue;
                }
                match_diamond = Some((b_vtx_entry, b_vtx_exit, b_join));
                break;
            }
            if match_diamond.is_some() {
                break;
            }
        }

        let Some((b_vtx_entry, b_vtx_exit, b_join)) = match_diamond else {
            return false;
        };

        // Map `b_join` PHIs to their incoming value from `b_vtx_exit`.
        let mut phi_map: HashMap<u32, V> = HashMap::new();
        for &phi_id in &self.blocks[b_join].phis {
            if let Op::Phi(ref inc) = self.insts[phi_id as usize].op
                && let Some(&(val, _)) = inc.iter().find(|&&(_, pred_b)| pred_b == b_vtx_exit)
            {
                phi_map.insert(phi_id, val);
            }
        }

        let b_exp_insts: HashSet<u32> = self.blocks[b_exp].body.iter().copied().collect();
        let mut b_exp_pos: HashMap<u32, usize> = HashMap::new();
        for (pos, &id) in self.blocks[b_exp].body.iter().enumerate() {
            b_exp_pos.insert(id, pos);
        }

        // Index body positions for blocks on the vertex spine so we can place right after producer.
        let mut spine_pos: HashMap<u32, usize> = HashMap::new();
        for &b in &tree.order {
            if dominates(&tree.idom, b_vtx_entry, b)
                && dominates(&tree.idom, b, b_vtx_exit)
                && ldepths[b] == 0
            {
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    spine_pos.insert(id, pos);
                }
            }
        }

        // Collect per-store hoist plans: `(target_block, anchor_inst_in_body_or_none, new_inst_ids)`.
        struct Placement {
            block: usize,
            after_inst: Option<u32>,
            insts: Vec<u32>,
        }
        let mut placements: Vec<Placement> = Vec::new();
        let mut moved_stores: HashSet<u32> = HashSet::new();

        let exp_body = self.blocks[b_exp].body.clone();
        for &store_id in &exp_body {
            let Op::Call(f, ref args) = self.insts[store_id as usize].op else {
                continue;
            };
            if !self.funcs[f as usize]
                .name
                .starts_with("dx.op.storeVertexOutput")
                || args.len() < 6
            {
                continue;
            }
            // Verify `row_idx` (args[2]) and `vtx_idx` (args[5]) dominate `b_vtx_entry`.
            let dom_entry = |v: V| -> bool {
                match v {
                    V::Inst(id) => dominates(&tree.idom, def_block[id as usize], b_vtx_entry),
                    _ => true,
                }
            };
            if !dom_entry(args[2]) || !dom_entry(args[5]) {
                continue;
            }

            // Collect intra-`b_exp` pure unpack chain feeding `args[4]` (value).
            let mut local_chain: Vec<u32> = Vec::new();
            let mut seen_local: HashSet<u32> = HashSet::new();
            let mut ext_operands: Vec<V> = Vec::new();
            let mut work: Vec<V> = vec![args[4]];
            let mut ok = true;
            while let Some(v) = work.pop() {
                let V::Inst(id) = v else { continue };
                if b_exp_insts.contains(&id) {
                    if seen_local.insert(id) {
                        local_chain.push(id);
                        for_each_operand(&self.insts[id as usize].op, |op_v| work.push(op_v));
                    }
                } else if let Some(&v_real) = phi_map.get(&id) {
                    ext_operands.push(v_real);
                } else if dominates(&tree.idom, def_block[id as usize], b_vtx_entry) {
                    ext_operands.push(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            local_chain.sort_by_key(|id| b_exp_pos[id]);

            // Choose earliest safe spine placement where all `ext_operands` are available.
            let mut place_block = b_vtx_entry;
            let mut place_depth = ddepths[b_vtx_entry];
            let mut place_after: Option<u32> = None;
            let mut place_pos: usize = 0;

            for &ext in &ext_operands {
                let V::Inst(did) = ext else { continue };
                let db = def_block[did as usize];
                if db == usize::MAX {
                    ok = false;
                    break;
                }
                let (cand_b, cand_after) = if dominates(&tree.idom, b_vtx_entry, db)
                    && dominates(&tree.idom, db, b_vtx_exit)
                    && ldepths[db] == 0
                {
                    let after = spine_pos.contains_key(&did).then_some(did);
                    (db, after)
                } else if dominates(&tree.idom, db, b_vtx_entry) {
                    (b_vtx_entry, None)
                } else if dominates(&tree.idom, db, b_vtx_exit) {
                    // Defined in a loop dominating `b_vtx_exit`: place at end of `b_vtx_exit`.
                    (b_vtx_exit, None)
                } else {
                    ok = false;
                    break;
                };
                let cand_d = ddepths[cand_b];
                if cand_d > place_depth {
                    place_block = cand_b;
                    place_depth = cand_d;
                    place_after = cand_after;
                    place_pos = cand_after.map_or(0, |a| spine_pos[&a] + 1);
                } else if cand_d == place_depth && cand_b == place_block {
                    if let Some(a) = cand_after {
                        let p = spine_pos[&a] + 1;
                        if place_after.is_none() || p > place_pos {
                            place_after = Some(a);
                            place_pos = p;
                        }
                    }
                }
            }
            if !ok {
                continue;
            }

            // Clone `local_chain` + `store_id` with remapped `b_join` PHIs.
            let mut remap = phi_map.clone();
            let mut new_insts = Vec::with_capacity(local_chain.len() + 1);
            for &lid in &local_chain {
                let ty = self.insts[lid as usize].ty;
                let op = rewrite_op(&self.insts[lid as usize].op, &remap);
                let new_id = self.insts.len() as u32;
                self.insts.push(Inst { ty, op });
                remap.insert(lid, V::Inst(new_id));
                new_insts.push(new_id);
            }
            let store_ty = self.insts[store_id as usize].ty;
            let store_op = rewrite_op(&self.insts[store_id as usize].op, &remap);
            let new_store = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: store_ty,
                op: store_op,
            });
            new_insts.push(new_store);

            placements.push(Placement {
                block: place_block,
                after_inst: place_after,
                insts: new_insts,
            });
            moved_stores.insert(store_id);
        }

        if moved_stores.is_empty() {
            return false;
        }

        // Remove moved stores from `b_exp` and splice cloned chains into each target block.
        self.blocks[b_exp]
            .body
            .retain(|id| !moved_stores.contains(id));

        let mut by_block: HashMap<usize, Vec<(Option<u32>, Vec<u32>)>> = HashMap::new();
        for p in placements {
            by_block
                .entry(p.block)
                .or_default()
                .push((p.after_inst, p.insts));
        }
        for (blk, items) in by_block {
            let mut at_start: Vec<u32> = Vec::new();
            let mut at_end: Vec<u32> = Vec::new();
            let mut after_map: HashMap<u32, Vec<u32>> = HashMap::new();
            for (after, insts) in items {
                match after {
                    Some(a) => after_map.entry(a).or_default().extend(insts),
                    None if blk == b_vtx_exit => at_end.extend(insts),
                    None => at_start.extend(insts),
                }
            }
            let old = std::mem::take(&mut self.blocks[blk].body);
            let mut rebuilt = Vec::with_capacity(old.len() + at_start.len() + at_end.len() + 32);
            rebuilt.extend(at_start);
            for id in old {
                rebuilt.push(id);
                if let Some(extra) = after_map.remove(&id) {
                    rebuilt.extend(extra);
                }
            }
            rebuilt.extend(at_end);
            self.blocks[blk].body = rebuilt;
        }
        true
    }

    /// Pass 3: sinks `dx.op.attributeAtVertex.*` and `dx.op.loadInput.*` down
    /// to the lowest common dominator of all their uses (outside deeper loops,
    /// and without crossing into divergent branches when feeding quad/wave ops),
    /// right before their first consumer in that block.
    pub(super) fn sink_shader_inputs(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let ldepths = loop_depths(self, &tree);
        let ddepths = dom_depths(&tree);
        let n_insts = self.insts.len();

        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![usize::MAX; n_insts];
        let mut candidates: Vec<u32> = Vec::new();
        let mut rev_uses: Vec<Vec<u32>> = vec![Vec::new(); n_insts];
        let mut use_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_insts];
        let mut quad_seeds: Vec<u32> = Vec::new();

        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                def_block[id as usize] = b;
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(u) = v {
                            rev_uses[u as usize].push(id);
                            use_blocks[u as usize].push(pred_b);
                        }
                    }
                }
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
                if let Op::Call(f, ref args) = self.insts[id as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if (name.starts_with("dx.op.attributeAtVertex")
                        || name.starts_with("dx.op.loadInput"))
                        && args.iter().all(|a| matches!(a, V::Const(_)))
                    {
                        candidates.push(id);
                    }
                    if is_quad_or_wave_op(name) {
                        quad_seeds.push(id);
                    }
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        rev_uses[u as usize].push(id);
                        use_blocks[u as usize].push(b);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                use_blocks[u as usize].push(b);
            }
        }

        if candidates.is_empty() {
            return false;
        }

        // Backward-mark every instruction that transitively feeds a quad/wave op.
        let mut feeds_quad = vec![false; n_insts];
        let mut work = quad_seeds;
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !feeds_quad[u as usize]
                {
                    feeds_quad[u as usize] = true;
                    work.push(u);
                }
            });
        }

        // Cache post-dominance tables lazily per target block.
        let mut postdom_cache: HashMap<usize, Vec<bool>> = HashMap::new();
        let mut moves_out: HashSet<u32> = HashSet::new();
        let mut moves_in: HashMap<usize, Vec<u32>> = HashMap::new();

        for id in candidates {
            let b_def = def_block[id as usize];
            if b_def == usize::MAX || use_blocks[id as usize].is_empty() {
                continue;
            }
            let mut lca = use_blocks[id as usize][0];
            for &ub in &use_blocks[id as usize][1..] {
                lca = lca_dom(&tree.idom, &ddepths, lca, ub);
            }
            if lca == usize::MAX || !dominates(&tree.idom, b_def, lca) {
                continue;
            }
            let is_attr_at_vtx = matches!(
                self.insts[id as usize].op,
                Op::Call(f, _) if self.funcs[f as usize].name.starts_with("dx.op.attributeAtVertex")
            );
            let need_postdom = feeds_quad[id as usize] && !is_attr_at_vtx;

            let mut target = lca;
            while target != b_def {
                let loop_ok = ldepths[target] <= ldepths[b_def];
                let pd_ok = if need_postdom {
                    let pd = postdom_cache
                        .entry(target)
                        .or_insert_with(|| postdominated_by(self, &tree, target));
                    pd[b_def]
                } else {
                    true
                };
                if loop_ok && pd_ok {
                    break;
                }
                let next = tree.idom[target];
                if next == usize::MAX || next == target {
                    target = b_def;
                    break;
                }
                target = next;
            }

            if target == b_def {
                // Check whether moving down inside `b_def` shortens the live range.
                let first_use_pos = self.blocks[b_def]
                    .body
                    .iter()
                    .position(|&uid| {
                        let mut uses_id = false;
                        for_each_operand(&self.insts[uid as usize].op, |v| {
                            if v == V::Inst(id) {
                                uses_id = true;
                            }
                        });
                        uses_id
                    })
                    .unwrap_or(self.blocks[b_def].body.len());
                if first_use_pos <= def_pos[id as usize] + 1 {
                    continue;
                }
            }
            moves_out.insert(id);
            moves_in.entry(target).or_default().push(id);
        }

        if moves_out.is_empty() {
            return false;
        }

        for &b in &tree.order {
            self.blocks[b].body.retain(|id| !moves_out.contains(id));
        }
        for (target, incoming) in moves_in {
            let old = std::mem::take(&mut self.blocks[target].body);
            let old_len = old.len();
            // Compute earliest consumer index in `old` for each sunk input.
            let mut before_pos: HashMap<usize, Vec<u32>> = HashMap::new();
            for id in incoming {
                let pos = old
                    .iter()
                    .position(|&uid| {
                        let mut uses_id = false;
                        for_each_operand(&self.insts[uid as usize].op, |v| {
                            if v == V::Inst(id) {
                                uses_id = true;
                            }
                        });
                        uses_id
                    })
                    .unwrap_or(old_len);
                before_pos.entry(pos).or_default().push(id);
            }
            let mut rebuilt = Vec::with_capacity(old_len + 32);
            for (idx, uid) in old.into_iter().enumerate() {
                if let Some(sunk) = before_pos.remove(&idx) {
                    rebuilt.extend(sunk);
                }
                rebuilt.push(uid);
            }
            if let Some(tail) = before_pos.remove(&old_len) {
                rebuilt.extend(tail);
            }
            self.blocks[target].body = rebuilt;
        }
        true
    }

    /// Pass 4 (P6b): bit-exact peepholes on `i32` / `i1`:
    /// - Constant-folds `Bfrev`, `Countbits`, `FirstbitLo`, `FirstbitHi`
    /// - Disjoint-mask simplification `((x & M1) | y) & M2 -> y & M2` when `M1 & M2 == 0`
    /// - Nested opposite/same-condition `select(c, a, select(!c, b, d)) -> select(c, a, b)`
    pub(super) fn p6b_peepholes(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut const_folds: Vec<(u32, u32)> = Vec::new();
        let mut val_folds: HashMap<u32, V> = HashMap::new();
        let mut op_rewrites: Vec<(u32, Op)> = Vec::new();

        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                let ty = self.insts[id as usize].ty;
                match &self.insts[id as usize].op {
                    Op::Call(f, args) if args.len() == 2 && self.types[ty.0 as usize] == TypeDef::Int(32) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if let (Some((32, op)), Some((32, x))) = (self.int_k(args[0]), self.int_k(args[1])) {
                            let x32 = x as u32;
                            let folded = match (name, op) {
                                ("dx.op.unary.i32", 30) => Some(x32.reverse_bits()),
                                ("dx.op.unaryBits.i32", 31) => Some(x32.count_ones()),
                                ("dx.op.unaryBits.i32", 32) => {
                                    Some(if x32 == 0 { u32::MAX } else { x32.trailing_zeros() })
                                }
                                ("dx.op.unaryBits.i32", 33) => {
                                    Some(if x32 == 0 { u32::MAX } else { 31 - x32.leading_zeros() })
                                }
                                _ => None,
                            };
                            if let Some(k) = folded {
                                const_folds.push((id, k));
                            }
                        }
                    }
                    Op::Bin(Bin::And, a, b_op) if self.types[ty.0 as usize] == TypeDef::Int(32) => {
                        let pair = match (const_u32(self, *a), const_u32(self, *b_op)) {
                            (None, Some(m)) => Some((*a, m, *b_op)),
                            (Some(m), None) => Some((*b_op, m, *a)),
                            _ => None,
                        };
                        if let Some((V::Inst(oi), m2, m2_val)) = pair
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            let mx = known_bits_u32(self, x, 4);
                            let my = known_bits_u32(self, y, 4);
                            if (mx & m2) == 0 {
                                if (my & !m2) == 0 {
                                    val_folds.insert(id, y);
                                } else {
                                    op_rewrites.push((id, Op::Bin(Bin::And, y, m2_val)));
                                }
                            } else if (my & m2) == 0 {
                                if (mx & !m2) == 0 {
                                    val_folds.insert(id, x);
                                } else {
                                    op_rewrites.push((id, Op::Bin(Bin::And, x, m2_val)));
                                }
                            }
                        }
                    }
                    Op::Select(c, t, f) => {
                        let (c, t, f) = (*c, *t, *f);
                        if let V::Inst(fi) = f
                            && let Op::Select(c2, t2, f2) = self.insts[fi as usize].op
                        {
                            if bool_equiv(self, c, c2, false) {
                                if t == t2 {
                                    val_folds.insert(id, t);
                                } else {
                                    op_rewrites.push((id, Op::Select(c, t, t2)));
                                }
                            } else if bool_equiv(self, c, c2, true) {
                                if t == f2 {
                                    val_folds.insert(id, t);
                                } else {
                                    op_rewrites.push((id, Op::Select(c, t, f2)));
                                }
                            }
                        } else if let V::Inst(ti) = t
                            && let Op::Select(c2, t2, f2) = self.insts[ti as usize].op
                        {
                            if bool_equiv(self, c, c2, true) {
                                if t2 == f {
                                    val_folds.insert(id, f);
                                } else {
                                    op_rewrites.push((id, Op::Select(c, t2, f)));
                                }
                            } else if bool_equiv(self, c, c2, false) {
                                if f2 == f {
                                    val_folds.insert(id, f);
                                } else {
                                    op_rewrites.push((id, Op::Select(c, f2, f)));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if const_folds.is_empty() && val_folds.is_empty() && op_rewrites.is_empty() {
            return false;
        }
        for (id, k) in const_folds {
            let kv = self.i32(k);
            val_folds.insert(id, kv);
        }
        for (id, op) in op_rewrites {
            if !val_folds.contains_key(&id) {
                self.insts[id as usize].op = op;
            }
        }
        if !val_folds.is_empty() {
            let resolve = |map: &HashMap<u32, V>, mut v: V| -> V {
                for _ in 0..8 {
                    if let V::Inst(id) = v
                        && let Some(&next) = map.get(&id)
                    {
                        v = next;
                    } else {
                        break;
                    }
                }
                v
            };
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                        *v = resolve(&val_folds, *v);
                    });
                }
                if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term {
                    *cond = resolve(&val_folds, *cond);
                }
            }
        }
        true
    }

    /// Pass 5 (P6b): post-SSA simplification of `legacy_mul` zero-guards (`rdna::LEGACY`
    /// `FMin(FAbs(a), FAbs(b)) == 0.0` and one-sided `x == 0.0`) once PHI bounds are known:
    /// - If either factor is proven finite & strictly non-zero (e.g. `0.5 + uitofp(x)`),
    ///   eliminates the guard and returns `fmul(a, b)` directly.
    /// Pass 5 (P6b + P7c): post-SSA simplification of `legacy_mul` zero-guards
    /// (`FMin(FAbs(a), FAbs(b)) == 0.0`, `(a == 0.0) || (b == 0.0)`, and one-sided
    /// `x == 0.0`) using O(N) memoized topological finiteness/non-negativity/non-zero
    /// propagation when `opt_p7c` is enabled.
    pub(super) fn simplify_legacy_mul_guards(
        &mut self,
        opt_p7c: bool,
        opt_p8: bool,
        opt_p9: bool,
    ) -> bool {
        self.simplify_legacy_mul_guards_with(opt_p7c, opt_p8, opt_p9, false)
    }

    pub(super) fn simplify_legacy_mul_guards_with(
        &mut self,
        opt_p7c: bool,
        opt_p8: bool,
        opt_p9: bool,
        zero_sign: bool,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let i1t = self.int(1);
        let fzero = self.f32(0);

        let fb_opt = (opt_p7c || opt_p8).then(|| FloatBounds::compute(self, &tree, opt_p8));
        // Under `opt_p9`: precompute total uses vs uses that unconditionally absorb
        // both `-0.0 -> +0.0` and `0.0 * {±Inf, NaN} = NaN -> c` (`Saturate`,
        // `FMax(c >= +0.0 finite, x)`, `FMin(c < 0.0 finite, x)`).
        let (total_uses, absorb_uses) = if opt_p9 {
            let mut tot = vec![0u32; self.insts.len()];
            let mut abs = vec![0u32; self.insts.len()];
            for &b in &tree.order {
                for &pid in &self.blocks[b].phis {
                    for_each_operand(&self.insts[pid as usize].op, |v| {
                        if let V::Inst(u) = v {
                            tot[u as usize] = tot[u as usize].saturating_add(1);
                        }
                    });
                }
                for &uid in &self.blocks[b].body {
                    let op = &self.insts[uid as usize].op;
                    for_each_operand(op, |v| {
                        if let V::Inst(u) = v {
                            tot[u as usize] = tot[u as usize].saturating_add(1);
                        }
                    });
                    if let Op::Call(f, args) = op {
                        let fname = self.funcs[*f as usize].name.as_str();
                        if fname == "dx.op.unary.f32"
                            && args.len() == 2
                            && const_u32(self, args[0]) == Some(7)
                            && let V::Inst(u) = args[1]
                        {
                            abs[u as usize] = abs[u as usize].saturating_add(1);
                        } else if fname == "dx.op.binary.f32" && args.len() == 3 {
                            let code = const_u32(self, args[0]);
                            let pair = match (args[1], args[2]) {
                                (V::Inst(u), other) if !matches!(other, V::Inst(_)) => {
                                    self.float_k(other).map(|c| (u, c))
                                }
                                (other, V::Inst(u)) if !matches!(other, V::Inst(_)) => {
                                    self.float_k(other).map(|c| (u, c))
                                }
                                _ => None,
                            };
                            if let Some((u, c)) = pair
                                && c.is_finite()
                                && ((code == Some(35) && !c.is_sign_negative())
                                    || (code == Some(36) && c < 0.0))
                            {
                                abs[u as usize] = abs[u as usize].saturating_add(1);
                            }
                        }
                    }
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                    tot[u as usize] = tot[u as usize].saturating_add(1);
                }
            }
            (tot, abs)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut replace: HashMap<u32, V> = HashMap::new();
        // `(block, select_id, finite_factor, zero_val, mul_val)`
        let mut narrow: Vec<(usize, u32, V, V, V)> = Vec::new();
        // `(select_id, existing_cmp_cond, zero_val, mul_val)` when narrowing `(a==0)||(b==0)` in place
        let mut narrow_existing: Vec<(u32, V, V, V)> = Vec::new();

        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                let ty = self.insts[id as usize].ty;
                if !matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if !self.float_k(t).is_some_and(|k| k.to_bits() == 0) {
                    continue;
                }
                let V::Inst(mi) = f else { continue };
                let Op::Bin(Bin::Mul, ma, mb) = self.insts[mi as usize].op else {
                    continue;
                };
                let Some(kind) = self.classify_legacy_mul_guard(c, ma, mb) else {
                    continue;
                };
                if opt_p9
                    && total_uses[id as usize] > 0
                    && absorb_uses[id as usize] == total_uses[id as usize]
                {
                    replace.insert(id, f);
                    continue;
                }
                let (ba, bb, nz_a, nz_b) = if let Some(ref fb) = fb_opt {
                    (
                        fb.bound(self, ma).is_some(),
                        fb.bound(self, mb).is_some(),
                        fb.nonzero(self, ma),
                        fb.nonzero(self, mb),
                    )
                } else {
                    (
                        self.bounded(ma, 12).is_some(),
                        self.bounded(mb, 12).is_some(),
                        is_nonzero_finite_f32(self, ma, 8),
                        is_nonzero_finite_f32(self, mb, 8),
                    )
                };
                match kind {
                    Some(factor) => {
                        // One-sided guard `factor == 0.0` (only emitted when `factor` is finite or other is finite).
                        // With `zero_sign` (`rdna::ZERO_SIGN` on NVIDIA), keep `+0.0` whenever `factor` can be `0.0`.
                        let factor_nz = (factor == ma && nz_a) || (factor == mb && nz_b);
                        if factor_nz || (!zero_sign && opt_p7c && ba && bb) {
                            replace.insert(id, f);
                        }
                    }
                    None => {
                        // Two-sided guard (`FMin(FAbs, FAbs) == 0.0` or `(a == 0.0) || (b == 0.0)`).
                        let elim = if zero_sign {
                            (nz_a && nz_b) || ma == mb
                        } else {
                            nz_a || nz_b || (ba && bb) || ma == mb
                        };
                        let narrow_to = if zero_sign {
                            if nz_a {
                                Some(mb)
                            } else if nz_b {
                                Some(ma)
                            } else {
                                None
                            }
                        } else if ba {
                            Some(ma)
                        } else if bb {
                            Some(mb)
                        } else {
                            None
                        };
                        if elim {
                            replace.insert(id, f);
                        } else if let Some(finite) = narrow_to {
                            // Reuse existing `fcmp oeq finite, 0.0` if `c` is `(za || zb)`.
                            let reused = if let V::Inst(oi) = c
                                && let Op::Bin(Bin::Or, xa, xb) = self.insts[oi as usize].op
                            {
                                let matches_factor = |cv: V| -> bool {
                                    matches!(cv, V::Inst(ci) if matches!(
                                        self.insts[ci as usize].op,
                                        Op::Cmp(pred::OEQ, u, v)
                                            if (u == finite && self.float_k(v) == Some(0.0))
                                            || (v == finite && self.float_k(u) == Some(0.0))
                                    ))
                                };
                                if matches_factor(xa) {
                                    Some(xa)
                                } else if matches_factor(xb) {
                                    Some(xb)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(existing_cmp) = reused {
                                narrow_existing.push((id, existing_cmp, t, f));
                            } else {
                                narrow.push((b, id, finite, t, f));
                            }
                        }
                    }
                }
            }
        }

        if replace.is_empty() && narrow.is_empty() && narrow_existing.is_empty() {
            return false;
        }
        for (sel_id, existing_cmp, t, f) in narrow_existing {
            self.insts[sel_id as usize].op = Op::Select(existing_cmp, t, f);
        }
        // Insert fresh `fcmp oeq finite_factor, 0.0` immediately before each narrowed `Select`.
        if !narrow.is_empty() {
            let mut by_block: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
            for (b, sel_id, factor, t, f) in narrow {
                let cmp_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i1t,
                    op: Op::Cmp(pred::OEQ, factor, fzero),
                });
                self.insts[sel_id as usize].op = Op::Select(V::Inst(cmp_id), t, f);
                by_block.entry(b).or_default().insert(sel_id, cmp_id);
            }
            for (b, inserts) in by_block {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut rebuilt = Vec::with_capacity(old.len() + inserts.len());
                for id in old {
                    if let Some(&cmp_id) = inserts.get(&id) {
                        rebuilt.push(cmp_id);
                    }
                    rebuilt.push(id);
                }
                self.blocks[b].body = rebuilt;
            }
        }
        if !replace.is_empty() {
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = *v
                            && let Some(&rep) = replace.get(&u)
                        {
                            *v = rep;
                        }
                    });
                }
                if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term
                    && let V::Inst(u) = *cond
                    && let Some(&rep) = replace.get(&u)
                {
                    *cond = rep;
                }
            }
        }
        true
    }

    /// Pass 6 (P6b): iteratively fuses consecutive simple diamonds branching on
    /// equivalent conditions (`br i1 %c` -> join(pure) -> `br i1 %c`), exposing
    /// duplicate SRV/CBV loads and `WaveReadLaneFirst` calls across adjacent diamonds
    /// to GVN/CSE (e.g. 6 consecutive `%2278` diamonds in `mesh_18bbb989`).
    pub(super) fn fuse_same_cond_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            if self.blocks.is_empty() {
                break;
            }
            let tree = self.dominator_tree();
            let effects = self.effects();

            let mut candidate = None;
            for &b0 in &tree.order {
                let Some(Term::CondBr(c1, t1, f1)) = self.blocks[b0].term else {
                    continue;
                };
                if t1 == f1
                    || tree.preds[t1] != [b0]
                    || tree.preds[f1] != [b0]
                    || !self.blocks[t1].phis.is_empty()
                    || !self.blocks[f1].phis.is_empty()
                {
                    continue;
                }
                let (Some(Term::Br(j1_t)), Some(Term::Br(j1_f))) =
                    (self.blocks[t1].term, self.blocks[f1].term)
                else {
                    continue;
                };
                if j1_t != j1_f {
                    continue;
                }
                let j1 = j1_t;
                if j1 == b0 || j1 == t1 || j1 == f1 || tree.preds[j1].len() != 2 {
                    continue;
                }
                if self.blocks[j1].body.len() > 32 {
                    continue;
                }
                let j1_pure = self.blocks[j1].body.iter().all(|&id| match self.insts[id as usize].op {
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                    Op::Call(f, _) => effects[f as usize] == Effect::Pure,
                    _ => false,
                });
                if !j1_pure {
                    continue;
                }
                let Some(Term::CondBr(c2, t2, f2)) = self.blocks[j1].term else {
                    continue;
                };
                if t2 == f2
                    || tree.preds[t2] != [j1]
                    || tree.preds[f2] != [j1]
                    || !self.blocks[t2].phis.is_empty()
                    || !self.blocks[f2].phis.is_empty()
                {
                    continue;
                }
                let same_pol = if bool_equiv(self, c1, c2, true) {
                    true
                } else if bool_equiv(self, c1, c2, false) {
                    false
                } else {
                    continue;
                };
                let (Some(Term::Br(j2_t)), Some(Term::Br(j2_f))) =
                    (self.blocks[t2].term, self.blocks[f2].term)
                else {
                    continue;
                };
                if j2_t != j2_f {
                    continue;
                }
                let j2 = j2_t;
                if j2 == b0 || j2 == t1 || j2 == f1 || j2 == j1 || j2 == t2 || j2 == f2 {
                    continue;
                }
                if tree.preds[j2].len() != 2 {
                    continue;
                }
                candidate = Some((t1, f1, j1, t2, f2, j2, same_pol));
                break;
            }

            let Some((t1, f1, j1, t2, f2, j2, same_pol)) = candidate else {
                break;
            };

            let (t_next, f_next) = if same_pol { (t2, f2) } else { (f2, t2) };

            let mut map_t: HashMap<u32, V> = HashMap::new();
            let mut map_f: HashMap<u32, V> = HashMap::new();
            let j1_phis = self.blocks[j1].phis.clone();
            let j1_body = self.blocks[j1].body.clone();

            for &pid in &j1_phis {
                if let Op::Phi(ref inc) = self.insts[pid as usize].op {
                    if let Some(&(vt, _)) = inc.iter().find(|&&(_, p)| p == t1) {
                        map_t.insert(pid, vt);
                    }
                    if let Some(&(vf, _)) = inc.iter().find(|&&(_, p)| p == f1) {
                        map_f.insert(pid, vf);
                    }
                }
            }
            if map_t.len() != j1_phis.len() || map_f.len() != j1_phis.len() {
                break;
            }

            let mut t_clone = Vec::with_capacity(j1_body.len());
            let mut f_clone = Vec::with_capacity(j1_body.len());
            for &id in &j1_body {
                let ty = self.insts[id as usize].ty;
                let op_t = rewrite_op(&self.insts[id as usize].op, &map_t);
                let new_t = self.insts.len() as u32;
                self.insts.push(Inst { ty, op: op_t });
                map_t.insert(id, V::Inst(new_t));
                t_clone.push(new_t);

                let op_f = rewrite_op(&self.insts[id as usize].op, &map_f);
                let new_f = self.insts.len() as u32;
                self.insts.push(Inst { ty, op: op_f });
                map_f.insert(id, V::Inst(new_f));
                f_clone.push(new_f);
            }

            // Append cloned `j1` body + `t_next`/`f_next` bodies into `t1`/`f1`.
            let t_next_body = std::mem::take(&mut self.blocks[t_next].body);
            for &id in &t_next_body {
                for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = *v
                        && let Some(&rep) = map_t.get(&u)
                    {
                        *v = rep;
                    }
                });
            }
            let f_next_body = std::mem::take(&mut self.blocks[f_next].body);
            for &id in &f_next_body {
                for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = *v
                        && let Some(&rep) = map_f.get(&u)
                    {
                        *v = rep;
                    }
                });
            }
            self.blocks[t1].body.extend(t_clone);
            self.blocks[t1].body.extend(t_next_body);
            self.blocks[f1].body.extend(f_clone);
            self.blocks[f1].body.extend(f_next_body);

            // Rewrite `j2` PHIs: `t_next -> t1` (via `map_t`), `f_next -> f1` (via `map_f`).
            let j2_phis = self.blocks[j2].phis.clone();
            for &pid in &j2_phis {
                if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                    for (v, pred_b) in inc.iter_mut() {
                        if *pred_b == t_next {
                            *pred_b = t1;
                            if let V::Inst(u) = *v
                                && let Some(&rep) = map_t.get(&u)
                            {
                                *v = rep;
                            }
                        } else if *pred_b == f_next {
                            *pred_b = f1;
                            if let V::Inst(u) = *v
                                && let Some(&rep) = map_f.get(&u)
                            {
                                *v = rep;
                            }
                        }
                    }
                }
            }

            // Any `j1` def (PHI or body) still referenced outside `{j1, t2, f2}` gets a PHI in `j2`.
            let mut j1_defs: HashSet<u32> = HashSet::new();
            j1_defs.extend(j1_phis.iter().copied());
            j1_defs.extend(j1_body.iter().copied());
            let mut ext_used: Vec<u32> = Vec::new();
            let mut seen_ext: HashSet<u32> = HashSet::new();
            for &b in &tree.order {
                if b == j1 || b == t2 || b == f2 {
                    continue;
                }
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v
                            && j1_defs.contains(&u)
                            && seen_ext.insert(u)
                        {
                            ext_used.push(u);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term
                    && j1_defs.contains(&u)
                    && seen_ext.insert(u)
                {
                    ext_used.push(u);
                }
            }
            if !ext_used.is_empty() {
                let mut ext_map: HashMap<u32, V> = HashMap::new();
                for orig_id in ext_used {
                    let ty = self.insts[orig_id as usize].ty;
                    let vt = map_t[&orig_id];
                    let vf = map_f[&orig_id];
                    let phi_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty,
                        op: Op::Phi(vec![(vt, t1), (vf, f1)]),
                    });
                    self.blocks[j2].phis.push(phi_id);
                    ext_map.insert(orig_id, V::Inst(phi_id));
                }
                for &b in &tree.order {
                    if b == j1 || b == t2 || b == f2 {
                        continue;
                    }
                    for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                        for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = *v
                                && let Some(&rep) = ext_map.get(&u)
                            {
                                *v = rep;
                            }
                        });
                    }
                    if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term
                        && let V::Inst(u) = *cond
                        && let Some(&rep) = ext_map.get(&u)
                    {
                        *cond = rep;
                    }
                }
            }

            self.blocks[t1].term = Some(Term::Br(j2));
            self.blocks[f1].term = Some(Term::Br(j2));
            self.blocks[j1].phis.clear();
            self.blocks[j1].body.clear();
            self.blocks[j1].term = None;
            self.blocks[t2].term = None;
            self.blocks[f2].term = None;

            any_changed = true;
        }
        any_changed
    }

    /// Pass 7 (P6b): sinks pure uniform `dx.op.annotateHandle` + its single-use
    /// `createHandleFromHeap`/`createHandleFromBinding` (+ single-use pure index
    /// arithmetic in the same block) down to `LCA(uses)` (outside deeper loops)
    /// immediately before first consumer to cut live handle register pressure.
    pub(super) fn sink_handles(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let ldepths = loop_depths(self, &tree);
        let ddepths = dom_depths(&tree);
        let n_insts = self.insts.len();

        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![usize::MAX; n_insts];
        let mut use_count = vec![0u32; n_insts];
        let mut use_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_insts];
        let mut candidates: Vec<u32> = Vec::new();

        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                def_block[id as usize] = b;
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(u) = v {
                            use_count[u as usize] += 1;
                            use_blocks[u as usize].push(pred_b);
                        }
                    }
                }
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && self.funcs[f as usize].name == "dx.op.annotateHandle"
                {
                    candidates.push(id);
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] += 1;
                        use_blocks[u as usize].push(b);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                use_count[u as usize] += 1;
                use_blocks[u as usize].push(b);
            }
        }

        if candidates.is_empty() {
            return false;
        }

        let mut moves_out: HashSet<u32> = HashSet::new();
        let mut moves_in: HashMap<usize, Vec<(u32, Vec<u32>)>> = HashMap::new();
        // Keep `t251` root handles in their dominating block whenever cross-block
        // `t251` load sinking is active.
        let mut t251_handles: HashSet<u32> = HashSet::new();
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                if let Op::Call(f, ref args) = self.insts[id as usize].op
                    && self.is_slot_remap_load(f, args)
                    && let V::Inst(h) = args[1]
                {
                    t251_handles.insert(h);
                }
            }
        }

        for ann_id in candidates {
            if t251_handles.contains(&ann_id) {
                continue;
            }
            let b_def = def_block[ann_id as usize];
            if b_def == usize::MAX || use_blocks[ann_id as usize].is_empty() {
                continue;
            }
            // Verify `annotateHandle` wraps a uniform `createHandleFromHeap` or `createHandleFromBinding`.
            let Op::Call(_, ref ann_args) = self.insts[ann_id as usize].op else {
                continue;
            };
            if ann_args.len() < 2 {
                continue;
            }
            let V::Inst(h_id) = ann_args[1] else { continue };
            let Op::Call(hf, ref h_args) = self.insts[h_id as usize].op else {
                continue;
            };
            let hname = self.funcs[hf as usize].name.as_str();
            if hname != "dx.op.createHandleFromHeap" && hname != "dx.op.createHandleFromBinding" {
                continue;
            }
            // Only sink uniform handles (`nonUniformIndex == false`).
            if h_args.len() < 4 || self.int_value(h_args[3]) != Some(0) {
                continue;
            }

            let mut lca = use_blocks[ann_id as usize][0];
            for &ub in &use_blocks[ann_id as usize][1..] {
                lca = lca_dom(&tree.idom, &ddepths, lca, ub);
            }
            if lca == usize::MAX || !dominates(&tree.idom, b_def, lca) {
                continue;
            }
            let mut target = lca;
            while target != b_def && ldepths[target] > ldepths[b_def] {
                let next = tree.idom[target];
                if next == usize::MAX || next == target {
                    target = b_def;
                    break;
                }
                target = next;
            }

            if target == b_def {
                let first_use_pos = self.blocks[b_def]
                    .body
                    .iter()
                    .position(|&uid| {
                        let mut uses_ann = false;
                        for_each_operand(&self.insts[uid as usize].op, |v| {
                            if v == V::Inst(ann_id) {
                                uses_ann = true;
                            }
                        });
                        uses_ann
                    })
                    .unwrap_or(self.blocks[b_def].body.len());
                if first_use_pos <= def_pos[ann_id as usize] + 4 {
                    continue;
                }
            }

            // Pull single-use `createHandle*` + its closed pure index ALU chain in `b_def`
            // (including `VICTORY_DIRECT_CBV_TABLES` `sub/icmp/and/add/select` chains, and
            // strictly cross-block `target != b_def` immutable `t251` load chains so
            // intra-block `LDG(t251) -> TEX` latency hiding stays intact).
            let mut chain: Vec<u32> = vec![ann_id];
            if def_block[h_id as usize] == b_def
                && use_count[h_id as usize] == 1
                && !moves_out.contains(&h_id)
            {
                chain.push(h_id);
                if hname == "dx.op.createHandleFromHeap" {
                    let mut idx_v = h_args[1];
                    if target != b_def {
                        // Cross-block immutable `t251` remap chain: `bitcast(extract(rawBufferLoad(t251, shl(umin(v, max), 2))))`.
                        let can_pull1 = |id: u32, moves_out: &HashSet<u32>| -> bool {
                            def_block[id as usize] == b_def
                                && use_count[id as usize] == 1
                                && !moves_out.contains(&id)
                        };
                        if let V::Inst(bc_id) = idx_v
                            && can_pull1(bc_id, &moves_out)
                            && let Op::Cast(Cast::Bitcast, V::Inst(ex_id)) = self.insts[bc_id as usize].op
                            && can_pull1(ex_id, &moves_out)
                            && let Op::Extract(V::Inst(rbl_id), 0) = self.insts[ex_id as usize].op
                            && can_pull1(rbl_id, &moves_out)
                            && let Op::Call(rf, ref rargs) = self.insts[rbl_id as usize].op
                            && self.is_slot_remap_load(rf, rargs)
                            && rargs.len() >= 3
                        {
                            chain.push(bc_id);
                            chain.push(ex_id);
                            chain.push(rbl_id);
                            idx_v = rargs[2];
                            if let V::Inst(sh_id) = idx_v
                                && can_pull1(sh_id, &moves_out)
                                && let Op::Bin(Bin::Shl, V::Inst(um_id), _) = self.insts[sh_id as usize].op
                            {
                                chain.push(sh_id);
                                idx_v = V::Inst(um_id);
                                if can_pull1(um_id, &moves_out)
                                    && let Op::Call(uf, ref uargs) = self.insts[um_id as usize].op
                                    && self.funcs[uf as usize].name == "dx.op.binary.i32"
                                    && uargs.len() == 3
                                    && const_u32(self, uargs[0]) == Some(40)
                                {
                                    chain.push(um_id);
                                    idx_v = uargs[1];
                                }
                            }
                        }
                    }
                    // Closed backward pull of pure integer index ALU (`Bin`, `Cmp`, `Select`)
                    // in `b_def` whose uses are ALL inside `chain` (handles shared `off` in
                    // `DIRECT_CBV_TABLES` `select(ult(off, total), add(and(off, mask), cap), null)`).
                    if let V::Inst(root_idx) = idx_v {
                        let mut in_chain: HashSet<u32> = chain.iter().copied().collect();
                        let mut ref_in_chain: HashMap<u32, u32> = HashMap::new();
                        *ref_in_chain.entry(root_idx).or_insert(0) += 1;
                        let mut frontier: Vec<u32> = vec![root_idx];
                        while let Some(cand) = frontier.pop() {
                            if chain.len() >= 16
                                || in_chain.contains(&cand)
                                || def_block[cand as usize] != b_def
                                || moves_out.contains(&cand)
                            {
                                continue;
                            }
                            if ref_in_chain.get(&cand).copied().unwrap_or(0) != use_count[cand as usize] {
                                continue;
                            }
                            let pure_idx = matches!(
                                self.insts[cand as usize].op,
                                Op::Bin(
                                    Bin::Add | Bin::Sub | Bin::LShr | Bin::Shl | Bin::And | Bin::Or,
                                    _,
                                    _
                                ) | Op::Cmp(..)
                                    | Op::Select(..)
                            );
                            if !pure_idx {
                                continue;
                            }
                            in_chain.insert(cand);
                            chain.push(cand);
                            for_each_operand(&self.insts[cand as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let cnt = ref_in_chain.entry(u).or_insert(0);
                                    *cnt += 1;
                                    if *cnt == use_count[u as usize] {
                                        frontier.push(u);
                                    }
                                }
                            });
                        }
                    }
                }
            }
            chain.sort_by_key(|id| def_pos[*id as usize]);
            for &cid in &chain {
                moves_out.insert(cid);
            }
            moves_in.entry(target).or_default().push((ann_id, chain));
        }

        if moves_out.is_empty() {
            return false;
        }
        for &b in &tree.order {
            self.blocks[b].body.retain(|id| !moves_out.contains(id));
        }
        for (target, incoming) in moves_in {
            let old = std::mem::take(&mut self.blocks[target].body);
            let old_len = old.len();
            let mut before_pos: HashMap<usize, Vec<u32>> = HashMap::new();
            for (ann_id, chain) in incoming {
                let pos = old
                    .iter()
                    .position(|&uid| {
                        let mut uses_ann = false;
                        for_each_operand(&self.insts[uid as usize].op, |v| {
                            if v == V::Inst(ann_id) {
                                uses_ann = true;
                            }
                        });
                        uses_ann
                    })
                    .unwrap_or(old_len);
                before_pos.entry(pos).or_default().extend(chain);
            }
            let mut rebuilt = Vec::with_capacity(old_len + 32);
            for (idx, uid) in old.into_iter().enumerate() {
                if let Some(sunk) = before_pos.remove(&idx) {
                    rebuilt.extend(sunk);
                }
                rebuilt.push(uid);
            }
            if let Some(tail) = before_pos.remove(&old_len) {
                rebuilt.extend(tail);
            }
            self.blocks[target].body = rebuilt;
        }
        true
    }

    /// Pass 8 (P7c + P8): bit-exact Blackwell peepholes:
    /// 1. `WaveReadLaneAt(v, FirstbitLo(WaveActiveBallot(true).x))` -> `WaveReadLaneFirst(v)`
    /// 2. `add(select(x < K, 0, x - K), UMin(x, K))` -> `x`
    /// 3. `bitcast(select(c, bitcast(a), bitcast(b)))` -> `select(c, a, b)` (single-use under `opt_p8`)
    /// 4. (`opt_p8`) `shl(lshr(x, K), K)` -> `x` when `known_trailing_zeros_u32(x) >= K`
    /// 5. (`opt_p8`) paired-Wave64 uniform active-lane `WaveReadLaneAt(select(c, u, _), ...)` -> `u`
    pub(super) fn p7c_peepholes(&mut self, opt_p8: bool, opt_p9: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut use_count = vec![0u32; self.insts.len()];
        if opt_p8 {
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            use_count[u as usize] = use_count[u as usize].saturating_add(1);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                    use_count[u as usize] = use_count[u as usize].saturating_add(1);
                }
            }
        }
        let mut val_folds: HashMap<u32, V> = HashMap::new();
        let mut op_rewrites: Vec<(u32, Op)> = Vec::new();
        // `(inst_id, val, suffix, ty)` for WaveReadLaneAt -> WaveReadLaneFirst
        let mut wave_first_rewrites: Vec<(u32, V, String, super::Ty)> = Vec::new();

        let is_first_active_lane = |m: &Module, lane: V| -> bool {
            let V::Inst(fi) = lane else { return false };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return false;
            };
            if m.funcs[ff as usize].name != "dx.op.unaryBits.i32"
                || fargs.len() != 2
                || const_u32(m, fargs[0]) != Some(32)
            {
                return false;
            }
            let V::Inst(ei) = fargs[1] else { return false };
            let Op::Extract(V::Inst(bi), 0) = m.insts[ei as usize].op else {
                return false;
            };
            let Op::Call(bf, ref bargs) = m.insts[bi as usize].op else {
                return false;
            };
            m.funcs[bf as usize].name == "dx.op.waveActiveBallot"
                && bargs.len() == 2
                && const_u32(m, bargs[0]) == Some(116)
                && m.int_value(bargs[1]).is_some_and(|v| v != 0)
        };

        let match_clamped_split = |m: &Module, a: V, b: V| -> Option<V> {
            // `a = UMin(x, K)` and `b = select(x < K, 0, x - K)` (or flipped predicate)
            let V::Inst(ai) = a else { return None };
            let Op::Call(af, ref aargs) = m.insts[ai as usize].op else {
                return None;
            };
            if m.funcs[af as usize].name != "dx.op.binary.i32"
                || aargs.len() != 3
                || const_u32(m, aargs[0]) != Some(40)
            {
                return None;
            }
            let (x, k) = match (const_u32(m, aargs[1]), const_u32(m, aargs[2])) {
                (None, Some(k)) => (aargs[1], k),
                (Some(k), None) => (aargs[2], k),
                _ => return None,
            };
            let V::Inst(bi) = b else { return None };
            let Op::Select(c, t, f) = m.insts[bi as usize].op else {
                return None;
            };
            let is_sub_x_k = |v: V| -> bool {
                matches!(v, V::Inst(si) if matches!(
                    m.insts[si as usize].op,
                    Op::Bin(Bin::Sub, u, kv) if u == x && const_u32(m, kv) == Some(k)
                ))
            };
            let V::Inst(ci) = c else { return None };
            let Op::Cmp(p, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let (cp, cl, cr) = canonical_cmp(p, lhs, rhs);
            let is_ult = (cp == pred::IULT && cl == x && const_u32(m, cr) == Some(k))
                || (cp == pred::IUGT && const_u32(m, cl) == Some(k) && cr == x);
            let is_uge = (cp == pred::IUGE && cl == x && const_u32(m, cr) == Some(k))
                || (cp == pred::IULE && const_u32(m, cl) == Some(k) && cr == x);
            if is_ult && const_u32(m, t) == Some(0) && is_sub_x_k(f) {
                return Some(x);
            }
            if is_uge && is_sub_x_k(t) && const_u32(m, f) == Some(0) {
                return Some(x);
            }
            None
        };

        let match_ballot_ne_zero = |m: &Module, cond: V| -> Option<(V, u32)> {
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::NE, a, b) = m.insts[ci as usize].op else {
                return None;
            };
            let ext_v = if const_u32(m, b) == Some(0) {
                a
            } else if const_u32(m, a) == Some(0) {
                b
            } else {
                return None;
            };
            let V::Inst(ei) = ext_v else { return None };
            let Op::Extract(V::Inst(bi), 0) = m.insts[ei as usize].op else {
                return None;
            };
            let Op::Call(bf, ref bargs) = m.insts[bi as usize].op else {
                return None;
            };
            if m.funcs[bf as usize].name == "dx.op.waveActiveBallot"
                && bargs.len() == 2
                && const_u32(m, bargs[0]) == Some(116)
            {
                Some((bargs[1], ei))
            } else {
                None
            }
        };

        let match_wave_read_uniform =
            |m: &Module, v: V, ballot_c: V, ballot_x_id: u32, cond_ne_0: V| -> Option<V> {
                let V::Inst(ri) = v else { return None };
                let Op::Call(rf, ref rargs) = m.insts[ri as usize].op else {
                    return None;
                };
                if !m.funcs[rf as usize]
                    .name
                    .starts_with("dx.op.waveReadLaneAt.")
                    || rargs.len() != 3
                    || const_u32(m, rargs[0]) != Some(117)
                {
                    return None;
                }
                let is_firstbit_of = |lv: V| -> bool {
                    matches!(lv, V::Inst(fi) if matches!(
                        &m.insts[fi as usize].op,
                        Op::Call(ff, fargs)
                            if m.funcs[*ff as usize].name == "dx.op.unaryBits.i32"
                                && fargs.len() == 2
                                && const_u32(m, fargs[0]) == Some(32)
                                && fargs[1] == V::Inst(ballot_x_id)
                    ))
                };
                let lane_ok = is_firstbit_of(rargs[2])
                    || matches!(rargs[2], V::Inst(si) if matches!(
                        m.insts[si as usize].op,
                        Op::Select(sc, st, _) if sc == cond_ne_0 && is_firstbit_of(st)
                    ));
                if !lane_ok {
                    return None;
                }
                let V::Inst(vi) = rargs[1] else { return None };
                let Op::Select(vc, vt, vf) = m.insts[vi as usize].op else {
                    return None;
                };
                let u = if vc == ballot_c {
                    vt
                } else if m.is_bool_not_public(vc) == Some(ballot_c) {
                    vf
                } else {
                    return None;
                };
                is_wave_uniform(m, u, 12).then_some(u)
            };

        let match_wave_first_false_uniform = |m: &Module, v: V, ballot_c: V| -> Option<V> {
            if crate::emit::lower::host_max_wave() > 32 {
                return None;
            }
            let V::Inst(ri) = v else { return None };
            let Op::Call(rf, ref rargs) = m.insts[ri as usize].op else {
                return None;
            };
            if !m.funcs[rf as usize]
                .name
                .starts_with("dx.op.waveReadLaneFirst.")
                || rargs.len() != 2
                || const_u32(m, rargs[0]) != Some(118)
            {
                return None;
            }
            let V::Inst(vi) = rargs[1] else { return None };
            let Op::Select(vc, vt, vf) = m.insts[vi as usize].op else {
                return None;
            };
            let fu = if vc == ballot_c {
                vf
            } else if m.is_bool_not_public(vc) == Some(ballot_c) {
                vt
            } else {
                return None;
            };
            is_wave_uniform(m, fu, 12).then_some(fu)
        };

        let mut bitcast_const_pairs: Vec<(u32, V, Option<V>, Option<u32>, Option<V>, Option<u32>, super::Ty)> =
            Vec::new();
        // `(block, select_id, cond, negate_cond, inner_bin, inner_rhs_x, outer_bin, shared_a)`
        // for `select i1 c, (and/or x, a), a` factoring (and constant-arm `select i1` when `inner_rhs_x` is None).
        let mut bool_factors: Vec<(usize, u32, V, bool, Option<(Bin, V)>, Bin, V)> = Vec::new();

        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                let ty = self.insts[id as usize].ty;
                match &self.insts[id as usize].op {
                    Op::Call(f, args) if args.len() == 3 && const_u32(self, args[0]) == Some(117) => {
                        if let Some(suffix) = self.funcs[*f as usize]
                            .name
                            .strip_prefix("dx.op.waveReadLaneAt.")
                            && is_first_active_lane(self, args[2])
                        {
                            wave_first_rewrites.push((id, args[1], suffix.to_owned(), ty));
                        }
                    }
                    Op::Bin(Bin::Add, a, b_op) if self.types[ty.0 as usize] == TypeDef::Int(32) => {
                        if let Some(x) = match_clamped_split(self, *a, *b_op)
                            .or_else(|| match_clamped_split(self, *b_op, *a))
                        {
                            val_folds.insert(id, x);
                        }
                    }
                    Op::Bin(Bin::Shl, V::Inst(li), sh_v)
                        if opt_p8 && self.types[ty.0 as usize] == TypeDef::Int(32) =>
                    {
                        if let Some(k) = const_u32(self, *sh_v)
                            && (1..32).contains(&k)
                            && let Op::Bin(Bin::LShr, x, sh2_v) = self.insts[*li as usize].op
                            && const_u32(self, sh2_v) == Some(k)
                            && known_trailing_zeros_u32(self, x, 6) >= k
                        {
                            val_folds.insert(id, x);
                        }
                    }
                    Op::Select(cond, t_val, f_val)
                        if opt_p9 && self.types[ty.0 as usize] == TypeDef::Int(1) =>
                    {
                        let (cond, t_val, f_val) = (*cond, *t_val, *f_val);
                        // 1) Constant-arm boolean select with negated condition:
                        //    `select c, false, b -> !c & b`, `select c, a, true -> !c | a`.
                        if self.int_k(t_val) == Some((1, 0)) && self.int_k(f_val).is_none() {
                            bool_factors.push((b, id, cond, true, None, Bin::And, f_val));
                        } else if self.int_k(f_val) == Some((1, 1)) && self.int_k(t_val).is_none() {
                            bool_factors.push((b, id, cond, true, None, Bin::Or, t_val));
                        } else {
                            // 2) Factor shared arm out of ROBDD `select i1`:
                            //    `select c, (and x, a), a -> a & (!c | x)`
                            //    `select c, a, (and x, a) -> a & (c | x)`
                            //    `select c, (or x, a), a  -> a | (c & x)`
                            //    `select c, a, (or x, a)  -> a | (!c & x)`
                            let match_arm = |arm: V, shared: V| -> Option<(Bin, V)> {
                                let V::Inst(ai) = arm else { return None };
                                match self.insts[ai as usize].op {
                                    Op::Bin(bin @ (Bin::And | Bin::Or), u, v) => {
                                        if u == shared && v != shared {
                                            Some((bin, v))
                                        } else if v == shared && u != shared {
                                            Some((bin, u))
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            };
                            if let Some((bin, x)) = match_arm(t_val, f_val) {
                                let (neg_c, inner) = if bin == Bin::And {
                                    (true, Bin::Or)
                                } else {
                                    (false, Bin::And)
                                };
                                bool_factors.push((b, id, cond, neg_c, Some((inner, x)), bin, f_val));
                            } else if let Some((bin, x)) = match_arm(f_val, t_val) {
                                let (neg_c, inner) = if bin == Bin::And {
                                    (false, Bin::Or)
                                } else {
                                    (true, Bin::And)
                                };
                                bool_factors.push((b, id, cond, neg_c, Some((inner, x)), bin, t_val));
                            }
                        }
                    }
                    Op::Select(cond, t_val, f_val) if opt_p8 => {
                        let (cond, t_val, f_val) = (*cond, *t_val, *f_val);
                        if let Some((ballot_c, ballot_x_id)) = match_ballot_ne_zero(self, cond) {
                            let new_t =
                                match_wave_read_uniform(self, t_val, ballot_c, ballot_x_id, cond)
                                    .unwrap_or(t_val);
                            let mut new_f =
                                match_wave_first_false_uniform(self, f_val, ballot_c)
                                    .unwrap_or(f_val);
                            // Also simplify 1-level nested paired-Wave64 fallback
                            // `select(c1, u, select(c2, t2, WaveReadLaneFirst(select(c1, _, fu))))`
                            // when the inner select has a single use.
                            if new_f == f_val
                                && let V::Inst(fi) = f_val
                                && use_count[fi as usize] == 1
                                && let Op::Select(c2, t2, f2) = self.insts[fi as usize].op
                                && let Some(fu) = match_wave_first_false_uniform(self, f2, ballot_c)
                            {
                                let t2_new = match_ballot_ne_zero(self, c2)
                                    .and_then(|(bc2, bx2)| {
                                        match_wave_read_uniform(self, t2, bc2, bx2, c2)
                                    })
                                    .unwrap_or(t2);
                                op_rewrites.push((fi, Op::Select(c2, t2_new, fu)));
                                new_f = f_val;
                            }
                            if new_t != t_val || new_f != f_val {
                                if new_t == new_f {
                                    val_folds.insert(id, new_t);
                                } else {
                                    op_rewrites.push((id, Op::Select(cond, new_t, new_f)));
                                }
                            }
                        }
                    }
                    Op::Cast(Cast::Bitcast, V::Inst(si))
                        if matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Int(32))
                            && (!opt_p8 || use_count[*si as usize] == 1) =>
                    {
                        if let Op::Select(c, ta, tb) = self.insts[*si as usize].op {
                            let unpack = |v: V| -> Option<(Option<V>, Option<u32>)> {
                                match v {
                                    V::Inst(vi) => match self.insts[vi as usize].op {
                                        Op::Cast(Cast::Bitcast, src) if self.type_of(src) == ty => {
                                            Some((Some(src), None))
                                        }
                                        _ => None,
                                    },
                                    V::Const(ci) => match self.consts[ci as usize].1 {
                                        Const::Int(k) if self.types[ty.0 as usize] == TypeDef::Float => {
                                            Some((None, Some(k as u32)))
                                        }
                                        Const::Float(bits) if self.types[ty.0 as usize] == TypeDef::Int(32) => {
                                            Some((None, Some(bits)))
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                }
                            };
                            if let (Some((va, ka)), Some((vb, kb))) = (unpack(ta), unpack(tb)) {
                                // Only rewrite if at least one arm unwraps a real Bitcast instruction.
                                if va.is_some() || vb.is_some() {
                                    bitcast_const_pairs.push((id, c, va, ka, vb, kb, ty));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if val_folds.is_empty()
            && op_rewrites.is_empty()
            && wave_first_rewrites.is_empty()
            && bitcast_const_pairs.is_empty()
            && bool_factors.is_empty()
        {
            return false;
        }
        if !bool_factors.is_empty() {
            let i1t = self.int(1);
            let k_true = self.bool(true);
            let mut by_block: HashMap<usize, HashMap<u32, Vec<u32>>> = HashMap::new();
            for (blk, sel_id, cond, neg_c, inner_opt, outer_bin, shared_a) in bool_factors {
                let mut pre = Vec::new();
                let eff_c = if neg_c {
                    if let Some(orig) = self.is_bool_not_public(cond) {
                        orig
                    } else {
                        let nid = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Bin(Bin::Xor, cond, k_true),
                        });
                        pre.push(nid);
                        V::Inst(nid)
                    }
                } else {
                    cond
                };
                let rhs = if let Some((inner_bin, x)) = inner_opt {
                    let iid = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i1t,
                        op: Op::Bin(inner_bin, eff_c, x),
                    });
                    pre.push(iid);
                    V::Inst(iid)
                } else {
                    eff_c
                };
                op_rewrites.push((sel_id, Op::Bin(outer_bin, shared_a, rhs)));
                if !pre.is_empty() {
                    by_block.entry(blk).or_default().insert(sel_id, pre);
                }
            }
            for (blk, inserts) in by_block {
                let old = std::mem::take(&mut self.blocks[blk].body);
                let mut out = Vec::with_capacity(old.len() + inserts.len() * 2);
                for id in old {
                    if let Some(pre) = inserts.get(&id) {
                        out.extend_from_slice(pre);
                    }
                    out.push(id);
                }
                self.blocks[blk].body = out;
            }
        }
        for (id, c, va, ka, vb, kb, ty) in bitcast_const_pairs {
            let mk = |m: &mut Module, v: Option<V>, k: Option<u32>| -> V {
                if let Some(v) = v {
                    v
                } else {
                    let bits = k.unwrap();
                    if m.types[ty.0 as usize] == TypeDef::Float {
                        m.f32(bits)
                    } else {
                        m.i32(bits)
                    }
                }
            };
            let a = mk(self, va, ka);
            let b = mk(self, vb, kb);
            op_rewrites.push((id, Op::Select(c, a, b)));
        }
        if !wave_first_rewrites.is_empty() {
            let i32t = self.int(32);
            let op118 = self.i32(118);
            for (id, val, suffix, ty) in wave_first_rewrites {
                let fname = format!("dx.op.waveReadLaneFirst.{suffix}");
                let fty = self.func_ty(ty, vec![i32t, ty]);
                let V::Func(fid) = self.function(&fname, fty, Some(super::Attr::NoUnwind), false)
                else {
                    unreachable!()
                };
                op_rewrites.push((id, Op::Call(fid, vec![op118, val])));
            }
        }
        for (id, op) in op_rewrites {
            if !val_folds.contains_key(&id) {
                self.insts[id as usize].op = op;
            }
        }
        if !val_folds.is_empty() {
            let resolve = |map: &HashMap<u32, V>, mut v: V| -> V {
                for _ in 0..8 {
                    if let V::Inst(id) = v
                        && let Some(&next) = map.get(&id)
                    {
                        v = next;
                    } else {
                        break;
                    }
                }
                v
            };
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                        *v = resolve(&val_folds, *v);
                    });
                }
                if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term {
                    *cond = resolve(&val_folds, *cond);
                }
            }
        }
        true
    }

    /// Pass 13 (P10): backward demanded-lane-mask dataflow and `select`/`and`/`or`
    /// operand bypass. In paired Wave64 shaders, consecutive instructions guarded by
    /// the same lane execution mask emit `bitcast -> select(m, val, old) -> bitcast`
    /// chains and `and(m, cmp(select(m, a, b), y))` / `and(m, xor(and(m, x), true))`.
    /// Propagating boolean facts backward along pure lane-local ops (stopping with
    /// `Top` at `Phi`, control flow, memory, division, and all `Wave`/`Quad`/`Deriv`
    /// ops, and enforcing strict RPO asymmetry on `and`/`or` to stay acyclic) lets
    /// guarded consumers bypass intermediate `select`s and redundant mask terms
    /// bit-for-bit losslessly.
    pub(super) fn p10_mask_select_peepholes(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        const MAX_FACTS: usize = 16;
        let k_true = self.bool(true);
        let k_false = self.bool(false);
        let tree = self.dominator_tree();

        let n_insts = self.insts.len();
        let mut rpo_pos = vec![0u32; n_insts];
        let mut order_insts: Vec<u32> = Vec::with_capacity(n_insts);
        let mut tick = 1u32;
        for &b in &tree.order {
            for &pid in &self.blocks[b].phis {
                rpo_pos[pid as usize] = tick;
                tick = tick.saturating_add(1);
            }
            for &id in &self.blocks[b].body {
                rpo_pos[id as usize] = tick;
                tick = tick.saturating_add(1);
                order_insts.push(id);
            }
        }
        if order_insts.is_empty() {
            return false;
        }

        let is_i1 = |m: &Module, id: u32| -> bool {
            m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Int(1)
        };
        let is_pure_lane_local = |m: &Module, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, _, _) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    Module::is_speculatable_pure_call(name)
                }
                _ => false,
            }
        };

        fn expand_facts(
            m: &Module,
            v: V,
            pol: bool,
            depth: u32,
            out: &mut Vec<(u32, bool)>,
        ) {
            if out.len() >= MAX_FACTS {
                return;
            }
            let V::Inst(id) = v else { return };
            if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Int(1) {
                return;
            }
            if !out.contains(&(id, pol)) {
                out.push((id, pol));
            }
            if depth == 0 || out.len() >= MAX_FACTS {
                return;
            }
            match m.insts[id as usize].op {
                Op::Bin(Bin::Xor, a, b) => {
                    if m.int_value(b) == Some(-1) {
                        expand_facts(m, a, !pol, depth - 1, out);
                    } else if m.int_value(a) == Some(-1) {
                        expand_facts(m, b, !pol, depth - 1, out);
                    }
                }
                Op::Bin(Bin::And, a, b) if pol => {
                    expand_facts(m, a, true, depth - 1, out);
                    expand_facts(m, b, true, depth - 1, out);
                }
                Op::Bin(Bin::Or, a, b) if !pol => {
                    expand_facts(m, a, false, depth - 1, out);
                    expand_facts(m, b, false, depth - 1, out);
                }
                _ => {}
            }
        }

        let make_expanded = |m: &Module, v: V, pol: bool| -> Vec<(u32, bool)> {
            let mut out = Vec::with_capacity(8);
            expand_facts(m, v, pol, 6, &mut out);
            out.sort_unstable();
            out.dedup();
            out
        };

        let union_facts = |base: &[(u32, bool)], extra: &[(u32, bool)]| -> Vec<(u32, bool)> {
            if base.is_empty() {
                return extra.to_vec();
            }
            if extra.is_empty() {
                return base.to_vec();
            }
            let mut out = Vec::with_capacity((base.len() + extra.len()).min(MAX_FACTS));
            for &f in extra {
                if out.len() < MAX_FACTS {
                    out.push(f);
                }
            }
            for &f in base {
                if out.len() >= MAX_FACTS {
                    break;
                }
                if !out.contains(&f) {
                    out.push(f);
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        };

        let join_top = |slot: &mut Option<Vec<(u32, bool)>>| {
            match slot {
                Some(v) => v.clear(),
                None => *slot = Some(Vec::new()),
            }
        };

        let join_facts = |slot: &mut Option<Vec<(u32, bool)>>, incoming: &[(u32, bool)]| {
            match slot {
                None => *slot = Some(incoming.to_vec()),
                Some(cur) => {
                    if cur.is_empty() {
                        return;
                    }
                    if incoming.is_empty() {
                        cur.clear();
                    } else {
                        cur.retain(|f| incoming.binary_search(f).is_ok());
                    }
                }
            }
        };

        let mut demand: Vec<Option<Vec<(u32, bool)>>> = vec![None; n_insts];

        // Seed observable roots with `Top` (empty fact set).
        for &b in &tree.order {
            for &pid in &self.blocks[b].phis {
                for_each_operand(&self.insts[pid as usize].op, |v| {
                    if let V::Inst(u) = v {
                        join_top(&mut demand[u as usize]);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                join_top(&mut demand[c as usize]);
            }
        }
        for &id in &order_insts {
            if !is_pure_lane_local(self, id) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        join_top(&mut demand[u as usize]);
                    }
                });
            }
        }

        // Backward dataflow over pure lane-local ops in reverse RPO order.
        for &id in order_insts.iter().rev() {
            if !is_pure_lane_local(self, id) {
                continue;
            }
            let Some(d_cur) = demand[id as usize].clone() else {
                continue;
            };
            match &self.insts[id as usize].op {
                Op::Select(c, t, f) => {
                    let (c, t, f) = (*c, *t, *f);
                    if let V::Inst(ci) = c {
                        join_facts(&mut demand[ci as usize], &d_cur);
                    }
                    if let V::Inst(ti) = t {
                        let extra = make_expanded(self, c, true);
                        let merged = union_facts(&d_cur, &extra);
                        join_facts(&mut demand[ti as usize], &merged);
                    }
                    if let V::Inst(fi) = f {
                        let extra = make_expanded(self, c, false);
                        let merged = union_facts(&d_cur, &extra);
                        join_facts(&mut demand[fi as usize], &merged);
                    }
                }
                Op::Bin(op @ (Bin::And | Bin::Or), a, b) if is_i1(self, id) => {
                    let (op, a, b) = (*op, *a, *b);
                    let pol = op == Bin::And;
                    if let (V::Inst(ai), V::Inst(bi)) = (a, b)
                        && rpo_pos[ai as usize] != rpo_pos[bi as usize]
                    {
                        let (g, p) = if rpo_pos[ai as usize] < rpo_pos[bi as usize] {
                            (ai, bi)
                        } else {
                            (bi, ai)
                        };
                        join_facts(&mut demand[g as usize], &d_cur);
                        let extra = make_expanded(self, V::Inst(g), pol);
                        let merged = union_facts(&d_cur, &extra);
                        join_facts(&mut demand[p as usize], &merged);
                    } else {
                        for v in [a, b] {
                            if let V::Inst(u) = v {
                                join_facts(&mut demand[u as usize], &d_cur);
                            }
                        }
                    }
                }
                other => {
                    for_each_operand(other, |v| {
                        if let V::Inst(u) = v {
                            join_facts(&mut demand[u as usize], &d_cur);
                        }
                    });
                }
            }
        }

        let lookup_fact = |facts: &[(u32, bool)], vid: u32| -> Option<bool> {
            let has_t = facts.binary_search(&(vid, true)).is_ok();
            let has_f = facts.binary_search(&(vid, false)).is_ok();
            match (has_t, has_f) {
                (true, false) => Some(true),
                (false, true) => Some(false),
                _ => None,
            }
        };

        let simplify_val = |m: &Module, mut v: V, facts: &[(u32, bool)]| -> V {
            if facts.is_empty() {
                return v;
            }
            for _ in 0..8 {
                let V::Inst(vid) = v else { break };
                if is_i1(m, vid)
                    && let Some(pol) = lookup_fact(facts, vid)
                {
                    return if pol { k_true } else { k_false };
                }
                if let Op::Select(sc, st, sf) = m.insts[vid as usize].op {
                    let chosen = match sc {
                        V::Inst(sc_id) => lookup_fact(facts, sc_id),
                        _ => m.int_value(sc).map(|k| k != 0),
                    };
                    if let Some(pol) = chosen {
                        v = if pol { st } else { sf };
                        continue;
                    }
                }
                break;
            }
            v
        };

        // Collect all in-place operand rewrites from the immutable snapshot.
        let mut rewrites: Vec<(u32, Op)> = Vec::new();
        for &id in &order_insts {
            if !is_pure_lane_local(self, id) {
                continue;
            }
            let Some(ref d_u) = demand[id as usize] else {
                continue;
            };
            match &self.insts[id as usize].op {
                Op::Select(c, t, f) => {
                    let (c, t, f) = (*c, *t, *f);
                    let c_new = simplify_val(self, c, d_u);
                    let t_facts = union_facts(d_u, &make_expanded(self, c, true));
                    let f_facts = union_facts(d_u, &make_expanded(self, c, false));
                    let t_new = simplify_val(self, t, &t_facts);
                    let f_new = simplify_val(self, f, &f_facts);
                    if (c_new, t_new, f_new) != (c, t, f) {
                        rewrites.push((id, Op::Select(c_new, t_new, f_new)));
                    }
                }
                Op::Bin(op @ (Bin::And | Bin::Or), a, b) if is_i1(self, id) => {
                    let (op, a, b) = (*op, *a, *b);
                    let pol = op == Bin::And;
                    let (a_new, b_new) = if let (V::Inst(ai), V::Inst(bi)) = (a, b)
                        && rpo_pos[ai as usize] != rpo_pos[bi as usize]
                    {
                        if rpo_pos[ai as usize] < rpo_pos[bi as usize] {
                            let an = simplify_val(self, a, d_u);
                            let bf = union_facts(d_u, &make_expanded(self, a, pol));
                            let bn = simplify_val(self, b, &bf);
                            (an, bn)
                        } else {
                            let bn = simplify_val(self, b, d_u);
                            let af = union_facts(d_u, &make_expanded(self, b, pol));
                            let an = simplify_val(self, a, &af);
                            (an, bn)
                        }
                    } else if !d_u.is_empty() {
                        (simplify_val(self, a, d_u), simplify_val(self, b, d_u))
                    } else {
                        (a, b)
                    };
                    if (a_new, b_new) != (a, b) {
                        rewrites.push((id, Op::Bin(op, a_new, b_new)));
                    }
                }
                other if !d_u.is_empty() => {
                    let mut cloned = other.clone();
                    let mut mod_any = false;
                    for_each_operand_mut(&mut cloned, |v| {
                        let nv = simplify_val(self, *v, d_u);
                        if nv != *v {
                            *v = nv;
                            mod_any = true;
                        }
                    });
                    if mod_any {
                        rewrites.push((id, cloned));
                    }
                }
                _ => {}
            }
        }

        if rewrites.is_empty() {
            return false;
        }
        for (id, op) in rewrites {
            self.insts[id as usize].op = op;
        }
        true
    }

    /// Pass 9 (P7c): CFG simplification — bypasses single-pred empty trampoline
    /// blocks (outside loop headers), folds `CondBr(c, J, J)` with identical PHI
    /// inputs to `Br(J)`, and merges single-pred single-succ straight-line blocks.
    pub(super) fn simplify_cfg_empty_blocks(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..32 {
            if self.blocks.is_empty() {
                break;
            }
            let tree = self.dominator_tree();
            let mut loop_headers: HashSet<usize> = HashSet::new();
            for &b in &tree.order {
                for &s in successors(self.blocks[b].term).iter() {
                    if dominates(&tree.idom, s, b) {
                        loop_headers.insert(s);
                    }
                }
            }
            let mut changed = false;

            // 1) Fold `CondBr(_, j, j)` when `j`'s PHIs agree on both edges from `b`.
            for &b in &tree.order {
                if let Some(Term::CondBr(_, t, f)) = self.blocks[b].term
                    && t == f
                {
                    let can_fold = self.blocks[t].phis.iter().all(|&pid| {
                        if let Op::Phi(ref inc) = self.insts[pid as usize].op {
                            let mut vals = inc.iter().filter(|&&(_, p)| p == b).map(|&(v, _)| v);
                            if let Some(first) = vals.next() {
                                vals.all(|v| v == first)
                            } else {
                                true
                            }
                        } else {
                            false
                        }
                    });
                    if can_fold {
                        for &pid in &self.blocks[t].phis {
                            if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                                let mut kept_one = false;
                                inc.retain(|&(_, p)| {
                                    if p != b {
                                        true
                                    } else if !kept_one {
                                        kept_one = true;
                                        true
                                    } else {
                                        false
                                    }
                                });
                            }
                        }
                        self.blocks[b].term = Some(Term::Br(t));
                        changed = true;
                    }
                }
            }
            if changed {
                any_changed = true;
                continue;
            }

            // 2) Bypass all non-overlapping single-pred empty trampolines `p -> t -> j`
            //    in one dominator sweep when `p` has no other edge to `j`.
            let mut touched: HashSet<usize> = HashSet::new();
            let mut bypassed_any = false;
            for &t in &tree.order {
                if t == 0
                    || !self.blocks[t].phis.is_empty()
                    || !self.blocks[t].body.is_empty()
                {
                    continue;
                }
                let Some(Term::Br(j)) = self.blocks[t].term else {
                    continue;
                };
                if j == t || loop_headers.contains(&j) {
                    continue;
                }
                if tree.preds[t].len() != 1 {
                    continue;
                }
                let p = tree.preds[t][0];
                if p == t
                    || p == j
                    || touched.contains(&p)
                    || touched.contains(&t)
                    || touched.contains(&j)
                {
                    continue;
                }
                // `p` must not already jump to `j` on another edge.
                let dup_edge = match self.blocks[p].term {
                    Some(Term::Br(_)) => tree.preds[j].contains(&p),
                    Some(Term::CondBr(_, a, b)) => {
                        let other = if a == t { b } else { a };
                        other == j || tree.preds[j].contains(&p)
                    }
                    _ => true,
                };
                if dup_edge {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(ref mut dst)) if *dst == t => *dst = j,
                    Some(Term::CondBr(_, ref mut a, ref mut b)) => {
                        if *a == t {
                            *a = j;
                        }
                        if *b == t {
                            *b = j;
                        }
                    }
                    _ => {}
                }
                for &pid in &self.blocks[j].phis {
                    if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                        for (_, pred_b) in inc.iter_mut() {
                            if *pred_b == t {
                                *pred_b = p;
                            }
                        }
                    }
                }
                self.blocks[t].term = None;
                touched.insert(p);
                touched.insert(t);
                touched.insert(j);
                bypassed_any = true;
            }
            if bypassed_any {
                any_changed = true;
                continue;
            }

            // 3) Merge all non-overlapping straight-line pairs `p -> s` in one sweep.
            let mut merged_any = false;
            for &p in &tree.order {
                let Some(Term::Br(s)) = self.blocks[p].term else {
                    continue;
                };
                if s == 0
                    || s == p
                    || !self.blocks[s].phis.is_empty()
                    || tree.preds[s] != [p]
                    || touched.contains(&p)
                    || touched.contains(&s)
                {
                    continue;
                }
                let s_term = self.blocks[s].term;
                if successors(s_term)
                    .iter()
                    .any(|&succ| touched.contains(&succ) || tree.preds[succ].contains(&p))
                {
                    continue;
                }
                let s_body = std::mem::take(&mut self.blocks[s].body);
                let s_term = self.blocks[s].term.take();
                self.blocks[p].body.extend(s_body);
                self.blocks[p].term = s_term;
                for &succ in successors(s_term).iter() {
                    for &pid in &self.blocks[succ].phis {
                        if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                            for (_, pred_b) in inc.iter_mut() {
                                if *pred_b == s {
                                    *pred_b = p;
                                }
                            }
                        }
                    }
                    touched.insert(succ);
                }
                touched.insert(p);
                touched.insert(s);
                merged_any = true;
            }
            if merged_any {
                any_changed = true;
                continue;
            }

            break;
        }
        any_changed
    }

    /// Pass 10 (P7c): correlated-branch jump threading — when empty join block `J`
    /// branches on `CondBr(c, T, F)` and predecessor `P -> Br(J)` is strictly
    /// dominated by a branch edge proving `c == true` (`target = T`) or `c == false`
    /// (`target = F`), redirects `P -> target` directly whenever no use of `J`'s
    /// PHIs is reachable from `target` without passing through `J`.
    pub(super) fn thread_correlated_branches(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            if self.blocks.is_empty() {
                break;
            }
            let tree = self.dominator_tree();
            let n = self.blocks.len();
            // Dominating branch facts per block: `(cond, pol)` guaranteed on all paths to `b`.
            let mut facts: Vec<Vec<(V, bool)>> = vec![Vec::new(); n];
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                let dom = tree.idom[b];
                if dom != usize::MAX {
                    facts[b] = facts[dom].clone();
                }
                if let [p] = tree.preds[b][..]
                    && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                    && t != f
                {
                    facts[b].push((c, b == t));
                }
            }

            let mut candidate: Option<(usize, usize, usize)> = None;
            for &j in &tree.order {
                if j == 0 || !self.blocks[j].body.is_empty() || tree.preds[j].len() < 2 {
                    continue;
                }
                let Some(Term::CondBr(cj, tj, fj)) = self.blocks[j].term else {
                    continue;
                };
                if tj == fj {
                    continue;
                }
                let j_phis: HashSet<u32> = self.blocks[j].phis.iter().copied().collect();
                for &p in &tree.preds[j] {
                    if p == j || !matches!(self.blocks[p].term, Some(Term::Br(dst)) if dst == j) {
                        continue;
                    }
                    let known = facts[p].iter().find_map(|&(fc, fpol)| {
                        if bool_equiv(self, fc, cj, true) {
                            Some(fpol)
                        } else if bool_equiv(self, fc, cj, false) {
                            Some(!fpol)
                        } else {
                            None
                        }
                    });
                    let Some(val) = known else { continue };
                    let target = if val { tj } else { fj };
                    if target == j || target == p || tree.preds[target].contains(&p) {
                        continue;
                    }
                    // Safety: `target` (and anything reachable from `target` without going
                    // through `j`) must not use `j`'s PHIs (and if `target` has PHIs, they
                    // must have an entry from `j` that doesn't depend on `j`'s PHIs).
                    if !j_phis.is_empty() {
                        let mut visited = vec![false; n];
                        let mut stack = vec![target];
                        visited[target] = true;
                        let mut uses_j_phi = false;
                        while let Some(cur) = stack.pop() {
                            if cur == j {
                                continue;
                            }
                            for &id in self.blocks[cur].phis.iter().chain(&self.blocks[cur].body) {
                                for_each_operand(&self.insts[id as usize].op, |v| {
                                    if let V::Inst(u) = v && j_phis.contains(&u) {
                                        uses_j_phi = true;
                                    }
                                });
                            }
                            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[cur].term
                                && j_phis.contains(&u)
                            {
                                uses_j_phi = true;
                            }
                            if uses_j_phi {
                                break;
                            }
                            for &s in successors(self.blocks[cur].term).iter() {
                                if !visited[s] {
                                    visited[s] = true;
                                    stack.push(s);
                                }
                            }
                        }
                        if uses_j_phi {
                            continue;
                        }
                    }
                    // If `target` has PHIs, verify every PHI has an entry from `j`.
                    let phis_ok = self.blocks[target].phis.iter().all(|&pid| {
                        matches!(&self.insts[pid as usize].op, Op::Phi(inc) if inc.iter().any(|&(_, pb)| pb == j))
                    });
                    if !phis_ok {
                        continue;
                    }
                    candidate = Some((p, j, target));
                    break;
                }
                if candidate.is_some() {
                    break;
                }
            }

            let Some((p, j, target)) = candidate else {
                break;
            };
            self.blocks[p].term = Some(Term::Br(target));
            for &pid in &self.blocks[j].phis {
                if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                    inc.retain(|&(_, pb)| pb != p);
                }
            }
            for &pid in &self.blocks[target].phis {
                if let Op::Phi(ref mut inc) = self.insts[pid as usize].op
                    && let Some(&(v_from_j, _)) = inc.iter().find(|&&(_, pb)| pb == j)
                {
                    inc.push((v_from_j, p));
                }
            }
            any_changed = true;
        }
        any_changed
    }

    /// Pass 11 (P7c): flattens tiny lane-local pure-ALU `WaveAllTrue` / `WaveAnyTrue`
    /// skip-guards (such as paired Wave64 `switch` ladders in `CS_ShadowRenderTiled`)
    /// after mathematically proving that every join PHI evaluates identically on
    /// `Body` whenever the skip condition holds for every active lane.
    pub(super) fn flatten_tiny_wave_guards(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..128 {
            if self.blocks.is_empty() {
                break;
            }
            let tree = self.dominator_tree();
            let mut candidate: Option<(usize, usize, usize, usize, usize)> = None;

            for &b in tree.order.iter().rev() {
                let Some(Term::CondBr(V::Inst(wi), t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let Op::Call(wf, ref wargs) = self.insts[wi as usize].op else {
                    continue;
                };
                if wargs.len() != 2 {
                    continue;
                }
                let wname = self.funcs[wf as usize].name.as_str();
                // `(skip_block, body_block, cond_val, skip_cond_pol)`
                let (skip, body, cond, skip_pol) = match (wname, const_u32(self, wargs[0])) {
                    ("dx.op.waveAllTrue", Some(114)) => (t, f, wargs[1], true),
                    ("dx.op.waveAnyTrue", Some(113)) => (f, t, wargs[1], false),
                    _ => continue,
                };
                if body == b || skip == b || tree.preds[body] != [b] || !self.blocks[body].phis.is_empty() {
                    continue;
                }
                let Some(Term::Br(join)) = self.blocks[body].term else {
                    continue;
                };
                if join == b || join == body {
                    continue;
                }
                // `skip` is either `join` directly, or an empty single-pred trampoline `b -> skip -> join`.
                let skip_pred = if skip == join {
                    b
                } else if tree.preds[skip] == [b]
                    && self.blocks[skip].phis.is_empty()
                    && self.blocks[skip].body.is_empty()
                    && matches!(self.blocks[skip].term, Some(Term::Br(sj)) if sj == join)
                {
                    skip
                } else {
                    continue;
                };
                // Avoid creating a duplicate edge `b -> join` if `join` already has `b` via another path.
                if skip_pred != b && tree.preds[join].contains(&b) {
                    continue;
                }
                // Check `body` contains ONLY pure, cheap, non-trapping lane-local ops (no calls/mem/div).
                let mut all_pure = true;
                let mut int_bool_only = true;
                for &id in &self.blocks[body].body {
                    let ty = self.insts[id as usize].ty;
                    match self.insts[id as usize].op {
                        Op::Bin(op, _, _) => {
                            if matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) {
                                all_pure = false;
                                break;
                            }
                            if !matches!(op, Bin::And | Bin::Or | Bin::Xor)
                                || !matches!(self.types[ty.0 as usize], TypeDef::Int(_))
                            {
                                int_bool_only = false;
                            }
                        }
                        Op::Cmp(p, _, _) => {
                            if p < 32 {
                                int_bool_only = false;
                            }
                        }
                        Op::Select(..) => {
                            if !matches!(self.types[ty.0 as usize], TypeDef::Int(_)) {
                                int_bool_only = false;
                            }
                        }
                        Op::Cast(..) | Op::Extract(..) => {
                            int_bool_only = false;
                        }
                        _ => {
                            all_pure = false;
                            break;
                        }
                    }
                }
                if !all_pure {
                    continue;
                }
                let cap = if int_bool_only { 64 } else { 16 };
                if self.blocks[body].body.len() > cap {
                    continue;
                }

                // Collect boolean implications guaranteed in every active lane when `cond == skip_pol`.
                let mut known_bool: HashMap<V, bool> = HashMap::new();
                let mut imply_stack = vec![(cond, skip_pol)];
                while let Some((bv, pol)) = imply_stack.pop() {
                    if known_bool.insert(bv, pol).is_some() {
                        continue;
                    }
                    if let V::Inst(bi) = bv {
                        match self.insts[bi as usize].op {
                            Op::Bin(Bin::Or, x, y) if !pol => {
                                imply_stack.push((x, false));
                                imply_stack.push((y, false));
                            }
                            Op::Bin(Bin::And, x, y) if pol => {
                                imply_stack.push((x, true));
                                imply_stack.push((y, true));
                            }
                            Op::Bin(Bin::Xor, x, y) => {
                                if self.int_value(y) == Some(-1) {
                                    imply_stack.push((x, !pol));
                                } else if self.int_value(x) == Some(-1) {
                                    imply_stack.push((y, !pol));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // Helper: does `known_bool` prove `v` has constant boolean value?
                let eval_bool = |kb: &HashMap<V, bool>, v: V| -> Option<bool> {
                    if let Some(&p) = kb.get(&v) {
                        return Some(p);
                    }
                    if self.types[self.type_of(v).0 as usize] == TypeDef::Int(1)
                        && let Some(k) = self.int_value(v)
                    {
                        return Some(k != 0);
                    }
                    // Check `bool_equiv` against implied booleans (handles De Morgan & flipped `icmp`).
                    for (&kv, &kp) in kb {
                        if bool_equiv(self, kv, v, true) {
                            return Some(kp);
                        }
                        if bool_equiv(self, kv, v, false) {
                            return Some(!kp);
                        }
                    }
                    // Check De Morgan `!(p && q) == true` implied by `(!p || !q) == true`.
                    if let V::Inst(ai) = v
                        && let Op::Bin(Bin::And, x, y) = self.insts[ai as usize].op
                    {
                        for (&kv, &kp) in kb {
                            if kp
                                && let V::Inst(oi) = kv
                                && let Op::Bin(Bin::Or, ox, oy) = self.insts[oi as usize].op
                                && ((bool_equiv(self, ox, x, false) && bool_equiv(self, oy, y, false))
                                    || (bool_equiv(self, ox, y, false) && bool_equiv(self, oy, x, false)))
                            {
                                return Some(false);
                            }
                        }
                    }
                    None
                };

                // Symbolically evaluate `body` under `known_bool`.
                let mut sym: HashMap<u32, V> = HashMap::new();
                let res_sym = |sym: &HashMap<u32, V>, mut v: V| -> V {
                    for _ in 0..8 {
                        if let V::Inst(u) = v
                            && let Some(&next) = sym.get(&u)
                        {
                            v = next;
                        } else {
                            break;
                        }
                    }
                    v
                };
                for &id in &self.blocks[body].body {
                    match self.insts[id as usize].op {
                        Op::Bin(Bin::And, a, b_op)
                            if self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Int(1) =>
                        {
                            let a = res_sym(&sym, a);
                            let b_op = res_sym(&sym, b_op);
                            if eval_bool(&known_bool, V::Inst(id)) == Some(false)
                                || eval_bool(&known_bool, a) == Some(false)
                                || eval_bool(&known_bool, b_op) == Some(false)
                            {
                                known_bool.insert(V::Inst(id), false);
                            } else if eval_bool(&known_bool, a) == Some(true)
                                && eval_bool(&known_bool, b_op) == Some(true)
                            {
                                known_bool.insert(V::Inst(id), true);
                            }
                        }
                        Op::Bin(Bin::Or, a, b_op)
                            if self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Int(1) =>
                        {
                            let a = res_sym(&sym, a);
                            let b_op = res_sym(&sym, b_op);
                            if eval_bool(&known_bool, a) == Some(true)
                                || eval_bool(&known_bool, b_op) == Some(true)
                            {
                                known_bool.insert(V::Inst(id), true);
                            } else if eval_bool(&known_bool, a) == Some(false)
                                && eval_bool(&known_bool, b_op) == Some(false)
                            {
                                known_bool.insert(V::Inst(id), false);
                            }
                        }
                        Op::Select(sc, st, sf) => {
                            let sc = res_sym(&sym, sc);
                            let st = res_sym(&sym, st);
                            let sf = res_sym(&sym, sf);
                            match eval_bool(&known_bool, sc) {
                                Some(true) => {
                                    sym.insert(id, st);
                                }
                                Some(false) => {
                                    sym.insert(id, sf);
                                }
                                None if st == sf => {
                                    sym.insert(id, st);
                                }
                                None => {}
                            }
                        }
                        _ => {}
                    }
                }

                // Verify EVERY PHI in `join` evaluates to `v_skip` when running `body` under `skip`.
                let all_match = self.blocks[join].phis.iter().all(|&pid| {
                    let Op::Phi(ref inc) = self.insts[pid as usize].op else {
                        return false;
                    };
                    let v_skip = inc.iter().find(|&&(_, p)| p == skip_pred).map(|&(v, _)| v);
                    let v_body = inc.iter().find(|&&(_, p)| p == body).map(|&(v, _)| v);
                    match (v_skip, v_body) {
                        (Some(vs), Some(vb)) => res_sym(&sym, vb) == vs,
                        _ => false,
                    }
                });
                if all_match {
                    candidate = Some((b, skip, skip_pred, body, join));
                    break;
                }
            }

            let Some((b, skip, skip_pred, body, join)) = candidate else {
                break;
            };
            let body_insts = std::mem::take(&mut self.blocks[body].body);
            self.blocks[b].body.extend(body_insts);
            self.blocks[b].term = Some(Term::Br(join));
            self.blocks[body].term = None;
            if skip != join {
                self.blocks[skip].term = None;
            }
            for &pid in &self.blocks[join].phis {
                if let Op::Phi(ref mut inc) = self.insts[pid as usize].op {
                    inc.retain(|&(_, p)| p != skip_pred);
                    for (_, p) in inc.iter_mut() {
                        if *p == body {
                            *p = b;
                        }
                    }
                }
            }
            any_changed = true;
        }
        any_changed
    }

    /// Pass 12 (P8): bit-exact Blackwell float guard & idempotent unary cleanup:
    /// 1. Eliminates dead `Log`/`Sqrt`/`Rsqrt` negative-NaN guards (`fcmp olt x, 0.0`)
    ///    and folds zero-comparisons (`olt`, `uge`, `oge`, `ult`, `ogt`, `ule`, `oeq`,
    ///    `une`, `ord`, `uno`) using O(N) `FloatBounds` + dominating `CondBr` facts.
    /// 2. Collapses idempotent float unaries (`Saturate(Saturate)`, `FAbs(FAbs|Saturate|
    ///    UiToFp|min_pos)`, `Round_*(Round_*|UiToFp|SiToFp)`).
    pub(super) fn simplify_p8_float_guards(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let fb = FloatBounds::compute(self, &tree, true);
        let k_true = self.bool(true);
        let k_false = self.bool(false);

        let normalize_zero_fcmp = |m: &Module, p: u8, a: V, b: V| -> Option<(V, u8)> {
            if m.float_k(b) == Some(0.0) {
                Some((a, p))
            } else if m.float_k(a) == Some(0.0) {
                let swapped = match p {
                    pred::OLT => pred::OGT,
                    pred::OLE => pred::OGE,
                    pred::OGT => pred::OLT,
                    pred::OGE => pred::OLE,
                    pred::ULT => pred::UGT,
                    pred::ULE => pred::UGE,
                    pred::UGT => pred::ULT,
                    pred::UGE => pred::ULE,
                    pred::OEQ | pred::ONE | pred::UEQ | pred::UNE => p,
                    _ => return None,
                };
                Some((b, swapped))
            } else {
                None
            }
        };

        let mut replace: HashMap<u32, V> = HashMap::new();
        let mut extra_never_neg: HashSet<u32> = HashSet::new();
        let mut extra_nonneg: HashSet<u32> = HashSet::new();

        enum FStep {
            Enter(usize),
            Leave(Option<u32>, Option<u32>),
        }
        let mut stack = vec![FStep::Enter(0)];

        while let Some(step) = stack.pop() {
            let b = match step {
                FStep::Leave(nn_rem, nonneg_rem) => {
                    if let Some(v) = nn_rem {
                        extra_never_neg.remove(&v);
                    }
                    if let Some(v) = nonneg_rem {
                        extra_nonneg.remove(&v);
                    }
                    continue;
                }
                FStep::Enter(b) => b,
            };

            let mut added_nn = None;
            let mut added_nonneg = None;
            if tree.preds[b].len() == 1
                && let Some(Term::CondBr(mut cond, t, f)) = self.blocks[tree.preds[b][0]].term
                && t != f
                && (t == b || f == b)
            {
                let mut pol = t == b;
                for _ in 0..4 {
                    if let Some(inner) = self.is_bool_not_public(cond) {
                        cond = inner;
                        pol = !pol;
                    } else {
                        break;
                    }
                }
                if let V::Inst(ci) = cond
                    && let Op::Cmp(p, a, b_op) = self.insts[ci as usize].op
                {
                    let eff_p = if pol { p } else { opposite(p) };
                    if let Some((V::Inst(vid), np)) = normalize_zero_fcmp(self, eff_p, a, b_op) {
                        match np {
                            pred::OGE | pred::OGT => {
                                if extra_nonneg.insert(vid) {
                                    added_nonneg = Some(vid);
                                }
                                if extra_never_neg.insert(vid) {
                                    added_nn = Some(vid);
                                }
                            }
                            pred::UGE => {
                                if extra_never_neg.insert(vid) {
                                    added_nn = Some(vid);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            for &id in &self.blocks[b].body {
                let ty = self.insts[id as usize].ty;
                match &self.insts[id as usize].op {
                    Op::Cmp(p, a, b_op) => {
                        let (p, a, b_op) = (*p, *a, *b_op);
                        if !matches!(self.types[self.type_of(a).0 as usize], TypeDef::Float) {
                            continue;
                        }
                        let is_never_neg = |v: V| -> bool {
                            fb.never_neg(self, v)
                                || matches!(v, V::Inst(vid) if extra_never_neg.contains(&vid))
                        };
                        let is_nonneg = |v: V| -> bool {
                            fb.nonneg(self, v)
                                || matches!(v, V::Inst(vid) if extra_nonneg.contains(&vid))
                        };
                        let is_non_nan = |v: V| -> bool { fb.bound(self, v).is_some() || is_nonneg(v) };
                        let inf_cmp = |p: u8, lhs: V, rhs: V| -> Option<bool> {
                            let (x, np, pos_inf) = if self.float_k(rhs).is_some_and(|k| k.is_infinite()) {
                                (lhs, p, self.float_k(rhs).unwrap().is_sign_positive())
                            } else if self.float_k(lhs).is_some_and(|k| k.is_infinite()) {
                                let swapped = match p {
                                    pred::OLT => pred::OGT,
                                    pred::OLE => pred::OGE,
                                    pred::OGT => pred::OLT,
                                    pred::OGE => pred::OLE,
                                    pred::ULT => pred::UGT,
                                    pred::ULE => pred::UGE,
                                    pred::UGT => pred::ULT,
                                    pred::UGE => pred::ULE,
                                    pred::OEQ | pred::ONE | pred::UEQ | pred::UNE => p,
                                    _ => return None,
                                };
                                (rhs, swapped, self.float_k(lhs).unwrap().is_sign_positive())
                            } else {
                                return None;
                            };
                            if fb.bound(self, x).is_none() {
                                return None;
                            }
                            match (pos_inf, np) {
                                (true, pred::UGE | pred::OGE | pred::OEQ | pred::UEQ) => Some(false),
                                (true, pred::OLT | pred::ULT | pred::UNE | pred::ONE) => Some(true),
                                (false, pred::ULE | pred::OLE | pred::OEQ | pred::UEQ) => Some(false),
                                (false, pred::OGT | pred::UGT | pred::UNE | pred::ONE) => Some(true),
                                _ => None,
                            }
                        };
                        let folded = if p == pred::ORD && is_non_nan(a) && is_non_nan(b_op) {
                            Some(true)
                        } else if p == pred::UNO && is_non_nan(a) && is_non_nan(b_op) {
                            Some(false)
                        } else if let Some(v) = inf_cmp(p, a, b_op) {
                            Some(v)
                        } else if let Some((x, np)) = normalize_zero_fcmp(self, p, a, b_op) {
                            match np {
                                pred::OLT if is_never_neg(x) => Some(false),
                                pred::UGE if is_never_neg(x) => Some(true),
                                pred::OGE if is_nonneg(x) => Some(true),
                                pred::ULT if is_nonneg(x) => Some(false),
                                pred::OGT if fb.min_pos(self, x).is_some() => Some(true),
                                pred::ULE if fb.min_pos(self, x).is_some() => Some(false),
                                pred::OEQ if fb.nonzero(self, x) => Some(false),
                                pred::UNE if fb.nonzero(self, x) => Some(true),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(val) = folded {
                            replace.insert(id, if val { k_true } else { k_false });
                        }
                    }
                    Op::Call(f, args)
                        if args.len() == 2
                            && matches!(self.types[ty.0 as usize], TypeDef::Float)
                            && self.funcs[*f as usize].name == "dx.op.unary.f32" =>
                    {
                        let Some(op) = const_u32(self, args[0]) else {
                            continue;
                        };
                        let x = args[1];
                        let redundant = match op {
                            // FAbs(FAbs | Saturate | UiToFp | min_pos) -> x
                            6 => {
                                fb.min_pos(self, x).is_some()
                                    || matches!(x, V::Inst(xi) if match &self.insts[xi as usize].op {
                                        Op::Cast(Cast::UiToFp, _) => true,
                                        Op::Call(xf, xargs)
                                            if xargs.len() == 2
                                                && self.funcs[*xf as usize].name == "dx.op.unary.f32" =>
                                        {
                                            matches!(const_u32(self, xargs[0]), Some(6 | 7))
                                        }
                                        _ => false,
                                    })
                            }
                            // Saturate(Saturate(v)) -> Saturate(v)
                            7 => matches!(x, V::Inst(xi) if matches!(
                                &self.insts[xi as usize].op,
                                Op::Call(xf, xargs)
                                    if xargs.len() == 2
                                        && self.funcs[*xf as usize].name == "dx.op.unary.f32"
                                        && const_u32(self, xargs[0]) == Some(7)
                            )),
                            // Round_*(Round_* | UiToFp | SiToFp) -> x
                            26..=29 => matches!(x, V::Inst(xi) if match &self.insts[xi as usize].op {
                                Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
                                Op::Call(xf, xargs)
                                    if xargs.len() == 2
                                        && self.funcs[*xf as usize].name == "dx.op.unary.f32" =>
                                {
                                    matches!(const_u32(self, xargs[0]), Some(26..=29))
                                }
                                _ => false,
                            }),
                            _ => false,
                        };
                        if redundant {
                            replace.insert(id, x);
                        }
                    }
                    _ => {}
                }
            }

            stack.push(FStep::Leave(added_nn, added_nonneg));
            for &child in tree.children[b].iter().rev() {
                stack.push(FStep::Enter(child));
            }
        }

        if replace.is_empty() {
            return false;
        }
        let resolve = |map: &HashMap<u32, V>, mut v: V| -> V {
            for _ in 0..8 {
                if let V::Inst(id) = v
                    && let Some(&next) = map.get(&id)
                {
                    v = next;
                } else {
                    break;
                }
            }
            v
        };
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                for_each_operand_mut(&mut self.insts[id as usize].op, |v| {
                    *v = resolve(&replace, *v);
                });
            }
            if let Some(Term::CondBr(ref mut cond, _, _)) = self.blocks[b].term {
                *cond = resolve(&replace, *cond);
            }
        }
        true
    }
}

/// O(N) memoized topological float finiteness, non-negativity, never-negative
/// (`fcmp olt x, 0.0 == false`, allowing NaN/+Inf), positive-lower-bound, and
/// non-zero-finiteness tables (`VICTORY_OPT_P7C` + `VICTORY_OPT_P8`).
struct FloatBounds {
    bound_f: Vec<Option<f32>>,
    nonneg_f: Vec<bool>,
    never_neg_f: Vec<bool>,
    min_pos_f: Vec<Option<f32>>,
    nonzero_f: Vec<bool>,
    bound_i: Vec<Option<f32>>,
    nonneg_i: Vec<bool>,
    never_neg_i: Vec<bool>,
    min_pos_i: Vec<Option<f32>>,
    nonzero_i: Vec<bool>,
}

impl FloatBounds {
    fn held(b: f32) -> Option<f32> {
        (b < 126.0 && b.is_finite()).then_some(b)
    }

    fn bound(&self, m: &Module, v: V) -> Option<f32> {
        if let Some(k) = m.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        match v {
            V::Inst(i) => self.bound_f[i as usize],
            _ => None,
        }
    }

    fn nonneg(&self, m: &Module, v: V) -> bool {
        if let Some(k) = m.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        match v {
            V::Inst(i) => self.nonneg_f[i as usize],
            _ => false,
        }
    }

    fn never_neg(&self, m: &Module, v: V) -> bool {
        if let Some(k) = m.float_k(v) {
            return k.is_nan() || k >= 0.0;
        }
        match v {
            V::Inst(i) => self.never_neg_f[i as usize],
            _ => false,
        }
    }

    fn min_pos(&self, m: &Module, v: V) -> Option<f32> {
        if let Some(k) = m.float_k(v) {
            return (k.is_finite() && k >= 1e-30).then_some(k);
        }
        match v {
            V::Inst(i) => self.min_pos_f[i as usize],
            _ => None,
        }
    }

    fn nonzero(&self, m: &Module, v: V) -> bool {
        if let Some(k) = m.float_k(v) {
            return k.is_finite() && k != 0.0;
        }
        match v {
            V::Inst(i) => self.nonzero_f[i as usize],
            _ => false,
        }
    }

    fn bound_bits(&self, m: &Module, v: V) -> Option<f32> {
        if let Some((32, bits)) = m.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        match v {
            V::Inst(i) => self.bound_i[i as usize],
            _ => None,
        }
    }

    fn nonneg_bits(&self, m: &Module, v: V) -> bool {
        if let Some((32, bits)) = m.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite() && k >= 0.0;
        }
        match v {
            V::Inst(i) => self.nonneg_i[i as usize],
            _ => false,
        }
    }

    fn never_neg_bits(&self, m: &Module, v: V) -> bool {
        if let Some((32, bits)) = m.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_nan() || k >= 0.0;
        }
        match v {
            V::Inst(i) => self.never_neg_i[i as usize],
            _ => false,
        }
    }

    fn min_pos_bits(&self, m: &Module, v: V) -> Option<f32> {
        if let Some((32, bits)) = m.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return (k.is_finite() && k >= 1e-30).then_some(k);
        }
        match v {
            V::Inst(i) => self.min_pos_i[i as usize],
            _ => None,
        }
    }

    fn nonzero_bits(&self, m: &Module, v: V) -> bool {
        if let Some((32, bits)) = m.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite() && k != 0.0;
        }
        match v {
            V::Inst(i) => self.nonzero_i[i as usize],
            _ => false,
        }
    }

    fn is_int_to_fp(m: &Module, v: V) -> bool {
        matches!(v, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Cast(Cast::SiToFp | Cast::UiToFp, _)))
    }

    fn is_non_int_offset(m: &Module, v: V) -> bool {
        m.float_k(v).is_some_and(|k| {
            k.is_finite() && k.abs() <= 1024.0 && (k - k.round()).abs() >= 1e-3
        })
    }

    fn compute(m: &Module, tree: &Tree, opt_p8: bool) -> Self {
        let n = m.insts.len();
        let mut fb = Self {
            bound_f: vec![None; n],
            nonneg_f: vec![false; n],
            never_neg_f: vec![false; n],
            min_pos_f: vec![None; n],
            nonzero_f: vec![false; n],
            bound_i: vec![None; n],
            nonneg_i: vec![false; n],
            never_neg_i: vec![false; n],
            min_pos_i: vec![None; n],
            nonzero_i: vec![false; n],
        };
        for _ in 0..2 {
            for &b in &tree.order {
                for &id in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                    let idx = id as usize;
                    let ty = m.insts[idx].ty;
                    let is_f32 = matches!(m.types[ty.0 as usize], TypeDef::Float);
                    let is_i32 = m.types[ty.0 as usize] == TypeDef::Int(32);
                    if !is_f32 && !is_i32 {
                        continue;
                    }
                    if is_i32 {
                        match &m.insts[idx].op {
                            Op::Cast(Cast::Bitcast, y)
                                if matches!(m.types[m.type_of(*y).0 as usize], TypeDef::Float) =>
                            {
                                fb.bound_i[idx] = fb.bound(m, *y);
                                fb.nonneg_i[idx] = fb.nonneg(m, *y);
                                fb.never_neg_i[idx] = fb.never_neg(m, *y);
                                fb.min_pos_i[idx] = fb.min_pos(m, *y);
                                fb.nonzero_i[idx] = fb.nonzero(m, *y);
                            }
                            Op::Bin(Bin::And, a, b_op) if opt_p8 => {
                                if const_u32(m, *a).is_some_and(|k| (k & 0x8000_0000) == 0)
                                    || const_u32(m, *b_op).is_some_and(|k| (k & 0x8000_0000) == 0)
                                {
                                    fb.never_neg_i[idx] = true;
                                }
                            }
                            Op::Select(_, a, b) => {
                                if let (Some(ba), Some(bb)) = (fb.bound_bits(m, *a), fb.bound_bits(m, *b)) {
                                    fb.bound_i[idx] = Some(ba.max(bb));
                                }
                                fb.nonneg_i[idx] = fb.nonneg_bits(m, *a) && fb.nonneg_bits(m, *b);
                                fb.never_neg_i[idx] =
                                    fb.never_neg_bits(m, *a) && fb.never_neg_bits(m, *b);
                                if let (Some(la), Some(lb)) = (fb.min_pos_bits(m, *a), fb.min_pos_bits(m, *b)) {
                                    fb.min_pos_i[idx] = Some(la.min(lb));
                                }
                                fb.nonzero_i[idx] = fb.nonzero_bits(m, *a) && fb.nonzero_bits(m, *b);
                            }
                            Op::Phi(inc) if !inc.is_empty() => {
                                let mut hi = f32::NEG_INFINITY;
                                let mut all_b = true;
                                let mut all_nn = true;
                                let mut all_nv = true;
                                let mut lo = f32::INFINITY;
                                let mut all_mp = true;
                                let mut all_nz = true;
                                for &(arg, _) in inc {
                                    match fb.bound_bits(m, arg) {
                                        Some(v) => hi = hi.max(v),
                                        None => all_b = false,
                                    }
                                    all_nn &= fb.nonneg_bits(m, arg);
                                    all_nv &= fb.never_neg_bits(m, arg);
                                    match fb.min_pos_bits(m, arg) {
                                        Some(v) => lo = lo.min(v),
                                        None => all_mp = false,
                                    }
                                    all_nz &= fb.nonzero_bits(m, arg);
                                }
                                if all_b {
                                    fb.bound_i[idx] = Self::held(hi);
                                }
                                fb.nonneg_i[idx] = all_nn;
                                fb.never_neg_i[idx] = all_nv || all_nn;
                                if all_mp && lo.is_finite() {
                                    fb.min_pos_i[idx] = Some(lo);
                                }
                                fb.nonzero_i[idx] = all_nz;
                            }
                            _ => {}
                        }
                        continue;
                    }
                    // `is_f32`
                    let mut b_out: Option<f32> = None;
                    let mut nn_out = false;
                    let mut nv_out = false;
                    let mut mp_out: Option<f32> = None;
                    let mut nz_out = false;
                    match &m.insts[idx].op {
                        Op::Cast(Cast::UiToFp, _) => {
                            b_out = Some(32.0);
                            nn_out = true;
                            nv_out = true;
                        }
                        Op::Cast(Cast::SiToFp, _) => {
                            b_out = Some(32.0);
                        }
                        Op::Cast(Cast::Bitcast, x) if m.int_bits(m.type_of(*x)) == Some(32) => {
                            b_out = fb.bound_bits(m, *x);
                            nn_out = fb.nonneg_bits(m, *x);
                            nv_out = fb.never_neg_bits(m, *x);
                            mp_out = fb.min_pos_bits(m, *x);
                            nz_out = fb.nonzero_bits(m, *x);
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            if let (Some(ba), Some(bb)) = (fb.bound(m, *a), fb.bound(m, *b)) {
                                b_out = Self::held(ba + bb);
                            }
                            nn_out = b_out.is_some()
                                && ((*a == *b && fb.bound(m, *a).is_some())
                                    || (fb.nonneg(m, *a) && fb.nonneg(m, *b)));
                            nv_out = (*a == *b) || (fb.never_neg(m, *a) && fb.never_neg(m, *b));
                            if b_out.is_some()
                                && let (Some(la), Some(lb)) = (fb.min_pos(m, *a), fb.min_pos(m, *b))
                                && la * lb >= 1e-30
                            {
                                mp_out = Some(la * lb);
                                nz_out = true;
                            }
                        }
                        Op::Bin(Bin::Add, a, b) => {
                            if let (Some(ba), Some(bb)) = (fb.bound(m, *a), fb.bound(m, *b)) {
                                b_out = Self::held(ba.max(bb) + 1.0);
                            }
                            nn_out = fb.nonneg(m, *a) && fb.nonneg(m, *b);
                            nv_out = fb.never_neg(m, *a) && fb.never_neg(m, *b);
                            if b_out.is_some() {
                                let p1 = fb.min_pos(m, *a).filter(|_| fb.nonneg(m, *b));
                                let p2 = fb.min_pos(m, *b).filter(|_| fb.nonneg(m, *a));
                                mp_out = match (p1, p2) {
                                    (Some(x), Some(y)) => Some(x.max(y)),
                                    (Some(x), None) | (None, Some(x)) => Some(x),
                                    (None, None) => None,
                                };
                                nz_out = mp_out.is_some()
                                    || (opt_p8
                                        && ((Self::is_int_to_fp(m, *a) && Self::is_non_int_offset(m, *b))
                                            || (Self::is_int_to_fp(m, *b) && Self::is_non_int_offset(m, *a))));
                            }
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            if let (Some(ba), Some(bb)) = (fb.bound(m, *a), fb.bound(m, *b)) {
                                b_out = Self::held(ba.max(bb) + 1.0);
                                if opt_p8
                                    && b_out.is_some()
                                    && ((Self::is_int_to_fp(m, *a) && Self::is_non_int_offset(m, *b))
                                        || (Self::is_int_to_fp(m, *b) && Self::is_non_int_offset(m, *a)))
                                {
                                    nz_out = true;
                                }
                            }
                        }
                        Op::Bin(Bin::SDiv, num, den) => {
                            if let Some(lb) = fb.min_pos(m, *den) {
                                nv_out = fb.never_neg(m, *num);
                                if let Some(bn) = fb.bound(m, *num) {
                                    b_out = Self::held(bn - lb.log2().floor());
                                    nn_out = fb.nonneg(m, *num);
                                    if b_out.is_some()
                                        && let (Some(ln), Some(bd)) = (fb.min_pos(m, *num), fb.bound(m, *den))
                                    {
                                        let q_lb = ln / 2.0f32.powf(bd);
                                        if q_lb >= 1e-30 {
                                            mp_out = Some(q_lb);
                                            nz_out = true;
                                        }
                                    }
                                }
                            }
                        }
                        Op::Select(_, a, b) => {
                            if let (Some(ba), Some(bb)) = (fb.bound(m, *a), fb.bound(m, *b)) {
                                b_out = Some(ba.max(bb));
                            }
                            nn_out = fb.nonneg(m, *a) && fb.nonneg(m, *b);
                            nv_out = fb.never_neg(m, *a) && fb.never_neg(m, *b);
                            if let (Some(la), Some(lb)) = (fb.min_pos(m, *a), fb.min_pos(m, *b)) {
                                mp_out = Some(la.min(lb));
                            }
                            nz_out = fb.nonzero(m, *a) && fb.nonzero(m, *b);
                        }
                        Op::Phi(inc) if !inc.is_empty() => {
                            let mut hi = f32::NEG_INFINITY;
                            let mut all_b = true;
                            let mut all_nn = true;
                            let mut all_nv = true;
                            let mut lo = f32::INFINITY;
                            let mut all_mp = true;
                            let mut all_nz = true;
                            for &(arg, _) in inc {
                                match fb.bound(m, arg) {
                                    Some(v) => hi = hi.max(v),
                                    None => all_b = false,
                                }
                                all_nn &= fb.nonneg(m, arg);
                                all_nv &= fb.never_neg(m, arg);
                                match fb.min_pos(m, arg) {
                                    Some(v) => lo = lo.min(v),
                                    None => all_mp = false,
                                }
                                all_nz &= fb.nonzero(m, arg);
                            }
                            if all_b {
                                b_out = Self::held(hi);
                            }
                            nn_out = all_nn;
                            nv_out = all_nv;
                            if all_mp && lo.is_finite() {
                                mp_out = Some(lo);
                            }
                            nz_out = all_nz;
                        }
                        Op::Call(_, args) => {
                            if let Some((_, code)) = args.first().and_then(|&v| m.int_k(v)) {
                                match (code, &args[1..]) {
                                    // Saturate: [0.0, 1.0], NaN -> 0.0
                                    (7, [_]) => {
                                        b_out = Some(0.0);
                                        nn_out = true;
                                        nv_out = true;
                                    }
                                    // FAbs: sign bit cleared -> never negative (even for Inf/NaN)
                                    (6, [x]) => {
                                        b_out = fb.bound(m, *x);
                                        nn_out = b_out.is_some();
                                        nv_out = true;
                                        mp_out = fb.min_pos(m, *x);
                                        nz_out = fb.nonzero(m, *x);
                                    }
                                    // Frc: [0.0, 1.0) or NaN -> never negative
                                    (22, [x]) => {
                                        b_out = fb.bound(m, *x).map(|_| 0.0);
                                        nn_out = b_out.is_some();
                                        nv_out = true;
                                    }
                                    (12 | 13 | 16, [x]) => {
                                        b_out = fb.bound(m, *x).map(|_| 0.0);
                                    }
                                    // Atan
                                    (17, [x]) => {
                                        b_out = fb.bound(m, *x).map(|_| 1.0);
                                    }
                                    // Exp (2^x): always >= 0.0 (or NaN)
                                    (21, [x]) => {
                                        nv_out = true;
                                        if let Some(bx) = fb.bound(m, *x)
                                            && bx <= 6.0
                                        {
                                            let exp_hi = 2.0f32.powf(bx).ceil();
                                            b_out = Self::held(exp_hi);
                                            nn_out = b_out.is_some();
                                            if bx <= 5.0 {
                                                let lb = 2.0f32.powf(-exp_hi);
                                                if lb >= 1e-30 {
                                                    mp_out = Some(lb);
                                                    nz_out = true;
                                                }
                                            }
                                        }
                                    }
                                    // Sqrt: always >= 0.0 or NaN
                                    (24, [x]) => {
                                        nv_out = true;
                                        if fb.nonneg(m, *x)
                                            && let Some(bx) = fb.bound(m, *x)
                                        {
                                            b_out = Some((bx / 2.0).ceil());
                                            nn_out = true;
                                            if let Some(lb) = fb.min_pos(m, *x) {
                                                let slb = lb.sqrt();
                                                if slb >= 1e-30 {
                                                    mp_out = Some(slb);
                                                    nz_out = true;
                                                }
                                            }
                                        }
                                    }
                                    // Rsqrt: always >= 0.0 or NaN
                                    (25, [x]) => {
                                        nv_out = true;
                                        if let (Some(lb), Some(bx)) = (fb.min_pos(m, *x), fb.bound(m, *x)) {
                                            b_out = Self::held(-lb.log2().floor() / 2.0 + 1.0);
                                            nn_out = b_out.is_some();
                                            if b_out.is_some() {
                                                let rlb = 2.0f32.powf(-bx / 2.0 - 1.0);
                                                if rlb >= 1e-30 {
                                                    mp_out = Some(rlb);
                                                    nz_out = true;
                                                }
                                            }
                                        }
                                    }
                                    // Round_*
                                    (26..=29, [x]) => {
                                        nv_out = fb.never_neg(m, *x);
                                        if let Some(bx) = fb.bound(m, *x) {
                                            b_out = Self::held(bx + 1.0);
                                            nn_out = fb.nonneg(m, *x);
                                        }
                                    }
                                    // FMax (35) / FMin (36)
                                    (35 | 36, [a, b]) => {
                                        let (ba, bb) = (fb.bound(m, *a), fb.bound(m, *b));
                                        b_out = match (ba, bb) {
                                            (Some(x), Some(y)) => Some(x.max(y)),
                                            _ => {
                                                let mut found = None;
                                                if code == 36 {
                                                    if let Some(ub) = bb && fb.nonneg(m, *a) {
                                                        found = Some(ub.max(0.0));
                                                    } else if let Some(ua) = ba && fb.nonneg(m, *b) {
                                                        found = Some(ua.max(0.0));
                                                    }
                                                }
                                                if found.is_none() {
                                                    let other = if code == 35 { 36 } else { 35 };
                                                    let pair = match (ba, bb) {
                                                        (None, Some(kb)) => Some((*a, kb)),
                                                        (Some(ka), None) => Some((*b, ka)),
                                                        _ => None,
                                                    };
                                                    if let Some((V::Inst(j), k_bound)) = pair
                                                        && let Op::Call(_, inner) = &m.insts[j as usize].op
                                                        && inner.first().and_then(|&v| m.int_k(v)) == Some((32, other))
                                                        && let Some(low) = inner[1..].iter().find_map(|x| fb.bound(m, *x))
                                                    {
                                                        found = Some(k_bound.max(low));
                                                    }
                                                }
                                                found
                                            }
                                        };
                                        if code == 35 {
                                            // FMax(a, b): nonneg if either operand is nonneg & non-NaN (finite)
                                            nn_out = (fb.nonneg(m, *a) && ba.is_some())
                                                || (fb.nonneg(m, *b) && bb.is_some());
                                            nv_out = nn_out
                                                || (fb.never_neg(m, *a) && fb.never_neg(m, *b));
                                            if b_out.is_some() {
                                                mp_out = match (fb.min_pos(m, *a), fb.min_pos(m, *b)) {
                                                    (Some(x), Some(y)) => Some(x.max(y)),
                                                    (Some(x), None) | (None, Some(x)) => Some(x),
                                                    (None, None) => None,
                                                };
                                                nz_out = mp_out.is_some();
                                            }
                                        } else {
                                            nn_out = fb.nonneg(m, *a) && fb.nonneg(m, *b);
                                            nv_out = fb.never_neg(m, *a) && fb.never_neg(m, *b);
                                            if let (Some(la), Some(lb)) = (fb.min_pos(m, *a), fb.min_pos(m, *b)) {
                                                mp_out = Some(la.min(lb));
                                                nz_out = true;
                                            }
                                        }
                                    }
                                    // FMad
                                    (46, [a, b, c]) => {
                                        if let (Some(ba), Some(bb), Some(bc)) =
                                            (fb.bound(m, *a), fb.bound(m, *b), fb.bound(m, *c))
                                        {
                                            b_out = Self::held((ba + bb).max(bc) + 1.0);
                                        }
                                        let prod_nn_fin = (*a == *b && fb.bound(m, *a).is_some())
                                            || (fb.nonneg(m, *a)
                                                && fb.bound(m, *a).is_some()
                                                && fb.nonneg(m, *b)
                                                && fb.bound(m, *b).is_some());
                                        nn_out = prod_nn_fin && fb.nonneg(m, *c);
                                        nv_out = ((*a == *b)
                                            || (fb.never_neg(m, *a) && fb.never_neg(m, *b)))
                                            && fb.never_neg(m, *c);
                                        if b_out.is_some() && prod_nn_fin && let Some(lc) = fb.min_pos(m, *c) {
                                            mp_out = Some(lc);
                                            nz_out = true;
                                        }
                                    }
                                    // Dot2/3/4
                                    (54, [ax, ay, bx, by]) => {
                                        if let (Some(bax), Some(bay), Some(bbx), Some(bby)) = (
                                            fb.bound(m, *ax),
                                            fb.bound(m, *ay),
                                            fb.bound(m, *bx),
                                            fb.bound(m, *by),
                                        ) {
                                            b_out = Self::held((bax + bbx).max(bay + bby) + 1.0);
                                        }
                                        let t0 = *ax == *bx || (fb.never_neg(m, *ax) && fb.never_neg(m, *bx));
                                        let t1 = *ay == *by || (fb.never_neg(m, *ay) && fb.never_neg(m, *by));
                                        nv_out = t0 && t1;
                                    }
                                    (55, [ax, ay, az, bx, by, bz]) => {
                                        if let (Some(bax), Some(bay), Some(baz), Some(bbx), Some(bby), Some(bbz)) = (
                                            fb.bound(m, *ax),
                                            fb.bound(m, *ay),
                                            fb.bound(m, *az),
                                            fb.bound(m, *bx),
                                            fb.bound(m, *by),
                                            fb.bound(m, *bz),
                                        ) {
                                            b_out = Self::held((bax + bbx).max(bay + bby).max(baz + bbz) + 2.0);
                                        }
                                        let t0 = *ax == *bx || (fb.never_neg(m, *ax) && fb.never_neg(m, *bx));
                                        let t1 = *ay == *by || (fb.never_neg(m, *ay) && fb.never_neg(m, *by));
                                        let t2 = *az == *bz || (fb.never_neg(m, *az) && fb.never_neg(m, *bz));
                                        nv_out = t0 && t1 && t2;
                                    }
                                    (56, [ax, ay, az, aw, bx, by, bz, bw]) => {
                                        if let (
                                            Some(bax),
                                            Some(bay),
                                            Some(baz),
                                            Some(baw),
                                            Some(bbx),
                                            Some(bby),
                                            Some(bbz),
                                            Some(bbw),
                                        ) = (
                                            fb.bound(m, *ax),
                                            fb.bound(m, *ay),
                                            fb.bound(m, *az),
                                            fb.bound(m, *aw),
                                            fb.bound(m, *bx),
                                            fb.bound(m, *by),
                                            fb.bound(m, *bz),
                                            fb.bound(m, *bw),
                                        ) {
                                            b_out = Self::held(
                                                (bax + bbx)
                                                    .max(bay + bby)
                                                    .max(baz + bbz)
                                                    .max(baw + bbw)
                                                    + 2.0,
                                            );
                                        }
                                        let t0 = *ax == *bx || (fb.never_neg(m, *ax) && fb.never_neg(m, *bx));
                                        let t1 = *ay == *by || (fb.never_neg(m, *ay) && fb.never_neg(m, *by));
                                        let t2 = *az == *bz || (fb.never_neg(m, *az) && fb.never_neg(m, *bz));
                                        let t3 = *aw == *bw || (fb.never_neg(m, *aw) && fb.never_neg(m, *bw));
                                        nv_out = t0 && t1 && t2 && t3;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                    fb.bound_f[idx] = b_out;
                    fb.nonneg_f[idx] = nn_out;
                    fb.never_neg_f[idx] = nv_out || nn_out;
                    fb.min_pos_f[idx] = mp_out;
                    fb.nonzero_f[idx] = nz_out || mp_out.is_some();
                }
            }
        }
        fb
    }
}

/// Recognizes linear constant multiples of a single `i32` instruction `base`:
/// `base`, `base * C`, `base << s`, and `add(base * c1, base * c2)` (e.g. `(q << 3) + (q << 1) == 10 * q`).
fn linear_scale_u32(m: &Module, v: V, depth: u32) -> Option<(u32, u32)> {
    let V::Inst(id) = v else { return None };
    if depth == 0 {
        return Some((id, 1));
    }
    match m.insts[id as usize].op {
        Op::Bin(Bin::Shl, a, s) => {
            if let Some(sh) = const_u32(m, s)
                && sh < 31
                && let Some((base, k)) = linear_scale_u32(m, a, depth - 1)
            {
                k.checked_mul(1u32 << sh).map(|c| (base, c))
            } else {
                Some((id, 1))
            }
        }
        Op::Bin(Bin::Mul, a, b) => {
            let pair = match (const_u32(m, a), const_u32(m, b)) {
                (Some(c), None) => Some((b, c)),
                (None, Some(c)) => Some((a, c)),
                _ => None,
            };
            if let Some((x, c)) = pair
                && let Some((base, k)) = linear_scale_u32(m, x, depth - 1)
            {
                k.checked_mul(c).map(|tot| (base, tot))
            } else {
                Some((id, 1))
            }
        }
        Op::Bin(Bin::Add, a, b) => {
            if let (Some((b1, k1)), Some((b2, k2))) = (
                linear_scale_u32(m, a, depth - 1),
                linear_scale_u32(m, b, depth - 1),
            ) && b1 == b2
            {
                k1.checked_add(k2).map(|tot| (b1, tot))
            } else {
                Some((id, 1))
            }
        }
        _ => Some((id, 1)),
    }
}

/// Lower bound on the number of guaranteed trailing zero bits of an `i32` value.
fn known_trailing_zeros_u32(m: &Module, v: V, depth: u32) -> u32 {
    if let Some(k) = const_u32(m, v) {
        return k.trailing_zeros();
    }
    let Some(depth) = depth.checked_sub(1) else {
        return 0;
    };
    let V::Inst(id) = v else { return 0 };
    match m.insts[id as usize].op {
        Op::Bin(Bin::Shl, a, s) => match const_u32(m, s) {
            Some(sh) if sh < 32 => (known_trailing_zeros_u32(m, a, depth) + sh).min(32),
            _ => 0,
        },
        Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
            known_trailing_zeros_u32(m, a, depth).min(known_trailing_zeros_u32(m, b, depth))
        }
        Op::Bin(Bin::And, a, b) => {
            known_trailing_zeros_u32(m, a, depth).max(known_trailing_zeros_u32(m, b, depth))
        }
        Op::Bin(Bin::Mul, a, b) => {
            (known_trailing_zeros_u32(m, a, depth) + known_trailing_zeros_u32(m, b, depth)).min(32)
        }
        Op::Select(_, a, b) => {
            known_trailing_zeros_u32(m, a, depth).min(known_trailing_zeros_u32(m, b, depth))
        }
        _ => 0,
    }
}

/// Conservatively proves whether `v` evaluates to the exact same bit pattern on
/// every active lane of the current wave (`VICTORY_OPT_P8`).
fn is_wave_uniform(m: &Module, v: V, depth: u32) -> bool {
    match v {
        V::Const(_) => return true,
        V::Inst(_) => {}
        _ => return false,
    }
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let V::Inst(id) = v else { return false };
    match &m.insts[id as usize].op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
            is_wave_uniform(m, *a, depth) && is_wave_uniform(m, *b, depth)
        }
        Op::Cast(_, x) | Op::Extract(x, _) => is_wave_uniform(m, *x, depth),
        Op::Select(c, a, b) => {
            is_wave_uniform(m, *c, depth)
                && is_wave_uniform(m, *a, depth)
                && is_wave_uniform(m, *b, depth)
        }
        Op::Call(f, args) => {
            let name = m.funcs[*f as usize].name.as_str();
            if name.starts_with("dx.op.groupId.")
                || name.starts_with("dx.op.waveReadLaneFirst.")
                || name == "dx.op.waveActiveBallot"
                || name == "dx.op.waveAnyTrue"
                || name == "dx.op.waveAllTrue"
                || name.starts_with("dx.op.waveActiveBit.")
                || name.starts_with("dx.op.waveActiveOp.")
            {
                return true;
            }
            if name.starts_with("dx.op.cbufferLoadLegacy.")
                || name == "dx.op.getDimensions"
                || name == "dx.op.createHandleFromBinding"
                || name == "dx.op.createHandleFromHeap"
                || name == "dx.op.annotateHandle"
            {
                return args.iter().all(|&a| is_wave_uniform(m, a, depth));
            }
            if (name.starts_with("dx.op.rawBufferLoad.")
                || name.starts_with("dx.op.bufferLoad.")
                || name.starts_with("dx.op.textureLoad."))
                && args.len() >= 2
                && m.is_readonly_srv_handle(args[1])
            {
                return args.iter().all(|&a| is_wave_uniform(m, a, depth));
            }
            let stem = name.strip_prefix("dx.op.").unwrap_or(name);
            let stem = stem.split('.').next().unwrap_or(stem);
            if matches!(
                stem,
                "unary"
                    | "unaryBits"
                    | "binary"
                    | "tertiary"
                    | "quaternary"
                    | "dot2"
                    | "dot3"
                    | "dot4"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16"
            ) {
                return args.iter().all(|&a| is_wave_uniform(m, a, depth));
            }
            false
        }
        _ => false,
    }
}

fn known_bits_u32(m: &Module, v: V, depth: u32) -> u32 {
    if let Some(k) = const_u32(m, v) {
        return k;
    }
    let Some(depth) = depth.checked_sub(1) else {
        return u32::MAX;
    };
    let V::Inst(id) = v else { return u32::MAX };
    match m.insts[id as usize].op {
        Op::Bin(Bin::And, a, b) => known_bits_u32(m, a, depth) & known_bits_u32(m, b, depth),
        Op::Bin(Bin::Or, a, b) => known_bits_u32(m, a, depth) | known_bits_u32(m, b, depth),
        Op::Bin(Bin::Shl, a, s) => match const_u32(m, s) {
            Some(sh) if sh < 32 => known_bits_u32(m, a, depth) << sh,
            _ => u32::MAX,
        },
        Op::Bin(Bin::LShr, a, s) => match const_u32(m, s) {
            Some(sh) if sh < 32 => known_bits_u32(m, a, depth) >> sh,
            _ => u32::MAX,
        },
        Op::Cast(Cast::ZExt, src) => match m.int_bits(m.type_of(src)) {
            Some(bits) if bits < 32 => (1u32 << bits) - 1,
            _ => u32::MAX,
        },
        _ => u32::MAX,
    }
}

fn is_nonneg_f32_deep(m: &Module, v: V, depth: u32) -> bool {
    if m.is_nonneg_f32(v) {
        return true;
    }
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let V::Inst(id) = v else { return false };
    match &m.insts[id as usize].op {
        Op::Cast(Cast::Bitcast, x) => is_nonneg_float_bits(m, *x, depth),
        Op::Select(_, a, b) => is_nonneg_f32_deep(m, *a, depth) && is_nonneg_f32_deep(m, *b, depth),
        Op::Phi(inc) if !inc.is_empty() => inc.iter().all(|&(a, _)| is_nonneg_f32_deep(m, a, depth)),
        _ => false,
    }
}

fn is_nonneg_float_bits(m: &Module, v: V, depth: u32) -> bool {
    if let Some((32, bits)) = m.int_k(v) {
        let f = f32::from_bits(bits as u32);
        return f.is_finite() && f >= 0.0;
    }
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let V::Inst(id) = v else { return false };
    match &m.insts[id as usize].op {
        Op::Cast(Cast::Bitcast, y) if matches!(m.types[m.type_of(*y).0 as usize], TypeDef::Float) => {
            is_nonneg_f32_deep(m, *y, depth)
        }
        Op::Select(_, a, b) => is_nonneg_float_bits(m, *a, depth) && is_nonneg_float_bits(m, *b, depth),
        Op::Phi(inc) if !inc.is_empty() => inc.iter().all(|&(a, _)| is_nonneg_float_bits(m, a, depth)),
        _ => false,
    }
}

fn is_nonzero_finite_f32(m: &Module, v: V, depth: u32) -> bool {
    if let Some(k) = m.float_k(v) {
        return k.is_finite() && k != 0.0;
    }
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let V::Inst(id) = v else { return false };
    match m.insts[id as usize].op {
        Op::Bin(Bin::Add, a, b) => {
            let pos_plus_nonneg = |k_side: V, x_side: V| -> bool {
                m.float_k(k_side).is_some_and(|k| k.is_finite() && k > 0.0)
                    && is_nonneg_f32_deep(m, x_side, depth)
                    && m.bounded(x_side, depth).is_some()
                    && m.bounded(v, depth).is_some()
            };
            pos_plus_nonneg(a, b) || pos_plus_nonneg(b, a)
        }
        Op::Select(_, a, b) => {
            is_nonzero_finite_f32(m, a, depth) && is_nonzero_finite_f32(m, b, depth)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::opt;
    use super::super::{Attr, Bin, Cast, Module, Op, Term, pred};

    #[test]
    fn mesh_hoist_lifts_counts_and_eliminates_live_out_phis() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();

        let ty_i32_1 = m.func_ty(i32t, vec![i32t]);
        let ty_i32_2 = m.func_ty(i32t, vec![i32t, i32t]);
        let ty_i32_3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_set = m.func_ty(void, vec![i32t, i32t, i32t]);
        let ty_store = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t, i32t]);

        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            ty_i32_1,
            Some(Attr::ReadNone),
            false,
        );
        let umin_fn = m.function(
            "dx.op.binary.i32",
            ty_i32_3,
            Some(Attr::ReadNone),
            false,
        );
        let rfl_fn = m.function(
            "dx.op.waveReadLaneFirst.i32",
            ty_i32_2,
            Some(Attr::NoUnwind),
            false,
        );
        let set_fn = m.function(
            "dx.op.setMeshOutputCounts",
            ty_set,
            Some(Attr::NoUnwind),
            false,
        );
        let store_fn = m.function(
            "dx.op.storeVertexOutput.f32",
            ty_store,
            Some(Attr::NoUnwind),
            false,
        );
        let load_fn = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            ty_i32_1,
            Some(Attr::ReadOnly),
            false,
        );

        let b0 = m.new_block();
        let b_vtx = m.new_block();
        let b_skip = m.new_block();
        let b_join = m.new_block();
        let b_exp = m.new_block();
        let b_ret = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k7 = m.i32(7);
        let k40 = m.i32(40);
        let k96 = m.i32(96);
        let k118 = m.i32(118);
        let k127 = m.i32(127);
        let k128 = m.i32(128);
        let k168 = m.i32(168);
        let k171 = m.i32(171);
        let c0 = m.i8(0);

        let tid = m.call(b0, tid_fn, vec![k96]);
        let hdr = m.call(b0, load_fn, vec![k0]);
        let v_lo = m.bin(b0, Bin::And, hdr, k127);
        let v_cnt = m.bin(b0, Bin::Add, v_lo, k1);
        let p_sh = m.bin(b0, Bin::LShr, hdr, k7);
        let p_lo = m.bin(b0, Bin::And, p_sh, k127);
        let active = m.cmp(b0, pred::IUGT, v_cnt, tid);
        m.terminate(b0, Term::CondBr(active, b_vtx, b_skip));

        // Vertex body computes `v_out_raw` and some extra work after it.
        let v_out_raw = m.bin(b_vtx, Bin::Add, tid, hdr);
        let _extra = m.bin(b_vtx, Bin::Mul, tid, k127);
        m.terminate(b_vtx, Term::Br(b_join));

        m.terminate(b_skip, Term::Br(b_join));

        // Join has live-out PHI, computes `p_cnt` and `SetMeshOutputCounts` late.
        let phi_v = m.phi(b_join, i32t);
        m.set_phi(phi_v, vec![(k0, b_skip), (v_out_raw, b_vtx)]);
        let p_cnt = m.bin(b_join, Bin::Add, p_lo, k1);
        let v_zero = m.cmp(b_join, pred::EQ, v_cnt, k0);
        let v_over = m.cmp(b_join, pred::IULT, k128, v_cnt);
        let bad = m.bin(b_join, Bin::Or, v_zero, v_over);
        let bad_i = m.select(b_join, bad, k1, k0);
        let bad_w = m.call(b_join, rfl_fn, vec![k118, bad_i]);
        let empty = m.cmp(b_join, pred::EQ, bad_w, k1);
        let v_sel = m.select(b_join, empty, k0, v_cnt);
        let p_sel = m.select(b_join, empty, k0, p_cnt);
        let v_min = m.call(b_join, umin_fn, vec![k40, v_sel, k128]);
        let p_min = m.call(b_join, umin_fn, vec![k40, p_sel, k128]);
        m.call(b_join, set_fn, vec![k168, v_min, p_min]);

        let inactive = m.cmp(b_join, pred::IULE, v_cnt, tid);
        let skip_exp = m.bin(b_join, Bin::Or, empty, inactive);
        m.terminate(b_join, Term::CondBr(skip_exp, b_ret, b_exp));

        let fval = m.cast(b_exp, Cast::Bitcast, phi_v, f32t);
        m.call(b_exp, store_fn, vec![k171, k0, k0, c0, fval, tid]);
        m.terminate(b_exp, Term::Br(b_ret));
        m.terminate(b_ret, Term::Ret);

        // Run range fold -> merge/prune -> mesh hoist -> dead cleanup.
        assert!(m.fold_mesh_count_ranges(Some([128, 1, 1]), true, true, false));
        m.optimise(opt::DEFAULT);
        assert!(m.hoist_mesh_outputs());
        m.optimise(opt::DEFAULT);

        // 1) `setMeshOutputCounts` must now live in entry block `b0` (before vertex body)!
        let set_in_b0 = m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.setMeshOutputCounts")
        });
        assert!(set_in_b0, "SetMeshOutputCounts must be hoisted into b0");

        // 2) `storeVertexOutput` must now live in `b_vtx` right after `v_out_raw`, NOT in `b_exp`!
        let store_in_vtx = m.blocks[b_vtx].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.storeVertexOutput.f32")
        });
        let store_in_exp = m.blocks[b_exp].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.storeVertexOutput.f32")
        });
        assert!(store_in_vtx && !store_in_exp, "StoreVertexOutput must hoist into b_vtx");

        // 3) Live-out PHI in `b_join` must be completely dead and deleted!
        assert!(m.blocks[b_join].phis.is_empty(), "b_join live-out PHI must vanish");
    }

    #[test]
    fn sink_shader_inputs_moves_attribute_at_vertex_into_consuming_branch() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();

        let ty_attr = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i8t]);
        let ty_load = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let ty_out = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let ty_cbuf = m.func_ty(i32t, vec![i32t]);

        let attr_fn = m.function(
            "dx.op.attributeAtVertex.f32",
            ty_attr,
            Some(Attr::ReadNone),
            false,
        );
        let load_fn = m.function(
            "dx.op.loadInput.f32",
            ty_load,
            Some(Attr::ReadNone),
            false,
        );
        let out_fn = m.function(
            "dx.op.storeOutput.f32",
            ty_out,
            Some(Attr::NoUnwind),
            false,
        );
        let cbuf_fn = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            ty_cbuf,
            Some(Attr::ReadOnly),
            false,
        );

        let b0 = m.new_block();
        let b_branch = m.new_block();
        let b_done = m.new_block();

        let k0 = m.i32(0);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k137 = m.i32(137);
        let c0 = m.i8(0);
        let u32_undef = m.undef(i32t);

        let a = m.call(b0, attr_fn, vec![k137, k0, k0, c0, c0]);
        let l = m.call(b0, load_fn, vec![k4, k0, k0, c0, u32_undef]);
        let flag = m.call(b0, cbuf_fn, vec![k0]);
        let cond = m.cmp(b0, pred::NE, flag, k0);
        m.terminate(b0, Term::CondBr(cond, b_branch, b_done));

        let sum = m.bin(b_branch, Bin::Add, a, l);
        m.call(b_branch, out_fn, vec![k5, k0, k0, c0, sum]);
        m.terminate(b_branch, Term::Br(b_done));
        m.terminate(b_done, Term::Ret);

        assert!(m.sink_shader_inputs());
        // Both `a` and `l` must have sunk out of `b0` into `b_branch` right before `sum`!
        assert!(!m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name.starts_with("dx.op.attributeAtVertex") || m.funcs[f as usize].name.starts_with("dx.op.loadInput"))
        }));
        assert_eq!(m.blocks[b_branch].body.len(), 4);
    }

    #[test]
    fn p6b_peepholes_fold_disjoint_mask_bfrev_and_nested_select() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let ty_u1 = m.func_ty(i32t, vec![i32t, i32t]);
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i32t, i32t]);

        let unary_fn = m.function("dx.op.unary.i32", ty_u1, Some(Attr::ReadNone), false);
        let load_fn = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let store_fn = m.function("dx.op.rawBufferStore.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let k0 = m.i32(0);
        let k6 = m.i32(6);
        let k30 = m.i32(30);
        let k_hi = m.i32(0xFFFF_0000);
        let k_lo = m.i32(0x0000_FFFF);

        let x = m.call(b0, load_fn, vec![k0]);
        let y = m.call(b0, load_fn, vec![k6]);
        // Bfrev(6) == 0x6000_0000
        let rev = m.call(b0, unary_fn, vec![k30, k6]);
        // ((x & 0xFFFF_0000) | (y & 0xFFFF)) & 0xFFFF == y & 0xFFFF
        let x_hi = m.bin(b0, Bin::And, x, k_hi);
        let y_lo = m.bin(b0, Bin::And, y, k_lo);
        let packed = m.bin(b0, Bin::Or, x_hi, y_lo);
        let unpacked = m.bin(b0, Bin::And, packed, k_lo);
        // select(x != 0, y, select(x == 0, y, rev)) == y
        let c_eq = m.cmp(b0, pred::EQ, x, k0);
        let c_ne = m.cmp(b0, pred::NE, x, k0);
        let inner = m.select(b0, c_eq, y, rev);
        let outer = m.select(b0, c_ne, y, inner);

        m.call(b0, store_fn, vec![rev, unpacked, outer]);
        m.terminate(b0, Term::Ret);

        assert!(m.p6b_peepholes());
        m.optimise(opt::DEFAULT);

        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(m.int_k(args[0]), Some((32, u64::from(6u32.reverse_bits()))));
        assert_eq!(args[1], y_lo);
        assert_eq!(args[2], y);
    }

    #[test]
    fn p6b_simplify_legacy_mul_narrows_one_sided_and_drops_nonzero_finite() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_u1f = m.func_ty(f32t, vec![i32t, f32t]);
        let ty_b2f = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let ty_st = m.func_ty(void, vec![f32t, f32t]);

        let load_fn = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let unary_f = m.function("dx.op.unary.f32", ty_u1f, Some(Attr::ReadNone), false);
        let binary_f = m.function("dx.op.binary.f32", ty_b2f, Some(Attr::ReadNone), false);
        let store_fn = m.function("dx.op.storeOutput.f32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k6 = m.i32(6);
        let k36 = m.i32(36);
        let fzero = m.f32(0);
        let fhalf = m.f32(0.5f32.to_bits());

        let raw_u = m.call(b0, load_fn, vec![k0]);
        let raw_v = m.call(b0, load_fn, vec![k1]);
        let unk = m.cast(b0, Cast::Bitcast, raw_u, f32t);
        let fin = m.cast(b0, Cast::UiToFp, raw_v, f32t);
        let pos = m.bin(b0, Bin::Add, fhalf, fin); // >= 0.5, finite and non-zero!

        // Case 1: FMin(FAbs(unk), FAbs(fin)) == 0.0 -> narrows to `fin == 0.0` (drops FAbs/FMin).
        let mul1 = m.bin(b0, Bin::Mul, unk, fin);
        let abs_u = m.call(b0, unary_f, vec![k6, unk]);
        let abs_f = m.call(b0, unary_f, vec![k6, fin]);
        let fmin1 = m.call(b0, binary_f, vec![k36, abs_u, abs_f]);
        let cmp1 = m.cmp(b0, pred::OEQ, fmin1, fzero);
        let sel1 = m.select(b0, cmp1, fzero, mul1);

        // Case 2: FMin(FAbs(unk), FAbs(pos)) == 0.0 -> drops entire guard, returns `mul2` directly.
        let mul2 = m.bin(b0, Bin::Mul, unk, pos);
        let abs_p = m.call(b0, unary_f, vec![k6, pos]);
        let fmin2 = m.call(b0, binary_f, vec![k36, abs_u, abs_p]);
        let cmp2 = m.cmp(b0, pred::OEQ, fmin2, fzero);
        let sel2 = m.select(b0, cmp2, fzero, mul2);

        m.call(b0, store_fn, vec![sel1, sel2]);
        m.terminate(b0, Term::Ret);

        assert!(m.simplify_legacy_mul_guards(true, false, false));
        m.optimise(opt::DEFAULT);

        let has_fabs_or_fmin = m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if matches!(m.funcs[f as usize].name.as_str(), "dx.op.unary.f32" | "dx.op.binary.f32"))
        });
        assert!(!has_fabs_or_fmin, "FAbs and FMin must be eliminated");
        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[1], mul2, "non-zero finite factor must eliminate entire select guard");
    }

    #[test]
    fn p6b_fuse_same_cond_diamonds_exposes_duplicate_loads_to_cse() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i32t]);
        let load_fn = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let store_fn = m.function("dx.op.rawBufferStore.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let t1 = m.new_block();
        let f1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let f2 = m.new_block();
        let j2 = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let flag = m.call(b0, load_fn, vec![k0]);
        let cond = m.cmp(b0, pred::EQ, flag, k0);
        m.terminate(b0, Term::CondBr(cond, t1, f1));

        m.terminate(t1, Term::Br(j1));
        let ld1 = m.call(f1, load_fn, vec![k1]);
        m.terminate(f1, Term::Br(j1));

        let p1 = m.phi(j1, i32t);
        m.set_phi(p1, vec![(k0, t1), (ld1, f1)]);
        let sum1 = m.bin(j1, Bin::Add, p1, k1);
        m.terminate(j1, Term::CondBr(cond, t2, f2));

        m.terminate(t2, Term::Br(j2));
        let ld2 = m.call(f2, load_fn, vec![k1]); // duplicate load of `k1` on same `f` path!
        m.terminate(f2, Term::Br(j2));

        let p2 = m.phi(j2, i32t);
        m.set_phi(p2, vec![(k0, t2), (ld2, f2)]);
        m.call(j2, store_fn, vec![sum1, p2]);
        m.terminate(j2, Term::Ret);

        assert!(m.fuse_same_cond_diamonds());
        m.optimise(opt::DEFAULT);

        let f_loads = m.blocks[f1]
            .body
            .iter()
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.cbufferLoadLegacy.i32")
            })
            .count();
        assert_eq!(f_loads, 1, "duplicate ReadOnly load across fused diamond must CSE to 1");
    }

    #[test]
    fn p6b_sink_handles_moves_uniform_handle_chain_into_consuming_branch() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_ch = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let ty_ah = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_st = m.func_ty(void, vec![i32t]);

        let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let ch_fn = m.function("dx.op.createHandleFromHeap", ty_ch, Some(Attr::ReadNone), false);
        let ah_fn = m.function("dx.op.annotateHandle", ty_ah, Some(Attr::ReadNone), false);
        let use_fn = m.function("dx.op.rawBufferStore.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b_cold = m.new_block();
        let b_done = m.new_block();

        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k216 = m.i32(216);
        let k218 = m.i32(218);
        let k_false = m.bool(false);

        let base = m.call(b0, cb_fn, vec![k0]);
        let add = m.bin(b0, Bin::Add, base, k64);
        let shr = m.bin(b0, Bin::LShr, add, k5);
        let raw_h = m.call(b0, ch_fn, vec![k218, shr, k_false, k_false]);
        let ann_h = m.call(b0, ah_fn, vec![k216, raw_h, k0]);
        let cond = m.cmp(b0, pred::NE, base, k0);
        m.terminate(b0, Term::CondBr(cond, b_cold, b_done));

        m.call(b_cold, use_fn, vec![ann_h]);
        m.terminate(b_cold, Term::Br(b_done));
        m.terminate(b_done, Term::Ret);

        assert!(m.sink_handles());
        assert!(!m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.annotateHandle" || m.funcs[f as usize].name == "dx.op.createHandleFromHeap")
        }));
        assert_eq!(m.blocks[b_cold].body.len(), 5, "add + lshr + createHandle + annotateHandle + store must all live in b_cold");
    }

    #[test]
    fn p7c_float_bounds_drops_deep_sqrt_exp_fdiv_guards_and_keeps_cyclic_phi() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_u1f = m.func_ty(f32t, vec![i32t, f32t]);
        let ty_st = m.func_ty(void, vec![f32t, f32t, f32t]);

        let load_fn = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let unary_f = m.function("dx.op.unary.f32", ty_u1f, Some(Attr::ReadNone), false);
        let store_fn = m.function("dx.op.storeOutput.f32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let (k0, k1, k21, k24, k25) = (m.i32(0), m.i32(1), m.i32(21), m.i32(24), m.i32(25));
        let fzero = m.f32(0);
        let fone = m.f32(1.0f32.to_bits());
        let ftwo = m.f32(2.0f32.to_bits());

        let raw_a = m.call(b0, load_fn, vec![k0]);
        let raw_b = m.call(b0, load_fn, vec![k1]);
        let unk = m.cast(b0, Cast::Bitcast, raw_a, f32t);
        let fin = m.cast(b0, Cast::UiToFp, raw_b, f32t);
        let pos = m.bin(b0, Bin::Add, fone, fin); // >= 1.0, finite
        let sq = m.call(b0, unary_f, vec![k24, pos]); // Sqrt(>=1) >= 1, finite
        let rsq = m.call(b0, unary_f, vec![k25, pos]); // Rsqrt(>=1) in (0, 1], finite non-zero!
        let div = m.bin(b0, Bin::SDiv, ftwo, sq); // 2.0 / Sqrt(>=1) finite non-zero!

        // Guard 1: (unk == 0.0 || rsq == 0.0) ? 0.0 : unk * rsq -> drops guard completely!
        let mul1 = m.bin(b0, Bin::Mul, unk, rsq);
        let za1 = m.cmp(b0, pred::OEQ, unk, fzero);
        let zb1 = m.cmp(b0, pred::OEQ, rsq, fzero);
        let or1 = m.bin(b0, Bin::Or, za1, zb1);
        let sel1 = m.select(b0, or1, fzero, mul1);

        // Guard 2: (unk == 0.0 || div == 0.0) ? 0.0 : unk * div -> drops guard completely!
        let mul2 = m.bin(b0, Bin::Mul, unk, div);
        let zb2 = m.cmp(b0, pred::OEQ, div, fzero);
        let or2 = m.bin(b0, Bin::Or, za1, zb2);
        let sel2 = m.select(b0, or2, fzero, mul2);

        // Negative control: Exp(unk) could overflow to +Inf, and cyclic loop PHI `acc` can grow to +Inf!
        let _exp_unk = m.call(b0, unary_f, vec![k21, unk]);
        m.terminate(b0, Term::Br(b_loop));

        let acc = m.phi(b_loop, f32t);
        let next_acc = m.bin(b_loop, Bin::Add, acc, fone);
        m.set_phi(acc, vec![(fone, b0), (next_acc, b_loop)]);
        let c_loop = m.cmp(b_loop, pred::NE, raw_a, k0);
        m.terminate(b_loop, Term::CondBr(c_loop, b_loop, b_exit));

        let mul3 = m.bin(b_exit, Bin::Mul, unk, acc);
        let zb3 = m.cmp(b_exit, pred::OEQ, acc, fzero);
        let or3 = m.bin(b_exit, Bin::Or, za1, zb3);
        let sel3 = m.select(b_exit, or3, fzero, mul3);
        m.call(b_exit, store_fn, vec![sel1, sel2, sel3]);
        m.terminate(b_exit, Term::Ret);

        assert!(m.simplify_legacy_mul_guards(true, false, false));
        m.optimise(opt::DEFAULT);

        let st_id = *m.blocks[b_exit].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[0], mul1, "Rsqrt(>=1) is nonzero finite; guard must vanish");
        assert_eq!(args[1], mul2, "2.0 / Sqrt(>=1) is nonzero finite; guard must vanish");
        assert_ne!(args[2], mul3, "cyclic loop PHI may overflow to Inf; guard must be preserved");
    }

    #[test]
    fn p7c_peepholes_folds_ballot_firstbit_clamped_split_and_bitcast_select() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let vec4 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);

        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_ballot = m.func_ty(vec4, vec![i32t, i1t]);
        let ty_u1 = m.func_ty(i32t, vec![i32t, i32t]);
        let ty_rl = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_bin = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i32t, f32t]);

        let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let f_bal = m.function("dx.op.waveActiveBallot", ty_ballot, Some(Attr::NoUnwind), false);
        let f_u1 = m.function("dx.op.unaryBits.i32", ty_u1, Some(Attr::ReadNone), false);
        let f_rl = m.function("dx.op.waveReadLaneAt.i32", ty_rl, Some(Attr::NoUnwind), false);
        let f_umin = m.function("dx.op.binary.i32", ty_bin, Some(Attr::ReadNone), false);
        let f_st = m.function("dx.op.storeOutput.mixed", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let (k0, k1, k32, k40, k64, k116, k117) = (
            m.i32(0),
            m.i32(1),
            m.i32(32),
            m.i32(40),
            m.i32(64),
            m.i32(116),
            m.i32(117),
        );
        let tr = m.bool(true);
        let x = m.call(b0, f_cb, vec![k0]);
        let y = m.call(b0, f_cb, vec![k1]);

        // Pattern 1: WaveReadLaneAt(x, FirstbitLo(WaveActiveBallot(true).x)) -> WaveReadLaneFirst(x).
        let bal = m.call(b0, f_bal, vec![k116, tr]);
        let mask = m.extract(b0, bal, 0);
        let lane0 = m.call(b0, f_u1, vec![k32, mask]);
        let first = m.call(b0, f_rl, vec![k117, x, lane0]);

        // Pattern 2: add(select(x < 64, 0, x - 64), UMin(x, 64)) -> x.
        let lt = m.cmp(b0, pred::IULT, x, k64);
        let sub = m.bin(b0, Bin::Sub, x, k64);
        let hi = m.select(b0, lt, k0, sub);
        let lo = m.call(b0, f_umin, vec![k40, x, k64]);
        let split_sum = m.bin(b0, Bin::Add, hi, lo);

        // Pattern 3: bitcast(select(c, bitcast(fx), 0x3F800000)) -> select(c, fx, 1.0f).
        let fx = m.cast(b0, Cast::SiToFp, y, f32t);
        let bx = m.cast(b0, Cast::Bitcast, fx, i32t);
        let one_i = m.i32(1.0f32.to_bits());
        let sel_i = m.select(b0, lt, bx, one_i);
        let out_f = m.cast(b0, Cast::Bitcast, sel_i, f32t);

        m.call(b0, f_st, vec![first, split_sum, out_f]);
        m.terminate(b0, Term::Ret);

        assert!(m.p7c_peepholes(true, false));
        m.optimise(opt::DEFAULT);

        let has_first = m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32")
        });
        assert!(has_first, "Ballot(true)+FirstbitLo+ReadLaneAt must fold to WaveReadLaneFirst");
        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[1], x, "clamped split sum must fold back to x");
        let super::V::Inst(out_id) = args[2] else {
            panic!("expected select inst");
        };
        assert!(
            matches!(m.insts[out_id as usize].op, Op::Select(_, a, _) if a == fx),
            "bitcast(select(bitcast(fx), const)) must rewrite to float select"
        );
    }

    #[test]
    fn p7c_simplify_cfg_and_thread_correlated_branches() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_st = m.func_ty(void, vec![i32t]);
        let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let f_st = m.function("dx.op.storeOutput.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b_empty = m.new_block();
        let b_alt = m.new_block();
        let b_join = m.new_block();
        let b_t = m.new_block();
        let b_f = m.new_block();
        let b_ret = m.new_block();

        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let flag = m.call(b0, f_cb, vec![k0]);
        let c = m.cmp(b0, pred::NE, flag, k0);
        m.terminate(b0, Term::CondBr(c, b_empty, b_alt));

        // `b_empty` is a single-pred empty trampoline `b0 -> b_empty -> b_join`.
        m.terminate(b_empty, Term::Br(b_join));
        let v_alt = m.call(b_alt, f_cb, vec![k1]);
        m.terminate(b_alt, Term::Br(b_join));

        // `b_join` branches on the exact same `c` (known false on `b_alt` path!).
        m.terminate(b_join, Term::CondBr(c, b_t, b_f));
        m.call(b_t, f_st, vec![k2]);
        m.terminate(b_t, Term::Br(b_ret));
        m.call(b_f, f_st, vec![v_alt]);
        m.terminate(b_f, Term::Br(b_ret));
        m.terminate(b_ret, Term::Ret);

        assert!(m.thread_correlated_branches());
        // `b_alt` must now jump directly to `b_f`!
        assert!(matches!(m.blocks[b_alt].term, Some(Term::Br(dst)) if dst == b_f));
        assert!(m.simplify_cfg_empty_blocks());
    }

    #[test]
    fn p7c_flatten_tiny_wave_guards_flattens_exact_and_keeps_mismatched_phi() {
        let build = |exact_match: bool| -> bool {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let ty_cb = m.func_ty(i32t, vec![i32t]);
            let ty_w = m.func_ty(i1t, vec![i32t, i1t]);
            let ty_st = m.func_ty(void, vec![i32t]);
            let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
            let f_wa = m.function("dx.op.waveAnyTrue", ty_w, Some(Attr::NoUnwind), false);
            let f_st = m.function("dx.op.storeOutput.i32", ty_st, Some(Attr::NoUnwind), false);

            let b0 = m.new_block();
            let b_body = m.new_block();
            let b_join = m.new_block();

            let (k0, k1, k7, k113) = (m.i32(0), m.i32(1), m.i32(7), m.i32(113));
            let x = m.call(b0, f_cb, vec![k0]);
            let base = m.call(b0, f_cb, vec![k1]);
            let active = m.cmp(b0, pred::EQ, x, k7);
            let any = m.call(b0, f_wa, vec![k113, active]);
            m.terminate(b0, Term::CondBr(any, b_body, b_join));

            let alt = m.bin(b_body, Bin::Xor, base, k7);
            let res = m.select(b_body, active, alt, base);
            m.terminate(b_body, Term::Br(b_join));

            let p = m.phi(b_join, i32t);
            // If `exact_match`, `v_skip == base`, matching `res` when `active == false`.
            // Otherwise `v_skip == k0 != base`, so flattening MUST be rejected!
            let v_skip = if exact_match { base } else { k0 };
            m.set_phi(p, vec![(v_skip, b0), (res, b_body)]);
            m.call(b_join, f_st, vec![p]);
            m.terminate(b_join, Term::Ret);

            m.flatten_tiny_wave_guards()
        };

        assert!(build(true), "exact-matching pure wave guard must flatten");
        assert!(!build(false), "mismatched skip PHI must NOT flatten");
    }

    #[test]
    fn p8_float_guards_never_neg_half_int_and_idempotent_unaries() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_u = m.func_ty(f32t, vec![i32t, f32t]);
        let ty_b = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let ty_t = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let ty_st = m.func_ty(void, vec![f32t, f32t, f32t, f32t, f32t]);

        let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let f_u = m.function("dx.op.unary.f32", ty_u, Some(Attr::ReadNone), false);
        let f_b = m.function("dx.op.binary.f32", ty_b, Some(Attr::ReadNone), false);
        let f_t = m.function("dx.op.tertiary.f32", ty_t, Some(Attr::ReadNone), false);
        let f_st = m.function("dx.op.storeOutput.f32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let (k0, k1, k6, k7, k23, k24, k26, k29, k35, k46) = (
            m.i32(0),
            m.i32(1),
            m.i32(6),
            m.i32(7),
            m.i32(23),
            m.i32(24),
            m.i32(26),
            m.i32(29),
            m.i32(35),
            m.i32(46),
        );
        let (fz, fhalf, fqnan) = (m.f32(0), m.f32(0.5f32.to_bits()), m.f32(0xFFC0_0000));
        let raw0 = m.call(b0, f_cb, vec![k0]);
        let raw1 = m.call(b0, f_cb, vec![k1]);
        let unk = m.cast(b0, Cast::Bitcast, raw0, f32t);

        // 1) `Log(FAbs(unk))` with `fcmp olt` negative-NaN guard -> guard MUST vanish!
        let abs_u = m.call(b0, f_u, vec![k6, unk]);
        let lg = m.call(b0, f_u, vec![k23, abs_u]);
        let c1 = m.cmp(b0, pred::OLT, abs_u, fz);
        let s1 = m.select(b0, c1, fqnan, lg);

        // 2) `Sqrt(FMad(unk, unk, FMax(0.0, unk)))` -> `never_neg` kills `olt` guard!
        let mx = m.call(b0, f_b, vec![k35, fz, unk]);
        let sq_sum = m.call(b0, f_t, vec![k46, unk, unk, mx]);
        let sq = m.call(b0, f_u, vec![k24, sq_sum]);
        let c2 = m.cmp(b0, pred::OLT, sq_sum, fz);
        let s2 = m.select(b0, c2, fqnan, sq);

        // 3) Negative control: `Log(unk)` with `olt` guard MUST KEEP guard!
        let lg_neg = m.call(b0, f_u, vec![k23, unk]);
        let c3 = m.cmp(b0, pred::OLT, unk, fz);
        let s3 = m.select(b0, c3, fqnan, lg_neg);

        // 4) Half-integer non-zero `legacy_mul`: `(sitofp(raw1) + 0.5) * unk` -> guard vanishes!
        let si = m.cast(b0, Cast::SiToFp, raw1, f32t);
        let half_i = m.bin(b0, Bin::Add, si, fhalf);
        let prod = m.bin(b0, Bin::Mul, half_i, unk);
        let zh = m.cmp(b0, pred::OEQ, half_i, fz);
        let s4 = m.select(b0, zh, fz, prod);

        // 5) Idempotent unaries: `Round_ne(Round_z(unk))` and `Saturate(Saturate(unk))`.
        let rz = m.call(b0, f_u, vec![k29, unk]);
        let rn = m.call(b0, f_u, vec![k26, rz]);
        let sat1 = m.call(b0, f_u, vec![k7, rn]);
        let sat2 = m.call(b0, f_u, vec![k7, sat1]);

        m.call(b0, f_st, vec![s1, s2, s3, s4, sat2]);
        m.terminate(b0, Term::Ret);

        assert!(m.simplify_legacy_mul_guards(true, true, false));
        assert!(m.simplify_p8_float_guards());
        m.optimise(opt::DEFAULT);

        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[0], lg, "Log(FAbs) negative guard must vanish");
        assert_eq!(args[1], sq, "Sqrt(FMad(x,x,FMax(0,x))) negative guard must vanish");
        assert_eq!(args[2], s3, "Log(unknown) negative guard must stay");
        assert_eq!(args[3], prod, "(sitofp + 0.5) * unk legacy_mul guard must vanish");
        assert_eq!(args[4], sat1, "Saturate(Saturate) and Round_ne(Round_z) must collapse");
    }

    #[test]
    fn p8_ranges_dead_backedge_bounded_induction_and_magic_div_mod() {
        // Part A: dead-backedge induction (`compute_d9978c76` pattern):
        // `tid in [0, 63]`, loop backedge guarded by `!(ugt -64, p)` -> never loops!
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let ty_tid = m.func_ty(i32t, vec![i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i32t]);
        let f_tid =
            m.function("dx.op.flattenedThreadIdInGroup.i32", ty_tid, Some(Attr::ReadNone), false);
        let f_st = m.function("dx.op.storeOutput.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b_hdr = m.new_block();
        let b_latch = m.new_block();
        let b_exit = m.new_block();
        let (k0, k64, k96, k512, km64) = (
            m.i32(0),
            m.i32(64),
            m.i32(96),
            m.i32(512),
            m.i32((-64i32) as u32),
        );
        let tid = m.call(b0, f_tid, vec![k96]); // [0, 63]
        m.terminate(b0, Term::Br(b_hdr));

        let p = m.phi(b_hdr, i32t);
        let next = m.bin(b_hdr, Bin::Add, p, k64);
        let in_b = m.cmp(b_hdr, pred::IULT, p, k512);
        let in_b_i = m.cast(b_hdr, Cast::ZExt, in_b, i32t);
        let exit_c = m.cmp(b_hdr, pred::IUGT, km64, p);
        m.terminate(b_hdr, Term::CondBr(exit_c, b_exit, b_latch));
        m.terminate(b_latch, Term::Br(b_hdr));
        m.set_phi(p, vec![(tid, b0), (next, b_latch)]);
        m.call(b_exit, f_st, vec![in_b_i, k0]);
        m.terminate(b_exit, Term::Ret);

        assert!(m.fold_mesh_count_ranges(Some([8, 8, 1]), true, true, false));
        assert!(
            matches!(m.blocks[b_hdr].term, Some(Term::CondBr(c, _, _)) if m.int_value(c) == Some(-1)),
            "dead backedge guard `ugt -64, p` for `p in [0,63]` must fold to true"
        );

        // Part B: bounded induction + magic div-10 + rem-10 (`compute_df11dcd0` pattern):
        // `p = phi(tid [0..63], p + 64)` guarded by `!(slt 99, p + 64)` -> `p in [0, 99]`,
        // `q = p / 10 in [0, 9]`, `rem = p - ((q << 3) + (q << 1)) in [0, 9]`,
        // `idx = (rem * 10 + q) << 2 < 768` -> folds to `true`!
        let mut m2 = Module::default();
        let i32t = m2.int(32);
        let i64t = m2.int(64);
        let void = m2.void();
        let ty_tid = m2.func_ty(i32t, vec![i32t]);
        let ty_st = m2.func_ty(void, vec![i32t]);
        let f_tid =
            m2.function("dx.op.flattenedThreadIdInGroup.i32", ty_tid, Some(Attr::ReadNone), false);
        let f_st = m2.function("dx.op.storeOutput.i32", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m2.new_block();
        let b_hdr = m2.new_block();
        let b_latch = m2.new_block();
        let b_exit = m2.new_block();
        let (k1, k2, k3, k31, k64, k96, k99, k768) = (
            m2.i32(1),
            m2.i32(2),
            m2.i32(3),
            m2.i32(31),
            m2.i32(64),
            m2.i32(96),
            m2.i32(99),
            m2.i32(768),
        );
        let k_magic = m2.int_const(i64t, 1_717_986_919);
        let k32_64 = m2.int_const(i64t, 32);
        let tid = m2.call(b0, f_tid, vec![k96]);
        m2.terminate(b0, Term::Br(b_hdr));

        let p = m2.phi(b_hdr, i32t);
        let ext = m2.cast(b_hdr, Cast::SExt, p, i64t);
        let mul = m2.bin(b_hdr, Bin::Mul, k_magic, ext);
        let shr = m2.bin(b_hdr, Bin::LShr, mul, k32_64);
        let tr = m2.cast(b_hdr, Cast::Trunc, shr, i32t);
        let sgn = m2.bin(b_hdr, Bin::LShr, tr, k31);
        let q0 = m2.bin(b_hdr, Bin::AShr, tr, k2);
        let q = m2.bin(b_hdr, Bin::Add, q0, sgn);
        let q2 = m2.bin(b_hdr, Bin::Shl, q, k1);
        let q8 = m2.bin(b_hdr, Bin::Shl, q, k3);
        let q10 = m2.bin(b_hdr, Bin::Add, q8, q2);
        let rem = m2.bin(b_hdr, Bin::Sub, p, q10);
        let r2 = m2.bin(b_hdr, Bin::Shl, rem, k1);
        let r8 = m2.bin(b_hdr, Bin::Shl, rem, k3);
        let r10 = m2.bin(b_hdr, Bin::Add, r8, r2);
        let cell = m2.bin(b_hdr, Bin::Add, q, r10);
        let idx = m2.bin(b_hdr, Bin::Shl, cell, k2);
        let in_lds = m2.cmp(b_hdr, pred::IULT, idx, k768);
        let in_lds_i = m2.cast(b_hdr, Cast::ZExt, in_lds, i32t);
        let next = m2.bin(b_hdr, Bin::Add, k64, p);
        let done = m2.cmp(b_hdr, pred::SLT, k99, next);
        m2.terminate(b_hdr, Term::CondBr(done, b_exit, b_latch));
        m2.terminate(b_latch, Term::Br(b_hdr));
        m2.set_phi(p, vec![(tid, b0), (next, b_latch)]);
        m2.call(b_exit, f_st, vec![in_lds_i]);
        m2.terminate(b_exit, Term::Ret);

        let _ = (i64t, k1, k2, k3, k99, k768);
        assert!(m2.fold_mesh_count_ranges(Some([8, 8, 1]), true, true, false));
        m2.optimise(opt::DEFAULT);
        let st_id = *m2.blocks[b_exit].body.last().expect("store");
        let Op::Call(_, ref args) = m2.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(m2.int_value(args[0]), Some(1), "LDS bounds check `< 768` must fold to true");
    }

    #[test]
    fn p8_peepholes_aligned_shift_single_use_bitcast_and_uniform_wave_read() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let vec4 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);

        let ty_cb = m.func_ty(i32t, vec![i32t]);
        let ty_tid = m.func_ty(i32t, vec![i32t]);
        let ty_bal = m.func_ty(vec4, vec![i32t, i1t]);
        let ty_u1 = m.func_ty(i32t, vec![i32t, i32t]);
        let ty_rl = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i32t, i32t, f32t]);

        let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let f_tid = m.function("dx.op.flattenedThreadIdInGroup.i32", ty_tid, Some(Attr::ReadNone), false);
        let f_bal = m.function("dx.op.waveActiveBallot", ty_bal, Some(Attr::NoUnwind), false);
        let f_u1 = m.function("dx.op.unaryBits.i32", ty_u1, Some(Attr::ReadNone), false);
        let f_rl = m.function("dx.op.waveReadLaneAt.i32", ty_rl, Some(Attr::NoUnwind), false);
        let f_st = m.function("dx.op.storeOutput.mixed", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let (k0, k2, k3, k8, k32, k96, k116, k117) = (
            m.i32(0),
            m.i32(2),
            m.i32(3),
            m.i32(8),
            m.i32(32),
            m.i32(96),
            m.i32(116),
            m.i32(117),
        );
        let u_val = m.call(b0, f_cb, vec![k0]);
        let tid = m.call(b0, f_tid, vec![k96]);

        // 1) Aligned `shl(lshr((tid << 3) + 8, 2), 2)` -> `(tid << 3) + 8`.
        let s3 = m.bin(b0, Bin::Shl, tid, k3);
        let base = m.bin(b0, Bin::Add, s3, k8);
        let r2 = m.bin(b0, Bin::LShr, base, k2);
        let aligned = m.bin(b0, Bin::Shl, r2, k2);

        // 2) Uniform active-lane read: `select(bal!=0, WaveReadLaneAt(select(c, u_val, 0), FirstbitLo(bal)), 0)`
        let c = m.cmp(b0, pred::NE, tid, k0);
        let masked_u = m.select(b0, c, u_val, k0);
        let bal = m.call(b0, f_bal, vec![k116, c]);
        let bx = m.extract(b0, bal, 0);
        let lane = m.call(b0, f_u1, vec![k32, bx]);
        let ne0 = m.cmp(b0, pred::NE, bx, k0);
        let pick_lane = m.select(b0, ne0, lane, tid);
        let rd = m.call(b0, f_rl, vec![k117, masked_u, pick_lane]);
        let wave_out = m.select(b0, ne0, rd, k0);

        // 3) Multi-use `bitcast(select(...))` MUST NOT duplicate the select under `opt_p8`!
        let fu = m.cast(b0, Cast::SiToFp, u_val, f32t);
        let bu = m.cast(b0, Cast::Bitcast, fu, i32t);
        let multi_sel = m.select(b0, c, bu, k0);
        let as_f = m.cast(b0, Cast::Bitcast, multi_sel, f32t);

        m.call(b0, f_st, vec![aligned, wave_out, multi_sel, as_f]);
        m.terminate(b0, Term::Ret);

        assert!(m.p7c_peepholes(true, false));
        m.optimise(opt::DEFAULT);

        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[0], base, "aligned shl(lshr(x, 2), 2) must fold to x");
        let has_read_at = m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveReadLaneAt.i32")
        });
        assert!(!has_read_at, "uniform active-lane WaveReadLaneAt must collapse to u_val");
        let super::V::Inst(as_f_id) = args[3] else {
            panic!("expected bitcast inst");
        };
        assert!(
            matches!(m.insts[as_f_id as usize].op, Op::Cast(Cast::Bitcast, v) if v == multi_sel),
            "multi-use bitcast(select) must NOT duplicate the select under opt_p8"
        );
    }

    #[test]
    fn p9_select_i1_factoring_legacy_f16_range_and_legacy_mul_sinks() {
        let mut m = Module::default();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty_in = m.func_ty(f32t, vec![i32t]);
        let ty_u = m.func_ty(f32t, vec![i32t, f32t]);
        let ty_b = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let ty_f16 = m.func_ty(i32t, vec![i32t, f32t]);
        let ty_st = m.func_ty(void, vec![i1t, i1t, i32t, f32t, f32t, f32t, f32t, f32t]);
        let f_in = m.function("dx.op.loadInput.f32", ty_in, Some(Attr::ReadNone), false);
        let f_u = m.function("dx.op.unary.f32", ty_u, Some(Attr::ReadNone), false);
        let f_b = m.function("dx.op.binary.f32", ty_b, Some(Attr::ReadNone), false);
        let f_f16 = m.function("dx.op.legacyF32ToF16", ty_f16, Some(Attr::ReadNone), false);
        let f_st = m.function("dx.op.storeOutput.mixed", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let (k0, k1, k2, k3, k7, k35, k36, k130, kffff) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(7),
            m.i32(35),
            m.i32(36),
            m.i32(130),
            m.i32(0xFFFF),
        );
        let f0 = m.f32(0);
        let fm1 = m.f32((-1.0f32).to_bits());
        let a = m.call(b0, f_in, vec![k0]);
        let b = m.call(b0, f_in, vec![k1]);
        let c_f = m.call(b0, f_in, vec![k2]);
        let d_f = m.call(b0, f_in, vec![k3]);

        // 1) ROBDD `select i1 c, (and x, s), s` repeated with two different `s` -> factors `(!c | x)`!
        let c1 = m.cmp(b0, pred::OGT, a, f0);
        let x1 = m.cmp(b0, pred::OGT, b, f0);
        let s1 = m.cmp(b0, pred::OGT, c_f, f0);
        let s2 = m.cmp(b0, pred::OGT, d_f, f0);
        let xs1 = m.bin(b0, Bin::And, x1, s1);
        let sel1 = m.select(b0, c1, xs1, s1);
        let xs2 = m.bin(b0, Bin::And, x1, s2);
        let sel2 = m.select(b0, c1, xs2, s2);

        // 2) `and(legacyF32ToF16(a), 0xFFFF)` -> `legacyF32ToF16(a)`
        let h16 = m.call(b0, f_f16, vec![k130, a]);
        let h16_masked = m.bin(b0, Bin::And, h16, kffff);

        // 3) `legacy_mul(a, b)` absorbed by `Saturate`, `FMax(+0.0)`, `FMin(-1.0)`;
        //    negative controls: `FMax(-1.0)` and `FMin(+0.0)` MUST keep guard!
        let mk_lmul = |m: &mut Module, x: super::V, y: super::V| {
            let p = m.bin(b0, Bin::Mul, x, y);
            let xz = m.cmp(b0, pred::OEQ, x, f0);
            let yz = m.cmp(b0, pred::OEQ, y, f0);
            let z = m.bin(b0, Bin::Or, xz, yz);
            (p, m.select(b0, z, f0, p))
        };
        let (p_sat, g_sat) = mk_lmul(&mut m, a, b);
        let out_sat = m.call(b0, f_u, vec![k7, g_sat]);
        let (p_fmax0, g_fmax0) = mk_lmul(&mut m, a, c_f);
        let out_fmax0 = m.call(b0, f_b, vec![k35, f0, g_fmax0]);
        let (p_fminm1, g_fminm1) = mk_lmul(&mut m, b, c_f);
        let out_fminm1 = m.call(b0, f_b, vec![k36, fm1, g_fminm1]);
        // Negative controls:
        let (_, g_fmaxm1) = mk_lmul(&mut m, a, d_f);
        let out_fmaxm1 = m.call(b0, f_b, vec![k35, fm1, g_fmaxm1]);
        let (_, g_fmin0) = mk_lmul(&mut m, b, d_f);
        let out_fmin0 = m.call(b0, f_b, vec![k36, f0, g_fmin0]);

        m.call(
            b0,
            f_st,
            vec![
                sel1, sel2, h16_masked, out_sat, out_fmax0, out_fminm1, out_fmaxm1, out_fmin0,
            ],
        );
        m.terminate(b0, Term::Ret);

        assert!(m.fold_mesh_count_ranges(None, true, true, true));
        assert!(m.simplify_legacy_mul_guards(true, true, true));
        assert!(m.p7c_peepholes(true, true));
        m.optimise(opt::DEFAULT);

        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        assert_eq!(args[2], h16, "and(legacyF32ToF16, 0xFFFF) must fold away");
        let has_select_i1 = m.blocks[b0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Select(..))
                && m.types[m.insts[id as usize].ty.0 as usize] == super::TypeDef::Int(1)
        });
        assert!(!has_select_i1, "select i1 factoring must eliminate select i1");
        let arg_of = |v: super::V, idx: usize| match v {
            super::V::Inst(id) => match &m.insts[id as usize].op {
                Op::Call(_, a) => a[idx],
                _ => panic!("expected call"),
            },
            _ => panic!("expected inst"),
        };
        assert_eq!(arg_of(args[3], 1), p_sat, "Saturate must drop legacy_mul guard");
        assert_eq!(arg_of(args[4], 2), p_fmax0, "FMax(+0.0) must drop legacy_mul guard");
        assert_eq!(arg_of(args[5], 2), p_fminm1, "FMin(-1.0) must drop legacy_mul guard");
        assert_ne!(arg_of(args[6], 2), g_sat, "sanity");
        assert!(
            matches!(arg_of(args[6], 2), super::V::Inst(id) if matches!(m.insts[id as usize].op, Op::Select(..))),
            "FMax(-1.0) MUST keep legacy_mul guard (0*Inf -> 0 vs -1)"
        );
        assert!(
            matches!(arg_of(args[7], 2), super::V::Inst(id) if matches!(m.insts[id as usize].op, Op::Select(..))),
            "FMin(+0.0) MUST keep legacy_mul guard (0*Inf -> +0 vs -0/0)"
        );
    }

    #[test]
    fn p10_mask_select_peepholes_collapses_paired_chains_and_respects_wave_and_asymmetry() {
        let mut m = Module::default();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ty_in = m.func_ty(i32t, vec![i32t]);
        let ty_rl = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ty_st = m.func_ty(void, vec![i32t, i1t, i1t, i32t, i32t, i1t]);
        let f_in = m.function("dx.op.loadInput.i32", ty_in, Some(Attr::ReadNone), false);
        let f_rl = m.function("dx.op.waveReadLaneAt.i32", ty_rl, Some(Attr::NoUnwind), false);
        let f_st = m.function("dx.op.storeOutput.mixed", ty_st, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let (k0, k1, k2, k3, k7, k117) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(7),
            m.i32(117),
        );
        let tr = m.bool(true);
        let fl = m.bool(false);
        let r0 = m.call(b0, f_in, vec![k0]);
        let r1 = m.call(b0, f_in, vec![k1]);
        let r2 = m.call(b0, f_in, vec![k2]);
        let r3 = m.call(b0, f_in, vec![k3]);

        let mask = m.cmp(b0, pred::NE, r0, k0);
        let cond2 = m.cmp(b0, pred::NE, r1, k0);
        let sub_mask = m.bin(b0, Bin::And, mask, cond2);

        // 1) Paired Wave64 VALU chain: `bitcast(select(mask, bitcast(f1), 0))` -> `fadd` -> `select(mask, ..., old)`
        //    plus second overwrite `select(mask, final, first_sel)` -> false arm bypasses `first_sel` to `r2`!
        let f1 = m.cast(b0, Cast::SiToFp, r1, f32t);
        let f2 = m.cast(b0, Cast::SiToFp, r2, f32t);
        let b1 = m.cast(b0, Cast::Bitcast, f1, i32t);
        let sel1 = m.select(b0, mask, b1, r2);
        let f1_re = m.cast(b0, Cast::Bitcast, sel1, f32t);
        let sum_f = m.bin(b0, Bin::Add, f1_re, f2);
        let sum_i = m.cast(b0, Cast::Bitcast, sum_f, i32t);
        let sel2 = m.select(b0, mask, sum_i, sel1);

        // 2) `and(sub_mask, cmp(select(mask, r3, 0), 7))` -> bypasses `select` to `r3` directly!
        let sel_cmp = m.select(b0, mask, r3, k0);
        let cmp_v = m.cmp(b0, pred::EQ, sel_cmp, k7);
        let guarded_cmp = m.bin(b0, Bin::And, sub_mask, cmp_v);

        // 3) `and(mask, xor(and(mask, cond2), true))` -> `and(mask, xor(cond2, true))`!
        let inner_and = m.bin(b0, Bin::And, mask, cond2);
        let inner_not = m.bin(b0, Bin::Xor, inner_and, tr);
        let outer_and = m.bin(b0, Bin::And, mask, inner_not);

        // 4) Negative control A: `WaveReadLaneAt(select(mask, r3, 0), 0)` MUST keep its select!
        let sel_wave = m.select(b0, mask, r3, k0);
        let wave_v = m.call(b0, f_rl, vec![k117, sel_wave, k0]);
        let wave_guarded = m.select(b0, mask, wave_v, k0);

        // 5) Negative control B: `UDiv(r1, select(mask, r3, 1))` MUST keep its select (avoid div-by-0)!
        let sel_div = m.select(b0, mask, r3, k1);
        let div_v = m.bin(b0, Bin::UDiv, r1, sel_div);
        let div_guarded = m.select(b0, mask, div_v, k0);

        // 6) Anti-bug control C: symmetric `and(select(mask, true, false), select(mask, true, false))`
        //    MUST NOT falsely fold both sides to `true`!
        let s_a = m.select(b0, mask, tr, fl);
        let s_b = m.select(b0, mask, tr, fl);
        let sym_and = m.bin(b0, Bin::And, s_a, s_b);

        m.call(
            b0,
            f_st,
            vec![sel2, guarded_cmp, outer_and, wave_guarded, div_guarded, sym_and],
        );
        m.terminate(b0, Term::Ret);

        for _ in 0..3 {
            let changed = m.p10_mask_select_peepholes();
            m.optimise(opt::DEFAULT);
            if !changed {
                break;
            }
        }

        let st_id = *m.blocks[b0].body.last().expect("store");
        let Op::Call(_, ref args) = m.insts[st_id as usize].op else {
            panic!("expected store");
        };
        // Check (1): `sel1` must be completely dead, and `sel2`'s false arm must be `r2`!
        let super::V::Inst(sel1_id) = sel1 else { unreachable!() };
        assert!(
            !m.blocks[b0].body.contains(&sel1_id),
            "intermediate paired-Wave64 select must vanish completely"
        );
        let super::V::Inst(sel2_id) = args[0] else { panic!("expected sel2") };
        assert!(
            matches!(m.insts[sel2_id as usize].op, Op::Select(c, _, f) if c == mask && f == r2),
            "overwrite select(mask, new, select(mask, old1, r2)) must bypass false arm to r2"
        );
        // Check (2): `sel_cmp` must be dead (`icmp eq r3, 7` directly).
        let super::V::Inst(sel_cmp_id) = sel_cmp else { unreachable!() };
        assert!(
            !m.blocks[b0].body.contains(&sel_cmp_id),
            "select inside and(sub_mask, cmp(select(mask, r3, 0), 7)) must vanish"
        );
        // Check (3): `inner_and` must be dead.
        let super::V::Inst(inner_and_id) = inner_and else { unreachable!() };
        assert!(
            !m.blocks[b0].body.contains(&inner_and_id),
            "redundant inner mask in and(m, xor(and(m, x), true)) must vanish"
        );
        // Check (4): `sel_wave` MUST survive (WaveReadLaneAt reads other lanes!).
        let super::V::Inst(sel_wave_id) = sel_wave else { unreachable!() };
        assert!(
            m.blocks[b0].body.contains(&sel_wave_id),
            "select feeding WaveReadLaneAt MUST NOT be bypassed"
        );
        // Check (5): `sel_div` MUST survive (UDiv may trap on 0!).
        let super::V::Inst(sel_div_id) = sel_div else { unreachable!() };
        assert!(
            m.blocks[b0].body.contains(&sel_div_id),
            "select feeding UDiv divisor MUST NOT be bypassed"
        );
        // Check (6): `sym_and` MUST evaluate to `mask` (never constant `true`!).
        assert_eq!(
            args[5], mask,
            "symmetric and(select(mask, true, false), select(mask, true, false)) must fold to mask, never true"
        );
    }
}
