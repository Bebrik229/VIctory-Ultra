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
    /// Pass 1: unsigned `[lo, hi]` interval propagation over `i32` values to fold
    /// provably constant integer comparisons (e.g. `((x & 127) + 1) == 0 -> false`,
    /// `128 < ((x & 127) + 1) -> false`), redundant `UMin` clamps, and constant
    /// `WaveReadLaneFirst`.
    pub(super) fn fold_mesh_count_ranges(&mut self, threads: Option<[u32; 3]>) -> bool {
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
        for &b in &tree.order {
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
                    Op::Bin(bin, a, b_op) if is_i32 => {
                        let a = resolve(&replace, a);
                        let b_op = resolve(&replace, b_op);
                        let (alo, ahi) = get_range(self, &ranges, a);
                        let (blo, bhi) = get_range(self, &ranges, b_op);
                        ranges[id as usize] = match bin {
                            Bin::And => (0, ahi.min(bhi)),
                            Bin::Add => match (alo.checked_add(blo), ahi.checked_add(bhi)) {
                                (Some(lo), Some(hi)) => (lo, hi),
                                _ => (0, u32::MAX),
                            },
                            Bin::LShr => match const_u32(self, b_op) {
                                Some(s) if s < 32 => (alo >> s, ahi >> s),
                                _ => (0, ahi),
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
                        } else if fname == "dx.op.waveReadLaneFirst.i32" && args.len() == 2 {
                            let arg = resolve(&replace, args[1]);
                            if matches!(arg, V::Const(_)) {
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
                            _ => None,
                        };
                        if let Some(val) = folded {
                            replace.insert(id, if val { k_true } else { k_false });
                        }
                    }
                    _ => {}
                }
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
    /// - If `asked` is `FMin(FAbs(a), FAbs(b))` and exactly one factor is proven finite,
    ///   rewrites the `Select` to test `finite_factor == 0.0`, dropping `FAbs`+`FAbs`+`FMin`
    ///   and exposing identical `fcmp oeq` tests to CSE.
    pub(super) fn simplify_legacy_mul_guards(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let i1t = self.int(1);
        let fzero = self.f32(0);

        let mut replace: HashMap<u32, V> = HashMap::new();
        // `(block, select_id, finite_factor, zero_val, mul_val)`
        let mut narrow: Vec<(usize, u32, V, V, V)> = Vec::new();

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
                let V::Inst(ci) = c else { continue };
                let Op::Cmp(pred::OEQ, ca, cb) = self.insts[ci as usize].op else {
                    continue;
                };
                let asked = if self.float_k(cb) == Some(0.0) {
                    ca
                } else if self.float_k(ca) == Some(0.0) {
                    cb
                } else {
                    continue;
                };
                if !self.is_legacy_mul_zero_guard(asked, ma, mb) {
                    continue;
                }
                let is_fmin_guard = asked != ma && asked != mb && {
                    matches!(asked, V::Inst(ai) if matches!(
                        &self.insts[ai as usize].op,
                        Op::Call(_, args) if args.len() == 3 && self.int_k(args[0]) == Some((32, 36))
                    ))
                };
                let nz_a = is_nonzero_finite_f32(self, ma, 8);
                let nz_b = is_nonzero_finite_f32(self, mb, 8);
                // 1) One-sided guard `asked == ma` where `ma` is provably non-zero finite -> `asked == 0.0` is always false!
                if (asked == ma && nz_a) || (asked == mb && nz_b) {
                    replace.insert(id, f);
                    continue;
                }
                // 2) `FMin(FAbs(ma), FAbs(mb)) == 0.0` (only emitted under `rdna::LEGACY`):
                if is_fmin_guard {
                    if nz_a || nz_b {
                        replace.insert(id, f);
                        continue;
                    }
                    let ba = self.bounded(ma, 12).is_some();
                    let bb = self.bounded(mb, 12).is_some();
                    if ba && bb {
                        replace.insert(id, f);
                    } else if ba {
                        narrow.push((b, id, ma, t, f));
                    } else if bb {
                        narrow.push((b, id, mb, t, f));
                    }
                }
            }
        }

        if replace.is_empty() && narrow.is_empty() {
            return false;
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

        for ann_id in candidates {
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

            // Pull single-use `createHandle*` + up to 2 single-use index ops (`add`/`lshr`/etc.) in `b_def`.
            let mut chain: Vec<u32> = vec![ann_id];
            if def_block[h_id as usize] == b_def
                && use_count[h_id as usize] == 1
                && !moves_out.contains(&h_id)
            {
                chain.push(h_id);
                if hname == "dx.op.createHandleFromHeap"
                    && let V::Inst(idx_id) = h_args[1]
                    && def_block[idx_id as usize] == b_def
                    && use_count[idx_id as usize] == 1
                    && !moves_out.contains(&idx_id)
                    && let Op::Bin(Bin::LShr | Bin::Add | Bin::Shl | Bin::And | Bin::Or, ia, ib) =
                        self.insts[idx_id as usize].op
                {
                    chain.push(idx_id);
                    for sub in [ia, ib] {
                        if let V::Inst(sid) = sub
                            && def_block[sid as usize] == b_def
                            && use_count[sid as usize] == 1
                            && !moves_out.contains(&sid)
                            && matches!(
                                self.insts[sid as usize].op,
                                Op::Bin(Bin::Add | Bin::LShr | Bin::Shl | Bin::And | Bin::Or, _, _)
                            )
                        {
                            chain.push(sid);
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
        assert!(m.fold_mesh_count_ranges(Some([128, 1, 1])));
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

        assert!(m.simplify_legacy_mul_guards());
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
}
