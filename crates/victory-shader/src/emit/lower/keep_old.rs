//! Guard selects that keep an old VGPR value no lane can ever read
//! (`VICTORY_OPT_GUARD_LIVENESS`, default on unless `0` when `VICTORY_OPT_P11J` is on).
//!
//! Provenance: adapted from `trustno1-coder/darner` (`crates/darner-shader/src/emit/lower/keep_old.rs`,
//! GPL-3.0-or-later).
//!
//! A vector instruction that a lane reaches with its EXEC bit clear ([`Structured::guards`]) keeps
//! the register's old value in that lane: the lowering selects between the new value and the old
//! one. The select is needed only if such a lane can read what it kept before the register is
//! written again in that lane. [`free_writes`] finds the guarded VGPR writes where no lane can:
//! their result is lowered without the select (the lanes outside EXEC then hold the new value,
//! which nothing reads).

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Bool, Meets, Structured};

/// Where a value is read.
#[derive(Debug, Clone, Copy)]
enum Use {
    /// Instruction `i` of block `b` reads it from `Reg`.
    Inst(usize, usize, Reg),
    /// Phi `k` of block `b` takes it from predecessor `p` (an index into `preds`).
    Phi(usize, usize, usize),
}

/// Values followed per guarded write before it is conservatively refused.
const BUDGET: usize = 4096;

/// Whether `inst` may read a VGPR of another lane than its own (or let a lane's register decide
/// another lane's result).
pub(super) fn cross_lane(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swap")
                || name.starts_with("v_interp")
        }
        Fields::Ds { .. } => {
            name.contains("swizzle") || name.contains("permute") || name.contains("gws")
        }
        // A sample or gather without an explicit level or derivatives takes its level from the
        // quad's coordinates.
        Fields::Image { .. } => {
            let sampled = name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name.starts_with("image_get_lod");
            let explicit =
                name.contains("_lz") || name.contains("_l_") || name.ends_with("_l") || name.contains("_d");
            sampled && !explicit
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
        Fields::Buffer { .. } | Fields::Flat { .. } => false,
        // Anything else (exports, ray queries, unknown): do not follow.
        _ => true,
    }
}

/// Whether `inst` writes VGPR `reg` whole in every lane it runs, from operands other than `reg`:
/// a plain 32-bit VALU result.
fn writes_whole(inst: &crate::ir::Inst, reg: u16) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let name = inst.name();
    let full_width = name.ends_with("_f32")
        || name.ends_with("_u32")
        || name.ends_with("_i32")
        || name.ends_with("_b32")
        || name.ends_with("_f64")
        || name.ends_with("_u64")
        || name.ends_with("_i64")
        || name.ends_with("_b64")
        || name.starts_with("v_cvt_f32_")
        || name.starts_with("v_cvt_u32_")
        || name.starts_with("v_cvt_i32_")
        || name.starts_with("v_cvt_off_f32_");
    if !full_width
        || v.dpp.is_some()
        || v.sdwa.is_some()
        || v.opsel != 0
        || name.contains("16")
        || name.contains("lane")
        || name.contains("mac")
        || name.contains("dot")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.starts_with("v_interp")
    {
        return false;
    }
    let Some(Operand::Vector { reg: d, dwords }) = v.dst else {
        return false;
    };
    if !(d..d.saturating_add(u16::from(dwords.max(1)))).contains(&reg) {
        return false;
    }
    !v.src.iter().any(|op| match *op {
        Operand::Vector { reg: s, dwords } => {
            (s..s.saturating_add(u16::from(dwords.max(1)))).contains(&reg)
        }
        _ => false,
    })
}

/// The guarded VGPR writes whose old value no lane can read, by the value they write.
/// Empty unless `VICTORY_OPT_GUARD_LIVENESS` is on.
pub(super) fn free_writes(p: &Program, st: &Structured) -> HashSet<Value> {
    if !super::super::opt_guard_liveness_on() {
        return HashSet::new();
    }
    free_writes_of(p, st)
}

pub(super) fn free_writes_of(p: &Program, st: &Structured) -> HashSet<Value> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (k, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = k;
    }
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            for (at, &a) in phi.args.iter().enumerate() {
                uses.entry(a).or_default().push(Use::Phi(b, k, at));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                uses.entry(v).or_default().push(Use::Inst(b, i, reg));
            }
        }
    }
    let mut meets = Meets::default();
    let mut free = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() else {
                continue;
            };
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            let name = inst.name();
            if v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swap")
            {
                continue;
            }
            for &(reg, w) in &inst.writes {
                if !matches!(reg, Reg::V(_)) {
                    continue;
                }
                let mut budget = BUDGET;
                if unread(p, st, &uses, &rpo, w, &[(g, false)], &mut budget, &mut meets) {
                    free.insert(w);
                }
            }
        }
    }
    free
}

/// Whether no lane of `bad` (lanes where `v` holds a value that would have been kept) reads `v`
/// or a value that keeps it.
#[allow(clippy::too_many_arguments)]
fn unread(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    rpo: &[usize],
    v: Value,
    bad: &[(Bool, bool)],
    budget: &mut usize,
    meets: &mut Meets,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let Some(list) = uses.get(&v) else {
        return true;
    };
    for &u in list {
        match u {
            Use::Phi(b, k, at) => {
                let block = &p.blocks[b];
                let Some(&pred) = block.preds.get(at) else {
                    return false;
                };
                if rpo[b] == usize::MAX || rpo[pred] == usize::MAX || rpo[b] <= rpo[pred] {
                    // A back edge (or a block not reached): not followed.
                    return false;
                }
                if !unread(p, st, uses, rpo, block.phis[k].value, bad, budget, meets) {
                    return false;
                }
            }
            Use::Inst(b, i, reg) => {
                let inst = &p.blocks[b].insts[i];
                if cross_lane(inst) {
                    return false;
                }
                let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
                let Reg::V(r) = reg else {
                    return false;
                };
                let result = inst.write(reg);
                if let Some(next) = result
                    && writes_whole(inst, r)
                {
                    let Some(g) = guard else { continue };
                    let mut more = bad.to_vec();
                    more.push((g, false));
                    if !unread(p, st, uses, rpo, next, &more, budget, meets) {
                        return false;
                    }
                    continue;
                }
                let mut runs = bad.to_vec();
                runs.push((st.reach[b], true));
                if let Some(g) = guard {
                    runs.push((g, true));
                }
                if st.bools.meet_seen(&runs, meets) {
                    return false;
                }
                if let Some(next) = result
                    && guard.is_some()
                    && !unread(p, st, uses, rpo, next, bad, budget, meets)
                {
                    return false;
                }
            }
        }
    }
    true
}
