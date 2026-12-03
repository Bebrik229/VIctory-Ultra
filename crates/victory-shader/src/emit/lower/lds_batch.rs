//! One meeting of the host waves for a run of LDS accesses only one half of the console wave
//! makes (`VICTORY_OPT_LDS_BATCH`, default on unless `0` when `VICTORY_OPT_P11J` is on).
//!
//! Provenance: adapted from `trustno1-coder/darner` (`crates/darner-shader/src/emit/lower/lds_batch.rs`,
//! GPL-3.0-or-later).

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg};
use crate::structure::{Bool, Meets, Structured};

/// The LDS accesses (block, instruction) that only lanes of one half of the console wave make,
/// with that half (0: lanes 0..31, 1: lanes 32..63). Empty unless enabled and a console wave64
/// compute program with groups of `threads` whose first dimension is a multiple of 64.
pub(super) fn one_half(p: &Program, st: &Structured, threads: [u32; 3]) -> HashMap<(usize, usize), u8> {
    let mut out = HashMap::new();
    if !super::super::opt_lds_batch_on() || !p.wave64 || threads[0] % 64 != 0 {
        return out;
    }
    let Some(&(_, v0)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)) else {
        return out;
    };
    let mut tests: Vec<(Bool, u8)> = Vec::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if !matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
            || v.dpp.is_some()
            || v.sdwa.is_some()
            || v.neg != 0
            || v.abs != 0
        {
            continue;
        }
        let constant = |op: &Operand| match *op {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        };
        let thread = |op: &Operand| {
            matches!(*op, Operand::Vector { reg: 0, .. }) && inst.read(Reg::V(0)) == Some(v0)
        };
        let k = match v.src.as_slice() {
            [a, b, ..] if thread(b) => constant(a),
            [a, b, ..] if thread(a) => constant(b),
            _ => None,
        };
        let Some(k) = k else { continue };
        let Some(Operand::Scalar { code, .. }) = v.dst else {
            continue;
        };
        let Some(low) = inst.write(Reg::S(code)) else {
            continue;
        };
        let Some(&bit) = st.masks.get(&low) else {
            continue;
        };
        tests.push((bit, (k % 64 / 32) as u8));
    }
    if tests.is_empty() {
        return out;
    }
    let mut meets = Meets::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if !matches!(inst.fields, Fields::Ds { gds: false, .. })
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
            {
                continue;
            }
            let mut runs = vec![(st.reach[b], true)];
            if let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() {
                runs.push((g, true));
            }
            for &(bit, half) in &tests {
                let mut not = runs.clone();
                not.push((bit, false));
                if !st.bools.meet_seen(&not, &mut meets) {
                    out.insert((b, i), half);
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
pub(in crate::emit) fn lower_with_test_check(
    native: &crate::native::NativeProgram,
    p: &Program,
    st: &Structured,
) -> HashMap<(usize, usize), u8> {
    let crate::native::StageIo::Cs(cs) = native.io else {
        return HashMap::new();
    };
    one_half(p, st, cs.threads)
}
