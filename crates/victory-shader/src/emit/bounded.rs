//! Loops whose iteration count is a constant below the stage's limit
//! ([`super::speed::BOUNDED_LOOPS`], after maren-halv/VIctory-Fast's
//! `is_provably_bounded_loop`, 965e092).
//!
//! Every loop header of a translated program counts its iterations and leaves
//! the program at the stage's limit (`LOOP_LIMIT`): a phi, an add, a compare
//! and an extra exit per iteration, and a loop the driver cannot unroll. A
//! loop with one back edge, an induction variable that starts at a constant on
//! every way in and moves by a constant step in every iteration (no
//! wrap-around), and an exit at its header or latch on an integer compare of
//! that variable with a constant, runs a number of times known here; when that
//! number stays below the limit the counter can never stop it, and it goes.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand, Valu};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::resource::Site;
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// What the check needs of a program's control flow, made once.
pub(super) struct Loops {
    /// Position in reverse postorder (`usize::MAX`: not reached).
    index: Vec<usize>,
    idom: Vec<usize>,
    /// The instruction that writes each value.
    def_site: HashMap<Value, Site>,
}

impl Loops {
    pub(super) fn new(p: &Program) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            index[b] = n;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let def_site = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, blk)| {
                blk.insts
                    .iter()
                    .enumerate()
                    .flat_map(move |(i, inst)| inst.writes.iter().map(move |&(_, w)| (w, (b, i))))
            })
            .collect();
        Self { index, idom, def_site }
    }

    fn reached(&self, b: usize) -> bool {
        self.index[b] != usize::MAX
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if !self.reached(a) || !self.reached(b) {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let up = self.idom[b];
            if up == b || up == usize::MAX {
                return false;
            }
            b = up;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Cmp {
    fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }
    /// The same test with its operands swapped.
    fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            same => same,
        }
    }
    fn eval(self, signed: bool, a: u32, b: u32) -> bool {
        let (a, b) = if signed {
            (i64::from(a as i32), i64::from(b as i32))
        } else {
            (i64::from(a), i64::from(b))
        };
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
    fn of(op: &str) -> Option<Self> {
        Some(match op {
            "eq" => Self::Eq,
            "lg" | "ne" => Self::Ne,
            "lt" => Self::Lt,
            "le" => Self::Le,
            "gt" => Self::Gt,
            "ge" => Self::Ge,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arg {
    Val(Value),
    Const(u32),
}

fn operand(inst: &Inst, op: &Operand) -> Option<Arg> {
    match *op {
        Operand::Scalar { code: NULL, .. } => Some(Arg::Const(0)),
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(Arg::Val),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(Arg::Val),
        Operand::Literal(k) => Some(Arg::Const(k)),
        Operand::Const(c) => crate::resource::inline(c).map(Arg::Const),
        _ => None,
    }
}

/// A VALU instruction without modifiers.
fn plain(inst: &Inst) -> Option<&Valu> {
    let Fields::Valu(v) = &inst.fields else { return None };
    (v.dpp.is_none() && v.sdwa.is_none() && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0)
        .then_some(v)
}

struct Check<'a> {
    p: &'a Program,
    st: &'a Structured,
    l: &'a Loops,
}

impl Check<'_> {
    /// The instruction writing `v`, unless a lane condition guards it.
    fn def(&self, v: Value) -> Option<(Site, &Inst)> {
        let &(b, i) = self.l.def_site.get(&v)?;
        if self.st.guards[b][i].is_some() {
            return None;
        }
        Some(((b, i), &self.p.blocks[b].insts[i]))
    }

    /// `v` through up to four plain moves.
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..4 {
            let Some((_, inst)) = self.def(v) else { break };
            let src = match inst.name() {
                "s_mov_b32" => match &inst.fields {
                    Fields::Sop { src, .. } if src.len() == 1 => src[0],
                    _ => break,
                },
                "v_mov_b32" => match plain(inst) {
                    Some(f) if f.src.len() == 1 => f.src[0],
                    _ => break,
                },
                _ => break,
            };
            match operand(inst, &src) {
                Some(Arg::Val(next)) => v = next,
                _ => break,
            }
        }
        v
    }

    fn constant(&self, v: Value) -> Option<u32> {
        let (_, inst) = self.def(self.source(v))?;
        match inst.name() {
            "s_movk_i32" => match &inst.fields {
                Fields::Sop { imm: Some(imm), .. } => Some(*imm as i16 as i32 as u32),
                _ => None,
            },
            "s_mov_b32" => match &inst.fields {
                Fields::Sop { src, .. } => match operand(inst, src.first()?)? {
                    Arg::Const(k) => Some(k),
                    Arg::Val(_) => None,
                },
                _ => None,
            },
            "v_mov_b32" => match operand(inst, plain(inst)?.src.first()?)? {
                Arg::Const(k) => Some(k),
                Arg::Val(_) => None,
            },
            _ => None,
        }
    }

    fn resolve(&self, a: Arg) -> Arg {
        match a {
            Arg::Const(k) => Arg::Const(k),
            Arg::Val(v) => match self.constant(v) {
                Some(k) => Arg::Const(k),
                None => Arg::Val(self.source(v)),
            },
        }
    }

    /// An integer compare: its operands, test and signedness.
    fn compare(&self, site: Site) -> Option<(Arg, Arg, Cmp, bool)> {
        if self.st.guards[site.0][site.1].is_some() {
            return None;
        }
        let inst = &self.p.blocks[site.0].insts[site.1];
        let name = inst.name();
        if let Some(op) = name.strip_prefix("s_cmpk_").or(name.strip_prefix("s_cmp_")) {
            if !op.ends_with("_i32") && !op.ends_with("_u32") {
                return None;
            }
            let signed = op.ends_with("_i32");
            let test = Cmp::of(op.get(..2)?)?;
            let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
            let a = operand(inst, src.first()?)?;
            let b = if name.starts_with("s_cmpk_") {
                let k = (*imm)?;
                Arg::Const(if signed { k as i16 as i32 as u32 } else { u32::from(k) })
            } else {
                operand(inst, src.get(1)?)?
            };
            return Some((a, b, test, signed));
        }
        let rest = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_"))?;
        let f = plain(inst)?;
        let (op, ty) = rest.rsplit_once('_')?;
        if !matches!(ty, "i32" | "u32") {
            return None;
        }
        let test = Cmp::of(op)?;
        let a = operand(inst, f.src.first()?)?;
        let b = operand(inst, f.src.get(1)?)?;
        Some((a, b, test, ty == "i32"))
    }

    /// The step `phi` takes to `next` each iteration: the block it is taken
    /// in, the value after it, and the constant added.
    fn step(&self, next: Value, phi: Value) -> Option<(usize, Value, i64)> {
        let v = self.source(next);
        let ((b, _), inst) = self.def(v)?;
        let name = inst.name();
        let two = |a: &Operand, b: &Operand| Some((self.resolve(operand(inst, a)?), self.resolve(operand(inst, b)?)));
        let delta = match name {
            "s_addk_i32" => {
                let Fields::Sop { dst: Some(d), imm: Some(imm), .. } = &inst.fields else { return None };
                match self.resolve(operand(inst, d)?) {
                    Arg::Val(x) if x == phi => i64::from(*imm as i16),
                    _ => return None,
                }
            }
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" => {
                let Fields::Sop { src, .. } = &inst.fields else { return None };
                let sub = name.starts_with("s_sub");
                match two(src.first()?, src.get(1)?)? {
                    (Arg::Val(x), Arg::Const(k)) if x == phi => {
                        if sub { -i64::from(k as i32) } else { i64::from(k as i32) }
                    }
                    (Arg::Const(k), Arg::Val(x)) if x == phi && !sub => i64::from(k as i32),
                    _ => return None,
                }
            }
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" => {
                let f = plain(inst)?;
                match (name, two(f.src.first()?, f.src.get(1)?)?) {
                    ("v_add_nc_u32", (Arg::Val(x), Arg::Const(k)) | (Arg::Const(k), Arg::Val(x))) if x == phi => {
                        i64::from(k as i32)
                    }
                    ("v_sub_nc_u32", (Arg::Val(x), Arg::Const(k))) if x == phi => -i64::from(k as i32),
                    ("v_subrev_nc_u32", (Arg::Const(k), Arg::Val(x))) if x == phi => -i64::from(k as i32),
                    _ => return None,
                }
            }
            _ => return None,
        };
        if delta == 0 || delta.unsigned_abs() > u64::from(i32::MAX as u32) {
            return None;
        }
        Some((b, v, delta))
    }
}

/// Whether a loop from `init` by `delta` while `test(i, bound)` holds stops
/// within `limit - 1` back edges, without the variable wrapping: tested
/// before the step (`after_step` false) or after it.
fn stops(init: u32, delta: i64, bound: u32, test: Cmp, signed: bool, after_step: bool, limit: u32) -> bool {
    if limit == 0 {
        return false;
    }
    let cap = (limit - 1).min(1 << 16);
    let next = |cur: u32| -> Option<u32> {
        if signed {
            let n = i64::from(cur as i32) + delta;
            (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&n).then_some(n as i32 as u32)
        } else {
            let n = i64::from(cur) + delta;
            (0..=i64::from(u32::MAX)).contains(&n).then_some(n as u32)
        }
    };
    let mut cur = init;
    for _ in 0..=cap {
        if after_step {
            let Some(n) = next(cur) else { return false };
            if !test.eval(signed, n, bound) {
                return true;
            }
            cur = n;
        } else {
            if !test.eval(signed, cur, bound) {
                return true;
            }
            let Some(n) = next(cur) else { return false };
            cur = n;
        }
    }
    false
}

/// Whether the loop at `header` provably takes fewer than `limit` back edges
/// whenever it is entered (its iteration counter could never stop it).
pub(super) fn bounded(p: &Program, st: &Structured, l: &Loops, header: usize, limit: u32) -> bool {
    let c = Check { p, st, l };
    if !l.reached(header) {
        return false;
    }
    let (mut back, mut entries) = (Vec::new(), Vec::new());
    for (k, &q) in p.blocks[header].preds.iter().enumerate() {
        if !l.reached(q) {
            continue;
        }
        if l.index[header] <= l.index[q] { back.push((k, q)) } else { entries.push(k) }
    }
    let [(latch_k, latch)] = back[..] else { return false };
    if entries.is_empty() || !l.dominates(header, latch) {
        return false;
    }
    // The natural loop; an irreducible one is left alone.
    let mut body = HashSet::from([header, latch]);
    let mut work = vec![latch];
    while let Some(u) = work.pop() {
        if !l.dominates(header, u) {
            return false;
        }
        if u == header {
            continue;
        }
        for &q in &p.blocks[u].preds {
            if l.reached(q) && body.insert(q) {
                work.push(q);
            }
        }
    }
    let mut exits = vec![latch];
    if header != latch {
        exits.push(header);
    }
    for at in exits {
        if st.wide.contains(&at) {
            continue;
        }
        let LaneExit::Branch { when, taken, not_taken } = st.exits[at] else { continue };
        let stay_if_taken = if at == latch {
            match (taken == header && !body.contains(&not_taken), not_taken == header && !body.contains(&taken)) {
                (true, _) => true,
                (_, true) => false,
                _ => continue,
            }
        } else {
            match (body.contains(&taken), body.contains(&not_taken)) {
                (true, false) => true,
                (false, true) => false,
                _ => continue,
            }
        };
        // The branch on one compare (or its negation).
        let (atom, stay_if_true) = match st.bools.node(when) {
            Some((atom, Bool::FALSE, Bool::TRUE)) => (atom, stay_if_taken),
            Some((atom, Bool::TRUE, Bool::FALSE)) => (atom, !stay_if_taken),
            _ => continue,
        };
        let (Atom::Uniform(cmp) | Atom::Lane(cmp)) = atom else { continue };
        let Some(&site) = l.def_site.get(&cmp) else { continue };
        if !body.contains(&site.0) || !l.dominates(site.0, at) {
            continue;
        }
        let Some((a, b, test, signed)) = c.compare(site) else { continue };
        let mut stay = if stay_if_true { test } else { test.invert() };
        let (tested, bound) = match (c.resolve(a), c.resolve(b)) {
            (Arg::Val(v), Arg::Const(k)) => (v, k),
            (Arg::Const(k), Arg::Val(v)) => {
                stay = stay.flip();
                (v, k)
            }
            _ => continue,
        };
        for phi in &p.blocks[header].phis {
            let counted = matches!(phi.reg, Reg::S(code) if code != EXEC && code != EXEC + 1)
                || matches!(phi.reg, Reg::V(_));
            if !counted {
                continue;
            }
            let Some((step_at, stepped, delta)) = c.step(phi.args[latch_k], phi.value) else { continue };
            if !body.contains(&step_at) || !l.dominates(step_at, latch) {
                continue;
            }
            let after_step = if tested == phi.value {
                false
            } else if tested == stepped {
                true
            } else {
                continue;
            };
            let inits: Option<Vec<u32>> = entries.iter().map(|&k| c.constant(phi.args[k])).collect();
            if inits.is_some_and(|inits| {
                inits.into_iter().all(|init| stops(init, delta, bound, stay, signed, after_step, limit))
            }) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trip_counts_stop_below_the_limit_and_never_wrap() {
        // for (i = 0; i < 16; i++), tested before the step
        assert!(stops(0, 1, 16, Cmp::Lt, false, false, 256));
        // tested after the step, counting down to 0
        assert!(stops(16, -1, 0, Cmp::Ne, false, true, 256));
        // 255 back edges are fine under a limit of 256 (the counter stops the
        // 256th), 256 are not
        assert!(stops(0, 1, 255, Cmp::Lt, false, false, 256));
        assert!(!stops(0, 1, 256, Cmp::Lt, false, false, 256));
        // tested after the step: i = 1..=255 stay, 255 back edges
        assert!(stops(0, 1, 256, Cmp::Lt, false, true, 256));
        assert!(!stops(0, 1, 257, Cmp::Lt, false, true, 256));
        // `i != 7` stepping by 2 from 0 never meets 7: it would wrap
        assert!(!stops(0, 2, 7, Cmp::Ne, false, false, 1 << 12));
        // unsigned i >= 0 holds forever: going below 0 wraps, refused
        assert!(!stops(3, -1, 0, Cmp::Ge, false, false, 1 << 12));
        // signed it stops
        assert!(stops(3, -1, 0, Cmp::Ge, true, false, 1 << 12));
    }

    fn sopp(op: u32, imm: i16) -> u32 {
        0xBF80_0000 | (op << 16) | u32::from(imm as u16)
    }

    fn loops(words: &[u32]) -> (Program, Structured, Loops) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 8).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = Loops::new(&p);
        (p, st, l)
    }

    fn header(p: &Program) -> usize {
        (0..p.blocks.len()).find(|&b| p.blocks[b].preds.iter().any(|&q| q >= b)).unwrap()
    }

    #[test]
    fn a_scalar_loop_to_a_constant_is_bounded_and_one_to_a_register_is_not() {
        // s_mov_b32 s2, 0 ; loop: s_add_u32 s2, s2, 1 ; s_cmp_lt_u32 s2, <n> ; s_cbranch_scc1 loop ; s_endpgm
        let program = |bound: u32| {
            vec![
                0xBE82_0380, // s_mov_b32 s2, 0
                0x8002_8102, // s_add_u32 s2, s2, 1
                0xBF0A_FF02, // s_cmp_lt_u32 s2, literal
                bound,
                sopp(0x05, -4), // s_cbranch_scc1 back to the add
                0xBF81_0000,
            ]
        };
        let (p, st, l) = loops(&program(16));
        let h = header(&p);
        assert!(bounded(&p, &st, &l, h, 256));
        // over the limit
        let (p, st, l) = loops(&program(100_000));
        assert!(!bounded(&p, &st, &l, header(&p), 256));
        // a bound in a register (s3): not a constant
        let words = vec![0xBE82_0380, 0x8002_8102, 0xBF0A_0302, sopp(0x05, -3), 0xBF81_0000];
        let (p, st, l) = loops(&words);
        assert!(!bounded(&p, &st, &l, header(&p), 256));
    }
}
