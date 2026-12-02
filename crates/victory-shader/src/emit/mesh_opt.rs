//! Bit-exact mesh shader and Wave64 half-wave exchange optimizations:
//! dynamic `SetMeshOutputCounts` hoisting with primitive full-coverage proof
//! (`OPT_MESH_COUNTS`), mesh group-uniformity propagation (`OPT_MESH_UNIFORM`),
//! and single-use / batched `v_readfirstlane_b32` LDS exchange (`OPT_MESH_EXCHANGE`).
//!
//! Provenance: antocorvo3000/SixPort b5bfbcdb7, Antonio Corvino, GPL-3.0-or-later.

use std::collections::{HashMap, HashSet};

use super::{GS_ALLOC_REQ, Lower, Parts, Stop, Why, unsupported};
use crate::emit::bitcode::{Attr, Bin, Cast, V, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::io::{Input, Io, Target};
use crate::ir::{EXEC, Exit, Inst, M0, Program, Reg, VCC, Value};
use crate::native::{NativeProgram, ResourceType, RootType, UsedResource};
use crate::resource::{Address, Site, Source};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

pub(super) const MESH_EXCHANGE_SITES: u32 = 8;
pub(super) const MESH_EXCHANGE_COALESCE_MAX: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct MeshAlloc {
    pub dom_b: usize,
    pub alloc_b: usize,
    pub empty_b: usize,
    pub m0_val: Value,
    pub empty_mask: Value,
    pub prim_covered: bool,
}

pub(super) struct MeshUniformCtx<'a> {
    pub x: &'a Parts<'a>,
    pub scalar: &'a HashMap<Site, Address>,
    pub descriptors: &'a HashMap<(Site, bool), &'a Source>,
    pub writes_uavs: bool,
}

fn used_kind_for<'a>(
    native: &'a NativeProgram,
    scalar: &HashMap<Site, Address>,
    src: &Source,
) -> Option<&'a UsedResource> {
    if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } = src
    {
        return used_kind_for(native, scalar, args.first()?);
    }
    if let Source::LanePhi { args, .. } = src {
        return args
            .iter()
            .flatten()
            .find_map(|a| used_kind_for(native, scalar, a));
    }
    if let Source::Built { address, .. } = src {
        let rp = native.layout.get(address.param)?;
        return native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
    }
    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
        return None;
    };
    let a = scalar.get(load)?;
    let rp = native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = (a.offset / 4) + u32::from(*first);
    native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == rp.user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

fn scalar_only_source(src: &Source) -> bool {
    match src {
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            args.iter().all(scalar_only_source)
        }
        Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_) => true,
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => false,
    }
}

/// VGPR values that are the same in every lane holding them (`all` is [`super::all_lane_blocks`]).
pub(super) fn lane_uniform(
    p: &Program,
    st: &Structured,
    io: &Io,
    all: &[bool],
    ordered_lds: bool,
    mesh_ctx: Option<&MeshUniformCtx<'_>>,
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mask_uniform = |v: Value| -> bool {
        st.masks.get(&v).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
        })
    };
    let mut same: HashSet<Value> = HashSet::new();
    if crate::emit::opt_dead_lds_barriers_on() {
        for &(v, input) in &io.inputs {
            if matches!(input, Input::MeshGroup | Input::GroupId(_)) {
                same.insert(v);
            }
        }
    }
    if let Some(ctx) = mesh_ctx {
        for &(val, input) in &ctx.x.io.inputs {
            if matches!(input, Input::MeshGroup) {
                same.insert(val);
            }
        }
    }
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let in_all = all.get(b).copied().unwrap_or(false);
        let whole = block
            .preds
            .iter()
            .all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            let allow = matches!(phi.reg, Reg::V(_))
                || (mesh_ctx.is_some() && matches!(phi.reg, Reg::S(_)) && is_mask(phi.value));
            if allow && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if st.guards[b][i].is_some() {
                continue;
            }
            if let Some(ctx) = mesh_ctx
                && in_all
            {
                let exec_uniform = inst
                    .read(Reg::S(EXEC))
                    .is_none_or(|ev| same.contains(&ev) || mask_uniform(ev));
                if let Fields::Sop { src, .. } = &inst.fields {
                    let sop_alike = exec_uniform
                        && src.iter().all(|op| match *op {
                            Operand::Scalar { code, .. } if code != NULL => {
                                inst.read(Reg::S(code)).is_none_or(|x| {
                                    !is_mask(x) || same.contains(&x) || mask_uniform(x)
                                })
                            }
                            _ => true,
                        });
                    for &(_, w) in &inst.writes {
                        if let Some(lo) = st.highs.get(&w) {
                            if same.contains(lo) {
                                same.insert(w);
                            }
                        } else if st.masks.contains_key(&w) && (mask_uniform(w) || sop_alike) {
                            same.insert(w);
                        }
                    }
                    continue;
                }
                if let Fields::Buffer {
                    addr,
                    soffset,
                    offen,
                    idxen,
                    lds,
                    tfe,
                    cache,
                    ..
                } = &inst.fields
                {
                    let is_srv_load = inst.name().starts_with("buffer_load_")
                        && !lds
                        && !tfe
                        && !cache.glc
                        && !ctx.writes_uavs
                        && ctx.descriptors.get(&((b, i), false)).is_some_and(|s| {
                            scalar_only_source(s)
                                && used_kind_for(ctx.x.native, ctx.scalar, s).map_or_else(
                                    || {
                                        s.leaves().iter().all(|l| {
                                            matches!(l, Source::Loaded { load, .. }
                                                if ctx.scalar.get(load)
                                                    .and_then(|a| ctx.x.native.layout.get(a.param))
                                                    .is_some_and(|rp| matches!(
                                                        rp.root,
                                                        RootType::ResourceHeap | RootType::Constants
                                                    )))
                                        })
                                    },
                                    |u| u.kind != ResourceType::Uav,
                                )
                        });
                    let soff_ok = match *soffset {
                        Operand::Scalar { code, .. } if code != NULL => inst
                            .read(Reg::S(code))
                            .is_none_or(|x| !is_mask(x) || same.contains(&x)),
                        _ => true,
                    };
                    let addr_ok = match *addr {
                        Operand::Vector { reg: areg, .. } => {
                            (!*idxen || inst.read(Reg::V(areg)).is_some_and(|x| same.contains(&x)))
                                && (!*offen
                                    || inst
                                        .read(Reg::V(areg + u16::from(*idxen)))
                                        .is_some_and(|x| same.contains(&x)))
                        }
                        _ => false,
                    };
                    if is_srv_load && soff_ok && addr_ok {
                        same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    }
                    continue;
                }
            }
            let name = inst.name();
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords: 1 }),
                    gds: false,
                    ..
                } if ordered_lds && name == "ds_read_b32" => {
                    if inst.read(Reg::V(*reg)).is_some_and(|a| same.contains(&a)) {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                _ => continue,
            };
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    let read: Vec<Value> = inst
                        .reads
                        .iter()
                        .filter(|r| matches!(r.0, Reg::V(x) if x >= reg))
                        .map(|r| r.1)
                        .collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                Operand::Scalar { code, .. } if code != NULL => inst
                    .read(Reg::S(code))
                    .is_none_or(|x| !is_mask(x) || same.contains(&x)),
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// SSA values proven identical across every host warp of the entire mesh workgroup.
/// Unlike [`lane_uniform`] (which proves uniformity within one 64-lane console wave assuming
/// `exchange_halves`), this rejects `Input::MergedWaveInfo` when `threads > 64` and rejects
/// `v_readfirstlane_b32` of non-workgroup-uniform VGPRs whenever `threads > 64` or
/// `!ms_exchange`. Required so `SetMeshOutputCounts` receives identical counts in all warps.
#[allow(clippy::too_many_arguments)]
pub(super) fn workgroup_uniform(
    p: &Program,
    st: &Structured,
    io: &Io,
    all: &[bool],
    def_block: &HashMap<Value, usize>,
    threads: u32,
    ms_exchange: bool,
    ctx: &MeshUniformCtx<'_>,
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut wg: HashSet<Value> = HashSet::new();
    for &(v, input) in io.inputs.iter().chain(ctx.x.io.inputs.iter()) {
        if matches!(input, Input::MeshGroup | Input::GroupId(_)) {
            wg.insert(v);
        }
    }
    let live_in_wg = |reg: Reg, rval: Value, wg: &HashSet<Value>| -> bool {
        if wg.contains(&rval) {
            return true;
        }
        if def_block.contains_key(&rval) {
            return false;
        }
        match reg {
            Reg::S(code) if code != EXEC && code != VCC => {
                !(threads > 64
                    && io
                        .inputs
                        .iter()
                        .chain(ctx.x.io.inputs.iter())
                        .any(|&(iv, inp)| iv == rval && matches!(inp, Input::MergedWaveInfo)))
            }
            Reg::V(_) => io
                .inputs
                .iter()
                .chain(ctx.x.io.inputs.iter())
                .any(|&(iv, inp)| iv == rval && matches!(inp, Input::MeshGroup | Input::GroupId(_))),
            _ => false,
        }
    };
    let mask_wg = |v: Value, wg: &HashSet<Value>| -> bool {
        st.masks.get(&v).is_some_and(|&b| {
            st.bools.support(b).into_iter().all(|a| match a {
                Atom::Uniform(u) => live_in_wg(Reg::Scc, u, wg) || live_in_wg(Reg::S(0), u, wg),
                _ => false,
            })
        })
    };
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let in_all = all.get(b).copied().unwrap_or(false);
        let whole = block
            .preds
            .iter()
            .all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if whole && phi.reg != Reg::S(EXEC) && phi.args.iter().all(|a| wg.contains(a)) {
                wg.insert(phi.value);
            }
        }
        if !in_all {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if st.guards[b][i].is_some() {
                continue;
            }
            let exec_ok = inst
                .read(Reg::S(EXEC))
                .is_none_or(|ev| wg.contains(&ev) || mask_wg(ev, &wg));
            if let Fields::Smem { .. } = &inst.fields {
                let ok = exec_ok
                    && inst
                        .reads
                        .iter()
                        .filter(|&&(r, _)| r != Reg::S(EXEC))
                        .all(|&(r, rv)| live_in_wg(r, rv, &wg));
                if ok {
                    wg.extend(inst.writes.iter().map(|w| w.1));
                }
                continue;
            }
            if let Fields::Sop { src, .. } = &inst.fields {
                let reads_exec_explicit = src
                    .iter()
                    .any(|op| matches!(*op, Operand::Scalar { code: EXEC, .. }));
                let sop_ok = exec_ok
                    && !reads_exec_explicit
                    && inst
                        .reads
                        .iter()
                        .filter(|&&(r, _)| r != Reg::S(EXEC))
                        .all(|&(r, rv)| {
                            if is_mask(rv) {
                                wg.contains(&rv) || mask_wg(rv, &wg)
                            } else {
                                live_in_wg(r, rv, &wg)
                            }
                        });
                for &(_, w) in &inst.writes {
                    if let Some(lo) = st.highs.get(&w) {
                        if wg.contains(lo) {
                            wg.insert(w);
                        }
                    } else if st.masks.contains_key(&w) {
                        if mask_wg(w, &wg) || sop_ok {
                            wg.insert(w);
                        }
                    } else if sop_ok {
                        wg.insert(w);
                    }
                }
                continue;
            }
            if let Fields::Buffer {
                addr,
                soffset,
                offen,
                idxen,
                lds,
                tfe,
                cache,
                ..
            } = &inst.fields
            {
                let is_srv_load = exec_ok
                    && inst.name().starts_with("buffer_load_")
                    && !lds
                    && !tfe
                    && !cache.glc
                    && !ctx.writes_uavs
                    && ctx.descriptors.get(&((b, i), false)).is_some_and(|s| {
                        scalar_only_source(s)
                            && used_kind_for(ctx.x.native, ctx.scalar, s).map_or_else(
                                || {
                                    s.leaves().iter().all(|l| {
                                        matches!(l, Source::Loaded { load, .. }
                                            if ctx.scalar.get(load)
                                                .and_then(|a| ctx.x.native.layout.get(a.param))
                                                .is_some_and(|rp| matches!(
                                                    rp.root,
                                                    RootType::ResourceHeap | RootType::Constants
                                                )))
                                    })
                                },
                                |u| u.kind != ResourceType::Uav,
                            )
                    });
                let soff_ok = match *soffset {
                    Operand::Scalar { code, .. } if code != NULL => inst
                        .read(Reg::S(code))
                        .is_none_or(|x| live_in_wg(Reg::S(code), x, &wg)),
                    _ => true,
                };
                let addr_ok = match *addr {
                    Operand::Vector { reg: areg, .. } => {
                        (!*idxen
                            || inst
                                .read(Reg::V(areg))
                                .is_some_and(|x| live_in_wg(Reg::V(areg), x, &wg)))
                            && (!*offen
                                || inst
                                    .read(Reg::V(areg + u16::from(*idxen)))
                                    .is_some_and(|x| {
                                        live_in_wg(Reg::V(areg + u16::from(*idxen)), x, &wg)
                                    }))
                    }
                    _ => false,
                };
                if is_srv_load && soff_ok && addr_ok {
                    wg.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                }
                continue;
            }
            let name = inst.name();
            if let Fields::Valu(v) = &inst.fields {
                if name == "v_readfirstlane_b32" && v.dpp.is_none() && exec_ok {
                    let full_broadcast = threads <= 32 || (threads <= 64 && ms_exchange);
                    let src_wg = match v.src.first() {
                        Some(&Operand::Vector { reg, .. }) => inst
                            .read(Reg::V(reg))
                            .is_some_and(|rv| live_in_wg(Reg::V(reg), rv, &wg)),
                        Some(&Operand::Scalar { code, .. }) if code != NULL => inst
                            .read(Reg::S(code))
                            .is_some_and(|rv| live_in_wg(Reg::S(code), rv, &wg)),
                        Some(Operand::Const(_) | Operand::Literal(_)) => true,
                        _ => false,
                    };
                    if full_broadcast || src_wg {
                        wg.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                if v.dpp.is_none()
                    && v.sdwa.is_none()
                    && !name.starts_with("v_mbcnt")
                    && !name.starts_with("v_cmpx")
                    && !name.contains("lane")
                    && exec_ok
                {
                    let alike = v.src.iter().all(|op| match *op {
                        Operand::Vector { reg, .. } => {
                            let read: Vec<(Reg, Value)> = inst
                                .reads
                                .iter()
                                .filter(|r| matches!(r.0, Reg::V(x) if x >= reg))
                                .copied()
                                .collect();
                            !read.is_empty() && read.iter().all(|&(r, x)| live_in_wg(r, x, &wg))
                        }
                        Operand::Scalar { code, .. } if code != NULL => inst
                            .read(Reg::S(code))
                            .is_none_or(|x| {
                                if is_mask(x) {
                                    wg.contains(&x) || mask_wg(x, &wg)
                                } else {
                                    live_in_wg(Reg::S(code), x, &wg)
                                }
                            }),
                        _ => true,
                    });
                    if alike {
                        wg.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    }
                }
            }
        }
    }
    wg
}

pub(super) fn single_use_mesh_exchange(
    blocks: &[crate::ir::Block],
    order: &[usize],
    index: &[usize],
) -> bool {
    order.iter().all(|&b| {
        let block = &blocks[b];
        !matches!(block.exit, Exit::Indirect)
            && block
                .exit
                .successors()
                .into_iter()
                .all(|to| index[to] > index[b])
            && block
                .insts
                .iter()
                .all(|inst| !inst.name().starts_with("ds_"))
    })
}

fn idom_dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        let next = idom.get(b).copied().unwrap_or(usize::MAX);
        if next == b || next == usize::MAX {
            return false;
        }
        b = next;
    }
}

fn find_scalar_def(block: &crate::ir::Block, val: Value) -> Option<&Inst> {
    block.insts.iter().find(|inst| {
        matches!(inst.fields, Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. }
            if inst.write(Reg::S(code)) == Some(val))
    })
}

fn find_valu_def(block: &crate::ir::Block, val: Value) -> Option<&Inst> {
    block.insts.iter().find(|inst| {
        matches!(inst.fields, Fields::Valu(ref v)
            if matches!(v.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(val)))
    })
}

fn op_const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(k) => crate::resource::inline(k),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn can_eval_alloc_scalar(
    p: &Program,
    idom: &[usize],
    dom_b: usize,
    alloc_b: usize,
    def_block: &HashMap<Value, usize>,
    wg_uniform: &HashSet<Value>,
    val: Value,
    seen: &mut HashSet<Value>,
) -> bool {
    if !seen.insert(val) {
        return true;
    }
    let Some(&def_b) = def_block.get(&val) else {
        return false;
    };
    if def_b != alloc_b {
        return idom_dominates(idom, def_b, dom_b) && wg_uniform.contains(&val);
    }
    let Some(inst) = find_scalar_def(&p.blocks[alloc_b], val) else {
        return false;
    };
    let Fields::Sop { dst, src, .. } = &inst.fields else {
        return false;
    };
    let supported = matches!(
        inst.name(),
        "s_mov_b32"
            | "s_or_b32"
            | "s_and_b32"
            | "s_lshl_b32"
            | "s_lshr_b32"
            | "s_add_i32"
            | "s_movk_i32"
            | "s_addk_i32"
    );
    if !supported {
        return false;
    }
    let mut deps = Vec::new();
    if inst.name() == "s_addk_i32"
        && let Some(Operand::Scalar { code, .. }) = dst
        && *code != NULL
    {
        let Some(v) = inst.read(Reg::S(*code)) else {
            return false;
        };
        deps.push(v);
    }
    for op in src {
        match *op {
            Operand::Scalar { code: NULL, .. } | Operand::Const(_) | Operand::Literal(_) => {}
            Operand::Scalar { code, .. } => {
                let Some(v) = inst.read(Reg::S(code)) else {
                    return false;
                };
                deps.push(v);
            }
            _ => return false,
        }
    }
    deps.into_iter().all(|d| {
        can_eval_alloc_scalar(p, idom, dom_b, alloc_b, def_block, wg_uniform, d, seen)
    })
}

fn eval_bdd(bools: &Bools, mut b: Bool, val: &impl Fn(Atom) -> Option<bool>) -> Option<bool> {
    loop {
        match b {
            Bool::FALSE => return Some(false),
            Bool::TRUE => return Some(true),
            _ => {
                let (atom, lo, hi) = bools.node(b)?;
                b = if val(atom)? { hi } else { lo };
            }
        }
    }
}

fn trace_prim_shift12(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    alloc_b: usize,
    dom_b: usize,
    val: Value,
    depth: usize,
) -> Option<Value> {
    if depth == 0 {
        return None;
    }
    let b = *def_block.get(&val)?;
    if b != alloc_b && b != dom_b {
        return None;
    }
    let inst = find_scalar_def(&p.blocks[b], val)?;
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    let read_src = |k: usize| -> Option<Value> {
        match src.get(k)? {
            Operand::Scalar { code, .. } if *code != NULL => inst.read(Reg::S(*code)),
            _ => None,
        }
    };
    match inst.name() {
        "s_mov_b32" => {
            read_src(0).and_then(|v| trace_prim_shift12(p, def_block, alloc_b, dom_b, v, depth - 1))
        }
        "s_or_b32" => read_src(0)
            .and_then(|v| trace_prim_shift12(p, def_block, alloc_b, dom_b, v, depth - 1))
            .or_else(|| {
                read_src(1)
                    .and_then(|v| trace_prim_shift12(p, def_block, alloc_b, dom_b, v, depth - 1))
            }),
        "s_lshl_b32" => {
            if let (Some(v), Some(Operand::Const(c))) = (read_src(0), src.get(1))
                && crate::resource::inline(*c) == Some(12)
            {
                Some(v)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn trace_alloc_prim_counts(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    alloc_b: usize,
    dom_b: usize,
    m0_val: Value,
    empty_mask: Value,
) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(s_prim) = trace_prim_shift12(p, def_block, alloc_b, dom_b, m0_val, 6) else {
        return out;
    };
    out.push(s_prim);
    let Some(&sb) = def_block.get(&s_prim) else {
        return out;
    };
    let Some(rfl) = p.blocks[sb].insts.iter().find(|i| {
        i.name() == "v_readfirstlane_b32"
            && matches!(i.fields, Fields::Valu(ref v)
                if matches!(v.dst, Some(Operand::Scalar { code, .. }) if i.write(Reg::S(code)) == Some(s_prim)))
    }) else {
        return out;
    };
    let Fields::Valu(rfl_v) = &rfl.fields else {
        return out;
    };
    let Some(&Operand::Vector { reg, .. }) = rfl_v.src.first() else {
        return out;
    };
    let Some(v_prim) = rfl.read(Reg::V(reg)) else {
        return out;
    };
    let Some(&vb) = def_block.get(&v_prim) else {
        return out;
    };
    let Some(cnd) = p.blocks[vb].insts.iter().find(|i| {
        i.name() == "v_cndmask_b32"
            && matches!(i.fields, Fields::Valu(ref v)
                if matches!(v.dst, Some(Operand::Vector { reg, .. }) if i.write(Reg::V(reg)) == Some(v_prim)))
    }) else {
        return out;
    };
    let Fields::Valu(cnd_v) = &cnd.fields else {
        return out;
    };
    if let Some(&Operand::Scalar { code, .. }) = cnd_v.src.get(2)
        && cnd.read(Reg::S(code)) == Some(empty_mask)
        && let Some(&Operand::Scalar { code: p_code, .. }) = cnd_v.src.first()
        && let Some(real_p) = cnd.read(Reg::S(p_code))
    {
        out.push(real_p);
    }
    out
}

fn is_wave_id_val(p: &Program, def_block: &HashMap<Value, usize>, val: Value) -> bool {
    let Some(&b) = def_block.get(&val) else {
        return false;
    };
    let Some(inst) = find_scalar_def(&p.blocks[b], val) else {
        return false;
    };
    let Fields::Sop { src, .. } = &inst.fields else {
        return false;
    };
    inst.name() == "s_bfe_u32"
        && matches!(src.first(), Some(&Operand::Scalar { code, .. })
            if inst.read(Reg::S(code)).is_some_and(|v| p.inputs.iter().any(|&(r, pv)| r == Reg::S(3) && pv == v)))
        && src.get(1).and_then(op_const_u32) == Some(0x0004_0018)
}

fn is_mesh_thread_val(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    threads: u32,
    val: Value,
) -> bool {
    if p.inputs.iter().any(|&(r, v)| r == Reg::V(0) && v == val) {
        return true;
    }
    let Some(&b) = def_block.get(&val) else {
        return false;
    };
    let Some(inst) = find_valu_def(&p.blocks[b], val) else {
        return false;
    };
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    match inst.name() {
        "v_mov_b32" => matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
            if inst.read(Reg::V(reg)).is_some_and(|pv| is_mesh_thread_val(p, def_block, threads, pv))),
        "v_lshl_add_u32" => {
            matches!(v.src.first(), Some(&Operand::Scalar { code, .. })
                if inst.read(Reg::S(code)).is_some_and(|w| is_wave_id_val(p, def_block, w)))
                && v.src.get(1).and_then(op_const_u32) == Some(6)
                && matches!(v.src.get(2), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|l| super::lower_opt::is_lane_in_wave64(p, def_block, l)))
        }
        "v_mbcnt_hi_u32_b32" if threads <= 64 => {
            super::lower_opt::is_lane_in_wave64(p, def_block, val)
        }
        _ => false,
    }
}

fn is_prim_lt_count_cmp(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    threads: u32,
    cmp_val: Value,
    prim_counts: &[Value],
) -> bool {
    let op_is_count = |i: &Inst, op: &Operand| match *op {
        Operand::Scalar { code, .. } if code != NULL => i
            .read(Reg::S(code))
            .is_some_and(|v| prim_counts.contains(&v)),
        _ => false,
    };
    let op_is_thread = |i: &Inst, op: &Operand| match *op {
        Operand::Vector { reg, .. } => i
            .read(Reg::V(reg))
            .is_some_and(|v| is_mesh_thread_val(p, def_block, threads, v)),
        _ => false,
    };
    p.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            let writes_cmp = i.writes.iter().any(|&(_, w)| w == cmp_val);
            if !writes_cmp {
                return false;
            }
            let Fields::Valu(v) = &i.fields else {
                return false;
            };
            match (i.name(), v.src.first(), v.src.get(1)) {
                ("v_cmp_gt_u32", Some(a), Some(b)) => op_is_count(i, a) && op_is_thread(i, b),
                ("v_cmp_lt_u32", Some(a), Some(b)) => op_is_thread(i, a) && op_is_count(i, b),
                _ => false,
            }
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn mesh_prim_covered(
    p: &Program,
    st: &Structured,
    io: &Io,
    mesh: Option<crate::emit::shader::Mesh>,
    threads: u32,
    empty_b: usize,
    empty_bool: Bool,
    empty_mask: Value,
    alloc_b: usize,
    dom_b: usize,
    def_block: &HashMap<Value, usize>,
    m0_val: Value,
) -> bool {
    let Some(mesh) = mesh else {
        return false;
    };
    if mesh.max_primitives > threads {
        return false;
    }
    let prim_counts = trace_alloc_prim_counts(p, def_block, alloc_b, dom_b, m0_val, empty_mask);
    if prim_counts.is_empty() {
        return false;
    }
    let prim_exps: Vec<&crate::io::Export> = io
        .exports
        .iter()
        .filter(|e| e.site.0 != empty_b && e.target == Target::Primitive)
        .collect();
    let [exp] = prim_exps[..] else {
        return false;
    };
    let reach = st.reach[exp.site.0];
    let guard = st.guards[exp.site.0][exp.site.1];
    let empty_atoms = st.bools.support(empty_bool);
    if empty_atoms.len() > 3 {
        return false;
    }
    let mut cmp_atom: Option<Atom> = None;
    for atom in st
        .bools
        .support(reach)
        .into_iter()
        .chain(guard.into_iter().flat_map(|g| st.bools.support(g)))
    {
        if empty_atoms.contains(&atom) {
            continue;
        }
        match atom {
            Atom::Lane(v)
                if cmp_atom.is_none_or(|c| c == atom)
                    && is_prim_lt_count_cmp(p, def_block, threads, v, &prim_counts) =>
            {
                cmp_atom = Some(atom);
            }
            _ => return false,
        }
    }
    let mut any_non_empty = false;
    for mask in 0..(1usize << empty_atoms.len()) {
        let lookup = |a: Atom| -> Option<bool> {
            if let Some(pos) = empty_atoms.iter().position(|&ea| ea == a) {
                return Some((mask >> pos) & 1 != 0);
            }
            if cmp_atom == Some(a) {
                return Some(true);
            }
            None
        };
        if eval_bdd(&st.bools, empty_bool, &lookup) != Some(false) {
            continue;
        }
        any_non_empty = true;
        if eval_bdd(&st.bools, reach, &lookup) != Some(true) {
            return false;
        }
        if let Some(g) = guard
            && eval_bdd(&st.bools, g, &lookup) != Some(true)
        {
            return false;
        }
    }
    any_non_empty
}

#[allow(clippy::too_many_arguments)]
pub(super) fn find_mesh_alloc(
    p: &Program,
    st: &Structured,
    io: &Io,
    mesh: Option<crate::emit::shader::Mesh>,
    threads: u32,
    idom: &[usize],
    all: &[bool],
    def_block: &HashMap<Value, usize>,
    wg_uniform: &HashSet<Value>,
    alloc: &[usize],
) -> Option<MeshAlloc> {
    let [alloc_b] = alloc[..] else {
        return None;
    };
    let dom_b = idom[alloc_b];
    if dom_b >= p.blocks.len() || dom_b == alloc_b || !*all.get(dom_b)? {
        return None;
    }
    let send = p.blocks[alloc_b].insts.iter().find(|i| {
        i.name() == "s_sendmsg"
            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
    })?;
    let m0_val = send.read(Reg::S(M0))?;
    let empty_mask = p.blocks[alloc_b].insts.iter().find_map(|i| {
        if i.name() != "s_andn2_b64" || i.write(Reg::S(VCC)).is_none() {
            return None;
        }
        let Fields::Sop { src, .. } = &i.fields else {
            return None;
        };
        match (src.first(), src.get(1)) {
            (Some(Operand::Scalar { code: c0, .. }), Some(Operand::Scalar { code: c1, .. }))
                if *c0 == EXEC && *c1 != NULL =>
            {
                i.read(Reg::S(*c1))
            }
            _ => None,
        }
    })?;
    let empty_bool = *st.masks.get(&empty_mask)?;
    let empty_atoms = st.bools.support(empty_bool);
    if empty_atoms.len() > 3
        || !empty_atoms.into_iter().all(|a| match a {
            Atom::Uniform(u) => !def_block.contains_key(&u) || wg_uniform.contains(&u),
            _ => false,
        })
    {
        return None;
    }
    if p.blocks[alloc_b].insts.last().map(Inst::name) != Some("s_cbranch_vccnz") {
        return None;
    }
    let LaneExit::Branch {
        taken: normal_join,
        not_taken: empty_b,
        ..
    } = st.exits[alloc_b]
    else {
        return None;
    };
    if empty_b == alloc_b || empty_b >= p.blocks.len() || p.blocks[empty_b].preds != [alloc_b] {
        return None;
    }
    match st.exits[dom_b] {
        LaneExit::Branch {
            taken, not_taken, ..
        } if (taken == alloc_b && not_taken == normal_join)
            || (taken == normal_join && not_taken == alloc_b) => {}
        _ => return None,
    }
    match st.exits[empty_b] {
        LaneExit::Jump(t) if t == normal_join => {}
        LaneExit::End => {}
        _ => return None,
    }
    let empty_safe = p.blocks[empty_b].insts.iter().all(|i| {
        matches!(
            i.fields,
            Fields::Exp { .. } | Fields::Sopp { .. } | Fields::Sop { .. } | Fields::Valu { .. }
        ) && !matches!(i.name(), "s_sendmsg" | "s_swappc_b64")
    });
    if !empty_safe {
        return None;
    }
    // Reject only if `dom_b` is actually INSIDE a natural loop (not merely
    // dominated by an earlier loop's header that exits before `dom_b`).
    let mut cfg_preds: Vec<Vec<usize>> = vec![Vec::new(); p.blocks.len()];
    for (b, exit) in st.exits.iter().enumerate() {
        match *exit {
            LaneExit::Jump(t) => cfg_preds[t].push(b),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                cfg_preds[taken].push(b);
                if not_taken != taken {
                    cfg_preds[not_taken].push(b);
                }
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    for (b, exit) in st.exits.iter().enumerate() {
        let targets: [Option<usize>; 2] = match *exit {
            LaneExit::Jump(t) => [Some(t), None],
            LaneExit::Branch {
                taken, not_taken, ..
            } => [Some(taken), Some(not_taken)],
            LaneExit::End => [None, None],
            LaneExit::Indirect => return None,
        };
        for t in targets.into_iter().flatten() {
            if idom_dominates(idom, t, b) && idom_dominates(idom, t, dom_b) {
                if dom_b == t || dom_b == b {
                    return None;
                }
                let mut in_loop = vec![false; p.blocks.len()];
                in_loop[t] = true;
                in_loop[b] = true;
                let mut work = vec![b];
                while let Some(u) = work.pop() {
                    for &pred in &cfg_preds[u] {
                        if !in_loop[pred] {
                            in_loop[pred] = true;
                            if pred == dom_b {
                                return None;
                            }
                            work.push(pred);
                        }
                    }
                }
            }
        }
    }
    for (b, exit) in st.exits.iter().enumerate() {
        if matches!(exit, LaneExit::End) && b != empty_b && !idom_dominates(idom, dom_b, b) {
            return None;
        }
    }
    for exp in &io.exports {
        if exp.site.0 != empty_b && !idom_dominates(idom, dom_b, exp.site.0) {
            return None;
        }
    }
    let mut seen = HashSet::new();
    if !can_eval_alloc_scalar(
        p, idom, dom_b, alloc_b, def_block, wg_uniform, m0_val, &mut seen,
    ) {
        return None;
    }
    let prim_covered = mesh_prim_covered(
        p, st, io, mesh, threads, empty_b, empty_bool, empty_mask, alloc_b, dom_b, def_block,
        m0_val,
    );
    Some(MeshAlloc {
        dom_b,
        alloc_b,
        empty_b,
        m0_val,
        empty_mask,
        prim_covered,
    })
}

impl<'a> Lower<'a> {
    pub(super) fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        self.exchange_many(at, &[mine])[0]
    }

    /// Exchanges `mine` values between the two 32-lane halves of a console Wave64 wave:
    /// acyclic compute exchanges allocate fresh per-site LDS pairs (`fresh_pairs_for`) and
    /// sync ONCE after the stores; mesh shaders keep `publish_halves_slice`; cyclic or
    /// reserve-exhausted compute exchanges fall back to the shared pair with two barriers
    /// (provenance: ProjectLeonida/mandy `395f4bf1e0`, NotRexed, GPL-3.0-or-later).
    pub(super) fn exchange_many(&mut self, at: usize, mine: &[V]) -> Vec<(V, V)> {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return mine.iter().map(|&m| (m, z)).collect();
        };
        if small {
            let z = self.s.m.i32(0);
            return mine.iter().map(|&m| (m, z)).collect();
        }
        if self.local {
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            return mine
                .iter()
                .map(|&m| (self.s.m.select(at, upper, z, m), self.s.m.select(at, upper, m, z)))
                .collect();
        }
        if self.s.mesh.is_some() {
            return self.publish_halves_slice(at, slot, mine);
        }
        if let Some(pairs) = self.fresh_pairs_for(at, mine.len() as u32) {
            let cl = self.console_lane();
            let five = self.s.m.i32(5);
            let half = self.s.m.bin(at, Bin::LShr, cl, five);
            let lds = self.s.lds();
            for (&m, &pair) in mine.iter().zip(&pairs) {
                let index = self.s.m.bin(at, Bin::Add, pair, half);
                let ptr = self.s.m.element(at, lds, index);
                self.s.m.store(at, ptr, m);
            }
            self.group_sync(at);
            let one = self.s.m.i32(1);
            return pairs
                .iter()
                .map(|&pair| {
                    let k1 = self.s.m.bin(at, Bin::Add, pair, one);
                    let p0 = self.s.m.element(at, lds, pair);
                    let p1 = self.s.m.element(at, lds, k1);
                    (self.s.m.load(at, p0), self.s.m.load(at, p1))
                })
                .collect();
        }
        mine.iter()
            .map(|&m| self.publish_halves(at, slot, [m])[0])
            .collect()
    }

    /// Allocates `n` fresh per-site exchange pairs for acyclic compute block `at`, so
    /// the halves only need a single barrier after the stores (no trailing barrier).
    pub(super) fn fresh_pairs_for(&mut self, at: usize, n: u32) -> Option<Vec<V>> {
        let (reserve, taken, waves) = self.fresh_pairs;
        if n == 0 || taken + n > reserve {
            return None;
        }
        let ir = if at == self.cur {
            self.cur_ir
        } else {
            self.tail.iter().position(|t| *t == Some(at))?
        };
        if self.cyclic.get(ir).copied().unwrap_or(true) {
            return None;
        }
        let slot = self.exchange.as_ref()?.0;
        let pair = self.exchange_pair(slot);
        self.fresh_pairs.1 += n;
        Some(
            (0..n)
                .map(|k| {
                    let off = self.s.m.i32(2 * waves * (taken + k + 1));
                    self.s.m.bin(at, Bin::Add, pair, off)
                })
                .collect(),
        )
    }

    pub(super) fn publish_halves<const N: usize>(
        &mut self,
        at: usize,
        slot: u32,
        mine: [V; N],
    ) -> [(V, V); N] {
        self.publish_halves_slice(at, slot, &mine)
            .try_into()
            .expect("exact batch length")
    }

    pub(super) fn publish_halves_slice(&mut self, at: usize, slot: u32, mine: &[V]) -> Vec<(V, V)> {
        let (pair, reused) = self.exchange_site(slot);
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let lds = self.s.lds();
        let pairs: Vec<V> = (0..mine.len())
            .map(|i| {
                if i == 0 {
                    pair
                } else {
                    let offset = self.s.m.i32(2 * i as u32);
                    self.s.m.bin(at, Bin::Add, pair, offset)
                }
            })
            .collect();
        for (&pair, &value) in pairs.iter().zip(mine) {
            let index = self.s.m.bin(at, Bin::Add, pair, half);
            let ptr = self.s.m.element(at, lds, index);
            self.s.m.store(at, ptr, value);
        }
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let values: Vec<(V, V)> = pairs
            .into_iter()
            .map(|pair| {
                let k1 = self.s.m.bin(at, Bin::Add, pair, one);
                let p0 = self.s.m.element(at, lds, pair);
                let p1 = self.s.m.element(at, lds, k1);
                (self.s.m.load(at, p0), self.s.m.load(at, p1))
            })
            .collect();
        if reused {
            self.group_sync(at);
        }
        values
    }

    pub(super) fn exchange_site(&mut self, slot: u32) -> (V, bool) {
        let pair = self.exchange_pair(slot);
        match self.mesh_exchange_slots.next() {
            Some(site) => {
                let offset = self.s.m.i32(site * self.mesh_exchange_stride);
                (self.s.m.bin(self.s.entry, Bin::Add, pair, offset), false)
            }
            None => (pair, true),
        }
    }

    pub(super) fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let words = self.mesh_exchange_words.max(2);
        let offset = if words.is_power_of_two() {
            let shift = self.s.m.i32(words.trailing_zeros());
            self.s.m.bin(e, Bin::Shl, wave, shift)
        } else {
            let w = self.s.m.i32(words);
            self.s.m.bin(e, Bin::Mul, wave, w)
        };
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, offset);
        self.pair = Some(v);
        v
    }

    fn readfirstlane_exchange_src(&self, b: usize, i: usize) -> Option<Operand> {
        let inst = &self.x.p.blocks[b].insts[i];
        if inst.name() != "v_readfirstlane_b32"
            || inst
                .writes
                .first()
                .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1))
        {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if v.dpp.is_some() {
            return None;
        }
        if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
            if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x)))
        {
            return None;
        }
        let alike = match v.src.first() {
            Some(&Operand::Vector { reg, .. }) => inst
                .read(Reg::V(reg))
                .is_some_and(|x| self.uniform.contains(&x)),
            _ => true,
        };
        if alike || !self.exchange.as_ref().is_some_and(|e| !e.1) || self.local {
            return None;
        }
        v.src.first().copied()
    }

    pub(super) fn try_coalesce_readfirstlane(
        &mut self,
        b: usize,
        i: usize,
    ) -> Result<Option<usize>, Stop> {
        if !crate::emit::opt_mesh_exchange_on()
            || self.s.mesh.is_none()
            || !self.s.threads.is_some_and(|t| t[0].is_multiple_of(64))
            || self.readfirstlane_exchange_src(b, i).is_none()
            || !self.all_lanes(b)
        {
            return Ok(None);
        }
        let insts = &self.x.p.blocks[b].insts;
        let g = &self.x.st.guards[b][i];
        let mut count = 1usize;
        let mut written = HashSet::new();
        for &(_, w) in &insts[i].writes {
            written.insert(w);
        }
        while i + count < insts.len() && count < MESH_EXCHANGE_COALESCE_MAX {
            if &self.x.st.guards[b][i + count] != g
                || self.readfirstlane_exchange_src(b, i + count).is_none()
                || insts[i + count].reads.iter().any(|r| written.contains(&r.1))
            {
                break;
            }
            for &(_, w) in &insts[i + count].writes {
                written.insert(w);
            }
            count += 1;
        }
        if count < 2 {
            return Ok(None);
        }
        let slot = self.exchange.as_ref().expect("exchanging halves").0;
        let offset = insts[i].machine.offset;
        let guard = self.guard(b, i).map_err(|w| unsupported(offset, w))?;
        let mut mines = Vec::with_capacity(count);
        let mut first_any = None;
        for k in 0..count {
            let inst = &insts[i + k];
            let op = self.readfirstlane_exchange_src(b, i + k).expect("checked");
            let a = self
                .operand(inst, &op)
                .map_err(|w| unsupported(inst.machine.offset, w))?;
            let (mine, any) = self.first_lane(a, guard);
            if first_any.is_none() {
                first_any = Some(any);
            }
            mines.push(mine);
        }
        let need_flag =
            guard.is_some() || crate::emit::shader_opt() & crate::emit::bitcode::opt::FIRST == 0;
        let c = self.cur;
        let results: Vec<V> = if need_flag {
            let has = self
                .s
                .m
                .cast(c, Cast::ZExt, first_any.expect("non-empty"), self.s.t.i32);
            let mut payload = Vec::with_capacity(1 + count);
            payload.push(has);
            payload.extend_from_slice(&mines);
            let pairs = self.publish_halves_slice(c, slot, &payload);
            let (lo_has, hi_has) = pairs[0];
            let z = self.s.m.i32(0);
            let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
            let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
            pairs[1..]
                .iter()
                .map(|&(lo, hi)| {
                    let hi = self.s.m.select(c, in_hi, hi, lo);
                    self.s.m.select(c, in_lo, lo, hi)
                })
                .collect()
        } else {
            self.publish_halves_slice(c, slot, &mines)
                .into_iter()
                .map(|(lo, _)| lo)
                .collect()
        };
        for (k, r) in results.into_iter().enumerate() {
            let inst = &insts[i + k];
            self.write_i(inst, r, guard)
                .map_err(|w| unsupported(inst.machine.offset, w))?;
        }
        Ok(Some(count))
    }

    fn eval_alloc_scalar(
        &mut self,
        alloc_b: usize,
        val: Value,
        cache: &mut HashMap<Value, V>,
    ) -> Result<V, Why> {
        if let Some(&v) = cache.get(&val) {
            return Ok(v);
        }
        if self.def_block.get(&val).copied() != Some(alloc_b) {
            let v = self.i32_of(val)?;
            cache.insert(val, v);
            return Ok(v);
        }
        #[derive(Clone, Copy)]
        enum DepOp {
            Val(Value),
            Const(u32),
        }
        let (name, imm, op0, op1) = {
            let inst = find_scalar_def(&self.x.p.blocks[alloc_b], val)
                .ok_or("a missing allocation scalar definition")?;
            let Fields::Sop { dst, src, imm } = &inst.fields else {
                return Err("a non-scalar allocation instruction");
            };
            let resolve = |op: &Operand| -> Result<DepOp, Why> {
                match *op {
                    Operand::Scalar { code: NULL, .. } => Ok(DepOp::Const(0)),
                    Operand::Scalar { code, .. } => inst
                        .read(Reg::S(code))
                        .map(DepOp::Val)
                        .ok_or("an unread allocation operand"),
                    Operand::Const(k) => crate::resource::inline(k)
                        .map(DepOp::Const)
                        .ok_or("a special operand in allocation"),
                    Operand::Literal(x) => Ok(DepOp::Const(x)),
                    _ => Err("a vector or attribute operand in allocation"),
                }
            };
            let first = if inst.name() == "s_addk_i32" {
                resolve(dst.as_ref().ok_or("a missing operand")?)?
            } else {
                resolve(src.first().ok_or("a missing operand")?)?
            };
            let second = match src.get(1) {
                Some(op) => Some(resolve(op)?),
                None => None,
            };
            (inst.name(), *imm, first, second)
        };
        let a = match op0 {
            DepOp::Const(x) => self.s.m.i32(x),
            DepOp::Val(v) => self.eval_alloc_scalar(alloc_b, v, cache)?,
        };
        let b = match op1 {
            Some(DepOp::Const(x)) => Some(self.s.m.i32(x)),
            Some(DepOp::Val(v)) => Some(self.eval_alloc_scalar(alloc_b, v, cache)?),
            None => None,
        };
        let c = self.cur;
        let res = match name {
            "s_mov_b32" => a,
            "s_movk_i32" => self.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32),
            "s_addk_i32" => {
                let k = self.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
                self.s.m.bin(c, Bin::Add, a, k)
            }
            "s_or_b32" => self.s.m.bin(c, Bin::Or, a, b.ok_or("a missing operand")?),
            "s_and_b32" => self.s.m.bin(c, Bin::And, a, b.ok_or("a missing operand")?),
            "s_lshl_b32" => {
                let b = b.ok_or("a missing operand")?;
                let k31 = self.s.m.i32(31);
                let sh = self.s.m.bin(c, Bin::And, b, k31);
                self.s.m.bin(c, Bin::Shl, a, sh)
            }
            "s_lshr_b32" => {
                let b = b.ok_or("a missing operand")?;
                let k31 = self.s.m.i32(31);
                let sh = self.s.m.bin(c, Bin::And, b, k31);
                self.s.m.bin(c, Bin::LShr, a, sh)
            }
            "s_add_i32" => self.s.m.bin(c, Bin::Add, a, b.ok_or("a missing operand")?),
            _ => return Err("an unsupported allocation scalar op"),
        };
        cache.insert(val, res);
        Ok(res)
    }

    pub(super) fn emit_mesh_counts(&mut self) -> Result<(), Why> {
        let alloc = self.mesh_alloc.expect("checked");
        let mesh = self.s.mesh.expect("mesh");
        let threads = self.s.threads.expect("mesh")[0];
        let mut cache = HashMap::new();
        let m0 = self.eval_alloc_scalar(alloc.alloc_b, alloc.m0_val, &mut cache)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let void = self.s.t.void;
        let mask12 = self.s.m.i32(0xFFF);
        let shift12 = self.s.m.i32(12);
        let v_cnt = self.s.m.bin(c, Bin::And, m0, mask12);
        let p_hi = self.s.m.bin(c, Bin::LShr, m0, shift12);
        let p_cnt = self.s.m.bin(c, Bin::And, p_hi, mask12);
        let empty_bool = *self
            .x
            .st
            .masks
            .get(&alloc.empty_mask)
            .ok_or("a missing mesh empty mask")?;
        let empty = self.boolean(empty_bool, c)?;
        let z = self.s.m.i32(0);
        let v_raw = self.s.m.select(c, empty, z, v_cnt);
        let p_raw = self.s.m.select(c, empty, z, p_cnt);
        let max_v = self.s.m.i32(mesh.max_vertices);
        let max_p = self.s.m.i32(mesh.max_primitives);
        let v_out = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[v_raw, max_v]);
        let p_out = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[p_raw, max_p]);
        self.s.op(
            c,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[v_out, p_out],
        );
        if !alloc.prim_covered {
            let flat = self.mesh_thread();
            let passes = mesh.max_primitives.div_ceil(threads.max(1));
            for pass in 0..passes {
                let index = if pass == 0 {
                    flat
                } else {
                    let past = self.s.m.i32(pass * threads);
                    self.s.m.bin(self.cur, Bin::Add, flat, past)
                };
                let guard = Some(self.s.m.cmp(self.cur, pred::IULT, index, p_out));
                let at = self.begin_guarded(guard);
                self.s.op(
                    self.cur,
                    "emitIndices",
                    Attr::NoUnwind,
                    void,
                    169,
                    &[index, z, z, z],
                );
                self.end_guarded(at, &[]);
            }
        }
        Ok(())
    }
}
