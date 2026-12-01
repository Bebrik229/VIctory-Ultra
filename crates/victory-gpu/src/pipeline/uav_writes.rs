//! Static per-UAV write attribution for console shaders (`VICTORY_UAV_WRITE_MASK`).
//!
//! Analyzes a shader's [`victory_shader::NativeProgram`]s through the public
//! `victory_shader::{gfx10, ir, spill, structure, resource}` interfaces without
//! altering `victory-shader` or `TRANSLATOR_VERSION`, keeping `VSH2` cache blobs
//! valid while distinguishing read-only UAVs and bounded counter root UAVs from
//! unbounded buffer stores.

use std::collections::{BTreeMap, HashMap};

use victory_shader::gfx10::{Fields, NULL, Operand, decode};
use victory_shader::ir::Exit;
use victory_shader::native::{HwStage, NativeProgram, RootType};
use victory_shader::resource::{Role, Source};

/// Per-shader UAV buffer write attribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UavWritePlan {
    /// Conservative fallback: treat every bound buffer UAV as potentially
    /// written across its full visible span.
    All,
    /// Exact static attribution of buffer UAV stores and atomics.
    Known(KnownUavWrites),
}

/// Statically attributed root and descriptor-table buffer UAV writes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct KnownUavWrites {
    /// Root UAV slots (`RootType::Descriptor`) that may be written, mapped to
    /// an optional conservative exclusive byte upper bound `Some(max_end)` from
    /// the root view's base address (`None` when any write uses a dynamic
    /// index, VGPR offset, or non-constant scalar offset).
    pub(crate) root_uavs: HashMap<u8, Option<u32>>,
    /// Statically addressed descriptor-table UAVs `(table_slot, table_offset_dwords)`
    /// that may be written, mapped to an optional conservative exclusive byte
    /// upper bound `Some(max_end)` relative to that descriptor view's base
    /// address (`None` when any write uses `offen`, `idxen`, or a non-constant
    /// scalar offset).
    pub(crate) table_exact: BTreeMap<(u8, u32), Option<u32>>,
    /// Bitmask of descriptor-table root slots (`0..64`) that have at least one
    /// dynamically indexed buffer store or atomic.
    pub(crate) table_dynamic_slots: u64,
}

impl KnownUavWrites {
    #[inline]
    pub(crate) fn is_table_slot_dynamic(&self, slot: u8) -> bool {
        slot < 64 && (self.table_dynamic_slots & (1u64 << slot)) != 0
    }

    fn merge_root(&mut self, slot: u8, bound: Option<u32>) {
        self.root_uavs
            .entry(slot)
            .and_modify(|cur| {
                *cur = match (*cur, bound) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            })
            .or_insert(bound);
    }

    fn merge_table_exact(&mut self, slot: u8, dwords: u32, bound: Option<u32>) {
        self.table_exact
            .entry((slot, dwords))
            .and_modify(|cur| {
                *cur = match (*cur, bound) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            })
            .or_insert(bound);
    }

    fn merge_from(&mut self, other: Self) {
        for (slot, bound) in other.root_uavs {
            self.merge_root(slot, bound);
        }
        for ((slot, dwords), bound) in other.table_exact {
            self.merge_table_exact(slot, dwords, bound);
        }
        self.table_dynamic_slots |= other.table_dynamic_slots;
    }
}

impl UavWritePlan {
    /// Returns `(slot_writes, write_max)` for root UAV `slot` given baseline
    /// stage `writes` and whether `VICTORY_UAV_WRITE_MASK` filtering is active.
    #[inline]
    pub(crate) fn root_uav_plan(&self, writes: bool, mask_on: bool, slot: u8) -> (bool, Option<u32>) {
        if !writes || !mask_on {
            return (writes, None);
        }
        match self {
            UavWritePlan::All => (true, None),
            UavWritePlan::Known(k) => match k.root_uavs.get(&slot) {
                Some(&bound) => (true, bound),
                None => (false, None),
            },
        }
    }

    /// Whether descriptor-table entry `(slot, table_offset_dwords)` can be
    /// written by the shader.
    #[inline]
    pub(crate) fn is_table_uav_written(&self, slot: u8, table_offset_dwords: u32) -> bool {
        match self {
            UavWritePlan::All => true,
            UavWritePlan::Known(k) => {
                k.is_table_slot_dynamic(slot) || k.table_exact.contains_key(&(slot, table_offset_dwords))
            }
        }
    }

    /// Conservative exclusive byte upper bound `Some(max_end)` relative to the
    /// descriptor view's base address for statically written table entry
    /// `(slot, table_offset_dwords)`, or `None` when unbounded / dynamic / `All`.
    #[inline]
    pub(crate) fn table_uav_bound(&self, slot: u8, table_offset_dwords: u32) -> Option<u32> {
        match self {
            UavWritePlan::All => None,
            UavWritePlan::Known(k) => {
                if k.is_table_slot_dynamic(slot) {
                    None
                } else {
                    *k.table_exact.get(&(slot, table_offset_dwords)).unwrap_or(&None)
                }
            }
        }
    }

    /// Whether table `slot` has any dynamically indexed UAV store/atomic (or
    /// fallback `All`).
    #[inline]
    pub(crate) fn is_table_dynamic(&self, slot: u8) -> bool {
        match self {
            UavWritePlan::All => true,
            UavWritePlan::Known(k) => k.is_table_slot_dynamic(slot),
        }
    }

    /// Sorted `(table_offset_dwords, write_max)` statically written in table `slot`.
    pub(crate) fn exact_table_entries(&self, slot: u8) -> Vec<(u32, Option<u32>)> {
        match self {
            UavWritePlan::All => Vec::new(),
            UavWritePlan::Known(k) => k
                .table_exact
                .range((slot, 0)..=(slot, u32::MAX))
                .map(|(&(_, dwords), &bound)| (dwords, bound))
                .collect(),
        }
    }
}

/// Returns `(uses_heap_buffers, uses_heap_textures)` indicating whether any
/// program in `programs` actually accesses buffer or image descriptors from
/// `RootType::ResourceHeap` (`ResourceDescriptorHeap`), rather than merely
/// inheriting an unused `ResourceHeap` entry in a shared root signature.
/// Returns `(true, true)` conservatively when `programs` is empty or analysis falls back.
pub(crate) fn programs_resource_heap_usage(programs: &[NativeProgram]) -> (bool, bool) {
    if programs.is_empty() {
        return (true, true);
    }
    let mut bufs = false;
    let mut texs = false;
    for prog in programs {
        let (b, t) = program_resource_heap_usage(prog);
        bufs |= b;
        texs |= t;
        if bufs && texs {
            return (true, true);
        }
    }
    (bufs, texs)
}

#[cfg(test)]
pub(crate) fn programs_access_resource_heap(programs: &[NativeProgram]) -> bool {
    let (b, t) = programs_resource_heap_usage(programs);
    b || t
}

fn program_resource_heap_usage(native: &NativeProgram) -> (bool, bool) {
    if !native.layout.iter().any(|rp| rp.root == RootType::ResourceHeap) {
        return (false, false);
    }
    if !matches!(native.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms) {
        return (true, true);
    }
    let Ok(p) = victory_shader::spill::build(native) else {
        return (true, true);
    };
    if p.blocks.iter().any(|b| matches!(b.exit, Exit::Indirect)) {
        return (true, true);
    }
    let plain = victory_shader::resource::track(&p, &native.layout, native.stage, None);
    let res = plain.or_else(|_| {
        let st = victory_shader::structure::structure(&p);
        victory_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
    });
    let Ok(res) = res else {
        return (true, true);
    };
    let mut bufs = false;
    let mut texs = false;
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let leaves = d.source.leaves();
        let from_heap = leaves.is_empty()
            || leaves.into_iter().any(|leaf| match leaf {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => res
                    .scalar
                    .iter()
                    .find(|(s, _)| s == load)
                    .is_none_or(|(_, a)| {
                        native
                            .layout
                            .get(a.param)
                            .is_none_or(|rp| rp.root == RootType::ResourceHeap)
                    }),
                Source::Built { address, .. } => native
                    .layout
                    .get(address.param)
                    .is_none_or(|rp| rp.root == RootType::ResourceHeap),
                Source::Constant(_) => false,
                Source::Phi { .. }
                | Source::Select { .. }
                | Source::Lanes { .. }
                | Source::LanePhi { .. } => true,
            });
        if !from_heap {
            continue;
        }
        let is_image = p
            .blocks
            .get(d.site.0)
            .and_then(|blk| blk.insts.get(d.site.1))
            .is_some_and(|inst| matches!(inst.fields, Fields::Image { .. }));
        if is_image {
            texs = true;
        } else {
            bufs = true;
        }
        if bufs && texs {
            break;
        }
    }
    (bufs, texs)
}

/// Analyzes all native programs of a container when `stores == true`.
pub(crate) fn analyze_programs(programs: &[NativeProgram]) -> UavWritePlan {
    if programs.is_empty() {
        return UavWritePlan::All;
    }
    let mut combined = KnownUavWrites::default();
    for program in programs {
        if !super::stores(program) {
            continue;
        }
        match analyze_program(program) {
            UavWritePlan::All => return UavWritePlan::All,
            UavWritePlan::Known(k) => combined.merge_from(k),
        }
    }
    UavWritePlan::Known(combined)
}

/// Analyzes one `NativeProgram` for buffer UAV writes.
pub(crate) fn analyze_program(native: &NativeProgram) -> UavWritePlan {
    if !matches!(native.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms) {
        return UavWritePlan::All;
    }
    if victory_shader::spill::is_spilled(native) {
        return UavWritePlan::All;
    }
    let patched = native.patched_code();
    let Ok(decoded) = decode(&patched) else {
        return UavWritePlan::All;
    };
    if decoded.iter().any(|inst| {
        let Some(name) = inst.name() else {
            return true;
        };
        matches!(name, "s_setpc_b64" | "s_swappc_b64")
    }) {
        return UavWritePlan::All;
    }

    let Ok(p) = victory_shader::spill::build(native) else {
        return UavWritePlan::All;
    };
    let Ok(st) = victory_shader::structure::structure(&p) else {
        return UavWritePlan::All;
    };
    let Ok(res) = victory_shader::resource::track(&p, &native.layout, native.stage, Some(&st)) else {
        return UavWritePlan::All;
    };

    let mut known = KnownUavWrites::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if matches!(block.exit, Exit::Indirect) {
            return UavWritePlan::All;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(name) = inst.machine.name() else {
                return UavWritePlan::All;
            };
            if matches!(name, "s_setpc_b64" | "s_swappc_b64") {
                return UavWritePlan::All;
            }
            if matches!(inst.fields, Fields::Ds { gds: true, .. }) {
                return UavWritePlan::All;
            }
            let is_store_or_atomic =
                (name.contains("store") || name.contains("atomic")) && !name.contains("scratch");
            if !is_store_or_atomic {
                continue;
            }
            match &inst.fields {
                // Raw-address global/flat stores go through SLOT_MEMORY (`t.stores_by_address`),
                // and image stores/atomics target texture UAVs (`t.image_stores`).
                Fields::Flat { .. } | Fields::Image { .. } => continue,
                Fields::Buffer {
                    soffset,
                    offset,
                    offen,
                    idxen,
                    lds,
                    tfe,
                    ..
                } => {
                    if *lds || *tfe {
                        return UavWritePlan::All;
                    }
                    let site = (b, i);
                    let Some(desc) = res
                        .descriptors
                        .iter()
                        .find(|d| d.site == site && d.role == Role::Resource)
                    else {
                        return UavWritePlan::All;
                    };
                    let leaves = desc.source.leaves();
                    if leaves.is_empty() {
                        return UavWritePlan::All;
                    }
                    for leaf in leaves {
                        match leaf {
                            Source::Built { address, .. } => {
                                let Some(rp) = native.layout.get(address.param) else {
                                    return UavWritePlan::All;
                                };
                                if rp.root != RootType::Descriptor {
                                    return UavWritePlan::All;
                                }
                                let bound = static_root_uav_bound(
                                    address,
                                    soffset,
                                    *offset,
                                    *offen,
                                    *idxen,
                                    name,
                                );
                                known.merge_root(rp.slot, bound);
                            }
                            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                                let Some((_, a)) = res.scalar.iter().find(|(s, _)| s == load)
                                else {
                                    return UavWritePlan::All;
                                };
                                let Some(rp) = native.layout.get(a.param) else {
                                    return UavWritePlan::All;
                                };
                                match rp.root {
                                    RootType::Table => {
                                        if a.dynamic.is_none() {
                                            if !a.offset.is_multiple_of(4) {
                                                return UavWritePlan::All;
                                            }
                                            let dwords = (a.offset / 4)
                                                .checked_add(u32::from(*first));
                                            let Some(dwords) = dwords else {
                                                return UavWritePlan::All;
                                            };
                                            let bound = static_table_uav_bound(
                                                soffset,
                                                *offset,
                                                *offen,
                                                *idxen,
                                                name,
                                            );
                                            known.merge_table_exact(rp.slot, dwords, bound);
                                        } else {
                                            if rp.slot >= 64 {
                                                return UavWritePlan::All;
                                            }
                                            known.table_dynamic_slots |= 1u64 << rp.slot;
                                        }
                                    }
                                    // Heap-indexed UAV stores are tracked separately by `crate::picked`.
                                    RootType::ResourceHeap => {}
                                    _ => return UavWritePlan::All,
                                }
                            }
                            Source::Constant(_)
                            | Source::Phi { .. }
                            | Source::Select { .. }
                            | Source::Lanes { .. }
                            | Source::LanePhi { .. } => return UavWritePlan::All,
                        }
                    }
                }
                // Any non-Buffer, non-Flat, non-Image store or atomic (such as SMEM).
                _ => return UavWritePlan::All,
            }
        }
    }

    UavWritePlan::Known(known)
}

fn static_root_uav_bound(
    address: &victory_shader::resource::Address,
    soffset: &Operand,
    inst_offset: u16,
    offen: bool,
    idxen: bool,
    opcode_name: &str,
) -> Option<u32> {
    if address.dynamic.is_some() || address.offset >= 0x8000_0000 || idxen || offen {
        return None;
    }
    let soff_const = const_soffset(soffset)?;
    let width = store_width_bytes(opcode_name);
    address
        .offset
        .checked_add(soff_const)?
        .checked_add(u32::from(inst_offset))?
        .checked_add(width)
}

fn static_table_uav_bound(
    soffset: &Operand,
    inst_offset: u16,
    offen: bool,
    idxen: bool,
    opcode_name: &str,
) -> Option<u32> {
    if idxen || offen {
        return None;
    }
    let soff_const = const_soffset(soffset)?;
    let width = store_width_bytes(opcode_name);
    soff_const
        .checked_add(u32::from(inst_offset))?
        .checked_add(width)
}

fn const_soffset(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Scalar { code: NULL, .. } => Some(0),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Literal(v) if v < 0x8000_0000 => Some(v),
        _ => None,
    }
}

/// Conservative byte width written by a MUBUF/MTBUF store or atomic instruction.
fn store_width_bytes(name: &str) -> u32 {
    if name.contains("format") || name.contains("x4") || name.contains("xyzw") {
        16
    } else if name.contains("x3") || name.contains("xyz") {
        12
    } else if name.contains("x2")
        || name.contains("xy")
        || name.contains("b64")
        || name.contains("cmpswap")
    {
        8
    } else if name.contains("byte")
        || name.contains("short")
        || name.contains("d8")
        || name.contains("d16")
        || name.contains("b8")
        || name.contains("b16")
        || name.contains("u8")
        || name.contains("u16")
        || name.contains("i8")
        || name.contains("i16")
    {
        8
    } else if name == "buffer_store_dword" || name.starts_with("buffer_atomic_") {
        8
    } else {
        16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::native::{ComputeIo, RootParam, StageIo};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn code_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn sop1_mov(dst: u8, src: u8) -> u32 {
        0xBE80_0300 | (u32::from(dst) << 16) | u32::from(src)
    }

    fn sop2_lshl(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8F00_0000 | (u32::from(dst) << 16) | (u32::from(src1) << 8) | u32::from(src0)
    }

    fn smem_load_dwordx4(sdata: u8, sbase: u8, soffset: u8, byte_offset: u32) -> [u32; 2] {
        [
            0xF408_0000 | (u32::from(sdata) << 6) | (u32::from(sbase >> 1) & 0x3F),
            ((u32::from(soffset) & 0x7F) << 25) | (byte_offset & 0x1F_FFFF),
        ]
    }

    fn mubuf(
        op: u16,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: u8,
        inst_offset: u16,
        offen: bool,
        idxen: bool,
    ) -> [u32; 2] {
        let w0 = 0xE000_0000
            | (u32::from(op & 0x80) << 18)
            | (u32::from(op & 0x7F) << 18)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(inst_offset & 0xFFF);
        let w1 = (u32::from(soffset) << 24)
            | ((u32::from(srsrc >> 2) & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn cs_program(user_sgprs: u8, layout: Vec<RootParam>, words: &[u32]) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout,
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: u32::from(user_sgprs) << 1,
                threads: [64, 1, 1],
            }),
            code: code_bytes(words),
        }
    }

    fn root_desc(slot: u8, user_data: u8) -> RootParam {
        RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: u32::from(slot),
            user_data,
            slot,
        }
    }

    fn root_table(slot: u8, user_data: u8) -> RootParam {
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot,
        }
    }

    fn root_consts(slot: u8, user_data: u8, sgprs: u32) -> RootParam {
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    #[test]
    fn readonly_root_uav_is_omitted_and_counter_root_uav_is_bounded() {
        // Root slot 0 in s[0:1] (read-only via buffer_load_dwordx4)
        // Root slot 1 in s[2:3] (counter via buffer_atomic_add at constant offset 0)
        let mut words = vec![
            // Build descriptor s[4:7] around s[0:1]
            sop1_mov(4, 0),
            sop1_mov(5, 1),
            sop1_mov(6, 193), // -1
            sop1_mov(7, 128), // 0
            // Build descriptor s[8:11] around s[2:3]
            sop1_mov(8, 2),
            sop1_mov(9, 3),
            sop1_mov(10, 193),
            sop1_mov(11, 128),
        ];
        // buffer_load_dwordx4 v[4:7], v0, s[4:7], 0 offen
        words.extend(mubuf(0x00e, 4, 0, 4, 128, 0, true, false));
        // buffer_atomic_add v1, off, s[8:11], 0 offset:0 (offen=false, idxen=false, soffset=inline 0)
        words.extend(mubuf(0x032, 1, 0, 8, 128, 0, false, false));
        words.push(S_ENDPGM);

        let prog = cs_program(4, vec![root_desc(0, 0), root_desc(1, 2)], &words);
        let plan = analyze_programs(&[prog]);
        let UavWritePlan::Known(k) = &plan else {
            panic!("expected Known plan, got {plan:?}");
        };
        assert!(!k.root_uavs.contains_key(&0), "read-only root UAV must be omitted");
        assert_eq!(k.root_uavs.get(&1), Some(&Some(8)));
        assert!(k.table_exact.is_empty());
        assert_eq!(k.table_dynamic_slots, 0);

        assert_eq!(plan.root_uav_plan(true, true, 0), (false, None));
        assert_eq!(plan.root_uav_plan(true, true, 1), (true, Some(8)));
        assert_eq!(plan.root_uav_plan(true, false, 0), (true, None));
    }

    #[test]
    fn offen_vgpr_root_uav_store_marks_slot_unbounded() {
        let mut words = vec![
            sop1_mov(4, 0),
            sop1_mov(5, 1),
            sop1_mov(6, 193),
            sop1_mov(7, 128),
        ];
        // buffer_store_dword v1, v0, s[4:7], 0 offen (VGPR byte offset -> unbounded None)
        words.extend(mubuf(0x01c, 1, 0, 4, 128, 16, true, false));
        words.push(S_ENDPGM);

        let prog = cs_program(2, vec![root_desc(3, 0)], &words);
        let plan = analyze_programs(&[prog]);
        let UavWritePlan::Known(k) = &plan else {
            panic!("expected Known plan, got {plan:?}");
        };
        assert_eq!(k.root_uavs.get(&3), Some(&None));
        assert_eq!(plan.root_uav_plan(true, true, 3), (true, None));
    }

    #[test]
    fn static_table_uav_read_and_store_marks_only_written_offset() {
        // Table at root slot 2 in s0:
        // - Descriptor at byte offset 0 loaded into s[4:7], only read via buffer_load_dwordx4
        // - Descriptor at byte offset 16 loaded into s[8:11], written via buffer_store_dword
        let mut words = vec![
            sop1_mov(2, 0),
            sop1_mov(3, 128), // high half = 0
        ];
        words.extend(smem_load_dwordx4(4, 2, NULL, 0));
        words.extend(smem_load_dwordx4(8, 2, NULL, 16));
        words.extend(mubuf(0x00e, 4, 0, 4, 128, 0, true, false));
        words.extend(mubuf(0x01c, 1, 0, 8, 128, 0, true, false));
        words.push(S_ENDPGM);

        let prog = cs_program(1, vec![root_table(2, 0)], &words);
        let plan = analyze_programs(&[prog]);
        let UavWritePlan::Known(k) = &plan else {
            panic!("expected Known plan, got {plan:?}");
        };
        assert!(k.root_uavs.is_empty());
        assert_eq!(k.table_dynamic_slots, 0);
        assert_eq!(k.table_exact, BTreeMap::from([((2, 4), None)]));
        assert!(!plan.is_table_uav_written(2, 0));
        assert!(plan.is_table_uav_written(2, 4));
        assert_eq!(plan.table_uav_bound(2, 4), None);
    }

    #[test]
    fn static_table_uav_constant_offset_is_bounded_and_merges_conservatively() {
        // Table at root slot 2 in s0:
        // - Descriptor at byte offset 0 (`dwords = 0`): constant-offset atomic at +0 (`8`) and store_dwordx4 at +16 (`32`) -> `Some(32)`
        // - Descriptor at byte offset 32 (`dwords = 8`): constant-offset store at +0 (`8`) AND VGPR-offset (`offen`) store -> `None`
        let mut words = vec![
            sop1_mov(2, 0),
            sop1_mov(3, 128),
        ];
        words.extend(smem_load_dwordx4(4, 2, NULL, 0));
        words.extend(smem_load_dwordx4(8, 2, NULL, 32));
        // buffer_atomic_add v1, off, s[4:7], 0 offset:0
        words.extend(mubuf(0x032, 1, 0, 4, 128, 0, false, false));
        // buffer_store_dwordx4 v[4:7], off, s[4:7], 0 offset:16 -> 16 + 16 = 32
        words.extend(mubuf(0x01e, 4, 0, 4, 128, 16, false, false));
        // buffer_store_dword v1, off, s[8:11], 0 offset:0 -> 8
        words.extend(mubuf(0x01c, 1, 0, 8, 128, 0, false, false));
        // buffer_store_dword v1, v0, s[8:11], 0 offen -> unbounded None
        words.extend(mubuf(0x01c, 1, 0, 8, 128, 0, true, false));
        words.push(S_ENDPGM);

        let prog = cs_program(1, vec![root_table(2, 0)], &words);
        let plan = analyze_programs(&[prog]);
        assert_eq!(plan.table_uav_bound(2, 0), Some(32));
        assert_eq!(plan.table_uav_bound(2, 8), None);
        assert_eq!(plan.exact_table_entries(2), vec![(0, Some(32)), (8, None)]);

        // Dynamic table slot forces `table_uav_bound` to `None` even if `table_exact` had a bound.
        let UavWritePlan::Known(mut k) = plan else {
            panic!("expected Known");
        };
        k.table_dynamic_slots |= 1u64 << 2;
        let dyn_plan = UavWritePlan::Known(k);
        assert_eq!(dyn_plan.table_uav_bound(2, 0), None);
        assert_eq!(UavWritePlan::All.table_uav_bound(2, 0), None);
    }

    #[test]
    fn dynamic_table_offset_store_sets_dynamic_bit_for_that_table_only() {
        // Root slot 1: static read-only table in s0
        // Root slot 4: dynamically indexed UAV table in s1
        // Root slot 5: root constant index in s2
        let mut words = vec![
            // s[4:5] = table slot 1 base
            sop1_mov(4, 0),
            sop1_mov(5, 128),
            // s[6:7] = table slot 4 base
            sop1_mov(6, 1),
            sop1_mov(7, 128),
            // s3 = s2 << 5 (dynamic byte offset from root constant s2)
            sop2_lshl(3, 2, 128 + 5),
        ];
        // Static load from table slot 1 at offset 0 -> read-only
        words.extend(smem_load_dwordx4(8, 4, NULL, 0));
        // Dynamic load from table slot 4 using soffset = s3 -> written
        words.extend(smem_load_dwordx4(12, 6, 3, 0));
        words.extend(mubuf(0x00e, 4, 0, 8, 128, 0, true, false));
        words.extend(mubuf(0x01c, 1, 0, 12, 128, 0, true, false));
        words.push(S_ENDPGM);

        let prog = cs_program(
            3,
            vec![root_table(1, 0), root_table(4, 1), root_consts(5, 2, 1)],
            &words,
        );
        let plan = analyze_programs(&[prog]);
        let UavWritePlan::Known(k) = &plan else {
            panic!("expected Known plan, got {plan:?}");
        };
        assert!(k.table_exact.is_empty());
        assert_eq!(k.table_dynamic_slots, 1u64 << 4);
        assert!(!plan.is_table_uav_written(1, 0));
        assert!(plan.is_table_uav_written(4, 0));
        assert!(plan.is_table_uav_written(4, 24));
    }

    #[test]
    fn spilled_indirect_jump_and_smem_store_fall_back_to_all() {
        // 1) Spilled user-data table (entries starting at user_data = 16 past user_sgprs = 2).
        let spilled_prog = cs_program(
            2,
            vec![RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 16,
                slot: 0,
            }],
            &[S_ENDPGM],
        );
        assert!(victory_shader::spill::is_spilled(&spilled_prog));
        assert_eq!(analyze_program(&spilled_prog), UavWritePlan::All);

        // 2) Indirect jump `s_setpc_b64 s[0:1]` (SOP1 op 0x20: 0xBE80_2000).
        let setpc_prog = cs_program(2, vec![root_desc(0, 0)], &[0xBE80_2000]);
        assert_eq!(analyze_programs(&[setpc_prog]), UavWritePlan::All);

        // 3) Scalar memory store `s_store_dword s2, s[0:1], 0x0` (SMEM op 0x10).
        let smem_store = [
            0xF440_0000 | (2 << 6),
            (u32::from(NULL) << 25),
            S_ENDPGM,
        ];
        let smem_prog = cs_program(3, vec![root_desc(0, 0)], &smem_store);
        assert_eq!(analyze_programs(&[smem_prog]), UavWritePlan::All);
    }

    #[test]
    fn unused_resource_heap_in_layout_is_distinguished_from_actual_bindless_load() {
        let heap_param = RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        };
        // 1) Declares `RootType::ResourceHeap` in layout, but only loads from `RootType::Table` at s0.
        let mut table_only = vec![sop1_mov(2, 0), sop1_mov(3, 128)];
        table_only.extend(smem_load_dwordx4(8, 2, NULL, 0));
        table_only.extend(mubuf(0x01c, 1, 0, 8, 128, 0, false, false));
        table_only.push(S_ENDPGM);
        let prog_unused = cs_program(5, vec![root_table(0, 0), heap_param.clone()], &table_only);
        assert!(!programs_access_resource_heap(&[prog_unused]));

        // 2) Actually loads descriptor from `RootType::ResourceHeap` at `user_data = 4` (`s4`).
        let mut bindless = vec![sop1_mov(6, 4), sop1_mov(7, 128)];
        bindless.extend(smem_load_dwordx4(8, 6, NULL, 64));
        bindless.extend(mubuf(0x01c, 1, 0, 8, 128, 0, false, false));
        bindless.push(S_ENDPGM);
        let prog_used = cs_program(5, vec![root_table(0, 0), heap_param], &bindless);
        assert!(programs_access_resource_heap(&[prog_used]));
    }
}
