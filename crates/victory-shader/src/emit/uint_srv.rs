//! Static SSA discovery of unsigned-integer SRV table places.
//!
//! On the console's GFX10 hardware, `image_load`, `image_load_mip`,
//! non-comparison `image_gather4*`, and `buffer_load_format_*` carry no
//! numeric return type in the instruction word: when the bound `T#`/`V#`
//! descriptor has `NUM_FORMAT_UINT` (or hardware stencil `G8_UINT`), the
//! texture unit delivers zero-extended 32-bit integers in destination VGPRs,
//! whereas `UNORM`/`SNORM`/`SRGB`/`FLOAT` descriptors deliver IEEE-754 `f32`
//! values.
//!
//! Lowering integer SRV loads through float DXIL handles (`0x409`,
//! `textureLoad.f32` / `bufferLoad.f32`) causes NVIDIA's compiler to flush
//! small integer bitmasks (`1..0x007f_ffff`, IEEE-754 subnormals) to `0.0f`.
//! That broke roof/sky occlusion and stencil masks in `CS_ClassifyWeatheringTiles`,
//! `CS_GenerateWeatheringIndirectArgs`, and `PS_TiledWeathering_*` (marking
//! indoor, character-skin, clothing, and foliage tiles soaking wet with
//! mirror bloom), as well as G-buffer material/light masks across `TL_PS_*`
//! and `VS_TiledLighting_*`.
//!
//! Modeled on [`super::halves`]: before lowering, inspect all SSA uses of
//! every non-UAV, non-`d16` typed SRV load. A fixed root-table place whose
//! every access in the program is such a load, with zero float/export/store
//! consumers and at least one unambiguous integer consumer, is lowered through
//! a 4-channel `uint` handle (`0x405`) with `.i32` load intrinsics.

use std::collections::{BTreeSet, HashSet};

use super::{Fields, Inst, Lower, Operand, Reg, ResourceType, Role, RootType, Source, Value};

/// IEEE-754 structural bitmasks used by compilers on `f32` values (`fabs`,
/// `fneg`, sign extraction, exponent/mantissa tests). Masking by these never
/// counts as evidence that a loaded register holds an integer.
fn is_float_bit_mask(m: u32) -> bool {
    matches!(
        m,
        0x7fff_ffff
            | 0x8000_0000
            | 0x7f80_0000
            | 0xff80_0000
            | 0x007f_ffff
            | 0xffff_0000
            | 0xffff_8000
    )
}

fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(x) => Some(x),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-i32::from(c - 192)) as u32),
        _ => None,
    }
}

fn op_uses_any(op: &Operand, regs: &[Reg]) -> bool {
    match *op {
        Operand::Vector { reg, dwords } => {
            (0..u16::from(dwords)).any(|k| regs.contains(&Reg::V(reg + k)))
        }
        Operand::Scalar { code, dwords } => {
            (0..dwords).any(|k| regs.contains(&Reg::S(code + k)))
        }
        _ => false,
    }
}

fn push_non_mask_writes(inst: &Inst, seen: &mut HashSet<Value>, todo: &mut Vec<Value>) {
    for &(r, v) in &inst.writes {
        if matches!(r, Reg::S(106 | 107 | 125..=127)) {
            continue;
        }
        if seen.insert(v) {
            todo.push(v);
        }
    }
}

impl<'a> Lower<'a> {
    /// Returns `(strong_int, compatible)` for all transitive SSA operand uses
    /// of `root`. `compatible` is false as soon as any consumer treats the
    /// value (or a copy/phi of it) as a float, half, export, sample coordinate,
    /// or untyped store payload.
    fn classify_uint_uses(&self, root: Value) -> (bool, bool) {
        let p = self.x.p;
        let mut strong_int = false;
        let mut seen = HashSet::from([root]);
        let mut todo = vec![root];
        while let Some(value) = todo.pop() {
            for b in &p.blocks {
                for phi in b.phis.iter().filter(|phi| phi.args.contains(&value)) {
                    if seen.insert(phi.value) {
                        todo.push(phi.value);
                    }
                }
                for i in &b.insts {
                    if !i.reads.iter().any(|r| r.1 == value) {
                        continue;
                    }
                    let operands = crate::ir::operand_reads(p, i);
                    let regs: Vec<Reg> = i
                        .reads
                        .iter()
                        .filter(|r| r.1 == value && operands.contains(&r.0))
                        .map(|r| r.0)
                        .collect();
                    if regs.is_empty() {
                        continue;
                    }
                    let nm = i.name();
                    match &i.fields {
                        Fields::Valu(v) => {
                            if v.omod != 0 {
                                return (false, false);
                            }
                            let modified = v.src.iter().enumerate().any(|(k, op)| {
                                op_uses_any(op, &regs)
                                    && ((v.abs >> k & 1) != 0
                                        || (v.neg >> k & 1) != 0
                                        || (v.neg_hi >> k & 1) != 0)
                            });
                            if modified {
                                return (false, false);
                            }
                            match nm {
                                "v_mov_b32" | "v_readfirstlane_b32"
                                    if v.sdwa.is_none() && v.opsel == 0 && v.opsel_hi == 0 =>
                                {
                                    push_non_mask_writes(i, &mut seen, &mut todo);
                                }
                                "v_permlane16_b32" | "v_permlanex16_b32" if v.sdwa.is_none() => {
                                    push_non_mask_writes(i, &mut seen, &mut todo);
                                }
                                "v_cvt_f32_f16" if v.sdwa.is_none() && v.opsel == 0 => {
                                    // A non-d16 format load whose low 16 bits hold a bit-packed
                                    // f16 inside a UINT buffer (e.g. element 1024 alongside
                                    // integer Z-bin bounds in ptfx_CS_lightAtlas_Sprite).
                                }
                                "v_readlane_b32" | "v_writelane_b32"
                                    if v.sdwa.is_none() && v.opsel == 0 && v.opsel_hi == 0 =>
                                {
                                    if v.src.get(1).is_some_and(|op| op_uses_any(op, &regs)) {
                                        strong_int = true;
                                    }
                                    if v.src.first().is_some_and(|op| op_uses_any(op, &regs)) {
                                        push_non_mask_writes(i, &mut seen, &mut todo);
                                    }
                                }
                                "v_cndmask_b32"
                                    if v.sdwa.is_none() && v.opsel == 0 && v.opsel_hi == 0 =>
                                {
                                    let in_data = v
                                        .src
                                        .first()
                                        .is_some_and(|op| op_uses_any(op, &regs))
                                        || v.src.get(1).is_some_and(|op| op_uses_any(op, &regs));
                                    if !in_data {
                                        return (false, false);
                                    }
                                    push_non_mask_writes(i, &mut seen, &mut todo);
                                }
                                "v_cvt_f32_u32"
                                | "v_cvt_f32_i32"
                                | "v_cvt_f32_ubyte0"
                                | "v_cvt_f32_ubyte1"
                                | "v_cvt_f32_ubyte2"
                                | "v_cvt_f32_ubyte3" => {
                                    strong_int = true;
                                }
                                "v_cvt_f16_u16" | "v_cvt_f16_i16"
                                    if v.sdwa.is_none() && v.opsel == 0 =>
                                {
                                    strong_int = true;
                                }
                                "v_bfe_u32"
                                | "v_bfe_i32"
                                | "v_bfm_b32"
                                | "v_bcnt_u32_b32"
                                | "v_ffbh_u32"
                                | "v_ffbl_b32"
                                | "v_ffbh_i32"
                                | "v_brev_b32"
                                | "v_lshlrev_b32"
                                | "v_lshl_or_b32"
                                | "v_lshl_add_u32"
                                | "v_and_or_b32"
                                | "v_or3_b32"
                                | "v_xor3_b32"
                                | "v_xnor_b32" => {
                                    strong_int = true;
                                }
                                "v_lshrrev_b32" | "v_ashrrev_i32" => {
                                    if v.src.first().is_some_and(|op| op_uses_any(op, &regs)) {
                                        strong_int = true;
                                    } else if v
                                        .src
                                        .first()
                                        .and_then(const_u32)
                                        .is_some_and(|sh| matches!(sh, 23 | 31))
                                    {
                                        return (false, false);
                                    } else {
                                        strong_int = true;
                                    }
                                }
                                "v_and_b32" | "v_or_b32" | "v_xor_b32" => {
                                    if v.src.iter().filter_map(const_u32).any(is_float_bit_mask) {
                                        return (false, false);
                                    }
                                    strong_int = true;
                                }
                                "v_add_nc_u32"
                                | "v_sub_nc_u32"
                                | "v_subrev_nc_u32"
                                | "v_add_co_u32"
                                | "v_sub_co_u32"
                                | "v_subrev_co_u32"
                                | "v_add_co_ci_u32"
                                | "v_sub_co_ci_u32"
                                | "v_subrev_co_ci_u32"
                                | "v_add3_u32"
                                | "v_mad_u32_u24"
                                | "v_mul_u32_u24"
                                | "v_mad_i32_i24"
                                | "v_mul_i32_i24"
                                | "v_mul_lo_u32"
                                | "v_mul_hi_u32"
                                | "v_mul_hi_i32"
                                | "v_sad_u32" => {
                                    if v.src
                                        .iter()
                                        .filter_map(const_u32)
                                        .any(|m| (m & 0x007f_ffff) == 0 && m != 0)
                                    {
                                        return (false, false);
                                    }
                                    strong_int = true;
                                }
                                "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32"
                                | "v_med3_u32" | "v_med3_i32" => {
                                    strong_int = true;
                                    push_non_mask_writes(i, &mut seen, &mut todo);
                                }
                                _ if (nm.starts_with("v_cmp_") || nm.starts_with("v_cmpx_"))
                                    && (nm.ends_with("_u32") || nm.ends_with("_i32")) =>
                                {
                                    if v.src.iter().filter_map(const_u32).any(|m| {
                                        is_float_bit_mask(m) || ((m & 0x007f_ffff) == 0 && m != 0)
                                    }) {
                                        return (false, false);
                                    }
                                    if v.src.iter().filter_map(const_u32).any(|m| m != 0) {
                                        strong_int = true;
                                    }
                                }
                                _ => return (false, false),
                            }
                        }
                        Fields::Sop { src, imm, .. } => match nm {
                            "s_mov_b32" => push_non_mask_writes(i, &mut seen, &mut todo),
                            "s_cselect_b32" => {
                                let in_data = src.first().is_some_and(|op| op_uses_any(op, &regs))
                                    || src.get(1).is_some_and(|op| op_uses_any(op, &regs));
                                if !in_data {
                                    return (false, false);
                                }
                                push_non_mask_writes(i, &mut seen, &mut todo);
                            }
                            "s_bfe_u32"
                            | "s_bfe_i32"
                            | "s_bfm_b32"
                            | "s_bcnt1_i32_b32"
                            | "s_bcnt0_i32_b32"
                            | "s_ff1_i32_b32"
                            | "s_flbit_i32_b32"
                            | "s_flbit_i32"
                            | "s_brev_b32"
                            | "s_lshl_b32"
                            | "s_lshl1_add_u32"
                            | "s_lshl2_add_u32"
                            | "s_lshl3_add_u32"
                            | "s_lshl4_add_u32"
                            | "s_mul_i32"
                            | "s_mul_hi_u32"
                            | "s_mul_hi_i32"
                            | "s_abs_i32" => {
                                strong_int = true;
                            }
                            "s_lshr_b32" | "s_ashr_i32" => {
                                if src.get(1).is_some_and(|op| op_uses_any(op, &regs)) {
                                    strong_int = true;
                                } else if src
                                    .get(1)
                                    .and_then(const_u32)
                                    .is_some_and(|sh| matches!(sh, 23 | 31))
                                {
                                    return (false, false);
                                } else {
                                    strong_int = true;
                                }
                            }
                            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32"
                            | "s_orn2_b32" => {
                                if src.iter().filter_map(const_u32).any(is_float_bit_mask) {
                                    return (false, false);
                                }
                                strong_int = true;
                            }
                            "s_add_u32" | "s_sub_u32" | "s_add_i32" | "s_sub_i32"
                            | "s_addk_i32" | "s_mulk_i32" => {
                                if src
                                    .iter()
                                    .filter_map(const_u32)
                                    .any(|m| (m & 0x007f_ffff) == 0 && m != 0)
                                {
                                    return (false, false);
                                }
                                strong_int = true;
                            }
                            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                                strong_int = true;
                                push_non_mask_writes(i, &mut seen, &mut todo);
                            }
                            _ if nm.starts_with("s_cmp_") || nm.starts_with("s_cmpk_") => {
                                if src.iter().filter_map(const_u32).any(|m| {
                                    is_float_bit_mask(m) || ((m & 0x007f_ffff) == 0 && m != 0)
                                }) {
                                    return (false, false);
                                }
                                if imm.is_some_and(|k| k != 0)
                                    || src.iter().filter_map(const_u32).any(|m| m != 0)
                                {
                                    strong_int = true;
                                }
                            }
                            _ => return (false, false),
                        },
                        Fields::Smem { data, soffset, .. } => {
                            if nm.starts_with("s_buffer_load_")
                                && !data.as_ref().is_some_and(|op| op_uses_any(op, &regs))
                                && op_uses_any(soffset, &regs)
                            {
                                strong_int = true;
                            } else {
                                return (false, false);
                            }
                        }
                        Fields::Buffer {
                            data,
                            addr,
                            soffset,
                            ..
                        } => {
                            if data.as_ref().is_some_and(|op| op_uses_any(op, &regs)) {
                                return (false, false);
                            }
                            if op_uses_any(addr, &regs) || op_uses_any(soffset, &regs) {
                                strong_int = true;
                            } else {
                                return (false, false);
                            }
                        }
                        Fields::Image {
                            data,
                            addr,
                            sampler,
                            ..
                        } => {
                            if matches!(nm, "image_load" | "image_load_mip")
                                && sampler.is_none()
                                && !op_uses_any(data, &regs)
                                && addr.iter().any(|op| op_uses_any(op, &regs))
                            {
                                strong_int = true;
                            } else {
                                return (false, false);
                            }
                        }
                        Fields::Ds { addr, data, .. } => {
                            if nm == "ds_swizzle_b32" {
                                push_non_mask_writes(i, &mut seen, &mut todo);
                            } else if matches!(nm, "ds_bpermute_b32" | "ds_permute_b32") {
                                let in_addr =
                                    addr.as_ref().is_some_and(|op| op_uses_any(op, &regs));
                                let in_data = data.first().is_some_and(|op| op_uses_any(op, &regs));
                                if in_data && !in_addr {
                                    push_non_mask_writes(i, &mut seen, &mut todo);
                                } else if in_addr && !in_data {
                                    strong_int = true;
                                } else {
                                    return (false, false);
                                }
                            } else if addr.as_ref().is_some_and(|op| op_uses_any(op, &regs))
                                && !data.iter().any(|op| op_uses_any(op, &regs))
                            {
                                strong_int = true;
                            } else {
                                return (false, false);
                            }
                        }
                        Fields::Flat {
                            addr, data, saddr, ..
                        } => {
                            if !data.as_ref().is_some_and(|op| op_uses_any(op, &regs))
                                && saddr.is_some()
                                && addr.as_ref().is_some_and(|op| op_uses_any(op, &regs))
                            {
                                strong_int = true;
                            } else {
                                return (false, false);
                            }
                        }
                        Fields::Exp { .. } | Fields::Vintrp { .. } | Fields::Sopp { .. } => {
                            return (false, false);
                        }
                    }
                }
            }
        }
        (strong_int, true)
    }

    /// If `inst` (using `src`) is a non-UAV, non-`d16` typed SRV load whose
    /// written channels are compatible with unsigned-integer interpretation,
    /// returns `(kind, any_strong)` (`1`, `2`, `4`, `6`, `7` for images; `10`
    /// for typed buffers).
    fn uint_load_kind(&self, src: &Source, inst: &Inst) -> Option<(u32, bool)> {
        if self
            .used_kind(src)
            .is_some_and(|u| u.kind == ResourceType::Uav)
        {
            return None;
        }
        let nm = inst.name();
        let (kind, reg, count) = match &inst.fields {
            Fields::Image {
                data: Operand::Vector { reg, .. },
                dmask,
                dim,
                d16: false,
                ..
            } => {
                let kind = match dim {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    4 => 6,
                    5 => 7,
                    _ => return None,
                };
                let count = match nm {
                    "image_load" | "image_load_mip" if *dmask != 0 => dmask.count_ones() as u16,
                    "image_gather4_lz"
                    | "image_gather4"
                    | "image_gather4_o"
                    | "image_gather4_lz_o"
                    | "image_gather4_l"
                    | "image_gather4_l_o"
                        if dmask.count_ones() == 1 =>
                    {
                        4
                    }
                    _ => return None,
                };
                (kind, *reg, count)
            }
            Fields::Buffer {
                data: Some(Operand::Vector { reg, .. }),
                offset: 0,
                offen: false,
                format: None,
                ..
            } if !nm.contains("_d16_") => {
                let count = match nm.strip_prefix("buffer_load_format_") {
                    Some("x") => 1u16,
                    Some("xy") => 2,
                    Some("xyz") => 3,
                    Some("xyzw") => 4,
                    _ => return None,
                };
                (10, *reg, count)
            }
            _ => return None,
        };

        let mut any_strong = false;
        for k in 0..count {
            let Some(v) = inst.write(Reg::V(reg + k)) else {
                return None;
            };
            let (strong, compatible) = self.classify_uint_uses(v);
            if !compatible {
                return None;
            }
            any_strong |= strong;
        }
        Some((kind, any_strong))
    }

    /// Fixed `(slot, dword, kind)` root-table SRV places whose every access in
    /// the shader is a compatible typed load and at least one access has an
    /// unambiguous unsigned-integer consumer ([`Self::uint_load_kind`]).
    ///
    /// Unlike `places_read_as_halves`, which rewrites the host descriptor heap
    /// slot format on the CPU, `places_read_as_uint` only selects `.i32` return
    /// types on the fixed `createHandleFromHeap` site itself (the host heap
    /// already carries the console's `DXGI_FORMAT_*_UINT` view). Dynamic
    /// descriptor arrays elsewhere in the same root table therefore exclude
    /// only their own base `table_offset_dwords` place rather than wiping out
    /// unrelated fixed SRV parameters in that table (`ptfx_CS_lightAtlas_Sprite`
    /// `0x240` Z-bin bounds and `0x9c0` light masks alongside dynamic shadow
    /// cubemaps in `Table(slot = 0)`).
    pub(super) fn places_read_as_uint(&self) -> BTreeSet<(u8, u32, u32)> {
        let mut uint_places: BTreeSet<(u8, u32, u32)> = BTreeSet::new();
        let mut strong_places: BTreeSet<(u8, u32)> = BTreeSet::new();
        let mut other_places: BTreeSet<(u8, u32)> = BTreeSet::new();

        for d in &self.x.res.descriptors {
            if d.role == Role::Sampler {
                continue;
            }
            let inst = self
                .x
                .p
                .blocks
                .get(d.site.0)
                .and_then(|b| b.insts.get(d.site.1));
            let direct_loaded = matches!(d.source, Source::Loaded { .. });
            let kind = if direct_loaded {
                inst.and_then(|i| self.uint_load_kind(&d.source, i))
            } else {
                None
            };
            for leaf in d.source.leaves() {
                let Source::Loaded { load, first } = leaf else {
                    continue;
                };
                let Some(a) = self.scalar.get(load) else {
                    continue;
                };
                if a.dynamic.is_some() {
                    if a.offset.is_multiple_of(4)
                        && let Some(rp) = self.x.native.layout.get(a.param)
                        && rp.root == RootType::Table
                    {
                        other_places.insert((rp.slot, a.offset / 4 + u32::from(*first)));
                    }
                } else if a.offset.is_multiple_of(4)
                    && let Some(rp) = self.x.native.layout.get(a.param)
                    && rp.root == RootType::Table
                {
                    let place = (rp.slot, a.offset / 4 + u32::from(*first));
                    if let Some((k, strong)) = kind
                        && !self.halves_only.contains(&place)
                    {
                        uint_places.insert((place.0, place.1, k));
                        if strong {
                            strong_places.insert(place);
                        }
                    } else {
                        other_places.insert(place);
                    }
                }
            }
        }

        // Reject any place also reached by non-uint accesses, dynamic array
        // base offsets, lacking a strong integer consumer, or disagreeing in kind.
        let mut kind_counts = std::collections::BTreeMap::<(u8, u32), u32>::new();
        for &(slot, dw, _) in &uint_places {
            *kind_counts.entry((slot, dw)).or_default() += 1;
        }
        uint_places.retain(|&(slot, dw, _)| {
            strong_places.contains(&(slot, dw))
                && !other_places.contains(&(slot, dw))
                && kind_counts.get(&(slot, dw)) == Some(&1)
        });
        uint_places
    }
}
