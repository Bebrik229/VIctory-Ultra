//! Bit-exact lowering helpers and peepholes: root-SRV code constant tables,
//! `Bfi` half packing, single-block LDS atomic subtract, 64-bit constant
//! funnel shifts, dynamic/aligned CBV row loading, `firstBitHi` mantissa
//! normalization, and Wave64 half-local `ds_bpermute_b32` proof.

use std::collections::HashMap;

use super::{Lower, Numeric, Why, buffer_format, code_table_start};
use crate::emit::bitcode::{Attr, Bin, Cast, Rmw, V, pred};
use crate::emit::shader::{SLOT_CODE_TABLE, code_table_min_dwords, code_table_private, flags};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::resource::{CODE, Source};

fn op_const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(k) => crate::resource::inline(k),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn find_valu_def(block: &crate::ir::Block, val: Value) -> Option<&Inst> {
    block.insts.iter().find(|inst| {
        matches!(
            inst.fields,
            Fields::Valu(ref v)
                if matches!(v.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(val))
        )
    })
}

pub(super) fn is_lane_in_wave64(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    val: Value,
) -> bool {
    let Some(&b) = def_block.get(&val) else {
        return false;
    };
    let Some(hi) = find_valu_def(&p.blocks[b], val) else {
        return false;
    };
    let Fields::Valu(hv) = &hi.fields else {
        return false;
    };
    if hi.name() != "v_mbcnt_hi_u32_b32" || hv.src.first().and_then(op_const_u32) != Some(u32::MAX)
    {
        return false;
    }
    let Some(&Operand::Vector { reg, .. }) = hv.src.get(1) else {
        return false;
    };
    let Some(lo_val) = hi.read(Reg::V(reg)) else {
        return false;
    };
    let Some(&lb) = def_block.get(&lo_val) else {
        return false;
    };
    let Some(lo) = find_valu_def(&p.blocks[lb], lo_val) else {
        return false;
    };
    let Fields::Valu(lv) = &lo.fields else {
        return false;
    };
    lo.name() == "v_mbcnt_lo_u32_b32"
        && lv.src.first().and_then(op_const_u32) == Some(u32::MAX)
        && lv.src.get(1).and_then(op_const_u32) == Some(0)
}

fn val_upper_bound(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    val: Value,
    depth: u32,
) -> Option<u32> {
    if depth == 0 {
        return None;
    }
    let &b = def_block.get(&val)?;
    let inst = find_valu_def(&p.blocks[b], val)?;
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let op_bound = |op: &Operand| match *op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        Operand::Vector { reg, .. } => inst
            .read(Reg::V(reg))
            .and_then(|rv| val_upper_bound(p, def_block, rv, depth - 1)),
        _ => None,
    };
    match (inst.name(), v.src.first(), v.src.get(1)) {
        ("v_mov_b32", Some(a), _) => op_bound(a),
        ("v_and_b32", Some(a), Some(b)) => match (op_bound(a), op_bound(b)) {
            (Some(ua), Some(ub)) => Some(ua.min(ub)),
            (Some(u), None) => Some(u),
            (None, Some(u)) => Some(u),
            (None, None) => None,
        },
        ("v_lshrrev_b32", Some(sh), Some(x)) => {
            let k = op_const_u32(sh)?;
            (k < 32).then_some(u32::MAX >> k).map(|m| match op_bound(x) {
                Some(ux) => (ux >> k).min(m),
                None => m,
            })
        }
        _ => None,
    }
}

/// Whether `val` is a lane index in `0..63` whose bit 5 (`val & 32`) equals
/// the caller lane's bit 5 (`lane & 32`), and optionally has its low 5 bits
/// cleared (`low5_zero`).
fn same_half_lane(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    one_wave_1d: bool,
    val: Value,
    depth: u32,
) -> Option<bool> {
    if is_lane_in_wave64(p, def_block, val)
        || (one_wave_1d && p.inputs.iter().any(|&(r, v)| r == Reg::V(0) && v == val))
    {
        return Some(false);
    }
    if depth == 0 {
        return None;
    }
    let &b = def_block.get(&val)?;
    let inst = find_valu_def(&p.blocks[b], val)?;
    if inst.reads.iter().any(|&(r, _)| r == Reg::S(crate::ir::EXEC)) {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if v.dpp.is_some() || v.sdwa.is_some() {
            return None;
        }
        let read_v = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            _ => None,
        };
        match (inst.name(), v.src.first(), v.src.get(1), v.src.get(2)) {
            ("v_mov_b32", Some(a), _, _) => {
                read_v(a).and_then(|av| same_half_lane(p, def_block, one_wave_1d, av, depth - 1))
            }
            ("v_and_b32", Some(a), Some(b), _) => {
                let check = |lane_op: &Operand, mask_op: &Operand| -> Option<bool> {
                    let m = op_const_u32(mask_op)?;
                    if m & 32 == 0 {
                        return None;
                    }
                    let lv = read_v(lane_op)?;
                    let low_zero = same_half_lane(p, def_block, one_wave_1d, lv, depth - 1)?;
                    Some(low_zero || (m & 31) == 0)
                };
                check(a, b).or_else(|| check(b, a))
            }
            ("v_xor_b32" | "v_or_b32", Some(a), Some(b), _) => {
                let check_const = |lane_op: &Operand, k_op: &Operand| -> Option<bool> {
                    let k = op_const_u32(k_op)?;
                    if k & 32 != 0 {
                        return None;
                    }
                    let lv = read_v(lane_op)?;
                    let low_zero = same_half_lane(p, def_block, one_wave_1d, lv, depth - 1)?;
                    Some(low_zero && (k & 31) == 0)
                };
                if let Some(res) = check_const(a, b).or_else(|| check_const(b, a)) {
                    return Some(res);
                }
                let check_var = |lane_op: &Operand, sub_op: &Operand| -> Option<bool> {
                    let lv = read_v(lane_op)?;
                    let _ = same_half_lane(p, def_block, one_wave_1d, lv, depth - 1)?;
                    let sv = read_v(sub_op)?;
                    let ub = val_upper_bound(p, def_block, sv, depth - 1)?;
                    (ub < 32).then_some(false)
                };
                check_var(a, b).or_else(|| check_var(b, a))
            }
            ("v_add_nc_u32" | "v_add_u32", Some(a), Some(b), _) => {
                let check_add = |base_op: &Operand, sub_op: &Operand| -> Option<bool> {
                    let lv = read_v(base_op)?;
                    let low_zero = same_half_lane(p, def_block, one_wave_1d, lv, depth - 1)?;
                    if !low_zero {
                        return None;
                    }
                    let ub = match op_const_u32(sub_op) {
                        Some(k) => k,
                        None => val_upper_bound(p, def_block, read_v(sub_op)?, depth - 1)?,
                    };
                    (ub < 32).then_some(ub == 0)
                };
                check_add(a, b).or_else(|| check_add(b, a))
            }
            ("v_and_or_b32", Some(a), Some(b), Some(c)) => {
                let m = op_const_u32(b)?;
                if m & 32 == 0 || m & 31 != 0 {
                    return None;
                }
                let lv = read_v(a)?;
                let _ = same_half_lane(p, def_block, one_wave_1d, lv, depth - 1)?;
                let ub = match op_const_u32(c) {
                    Some(k) => k,
                    None => val_upper_bound(p, def_block, read_v(c)?, depth - 1)?,
                };
                (ub < 32).then_some(ub == 0)
            }
            _ => None,
        }
    } else {
        None
    }
}

/// Proves that a Wave64 `ds_bpermute_b32` instruction only reads from lanes
/// within the caller's own 32-lane half (`0..31` or `32..63`), so on a 32-lane
/// host wave it lowers directly to zero-LDS `WaveReadLaneAt(x, src & 31)`
/// (provenance: VIctory-RTX 2243460a8, alex2, GPL-3.0-or-later).
pub(super) fn bpermute_stays_in_half(
    p: &Program,
    def_block: &HashMap<Value, usize>,
    one_wave_1d: bool,
    inst: &Inst,
) -> bool {
    if inst.name() != "ds_bpermute_b32" {
        return false;
    }
    let Fields::Ds {
        addr: Some(Operand::Vector { reg, .. }),
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if *offset0 != 0 || *offset1 != 0 {
        return false;
    }
    let Some(addr_val) = inst.read(Reg::V(*reg)) else {
        return false;
    };
    let Some(&b) = def_block.get(&addr_val) else {
        return false;
    };
    let Some(def) = find_valu_def(&p.blocks[b], addr_val) else {
        return false;
    };
    let Fields::Valu(v) = &def.fields else {
        return false;
    };
    if v.dpp.is_some() || v.sdwa.is_some() {
        return false;
    }
    match (def.name(), v.src.first(), v.src.get(1)) {
        ("v_lshlrev_b32", Some(sh), Some(Operand::Vector { reg: lreg, .. }))
            if op_const_u32(sh) == Some(2) =>
        {
            def.read(Reg::V(*lreg))
                .and_then(|lv| same_half_lane(p, def_block, one_wave_1d, lv, 6))
                .is_some()
        }
        ("v_mul_lo_u32" | "v_mul_u32_u24", Some(a), Some(b)) => {
            let check = |k_op: &Operand, l_op: &Operand| -> bool {
                op_const_u32(k_op) == Some(4)
                    && matches!(*l_op, Operand::Vector { reg: lreg, .. }
                        if def.read(Reg::V(lreg))
                            .and_then(|lv| same_half_lane(p, def_block, one_wave_1d, lv, 6))
                            .is_some())
            };
            check(a, b) || check(b, a)
        }
        _ => false,
    }
}

impl<'a> Lower<'a> {
    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code): from the root SRV
    /// [`SLOT_CODE_TABLE`], or with `VICTORY_CODE_TABLE_PRIVATE=1` from an
    /// internal constant array
    /// (provenance: DoubleGhosty/cool_fox 1178d2eaa & 504992195, zeeboguy, GPL-3.0-or-later).
    pub(super) fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        if self.code_table.is_none() {
            let addresses: Vec<&crate::resource::Address> = self
                .x
                .res
                .scalar
                .iter()
                .map(|s| &s.1)
                .chain(self.x.res.descriptors.iter().flat_map(|d| {
                    d.source.leaves().into_iter().filter_map(|l| match l {
                        Source::Built { address, .. } => Some(address),
                        _ => None,
                    })
                }))
                .filter(|a| a.param == CODE)
                .collect();
            let lowest = addresses
                .iter()
                .map(|a| a.offset & !3)
                .min()
                .ok_or("a code table")?;
            let first = code_table_start(self.x.p, &addresses, lowest);
            let code = &self.x.native.code;
            let words: Vec<u32> = code
                .get(first as usize..)
                .ok_or("a code table past the code")?
                .chunks(4)
                .map(|c| {
                    let mut w = [0u8; 4];
                    w[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(w)
                })
                .collect();
            if words.is_empty() {
                return Err("a code table past the code");
            }
            self.code_table = Some((None, first, words));
        }
        let (_, base, ref words) = *self.code_table.as_ref().expect("populated");
        let len = words.len() as u32;
        if let Some(b_const) = self.s.m.eval_const_u32(byte) {
            let idx = (b_const.wrapping_sub(base) >> 2).min(len - 1) as usize;
            return Ok(self.s.m.i32(words[idx]));
        }
        let g = match self.code_table.as_ref().expect("populated").0 {
            Some(g) => g,
            None => {
                let words = self.code_table.as_ref().expect("populated").2.clone();
                let g = if code_table_private() || words.len() < code_table_min_dwords() {
                    let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                    let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                    let init = self.s.m.aggregate(arr, &elems);
                    self.s.m.constant_global("code", init)
                } else {
                    let h = self.s.root_srv_handle(SLOT_CODE_TABLE);
                    self.code_words = words;
                    h
                };
                self.code_table.as_mut().expect("populated").0 = Some(g);
                g
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        if !self.code_words.is_empty() {
            let at = self.s.m.bin(c, Bin::Shl, index, two);
            let (iu, one, align) = (
                self.s.m.undef(self.s.t.i32),
                self.s.m.i8(1),
                self.s.m.i32(4),
            );
            let ret = self.s.t.res_ret;
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                ret,
                139,
                &[g, at, iu, one, align],
            );
            let x = self.s.m.extract(c, r, 0);
            return Ok(self.as_int(x));
        }
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// The low 16 bits of `lo` and of `hi`, packed into one dword (`hi` in
    /// the high half) by one `Bfi` (`quaternary.i32` op 53), so neither needs
    /// masking first
    /// (provenance: Marvisak 3e1129f64 & 02a6e0d89, Ingenioeren, GPL-3.0-or-later).
    pub(super) fn pack_halves(&mut self, lo: V, hi: V) -> V {
        let (c, i32t) = (self.cur, self.s.t.i32);
        let k16 = self.s.m.i32(16);
        self.s.op(
            c,
            "quaternary.i32",
            Attr::ReadNone,
            i32t,
            53,
            &[k16, k16, hi, lo],
        )
    }

    /// Channels of buffer format `format`, as [`Self::format_load`] gives
    /// them, packed as d16 data with one `Bfi` per pair
    /// (provenance: Marvisak 02a6e0d89, Ingenioeren, GPL-3.0-or-later).
    pub(super) fn d16_channels(&mut self, format: u8, channels: Vec<V>) -> Result<Vec<V>, Why> {
        let (_, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let integer = matches!(numeric, Numeric::Uint | Numeric::Sint);
        let mut halves = Vec::new();
        for x in channels {
            halves.push(if integer {
                x
            } else {
                let (f, i32t) = (self.as_float(x), self.s.t.i32);
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            });
        }
        let mut out = Vec::new();
        for pair in halves.chunks(2) {
            out.push(match *pair {
                [lo, hi] => self.pack_halves(lo, hi),
                [lo] if integer => {
                    let m = self.s.m.i32(0xFFFF);
                    self.s.m.bin(c, Bin::And, lo, m)
                }
                [lo] => lo,
                _ => unreachable!("chunks of one or two"),
            });
        }
        Ok(out)
    }

    /// Atomic subtract of `x` from the LDS dword at `p`, returning the old
    /// value via `atomicrmw add p, x * WaveReadLaneFirst(-1)` so NVIDIA's
    /// compiler does not reject group-shared `atomicrmw sub` or `0 - x`
    /// (provenance: DoubleGhosty/cool_fox 5b8e20ce2, fabian-wolf09, GPL-3.0-or-later).
    pub(super) fn lds_subtract(&mut self, p: V, x: V) -> V {
        let c = self.cur;
        let (i32t, all) = (self.s.t.i32, self.s.m.i32(u32::MAX));
        let minus_one = self
            .s
            .op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[all]);
        self.s.flags |= flags::WAVE_OPS;
        let minus_x = self.s.m.bin(c, Bin::Mul, x, minus_one);
        self.s.m.atomic(c, Rmw::Add, p, minus_x)
    }

    fn const_u32(&self, v: V) -> Option<u32> {
        self.s
            .m
            .int_k(v)
            .and_then(|(bits, k)| (bits == 32).then_some(k as u32))
    }

    /// Exact 32-bit decomposition of a 64-bit `(lo, hi)` shift by constant `shift & 63`
    /// (provenance: antocorvo3000/SixPort b5bfbcdb7, Antonio Corvino, GPL-3.0-or-later).
    pub(super) fn shift64_by_const(
        &mut self,
        c: usize,
        lo: V,
        hi: V,
        op: Bin,
        shift: u32,
    ) -> (V, V) {
        let shift = shift & 63;
        if shift == 0 {
            return (lo, hi);
        }
        let zero = self.s.m.i32(0);
        if shift == 32 {
            return match op {
                Bin::Shl => (zero, lo),
                Bin::LShr => (hi, zero),
                Bin::AShr => {
                    let k31 = self.s.m.i32(31);
                    (hi, self.s.m.bin(c, Bin::AShr, hi, k31))
                }
                _ => unreachable!(),
            };
        }
        if shift < 32 {
            let s = self.s.m.i32(shift);
            let inv = self.s.m.i32(32 - shift);
            return match op {
                Bin::Shl => {
                    let rl = self.s.m.bin(c, Bin::Shl, lo, s);
                    let hi_up = self.s.m.bin(c, Bin::Shl, hi, s);
                    let carry = self.s.m.bin(c, Bin::LShr, lo, inv);
                    (rl, self.s.m.bin(c, Bin::Or, hi_up, carry))
                }
                Bin::LShr | Bin::AShr => {
                    let lo_dn = self.s.m.bin(c, Bin::LShr, lo, s);
                    let carry = self.s.m.bin(c, Bin::Shl, hi, inv);
                    let rl = self.s.m.bin(c, Bin::Or, lo_dn, carry);
                    let rh = self.s.m.bin(c, op, hi, s);
                    (rl, rh)
                }
                _ => unreachable!(),
            };
        }
        let s = shift - 32;
        let sc = self.s.m.i32(s);
        match op {
            Bin::Shl => (zero, self.s.m.bin(c, Bin::Shl, lo, sc)),
            Bin::LShr => (self.s.m.bin(c, Bin::LShr, hi, sc), zero),
            Bin::AShr => {
                let k31 = self.s.m.i32(31);
                (
                    self.s.m.bin(c, Bin::AShr, hi, sc),
                    self.s.m.bin(c, Bin::AShr, hi, k31),
                )
            }
            _ => unreachable!(),
        }
    }

    /// Operand `k` of a 64-bit instruction as its low and high dwords (`i32`)
    /// without declaring `flags::INT64`
    /// (provenance: antocorvo3000/SixPort b5bfbcdb7, Antonio Corvino, GPL-3.0-or-later).
    pub(super) fn src64_dwords(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                let hi = if (x as i32) < 0 { u32::MAX } else { 0 };
                Ok((self.s.m.i32(x), self.s.m.i32(hi)))
            }
            _ => {
                let x = self.operand(inst, &op)?;
                Ok((x, self.s.m.i32(0)))
            }
        }
    }

    fn cbuffer_row(&mut self, block: usize, h: V, row: V) -> V {
        self.s.op(
            block,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        )
    }

    /// Reads each constant-buffer row touched by `count` dwords starting at
    /// byte `addr` once, either directly when `addr`'s low 4 bits are proven or
    /// via [`Self::dynamic_cbv_rows`] when `count > 1`
    /// (provenance: antocorvo3000/SixPort b5bfbcdb7, Antonio Corvino, GPL-3.0-or-later).
    pub(super) fn smem_cbv_rows(&mut self, h: V, addr: V, count: u32) -> Option<Vec<V>> {
        if !crate::emit::opt_cbv_dynamic_rows_on() {
            return None;
        }
        let Some(component) = self.s.m.address_low_bits(addr, 4, 8).map(|bits| bits >> 2) else {
            return (count > 1).then(|| self.dynamic_cbv_rows(h, addr, count));
        };
        let c = self.cur;
        let four = self.s.m.i32(4);
        let constant = self.const_u32(addr);
        let mut result = Vec::with_capacity(count as usize);
        let mut first = 0;
        let mut channel = component;
        while first < count {
            let at = if let Some(base) = constant {
                self.s.m.i32(base.wrapping_add(4 * first) >> 4)
            } else {
                let byte = if first == 0 {
                    addr
                } else {
                    let off = self.s.m.i32(4 * first);
                    self.s.m.bin(c, Bin::Add, addr, off)
                };
                self.s.m.bin(c, Bin::LShr, byte, four)
            };
            let row = self.cbuffer_row(c, h, at);
            let words = (4 - channel).min(count - first);
            result.extend((channel..channel + words).map(|i| self.s.m.extract(c, row, i)));
            first += words;
            channel = 0;
        }
        Some(result)
    }

    fn dynamic_cbv_rows(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let rows = (0..count).step_by(4).chain(std::iter::once(count - 1));
        let mut words = Vec::with_capacity(count as usize + 3);
        for i in rows {
            let byte = if i == 0 {
                addr
            } else {
                let offset = self.s.m.i32(i * 4);
                self.s.m.bin(c, Bin::Add, addr, offset)
            };
            let index = self.s.m.bin(c, Bin::LShr, byte, four);
            let row = self.cbuffer_row(c, h, index);
            for channel in 0..4 {
                words.push(self.s.m.extract(c, row, channel));
            }
        }
        let mut bit = |mask: u32| {
            let mask = self.s.m.i32(mask);
            let masked = self.s.m.bin(c, Bin::And, addr, mask);
            let zero = self.s.m.i32(0);
            self.s.m.cmp(c, pred::NE, masked, zero)
        };
        let (one, two) = (bit(4), bit(8));
        let pairs: Vec<_> = words
            .windows(2)
            .take(count as usize + 2)
            .map(|pair| self.s.m.select(c, one, pair[1], pair[0]))
            .collect();
        (0..count as usize)
            .map(|i| self.s.m.select(c, two, pairs[i + 2], pairs[i]))
            .collect()
    }

    /// The dword at a computed byte address of a constant buffer.
    pub(super) fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        if crate::emit::opt_cbv_dynamic_rows_on()
            && let Some(comp) = self.s.m.address_low_bits(a, 4, 8).map(|bits| bits >> 2)
        {
            let c = self.cur;
            let ri = if let Some(base) = self.const_u32(a) {
                self.s.m.i32(base >> 4)
            } else {
                let four = self.s.m.i32(4);
                self.s.m.bin(c, Bin::LShr, a, four)
            };
            let r = self.cbuffer_row(c, h, ri);
            return self.s.m.extract(c, r, comp);
        }
        let c = self.cur;
        let four = self.s.m.i32(4);
        let ri = self.s.m.bin(c, Bin::LShr, a, four);
        let r = self.cbuffer_row(c, h, ri);
        self.cbuffer_component(r, a)
    }

    fn cbuffer_component(&mut self, r: V, a: V) -> V {
        let c = self.cur;
        let two = self.s.m.i32(2);
        let three = self.s.m.i32(3);
        let comp = self.s.m.bin(c, Bin::LShr, a, two);
        let comp = self.s.m.bin(c, Bin::And, comp, three);
        let mut x = self.s.m.extract(c, r, 0);
        for j in 1..4 {
            let e = self.s.m.extract(c, r, j);
            let jc = self.s.m.i32(j);
            let is = self.s.m.cmp(c, pred::EQ, comp, jc);
            x = self.s.m.select(c, is, e, x);
        }
        x
    }

    fn norm_mantissa_shift(&mut self, q: V, minimum: u32) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let one = self.s.m.i32(1);
        let nonzero = self.s.m.bin(c, Bin::Or, q, one);
        let leading = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[nonzero]);
        let max_shift = self.s.m.i32(8);
        let shift = self.s.m.bin(c, Bin::Sub, max_shift, leading);
        let minimum = self.s.m.i32(minimum);
        self.s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 37, &[shift, minimum])
    }

    /// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes
    /// `0 <= a < d` and `w <= 16`
    /// (provenance: antocorvo3000/SixPort b5bfbcdb7, Antonio Corvino, GPL-3.0-or-later).
    pub(super) fn norm_quotient(&mut self, a: V, w: u32) -> V {
        if w == 1 && crate::emit::opt_norm_first_bit_on() {
            return self.s.m.i32(0);
        }
        if matches!(w, 11 | 12) {
            return self.exact_norm(a, w);
        }
        let c = self.cur;
        let d = (1u64 << w) - 1;
        let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
        let k = |l: &mut Self, v: u64| l.s.m.i32(v as u32);
        let (one, kv) = (k(self, 1), k(self, kk));
        let mut q = self.s.m.bin(c, Bin::Mul, a, kv);
        if r != 1 {
            let (rv, dv) = (k(self, r), k(self, d));
            let t = self.s.m.bin(c, Bin::Mul, a, rv);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            q = self.s.m.bin(c, Bin::Add, q, more);
        }
        let k23 = k(self, 23);
        let shift = if crate::emit::opt_norm_first_bit_on() {
            self.norm_mantissa_shift(q, 0)
        } else {
            let k8 = k(self, 8);
            let top = self.s.m.bin(c, Bin::LShr, q, k8);
            let top = self.s.m.cast(c, Cast::UiToFp, top, self.s.t.f32);
            let top = self.as_int(top);
            let e = self.s.m.bin(c, Bin::LShr, top, k23);
            let bias = k(self, 127 + 15);
            let shift = self.s.m.bin(c, Bin::Sub, e, bias);
            let (zero, b24) = (k(self, 0), k(self, 1 << 24));
            let fits = self.s.m.cmp(c, pred::IULT, q, b24);
            self.s.m.select(c, fits, zero, shift)
        };
        let up = self.s.m.bin(c, Bin::Shl, q, one);
        let up = self.s.m.bin(c, Bin::LShr, up, shift);
        let up = self.s.m.bin(c, Bin::And, up, one);
        let m = self.s.m.bin(c, Bin::LShr, q, shift);
        let m = self.s.m.bin(c, Bin::Add, m, up);
        let f = self.s.m.cast(c, Cast::UiToFp, m, self.s.t.f32);
        let b95 = k(self, 127 - 32);
        let scale = self.s.m.bin(c, Bin::Add, shift, b95);
        let scale = self.s.m.bin(c, Bin::Shl, scale, k23);
        let scale = self.as_float(scale);
        let f = self.s.m.bin(c, Bin::Mul, f, scale);
        self.as_int(f)
    }

    pub(super) fn exact_norm(&mut self, a: V, w: u32) -> V {
        let c = self.cur;
        let d = (1u64 << w) - 1;
        let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
        let k = |l: &mut Self, v: u64| l.s.m.i32(v as u32);
        let (one, zero, dv, k8) = (k(self, 1), k(self, 0), k(self, d), k(self, 8));
        let kv = k(self, kk);
        let mut q = self.s.m.bin(c, Bin::Mul, a, kv);
        let mut rem = a;
        if r != 1 {
            let rv = k(self, r);
            let t = self.s.m.bin(c, Bin::Mul, a, rv);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            q = self.s.m.bin(c, Bin::Add, q, more);
            rem = self.s.m.bin(c, Bin::URem, t, dv);
        }
        let mut bias = k(self, 127 + 23 - 32);
        if kk < 1 << 24 {
            let t = self.s.m.bin(c, Bin::Shl, rem, k8);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            let rest = self.s.m.bin(c, Bin::URem, t, dv);
            let wide = self.s.m.bin(c, Bin::Shl, q, k8);
            let wide = self.s.m.bin(c, Bin::Or, wide, more);
            let limit = k(self, 1 << 24);
            let small = self.s.m.cmp(c, pred::IULT, q, limit);
            q = self.s.m.select(c, small, wide, q);
            rem = self.s.m.select(c, small, rest, rem);
            let b40 = k(self, 127 + 23 - 40);
            bias = self.s.m.select(c, small, b40, bias);
        }
        let shift = if crate::emit::opt_norm_first_bit_on() {
            self.norm_mantissa_shift(q, 1)
        } else {
            let mut shift = one;
            for bit in 25..32 {
                let at = k(self, 1 << bit);
                let ge = self.s.m.cmp(c, pred::IUGE, q, at);
                let add = self.s.m.select(c, ge, one, zero);
                shift = self.s.m.bin(c, Bin::Add, shift, add);
            }
            shift
        };
        let mant = self.s.m.bin(c, Bin::LShr, q, shift);
        let below = self.s.m.bin(c, Bin::Sub, shift, one);
        let half = self.s.m.bin(c, Bin::LShr, q, below);
        let half = self.s.m.bin(c, Bin::And, half, one);
        let low = self.s.m.bin(c, Bin::Shl, one, below);
        let low = self.s.m.bin(c, Bin::Sub, low, one);
        let low = self.s.m.bin(c, Bin::And, q, low);
        let rest = self.s.m.bin(c, Bin::Or, low, rem);
        let sticky = self.s.m.cmp(c, pred::NE, rest, zero);
        let odd = self.s.m.bin(c, Bin::And, mant, one);
        let tie = self.s.m.select(c, sticky, one, odd);
        let up = self.s.m.bin(c, Bin::And, half, tie);
        let mant = self.s.m.bin(c, Bin::Add, mant, up);
        let k24 = k(self, 24);
        let carry = self.s.m.bin(c, Bin::LShr, mant, k24);
        let mant = self.s.m.bin(c, Bin::LShr, mant, carry);
        let e = self.s.m.bin(c, Bin::Add, bias, shift);
        let e = self.s.m.bin(c, Bin::Add, e, carry);
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::Shl, e, k23);
        let fraction = k(self, 0x7F_FFFF);
        let m = self.s.m.bin(c, Bin::And, mant, fraction);
        let bits = self.s.m.bin(c, Bin::Or, e, m);
        let is_zero = self.s.m.cmp(c, pred::EQ, a, zero);
        self.s.m.select(c, is_zero, zero, bits)
    }
}
