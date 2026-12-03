//! RDNA2 ISA accuracy fixes (`607d51eb9d`), each enabled by default unless its
//! `VICTORY_*` switch is `"0"`:
//! - `VICTORY_CVT_SATURATE`: `v_cvt_{i32,u32,flr_i32,rpi_i32}_f32` clamp before `FpToUi`/`FpToSi`
//! - `VICTORY_LSHL_ADD_SCC`: `s_lshl{1..4}_add_u32` 33-bit carry in `SCC`
//! - `VICTORY_DIV_FIXUP_ZERO_FIRST`: `v_div_fixup_f32` resolves `0/y` and `x/inf` before `q_nan`
//! - `VICTORY_SCALAR_MINMAX_SCC`: `s_min_{u32,i32}` / `s_max_{u32,i32}` `SCC = Some(first_wins)`

use super::*;

fn scalar_minmax_scc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCALAR_MINMAX_SCC").is_none_or(|v| v != "0"))
}

fn lshl_add_scc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LSHL_ADD_SCC").is_none_or(|v| v != "0"))
}

fn cvt_saturate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CVT_SATURATE").is_none_or(|v| v != "0"))
}

fn div_fixup_zero_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIV_FIXUP_ZERO_FIRST").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    pub(super) fn sop_lshl_add(&mut self, name: &str, a: V, b: V) -> (V, Option<V>) {
        let c = self.cur;
        let n = u32::from(name.as_bytes()[6] - b'0');
        let k = self.s.m.i32(n);
        let t = self.s.m.bin(c, Bin::Shl, a, k);
        let r = self.s.m.bin(c, Bin::Add, t, b);
        let scc = lshl_add_scc().then(|| {
            let (back, z) = (self.s.m.i32(32 - n), self.s.m.i32(0));
            let out = self.s.m.bin(c, Bin::LShr, a, back);
            let shifted_out = self.s.m.cmp(c, pred::NE, out, z);
            let wrapped = self.s.m.cmp(c, pred::IULT, r, t);
            self.s.m.bin(c, Bin::Or, shifted_out, wrapped)
        });
        (r, scc)
    }

    pub(super) fn sop_minmax(&mut self, name: &str, a: V, b: V) -> (V, Option<V>) {
        let c = self.cur;
        let p = match name {
            "s_min_u32" => pred::IULT,
            "s_max_u32" => pred::IUGT,
            "s_min_i32" => pred::SLT,
            _ => pred::SGT,
        };
        let first_wins = self.s.m.cmp(c, p, a, b);
        let scc = if scalar_minmax_scc() {
            Some(first_wins)
        } else {
            None
        };
        (self.s.m.select(c, first_wins, a, b), scc)
    }

    pub(super) fn div_fixup_f32(&mut self, q: V, den: V, num: V) -> V {
        let c = self.cur;
        let (qi, di, ni) = (self.as_int(q), self.as_int(den), self.as_int(num));
        let (ksign, kabs, kinf) = (
            self.s.m.i32(0x8000_0000),
            self.s.m.i32(0x7FFF_FFFF),
            self.s.m.i32(0x7F80_0000),
        );
        let (kqnan_bit, kneg_qnan, zero) = (
            self.s.m.i32(0x0040_0000),
            self.s.m.i32(0xFFC0_0000),
            self.s.m.i32(0),
        );
        let sign = {
            let x = self.s.m.bin(c, Bin::Xor, ni, di);
            self.s.m.bin(c, Bin::And, x, ksign)
        };
        let q_abs = self.s.m.bin(c, Bin::And, qi, kabs);
        let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
        let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
        let q_nan = self.s.m.cmp(c, pred::IUGT, q_abs, kinf);
        let d_nan = self.s.m.cmp(c, pred::IUGT, d_abs, kinf);
        let n_nan = self.s.m.cmp(c, pred::IUGT, n_abs, kinf);
        let d_inf = self.s.m.cmp(c, pred::EQ, d_abs, kinf);
        let n_inf = self.s.m.cmp(c, pred::EQ, n_abs, kinf);
        let d_zero = self.s.m.cmp(c, pred::EQ, d_abs, zero);
        let n_zero = self.s.m.cmp(c, pred::EQ, n_abs, zero);
        let both_inf = self.s.m.bin(c, Bin::And, n_inf, d_inf);
        let both_zero = self.s.m.bin(c, Bin::And, n_zero, d_zero);
        let invalid = self.s.m.bin(c, Bin::Or, both_inf, both_zero);
        let zero_first = div_fixup_zero_first();
        let make_inf = {
            let t = self.s.m.bin(c, Bin::Or, n_inf, d_zero);
            if zero_first {
                t
            } else {
                self.s.m.bin(c, Bin::Or, t, q_nan)
            }
        };
        let make_zero = self.s.m.bin(c, Bin::Or, d_inf, n_zero);
        let signed_q = self.s.m.bin(c, Bin::Or, sign, q_abs);
        let signed_inf = self.s.m.bin(c, Bin::Or, sign, kinf);
        let n_qnan = self.s.m.bin(c, Bin::Or, ni, kqnan_bit);
        let d_qnan = self.s.m.bin(c, Bin::Or, di, kqnan_bit);
        // With `div_fixup_zero_first`, a NaN quotient gives infinity only where
        // no zero case (`0/y`, `x/inf`) comes before it.
        let r = if zero_first {
            self.s.m.select(c, q_nan, signed_inf, signed_q)
        } else {
            signed_q
        };
        let r = self.s.m.select(c, make_zero, sign, r);
        let r = self.s.m.select(c, make_inf, signed_inf, r);
        let r = self.s.m.select(c, invalid, kneg_qnan, r);
        let r = self.s.m.select(c, d_nan, d_qnan, r);
        let r = self.s.m.select(c, n_nan, n_qnan, r);
        self.as_float(r)
    }

    pub(super) fn cvt_int_f32(&mut self, name: &str, mut a: V) -> V {
        let c = self.cur;
        if name == "v_cvt_rpi_i32_f32" {
            let h = self.s.m.f32(0.5f32.to_bits());
            a = self.s.m.bin(c, Bin::Add, a, h);
        }
        if name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32" {
            a = self.unary(27, a);
        }
        let op = if name == "v_cvt_u32_f32" {
            Cast::FpToUi
        } else {
            Cast::FpToSi
        };
        let over = if cvt_saturate() {
            let (low, high, top) = if name == "v_cvt_u32_f32" {
                (0.0f32, 4_294_967_040.0f32, u32::MAX)
            } else {
                (-2_147_483_648.0f32, 2_147_483_520.0f32, i32::MAX as u32)
            };
            let nan = self.is_nan_f32(a);
            let (low, high) = (self.s.m.f32(low.to_bits()), self.s.m.f32(high.to_bits()));
            let over = self.s.m.cmp(c, pred::OGT, a, high);
            let t = self.binary(35, a, low);
            let t = self.binary(36, t, high);
            let zero = self.s.m.f32(0);
            a = self.s.m.select(c, nan, zero, t);
            Some((over, top))
        } else {
            None
        };
        let r = self.s.m.cast(c, op, a, self.s.t.i32);
        match over {
            Some((over, top)) => {
                let top = self.s.m.i32(top);
                self.s.m.select(c, over, top, r)
            }
            None => r,
        }
    }
}
