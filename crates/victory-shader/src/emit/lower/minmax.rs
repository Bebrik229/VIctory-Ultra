//! Float maximum, minimum, NaN test, and median helpers moved out of `emit/lower.rs`
//! to keep `lower.rs` comfortably under the 640 KiB file-size cap.

use super::*;
use crate::emit::bitcode::Module;

/// `VICTORY_MINMAX_NONZERO` (default on unless `0`): when one operand of `v_max_f32` /
/// `v_min_f32` is a constant whose magnitude bits are non-zero, the two operands are
/// never both zero, so DXIL `FMax` / `FMin` is bit-exact without the signed-zero select.
pub(in crate::emit) fn minmax_nonzero_on() -> bool {
    #[cfg(test)]
    if TEST_RDNA.get() == Some(0) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MINMAX_NONZERO").is_none_or(|v| v != "0"))
}

/// `VICTORY_MED3_CLAMP` (default on unless `0`): when two operands of `v_med3_f32` are
/// non-zero, non-denormal, non-NaN constants, `min(max(x, lo), hi)` is bit-exact on
/// every host (including NaN `x`, which `FMax(NaN, lo)` maps to `lo`).
pub(in crate::emit) fn med3_clamp_on() -> bool {
    #[cfg(test)]
    if TEST_RDNA.get() == Some(0) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MED3_CLAMP").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
    /// the compare and select DXIL specifies gives either zero.
    pub(super) fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        if host_rdna() & crate::emit::rdna::MAX_MIN != 0 {
            return r;
        }
        let nonzero =
            |m: &Module, v: V| m.float_k(v).is_some_and(|k| k.to_bits() & 0x7FFF_FFFF != 0);
        if minmax_nonzero_on() && (nonzero(&self.s.m, a) || nonzero(&self.s.m, b)) {
            return r;
        }
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    pub(super) fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        // Between two constants in order: the lower one for a NaN either way.
        if host_rdna() & crate::emit::rdna::MED3 != 0 {
            let k = [a, b, third].map(|x| self.s.m.float_k(x));
            let ordered = match k {
                [None, Some(x), Some(y)] => Some((a, b, third, x, y)),
                [Some(x), None, Some(y)] => Some((b, a, third, x, y)),
                [Some(x), Some(y), None] => Some((third, a, b, x, y)),
                _ => None,
            };
            if let Some((v, p, q, x, y)) = ordered
                && !x.is_nan()
                && !y.is_nan()
                && x != y
            {
                let (low, high) = if x < y { (p, q) } else { (q, p) };
                let t = self.binary(35, v, low);
                return self.binary(36, t, high);
            }
        }
        if med3_clamp_on()
            && let Some(r) = self.med3_clamp(a, b, third)
        {
            return r;
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// Exact clamp form `min(max(x, lo), hi)` when two of the three operands are
    /// normal or infinite constants (no NaN, no zero, no denormal).
    fn med3_clamp(&mut self, a: V, b: V, third: V) -> Option<V> {
        let k = [a, b, third].map(|v| self.s.m.float_k(v).map(f32::to_bits));
        let (x, c1, c2) = match k {
            [None, Some(p), Some(q)] => (a, p, q),
            [Some(p), None, Some(q)] => (b, p, q),
            [Some(p), Some(q), None] => (third, p, q),
            _ => return None,
        };
        let odd = |k: u32| k & 0x7FFF_FFFF > 0x7F80_0000 || k & 0x7F80_0000 == 0;
        if odd(c1) || odd(c2) {
            return None;
        }
        let key = |k: u32| if k & 0x8000_0000 != 0 { !k } else { k | 0x8000_0000 };
        let (lo, hi) = if key(c1) <= key(c2) { (c1, c2) } else { (c2, c1) };
        let (lo, hi) = (self.s.m.f32(lo), self.s.m.f32(hi));
        let t = self.binary(35, x, lo);
        Some(self.binary(36, t, hi))
    }
}
