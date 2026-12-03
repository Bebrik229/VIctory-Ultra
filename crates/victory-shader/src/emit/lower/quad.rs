//! Pixel/mesh 2x2 quad lane reads (`quadReadLaneAt`, `quadOp`) extracted from
//! `emit/lower.rs`, with `waveActiveBallot` guarding in divergent pixel blocks
//! (`VICTORY_QUAD_BALLOT_GUARD`, default ON unless `"0"`).

use super::*;

/// `VICTORY_QUAD_DIVERGENT=0`: refuses a pixel quad read inside divergent control flow.
/// Default ON unless `"0"`.
pub(super) fn quad_divergent_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUAD_DIVERGENT").is_none_or(|v| v != "0"))
}

/// `VICTORY_QUAD_BALLOT_GUARD=0`: disables the `waveActiveBallot` fallback to `x` for
/// inactive/divergent quad neighbors in pixel shaders. Default ON unless `"0"`.
pub(super) fn quad_ballot_guard_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUAD_BALLOT_GUARD").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant.
    pub(super) fn quad_pick(&mut self, x: V, src: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// Whether a quad-local read takes its lane with the host's quad
    /// operations: in a pixel program always (`VICTORY_PS_QUAD_READS=0` opts out).
    pub(super) fn helpers_read(&self, quad: bool) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        quad
            && self.s.pixel
            && *ON.get_or_init(|| std::env::var_os("VICTORY_PS_QUAD_READS").is_none_or(|v| v != "0"))
    }

    /// `x` of the lane of this lane's quad that `lanes` names for each of
    /// the quad's four, by the host's quad operations, guarded by
    /// `waveActiveBallot` in divergent pixel control flow.
    pub(super) fn quad_read(&mut self, x: V, lanes: [u8; 4]) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let i32t = self.s.t.i32;
        if lanes == [0, 1, 2, 3] {
            return x;
        }
        // One lane for all.
        if lanes.iter().all(|&l| l == lanes[0]) {
            let n = self.s.m.i32(lanes[0].into());
            let r = self
                .s
                .op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, n]);
            return self.quad_read_guarded(x, r, lanes);
        }
        // Else each lane's own, its neighbour across in x (1) or y (2), or
        // the diagonal one (3).
        let across = |i: usize| i as u8 ^ lanes[i];
        let mut r = None;
        for by in 0..4u8 {
            if !(0..4).any(|i| across(i) == by) {
                continue;
            }
            let read = if by == 0 {
                x
            } else {
                // QuadReadAcrossX, Y, Diagonal.
                let kind = self.s.m.i8(by - 1);
                self.s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kind])
            };
            r = Some(match r {
                None => read,
                Some(r) => {
                    let mut here = self.s.m.bool(false);
                    let lane = self.lane_index();
                    let three = self.s.m.i32(3);
                    let at = self.s.m.bin(c, Bin::And, lane, three);
                    for i in (0..4).filter(|&i| across(i) == by) {
                        let k = self.s.m.i32(i as u32);
                        let is = self.s.m.cmp(c, pred::EQ, at, k);
                        here = self.s.m.bin(c, Bin::Or, here, is);
                    }
                    self.s.m.select(c, here, read, r)
                }
            });
        }
        let r = r.unwrap_or(x);
        self.quad_read_guarded(x, r, lanes)
    }

    /// In divergent pixel control flow, keeps `r` only where the quad neighbor
    /// lane it reads is active in `waveActiveBallot(true)`; inactive/divergent
    /// quad neighbors fall back to `x` (0 derivative instead of stale NaNs).
    fn quad_read_guarded(&mut self, x: V, r: V, lanes: [u8; 4]) -> V {
        if !quad_ballot_guard_on()
            || !self.s.pixel
            || all_lane_blocks(self.x.st).is_some_and(|all| all[self.cur_ir])
        {
            return r;
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let host_lane = self
            .s
            .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let (three, one, not3) = (self.s.m.i32(3), self.s.m.i32(1), self.s.m.i32(!3));
        let pattern = lanes
            .iter()
            .enumerate()
            .fold(0u32, |p, (i, &l)| p | u32::from(l) << (2 * i));
        let pattern = self.s.m.i32(pattern);
        let pos = self.s.m.bin(c, Bin::And, host_lane, three);
        let sh = self.s.m.bin(c, Bin::Shl, pos, one);
        let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
        let pick = self.s.m.bin(c, Bin::And, pick, three);
        let base = self.s.m.bin(c, Bin::And, host_lane, not3);
        let src = self.s.m.bin(c, Bin::Or, base, pick);
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let yes = self.s.m.bool(true);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
        let lo = self.s.m.extract(c, ballot, 0);
        let word = if crate::emit::opt_p6b_on()
            && (self.s.wave_size == Some(32) || host_max_wave() == 32)
        {
            lo
        } else {
            let hi = self.s.m.extract(c, ballot, 1);
            let k32 = self.s.m.i32(32);
            let lower = self.s.m.cmp(c, pred::IULT, src, k32);
            self.s.m.select(c, lower, lo, hi)
        };
        let (k31, zero) = (self.s.m.i32(31), self.s.m.i32(0));
        let bit = self.s.m.bin(c, Bin::And, src, k31);
        let shifted = self.s.m.bin(c, Bin::LShr, word, bit);
        let masked = self.s.m.bin(c, Bin::And, shifted, one);
        let ok = self.s.m.cmp(c, pred::NE, masked, zero);
        self.s.m.select(c, ok, r, x)
    }
}
