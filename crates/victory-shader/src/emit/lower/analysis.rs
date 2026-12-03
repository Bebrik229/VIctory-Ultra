//! Control-flow, LDS bounds, program identity, and lane-region analyses extracted from
//! `emit/lower.rs` to stay comfortably below the file-size limit.

use super::*;

/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(super) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(in crate::emit) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if succ[b].is_empty() {
                let mut v = vec![0; words];
                v[b / 64] |= 1 << (b % 64);
                v
            } else {
                full.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if st.wide.contains(&d) && !st.host_wide.contains(&d)
            || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // blocks reachable from the lane branch that do not strictly post-dominate it
        // (a loop latch `d` reached via a back-edge is in its own region: lanes that left
        // the loop do not run `d` again).
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || (pdom[d][b / 64] >> (b % 64) & 1 == 1 && b != d) {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(in crate::emit) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(in crate::emit) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The per-lane branches that close or leave natural loops in `p`.
pub(in crate::emit) fn loop_branches(p: &Program, st: &Structured) -> HashSet<usize> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let succ = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            Exit::Jump(t) => vec![t],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            _ => Vec::new(),
        }
    };
    let mut out = HashSet::new();
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in succ(latch).into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            let mut body = vec![false; n];
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if body[b] {
                    continue;
                }
                body[b] = true;
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
            for b in (0..n).filter(|&b| body[b]) {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else { continue };
                let leaves = !body[taken] || !body[not_taken] || b == latch;
                let per_lane = !st.wide.contains(&b)
                    && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                if leaves && per_lane && st.wave_any.get(b).copied().flatten().is_some() {
                    out.insert(b);
                }
            }
        }
    }
    out
}

/// Facial neural-net (`compute_graph_ops`) and blend-shape normal compute shaders that
/// address shared memory past the size declared in their headers; clamping them to
/// `title_lds_dwords` zeroed their outputs and deformed cutscene faces.
const FACE_PROGRAMS: [&str; 25] = [
    "38a65783327c30b6", "60c4f9d76c3aed89", "3eed5349508763fb", "25c0eac2493ca478",
    "f8425d3c03df62a0", "44679bc29abcf17a", "d603b4c3b6505026", "3931481a3e2ff49f",
    "7031554d409c394f", "e72489e94f2e167a", "e52a6557e730c889", "c41ee78453b1eed8",
    "fcbb2e25040a325b", "24a83bd1f400880f", "6b1ec09dad51d662", "95efe597345a9e17",
    "e45172602f6280b6", "0709e8356abd9082", "e4576c6eca0f8ce3", "6831220e1ed5878f",
    "433e7b2c5496ceea", "7de0f9db96ddd295", "3d65925d7cd4a39a", "7ae4af7c4309b836",
    "e4a7e088c7780ce8",
];

thread_local! {
    /// The 16 hex digits of the container being translated on this thread ([`with_program`]).
    static PROGRAM: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// LDS accesses of that container held to its header's size ([`lds_clamped`]).
    pub(super) static CLAMPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Whether those accesses were in a mesh program ([`lds_clamped_mesh`]).
    pub(super) static CLAMPED_MESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How many LDS accesses of the program being translated on this thread ([`with_program`]) were
/// held to the size its header gives, so far.
pub fn lds_clamped() -> u32 {
    CLAMPED.get()
}

/// Whether the program counted by [`lds_clamped`] is a mesh program.
pub fn lds_clamped_mesh() -> bool {
    CLAMPED_MESH.get()
}

/// Whether [`with_program`] currently names a container on this thread.
pub(in crate::emit) fn has_program() -> bool {
    PROGRAM.with_borrow(|p| !p.is_empty())
}

/// Runs `f` with `hash` (16 hex digits of the container's BLAKE3) as the program being
/// translated, restoring any outer program and counts on return or unwind.
pub fn with_program<T>(hash: &str, f: impl FnOnce() -> T) -> T {
    struct Restore {
        program: String,
        clamped: u32,
        mesh: bool,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            PROGRAM.with_borrow_mut(|p| p.clone_from(&self.program));
            CLAMPED.set(self.clamped);
            CLAMPED_MESH.set(self.mesh);
        }
    }
    let _restore = Restore {
        program: PROGRAM.with_borrow_mut(|p| {
            let outer = p.clone();
            hash.clone_into(p);
            outer
        }),
        clamped: CLAMPED.replace(0),
        mesh: CLAMPED_MESH.replace(false),
    };
    f()
}

pub(super) fn lds_bounds() -> bool {
    !std::env::var("VICTORY_LDS_BOUNDS").is_ok_and(|v| v.trim() == "0") && !lds_bounds_exempt()
}

fn lds_bounds_exempt() -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        let value = std::env::var("VICTORY_LDS_BOUNDS_EXEMPT").ok();
        let (list, ignored) = exempt_list(value.as_deref());
        if !ignored.is_empty() {
            eprintln!(
                "VICTORY_LDS_BOUNDS_EXEMPT: ignored {ignored:?} (each entry is a program's 16 hex \
                 digits, `all`, `1` or `0`)"
            );
        }
        list
    });
    PROGRAM.with_borrow(|p| exempt(list, p))
}

fn exempt_list(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let Some(value) = value.map(str::trim) else {
        return (FACE_PROGRAMS.map(String::from).into(), Vec::new());
    };
    if value == "1" {
        return (FACE_PROGRAMS.map(String::from).into(), Vec::new());
    }
    value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty() && h != "0")
        .partition(|h| h == "all" || (h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())))
}

fn exempt(list: &[String], program: &str) -> bool {
    !program.is_empty()
        && list
            .iter()
            .any(|h| h == "all" || program.eq_ignore_ascii_case(h))
}

/// Reflections and screen-probe compute shaders skipped by wave-wide / approximate fallbacks
/// (`VICTORY_WAVE_WIDE_FALLBACK_SKIP`, unset: [`WIDE_SKIP_DEFAULT`], `0` or empty: none).
const WIDE_SKIP_DEFAULT: [&str; 20] = [
    "068786c4b7e04851", "0ffd3b911e35e7d0", "1069ceb574bc92ca", "34992f2b65a789a5",
    "3c9d23fa83d63d43", "4031c6c05fa7ec48", "441c0b3940ddfa2d", "6547aeeef562cc81",
    "7168dd781ca7efb9", "71883e40620a567a", "780546beec578f2c", "81c535cf85fd9fd5",
    "cdaa46da629ca631", "0f9382de73901605", "5964b734c70b91eb", "be1e7049f0bd75d0",
    "c44697c4f620d86e", "ca91c1392fd098a4", "d5f6125b52723fc9", "f76abe011ea678b3",
];

pub(in crate::emit) fn wide_fallback_skipped() -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| match std::env::var("VICTORY_WAVE_WIDE_FALLBACK_SKIP") {
        Err(_) => WIDE_SKIP_DEFAULT.iter().map(|h| (*h).to_owned()).collect(),
        Ok(v) if v.trim() == "0" => Vec::new(),
        Ok(v) => v
            .split([',', '+'])
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect(),
    });
    !list.is_empty()
        && PROGRAM.with_borrow(|p| !p.is_empty() && list.iter().any(|h| p.starts_with(h.as_str())))
}

pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

pub(in crate::emit) fn set_needs(needs: Vec<usize>) {
    NEEDS.set(needs);
}

pub(super) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// Where a program's constant table starts in its code: where its
/// instructions end, unless a load at a fixed offset reads below that (then
/// at `lowest`, the lowest offset any load or descriptor names).
pub(super) fn code_table_start(
    p: &crate::ir::Program,
    addresses: &[&crate::resource::Address],
    lowest: u32,
) -> u32 {
    let code_end = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|i| i.machine.offset + 4 * i.machine.words.len())
        .max()
        .unwrap_or(0) as u32;
    let fixed_below = addresses.iter().any(|a| a.dynamic.is_none() && a.offset < code_end);
    if fixed_below { lowest } else { lowest.max(code_end & !3) }
}

/// The paired form: scalar values each console lane has its own of in the lowering, a waterfall
/// loop's first-lane reads (the lane's own dword, `resource::Waterfall`) and what scalar code
/// and joins make of them.
pub(super) fn lane_scalars(p: &Program, res: &Resources) -> HashSet<Value> {
    let mut own: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    if own.is_empty() {
        return own;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = own.len();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) && phi.args.iter().any(|a| own.contains(a)) {
                    own.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && inst.reads.iter().any(|r| own.contains(&r.1))
                {
                    own.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if own.len() == before {
            return own;
        }
    }
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` (`super::super::group_sync`).
pub(super) fn meeting_mode() -> u32 {
    if crate::emit::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit.
pub(super) fn lds_meetings(
    p: &crate::ir::Program,
    st: &Structured,
    all: &[bool],
) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. })
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
            {
                continue;
            }
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    if (0..n).any(|r| reads[r] && writes[r]) && !LDS_LOOSE.get() {
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
pub(super) fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether accumulator initialisations are also stored at the start of the program
/// ([`lds_init_hoists`]); `VICTORY_LDS_INIT_HOIST=0` turns it off.
pub(super) fn lds_init_hoist_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_INIT_HOIST").is_none_or(|v| v != "0"))
}

fn accumulator_identity(name: &str) -> Option<u32> {
    Some(match name.replace("_rtn", "").as_str() {
        "ds_min_u32" | "ds_and_b32" => u32::MAX,
        "ds_max_u32" | "ds_add_u32" | "ds_or_b32" | "ds_xor_b32" => 0,
        "ds_min_i32" => 0x7FFF_FFFF,
        "ds_max_i32" => 0x8000_0000,
        _ => return None,
    })
}

/// The LDS dwords (below `dwords`, the program's own) that the program initialises for
/// accumulation, with their starting value: a dword every write to which is a `ds_write_b32`
/// or `ds_write2_b32` of one constant at a constant address, and every atomic on which
/// accumulates with that constant as identity (at least one).
pub(in crate::emit) fn lds_init_hoists(p: &Program, dwords: u32) -> Vec<(u32, u32)> {
    let constant = |insts: &[Inst], i: usize, x: Value| -> Option<u32> {
        let d = insts[..i]
            .iter()
            .rposition(|j| j.writes.iter().any(|w| w.1 == x))?;
        let Fields::Valu(f) = &insts[d].fields else {
            return None;
        };
        let plain = insts[d].name() == "v_mov_b32"
            && f.abs == 0
            && f.neg == 0
            && !f.clamp
            && f.omod == 0
            && f.opsel == 0
            && f.sdwa.is_none()
            && f.dpp.is_none()
            && insts[d + 1..i]
                .iter()
                .all(|j| j.write(Reg::S(EXEC)).is_none() && j.write(Reg::S(EXEC + 1)).is_none());
        if !plain {
            return None;
        }
        match f.src.first()? {
            Operand::Const(c) => crate::resource::inline(*c),
            Operand::Literal(k) => Some(*k),
            _ => None,
        }
    };
    let operand = |insts: &[Inst], i: usize, o: Option<&Operand>| -> Option<u32> {
        let &Operand::Vector { reg, .. } = o? else {
            return None;
        };
        constant(insts, i, insts[i].read(Reg::V(reg))?)
    };
    let mut stores: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    let mut atomics: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for block in &p.blocks {
        let insts = &block.insts;
        for (i, inst) in insts.iter().enumerate() {
            let Fields::Ds {
                addr,
                data,
                offset0,
                offset1,
                gds,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let name = inst.name();
            if *gds
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
                || name.starts_with("ds_read")
            {
                continue;
            }
            let Some(base) = operand(insts, i, addr.as_ref()) else {
                return Vec::new();
            };
            let single = u32::from(*offset0) | u32::from(*offset1) << 8;
            let dword = |bytes: u32| base.wrapping_add(bytes) / 4;
            match name {
                "ds_write_b32" | "ds_write2_b32" => {
                    let at: &[u32] = if name == "ds_write_b32" {
                        &[single]
                    } else {
                        &[u32::from(*offset0) * 4, u32::from(*offset1) * 4]
                    };
                    for (n, &bytes) in at.iter().enumerate() {
                        let Some(k) = operand(insts, i, data.get(n)) else {
                            return Vec::new();
                        };
                        stores.entry(dword(bytes)).or_default().push(k);
                    }
                }
                _ => {
                    let Some(identity) = accumulator_identity(name) else {
                        return Vec::new();
                    };
                    atomics.entry(dword(single)).or_default().push(identity);
                }
            }
        }
    }
    stores
        .into_iter()
        .filter_map(|(dword, values)| {
            let k = values[0];
            let ids = atomics.get(&dword)?;
            (dword < dwords && values.iter().all(|&v| v == k) && ids.iter().all(|&v| v == k))
                .then_some((dword, k))
        })
        .collect()
}

impl<'a> Lower<'a> {
    /// The LDS dwords a compute program initialises for accumulation ([`lds_init_hoists`]),
    /// stored with their starting values by every thread first thing, then a group barrier:
    /// every thread of the group is still here, before any other LDS access.
    pub(super) fn hoist_lds_inits(&mut self) {
        let StageIo::Cs(cs) = self.x.native.io else {
            return;
        };
        if self.s.mesh.is_some() || !lds_init_hoist_on() {
            return;
        }
        let inits = lds_init_hoists(self.x.p, cs.lds_bytes() / 4);
        if inits.is_empty() {
            return;
        }
        let e = self.s.entry;
        let lds = self.s.lds();
        let (slices, slice_dwords) = self.pack.as_ref().map_or((1, 0), |p| (p.k, p.lds));
        for (dword, value) in inits {
            let k = self.s.m.i32(value);
            for s in 0..slices {
                let at = self.s.m.i32(s * slice_dwords + dword);
                let ptr = self.s.m.element(e, lds, at);
                self.s.m.store(e, ptr, k);
            }
        }
        self.group_sync(e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_programs_are_exempt_by_default_and_with_program_restores() {
        let (default_list, ignored) = exempt_list(None);
        assert!(ignored.is_empty());
        assert_eq!(default_list.len(), 25);
        for &face in &FACE_PROGRAMS {
            assert!(exempt(&default_list, face), "{face}");
        }
        assert!(!exempt(&default_list, "0000000000000000"));
        assert!(exempt_list(Some("0")).0.is_empty());
        assert!(exempt_list(Some("")).0.is_empty());
        assert_eq!(exempt_list(Some("1")).0.len(), 25);
        let (custom, bad) = exempt_list(Some("38A65783327C30B6, short, all"));
        assert_eq!(bad, ["short"]);
        assert!(exempt(&custom, "0000000000000000"));

        assert!(!has_program());
        with_program("38a65783327c30b6", || {
            assert!(has_program());
            assert!(!lds_bounds());
            with_program("0000000000000001", || {
                assert!(lds_bounds());
            });
            assert!(!lds_bounds());
        });
        assert!(!has_program());
    }
}
