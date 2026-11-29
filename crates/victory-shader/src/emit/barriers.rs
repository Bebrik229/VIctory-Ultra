//! Which UAV fence each compute `s_barrier` needs ([`super::speed::NARROW_BARRIER`],
//! after maren-halv/VIctory-Fast's `compute_barrier_modes`, d95fd17).
//!
//! Without the pass every barrier of a program that writes a UAV fences UAVs
//! for the whole device (DXIL barrier mode bit 2): on the host each one waits
//! for the group's stores to reach memory every thread of the card sees. The
//! console's barrier fences nothing by itself; its compiler waits for the
//! stores a barrier must publish (`s_waitcnt vscnt`/`vmcnt`, carried on the
//! IR as [`crate::ir::Inst::wait`]). So a barrier needs a UAV fence only when
//! a UAV write is still pending where it stands (written, not yet published
//! by an earlier barrier that fenced) and the code waited for vector memory
//! before it (a barrier preceded only by an `lgkmcnt` wait is the group's
//! shared memory one), and some UAV access can follow it. Where the group's
//! own threads are all that must see the writes (no atomics, no `glc`/`slc`
//! writes, no cache control, no coherent views, not the structure builder),
//! a fence for the group (bit 4) does.

use std::collections::HashMap;

use crate::gfx10::Fields;
use crate::ir::{Inst, Program, wait};
use crate::resource::Site;

/// DXIL barrier mode: UAV fence across the device.
pub(super) const UAV_GLOBAL: u32 = 2;
/// DXIL barrier mode: UAV fence across the group.
pub(super) const UAV_GROUP: u32 = 4;

fn is_cache_op(i: &Inst) -> bool {
    matches!(
        i.name(),
        "buffer_wbl2" | "buffer_gl0_inv" | "buffer_gl1_inv" | "s_gl1_inv" | "s_dcache_wb" | "s_dcache_inv"
    )
}

fn is_uav_write(i: &Inst) -> bool {
    let n = i.name();
    match &i.fields {
        Fields::Image { .. } | Fields::Buffer { .. } => n.contains("store") || n.contains("atomic"),
        Fields::Flat { .. } => n.starts_with("global_") && (n.contains("store") || n.contains("atomic")),
        Fields::Smem { .. } => n.contains("_store_"),
        _ => false,
    }
}

/// A write others than the group may be meant to see.
fn is_global_write(i: &Inst) -> bool {
    if is_cache_op(i) || i.name().contains("atomic") {
        return true;
    }
    match &i.fields {
        Fields::Image { cache, .. }
        | Fields::Buffer { cache, .. }
        | Fields::Flat { cache, .. }
        | Fields::Smem { cache, .. } => cache.glc || cache.slc,
        _ => false,
    }
}

fn is_uav_access(i: &Inst) -> bool {
    is_uav_write(i)
        || is_cache_op(i)
        || match &i.fields {
            Fields::Image { .. } => !matches!(i.name(), "image_get_resinfo" | "image_get_lod"),
            Fields::Buffer { .. } => true,
            Fields::Flat { .. } => i.name().starts_with("global_"),
            Fields::Smem { .. } => i.name().contains("_store_"),
            _ => false,
        }
}

const WRITTEN: u8 = 1;
const WAITED: u8 = 2;
const GLOBAL: u8 = 4;

/// The UAV fence bits (0, [`UAV_GROUP`] or [`UAV_GLOBAL`]) of every
/// `s_barrier` of `p`. `group_scope`: whether a fence for the group can serve
/// (the caller knows the program's coherent views and whether it is the
/// structure builder). `syncs(b)`: whether the barrier of block `b` waits for
/// the whole group on the host (then it publishes what it fences).
pub(super) fn uav_fences(
    p: &Program,
    group_scope: bool,
    syncs: impl Fn(usize) -> bool,
) -> HashMap<Site, u32> {
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let mut out = HashMap::new();
    if !insts().any(|i| i.name() == "s_barrier") {
        return out;
    }
    let n = p.blocks.len();
    // Without any wait in the program the waits say nothing: every pending
    // write is taken to be one the barrier publishes.
    let has_waits = insts().any(|i| i.wait != 0);
    let group_scope = group_scope && !insts().any(|i| is_uav_write(i) && i.name().contains("atomic"));
    let lgkm_only = |i: &Inst| has_waits && i.wait == wait::LGKM;

    // Backward: a UAV access can run after the end of block b.
    let accesses: Vec<bool> = p.blocks.iter().map(|b| b.insts.iter().any(is_uav_access)).collect();
    let mut after = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if !after[b] && p.blocks[b].exit.successors().iter().any(|&s| accesses[s] || after[s]) {
                after[b] = true;
                changed = true;
            }
        }
    }

    // Forward: what is pending at each block's entry.
    let step = |b: usize, mut st: u8, mut record: Option<&mut HashMap<Site, u8>>| -> u8 {
        let publishes = syncs(b);
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if st & WRITTEN != 0 && (inst.wait & (wait::VM | wait::VS) != 0 || is_cache_op(inst)) {
                st |= WAITED;
                if is_cache_op(inst) {
                    st |= GLOBAL;
                }
            }
            if inst.name() == "s_barrier" {
                if let Some(r) = record.as_deref_mut() {
                    r.insert((b, i), st);
                }
                // A barrier that waits for the group and is not the shared
                // memory one fences (and so publishes) every earlier write.
                if publishes && !lgkm_only(inst) {
                    st = 0;
                }
            }
            if is_uav_write(inst) {
                st |= WRITTEN;
                if is_global_write(inst) {
                    st |= GLOBAL;
                }
            }
        }
        st
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let (mut st_in, mut st_out) = (vec![0u8; n], vec![0u8; n]);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            let inn = p.blocks[b].preds.iter().fold(0, |s, &q| s | st_out[q]);
            let o = step(b, inn, None);
            if inn != st_in[b] || o != st_out[b] {
                (st_in[b], st_out[b]) = (inn, o);
                changed = true;
            }
        }
    }
    let mut at = HashMap::new();
    for &b in &order {
        step(b, st_in[b], Some(&mut at));
    }
    for ((b, i), st) in at {
        let inst = &p.blocks[b].insts[i];
        let later = after[b] || p.blocks[b].insts[i + 1..].iter().any(is_uav_access);
        let needs = st & WRITTEN != 0 && later && (st & WAITED != 0 || !lgkm_only(inst));
        let bits = if !needs {
            0
        } else if group_scope && st & GLOBAL == 0 {
            UAV_GROUP
        } else {
            UAV_GLOBAL
        };
        out.insert((b, i), bits);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_BARRIER: u32 = 0xBF8A_0000;
    const S_ENDPGM: u32 = 0xBF81_0000;
    /// `s_waitcnt lgkmcnt(0)`.
    const WAIT_LGKM: u32 = 0xBF8C_C07F;
    /// `s_waitcnt vmcnt(0)`.
    const WAIT_VM: u32 = 0xBF8C_3F70;
    /// `s_waitcnt_vscnt null, 0`.
    const WAIT_VS: u32 = 0xBBFD_0000;
    /// `s_load_dwordx4 s[12:15], s[0:1], 0x20`.
    const LOAD_UAV: [u32; 2] = [0xF408_0300, 0xFA00_0020];

    fn store(glc: bool) -> [u32; 2] {
        // buffer_store_dword v1, v0, s[12:15], 0 offen
        [0xE070_1000 | if glc { 1 << 14 } else { 0 }, (0x80 << 24) | (3 << 16) | (1 << 8)]
    }
    fn load() -> [u32; 2] {
        // buffer_load_dword v2, v0, s[12:15], 0 offen
        [0xE030_1000, (0x80 << 24) | (3 << 16) | (2 << 8)]
    }
    fn atomic() -> [u32; 2] {
        // buffer_atomic_add v1, v0, s[12:15], 0 offen
        [0xE0C8_1000, (0x80 << 24) | (3 << 16) | (1 << 8)]
    }

    fn fences(words: &[u32], group_scope: bool) -> Vec<u32> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 8).unwrap();
        let f = uav_fences(&p, group_scope, |_| true);
        let mut sites: Vec<_> = f.into_iter().collect();
        sites.sort();
        sites.into_iter().map(|(_, bits)| bits).collect()
    }

    fn program(parts: &[&[u32]]) -> Vec<u32> {
        let mut w = LOAD_UAV.to_vec();
        for p in parts {
            w.extend_from_slice(p);
        }
        w.push(S_ENDPGM);
        w
    }

    #[test]
    fn waits_tell_the_shared_memory_barrier_from_the_memory_one() {
        // a store, then the group's shared-memory barrier (lgkmcnt only), then a load
        let lds = program(&[&store(false), &[WAIT_LGKM, S_BARRIER], &load()]);
        assert_eq!(fences(&lds, true), [0]);
        // a store published with vscnt(0): a fence, for the group only
        let mem = program(&[&store(false), &[WAIT_VS, S_BARRIER], &load()]);
        assert_eq!(fences(&mem, true), [UAV_GROUP]);
        assert_eq!(fences(&mem, false), [UAV_GLOBAL]);
        // vmcnt counts too
        let vm = program(&[&store(false), &[WAIT_VM, S_BARRIER], &load()]);
        assert_eq!(fences(&vm, true), [UAV_GROUP]);
    }

    #[test]
    fn no_pending_write_or_no_later_access_needs_no_fence() {
        // the store comes after the barrier
        let before = program(&[&[WAIT_VS, S_BARRIER], &store(false)]);
        assert_eq!(fences(&before, true), [0]);
        // nothing reads or writes UAVs after the barrier
        let last = program(&[&store(false), &[WAIT_VS, S_BARRIER]]);
        assert_eq!(fences(&last, true), [0]);
        // a barrier that fenced publishes: the next one has nothing pending
        let twice = program(&[&store(false), &[WAIT_VS, S_BARRIER], &load(), &[WAIT_VS, S_BARRIER], &load()]);
        assert_eq!(fences(&twice, true), [UAV_GROUP, 0]);
        // ... but the shared-memory one does not: the write is still pending at the second
        let lds_first =
            program(&[&store(false), &[WAIT_LGKM, S_BARRIER], &load(), &[WAIT_VS, S_BARRIER], &load()]);
        assert_eq!(fences(&lds_first, true), [0, UAV_GROUP]);
    }

    #[test]
    fn device_writes_keep_the_device_fence() {
        let glc = program(&[&store(true), &[WAIT_VS, S_BARRIER], &load()]);
        assert_eq!(fences(&glc, true), [UAV_GLOBAL]);
        let atomics = program(&[&atomic(), &[WAIT_VM, S_BARRIER], &load()]);
        assert_eq!(fences(&atomics, true), [UAV_GLOBAL]);
    }

    #[test]
    fn a_program_without_waits_fences_every_pending_write() {
        let bare = program(&[&store(false), &[S_BARRIER], &load()]);
        assert_eq!(fences(&bare, true), [UAV_GROUP]);
    }
}
