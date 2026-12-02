//! The speed passes ([`super::speed`]) on small compute programs: each
//! changes the sites it is for and nothing with it off, and what it makes
//! validates (with dxil.dll, where the tests run on Windows).

use super::speed::{self, BOUNDED_LOOPS, HOIST, NARROW_BARRIER};
use super::*;
use crate::native::{ComputeIo, ResourceType, RootParam, StageIo, UsedResource};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
/// `s_waitcnt lgkmcnt(0)`.
const WAIT_LGKM: u32 = 0xBF8C_C07F;
/// `s_waitcnt_vscnt null, 0`.
const WAIT_VS: u32 = 0xBBFD_0000;
/// `s_load_dwordx4 s[12:15], s[0:1], 0x20`: the UAV of the table.
const LOAD_UAV: [u32; 2] = [0xF408_0300, 0xFA00_0020];
/// `s_mov_b32 s1, 0`: the table's high address dword.
const HIGH: u32 = 0xBE81_0380;

fn store() -> [u32; 2] {
    // buffer_store_dword v1, v0, s[12:15], 0 offen
    [0xE070_1000, (0x80 << 24) | (3 << 16) | (1 << 8)]
}

fn load() -> [u32; 2] {
    // buffer_load_dword v1, v0, s[12:15], 0 offen
    [0xE030_1000, (0x80 << 24) | (3 << 16) | (1 << 8)]
}

/// A compute program of 64 threads reading a table with an SRV and a UAV;
/// what it emits with `passes`, and the sites each pass changed.
fn compute(words: &[u32], passes: u8) -> (Vec<u8>, [u32; 3]) {
    let (shader, sites) = translated(words, passes);
    (shader.dxil, sites)
}

/// [`compute`], with the whole translation.
fn translated(words: &[u32], passes: u8) -> (HostShader, [u32; 3]) {
    let used = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![used(ResourceType::Srv, 0), used(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo { rsrc2: 2, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    speed::take_sites();
    let shader = speed::with(passes, || emit(&c, &native, &p, &st, &io, &res)).unwrap();
    let sites = speed::take_sites();
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap();
    }
    (shader, sites)
}

fn program(parts: &[&[u32]]) -> Vec<u32> {
    let mut w = vec![HIGH];
    w.extend_from_slice(&LOAD_UAV);
    for p in parts {
        w.extend_from_slice(p);
    }
    w.push(S_ENDPGM);
    w
}

/// `s_cbranch_scc1` `back` dwords before the next instruction.
fn branch_back(back: i16) -> u32 {
    0xBF85_0000 | u32::from((-back) as u16)
}

/// A loop of 4 over the UAV: load, store, `s_add_u32 s2, s2, 1`,
/// `s_cmp_lt_u32 s2, 4`, branch back.
fn counted_loop() -> Vec<u32> {
    let mut body = vec![0xBE82_0380]; // s_mov_b32 s2, 0
    body.extend(load());
    body.extend(store());
    body.extend([0x8002_8102, 0xBF0A_8402]); // s_add_u32 s2, s2, 1 ; s_cmp_lt_u32 s2, 4
    // back to the load: 2 + 2 + 1 + 1 dwords before the branch, and itself
    body.push(branch_back(7));
    program(&[&body])
}

#[test]
fn each_pass_is_off_unless_asked_and_changes_nothing_then() {
    let words = counted_loop();
    let (off, sites) = compute(&words, 0);
    assert_eq!(sites, [0; 3]);
    // all of them on: the loop's counter goes, the handle leaves the loop
    let (on, sites) = compute(&words, speed::ALL);
    assert_ne!(off, on);
    assert!(sites[2] == 1 && sites[1] >= 1, "{sites:?}");
}

#[test]
fn a_loop_of_four_loses_its_counter_and_its_handle_moves_out() {
    let words = counted_loop();
    let (off, _) = compute(&words, 0);
    let (bounded, sites) = compute(&words, BOUNDED_LOOPS);
    assert_eq!(sites, [0, 0, 1]);
    assert!(bounded.len() < off.len());
    // With `ResourceHeap` (`SLOT_STRIDES` `rawBufferLoad`), bitcode LICM keeps
    // `Effect::Reads` inside the loop when `HOIST` is off, whereas `HOIST`
    // moves both the handle and the `SLOT_STRIDES` load out of the loop.
    let mut idx_words = words.clone();
    for w in &mut idx_words {
        if *w == 0xE030_1000 {
            *w = 0xE030_2000; // idxen=1 structured load -> emits SLOT_STRIDES rawBufferLoad
        }
    }
    let heap_loop = |passes: u8| {
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 2, threads: [64, 1, 1] }),
            code: idx_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let bytes = crate::dxbc::build(&[]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &mut native).unwrap();
        let st = structure::structure(&p).unwrap();
        speed::take_sites();
        let prev_p9 = TEST_OPT_P9.replace(Some(false));
        let s = speed::with(passes, || emit(&c, &native, &p, &st, &io, &res)).unwrap();
        TEST_OPT_P9.set(prev_p9);
        (s.dxil, speed::take_sites())
    };
    let (h_off, _) = heap_loop(0);
    let (hoisted, sites) = heap_loop(HOIST);
    assert!(sites[1] >= 1 && sites[0] == 0 && sites[2] == 0, "{sites:?}");
    assert_ne!(hoisted, h_off);
}

#[test]
fn the_shared_memory_barrier_loses_its_uav_fence() {
    // a store, the group's shared memory barrier, a load: no UAV fence needed
    let lds = program(&[&store(), &[WAIT_LGKM, S_BARRIER], &load(), &store()]);
    let (off, sites) = compute(&lds, 0);
    assert_eq!(sites, [0; 3]);
    let (on, sites) = compute(&lds, NARROW_BARRIER);
    assert_eq!(sites, [1, 0, 0]);
    assert_ne!(off, on);
    // the memory barrier keeps a fence, for the group: still a change
    let mem = program(&[&store(), &[WAIT_VS, S_BARRIER], &load(), &store()]);
    let (_, sites) = compute(&mem, NARROW_BARRIER);
    assert_eq!(sites, [1, 0, 0]);
}

/// Two console waves (64 threads, waves of 32): each thread sums its SRV
/// dword four times in a counted loop, stores the sum, waits for its stores
/// and meets the group at a barrier, then reads the other wave's sum. On the
/// card, the passes on give what they give off (and what the code means).
#[test]
fn the_passes_compute_what_they_did_without_them_on_the_card() {
    let mut w = vec![HIGH, 0xF408_0200, 0xFA00_0000]; // s_load_dwordx4 s[8:11] (SRV)
    w.extend(LOAD_UAV);
    w.extend([WAIT_LGKM, 0x3402_0082, 0xBE82_0380, 0x7E06_0280]); // v1 = tid*4, s2 = 0, v3 = 0
    w.extend([0xE030_1000, (0x80 << 24) | (2 << 16) | (2 << 8) | 1]); // loop: buffer_load_dword v2, v1, s[8:11]
    w.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    w.extend([0x4A06_0503, 0x8002_8102, 0xBF0A_8402, branch_back(7)]); // v3 += v2, s2 += 1, s2 < 4
    w.extend([0xE070_1000, (0x80 << 24) | (3 << 16) | (3 << 8) | 1]); // buffer_store_dword v3, v1
    w.extend([WAIT_VS, S_BARRIER]);
    w.extend([0x3A08_02FF, 128]); // v4 = v1 ^ 128: the other wave's thread
    w.extend([0xE030_1000, (0x80 << 24) | (3 << 16) | (5 << 8) | 4]); // buffer_load_dword v5, v4 (UAV)
    w.push(0xBF8C_3F70);
    w.extend([0xE070_1000 | 256, (0x80 << 24) | (3 << 16) | (5 << 8) | 1]); // store v5 at 64 + tid
    w.push(S_ENDPGM);
    let (off, _) = translated(&w, 0);
    let (on, sites) = translated(&w, speed::ALL);
    assert!(sites[0] == 1 && sites[2] == 1, "{sites:?}");
    assert_ne!(off.dxil, on.dxil);
    #[cfg(windows)]
    {
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("SKIPPED the_passes_compute_what_they_did_without_them_on_the_card: no host D3D12 device");
            return;
        };
        let data: Vec<u32> = (0..64u32).map(|i| 1000 + 7 * i).collect();
        let want: Vec<u32> = (0..128u32).map(|i| 4 * data[((i % 64) ^ if i >= 64 { 32 } else { 0 }) as usize]).collect();
        for (label, cs) in [("off", off), ("on", on)] {
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0]))],
                        views: &[
                            super::host::View::Buffer { data: &data, stride: super::host::Stride::Raw },
                            super::host::View::RawUav(128),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            assert_eq!(out[0][..128], want[..], "passes {label}");
        }
    }
}
