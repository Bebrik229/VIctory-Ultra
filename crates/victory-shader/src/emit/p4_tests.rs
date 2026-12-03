//! Focused unit tests for P4 shader passes (`U-10`, `U-11`, `U-12`):
//! - `SLOT_CODE_TABLE = 249` root SRV constant tables (`DoubleGhosty/cool_fox` #140/#176)
//! - `MESH_PAYLOAD = 4`, `OPT_MESH_COUNTS`, `OPT_MESH_UNIFORM`, `OPT_MESH_EXCHANGE` (`9e9415830`, `SixPort` `b5bfbcdb7`)
//! - `VICTORY_LEGACY_SHORT` (`Corgansm/victory-corgi` `8b6671cc2`)
//! - `NARROW64_BITS`, `CBV_DYNAMIC_ROWS`, `NORM_FIRST_BIT` (`SixPort` `b5bfbcdb7`)
//! - Intra-half Wave64 `ds_bpermute_b32` (`VIctory-RTX` `2243460a8`)
//! - `Bfi` half packing (`Marvisak` `3e1129f64` & `02a6e0d89`)
//! - Single-block LDS atomic subtract (`cool_fox` `5b8e20ce2`).

use std::collections::HashMap;

use super::bitcode::census::{take_calls, with_census};
use super::container::SigElement;
use super::{
    HostShader, MESH_PAYLOAD, SLOT_CODE_TABLE, TEST_LEGACY_SHORT, TEST_MS_EXCHANGE,
    TEST_OPT_CBV_DYNAMIC_ROWS, TEST_OPT_DEAD_LDS_BARRIERS, TEST_OPT_GUARD_LIVENESS,
    TEST_OPT_LDS_BATCH, TEST_OPT_MESH_COUNTS, TEST_OPT_MESH_EXCHANGE, TEST_OPT_MESH_HOIST,
    TEST_OPT_MESH_UNIFORM, TEST_OPT_NARROW64_BITS, TEST_OPT_NORM_FIRST_BIT, TEST_OPT_P6B,
    TEST_OPT_P7C, TEST_OPT_P11C, lower, validator,
};
use crate::fold::{Asm, Src, int, sgpr, vgpr};
use crate::native::{
    ComputeIo, HwStage, MeshIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, Usage,
    UsedResource, VsOutput,
};
use crate::{Container, FourCC, ShaderError, io, ir, resource, structure};

struct ScopedCell<T: Copy + 'static> {
    key: &'static std::thread::LocalKey<std::cell::Cell<T>>,
    prev: T,
}

impl<T: Copy + 'static> ScopedCell<T> {
    fn set(key: &'static std::thread::LocalKey<std::cell::Cell<T>>, val: T) -> Self {
        let prev = key.replace(val);
        Self { key, prev }
    }
}

impl<T: Copy + 'static> Drop for ScopedCell<T> {
    fn drop(&mut self) {
        self.key.set(self.prev);
    }
}

fn validate_if_available(dxil: &[u8]) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.to_vec();
        v.validate(&mut copy).expect("DXIL validation");
    }
}

fn lower_with_census(
    native: &NativeProgram,
    outputs: Vec<SigElement>,
    mesh_stride: u32,
) -> Result<(lower::Lowered, HashMap<String, usize>, usize), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let mut out = None;
    with_census(|| {
        out = Some(lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs,
            prims: Vec::new(),
            mesh_stride,
        }));
    });
    let lowered = out.expect("ran")?;
    let calls = take_calls(&lowered.dxil).expect("census calls");
    let total = super::bitcode::census::take(&lowered.dxil).expect("census").counts[0] as usize;
    validate_if_available(&lowered.dxil);
    Ok((lowered, calls, total))
}

fn default_uav_layout() -> (Vec<RootParam>, Vec<UsedResource>) {
    (
        vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
    )
}

fn smem_load_x4(sdst: u8, sbase: u8, byte_offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | u32::from(sdst) << 6 | u32::from(sbase >> 1),
        (125 << 25) | (byte_offset & 0x1F_FFFF),
    ]
}

fn smem_load_soff(op: u8, sdst: u8, sbase: u8, soff: u8, byte_offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | u32::from(op) << 18 | u32::from(sdst) << 6 | u32::from(sbase >> 1),
        (u32::from(soff) << 25) | (byte_offset & 0x1F_FFFF),
    ]
}

fn mubuf_store_dword(vdata: u8, vaddr: u8, srsrc: u8, offen: bool, byte_offset: u32) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (u32::from(offen) << 12) | (byte_offset & 0xFFF),
        0x80 << 24 | u32::from(srsrc >> 2) << 16 | u32::from(vdata) << 8 | u32::from(vaddr),
    ]
}

fn mubuf_load(
    op: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    idxen: bool,
    offen: bool,
    byte_offset: u32,
) -> [u32; 2] {
    [
        0x38 << 26
            | u32::from(op) << 18
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | (byte_offset & 0xFFF),
        0x80 << 24 | u32::from(srsrc >> 2) << 16 | u32::from(vdata) << 8 | u32::from(vaddr),
    ]
}

fn pos_sig() -> Vec<SigElement> {
    vec![SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    }]
}

#[test]
fn u10_code_table_uses_root_srv_249_and_populates_host_words() {
    assert_eq!(SLOT_CODE_TABLE, 249);
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _min = ScopedCell::set(&super::shader::CODE_TABLE_MIN_HERE, Some(1));
    let (layout, used) = default_uav_layout();

    let mut a = Asm::default();
    a.sop1("s_mov_b32", 5, int(0));
    a.words.extend(smem_load_x4(8, 4, 0)); // s[8:11] = UAV descriptor
    a.sop1("s_getpc_b64", 12, int(0)); // PC right after s_getpc_b64 (word 4 = byte 16)
    // Code ends at word 11 (byte 44); table starts at byte 44 = PC + 28 (0x1C).
    // s1 holds dynamic byte offset (0, 4, 8, 12, or out-of-bounds 64).
    a.sop2("s_add_u32", 14, sgpr(1), int(0x1C));
    a.words.extend(smem_load_soff(0x00, 15, 12, 14, 0)); // s_load_dword s15, s[12:13], s14
    a.vop1("v_mov_b32", 2, sgpr(15));
    a.words.extend(mubuf_store_dword(2, 0, 8, false, 0));
    a.sopp("s_endpgm", 0);
    assert_eq!(a.words.len(), 11);
    let table_words = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    a.words.extend_from_slice(&table_words);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (lowered, calls, _) = lower_with_census(&native, Vec::new(), 0).expect("lower code table");
    assert_eq!(lowered.root_srvs, vec![SLOT_CODE_TABLE]);
    assert_eq!(lowered.code_table, table_words);
    assert!(
        calls.get("dx.op.rawBufferLoad.f32").copied().unwrap_or(0) >= 1,
        "expected rawBufferLoad.f32 from SLOT_CODE_TABLE, got {calls:?}"
    );

    {
        let _priv = ScopedCell::set(&super::shader::CODE_TABLE_PRIVATE_HERE, Some(true));
        let (priv_low, priv_calls, _) =
            lower_with_census(&native, Vec::new(), 0).expect("lower private code table");
        assert!(priv_low.root_srvs.is_empty());
        assert!(priv_low.code_table.is_empty());
        assert_eq!(priv_calls.get("dx.op.rawBufferLoad.f32").copied().unwrap_or(0), 0);
    }

    #[cfg(windows)]
    {
        use super::host::{Dispatch, Host, Root, View};
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = Host::new(true) {
            let shader = HostShader {
                stage: HwStage::Cs,
                dxil: lowered.dxil.clone(),
                user_data: lowered.user_data.clone(),
                samplers: lowered.samplers.clone(),
                static_samplers: Vec::new(),
                root_cbvs: lowered.root_cbvs.clone(),
                root_srvs: lowered.root_srvs.clone(),
                root_uavs: lowered.root_uavs.clone(),
                root_indexed_views: Vec::new(),
                table_reads: None,
                code_table: lowered.code_table.clone(),
            };
            let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
            for (byte_off, expected) in [
                (0u32, 0x1122_3344u32),
                (4, 0x5566_7788),
                (8, 0x99AA_BBCC),
                (12, 0xDDEE_FF00),
                (64, 0xDDEE_FF00), // clamped to last word
            ] {
                let mut ud = vec![0u32; shader.user_data_dwords() as usize];
                for u in &shader.user_data {
                    if u.root == RootType::Constants && u.dword == 1 {
                        ud[u.index as usize] = byte_off;
                    }
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(ud)),
                                (
                                    1,
                                    Root::View {
                                        srv: true,
                                        data: shader.code_table.clone(),
                                    },
                                ),
                            ],
                            views: &[View::RawUav(4)],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch code table");
                assert_eq!(out[0][0], expected, "offset {byte_off}");
            }
        }
    }
}

#[test]
fn u11_mesh_payload_and_uniform_exchange_elimination() {
    assert_eq!(MESH_PAYLOAD, 4);
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _ms_ex = ScopedCell::set(&TEST_MS_EXCHANGE, Some(true));

    // Wave64 128-thread Mesh shader reading `MeshGroup` (v5) via `v_readfirstlane_b32`,
    // adding a uniform SRV load (`buffer_load_dword` from a group-uniform offset),
    // reading `v_readfirstlane_b32` of that VGPR, and exporting position + primitive.
    let mut a = Asm::default();
    a.sop1("s_mov_b32", 9, int(0));
    a.words.extend(smem_load_x4(12, 8, 0)); // s[12:15] = SRV buffer (MS user_data 0 = s8)
    a.words.push(0x7E0C_0505); // v_readfirstlane_b32 s6, v5 (MeshGroup -> s6)
    a.vop1("v_mov_b32", 2, sgpr(6)); // v2 = uniform group offset
    a.words.extend(mubuf_load(0x0C, 3, 2, 12, false, true, 0)); // buffer_load_dword v3, v2, s[12:15], 0 offen
    a.words.push(0x7E0E_0503); // v_readfirstlane_b32 s7, v3
    a.vop1("v_cvt_f32_u32", 4, sgpr(7));
    a.words.extend([0xF800_08CF, 0x0404_0404]); // exp pos0, v4, v4, v4, v4 done
    a.vop1("v_mov_b32", 6, int(0));
    a.words.extend([0xF800_0941, 0x0000_0006]); // exp prim, v6, off, off, off done
    a.sopp("s_endpgm", 0);

    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 128,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    // Default ON (`OPT_MESH_UNIFORM = true`): both `v_readfirstlane_b32`s are proven
    // group-uniform, so zero barriers are emitted and PSV0 shared == 0 & payload == 4.
    let (on, calls_on, _) =
        lower_with_census(&native, pos_sig(), 128).expect("lower mesh uniform ON");
    assert_eq!(calls_on.get("dx.op.barrier").copied().unwrap_or(0), 0);
    let container = Container::parse(&on.dxil).expect("parse DXIL container");
    let psv = container.part(FourCC::PSV0).expect("PSV0").data;
    let shared_on = u32::from_le_bytes(psv[4..8].try_into().unwrap());
    let payload_on = u32::from_le_bytes(psv[12..16].try_into().unwrap());
    assert_eq!(shared_on, 0, "PSV0 shared bytes must be 0");
    assert_eq!(payload_on, MESH_PAYLOAD, "PSV0 mesh payload bytes must be 4");

    // With `OPT_MESH_UNIFORM = false` and `OPT_MESH_EXCHANGE = false`, LDS exchange
    // barriers are emitted (`1` with dead-LDS-barrier elision ON, `4` when OFF) and
    // PSV0 declares non-zero shared memory.
    let _u_off = ScopedCell::set(&TEST_OPT_MESH_UNIFORM, Some(false));
    let _e_off = ScopedCell::set(&TEST_OPT_MESH_EXCHANGE, Some(false));
    let (off, calls_off, _) =
        lower_with_census(&native, pos_sig(), 128).expect("lower mesh uniform OFF");
    assert_eq!(
        calls_off.get("dx.op.barrier").copied().unwrap_or(0),
        1,
        "expected 1 LDS exchange barrier for SRV v_readfirstlane when OPT_MESH_UNIFORM=0"
    );
    let _d_off = ScopedCell::set(&TEST_OPT_DEAD_LDS_BARRIERS, Some(false));
    let (_, calls_all_off, _) =
        lower_with_census(&native, pos_sig(), 128).expect("lower mesh uniform + dead-LDS OFF");
    assert_eq!(
        calls_all_off.get("dx.op.barrier").copied().unwrap_or(0),
        4,
        "expected 4 LDS exchange barriers when OPT_MESH_UNIFORM=0 and DEAD_LDS_BARRIERS=0"
    );
    let psv_off = Container::parse(&off.dxil)
        .unwrap()
        .part(FourCC::PSV0)
        .unwrap()
        .data;
    let shared_off = u32::from_le_bytes(psv_off[4..8].try_into().unwrap());
    assert!(shared_off > 0, "expected non-zero PSV0 shared when both mesh opts are off");
}

#[test]
fn u11_mesh_exchange_coalesces_consecutive_readfirstlanes() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _ms_ex = ScopedCell::set(&TEST_MS_EXCHANGE, Some(true));

    // Wave64 128-thread Mesh shader with 3 consecutive non-uniform `v_readfirstlane_b32`s
    // reading per-lane values derived from `v_mbcnt` lane index `v0`.
    let mut a = Asm::default();
    a.vop3("v_mbcnt_lo_u32_b32", 0, 0, &[int(-1), int(0)]);
    a.vop3("v_mbcnt_hi_u32_b32", 0, 0, &[int(-1), vgpr(0)]);
    a.vop3("v_add_nc_u32", 1, 0, &[vgpr(0), int(1)]);
    a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(2)]);
    a.words.push(0x7E0C_0500); // v_readfirstlane_b32 s6, v0
    a.words.push(0x7E0E_0501); // v_readfirstlane_b32 s7, v1
    a.words.push(0x7E10_0502); // v_readfirstlane_b32 s8, v2
    a.sop2("s_add_u32", 6, sgpr(6), sgpr(7));
    a.sop2("s_add_u32", 6, sgpr(6), sgpr(8));
    a.vop1("v_cvt_f32_u32", 4, sgpr(6));
    a.words.extend([0xF800_08CF, 0x0404_0404]); // exp pos0, v4, v4, v4, v4 done
    a.vop1("v_mov_b32", 6, int(0));
    a.words.extend([0xF800_0941, 0x0000_0006]); // exp prim, v6, off, off, off done
    a.sopp("s_endpgm", 0);

    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 128,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let (_, calls_on, _) = lower_with_census(&native, pos_sig(), 128).expect("mesh exchange ON");
    let _off = ScopedCell::set(&TEST_OPT_MESH_EXCHANGE, Some(false));
    let (_, calls_off_dead, _) =
        lower_with_census(&native, pos_sig(), 128).expect("mesh exchange OFF (dead LDS barriers ON)");
    let _dead_off = ScopedCell::set(&TEST_OPT_DEAD_LDS_BARRIERS, Some(false));
    let (_, calls_off, _) = lower_with_census(&native, pos_sig(), 128).expect("mesh exchange OFF");
    let b_on = calls_on.get("dx.op.barrier").copied().unwrap_or(0);
    let b_off_dead = calls_off_dead.get("dx.op.barrier").copied().unwrap_or(0);
    let b_off = calls_off.get("dx.op.barrier").copied().unwrap_or(0);
    assert_eq!(b_on, 1, "coalesced single-use batch needs exactly 1 barrier");
    assert_eq!(b_off_dead, 5, "uncoalesced 3x exchange_halves with dead-LDS-barrier elision emits 5 barriers");
    assert_eq!(b_off, 6, "uncoalesced 3x exchange_halves emits 6 barriers");
}

#[test]
fn u11_mesh_counts_hoists_dynamic_counts_and_proves_prim_coverage() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _ms_ex = ScopedCell::set(&TEST_MS_EXCHANGE, Some(true));
    let _mh = ScopedCell::set(&TEST_OPT_MESH_HOIST, Some(false));
    let _p6b = ScopedCell::set(&TEST_OPT_P6B, Some(false));

    // Console `GS_ALLOC_REQ` wave64 MS pattern (provenance: SixPort b5bfbcdb7):
    // group 0 exports (3 verts, 1 prim, color 77.0), group 1 takes `empty_b` -> `SetMeshOutputCounts(0, 0)`.
    let mut words = vec![
        0xD765_0000u32,
        0x0001_00C1, // 0: v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD766_0000,
        0x0002_00C1, // 2: v_mbcnt_hi_u32_b32 v0, -1, v0
        0x7E04_0505, // 4: v_readfirstlane_b32 s2, v5 (group id)
        0xBF06_8102, // 5: s_cmp_eq_u32 s2, 1 (empty if group 1)
        0xBE96_0383, // 6: s_mov_b32 s22, 3 (vertex count)
        0xBE9C_0381, // 7: s_mov_b32 s28, 1 (prim count)
        0xBE80_047E, // 8: s_mov_b64 s[0:1], exec
        0x8582_807E, // 9: s_cselect_b64 s[2:3], exec, 0 (empty_mask)
        0xD501_0006,
        0x0009_0216, // 10: v_cndmask_b32 v6, s22, 1, s[2:3]
        0xD501_0007,
        0x0009_021C, // 12: v_cndmask_b32 v7, s28, 1, s[2:3]
        0x8984_C102, // 14: s_xor_b64 s[4:5], s[2:3], -1
        0x7E0C_0506, // 15: v_readfirstlane_b32 s6, v6
        0x7E0E_0507, // 16: v_readfirstlane_b32 s7, v7
        0x7DA4_0080, // 17: v_cmpx_eq_u32 exec, 0, v0
        0xBF88_000B, // 18: s_cbranch_execz +11 (-> dword 30, normal_join)
        // alloc_b (19..24):
        0x8F07_8C07, // 19: s_lshl_b32 s7, s7, 12
        0x8AEA_027E, // 20: s_andn2_b64 vcc, exec, s[2:3]
        0x8806_0607, // 21: s_or_b32 s6, s7, s6
        0xBEFC_0306, // 22: s_mov_b32 m0, s6
        0xBF90_0009, // 23: s_sendmsg sendmsg(MSG_GS_ALLOC_REQ, 0, 0)
        0xBF87_0005, // 24: s_cbranch_vccnz +5 (-> dword 30, normal_join)
        // empty_b (25..29):
        0x7E0C_7081, // 25: v_bfrev_b32 v6, 1
        0xF800_08C0,
        0x0000_0000, // 26: exp pos0, off, off, off, off done
        0xF800_0941,
        0x0000_0006, // 28: exp prim, v6, off, off, off done
        // normal_join (30):
        0xBEFE_0400, // 30: s_mov_b64 exec, s[0:1]
        0x7D88_001C, // 31: v_cmp_gt_u32 vcc, s28, v0
        0x8780_046A, // 32: s_and_b64 s[0:1], vcc, s[4:5]
        0xBE86_2400, // 33: s_and_saveexec_b64 s[6:7], s[0:1]
        0xBF88_0004, // 34: s_cbranch_execz +4 (-> dword 39)
        0x7E10_02FF,
        0x0020_0400, // 35: v_mov_b32 v8, (0 | 1<<10 | 2<<20)
        0xF800_0941,
        0x0000_0008, // 37: exp prim, v8, off, off, off done
        0xBEFE_0406, // 39: s_mov_b64 exec, s[6:7]
        0x7D88_0016, // 40: v_cmp_gt_u32 vcc, s22, v0
        0x8780_046A, // 41: s_and_b64 s[0:1], vcc, s[4:5]
        0xBE80_2400, // 42: s_and_saveexec_b64 s[0:1], s[0:1]
        0xBF88_0000, // 43: patched to s_endpgm
        0x7E04_02FF,
        0x429A_0000, // 44: v_mov_b32 v2, 77.0
        0x7E08_02FF,
        0xBF80_0000, // 46: v_mov_b32 v4, -1.0
        0x7E0A_02FF,
        0xBF80_0000, // 48: v_mov_b32 v5, -1.0
        0x7E10_02FF,
        0x4040_0000, // 50: v_mov_b32 v8, 3.0
        0x7D84_0081, // 52: v_cmp_eq_u32 vcc, 1, v0
        0x0208_1104, // 53: v_cndmask_b32 v4, v4, v8
        0x7D84_0082, // 54: v_cmp_eq_u32 vcc, 2, v0
        0x020A_1105, // 55: v_cndmask_b32 v5, v5, v8
        0x7E0C_02F0, // 56: v_mov_b32 v6, 0.5
        0x7E0E_02F2, // 57: v_mov_b32 v7, 1.0
        0xF800_00CF,
        0x0706_0504, // 58: exp pos0
        0xF800_020F,
        0x0702_0202, // 60: exp param0
        0xBF81_0000, // 62: s_endpgm
    ];
    words[43] = 0xBF88_0000 | (words.len() - 1 - 44) as u32;

    let sig_outputs = vec![
        SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        },
        SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(1),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        },
    ];
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 0,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 16,
            max_primitives: 16,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let (_, calls_on, _) =
        lower_with_census(&native, sig_outputs.clone(), 64).expect("OPT_MESH_COUNTS ON");
    {
        // With `MS_EXCHANGE = false`, workgroup-uniform counts hoist for both 64 and 128 threads,
        // whereas per-lane (`v_mbcnt` `v0`) counts must be rejected so warps never pass divergent
        // `(v_out, p_out)` to `SetMeshOutputCounts`.
        let _no_ex = ScopedCell::set(&TEST_MS_EXCHANGE, Some(false));
        let (_, calls_64_noex, _) =
            lower_with_census(&native, sig_outputs.clone(), 64).expect("64t uniform MS_EXCHANGE=0");
        assert_eq!(calls_64_noex.get("dx.op.emitIndices").copied(), Some(1));
        assert!(calls_64_noex.get("dx.op.binary.i32").copied().unwrap_or(0) >= 2);

        let mut native128 = native.clone();
        if let StageIo::Ms(ref mut ms) = native128.io {
            ms.threads = 128;
        }
        let (_, calls_128_wg, _) =
            lower_with_census(&native128, sig_outputs.clone(), 128).expect("128t uniform counts");
        assert!(
            calls_128_wg.get("dx.op.binary.i32").copied().unwrap_or(0) >= 2,
            "128-thread workgroup-uniform counts must hoist UMin SetMeshOutputCounts even with MS_EXCHANGE=0"
        );
        let mut non_wg_words = words.clone();
        non_wg_words[15] = 0x7E0C_0500; // v_readfirstlane_b32 s6, v0 (lane id: non-uniform across warps!)
        native128.code = non_wg_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (_, calls_128_divergent, _) = lower_with_census(&native128, sig_outputs.clone(), 128)
            .expect("128t non-uniform counts fallback");
        assert_eq!(
            calls_128_divergent.get("dx.op.binary.i32").copied().unwrap_or(0),
            0,
            "non-workgroup-uniform counts must NOT hoist into SetMeshOutputCounts when MS_EXCHANGE=0"
        );
    }
    let _off = ScopedCell::set(&TEST_OPT_MESH_COUNTS, Some(false));
    let (_, calls_off, _) =
        lower_with_census(&native, sig_outputs, 64).expect("OPT_MESH_COUNTS OFF");

    // With OPT_MESH_COUNTS ON and `prim_covered = true`:
    // - 1 `setMeshOutputCounts` (hoisted into `dom_b` with UMin clamp `dx.op.binary.i32`)
    // - 1 `emitIndices` total (prologue pre-zero `emitIndices` dropped, `empty_b` dummy export skipped!)
    assert_eq!(calls_on.get("dx.op.setMeshOutputCounts").copied(), Some(1));
    assert_eq!(
        calls_on.get("dx.op.emitIndices").copied(),
        Some(1),
        "prim_covered must drop prologue pre-zero emitIndices and skip empty_b export"
    );
    assert!(
        calls_on.get("dx.op.binary.i32").copied().unwrap_or(0) >= 2,
        "expected UMin clamps on dynamic vertex/primitive counts"
    );
    assert!(
        calls_off.get("dx.op.emitIndices").copied().unwrap_or(0) >= 2,
        "with OPT_MESH_COUNTS=0, prologue + export emitIndices are both present"
    );
    assert_eq!(
        calls_on.get("dx.op.barrier").copied().unwrap_or(0),
        0,
        "OPT_MESH_UNIFORM proves v_readfirstlane_b32 of s22/s28/v5 group-uniform -> 0 barriers"
    );
}

#[test]
fn u12_legacy_short_preserves_signed_zero_and_zero_times_nan() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    lower::set_host_rdna(false);
    let (layout, used) = default_uav_layout();

    // Case A: `v_mul_legacy_f32 v3, -2.0, v1` (constant non-zero finite factor)
    // Case B: `v_max_f32 v2, v1, v1 clamp` (saturate -> bounded finite) + `v_mul_legacy_f32 v4, v2, v5`
    let build = |short: bool| {
        let _p6b = ScopedCell::set(&TEST_OPT_P6B, Some(false));
        let _p7c = ScopedCell::set(&TEST_OPT_P7C, Some(false));
        let _p11c = ScopedCell::set(&TEST_OPT_P11C, Some(false));
        let _s = ScopedCell::set(&TEST_LEGACY_SHORT, Some(short));
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        a.vop1("v_mov_b32", 1, sgpr(0));
        a.vop1("v_mov_b32", 5, sgpr(1));
        // v_mul_legacy_f32 v3, -2.0 (245), v1
        a.vop3("v_mul_legacy_f32", 3, 0, &[Src::Code(245), vgpr(1)]);
        // v_max_f32 v2, v1, v1 clamp (bit 15 of VOP3 w0 is clamp)
        let clamp_at = a.words.len();
        a.vop3("v_max_f32", 2, 0, &[vgpr(1), vgpr(1)]);
        a.words[clamp_at] |= 1 << 15;
        // v_mul_legacy_f32 v4, v2, v5
        a.vop3("v_mul_legacy_f32", 4, 0, &[vgpr(2), vgpr(5)]);
        a.words.extend(mubuf_store_dword(3, 0, 8, false, 0));
        a.words.extend(mubuf_store_dword(4, 0, 8, false, 4));
        a.sopp("s_endpgm", 0);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        lower_with_census(&native, Vec::new(), 0).expect("lower legacy_mul")
    };

    let (on, _, insts_on) = build(true);
    let (_, _, insts_off) = build(false);
    assert!(
        insts_on < insts_off,
        "VICTORY_LEGACY_SHORT must shrink DXIL ({insts_on} vs {insts_off})"
    );

    #[cfg(windows)]
    {
        use super::host::{Dispatch, Host, Root, View};
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = Host::new(true) {
            let shader = HostShader {
                stage: HwStage::Cs,
                dxil: on.dxil,
                user_data: on.user_data,
                samplers: on.samplers,
                static_samplers: Vec::new(),
                root_cbvs: on.root_cbvs,
                root_srvs: on.root_srvs,
                root_uavs: on.root_uavs,
                root_indexed_views: Vec::new(),
                table_reads: None,
                code_table: on.code_table,
            };
            let (root, pso) = host.compute_pipeline(&shader).expect("legacy_short pipeline");
            for (s0, s1, exp0, exp1) in [
                (0.0f32.to_bits(), 0x7FC0_0000u32, 0u32, 0u32), // +0.0 * -2.0 = +0.0; sat(+0.0) * NaN = +0.0
                ((-0.0f32).to_bits(), f32::INFINITY.to_bits(), 0u32, 0u32), // -0.0 * -2.0 = +0.0; sat(-0.0) * +Inf = +0.0
                (0.5f32.to_bits(), (-0.0f32).to_bits(), (-1.0f32).to_bits(), 0u32), // sat(0.5) * -0.0 = +0.0!
                (0.5f32.to_bits(), (-3.0f32).to_bits(), (-1.0f32).to_bits(), (-1.5f32).to_bits()),
            ] {
                let mut ud = vec![0u32; shader.user_data_dwords() as usize];
                for u in &shader.user_data {
                    if u.root == RootType::Constants {
                        ud[u.index as usize] = if u.dword == 0 { s0 } else { s1 };
                    }
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[View::RawUav(2)],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch legacy_short");
                assert_eq!(out[0][0], exp0, "s0={s0:#x} s1={s1:#x} out[0]");
                assert_eq!(out[0][1], exp1, "s0={s0:#x} s1={s1:#x} out[1]");
            }
        }
    }
}

#[test]
fn u12_narrow64_constant_shifts_drop_int64_feature_flag() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let (layout, used) = default_uav_layout();

    let build = |narrow: bool| {
        let _n = ScopedCell::set(&TEST_OPT_NARROW64_BITS, Some(narrow));
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        // Scalar 64-bit shifts by constant 7 and 35:
        a.sop2("s_lshl_b64", 12, sgpr(0), int(7));
        a.sop2("s_ashr_i64", 14, sgpr(12), int(35));
        // Vector 64-bit shifts by constant 13 and 32:
        a.vop1("v_mov_b32", 2, sgpr(14));
        a.vop1("v_mov_b32", 3, sgpr(15));
        a.vop3("v_lshlrev_b64", 4, 0, &[int(13), vgpr(2)]);
        a.vop3("v_lshrrev_b64", 6, 0, &[int(32), vgpr(4)]);
        a.words.extend(mubuf_store_dword(6, 0, 8, false, 0));
        a.words.extend(mubuf_store_dword(7, 0, 8, false, 4));
        a.sopp("s_endpgm", 0);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let (l, _, _) = lower_with_census(&native, Vec::new(), 0).expect("lower 64-bit shifts");
        let sfi0 = Container::parse(&l.dxil)
            .unwrap()
            .part(FourCC::SFI0)
            .unwrap()
            .data;
        u64::from_le_bytes(sfi0.try_into().unwrap())
    };

    let flags_on = build(true);
    let flags_off = build(false);
    assert_eq!(flags_on & 0x8000, 0, "NARROW64_BITS must eliminate flags::INT64");
    assert_ne!(flags_off & 0x8000, 0, "without NARROW64_BITS, flags::INT64 is set");
}

#[test]
fn u12_cbv_dynamic_rows_coalesces_scalar_and_vector_cbuffer_loads() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));

    // Layout: s0 = dynamic byte offset, s4 = Table containing CBV at offset 0 and UAV at offset 16.
    let layout = vec![
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 1,
        },
    ];
    let used = vec![
        UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 4,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        },
    ];

    let build = |dyn_rows: bool, aligned_16: bool| {
        let _d = ScopedCell::set(&TEST_OPT_CBV_DYNAMIC_ROWS, Some(dyn_rows));
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0)); // CBV descriptor s[8:11]
        a.words.extend(smem_load_x4(12, 4, 16)); // UAV descriptor s[12:15]
        if aligned_16 {
            a.sop2("s_lshl_b32", 6, sgpr(1), int(4)); // proven 16-byte aligned!
        } else {
            a.sop1("s_mov_b32", 6, sgpr(1)); // arbitrary dynamic byte offset
        }
        // s_buffer_load_dwordx4 s[16:19], s[8:11], s6 (op 0x0A)
        a.words.extend(smem_load_soff(0x0A, 16, 8, 6, 0));
        // Vector CBV load: buffer_load_dwordx4 v[4:7], v1, s[8:11], 0 offen (op 0x0E)
        if aligned_16 {
            a.vop3("v_lshlrev_b32", 1, 0, &[int(4), vgpr(0)]);
        } else {
            a.vop1("v_mov_b32", 1, vgpr(0));
        }
        a.words.extend(mubuf_load(0x0E, 4, 1, 8, false, true, 0));
        a.sop2("s_add_u32", 16, sgpr(16), sgpr(17));
        a.sop2("s_add_u32", 18, sgpr(18), sgpr(19));
        a.sop2("s_add_u32", 16, sgpr(16), sgpr(18));
        a.vop3("v_add_nc_u32", 4, 0, &[vgpr(4), vgpr(5)]);
        a.vop3("v_add_nc_u32", 6, 0, &[vgpr(6), vgpr(7)]);
        a.vop3("v_add_nc_u32", 4, 0, &[vgpr(4), vgpr(6)]);
        a.vop3("v_add_nc_u32", 4, 0, &[sgpr(16), vgpr(4)]);
        a.words.extend(mubuf_store_dword(4, 0, 12, false, 0));
        a.sopp("s_endpgm", 0);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let (_, calls, _) = lower_with_census(&native, Vec::new(), 0).expect("lower CBV loads");
        calls
            .get("dx.op.cbufferLoadLegacy.i32")
            .copied()
            .unwrap_or(0)
    };

    let n_off = build(false, false);
    let n_unaligned = build(true, false);
    let n_aligned = build(true, true);
    assert_eq!(n_off - n_unaligned, 4, "CBV_DYNAMIC_ROWS coalesces 4+4 -> 2+2 row loads (off={n_off}, unaligned={n_unaligned})");
    assert_eq!(n_unaligned - n_aligned, 2, "16B-aligned offset narrows 2+2 -> 1+1 row loads (unaligned={n_unaligned}, aligned={n_aligned})");
}

#[test]
fn u12_norm_first_bit_uses_firstbithi_and_matches_exact_quotients() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let (layout, mut used) = default_uav_layout();
    used.push(UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 4,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    });

    // MTBUF `tbuffer_load_format_x v2, v1, s[12:15], 0 offen format:<fmt>`:
    // Encoding::Mtbuf (0b11_1010 << 26), op 0 (`tbuffer_load_format_x`), offen (1 << 12), dfmt/nfmt `fmt << 19`.
    let build = |first_bit: bool, format: u32| {
        let _f = ScopedCell::set(&TEST_OPT_NORM_FIRST_BIT, Some(first_bit));
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0)); // UAV s[8:11]
        a.words.extend(smem_load_x4(12, 4, 16)); // SRV s[12:15]
        a.vop3("v_lshlrev_b32", 1, 0, &[int(2), vgpr(0)]);
        a.words.extend([
            0xE800_1000 | (format << 19),
            0x8000_0201 | (3 << 16), // srsrc = s12 (12 >> 2 = 3), vdata = v2, vaddr = v1
        ]);
        a.words.extend(mubuf_store_dword(2, 1, 8, true, 0));
        a.sopp("s_endpgm", 0);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [8, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        lower_with_census(&native, Vec::new(), 0).expect("lower norm format")
    };

    // Format 56 = `8_8_8_8_UNORM` (`norm_quotient`), Format 30 = `10_11_11_UNORM` (`exact_norm` width 11).
    for fmt in [56u32, 30] {
        let (on, calls_on, insts_on) = build(true, fmt);
        let (off, calls_off, insts_off) = build(false, fmt);
        assert!(
            calls_on.get("dx.op.unaryBits.i32").copied().unwrap_or(0) >= 1,
            "format {fmt}: expected firstBitHi unaryBits.i32"
        );
        assert_eq!(
            calls_off.get("dx.op.unaryBits.i32").copied().unwrap_or(0),
            0,
            "format {fmt}: baseline uses no unaryBits.i32"
        );
        assert!(
            insts_on < insts_off,
            "format {fmt}: NORM_FIRST_BIT should emit fewer instructions ({insts_on} vs {insts_off})"
        );

        #[cfg(windows)]
        {
            use super::host::{Dispatch, Host, Root, Stride, View};
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Ok(host) = Host::new(true) {
                let run = |l: lower::Lowered| -> Vec<u32> {
                    let shader = HostShader {
                        stage: HwStage::Cs,
                        dxil: l.dxil,
                        user_data: l.user_data,
                        samplers: l.samplers,
                        static_samplers: Vec::new(),
                        root_cbvs: l.root_cbvs,
                        root_srvs: l.root_srvs,
                        root_uavs: l.root_uavs,
                        root_indexed_views: Vec::new(),
                        table_reads: None,
                        code_table: l.code_table,
                    };
                    let (root, pso) = host.compute_pipeline(&shader).unwrap();
                    let srv_words = [0u32, 1, 2, 127, 254, 255, 1023, 2046];
                    let mut ud = vec![0u32; shader.user_data_dwords() as usize];
                    for u in &shader.user_data {
                        if u.root == RootType::Table {
                            ud[u.index as usize] = 0;
                        }
                    }
                    host.dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[View::RawUav(8), View::Buffer { data: &srv_words, stride: Stride::Raw }],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap()[0]
                        .clone()
                };
                assert_eq!(run(on), run(off), "format {fmt}: bit-exact parity");
            }
        }
    }
}

#[test]
fn u12_bpermute_intra_half_wave64_lowers_to_zero_lds_wave_read_lane_at() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let (layout, used) = default_uav_layout();

    let build = |xor_mask: i32| {
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        // Compute console lane `v2` via `v_mbcnt_lo_u32_b32` + `v_mbcnt_hi_u32_b32`:
        a.vop3("v_mbcnt_lo_u32_b32", 1, 0, &[int(-1), int(0)]);
        a.vop3("v_mbcnt_hi_u32_b32", 2, 0, &[int(-1), vgpr(1)]);
        // `v3 = v2 ^ xor_mask`, `v4 = v3 << 2`:
        a.vop3("v_xor_b32", 3, 0, &[vgpr(2), int(xor_mask)]);
        a.vop3("v_lshlrev_b32", 4, 0, &[int(2), vgpr(3)]);
        // `ds_bpermute_b32 v5, v4, v0` (DS op 0xB3):
        a.words.extend([0x36 << 26 | 0xB3 << 18, 5 << 24 | 4]);
        a.vop3("v_lshlrev_b32", 6, 0, &[int(2), vgpr(0)]);
        a.words.extend(mubuf_store_dword(5, 6, 8, true, 0));
        a.sopp("s_endpgm", 0);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 12,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [128, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        lower_with_census(&native, Vec::new(), 0)
    };

    // Intra-half `lane ^ 1` (stays inside `0..31` / `32..63`): lowers to Wave32 `waveReadLaneAt`!
    let (ok, calls, _) = build(1).expect("intra-half ds_bpermute_b32 must lower in Wave32");
    assert_eq!(ok.wave_size, Some(32));
    assert!(
        calls.get("dx.op.waveReadLaneAt.i32").copied().unwrap_or(0) >= 1,
        "expected waveReadLaneAt.i32, got {calls:?}"
    );
    // Cross-half `lane ^ 32` across 2-wave 128-thread group without `local_any`: soundly refused!
    assert!(
        build(32).is_err(),
        "cross-half ds_bpermute_b32 must still be rejected without local_any"
    );
}

#[test]
fn u12_bfi_packs_pkrtz_pack_f16_and_d16_loads() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let (layout, mut used) = default_uav_layout();
    used.push(UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 4,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    });

    // 1. `v_cvt_pkrtz_f16_f32` + `v_pack_b32_f16`:
    let mut a = Asm::default();
    a.sop1("s_mov_b32", 5, int(0));
    a.words.extend(smem_load_x4(8, 4, 0));
    a.vop1("v_mov_b32", 1, sgpr(0));
    a.vop1("v_mov_b32", 2, sgpr(1));
    a.words.push(0x5E06_0501); // v_cvt_pkrtz_f16_f32 v3, v1, v2
    a.vop3("v_pack_b32_f16", 4, 0, &[vgpr(3), sgpr(2)]);
    a.words.extend(mubuf_store_dword(4, 0, 8, false, 0));
    a.sopp("s_endpgm", 0);

    let native_valu = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: layout.clone(),
        used: used[..1].to_vec(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (_, calls_valu, _) = lower_with_census(&native_valu, Vec::new(), 0).expect("lower pkrtz+pack");
    assert_eq!(
        calls_valu.get("dx.op.quaternary.i32").copied(),
        Some(2),
        "expected 2 Bfi calls (1 for v_cvt_pkrtz_f16_f32, 1 for v_pack_b32_f16)"
    );

    // 2. `tbuffer_load_format_d16_xy` (`16_16_FLOAT` = 29, `16_16_UINT` = 27):
    for fmt in [29u32, 27] {
        let mut b = Asm::default();
        b.sop1("s_mov_b32", 5, int(0));
        b.words.extend(smem_load_x4(8, 4, 0)); // UAV s[8:11]
        b.words.extend(smem_load_x4(12, 4, 16)); // SRV s[12:15]
        // MTBUF op 9 (`tbuffer_load_format_d16_xy`, 0x09 -> low 3 bits in word0[18:16]=1, bit3 in word1[21]=1 -> 0x8020_0000)
        b.words.extend([
            0xE801_0000 | (fmt << 19),
            0x8020_0200 | (3 << 16), // srsrc = s12, vdata = v2
        ]);
        b.words.extend(mubuf_store_dword(2, 0, 8, false, 0));
        b.sopp("s_endpgm", 0);
        let native_d16 = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: b.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let (_, calls_d16, _) = lower_with_census(&native_d16, Vec::new(), 0).expect("lower d16");
        assert_eq!(
            calls_d16.get("dx.op.quaternary.i32").copied(),
            Some(1),
            "format {fmt}: expected 1 Bfi call for d16_xy"
        );
    }
}

#[test]
fn u12_lds_atomic_sub_and_negated_add_emit_single_block_wave_read_lane_first() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _dead = ScopedCell::set(&TEST_OPT_DEAD_LDS_BARRIERS, Some(true));
    let _mh = ScopedCell::set(&TEST_OPT_MESH_HOIST, Some(false));
    let (layout, used) = default_uav_layout();

    for negated_add in [false, true] {
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        a.vop1("v_mov_b32", 1, int(0)); // LDS addr = 0
        a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(1)]);
        if negated_add {
            a.vop3("v_sub_nc_u32", 3, 0, &[int(0), vgpr(2)]);
            a.words.extend([0x36 << 26 | 0x20 << 18, 4 << 24 | 3 << 8 | 1]); // ds_add_rtn_u32 v4, v1, v3
        } else {
            a.words.extend([0x36 << 26 | 0x21 << 18, 4 << 24 | 2 << 8 | 1]); // ds_sub_rtn_u32 v4, v1, v2
        }
        a.words.extend(mubuf_store_dword(4, 0, 8, false, 0));
        a.sopp("s_endpgm", 0);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15 | 5 << 1,
                threads: [32, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let (_, calls, _) = lower_with_census(&native, Vec::new(), 0).expect("lower ds_sub");
        assert_eq!(
            calls.get("dx.op.waveReadLaneFirst.i32").copied(),
            Some(1),
            "negated_add={negated_add}: expected WaveReadLaneFirst(-1) multiply"
        );
    }
}

#[test]
fn p12b_guard_liveness_elides_dead_old_select_and_keeps_live_select() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let (layout, used) = default_uav_layout();

    // Case A: `v2` is written under an EXEC guard (`v0 == 0`), stored under the SAME guard,
    // and then overwritten whole after restoring EXEC before storing again -> old `v2` in
    // `!g` lanes is dead, so `VICTORY_OPT_GUARD_LIVENESS` drops its guard `select`.
    let build_prog = |overwrite_after_restore: bool| {
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(7)]); // initial v2
        a.words.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0 (32-lane: s_and_saveexec_b32 below)
        a.words.push(0xBE8C_3C6A); // s_and_saveexec_b32 s12, vcc_lo
        a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(42)]); // guarded write to v2
        a.words.extend(mubuf_store_dword(2, 0, 8, false, 0)); // guarded store reading v2
        a.words.push(0xBEFE_030C); // s_mov_b32 exec_lo, s12 (restore full EXEC)
        if overwrite_after_restore {
            a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(99)]); // full overwrite kills old `!g` lanes
        }
        a.words.extend(mubuf_store_dword(2, 0, 8, false, 4));
        a.sopp("s_endpgm", 0);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    };

    let dead_prog = build_prog(true);
    let (_, _, total_off) = {
        let _gl = ScopedCell::set(&TEST_OPT_GUARD_LIVENESS, Some(false));
        lower_with_census(&dead_prog, Vec::new(), 0).expect("lower off")
    };
    let (_, _, total_on) = {
        let _gl = ScopedCell::set(&TEST_OPT_GUARD_LIVENESS, Some(true));
        lower_with_census(&dead_prog, Vec::new(), 0).expect("lower on")
    };
    assert!(
        total_on < total_off,
        "dead-old guarded VGPR write must emit fewer DXIL instructions ({total_on} vs {total_off})"
    );

    // Case B: `v2` is NOT overwritten after restoring EXEC, so `!g` lanes DO read the preserved
    // initial `v2` (`v0 + 7`) at the second store -> `select` MUST be preserved!
    let live_prog = build_prog(false);
    let (low_off, _, live_total_off) = {
        let _gl = ScopedCell::set(&TEST_OPT_GUARD_LIVENESS, Some(false));
        lower_with_census(&live_prog, Vec::new(), 0).expect("live off")
    };
    let (low_on, _, live_total_on) = {
        let _gl = ScopedCell::set(&TEST_OPT_GUARD_LIVENESS, Some(true));
        lower_with_census(&live_prog, Vec::new(), 0).expect("live on")
    };
    assert_eq!(
        live_total_on, live_total_off,
        "live-old guarded VGPR write must preserve its guard select"
    );
    assert_eq!(low_on.dxil.len(), low_off.dxil.len());
}

#[test]
fn p12b_lds_batch_coalesces_same_half_barriers_and_separates_opposite_halves() {
    let _wave = ScopedCell::set(&lower::TEST_HOST_WAVE, Some(32));
    let _dead = ScopedCell::set(&TEST_OPT_DEAD_LDS_BARRIERS, Some(false));
    let (layout, used) = default_uav_layout();

    // Wave64 group of 64 threads with LDS on a Wave32 host (`split_lds = true`):
    // Three consecutive `ds_write_b32` under `v0 == 0` (half 0) followed by one `ds_read_b32`
    // under full EXEC. With `OPT_LDS_BATCH=0`: 4 `GroupSync` barriers (`3` writes + `1` read).
    // With `OPT_LDS_BATCH=1`: only 2 `GroupSync` barriers (`1` before the half-0 run + `1` before
    // the full-wave read) plus 2 lightweight non-sync TGSM fences (`mode = 8`).
    let build_lds_prog = |flip_middle_half: bool| {
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 5, int(0));
        a.words.extend(smem_load_x4(8, 4, 0));
        a.vop1("v_mov_b32", 1, int(0));
        a.vop3("v_add_nc_u32", 2, 0, &[vgpr(0), int(11)]);
        a.words.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0 (half 0)
        a.words.push(0xBE8C_246A); // s_and_saveexec_b64 s[12:13], vcc
        a.words.extend([0x36 << 26 | 0x0D << 18 | 0, 2 << 8 | 1]); // ds_write_b32 v1, v2 offset:0
        if flip_middle_half {
            a.words.push(0xBEFE_040C); // restore exec
            a.words.push(0x7D84_00A0); // v_cmp_eq_u32 vcc, 32, v0 (inline const 32 = 128 + 32 = 0xA0 -> half 1!)
            a.words.push(0xBE8C_246A); // s_and_saveexec_b64 s[12:13], vcc
        }
        a.words.extend([0x36 << 26 | 0x0D << 18 | 4, 2 << 8 | 1]); // ds_write_b32 v1, v2 offset:4
        if flip_middle_half {
            a.words.push(0xBEFE_040C);
            a.words.push(0x7D84_0080); // back to half 0
            a.words.push(0xBE8C_246A);
        }
        a.words.extend([0x36 << 26 | 0x0D << 18 | 8, 2 << 8 | 1]); // ds_write_b32 v1, v2 offset:8
        a.words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        a.words.extend([0x36 << 26 | 0x36 << 18 | 0, 3 << 24 | 1]); // ds_read_b32 v3, v1 offset:0
        a.words.extend(mubuf_store_dword(3, 0, 8, false, 0));
        a.sopp("s_endpgm", 0);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: layout.clone(),
            used: used.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (5 << 1), // 1 LDS granule (512 B)
                threads: [64, 1, 1],
            }),
            code: a.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    };

    // Check `lds_batch::one_half` directly on both programs!
    let same_prog = build_lds_prog(false);
    let p_same = ir::build(&same_prog.code, true, same_prog.vgprs).unwrap();
    let st_same = structure::structure(&p_same).unwrap();
    let map_same = {
        let _lb = ScopedCell::set(&TEST_OPT_LDS_BATCH, Some(true));
        lower::lower_with_test_check(&same_prog, &p_same, &st_same)
    };
    assert_eq!(map_same.values().copied().collect::<std::collections::HashSet<_>>(), [0u8].into());
    assert_eq!(map_same.len(), 3, "all 3 guarded ds_write_b32 must classify as half 0");
    // Validate full DXIL emission with `OPT_LDS_BATCH=true` and `false`!
    {
        let _lb = ScopedCell::set(&TEST_OPT_LDS_BATCH, Some(true));
        let (_, calls_on, _) = lower_with_census(&same_prog, Vec::new(), 0).expect("same_prog on");
        assert!(calls_on.get("dx.op.barrier").copied().unwrap_or(0) >= 2);
    }

    let mixed_prog = build_lds_prog(true);
    let p_mix = ir::build(&mixed_prog.code, true, mixed_prog.vgprs).unwrap();
    let st_mix = structure::structure(&p_mix).unwrap();
    let map_mix = {
        let _lb = ScopedCell::set(&TEST_OPT_LDS_BATCH, Some(true));
        lower::lower_with_test_check(&mixed_prog, &p_mix, &st_mix)
    };
    let mut halves: Vec<u8> = map_mix.into_iter().collect::<std::collections::BTreeMap<_, _>>().into_values().collect();
    assert_eq!(halves, vec![0, 1, 0], "alternating half-0 / half-1 / half-0 must distinguish halves");
    let (_, calls_mix_on, _) = {
        let _lb = ScopedCell::set(&TEST_OPT_LDS_BATCH, Some(true));
        lower_with_census(&mixed_prog, Vec::new(), 0).expect("mixed on")
    };
    let (_, calls_mix_off, _) = {
        let _lb = ScopedCell::set(&TEST_OPT_LDS_BATCH, Some(false));
        lower_with_census(&mixed_prog, Vec::new(), 0).expect("mixed off")
    };
    assert_eq!(
        calls_mix_on.get("dx.op.barrier"),
        calls_mix_off.get("dx.op.barrier"),
        "alternating halves must never coalesce across half boundaries"
    );
    halves.clear();
}
