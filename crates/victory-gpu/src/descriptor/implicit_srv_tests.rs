use super::*;
use crate::object::{S_OK, This, guid, slot};
use std::mem::size_of;
use windows::core::s;

const RESOURCE_IID: crate::object::Iid = guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);

struct Guest(This);

impl Drop for Guest {
    fn drop(&mut self) {
        let release: extern "system" fn(This) -> u32 = slot(self.0, 0x10);
        release(self.0);
    }
}

fn title(desc: D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Guest {
    // Guest's resource and heap descriptions are repr(C) native layouts.
    assert_eq!(
        size_of::<crate::resource::ResourceDesc>(),
        size_of::<D3D12_RESOURCE_DESC>()
    );
    assert_eq!(
        size_of::<crate::resource::HeapProperties>(),
        size_of::<D3D12_HEAP_PROPERTIES>()
    );
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut resource = std::ptr::null();
    assert_eq!(
        crate::resource::create_committed(
            std::ptr::null(),
            (&raw const heap).cast(),
            0,
            (&raw const desc).cast(),
            state.0 as u32,
            std::ptr::null(),
            &RESOURCE_IID,
            &mut resource,
        ),
        S_OK
    );
    Guest(resource)
}

#[test]
fn implicit_srgb_shape_and_legality_are_bounded() {
    let shape = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 8,
        Height: 8,
        DepthOrArraySize: 4,
        MipLevels: 3,
        Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let view = implicit_srgb_srv(Some(29), &shape).unwrap();
    assert_eq!(view.Format, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    assert_eq!(
        view.Shader4ComponentMapping,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    );
    assert_eq!(view.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
    let array = unsafe { view.Anonymous.Texture2DArray };
    assert_eq!(
        (
            array.MostDetailedMip,
            array.MipLevels,
            array.FirstArraySlice,
            array.ArraySize
        ),
        (0, 3, 0, 4)
    );
    let one = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        Height: 1,
        ..shape
    };
    let view = implicit_srgb_srv(Some(29), &one).unwrap();
    assert_eq!(view.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE1DARRAY);
    let array = unsafe { view.Anonymous.Texture1DArray };
    assert_eq!((array.MipLevels, array.ArraySize), (3, 4));
    let three = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        ..shape
    };
    let view = implicit_srgb_srv(Some(29), &three).unwrap();
    assert_eq!(view.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE3D);
    assert_eq!(unsafe { view.Anonymous.Texture3D }.MipLevels, 3);
    let single = D3D12_RESOURCE_DESC {
        DepthOrArraySize: 1,
        ..shape
    };
    assert_eq!(
        implicit_srgb_srv(Some(29), &single).unwrap().ViewDimension,
        D3D12_SRV_DIMENSION_TEXTURE2D
    );

    // A typeless/default depth request cannot become a typed D32_FLOAT SRV.
    for candidate in [None, Some(40), Some(27), Some(28)] {
        assert!(implicit_srgb_srv(candidate, &shape).is_none());
    }
    let wrong_family = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ..shape
    };
    assert!(implicit_srgb_srv(Some(29), &wrong_family).is_none());
    let denied = D3D12_RESOURCE_DESC {
        Flags: shape.Flags | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
        ..shape
    };
    assert!(implicit_srgb_srv(Some(29), &denied).is_none());
    let no_uav = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..shape
    };
    assert!(implicit_srgb_srv(Some(29), &no_uav).is_none());
    let msaa = D3D12_RESOURCE_DESC {
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 4,
            Quality: 0,
        },
        ..shape
    };
    assert!(implicit_srgb_srv(Some(29), &msaa).is_none());
}

#[test]
fn implicit_depth_stays_rejected_by_production_view_path() {
    let Some(_) = host() else {
        eprintln!("skipped: no D3D12 host device");
        return;
    };
    let depth = title(
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_D32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let texture = crate::resource::host_resource(depth.0).unwrap();
    assert_eq!(
        unsafe { texture.GetDesc() }.Format,
        DXGI_FORMAT_R32_TYPELESS
    );
    let views = HostHeap::new(false, 1).unwrap();
    assert!(make_twinned(&View::Shader(depth.0 as usize, None), views.at(0), None).is_none());
}

#[test]
fn implicit_srgb_srv_of_uav_capable_texture_matches_explicit_view_at_both_mips() {
    let Some(host) = host() else {
        eprintln!("skipped: no D3D12 host device");
        return;
    };
    let image = title(
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 2,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let texture = crate::resource::host_resource(image.0).expect("host texture");
    assert_eq!(
        unsafe { texture.GetDesc() }.Format,
        DXGI_FORMAT_R8G8B8A8_TYPELESS
    );
    let explicit = View::Shader(
        image.0 as usize,
        Some([
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB.0 as u32,
            D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            0,
            0,
            2,
            0,
            0,
            0,
            0,
        ]),
    );
    let implicit = View::Shader(image.0 as usize, None);
    let views = HostHeap::new(false, 2).expect("host SRV heap");
    views.make_at(0, &explicit);
    views.make_at(1, &implicit);

    const SHADER: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=2)), UAV(u0)"
Texture2D<float4> named_view : register(t0);
Texture2D<float4> default_view : register(t1);
RWByteAddressBuffer output_words : register(u0);
[RootSignature(RS)]
[numthreads(1,1,1)]
void main() {
    uint width, height, levels;
    default_view.GetDimensions(0, width, height, levels);
    output_words.Store4(0, asuint(float4(
        named_view.Load(int3(0,0,0)).r,
        default_view.Load(int3(0,0,0)).r,
        named_view.Load(int3(0,0,1)).r,
        default_view.Load(int3(0,0,1)).r)));
    output_words.Store(16, levels);
}
"#;
    let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1")).unwrap();
    // SAFETY: plain pipeline creation; root signature is embedded in shader.
    let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
        let root = host.device.CreateRootSignature(0, &code).unwrap();
        let pso = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    let output = host.uav_buffer(256).unwrap();
    let readback = host.read_back_buffer(256).unwrap();
    let list = host.new_list().unwrap();
    // Host texture is authoritative for render-target/UAV resources; no CPU
    // guest-memory upload occurs. Clear distinct mip colors through sRGB RTVs.
    // SAFETY: live texture, views and open list.
    unsafe {
        for (mip, color) in [[0.25, 0.0, 0.0, 1.0], [0.75, 0.0, 0.0, 1.0]]
            .into_iter()
            .enumerate()
        {
            let rtv = host.rtv(
                Some(texture),
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_RTV {
                            MipSlice: mip as u32,
                            PlaneSlice: 0,
                        },
                    },
                }),
            );
            list.list.ClearRenderTargetView(rtv, &color, None);
        }
        list.list.ResourceBarrier(&[crate::host::transition(
            texture,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        list.list.SetDescriptorHeaps(&[Some(views.heap.clone())]);
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list
            .SetComputeRootDescriptorTable(0, views.heap.GetGPUDescriptorHandleForHeapStart());
        list.list
            .SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[crate::host::transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list.CopyBufferRegion(&readback, 0, &output, 0, 20);
    }
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: queue execution waited, and readback holds at least 20 bytes.
    let words = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE { Begin: 0, End: 20 }),
                Some(&mut mapped),
            )
            .unwrap();
        let words = mapped.cast::<[u32; 5]>().read_unaligned();
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        words
    };
    let samples = [words[0], words[1], words[2], words[3]].map(f32::from_bits);
    assert!(
        samples[0] > 0.1 && samples[2] > samples[0] + 0.2,
        "explicit view must read two nonzero mip colors: {samples:?}"
    );
    assert!(
        samples[0].to_bits() == samples[1].to_bits(),
        "mip0 explicit/default mismatch: {samples:?}"
    );
    assert!(
        samples[2].to_bits() == samples[3].to_bits(),
        "mip1 explicit/default mismatch: {samples:?}"
    );
    assert_eq!(words[4], 2, "default view must expose full mip chain");
}
