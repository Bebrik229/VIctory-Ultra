use super::*;
use crate::object::{S_OK, guid, slot};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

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
    // The guest resource and heap descriptions deliberately share their
    // native D3D12 layouts (resource.rs::host_texture_as uses the same cast).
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
        S_OK,
    );
    Guest(resource)
}

fn depth_array(samples: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 2,
        MipLevels: 1,
        Format: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: samples,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    }
}

fn target(dimension: D3D12_RESOURCE_DIMENSION) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: 4,
        Height: if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            1
        } else {
            4
        },
        DepthOrArraySize: if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            4
        } else {
            2
        },
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn record(resource: This, depth: bool, desc: Option<&[u32; 6]>) -> RtvRecord {
    let mut slot = [0u64; 16];
    let handle = slot.as_mut_ptr() as u64;
    if depth {
        create_dsv(
            std::ptr::null(),
            resource,
            desc.map_or(std::ptr::null(), std::ptr::from_ref),
            handle,
        );
        dsv_record(handle).unwrap()
    } else {
        create_rtv(
            std::ptr::null(),
            resource,
            desc.map_or(std::ptr::null(), std::ptr::from_ref),
            handle,
        );
        rtv_record(handle).unwrap()
    }
}

#[test]
fn default_typeless_dsv_inherits_array_and_msaa_shape() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    let array = title(depth_array(1), D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let native = crate::resource::host_resource(array.0).unwrap();
    assert_eq!(unsafe { native.GetDesc() }.Format, DXGI_FORMAT_R32_TYPELESS);
    let desc = record(array.0, true, None).depth_desc().unwrap();
    assert_eq!(desc.Format, DXGI_FORMAT_D32_FLOAT);
    assert_eq!(desc.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
    let array = unsafe { desc.Anonymous.Texture2DArray };
    assert_eq!(
        (array.MipSlice, array.FirstArraySlice, array.ArraySize),
        (0, 0, 2)
    );

    let mut support = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
        Format: DXGI_FORMAT_D32_FLOAT,
        SampleCount: 4,
        Flags: D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE,
        ..Default::default()
    };
    let supported = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    }
    .is_ok()
        && support.NumQualityLevels > 0;
    if !supported {
        eprintln!("skipped: D32_FLOAT 4x MSAA unsupported");
        return;
    }
    let msaa = title(depth_array(4), D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let native = crate::resource::host_resource(msaa.0).unwrap();
    assert_eq!(unsafe { native.GetDesc() }.Format, DXGI_FORMAT_R32_TYPELESS);
    let desc = record(msaa.0, true, None).depth_desc().unwrap();
    assert_eq!(desc.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY);
    let array = unsafe { desc.Anonymous.Texture2DMSArray };
    assert_eq!((array.FirstArraySlice, array.ArraySize), (0, 2));
}

#[test]
fn default_typeless_rtv_inherits_one_and_three_dimensional_shape() {
    if crate::host::host().is_none() {
        eprintln!("skipped: no host GPU");
        return;
    }
    let one = title(
        target(D3D12_RESOURCE_DIMENSION_TEXTURE1D),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let native = crate::resource::host_resource(one.0).unwrap();
    assert_eq!(
        unsafe { native.GetDesc() }.Format,
        DXGI_FORMAT_R8G8B8A8_TYPELESS
    );
    let desc = record(one.0, false, None).desc().unwrap();
    assert_eq!(desc.Format, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    assert_eq!(desc.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE1DARRAY);
    let array = unsafe { desc.Anonymous.Texture1DArray };
    assert_eq!(
        (array.MipSlice, array.FirstArraySlice, array.ArraySize),
        (0, 0, 2)
    );

    let three = title(
        target(D3D12_RESOURCE_DIMENSION_TEXTURE3D),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let native = crate::resource::host_resource(three.0).unwrap();
    assert_eq!(
        unsafe { native.GetDesc() }.Format,
        DXGI_FORMAT_R8G8B8A8_TYPELESS
    );
    let desc = record(three.0, false, None).desc().unwrap();
    assert_eq!(desc.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE3D);
    let volume = unsafe { desc.Anonymous.Texture3D };
    assert_eq!(
        (volume.MipSlice, volume.FirstWSlice, volume.WSize),
        (0, 0, 4)
    );
}

#[test]
fn explicit_view_and_typed_host_keep_existing_description_rules() {
    if crate::host::host().is_none() {
        eprintln!("skipped: no host GPU");
        return;
    }
    let depth = title(depth_array(1), D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let explicit = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                MipSlice: 0,
                FirstArraySlice: 1,
                ArraySize: 1,
            },
        },
        ..Default::default()
    };
    let words: [u32; 6] = unsafe { std::mem::transmute_copy(&explicit) };
    let actual = record(depth.0, true, Some(&words)).depth_desc().unwrap();
    assert_eq!(actual.ViewDimension, explicit.ViewDimension);
    let array = unsafe { actual.Anonymous.Texture2DArray };
    assert_eq!((array.FirstArraySlice, array.ArraySize), (1, 1));

    let typed = title(
        D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..target(D3D12_RESOURCE_DIMENSION_TEXTURE1D)
        },
        D3D12_RESOURCE_STATE_COMMON,
    );
    assert_eq!(
        unsafe { crate::resource::host_resource(typed.0).unwrap().GetDesc() }.Format,
        DXGI_FORMAT_R8G8B8A8_UNORM
    );
    assert!(
        record(typed.0, false, None).desc().is_none(),
        "typed host must keep native null-descriptor fallback"
    );
}

#[test]
fn default_depth_array_clear_reaches_both_slices_like_explicit_view() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    let guest = title(depth_array(1), D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let texture = crate::resource::host_resource(guest.0).unwrap();
    assert_eq!(
        unsafe { texture.GetDesc() }.Format,
        DXGI_FORMAT_R32_TYPELESS
    );
    let explicit = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                MipSlice: 0,
                FirstArraySlice: 0,
                ArraySize: 2,
            },
        },
        ..Default::default()
    };
    let default = record(guest.0, true, None).depth_desc().unwrap();
    // Baseline fails here, before any invalid descriptor reaches native GPU.
    assert_eq!(default.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
    let array = unsafe { default.Anonymous.Texture2DArray };
    assert_eq!(
        (array.MipSlice, array.FirstArraySlice, array.ArraySize),
        (0, 0, 2)
    );

    let mut footprints = [[D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2]; 2];
    let mut total = 0;
    // SAFETY: live texture; four footprint outputs for two array slices.
    unsafe {
        let desc = texture.GetDesc();
        for phase in 0..2 {
            for slice in 0..2 {
                let offset = u64::from(phase * 2 + slice) * 1024;
                let mut bytes = 0;
                host.device.GetCopyableFootprints(
                    &desc,
                    slice,
                    1,
                    offset,
                    Some(&mut footprints[phase as usize][slice as usize]),
                    None,
                    None,
                    Some(&mut bytes),
                );
                // The queried size excludes BaseOffset; each saved phase
                // still needs its complete absolute span in the buffer.
                total = total.max(offset.checked_add(bytes).unwrap());
            }
        }
    }
    for (phase, slices) in footprints.iter().enumerate() {
        for (slice, footprint) in slices.iter().enumerate() {
            let layout = footprint.Footprint;
            let rows = u64::from(layout.Height) * u64::from(layout.Depth);
            let end = footprint.Offset
                + u64::from(layout.RowPitch) * (rows - 1)
                + u64::from(layout.Width) * 4;
            assert!(
                end <= total,
                "readback footprint out of bounds: phase={phase} slice={slice} offset={} pitch={} width={} height={} depth={} end={end} total={total}",
                footprint.Offset,
                layout.RowPitch,
                layout.Width,
                layout.Height,
                layout.Depth
            );
        }
    }
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain readback allocation on same device as texture.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();
    let list = host.new_list().unwrap();
    let explicit_slot = host.dsv(texture, Some(&explicit));
    let default_slot = host.dsv(texture, Some(&default));
    // SAFETY: descriptors, resources and list stay live through execute;
    // each copy uses queried footprint for matching subresource.
    unsafe {
        for (phase, (handle, value)) in [(explicit_slot, 0.75), (default_slot, 0.25)]
            .into_iter()
            .enumerate()
        {
            list.list
                .ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH, value, 0, None);
            list.list.ResourceBarrier(&[crate::host::transition(
                texture,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for slice in 0..2 {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprints[phase][slice],
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: slice as u32,
                    },
                };
                list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            if phase == 0 {
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                )]);
            }
        }
    }
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: execution waited; the four queried footprints fit `total`.
    let samples = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: total as usize,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize);
        let samples: Vec<_> = footprints
            .iter()
            .map(|phase| {
                phase
                    .iter()
                    .map(|fp| {
                        (0..4usize)
                            .flat_map(|row| {
                                (0..4usize).map(move |col| {
                                    let at = fp.Offset as usize
                                        + row * fp.Footprint.RowPitch as usize
                                        + col * 4;
                                    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        readback.Unmap(0, None);
        samples
    };
    for (phase, expected) in [0.75f32, 0.25].into_iter().enumerate() {
        for slice in 0..2 {
            assert!(
                samples[phase][slice]
                    .iter()
                    .all(|&bits| bits == expected.to_bits()),
                "phase {phase} slice {slice}: {:?}",
                samples[phase][slice]
            );
        }
    }
}
