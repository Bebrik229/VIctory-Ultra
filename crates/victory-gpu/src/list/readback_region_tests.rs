use super::*;
use crate::object::{guid, slot};
use std::mem::size_of;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory4};

const RESOURCE_IID: crate::object::Iid = guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);
const SENTINEL: u8 = 0xa5;
const OFFSET: usize = 512;
const PITCH: usize = 256;

struct Guest(This);

impl Drop for Guest {
    fn drop(&mut self) {
        let release: extern "system" fn(This) -> u32 = slot(self.0, 0x10);
        release(self.0);
    }
}

fn source(width: u32, height: u32, depth: u16) -> Guest {
    source_with(
        width,
        height,
        depth,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    )
}

fn source_with(
    width: u32,
    height: u32,
    depth: u16,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> Guest {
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
    let desc = D3D12_RESOURCE_DESC {
        Dimension: if depth > 1 {
            D3D12_RESOURCE_DIMENSION_TEXTURE3D
        } else {
            D3D12_RESOURCE_DIMENSION_TEXTURE2D
        },
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: depth,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut resource = std::ptr::null();
    assert_eq!(
        crate::resource::create_committed(
            std::ptr::null(),
            (&raw const heap).cast(),
            0,
            (&raw const desc).cast(),
            D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
            std::ptr::null(),
            &RESOURCE_IID,
            &mut resource,
        ),
        S_OK
    );
    Guest(resource)
}

fn footprint(
    width: u32,
    height: u32,
    depth: u32,
    offset: u64,
    row_pitch: usize,
) -> crate::resource::PlacedFootprint {
    footprint_with(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        width,
        height,
        depth,
        offset,
        row_pitch,
    )
}

fn footprint_with(
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    depth: u32,
    offset: u64,
    row_pitch: usize,
) -> crate::resource::PlacedFootprint {
    let native = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: format,
            Width: width,
            Height: height,
            Depth: depth,
            RowPitch: row_pitch as u32,
        },
    };
    assert_eq!(
        size_of::<crate::resource::PlacedFootprint>(),
        size_of::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>()
    );
    // SAFETY: equal repr(C) layouts (also asserted at list.rs:1200).
    unsafe { std::mem::transmute_copy(&native) }
}

fn format_control(
    source_shape: (u32, u32),
    source_format: DXGI_FORMAT,
    source_flags: D3D12_RESOURCE_FLAGS,
    destination_format: DXGI_FORMAT,
    destination_shape: (u32, u32),
    bytes: &[u8],
    source_subresource: u32,
) {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no D3D12 host device");
        return;
    };
    print_adapter(host);
    let source = source_with(
        source_shape.0,
        source_shape.1,
        1,
        source_format,
        source_flags,
    );
    let texture = crate::resource::host_resource(source.0).expect("source host texture");
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0;
    let mut row_size = 0;
    let mut total = 0;
    // SAFETY: exact native footprint for selected source subresource/plane.
    unsafe {
        host.device.GetCopyableFootprints(
            &texture.GetDesc(),
            source_subresource,
            1,
            0,
            Some(&mut layout),
            Some(&mut rows),
            Some(&mut row_size),
            Some(&mut total),
        );
    }
    assert_eq!(
        crate::resource::family(layout.Footprint.Format.0 as u32),
        if source_format == DXGI_FORMAT_D24_UNORM_S8_UINT && source_subresource == 1 {
            crate::resource::family(DXGI_FORMAT_R8_TYPELESS.0 as u32)
        } else {
            crate::resource::family(source_format.0 as u32)
        },
        "source host format family"
    );
    assert!(row_size > 0 && rows > 0 && total > 0);
    assert_eq!(layout.Footprint.Depth, 1, "format controls use one depth slice");
    let last_row_end = u64::from(rows - 1)
        .checked_mul(u64::from(layout.Footprint.RowPitch))
        .and_then(|bytes| bytes.checked_add(layout.Offset))
        .and_then(|bytes| bytes.checked_add(row_size))
        .expect("native footprint end fits u64");
    assert!(last_row_end <= total, "native upload footprint exceeds its allocation");
    let (upload, mapped) = host.upload_buffer(total).unwrap();
    // SAFETY: queried native footprint and mapped upload size agree.
    unsafe {
        std::ptr::write_bytes(mapped, 0, total as usize);
        for row in 0..rows as usize {
            for at in 0..row_size as usize {
                *mapped
                    .add(layout.Offset as usize + row * layout.Footprint.RowPitch as usize + at) =
                    bytes[at % bytes.len()];
            }
        }
    }
    let seed = host.new_list().unwrap();
    // SAFETY: source begins COPY_DEST; resources and queried footprint live.
    unsafe {
        seed.list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: source_subresource,
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: layout,
                },
            },
            None,
        );
    }
    seed.close();
    host.execute(&[&seed]);
    crate::texture::host_written(source.0);

    let destination = Guest(crate::resource::test_buffer(8192));
    let (data, len) = crate::resource::buffer_bytes(destination.0).unwrap();
    unsafe { std::ptr::write_bytes(data, SENTINEL, len as usize) };
    let dst = CopyLocation {
        resource: destination.0,
        kind: 1,
        footprint: footprint_with(
            destination_format,
            destination_shape.0,
            destination_shape.1,
            1,
            OFFSET as u64,
            PITCH,
        ),
    };
    let src = CopyLocation {
        resource: source.0,
        kind: 0,
        footprint: footprint_with(
            source_format,
            source_shape.0,
            source_shape.1,
            1,
            u64::from(source_subresource),
            PITCH,
        ),
    };
    let list = host.new_list().unwrap();
    let result = read_back(&list, dst, 0, 0, 0, src, std::ptr::null());
    list.close();
    host.execute(&[&list]);
    assert_eq!(result, Ok(()), "full format copy must be accepted");
    let actual = unsafe { std::slice::from_raw_parts(data, len as usize) };
    let mut expected = vec![SENTINEL; len as usize];
    let (element, block) = crate::resource::element(destination_format.0 as u32).unwrap();
    let destination_row_bytes = u64::from(destination_shape.0).div_ceil(block) * element;
    assert_eq!(
        destination_row_bytes, row_size,
        "control formats must copy same row bytes"
    );
    for row in 0..rows as usize {
        for at in 0..row_size as usize {
            expected[OFFSET + row * PITCH + at] = bytes[at % bytes.len()];
        }
    }
    for (at, (found, wanted)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(found, wanted, "format control destination byte {at}");
    }
}

fn texel(x: u32, y: u32, z: u32) -> [u8; 4] {
    [11 + x as u8, 31 + y as u8, 61 + z as u8, 0xe1]
}

fn print_adapter(host: &crate::host::Host) {
    static SHOWN: OnceLock<()> = OnceLock::new();
    SHOWN.get_or_init(|| {
        // SAFETY: ordinary adapter query for this exact device LUID.
        let adapter = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).unwrap();
            factory
                .EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid())
                .unwrap()
                .GetDesc1()
                .unwrap()
        };
        let end = adapter
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(adapter.Description.len());
        eprintln!(
            "readback-region test adapter: {}",
            String::from_utf16_lossy(&adapter.Description[..end])
        );
    });
}

fn run_case(
    source_shape: (u32, u32, u16),
    destination_shape: (u32, u32, u32),
    destination_pitch: usize,
    corner: (u32, u32, u32),
    box_: Option<[u32; 6]>,
    source_union_padding: u64,
) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let host = crate::host::host().ok_or("no host GPU")?;
    print_adapter(host);
    let (width, height, depth) = source_shape;
    let source = source(width, height, depth);
    let texture = crate::resource::host_resource(source.0).expect("source host texture");
    let byte_count = u64::from(depth) * u64::from(height) * PITCH as u64;
    let (upload, mapped) = host
        .upload_buffer(byte_count)
        .expect("source upload buffer");
    // SAFETY: upload buffer has `byte_count` mapped bytes. Each texel lies
    // within its row; padding starts initialized but is never copied.
    unsafe {
        std::ptr::write_bytes(mapped, 0, byte_count as usize);
        for z in 0..u32::from(depth) {
            for y in 0..height {
                for x in 0..width {
                    std::ptr::copy_nonoverlapping(
                        texel(x, y, z).as_ptr(),
                        mapped.add(
                            z as usize * height as usize * PITCH
                                + y as usize * PITCH
                                + x as usize * 4,
                        ),
                        4,
                    );
                }
            }
        }
    }
    let seed = host.new_list().expect("seed list");
    // SAFETY: resource starts COPY_DEST; both copy locations name live
    // resources and upload footprint matches source texture shape.
    unsafe {
        seed.list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: width,
                            Height: height,
                            Depth: u32::from(depth),
                            RowPitch: PITCH as u32,
                        },
                    },
                },
            },
            None,
        );
    }
    seed.close();
    host.execute(&[&seed]);
    crate::texture::host_written(source.0);

    let destination = Guest(crate::resource::test_buffer(8192));
    let (data, len) = crate::resource::buffer_bytes(destination.0).unwrap();
    assert_eq!(len, 8192);
    // SAFETY: guest buffer's 8192 writable bytes.
    unsafe { std::ptr::write_bytes(data, SENTINEL, len as usize) };
    let (dst_width, dst_height, dst_depth) = destination_shape;
    let dst = CopyLocation {
        resource: destination.0,
        kind: 1,
        footprint: footprint(
            dst_width,
            dst_height,
            dst_depth,
            OFFSET as u64,
            destination_pitch,
        ),
    };
    let src = CopyLocation {
        resource: source.0,
        kind: 0,
        footprint: footprint(width, height, u32::from(depth), source_union_padding, PITCH),
    };
    let list = host.new_list().expect("readback list");
    let (x, y, z) = corner;
    let result = read_back(
        &list,
        dst,
        x,
        y,
        z,
        src,
        box_.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
    );
    list.close();
    host.execute(&[&list]);
    let actual = unsafe { std::slice::from_raw_parts(data, len as usize).to_vec() };
    let mut expected = vec![SENTINEL; len as usize];
    let [left, top, front, right, bottom, back] =
        box_.unwrap_or([0, 0, 0, width, height, u32::from(depth)]);
    assert!(right >= left && bottom >= top && back >= front);
    for dz in 0..back - front {
        for dy in 0..bottom - top {
            for dx in 0..right - left {
                let at = OFFSET
                    + (z + dz) as usize * dst_height as usize * destination_pitch
                    + (y + dy) as usize * destination_pitch
                    + (x + dx) as usize * 4;
                expected[at..at + 4].copy_from_slice(&texel(left + dx, top + dy, front + dz));
            }
        }
    }
    result.map(|()| (actual, expected))
}

fn check(
    source: (u32, u32, u16),
    destination: (u32, u32, u32),
    destination_pitch: usize,
    corner: (u32, u32, u32),
    box_: Option<[u32; 6]>,
) {
    match run_case(source, destination, destination_pitch, corner, box_, 0) {
        Ok((actual, expected)) => {
            for (at, (found, wanted)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    found, wanted,
                    "destination byte {at}: only copied texels may replace sentinel bytes"
                );
            }
        }
        Err("no host GPU") => eprintln!("skipped: no D3D12 host device"),
        Err(reason) => panic!("read_back rejected legal copy: {reason}"),
    }
}

#[test]
fn readback_one_texel_preserves_other_rows_and_columns() {
    check(
        (4, 4, 1),
        (4, 4, 1),
        PITCH,
        (0, 0, 0),
        Some([0, 0, 0, 1, 1, 1]),
    );
}

#[test]
fn readback_destination_xy_offset_changes_only_two_by_two_region() {
    check(
        (4, 4, 1),
        (4, 4, 1),
        PITCH,
        (1, 1, 0),
        Some([1, 1, 0, 3, 3, 1]),
    );
}

#[test]
fn readback_three_dimensional_offset_preserves_other_slices() {
    check(
        (4, 4, 3),
        (4, 4, 3),
        PITCH,
        (1, 1, 1),
        Some([1, 0, 0, 3, 2, 2]),
    );
}

#[test]
fn readback_null_box_from_small_source_preserves_larger_destination() {
    check((2, 2, 1), (4, 4, 1), PITCH, (0, 0, 0), None);
}

#[test]
fn readback_full_footprint_control() {
    check((4, 4, 1), (4, 4, 1), PITCH, (0, 0, 0), None);
}

#[test]
fn readback_partial_rows_keep_full_staging_pitch_and_guest_pitch() {
    check(
        (4, 4, 1),
        (130, 4, 1),
        1024,
        (0, 0, 0),
        Some([0, 0, 0, 2, 2, 1]),
    );
}

#[test]
fn readback_subresource_index_ignores_upper_union_padding() {
    match run_case(
        (4, 4, 1),
        (4, 4, 1),
        PITCH,
        (0, 0, 0),
        None,
        0xfeed_face_0000_0000,
    ) {
        Ok((actual, expected)) => assert_eq!(actual, expected),
        Err("no host GPU") => eprintln!("skipped: no D3D12 host device"),
        Err(reason) => panic!("read_back rejected legal subresource index: {reason}"),
    }
}

#[test]
fn readback_bc1_full_block_control() {
    format_control(
        (4, 4),
        DXGI_FORMAT_BC1_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        DXGI_FORMAT_BC1_UNORM,
        (4, 4),
        &[11, 22, 33, 44, 55, 66, 77, 88],
        0,
    );
}

#[test]
fn readback_bc1_small_mip_control() {
    // Native copyable footprint expands 1x1 BC mip to one 4x4 block.
    format_control(
        (1, 1),
        DXGI_FORMAT_BC1_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        DXGI_FORMAT_BC1_UNORM,
        (4, 4),
        &[11, 22, 33, 44, 55, 66, 77, 88],
        0,
    );
}

#[test]
fn readback_bc1_to_equal_byte_r32g32_uint_control() {
    format_control(
        (4, 4),
        DXGI_FORMAT_BC1_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        DXGI_FORMAT_R32G32_UINT,
        (1, 1),
        &[11, 22, 33, 44, 55, 66, 77, 88],
        0,
    );
}

#[test]
fn readback_d32_full_depth_plane_control() {
    format_control(
        (4, 4),
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        DXGI_FORMAT_D32_FLOAT,
        (4, 4),
        &[0, 0, 0, 0x3f],
        0,
    );
}

#[test]
fn readback_d24s8_stencil_plane_uses_selected_subresource() {
    format_control(
        (4, 4),
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        DXGI_FORMAT_R8_TYPELESS,
        (4, 4),
        &[0x11, 0x37, 0x59, 0x7b],
        1,
    );
}

#[test]
fn readback_empty_source_box_preserves_sentinel() {
    check(
        (4, 4, 1),
        (4, 4, 1),
        PITCH,
        (0, 0, 0),
        Some([1, 1, 0, 1, 3, 1]),
    );
}
