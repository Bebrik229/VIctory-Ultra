use super::*;

fn footprint(format: u32, width: u32, height: u32, depth: u32, pitch: u32) -> PlacedFootprint {
    PlacedFootprint {
        offset: 512,
        format,
        width,
        height,
        depth,
        row_pitch: pitch,
    }
}

#[test]
fn three_dimensional_region_reaches_last_slice_without_touching_neighbours() {
    let dst = footprint(28, 4, 4, 3, 256);
    let region = dst
        .readback_region(
            28,
            [4, 4, 3],
            Some([1, 0, 0, 3, 2, 2]),
            [1, 1, 1],
            256,
            3072,
        )
        .unwrap();
    assert_eq!(
        (region.staging_offset, region.destination_offset),
        (1284, 1284)
    );
    assert_eq!((region.row_bytes, region.rows, region.slices), (8, 2, 2));
    assert_eq!(
        (region.staging_row_pitch, region.staging_slice_pitch),
        (256, 1024)
    );
    assert_eq!(
        (region.destination_row_pitch, region.destination_slice_pitch),
        (256, 1024)
    );
    assert_eq!(region.destination_span, 1288);
    assert!(dst.readback_region(28, [4, 4, 3], Some([1, 0, 0, 3, 2, 2]), [1, 1, 1], 256, 2571).is_none());
    assert_eq!(
        region.destination_offset + region.destination_span as u64,
        2572
    );
}

#[test]
fn partial_rows_keep_full_staging_and_guest_pitch() {
    let dst = footprint(28, 130, 4, 1, 1024);
    let region = dst
        .readback_region(
            28,
            [4, 4, 1],
            Some([0, 0, 0, 2, 2, 1]),
            [0, 0, 0],
            768,
            3072,
        )
        .unwrap();
    assert_eq!((region.row_bytes, region.rows, region.slices), (8, 2, 1));
    assert_eq!(
        (region.staging_row_pitch, region.destination_row_pitch),
        (768, 1024)
    );
    assert_eq!(region.destination_span, 1032);
    assert!(dst.readback_region(28, [4, 4, 1], Some([0, 0, 0, 2, 2, 1]), [0, 0, 0], 768, 775).is_none());
}

#[test]
fn compressed_source_blocks_map_to_equal_byte_destination_units() {
    // BC1 block (4x4, 8 bytes) is one R32G32_UINT texel (8 bytes).
    let dst = footprint(17, 1, 1, 1, 256);
    let region = dst
        .readback_region(71, [4, 4, 1], None, [0, 0, 0], 256, 256)
        .unwrap();
    assert_eq!((region.row_bytes, region.rows, region.slices), (8, 1, 1));
    // Small BC mip remains one block even when source box covers only 1x1.
    let bc = footprint(71, 1, 1, 1, 256);
    let region = bc
        .readback_region(71, [4, 4, 1], Some([0, 0, 0, 1, 1, 1]), [0, 0, 0], 256, 256)
        .unwrap();
    assert_eq!((region.row_bytes, region.rows), (8, 1));
}

#[test]
fn region_rejects_out_of_bounds_or_unequal_block_bytes() {
    let dst = footprint(28, 4, 4, 1, 256);
    assert!(
        dst.readback_region(
            28,
            [4, 4, 1],
            Some([0, 0, 0, 2, 2, 1]),
            [3, 3, 0],
            256,
            1024
        )
        .is_none()
    );
    assert!(
        dst.readback_region(71, [4, 4, 1], None, [0, 0, 0], 256, 1024)
            .is_none()
    );
    assert!(
        dst.readback_region(
            28,
            [4, 4, 1],
            Some([1, 0, 0, 5, 1, 1]),
            [0, 0, 0],
            256,
            1024
        )
        .is_none()
    );
    assert!(
        dst.readback_region(28, [4, 4, 1], None, [0, 0, 0], 256, 16)
            .is_none()
    );
    let huge = footprint(1, u32::MAX, u32::MAX, u32::MAX, u32::MAX);
    assert!(huge.bytes().is_none());
    assert!(huge.host_rows().is_none());
}
