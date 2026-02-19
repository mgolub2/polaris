// BC1 (DXT1) texture compression tests.
//
// Tests cover: output size calculation (pure math, no GPU), solid color block
// encoding, gradient roundtrip, and full-resolution timing.

use polaris_web::Bc1Encoder;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use std::sync::Arc;

/// Helper: create a CUDA context and default stream.
fn cuda_setup() -> (Arc<cudarc::driver::CudaContext>, Arc<CudaStream>) {
    let ctx = CudaContext::new(0).expect("No CUDA device available");
    let stream = ctx.default_stream();
    (ctx, stream)
}

/// Helper: upload RGBA host data to a CudaSlice.
fn upload_rgba(stream: &Arc<CudaStream>, data: &[u8]) -> CudaSlice<u8> {
    let mut buf = stream
        .alloc_zeros::<u8>(data.len())
        .expect("Failed to alloc RGBA buffer");
    stream
        .memcpy_htod(data, &mut buf)
        .expect("Failed to upload RGBA data");
    buf
}

/// Decode an RGB565 value to (R8, G8, B8).
fn rgb565_to_rgb8(c: u16) -> (u8, u8, u8) {
    let r5 = (c >> 11) & 0x1F;
    let g6 = (c >> 5) & 0x3F;
    let b5 = c & 0x1F;
    let r = ((r5 << 3) | (r5 >> 2)) as u8;
    let g = ((g6 << 2) | (g6 >> 4)) as u8;
    let b = ((b5 << 3) | (b5 >> 2)) as u8;
    (r, g, b)
}

// ---------------------------------------------------------------------------
// Test 1: Solid red 4x4 block
// ---------------------------------------------------------------------------
#[test]
fn test_bc1_solid_red_block() {
    let (ctx, stream) = cuda_setup();
    let mut encoder = Bc1Encoder::new(&ctx, &stream, 4, 4)
        .expect("Failed to create Bc1Encoder");

    // 4x4 solid red (255, 0, 0, 255)
    let mut rgba = vec![0u8; 4 * 4 * 4];
    for pixel in rgba.chunks_exact_mut(4) {
        pixel[0] = 255; // R
        pixel[1] = 0;   // G
        pixel[2] = 0;   // B
        pixel[3] = 255; // A
    }

    let rgba_gpu = upload_rgba(&stream, &rgba);
    let bc1_size = encoder.encode(&rgba_gpu, 4, 4).expect("Encode failed");
    assert_eq!(bc1_size, 8, "4x4 block should produce exactly 8 bytes");

    let mut output = vec![0u8; bc1_size];
    encoder.read_output(&mut output).expect("Read output failed");

    // Parse the BC1 block (little-endian)
    let color0 = u16::from_le_bytes([output[0], output[1]]);
    let color1 = u16::from_le_bytes([output[2], output[3]]);

    println!("Solid red: color0 = 0x{:04X}, color1 = 0x{:04X}", color0, color1);

    // For solid red (255,0,0): RGB565 = (31 << 11) | (0 << 5) | 0 = 0xF800
    assert_eq!(
        color0, color1,
        "Solid color block should have color0 == color1"
    );
    assert_eq!(
        color0, 0xF800,
        "Red (255,0,0) should encode as RGB565 0xF800, got 0x{:04X}",
        color0
    );

    // All indices should be 0 (flat block)
    let indices = u32::from_le_bytes([output[4], output[5], output[6], output[7]]);
    assert_eq!(indices, 0, "Flat block should have all indices == 0");

    println!("test_bc1_solid_red_block: PASSED");
}

// ---------------------------------------------------------------------------
// Test 2: Output size calculation (pure math, no GPU)
// ---------------------------------------------------------------------------
#[test]
fn test_bc1_output_size() {
    // 4x4 -> 1 block -> 8 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(4, 4), 8);

    // 8x8 -> 2x2 = 4 blocks -> 32 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(8, 8), 32);

    // 2448x2048 -> ceil(2448/4) * ceil(2048/4) = 612 * 512 = 313344 blocks -> 2506752 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(2448, 2048), 2_506_752);

    // 1224x1024 -> ceil(1224/4) * ceil(1024/4) = 306 * 256 = 78336 blocks -> 626688 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(1224, 1024), 626_688);

    // Edge cases: not multiples of 4
    // 5x5 -> ceil(5/4) * ceil(5/4) = 2 * 2 = 4 blocks -> 32 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(5, 5), 32);

    // 1x1 -> 1 block -> 8 bytes
    assert_eq!(Bc1Encoder::bc1_size_for(1, 1), 8);

    println!("test_bc1_output_size: PASSED");
}

// ---------------------------------------------------------------------------
// Test 3: Red-to-blue gradient roundtrip (8x4 = 2 blocks)
// ---------------------------------------------------------------------------
#[test]
fn test_bc1_gradient_roundtrip() {
    let (ctx, stream) = cuda_setup();
    let mut encoder = Bc1Encoder::new(&ctx, &stream, 8, 4)
        .expect("Failed to create Bc1Encoder");

    // 8x4 image: left 4x4 block is red, right 4x4 block is blue
    let mut rgba = vec![0u8; 8 * 4 * 4];
    for y in 0..4 {
        for x in 0..8 {
            let idx = (y * 8 + x) * 4;
            if x < 4 {
                // Left block: red
                rgba[idx + 0] = 255;
                rgba[idx + 1] = 0;
                rgba[idx + 2] = 0;
                rgba[idx + 3] = 255;
            } else {
                // Right block: blue
                rgba[idx + 0] = 0;
                rgba[idx + 1] = 0;
                rgba[idx + 2] = 255;
                rgba[idx + 3] = 255;
            }
        }
    }

    let rgba_gpu = upload_rgba(&stream, &rgba);
    let bc1_size = encoder.encode(&rgba_gpu, 8, 4).expect("Encode failed");
    assert_eq!(bc1_size, 16, "8x4 should produce 2 blocks = 16 bytes");

    let mut output = vec![0u8; bc1_size];
    encoder.read_output(&mut output).expect("Read output failed");

    // Block 0 (left, red)
    let c0_left = u16::from_le_bytes([output[0], output[1]]);
    let c1_left = u16::from_le_bytes([output[2], output[3]]);

    // Block 1 (right, blue)
    let c0_right = u16::from_le_bytes([output[8], output[9]]);
    let c1_right = u16::from_le_bytes([output[10], output[11]]);

    println!(
        "Left block:  color0=0x{:04X} color1=0x{:04X}",
        c0_left, c1_left
    );
    println!(
        "Right block: color0=0x{:04X} color1=0x{:04X}",
        c0_right, c1_right
    );

    // Left block: solid red => both endpoints should be red (0xF800)
    let (r0, g0, b0) = rgb565_to_rgb8(c0_left);
    println!("Left color0 decoded: R={} G={} B={}", r0, g0, b0);
    assert!(r0 > 200, "Left block color0 should have high red: R={}", r0);
    assert!(g0 < 50, "Left block color0 should have low green: G={}", g0);
    assert!(b0 < 50, "Left block color0 should have low blue: B={}", b0);

    // Right block: solid blue => endpoints should be blue (0x001F)
    let (r1, g1, b1) = rgb565_to_rgb8(c0_right);
    println!("Right color0 decoded: R={} G={} B={}", r1, g1, b1);
    assert!(r1 < 50, "Right block color0 should have low red: R={}", r1);
    assert!(g1 < 50, "Right block color0 should have low green: G={}", g1);
    assert!(b1 > 200, "Right block color0 should have high blue: B={}", b1);

    println!("test_bc1_gradient_roundtrip: PASSED");
}

// ---------------------------------------------------------------------------
// Test 4: Full resolution (2448x2048) mid-gray timing
// ---------------------------------------------------------------------------
#[test]
fn test_bc1_full_resolution() {
    let (ctx, stream) = cuda_setup();
    let mut encoder = Bc1Encoder::new(&ctx, &stream, 2448, 2048)
        .expect("Failed to create Bc1Encoder");

    let width: u32 = 2448;
    let height: u32 = 2048;
    let rgba_len = (width as usize) * (height as usize) * 4;

    // Create mid-gray RGBA image (128, 128, 128, 255)
    let mut rgba = vec![0u8; rgba_len];
    for pixel in rgba.chunks_exact_mut(4) {
        pixel[0] = 128; // R
        pixel[1] = 128; // G
        pixel[2] = 128; // B
        pixel[3] = 255; // A
    }

    let rgba_gpu = upload_rgba(&stream, &rgba);

    // Warm up
    encoder.encode(&rgba_gpu, width, height).expect("Warmup encode failed");

    // Timed run
    let start = std::time::Instant::now();
    let bc1_size = encoder
        .encode(&rgba_gpu, width, height)
        .expect("Encode failed");
    let elapsed = start.elapsed();

    let expected_size = Bc1Encoder::bc1_size_for(width, height);
    assert_eq!(bc1_size, expected_size);
    assert_eq!(bc1_size, 2_506_752, "Expected 2,506,752 bytes for 2448x2048");

    println!(
        "test_bc1_full_resolution: {}x{} -> {} bytes BC1 in {:.3}ms",
        width,
        height,
        bc1_size,
        elapsed.as_secs_f64() * 1000.0
    );

    // Verify we can read the output
    let mut output = vec![0u8; bc1_size];
    encoder.read_output(&mut output).expect("Read output failed");

    // For solid mid-gray, every block should have color0 == color1
    // Check a sample of blocks
    let blocks_w = ((width + 3) / 4) as usize;
    let blocks_h = ((height + 3) / 4) as usize;
    let total_blocks = blocks_w * blocks_h;
    let mut flat_count = 0;
    for block_idx in 0..total_blocks {
        let offset = block_idx * 8;
        let c0 = u16::from_le_bytes([output[offset], output[offset + 1]]);
        let c1 = u16::from_le_bytes([output[offset + 2], output[offset + 3]]);
        if c0 == c1 {
            flat_count += 1;
        }
    }

    println!(
        "Flat blocks: {}/{} ({:.1}%)",
        flat_count,
        total_blocks,
        100.0 * flat_count as f64 / total_blocks as f64
    );
    assert_eq!(
        flat_count, total_blocks,
        "All blocks in a solid-color image should be flat"
    );

    println!("test_bc1_full_resolution: PASSED");
}
