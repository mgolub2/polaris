// Integration tests for CudaProcessor kernel dispatch.
//
// These tests use small synthetic frames with known pixel values to verify
// that the CUDA kernels produce correct output for key view modes.

use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;
use polaris_cuda::{CudaProcessor, GpuViewMode};

/// Build a 4x4 PolarizedMono8 frame with a known superpixel pattern.
///
/// The IMX250MZR superpixel layout is:
///   (0,0) = 90 deg   (1,0) = 45 deg
///   (0,1) = 135 deg  (1,1) = 0 deg
///
/// We tile a single superpixel across all four 2x2 blocks:
///   90=100, 45=150, 135=50, 0=200
fn make_polarized_4x4() -> Frame {
    let w = 4u32;
    let h = 4u32;
    let mut data = vec![0u8; (w * h) as usize];

    // Fill each 2x2 superpixel with the same values
    for sy in (0..h).step_by(2) {
        for sx in (0..w).step_by(2) {
            let idx = |x: u32, y: u32| (y * w + x) as usize;
            data[idx(sx, sy)] = 100;       // 90 deg
            data[idx(sx + 1, sy)] = 150;   // 45 deg
            data[idx(sx, sy + 1)] = 50;    // 135 deg
            data[idx(sx + 1, sy + 1)] = 200; // 0 deg
        }
    }

    Frame::new(data, w, h, PixelFormat::PolarizedMono8, 0, 0)
}

/// Build a small Mono8 frame with known values.
fn make_mono8_4x4() -> Frame {
    let w = 4u32;
    let h = 4u32;
    let mut data = vec![0u8; (w * h) as usize];
    for i in 0..data.len() {
        data[i] = (i * 17) as u8; // deterministic pattern
    }
    Frame::new(data, w, h, PixelFormat::Mono8, 0, 0)
}

#[test]
fn test_processor_creation() {
    let proc = CudaProcessor::new();
    assert!(proc.is_ok(), "CudaProcessor::new() failed: {:?}", proc.err());
}

#[test]
fn test_polarized_intensity_mode() {
    let mut proc = CudaProcessor::new().expect("Failed to create CudaProcessor");
    let frame = make_polarized_4x4();

    let result = proc
        .process_frame(&frame, GpuViewMode::Intensity)
        .expect("process_frame failed");

    // Output should be half resolution: 2x2
    assert_eq!(result.width, 2);
    assert_eq!(result.height, 2);

    let (ow, oh) = proc.output_dimensions();
    assert_eq!(ow, 2);
    assert_eq!(oh, 2);

    // Read back the RGBA output
    let mut output = vec![0u8; (result.width * result.height * 4) as usize];
    proc.read_output(&mut output).expect("read_output failed");

    // Verify the intensity value for each output pixel.
    //
    // Stokes S0 = (i_0 + i_45 + i_90 + i_135) / 2
    // With values normalized to [0, 1]:
    //   i_0 = 200/255, i_45 = 150/255, i_90 = 100/255, i_135 = 50/255
    //   S0 = (200 + 150 + 100 + 50) / (2 * 255) = 500 / 510 ≈ 0.9804
    //
    // With max_s0 = 1.0, scale = 1.0:
    //   output_byte = clamp(S0 * 1.0 * 255, 0, 255) ≈ 250
    let expected_intensity: u8 = 250; // (500.0 / 510.0) * 255.0 ≈ 250.0

    for pixel in 0..(result.width * result.height) as usize {
        let r = output[pixel * 4];
        let g = output[pixel * 4 + 1];
        let b = output[pixel * 4 + 2];
        let a = output[pixel * 4 + 3];

        // Grayscale: R == G == B
        assert_eq!(r, g, "pixel {pixel}: R != G ({r} != {g})");
        assert_eq!(g, b, "pixel {pixel}: G != B ({g} != {b})");
        assert_eq!(a, 255, "pixel {pixel}: alpha should be 255, got {a}");

        let diff = (r as i32 - expected_intensity as i32).abs();
        assert!(
            diff <= 5,
            "pixel {pixel}: intensity {r} not within +/-5 of expected {expected_intensity}"
        );
    }

    println!(
        "Intensity test passed: output pixel R={}, expected ~{expected_intensity}",
        output[0]
    );
}

#[test]
fn test_polarized_dolp_mode() {
    let mut proc = CudaProcessor::new().expect("Failed to create CudaProcessor");
    let frame = make_polarized_4x4();

    let result = proc
        .process_frame(&frame, GpuViewMode::DoLP)
        .expect("process_frame failed");

    assert_eq!(result.width, 2);
    assert_eq!(result.height, 2);

    let mut output = vec![0u8; (result.width * result.height * 4) as usize];
    proc.read_output(&mut output).expect("read_output failed");

    // DoLP = sqrt(S1^2 + S2^2) / S0
    //
    // Normalized: i_0=200/255, i_45=150/255, i_90=100/255, i_135=50/255
    //   S0 = (200+150+100+50) / (2*255) = 500/510
    //   S1 = i_0 - i_90 = (200-100)/255 = 100/255
    //   S2 = i_45 - i_135 = (150-50)/255 = 100/255
    //   DoLP = sqrt((100/255)^2 + (100/255)^2) / (500/510)
    //        = (100*sqrt(2)/255) / (500/510)
    //        = (100*1.41421/255) / 0.98039
    //        = 0.55470 / 0.98039
    //        ≈ 0.5658
    //   output_byte = DoLP * 255 ≈ 144
    let expected_dolp: u8 = 144;

    for pixel in 0..(result.width * result.height) as usize {
        let r = output[pixel * 4];
        let g = output[pixel * 4 + 1];
        let b = output[pixel * 4 + 2];
        let a = output[pixel * 4 + 3];

        assert_eq!(r, g, "pixel {pixel}: R != G");
        assert_eq!(g, b, "pixel {pixel}: G != B");
        assert_eq!(a, 255, "pixel {pixel}: alpha should be 255");

        let diff = (r as i32 - expected_dolp as i32).abs();
        assert!(
            diff <= 5,
            "pixel {pixel}: DoLP {r} not within +/-5 of expected {expected_dolp}"
        );
    }

    println!(
        "DoLP test passed: output pixel R={}, expected ~{expected_dolp}",
        output[0]
    );
}

#[test]
fn test_mono8_passthrough() {
    let mut proc = CudaProcessor::new().expect("Failed to create CudaProcessor");
    let frame = make_mono8_4x4();

    let result = proc
        .process_frame(&frame, GpuViewMode::Raw)
        .expect("process_frame failed");

    // Mono8: output is same size as input
    assert_eq!(result.width, 4);
    assert_eq!(result.height, 4);

    let mut output = vec![0u8; (result.width * result.height * 4) as usize];
    proc.read_output(&mut output).expect("read_output failed");

    // Verify exact passthrough: each input byte should appear as R=G=B, A=255
    for i in 0..16usize {
        let expected_val = (i * 17) as u8;
        let r = output[i * 4];
        let g = output[i * 4 + 1];
        let b = output[i * 4 + 2];
        let a = output[i * 4 + 3];

        assert_eq!(
            r, expected_val,
            "pixel {i}: R={r}, expected {expected_val}"
        );
        assert_eq!(r, g, "pixel {i}: R != G");
        assert_eq!(g, b, "pixel {i}: G != B");
        assert_eq!(a, 255, "pixel {i}: alpha should be 255");
    }

    println!("Mono8 passthrough test passed: all 16 pixels match exactly");
}

#[test]
fn test_polarized_quad_view() {
    let mut proc = CudaProcessor::new().expect("Failed to create CudaProcessor");
    let frame = make_polarized_4x4();

    let result = proc
        .process_frame(&frame, GpuViewMode::QuadView)
        .expect("process_frame failed");

    // QuadView: output is same size as input (4x4)
    assert_eq!(result.width, 4);
    assert_eq!(result.height, 4);

    let mut output = vec![0u8; (result.width * result.height * 4) as usize];
    proc.read_output(&mut output).expect("read_output failed");

    // All pixels should be grayscale with alpha=255
    for pixel in 0..16usize {
        let r = output[pixel * 4];
        let g = output[pixel * 4 + 1];
        let b = output[pixel * 4 + 2];
        let a = output[pixel * 4 + 3];

        assert_eq!(r, g, "pixel {pixel}: R != G ({r} != {g})");
        assert_eq!(g, b, "pixel {pixel}: G != B ({g} != {b})");
        assert_eq!(a, 255, "pixel {pixel}: alpha should be 255, got {a}");
        // Each pixel should be non-zero (some valid polarization channel value)
        assert!(r > 0, "pixel {pixel}: value should be non-zero");
    }

    println!("QuadView test passed: all 16 pixels are valid grayscale");
}

#[test]
fn test_multiple_frames_sequential() {
    let mut proc = CudaProcessor::new().expect("Failed to create CudaProcessor");

    // Process several frames sequentially to verify ring buffer cycling works
    let frame_pol = make_polarized_4x4();
    let frame_mono = make_mono8_4x4();

    for i in 0..8 {
        if i % 2 == 0 {
            let result = proc
                .process_frame(&frame_pol, GpuViewMode::Intensity)
                .expect("process_frame (polarized) failed");
            assert_eq!(result.width, 2);
            assert_eq!(result.height, 2);
        } else {
            let result = proc
                .process_frame(&frame_mono, GpuViewMode::Raw)
                .expect("process_frame (mono) failed");
            assert_eq!(result.width, 4);
            assert_eq!(result.height, 4);
        }
    }

    println!("Sequential multi-frame test passed: 8 frames processed without error");
}
