//! Benchmark: CUDA kernel processing time for synthetic 2448x2048 frames.
//!
//! Run with: cargo test -p polaris-cuda --test benchmark_test -- --ignored --nocapture

use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;
use polaris_cuda::{CudaProcessor, GpuViewMode};
use std::time::Instant;

fn make_full_res_frame() -> Frame {
    // 2448x2048 PolarizedMono8 with a test pattern
    let npix = 2448 * 2048;
    let mut data = Vec::with_capacity(npix);
    for i in 0..npix {
        data.push(((i * 37) % 256) as u8);
    }
    Frame::new(data, 2448, 2048, PixelFormat::PolarizedMono8, 0, 0)
}

#[test]
#[ignore]
fn benchmark_cuda_kernel_all_modes() {
    let mut cuda = CudaProcessor::new().expect("CUDA init failed");
    let frame = make_full_res_frame();

    let modes = [
        ("Raw", GpuViewMode::Raw),
        ("Intensity", GpuViewMode::Intensity),
        ("Pol0", GpuViewMode::Pol0),
        ("AoLP", GpuViewMode::AoLP),
        ("DoLP", GpuViewMode::DoLP),
        ("QuadView", GpuViewMode::QuadView),
    ];

    // Warmup
    for _ in 0..5 {
        cuda.process_frame(&frame, GpuViewMode::Intensity).unwrap();
    }

    println!("\n--- CUDA Kernel Benchmark (2448x2048 PolarizedMono8) ---");
    for (name, mode) in &modes {
        let n = 50;
        let start = Instant::now();
        for _ in 0..n {
            cuda.process_frame(&frame, *mode).unwrap();
        }
        let elapsed = start.elapsed();
        let avg_ms = elapsed.as_secs_f64() * 1000.0 / n as f64;
        let fps = n as f64 / elapsed.as_secs_f64();
        println!("{:12}: avg={:.2}ms  max_fps={:.0}", name, avg_ms, fps);
    }

    // Also benchmark readback
    let result = cuda
        .process_frame(&frame, GpuViewMode::Intensity)
        .unwrap();
    let mut rgba = vec![0u8; (result.width * result.height * 4) as usize];
    let n = 50;
    let start = Instant::now();
    for _ in 0..n {
        cuda.process_frame(&frame, GpuViewMode::Intensity).unwrap();
        cuda.read_output(&mut rgba).unwrap();
    }
    let elapsed = start.elapsed();
    let avg_ms = elapsed.as_secs_f64() * 1000.0 / n as f64;
    let fps = n as f64 / elapsed.as_secs_f64();
    println!("\n{:12}: avg={:.2}ms  max_fps={:.0}", "Full+Readback", avg_ms, fps);
    println!("Output size: {}x{} ({} bytes)", result.width, result.height, rgba.len());
}
