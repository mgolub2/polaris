//! Integration test: CUDA pipeline with real camera at 192.168.4.162
//!
//! This test requires:
//! - A Lucid Vision Phoenix camera at 192.168.4.162
//! - The aravis system library (libaravis-dev / aravis-0.8)
//!
//! Run with:
//!   cargo test -p polaris-cuda --features camera-test --test camera_cuda_test -- --ignored --nocapture

#![cfg(feature = "camera-test")]

use polaris_core::backend::aravis::AravisBackend;
use polaris_core::backend::CameraBackend;
use polaris_cuda::{CudaProcessor, GpuViewMode};
use std::time::{Duration, Instant};

#[test]
#[ignore] // Requires real camera
fn test_cuda_pipeline_with_camera() {
    let mut backend = AravisBackend::new();
    let cameras = backend.enumerate().expect("Failed to enumerate cameras");
    assert!(!cameras.is_empty(), "No cameras found");

    backend
        .connect("192.168.4.162")
        .expect("Failed to connect to camera");
    let params = backend.get_params().expect("Failed to get params");
    println!(
        "Camera: {}x{} {:?}",
        params.width, params.height, params.pixel_format
    );

    let mut cuda = CudaProcessor::new().expect("CUDA init failed");
    let rx = backend
        .start_streaming()
        .expect("Failed to start streaming");

    let mut frame_count = 0u64;
    let mut total_gpu_ms = 0.0f64;
    let start = Instant::now();

    // Process 100 frames through CUDA pipeline
    while frame_count < 100 {
        let frame = match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(f) => f,
            Err(_) => panic!("Timeout waiting for frame {}", frame_count),
        };

        let gpu_start = Instant::now();
        let result = cuda
            .process_frame(&frame, GpuViewMode::AoLP)
            .expect("CUDA process failed");
        let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;
        total_gpu_ms += gpu_ms;

        let mut rgba = vec![0u8; (result.width * result.height * 4) as usize];
        cuda.read_output(&mut rgba).expect("Read output failed");

        frame_count += 1;
        if frame_count % 10 == 0 {
            println!(
                "Frame {}: {}x{} GPU={:.2}ms",
                frame_count, result.width, result.height, gpu_ms
            );
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let avg_gpu = total_gpu_ms / frame_count as f64;
    let fps = frame_count as f64 / elapsed;

    println!("\n--- Results ---");
    println!("Frames: {frame_count}");
    println!("Total time: {elapsed:.2}s");
    println!("Average FPS: {fps:.1}");
    println!("Average GPU time: {avg_gpu:.2}ms");

    backend.stop_streaming().expect("Failed to stop");
    backend.disconnect().expect("Failed to disconnect");

    assert!(fps >= 20.0, "FPS too low: {fps:.1}");
    assert!(avg_gpu < 10.0, "GPU time too high: {avg_gpu:.2}ms");
}

#[test]
#[ignore] // Requires real camera
fn test_cuda_all_view_modes_with_camera() {
    let mut backend = AravisBackend::new();
    backend
        .connect("192.168.4.162")
        .expect("Failed to connect");
    let params = backend.get_params().expect("Failed to get params");
    println!(
        "Camera: {}x{} {:?}",
        params.width, params.height, params.pixel_format
    );

    let mut cuda = CudaProcessor::new().expect("CUDA init failed");
    let rx = backend
        .start_streaming()
        .expect("Failed to start streaming");

    let modes = [
        GpuViewMode::Raw,
        GpuViewMode::Intensity,
        GpuViewMode::Pol0,
        GpuViewMode::Pol45,
        GpuViewMode::Pol90,
        GpuViewMode::Pol135,
        GpuViewMode::AoLP,
        GpuViewMode::DoLP,
        GpuViewMode::QuadView,
    ];

    for mode in &modes {
        // Drain to get a fresh frame
        let frame = rx.recv_timeout(Duration::from_secs(2)).expect("Timeout");

        let result = cuda
            .process_frame(&frame, *mode)
            .expect("CUDA process failed");
        let mut rgba = vec![0u8; (result.width * result.height * 4) as usize];
        cuda.read_output(&mut rgba).expect("Read output failed");

        // Basic sanity: verify we got non-zero output
        let non_zero = rgba.iter().any(|&b| b != 0);
        println!("{:?}: {}x{} non_zero={}", mode, result.width, result.height, non_zero);
        assert!(non_zero, "All-zero output for mode {:?}", mode);
    }

    backend.stop_streaming().expect("Failed to stop");
    backend.disconnect().expect("Failed to disconnect");
}
