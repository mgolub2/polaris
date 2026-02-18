//! Integration test: CUDA pipeline with real camera.
//!
//! This test requires:
//! - A Lucid Vision Phoenix camera on the same subnet as the host
//! - The aravis system library (libaravis-dev / aravis-0.8)
//! - GigE Vision streaming requires same-subnet L2 connectivity
//!
//! Run with:
//!   cargo test -p polaris-cuda --features camera-test --test camera_cuda_test --release -- --ignored --nocapture --test-threads=1

#![cfg(feature = "camera-test")]

use polaris_core::backend::aravis::AravisBackend;
use polaris_core::backend::CameraBackend;
use polaris_cuda::{CudaProcessor, GpuViewMode};
use std::time::{Duration, Instant};

/// Connect to camera via AravisBackend.
fn connect_camera() -> AravisBackend {
    let mut backend = AravisBackend::new();
    let cameras = backend.enumerate().expect("Failed to enumerate cameras");
    assert!(!cameras.is_empty(), "No cameras found");
    for cam in &cameras {
        println!(
            "  Camera: id={} model={} serial={} vendor={}",
            cam.id, cam.model, cam.serial, cam.vendor
        );
    }

    // Connect by enumerated device ID (more reliable than hardcoded IP
    // since aravis resolves the right interface automatically).
    let camera_id = &cameras[0].id;
    println!("Connecting to: {camera_id}");

    backend
        .connect(camera_id)
        .expect("Failed to connect to camera");

    let params = backend.get_params().expect("Failed to get params");
    println!(
        "Camera: {}x{} {:?}",
        params.width, params.height, params.pixel_format
    );
    backend
}

/// Run a test body with a camera backend, ensuring cleanup happens even on panic.
fn with_camera<F: FnOnce(&mut AravisBackend)>(body: F) {
    let mut backend = connect_camera();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        body(&mut backend);
    }));
    if backend.is_streaming() {
        let _ = backend.stop_streaming();
    }
    if backend.is_connected() {
        let _ = backend.disconnect();
    }
    // Brief delay for camera to release GigE control channel before next test
    std::thread::sleep(Duration::from_secs(2));
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}

#[test]
#[ignore] // Requires real camera + same-subnet connectivity
fn test_cuda_pipeline_with_camera() {
    with_camera(|backend| {
        let mut cuda = CudaProcessor::new().expect("CUDA init failed");
        let rx = backend
            .start_streaming()
            .expect("Failed to start streaming (is the host on the camera's subnet?)");

        let mut frame_count = 0u64;
        let mut total_gpu_ms = 0.0f64;
        let start = Instant::now();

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

        assert!(fps >= 20.0, "FPS too low: {fps:.1}");
        assert!(avg_gpu < 10.0, "GPU time too high: {avg_gpu:.2}ms");
    });
}

#[test]
#[ignore] // Requires real camera + same-subnet connectivity
fn test_cuda_all_view_modes_with_camera() {
    with_camera(|backend| {
        let mut cuda = CudaProcessor::new().expect("CUDA init failed");
        let rx = backend
            .start_streaming()
            .expect("Failed to start streaming (is the host on the camera's subnet?)");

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
            let frame = rx.recv_timeout(Duration::from_secs(2)).expect("Timeout");

            let result = cuda
                .process_frame(&frame, *mode)
                .expect("CUDA process failed");
            let mut rgba = vec![0u8; (result.width * result.height * 4) as usize];
            cuda.read_output(&mut rgba).expect("Read output failed");

            let non_zero = rgba.iter().any(|&b| b != 0);
            println!(
                "{:?}: {}x{} non_zero={}",
                mode, result.width, result.height, non_zero
            );
            assert!(non_zero, "All-zero output for mode {:?}", mode);
        }
    });
}
