//! Integration test: real camera -> polarization pipeline.
//! Run with: cargo test -p polaris-polarization --test camera_polarization -- --ignored

#[cfg(feature = "aravis-backend")]
mod real_camera {
    use polaris_core::backend::aravis::AravisBackend;
    use polaris_core::backend::CameraBackend;
    use polaris_core::pixel_format::PixelFormat;
    use polaris_polarization::extract::extract_channels;
    use polaris_polarization::stokes::compute_stokes;

    const CAMERA_IP: &str = "192.168.4.162";

    #[test]
    #[ignore]
    fn real_camera_polarization_pipeline() {
        let mut backend = AravisBackend::new();
        backend.connect(CAMERA_IP).expect("connect");
        backend
            .set_pixel_format(PixelFormat::PolarizedMono8)
            .expect("set PolarizeMono8");

        let rx = backend.start_streaming().expect("start streaming");

        let frame = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("should receive a frame");

        backend.stop_streaming().expect("stop streaming");

        // Process through polarization pipeline
        let channels = extract_channels(&frame).expect("extract channels");
        assert_eq!(channels.width, 1224);
        assert_eq!(channels.height, 1024);

        let stokes = compute_stokes(&channels);

        // Validate ranges
        for &d in &stokes.dolp {
            assert!(
                (0.0..=1.0).contains(&d),
                "DoLP out of range: {d}"
            );
        }
        for &a in &stokes.aolp {
            assert!(
                (0.0..std::f32::consts::PI).contains(&a),
                "AoLP out of range: {a}"
            );
        }

        // Print summary statistics
        let n = stokes.s0.len() as f32;
        println!(
            "Stokes statistics from real camera:"
        );
        println!(
            "  S0:   mean={:.2}, min={:.2}, max={:.2}",
            stokes.s0.iter().sum::<f32>() / n,
            stokes.s0.iter().cloned().fold(f32::MAX, f32::min),
            stokes.s0.iter().cloned().fold(f32::MIN, f32::max),
        );
        println!(
            "  DoLP: mean={:.4}, min={:.4}, max={:.4}",
            stokes.dolp.iter().sum::<f32>() / n,
            stokes.dolp.iter().cloned().fold(f32::MAX, f32::min),
            stokes.dolp.iter().cloned().fold(f32::MIN, f32::max),
        );
        println!(
            "  AoLP: mean={:.4}, min={:.4}, max={:.4}",
            stokes.aolp.iter().sum::<f32>() / n,
            stokes.aolp.iter().cloned().fold(f32::MAX, f32::min),
            stokes.aolp.iter().cloned().fold(f32::MIN, f32::max),
        );

        // Reset camera
        backend.set_pixel_format(PixelFormat::Mono8).expect("reset");
        backend.disconnect().expect("disconnect");
    }
}
