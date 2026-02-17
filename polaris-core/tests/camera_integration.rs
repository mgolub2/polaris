//! Integration tests that connect to the real camera at 192.168.4.162.
//! Run with: cargo test -p polaris-core --test camera_integration -- --ignored
//!
//! These tests require:
//! - A Lucid TRI050S1-P camera at 192.168.4.162
//! - The aravis C library installed (pkg-config aravis-0.8)
//! - Firewall open for camera subnet UDP streaming

#[cfg(feature = "aravis-backend")]
mod real_camera {
    use polaris_core::backend::aravis::AravisBackend;
    use polaris_core::backend::CameraBackend;
    use polaris_core::pixel_format::PixelFormat;

    const CAMERA_IP: &str = "192.168.4.162";

    /// Single comprehensive test — only one test can use the camera at a time,
    /// so we do everything in one function to avoid parallel access issues.
    #[test]
    #[ignore]
    fn camera_full_integration() {
        let mut backend = AravisBackend::new();

        // --- Connect ---
        backend.connect(CAMERA_IP).expect("connect to camera");
        assert!(backend.is_connected());

        // --- Read params ---
        let params = backend.get_params().expect("get_params");
        println!("Camera: {}x{}, {}", params.width, params.height, params.pixel_format);
        println!("Exposure: {:.1}us, Gain: {:.1}dB, FPS: {:.1}", params.exposure_us, params.gain_db, params.frame_rate);
        println!("Available formats: {:?}", params.available_formats);

        assert_eq!(params.width, 2448);
        assert_eq!(params.height, 2048);
        assert!(params.exposure_us > 0.0);
        assert!(params.gain_db >= 0.0);
        assert!(!params.available_formats.is_empty());
        assert!(params.available_formats.contains(&PixelFormat::PolarizedMono8));
        assert!(params.available_formats.contains(&PixelFormat::Mono8));

        // --- Set pixel format ---
        backend
            .set_pixel_format(PixelFormat::PolarizedMono8)
            .expect("set PolarizeMono8");
        let params = backend.get_params().expect("get params after format change");
        assert_eq!(params.pixel_format, PixelFormat::PolarizedMono8);

        backend
            .set_pixel_format(PixelFormat::Mono8)
            .expect("set Mono8");
        let params = backend.get_params().expect("get params after format change");
        assert_eq!(params.pixel_format, PixelFormat::Mono8);

        // --- Stream Mono8 ---
        let rx = backend.start_streaming().expect("start Mono8 streaming");
        assert!(backend.is_streaming());

        let mut frames = Vec::new();
        for i in 0..3 {
            match rx.recv_timeout(std::time::Duration::from_secs(5)) {
                Ok(frame) => {
                    println!("Mono8 frame {i}: {}x{} len={}", frame.width, frame.height, frame.data.len());
                    frames.push(frame);
                }
                Err(e) => panic!("timeout waiting for Mono8 frame {i}: {e}"),
            }
        }

        backend.stop_streaming().expect("stop Mono8 streaming");
        assert!(!backend.is_streaming());

        assert_eq!(frames.len(), 3);
        for frame in &frames {
            assert_eq!(frame.width, 2448);
            assert_eq!(frame.height, 2048);
            assert_eq!(frame.pixel_format, PixelFormat::Mono8);
            assert_eq!(frame.data.len(), 2448 * 2048);
            let nonzero = frame.data.iter().filter(|&&b| b > 0).count();
            assert!(nonzero > 0, "frame should have non-zero pixels");
        }

        // --- Stream PolarizedMono8 ---
        backend
            .set_pixel_format(PixelFormat::PolarizedMono8)
            .expect("set PolarizeMono8 for streaming");

        let rx = backend.start_streaming().expect("start polarized streaming");

        let frame = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("should receive polarized frame");

        backend.stop_streaming().expect("stop polarized streaming");

        println!(
            "Polarized frame: {}x{} {:?} len={}",
            frame.width, frame.height, frame.pixel_format, frame.data.len()
        );
        assert_eq!(frame.width, 2448);
        assert_eq!(frame.height, 2048);
        assert_eq!(frame.pixel_format, PixelFormat::PolarizedMono8);
        assert_eq!(frame.data.len(), 2448 * 2048);

        // --- Cleanup ---
        backend
            .set_pixel_format(PixelFormat::Mono8)
            .expect("reset to Mono8");
        backend.disconnect().expect("disconnect");
        assert!(!backend.is_connected());

        println!("All camera integration checks passed!");
    }
}
