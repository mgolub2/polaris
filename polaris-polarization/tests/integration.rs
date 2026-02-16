use std::time::Duration;

use polaris_core::backend::mock::{MockBackend, TestPattern};
use polaris_core::backend::CameraBackend;
use polaris_core::pixel_format::PixelFormat;
use polaris_polarization::extract::extract_channels;
use polaris_polarization::stokes::compute_stokes;

#[test]
fn mock_to_stokes_pipeline() {
    let mut backend = MockBackend::new();
    backend.set_test_pattern(TestPattern::PolarizationSimulation);
    backend.connect("mock-phoenix-001").unwrap();
    backend.set_pixel_format(PixelFormat::PolarizedMono8).unwrap();
    backend.set_frame_rate(60.0).unwrap();

    let rx = backend.start_streaming().unwrap();
    let frame = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    backend.stop_streaming().unwrap();

    assert_eq!(frame.pixel_format, PixelFormat::PolarizedMono8);
    assert_eq!(frame.width, 2448);
    assert_eq!(frame.height, 2048);

    // Extract channels
    let channels = extract_channels(&frame).unwrap();
    assert_eq!(channels.width, 1224);
    assert_eq!(channels.height, 1024);
    assert_eq!(channels.i_0.len(), 1224 * 1024);

    // Compute Stokes parameters
    let stokes = compute_stokes(&channels);
    assert_eq!(stokes.s0.len(), channels.i_0.len());

    // Validate ranges
    for &v in &stokes.s0 {
        assert!(v >= 0.0, "S0 should be non-negative, got {v}");
    }
    for &v in &stokes.aolp {
        assert!(
            (0.0..=std::f32::consts::PI).contains(&v),
            "AoLP should be in [0, pi), got {v}"
        );
    }
    for &v in &stokes.dolp {
        assert!(
            (0.0..=1.0).contains(&v),
            "DoLP should be in [0, 1], got {v}"
        );
    }

    // Check that polarization simulation produces varying DoLP
    // (some regions should be polarized, some not)
    let high_dolp = stokes.dolp.iter().filter(|&&v| v > 0.5).count();
    let low_dolp = stokes.dolp.iter().filter(|&&v| v < 0.1).count();
    assert!(
        high_dolp > 1000,
        "Should have many high-DoLP pixels, got {high_dolp}"
    );
    assert!(
        low_dolp > 1000,
        "Should have many low-DoLP pixels (unpolarized regions), got {low_dolp}"
    );
}
