use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::backend::{CameraBackend, CameraInfo, CameraParams};
use crate::error::{PolarisError, Result};
use crate::frame::Frame;
use crate::pixel_format::PixelFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestPattern {
    HorizontalGradient,
    Checkerboard,
    ColorBars,
    PolarizationSimulation,
    MovingStripe,
}

pub struct MockBackend {
    connected: bool,
    streaming: bool,
    stop_flag: Option<Arc<AtomicBool>>,
    stream_thread: Option<thread::JoinHandle<()>>,

    // Parameters
    exposure_us: f64,
    gain_db: f64,
    frame_rate: f64,
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    test_pattern: TestPattern,
    auto_exposure: bool,
}

impl MockBackend {
    pub fn new() -> Self {
        Self {
            connected: false,
            streaming: false,
            stop_flag: None,
            stream_thread: None,
            exposure_us: 10000.0,
            gain_db: 0.0,
            frame_rate: 30.0,
            pixel_format: PixelFormat::PolarizedMono8,
            width: 2448,
            height: 2048,
            test_pattern: TestPattern::PolarizationSimulation,
            auto_exposure: false,
        }
    }

    pub fn set_test_pattern(&mut self, pattern: TestPattern) {
        self.test_pattern = pattern;
    }

    pub fn set_resolution(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraBackend for MockBackend {
    fn enumerate(&mut self) -> Result<Vec<CameraInfo>> {
        Ok(vec![CameraInfo {
            id: "mock-phoenix-001".into(),
            model: "Phoenix PHX050S-P (Mock)".into(),
            serial: "MOCK-001".into(),
            vendor: "Lucid Vision (Mock)".into(),
        }])
    }

    fn connect(&mut self, camera_id: &str) -> Result<()> {
        if self.connected {
            return Err(PolarisError::AlreadyConnected);
        }
        if camera_id != "mock-phoenix-001" {
            return Err(PolarisError::CameraNotFound(camera_id.into()));
        }
        self.connected = true;
        log::info!("MockBackend: connected to {camera_id}");
        Ok(())
    }

    fn disconnect(&mut self) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if self.streaming {
            self.stop_streaming()?;
        }
        self.connected = false;
        log::info!("MockBackend: disconnected");
        Ok(())
    }

    fn is_connected(&self) -> bool {
        self.connected
    }

    fn get_params(&self) -> Result<CameraParams> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        Ok(CameraParams {
            exposure_us: self.exposure_us,
            gain_db: self.gain_db,
            frame_rate: self.frame_rate,
            pixel_format: self.pixel_format,
            width: self.width,
            height: self.height,
            max_width: 2448,
            max_height: 2048,
            exposure_range: (100.0, 1_000_000.0),
            gain_range: (0.0, 48.0),
            frame_rate_range: (1.0, 60.0),
            available_formats: vec![
                PixelFormat::Mono8,
                PixelFormat::Mono16,
                PixelFormat::RGB8,
                PixelFormat::BayerRG8,
                PixelFormat::PolarizedMono8,
                PixelFormat::PolarizedMono16,
            ],
        })
    }

    fn set_exposure(&mut self, exposure_us: f64) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if !(100.0..=1_000_000.0).contains(&exposure_us) {
            return Err(PolarisError::ParameterOutOfRange {
                name: "exposure_us".into(),
                value: exposure_us,
                min: 100.0,
                max: 1_000_000.0,
            });
        }
        self.exposure_us = exposure_us;
        Ok(())
    }

    fn set_gain(&mut self, gain_db: f64) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if !(0.0..=48.0).contains(&gain_db) {
            return Err(PolarisError::ParameterOutOfRange {
                name: "gain_db".into(),
                value: gain_db,
                min: 0.0,
                max: 48.0,
            });
        }
        self.gain_db = gain_db;
        Ok(())
    }

    fn set_frame_rate(&mut self, fps: f64) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if !(1.0..=60.0).contains(&fps) {
            return Err(PolarisError::ParameterOutOfRange {
                name: "frame_rate".into(),
                value: fps,
                min: 1.0,
                max: 60.0,
            });
        }
        self.frame_rate = fps;
        Ok(())
    }

    fn set_pixel_format(&mut self, format: PixelFormat) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        self.pixel_format = format;
        Ok(())
    }

    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        self.auto_exposure = enabled;
        Ok(())
    }

    fn auto_exposure(&self) -> Result<bool> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        Ok(self.auto_exposure)
    }

    fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if self.streaming {
            return Err(PolarisError::Other(
                "cannot change resolution while streaming".into(),
            ));
        }
        self.width = width;
        self.height = height;
        Ok(())
    }

    fn start_streaming(&mut self) -> Result<mpsc::Receiver<Frame>> {
        if !self.connected {
            return Err(PolarisError::NotConnected);
        }
        if self.streaming {
            return Err(PolarisError::AlreadyStreaming);
        }

        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        self.stop_flag = Some(stop.clone());

        let width = self.width;
        let height = self.height;
        let pixel_format = self.pixel_format;
        let frame_rate = self.frame_rate;
        let exposure_us = self.exposure_us;
        let gain_db = self.gain_db;
        let test_pattern = self.test_pattern;

        let handle = thread::spawn(move || {
            let frame_interval = Duration::from_secs_f64(1.0 / frame_rate);
            let mut frame_id = 0u64;
            let start = Instant::now();

            while !stop.load(Ordering::Relaxed) {
                let timestamp_ns = start.elapsed().as_nanos() as u64;
                let data = generate_frame(
                    width,
                    height,
                    pixel_format,
                    test_pattern,
                    frame_id,
                    exposure_us,
                    gain_db,
                );
                let frame = Frame::new(data, width, height, pixel_format, timestamp_ns, frame_id);
                if tx.send(frame).is_err() {
                    break; // receiver dropped
                }
                frame_id += 1;
                thread::sleep(frame_interval);
            }
            log::info!("MockBackend: streaming thread exiting after {frame_id} frames");
        });

        self.stream_thread = Some(handle);
        self.streaming = true;
        log::info!("MockBackend: streaming started");
        Ok(rx)
    }

    fn stop_streaming(&mut self) -> Result<()> {
        if !self.streaming {
            return Err(PolarisError::NotStreaming);
        }
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(handle) = self.stream_thread.take() {
            let _ = handle.join();
        }
        self.streaming = false;
        log::info!("MockBackend: streaming stopped");
        Ok(())
    }

    fn is_streaming(&self) -> bool {
        self.streaming
    }
}

impl Drop for MockBackend {
    fn drop(&mut self) {
        if self.streaming {
            let _ = self.stop_streaming();
        }
    }
}

// ---------------------------------------------------------------------------
// Frame generation
// ---------------------------------------------------------------------------

fn generate_frame(
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    pattern: TestPattern,
    frame_id: u64,
    exposure_us: f64,
    gain_db: f64,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let npix = w * h;
    let brightness = compute_brightness(exposure_us, gain_db);

    match pixel_format {
        PixelFormat::Mono8 | PixelFormat::PolarizedMono8 | PixelFormat::BayerRG8 => {
            let mut buf = vec![0u8; npix];
            fill_pattern_u8(&mut buf, w, h, pixel_format, pattern, frame_id, brightness);
            buf
        }
        PixelFormat::Mono16 | PixelFormat::PolarizedMono16 | PixelFormat::BayerRG16
        | PixelFormat::Mono12 | PixelFormat::PolarizedMono12 | PixelFormat::BayerRG12 => {
            let max_val = pixel_format.max_value();
            let mut buf = vec![0u8; npix * 2];
            fill_pattern_u16(&mut buf, w, h, pixel_format, pattern, frame_id, brightness, max_val);
            buf
        }
        PixelFormat::RGB8 => {
            let mut buf = vec![0u8; npix * 3];
            fill_pattern_rgb8(&mut buf, w, h, pattern, frame_id, brightness);
            buf
        }
    }
}

fn compute_brightness(exposure_us: f64, gain_db: f64) -> f64 {
    // Simulate brightness: normalized exposure * gain multiplier
    let norm_exp = (exposure_us / 10000.0).clamp(0.1, 10.0);
    let gain_mult = 10.0f64.powf(gain_db / 20.0);
    (norm_exp * gain_mult).clamp(0.1, 10.0)
}

fn fill_pattern_u8(
    buf: &mut [u8],
    w: usize,
    h: usize,
    _pixel_format: PixelFormat,
    pattern: TestPattern,
    frame_id: u64,
    brightness: f64,
) {
    match pattern {
        TestPattern::HorizontalGradient => {
            for y in 0..h {
                for x in 0..w {
                    let v = ((x as f64 / w as f64) * 255.0 * brightness).clamp(0.0, 255.0) as u8;
                    buf[y * w + x] = v;
                }
            }
        }
        TestPattern::Checkerboard => {
            let block = 64;
            for y in 0..h {
                for x in 0..w {
                    let check = ((x / block) + (y / block)) % 2;
                    let v = if check == 0 {
                        (200.0 * brightness).clamp(0.0, 255.0) as u8
                    } else {
                        (55.0 * brightness).clamp(0.0, 255.0) as u8
                    };
                    buf[y * w + x] = v;
                }
            }
        }
        TestPattern::ColorBars => {
            // For mono, use luminance of SMPTE bars
            let bars: [u8; 8] = [180, 162, 131, 112, 84, 65, 35, 16];
            for y in 0..h {
                for x in 0..w {
                    let bar = (x * 8) / w;
                    let v = (bars[bar.min(7)] as f64 * brightness).clamp(0.0, 255.0) as u8;
                    buf[y * w + x] = v;
                }
            }
        }
        TestPattern::MovingStripe => {
            let stripe_width = 100;
            let period = w + stripe_width;
            let pos = (frame_id as usize * 4) % period;
            for y in 0..h {
                for x in 0..w {
                    let in_stripe = x >= pos.saturating_sub(stripe_width) && x < pos;
                    let v = if in_stripe {
                        (220.0 * brightness).clamp(0.0, 255.0) as u8
                    } else {
                        (30.0 * brightness).clamp(0.0, 255.0) as u8
                    };
                    buf[y * w + x] = v;
                }
            }
        }
        TestPattern::PolarizationSimulation => {
            fill_polarization_u8(buf, w, h, frame_id, brightness);
        }
    }
}

/// Generate quad-Bayer polarization pattern with spatially varying polarization.
/// IMX250MZR superpixel layout:
///   (0,0) = 90deg, (1,0) = 45deg
///   (0,1) = 135deg, (1,1) = 0deg
fn fill_polarization_u8(buf: &mut [u8], w: usize, h: usize, _frame_id: u64, brightness: f64) {
    let fw = w as f64;
    let fh = h as f64;

    for y in 0..h {
        for x in 0..w {
            // Determine which polarizer angle this pixel has
            let angle_deg = match (x % 2, y % 2) {
                (0, 0) => 90.0_f64,
                (1, 0) => 45.0,
                (0, 1) => 135.0,
                _ => 0.0, // (1,1)
            };
            let angle_rad = angle_deg.to_radians();

            // Spatially varying polarization state
            let fx = x as f64 / fw;
            let fy = y as f64 / fh;

            // Define regions:
            //   Left third:   horizontal (AoLP = 0 deg), high DoLP
            //   Center third: 45 deg, high DoLP
            //   Right third:  vertical (AoLP = 90 deg), high DoLP
            //   Top/bottom border: unpolarized (low DoLP)

            let (aolp, dolp, intensity) = if fy < 0.15 || fy > 0.85 {
                // Unpolarized background
                (0.0, 0.0, 0.5)
            } else if fx < 0.33 {
                // Horizontally polarized
                (0.0_f64, 0.85, 0.7)
            } else if fx < 0.66 {
                // 45-degree polarized
                (std::f64::consts::FRAC_PI_4, 0.85, 0.7)
            } else {
                // Vertically polarized
                (std::f64::consts::FRAC_PI_2, 0.85, 0.7)
            };

            // Malus's law: I = I_unpol * (1 + DoLP * cos(2*(angle - AoLP))) / 2
            // Normalized so max = intensity
            let malus = intensity * (1.0 + dolp * (2.0 * (angle_rad - aolp)).cos());
            let v = (malus * 255.0 * brightness * 0.5).clamp(0.0, 255.0) as u8;

            buf[y * w + x] = v;
        }
    }
}

fn fill_pattern_u16(
    buf: &mut [u8],
    w: usize,
    h: usize,
    pixel_format: PixelFormat,
    pattern: TestPattern,
    frame_id: u64,
    brightness: f64,
    max_val: u16,
) {
    // Generate 8-bit pattern then scale up
    let mut tmp = vec![0u8; w * h];
    fill_pattern_u8(&mut tmp, w, h, pixel_format, pattern, frame_id, brightness);
    let scale = max_val as f64 / 255.0;
    for i in 0..(w * h) {
        let v = (tmp[i] as f64 * scale).clamp(0.0, max_val as f64) as u16;
        let bytes = v.to_le_bytes();
        buf[i * 2] = bytes[0];
        buf[i * 2 + 1] = bytes[1];
    }
}

fn fill_pattern_rgb8(
    buf: &mut [u8],
    w: usize,
    h: usize,
    pattern: TestPattern,
    frame_id: u64,
    brightness: f64,
) {
    match pattern {
        TestPattern::ColorBars => {
            // SMPTE color bars
            let bars: [(u8, u8, u8); 8] = [
                (192, 192, 192), // white
                (192, 192, 0),   // yellow
                (0, 192, 192),   // cyan
                (0, 192, 0),     // green
                (192, 0, 192),   // magenta
                (192, 0, 0),     // red
                (0, 0, 192),     // blue
                (0, 0, 0),       // black
            ];
            for y in 0..h {
                for x in 0..w {
                    let bar = (x * 8) / w;
                    let (r, g, b) = bars[bar.min(7)];
                    let idx = (y * w + x) * 3;
                    buf[idx] = (r as f64 * brightness).clamp(0.0, 255.0) as u8;
                    buf[idx + 1] = (g as f64 * brightness).clamp(0.0, 255.0) as u8;
                    buf[idx + 2] = (b as f64 * brightness).clamp(0.0, 255.0) as u8;
                }
            }
        }
        _ => {
            // For other patterns, generate mono then replicate to RGB
            let mut mono = vec![0u8; w * h];
            fill_pattern_u8(&mut mono, w, h, PixelFormat::Mono8, pattern, frame_id, brightness);
            for i in 0..(w * h) {
                let idx = i * 3;
                buf[idx] = mono[i];
                buf[idx + 1] = mono[i];
                buf[idx + 2] = mono[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_enumerate() {
        let mut backend = MockBackend::new();
        let cameras = backend.enumerate().unwrap();
        assert_eq!(cameras.len(), 1);
        assert_eq!(cameras[0].id, "mock-phoenix-001");
    }

    #[test]
    fn test_mock_connect_disconnect() {
        let mut backend = MockBackend::new();
        assert!(!backend.is_connected());
        backend.connect("mock-phoenix-001").unwrap();
        assert!(backend.is_connected());
        assert!(backend.connect("mock-phoenix-001").is_err());
        backend.disconnect().unwrap();
        assert!(!backend.is_connected());
    }

    #[test]
    fn test_mock_streaming() {
        let mut backend = MockBackend::new();
        backend.connect("mock-phoenix-001").unwrap();
        backend.set_frame_rate(60.0).unwrap();

        let rx = backend.start_streaming().unwrap();
        // Receive a few frames
        let frame = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(frame.width, 2448);
        assert_eq!(frame.height, 2048);
        assert_eq!(frame.pixel_format, PixelFormat::PolarizedMono8);
        assert_eq!(frame.data.len(), frame.expected_size());

        backend.stop_streaming().unwrap();
        assert!(!backend.is_streaming());
    }

    #[test]
    fn test_mock_params() {
        let mut backend = MockBackend::new();
        backend.connect("mock-phoenix-001").unwrap();

        backend.set_exposure(5000.0).unwrap();
        backend.set_gain(12.0).unwrap();
        backend.set_frame_rate(15.0).unwrap();
        backend.set_pixel_format(PixelFormat::Mono8).unwrap();

        let params = backend.get_params().unwrap();
        assert_eq!(params.exposure_us, 5000.0);
        assert_eq!(params.gain_db, 12.0);
        assert_eq!(params.frame_rate, 15.0);
        assert_eq!(params.pixel_format, PixelFormat::Mono8);
    }

    #[test]
    fn test_mock_param_range() {
        let mut backend = MockBackend::new();
        backend.connect("mock-phoenix-001").unwrap();
        assert!(backend.set_exposure(0.0).is_err());
        assert!(backend.set_gain(-1.0).is_err());
        assert!(backend.set_frame_rate(100.0).is_err());
    }

    #[test]
    fn test_polarization_pattern_values() {
        let mut buf = vec![0u8; 100 * 100];
        fill_polarization_u8(&mut buf, 100, 100, 0, 1.0);
        // Should have non-zero values
        let sum: u64 = buf.iter().map(|&v| v as u64).sum();
        assert!(sum > 0, "polarization pattern should generate non-zero pixels");
    }
}
