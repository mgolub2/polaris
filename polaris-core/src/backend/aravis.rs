use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;

use aravis::prelude::*;

use crate::backend::{CameraBackend, CameraInfo, CameraParams};
use crate::error::{PolarisError, Result};
use crate::frame::Frame;
use crate::pixel_format::PixelFormat;

/// Maps our PixelFormat to the camera's GenICam pixel format string.
fn our_format_to_camera_string(pf: PixelFormat) -> &'static str {
    match pf {
        PixelFormat::Mono8 => "Mono8",
        PixelFormat::Mono12 => "Mono12",
        PixelFormat::Mono16 => "Mono16",
        PixelFormat::PolarizedMono8 => "PolarizeMono8",
        PixelFormat::PolarizedMono12 => "PolarizeMono12",
        PixelFormat::PolarizedMono16 => "PolarizeMono16",
        PixelFormat::RGB8 => "RGB8",
        PixelFormat::BayerRG8 => "BayerRG8",
        PixelFormat::BayerRG12 => "BayerRG12",
        PixelFormat::BayerRG16 => "BayerRG16",
    }
}

/// Maps a camera pixel format string name to our PixelFormat.
fn camera_string_to_our_format(s: &str) -> Option<PixelFormat> {
    match s {
        "Mono8" => Some(PixelFormat::Mono8),
        "Mono10" | "Mono10p" | "Mono10Packed" | "Mono12" | "Mono12p" | "Mono12Packed" => {
            Some(PixelFormat::Mono12)
        }
        "Mono16" => Some(PixelFormat::Mono16),
        "PolarizeMono8" => Some(PixelFormat::PolarizedMono8),
        "PolarizeMono12" | "PolarizeMono12p" | "PolarizeMono12Packed" => {
            Some(PixelFormat::PolarizedMono12)
        }
        "PolarizeMono16" => Some(PixelFormat::PolarizedMono16),
        "BayerRG8" => Some(PixelFormat::BayerRG8),
        "BayerRG12" => Some(PixelFormat::BayerRG12),
        "BayerRG16" => Some(PixelFormat::BayerRG16),
        "RGB8" | "RGB8Packed" => Some(PixelFormat::RGB8),
        _ => None,
    }
}

/// GigE Vision camera backend using the aravis library.
pub struct AravisBackend {
    camera: Option<aravis::Camera>,
    connected: bool,
    streaming: bool,
    stop_flag: Option<Arc<AtomicBool>>,
    stream_thread: Option<thread::JoinHandle<()>>,
    current_format: PixelFormat,
}

impl AravisBackend {
    pub fn new() -> Self {
        Self {
            camera: None,
            connected: false,
            streaming: false,
            stop_flag: None,
            stream_thread: None,
            current_format: PixelFormat::Mono8,
        }
    }

    fn cam(&self) -> Result<&aravis::Camera> {
        self.camera.as_ref().ok_or(PolarisError::NotConnected)
    }

    fn read_available_formats(&self) -> Vec<PixelFormat> {
        let cam = match self.cam() {
            Ok(c) => c,
            Err(_) => return vec![],
        };
        match cam.dup_available_pixel_formats_as_strings() {
            Ok(formats) => formats
                .iter()
                .filter_map(|s| camera_string_to_our_format(s.as_str()))
                .collect(),
            Err(_) => vec![PixelFormat::Mono8],
        }
    }

    fn read_current_format(&self) -> PixelFormat {
        let cam = match self.cam() {
            Ok(c) => c,
            Err(_) => return PixelFormat::Mono8,
        };
        match cam.string("PixelFormat") {
            Ok(s) => camera_string_to_our_format(&s).unwrap_or(PixelFormat::Mono8),
            Err(_) => PixelFormat::Mono8,
        }
    }
}

impl CameraBackend for AravisBackend {
    fn enumerate(&mut self) -> Result<Vec<CameraInfo>> {
        let devices = unsafe { aravis::get_device_list() };
        let mut cameras = Vec::new();
        for dev in &devices {
            cameras.push(CameraInfo {
                id: dev.id.to_string_lossy().into_owned(),
                model: dev.model.to_string_lossy().into_owned(),
                serial: dev.physical_id.to_string_lossy().into_owned(),
                vendor: dev.vendor.to_string_lossy().into_owned(),
            });
        }
        Ok(cameras)
    }

    fn connect(&mut self, camera_id: &str) -> Result<()> {
        if self.connected {
            return Err(PolarisError::AlreadyConnected);
        }

        let camera = aravis::Camera::new(Some(camera_id))
            .map_err(|e| PolarisError::Other(format!("connect to {camera_id}: {e}")))?;

        // Auto-negotiate GigE packet size for best throughput.
        // Note: gv_auto_packet_size can fail on some network configurations
        // (e.g. cross-subnet) without affecting basic operation.  If it fails,
        // we fall back to setting a safe default packet size manually.
        match camera.gv_auto_packet_size() {
            Ok(()) => {}
            Err(e) => {
                log::warn!("Failed to auto-negotiate packet size: {e}");
                // Use a safe 1500-byte packet size (standard Ethernet MTU)
                if let Err(e2) = camera.gv_set_packet_size(1500) {
                    log::warn!("Failed to set fallback packet size: {e2}");
                }
            }
        }

        self.camera = Some(camera);
        self.connected = true;
        self.current_format = self.read_current_format();

        log::info!(
            "Connected to camera {camera_id}, format: {}",
            self.current_format.display_name()
        );
        Ok(())
    }

    fn disconnect(&mut self) -> Result<()> {
        if self.streaming {
            self.stop_streaming()?;
        }
        self.camera = None;
        self.connected = false;
        Ok(())
    }

    fn is_connected(&self) -> bool {
        self.connected
    }

    fn get_params(&self) -> Result<CameraParams> {
        let cam = self.cam()?;

        let exposure = cam
            .exposure_time()
            .map_err(|e| PolarisError::Other(format!("read exposure: {e}")))?;
        let (exp_min, exp_max) = cam.exposure_time_bounds().unwrap_or((33.0, 1_000_000.0));

        let gain = cam
            .gain()
            .map_err(|e| PolarisError::Other(format!("read gain: {e}")))?;
        let (gain_min, gain_max) = cam.gain_bounds().unwrap_or((0.0, 48.0));

        let frame_rate = cam.frame_rate().unwrap_or(21.0);
        let (fr_min, fr_max) = cam.frame_rate_bounds().unwrap_or((0.1, 30.0));

        let (_, _, width, height) = cam
            .region()
            .map_err(|e| PolarisError::Other(format!("read region: {e}")))?;

        let available_formats = self.read_available_formats();

        let (_, max_w) = cam.width_bounds().unwrap_or((1, 2448));
        let (_, max_h) = cam.height_bounds().unwrap_or((1, 2048));

        Ok(CameraParams {
            exposure_us: exposure,
            gain_db: gain,
            frame_rate,
            pixel_format: self.current_format,
            width: width as u32,
            height: height as u32,
            max_width: max_w as u32,
            max_height: max_h as u32,
            exposure_range: (exp_min, exp_max),
            gain_range: (gain_min, gain_max),
            frame_rate_range: (fr_min, fr_max),
            available_formats,
        })
    }

    fn set_exposure(&mut self, exposure_us: f64) -> Result<()> {
        self.cam()?
            .set_exposure_time(exposure_us)
            .map_err(|e| PolarisError::Other(format!("set exposure: {e}")))
    }

    fn set_gain(&mut self, gain_db: f64) -> Result<()> {
        self.cam()?
            .set_gain(gain_db)
            .map_err(|e| PolarisError::Other(format!("set gain: {e}")))
    }

    fn set_frame_rate(&mut self, fps: f64) -> Result<()> {
        self.cam()?
            .set_frame_rate(fps)
            .map_err(|e| PolarisError::Other(format!("set frame rate: {e}")))
    }

    fn set_pixel_format(&mut self, format: PixelFormat) -> Result<()> {
        if self.streaming {
            return Err(PolarisError::Other(
                "cannot change pixel format while streaming".into(),
            ));
        }
        let cam = self.cam()?;
        let fmt_str = our_format_to_camera_string(format);
        cam.set_pixel_format_from_string(fmt_str)
            .map_err(|e| PolarisError::Other(format!("set pixel format to {fmt_str}: {e}")))?;
        self.current_format = format;
        Ok(())
    }

    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        let cam = self.cam()?;
        let mode = if enabled {
            aravis::Auto::Continuous
        } else {
            aravis::Auto::Off
        };
        cam.set_exposure_time_auto(mode)
            .map_err(|e| PolarisError::Other(format!("set auto exposure: {e}")))
    }

    fn auto_exposure(&self) -> Result<bool> {
        let cam = self.cam()?;
        let mode = cam
            .exposure_time_auto()
            .map_err(|e| PolarisError::Other(format!("read auto exposure: {e}")))?;
        Ok(matches!(mode, aravis::Auto::Continuous | aravis::Auto::Once))
    }

    fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        if self.streaming {
            return Err(PolarisError::Other(
                "cannot change resolution while streaming".into(),
            ));
        }
        let cam = self.cam()?;
        // Round to even for sensor alignment
        let w = (width & !1) as i32;
        let h = (height & !1) as i32;
        let (_, max_w) = cam.width_bounds().unwrap_or((1, 2448));
        let (_, max_h) = cam.height_bounds().unwrap_or((1, 2048));
        // Center the ROI
        let offset_x = (max_w - w) / 2;
        let offset_y = (max_h - h) / 2;
        cam.set_region(offset_x, offset_y, w, h)
            .map_err(|e| PolarisError::Other(format!("set region: {e}")))?;
        Ok(())
    }

    fn start_streaming(&mut self) -> Result<mpsc::Receiver<Frame>> {
        if self.streaming {
            return Err(PolarisError::AlreadyStreaming);
        }

        // Read current state before borrowing cam mutably
        let our_format = self.current_format;

        let cam = self.camera.as_ref().ok_or(PolarisError::NotConnected)?;

        let pixel_format_arv = cam
            .pixel_format()
            .map_err(|e| PolarisError::Other(format!("read pixel format: {e}")))?;
        let (_, _, width, height) = cam
            .region()
            .map_err(|e| PolarisError::Other(format!("read region: {e}")))?;

        // Create stream
        let stream = cam
            .create_stream()
            .map_err(|e| PolarisError::Other(format!("create stream: {e}")))?;

        // Pre-allocate buffers (10 for smooth pipelining)
        let make_buffer = move || {
            aravis::Buffer::new_leaked_image(pixel_format_arv, width as usize, height as usize)
        };
        for _ in 0..10 {
            stream.push_buffer(make_buffer());
        }

        // Start continuous acquisition
        cam.set_acquisition_mode(aravis::AcquisitionMode::Continuous)
            .map_err(|e| PolarisError::Other(format!("set acquisition mode: {e}")))?;
        cam.start_acquisition()
            .map_err(|e| PolarisError::Other(format!("start acquisition: {e}")))?;

        let (tx, rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop = stop_flag.clone();
        let w = width as u32;
        let h = height as u32;

        let handle = thread::spawn(move || {
            let mut frame_id: u64 = 0;
            while !stop.load(Ordering::Relaxed) {
                // 500ms timeout so we check stop_flag periodically
                if let Some(buffer) = stream.timeout_pop_buffer(500_000) {
                    let success = buffer.status() == aravis::BufferStatus::Success;
                    let timestamp = buffer.timestamp() as u64;

                    // Reclaim the leaked Box<[u8]> backing data to prevent
                    // memory leak.  new_leaked_image uses std::mem::forget;
                    // into_boxed_slice takes ownership back so the data is
                    // freed when the Vec/Box drops.
                    let data = Vec::from(unsafe { buffer.into_boxed_slice() });

                    if success {
                        let frame = Frame::new(data, w, h, our_format, timestamp, frame_id);
                        frame_id += 1;
                        if tx.send(frame).is_err() {
                            break;
                        }
                    }

                    // Push a fresh buffer for the next capture
                    stream.push_buffer(make_buffer());
                }
            }
        });

        self.stop_flag = Some(stop_flag);
        self.stream_thread = Some(handle);
        self.streaming = true;

        Ok(rx)
    }

    fn stop_streaming(&mut self) -> Result<()> {
        if !self.streaming {
            return Err(PolarisError::NotStreaming);
        }

        if let Some(flag) = &self.stop_flag {
            flag.store(true, Ordering::Relaxed);
        }

        if let Some(handle) = self.stream_thread.take() {
            let _ = handle.join();
        }

        if let Some(cam) = &self.camera {
            let _ = cam.stop_acquisition();
        }

        self.stop_flag = None;
        self.streaming = false;
        Ok(())
    }

    fn is_streaming(&self) -> bool {
        self.streaming
    }
}

