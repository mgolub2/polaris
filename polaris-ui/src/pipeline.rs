use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use polaris_core::backend::{CameraBackend, CameraInfo, CameraParams};
use polaris_core::error::Result;
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;
use polaris_polarization::extract::PolarizationChannels;
use polaris_polarization::stokes::StokesResult;

use crate::capture::{self, RecordingMessage};
use crate::viewport::{render_frame_into, ViewMode};

/// A pre-rendered frame ready for texture upload on the UI thread.
pub struct ProcessedFrame {
    pub pixels: Vec<egui::Color32>,
    pub width: u32,
    pub height: u32,
    /// Source frame dimensions (before any half-resolution from polarization)
    pub source_width: u32,
    pub source_height: u32,
    pub pixel_format: PixelFormat,
    pub frame_id: u64,
    /// If set, the raw frame for single-capture save.
    pub captured_frame: Option<Frame>,
}

/// Convert RGB8 slice to Color32 vec, reusing the output allocation.
fn rgb8_to_color32(rgb: &[u8], out: &mut Vec<egui::Color32>) {
    let n = rgb.len() / 3;
    out.clear();
    out.reserve(n);
    for chunk in rgb.chunks_exact(3) {
        out.push(egui::Color32::from_rgb(chunk[0], chunk[1], chunk[2]));
    }
}

/// Owns a camera backend and manages the streaming + processing pipeline.
///
/// When streaming, a background processing thread runs extract/stokes/colormap
/// so that the UI thread only does texture upload.
pub struct FramePipeline {
    backend: Box<dyn CameraBackend>,
    /// Receives processed frames from the background thread.
    processed_rx: Option<Receiver<ProcessedFrame>>,
    latest_processed: Option<ProcessedFrame>,
    /// Shared view mode for the processing thread.
    view_mode: Arc<AtomicU8>,
    /// Cached camera params to avoid network round-trips every frame.
    cached_params: Option<CameraParams>,
    cached_params_time: Instant,
    frames_received: u64,

    // Capture & recording
    capture_flag: Arc<AtomicBool>,
    recording_flag: Arc<AtomicBool>,
    recording_tx: Option<Sender<RecordingMessage>>,
}

impl FramePipeline {
    pub fn new(backend: Box<dyn CameraBackend>) -> Self {
        Self {
            backend,
            processed_rx: None,
            latest_processed: None,
            view_mode: Arc::new(AtomicU8::new(ViewMode::Raw.to_u8())),
            cached_params: None,
            cached_params_time: Instant::now(),
            frames_received: 0,
            capture_flag: Arc::new(AtomicBool::new(false)),
            recording_flag: Arc::new(AtomicBool::new(false)),
            recording_tx: None,
        }
    }

    pub fn enumerate(&mut self) -> Result<Vec<CameraInfo>> {
        self.backend.enumerate()
    }

    pub fn connect(&mut self, camera_id: &str) -> Result<()> {
        self.backend.connect(camera_id)
    }

    pub fn disconnect(&mut self) -> Result<()> {
        if self.is_streaming() {
            self.stop_streaming()?;
        }
        self.cached_params = None;
        self.backend.disconnect()
    }

    pub fn is_connected(&self) -> bool {
        self.backend.is_connected()
    }

    /// Get camera params, using a 1-second cache to avoid network round-trips.
    pub fn get_params(&mut self) -> Result<CameraParams> {
        let now = Instant::now();
        if let Some(ref cached) = self.cached_params {
            if now.duration_since(self.cached_params_time) < Duration::from_secs(1) {
                return Ok(cached.clone());
            }
        }
        let params = self.backend.get_params()?;
        self.cached_params = Some(params.clone());
        self.cached_params_time = now;
        Ok(params)
    }

    /// Invalidate the param cache so the next `get_params` call reads from the camera.
    pub fn invalidate_params_cache(&mut self) {
        self.cached_params = None;
    }

    pub fn set_exposure(&mut self, exposure_us: f64) -> Result<()> {
        self.invalidate_params_cache();
        self.backend.set_exposure(exposure_us)
    }

    pub fn set_gain(&mut self, gain_db: f64) -> Result<()> {
        self.invalidate_params_cache();
        self.backend.set_gain(gain_db)
    }

    pub fn set_frame_rate(&mut self, fps: f64) -> Result<()> {
        self.invalidate_params_cache();
        self.backend.set_frame_rate(fps)
    }

    pub fn set_pixel_format(&mut self, format: PixelFormat) -> Result<()> {
        self.invalidate_params_cache();
        self.backend.set_pixel_format(format)
    }

    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        self.invalidate_params_cache();
        self.backend.set_resolution(width, height)
    }

    pub fn start_streaming(&mut self) -> Result<()> {
        let raw_rx = self.backend.start_streaming()?;
        let (processed_tx, processed_rx) = mpsc::channel();
        let view_mode = Arc::clone(&self.view_mode);
        let capture_flag = Arc::clone(&self.capture_flag);
        let recording_flag = Arc::clone(&self.recording_flag);

        // Get current params for recording thread dimensions
        let params = self.backend.get_params()?;
        let rec_tx = capture::spawn_recording_thread(
            params.width,
            params.height,
            params.pixel_format,
        );
        self.recording_tx = Some(rec_tx.clone());

        thread::Builder::new()
            .name("polaris-processor".into())
            .spawn(move || {
                processing_thread(raw_rx, processed_tx, view_mode, capture_flag, recording_flag, rec_tx);
            })
            .expect("failed to spawn processing thread");

        self.processed_rx = Some(processed_rx);
        self.latest_processed = None;
        self.frames_received = 0;
        Ok(())
    }

    pub fn stop_streaming(&mut self) -> Result<()> {
        // Stop recording if active
        self.recording_flag.store(false, Ordering::Relaxed);
        if let Some(tx) = self.recording_tx.take() {
            let _ = tx.send(RecordingMessage::Stop);
        }
        // Stopping the backend drops the raw Sender, which causes the
        // processing thread's recv() to return Err, exiting the thread.
        self.backend.stop_streaming()?;
        self.processed_rx = None;
        Ok(())
    }

    pub fn is_streaming(&self) -> bool {
        self.backend.is_streaming()
    }

    /// Set the view mode for the processing thread.
    pub fn set_view_mode(&self, mode: ViewMode) {
        self.view_mode.store(mode.to_u8(), Ordering::Relaxed);
    }

    /// Drain the processed frame channel and keep only the most recent frame.
    /// Returns true if a new frame was received this tick.
    pub fn poll(&mut self) -> bool {
        let Some(rx) = &self.processed_rx else {
            return false;
        };
        let mut got_new = false;
        while let Ok(pf) = rx.try_recv() {
            self.latest_processed = Some(pf);
            self.frames_received += 1;
            got_new = true;
        }
        got_new
    }

    /// Take the latest processed frame, moving pixel data out (no clone).
    pub fn take_latest_processed(&mut self) -> Option<ProcessedFrame> {
        self.latest_processed.take()
    }


    /// Request a single-frame capture on the next processed frame.
    pub fn request_capture(&self) {
        self.capture_flag.store(true, Ordering::Relaxed);
    }

    /// Start recording raw frames to disk.
    pub fn start_recording(&self) {
        self.recording_flag.store(true, Ordering::Relaxed);
    }

    /// Stop recording raw frames.
    pub fn stop_recording(&self) {
        self.recording_flag.store(false, Ordering::Relaxed);
    }

    pub fn is_recording(&self) -> bool {
        self.recording_flag.load(Ordering::Relaxed)
    }
}

/// Background thread: receives raw frames, renders them, sends processed pixels to the UI.
fn processing_thread(
    raw_rx: Receiver<Frame>,
    processed_tx: mpsc::Sender<ProcessedFrame>,
    view_mode: Arc<AtomicU8>,
    capture_flag: Arc<AtomicBool>,
    recording_flag: Arc<AtomicBool>,
    recording_tx: Sender<RecordingMessage>,
) {
    let mut channels = PolarizationChannels::empty();
    let mut stokes = StokesResult::empty();
    let mut rgb_buf = Vec::new();
    let mut color32_buf: Vec<egui::Color32> = Vec::new();

    loop {
        // Block until at least one frame, then drain to latest
        let frame = match drain_to_latest(&raw_rx) {
            Some(f) => f,
            None => break, // Channel closed, camera stopped
        };

        // Recording: send a clone of the raw frame to the recording thread
        if recording_flag.load(Ordering::Relaxed) {
            let _ = recording_tx.send(RecordingMessage::Frame(frame.clone()));
        }

        // Check capture flag (compare_exchange so only one frame gets captured)
        let do_capture = capture_flag
            .compare_exchange(true, false, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();

        let mode = ViewMode::from_u8(view_mode.load(Ordering::Relaxed));

        let (w, h) = match render_frame_into(&frame, mode, &mut channels, &mut stokes, &mut rgb_buf) {
            Some(dims) => dims,
            None => continue, // Render failed, skip frame
        };

        // Convert RGB8 → Color32 on this worker thread
        rgb8_to_color32(&rgb_buf, &mut color32_buf);

        let processed = ProcessedFrame {
            pixels: std::mem::take(&mut color32_buf),
            width: w,
            height: h,
            source_width: frame.width,
            source_height: frame.height,
            pixel_format: frame.pixel_format,
            frame_id: frame.frame_id,
            captured_frame: if do_capture { Some(frame) } else { None },
        };

        if processed_tx.send(processed).is_err() {
            break; // UI side dropped the receiver
        }
    }

    // Signal recording thread to stop when processing thread exits
    let _ = recording_tx.send(RecordingMessage::Stop);
}

/// Block on the first frame, then drain any queued frames to get the latest.
fn drain_to_latest(rx: &Receiver<Frame>) -> Option<Frame> {
    let mut frame = rx.recv().ok()?;
    while let Ok(newer) = rx.try_recv() {
        frame = newer;
    }
    Some(frame)
}
