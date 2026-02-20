// Camera -> GPU -> I420 -> WebRTC pipeline.
//
// Runs the frame processing loop on a background thread: drains the latest
// frame from the camera backend, processes it through the CUDA pipeline (if
// available), converts to I420 at a fixed target resolution (1224x1024),
// and sends the I420 data to the WebRTC thread via an mpsc channel for H264
// encoding.  The I420 converter handles both 1:1 pass-through (modes 0-7,
// 1224x1024 RGBA input) and 2x downscale (quad mode, 2448x2048 RGBA input).

use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use log::{debug, info};
#[cfg(feature = "cuda")]
use log::warn;

use polaris_core::backend::CameraBackend;
use polaris_core::frame::Frame;

#[cfg(feature = "cuda")]
use polaris_cuda::{CudaProcessor, GpuViewMode};

#[cfg(feature = "cuda")]
use crate::encode_i420::I420Converter;

use crate::webrtc::{I420Frame, WebRtcState};

/// Fixed I420 output resolution — matches modes 0-7 RGBA output (1224x1024).
/// Quad mode (2448x2048 RGBA) is downscaled 2x to match.
const I420_TARGET_WIDTH: u32 = 1224;
const I420_TARGET_HEIGHT: u32 = 1024;

/// Current status of the streaming pipeline.
#[derive(Debug, Clone, Default)]
pub struct StreamStatus {
    pub streaming: bool,
    pub fps: f64,
    pub gpu_ms: f64,
    pub encode_ms: f64,
    pub width: u32,
    pub height: u32,
    pub frame_count: u64,
}

/// Message sent to the recording thread.
pub enum RecordingMessage {
    Frame(Frame),
    Stop,
}

/// Shared pipeline state, accessible from HTTP handlers and the main
/// pipeline thread.
pub struct PipelineState {
    /// Current view mode (atomic u8 matching GpuViewMode values).
    pub view_mode: Arc<AtomicU8>,
    /// Current stream status, updated by the pipeline thread.
    pub status: Arc<tokio::sync::RwLock<StreamStatus>>,
    /// WebRTC session state.
    pub webrtc: Arc<WebRtcState>,
    /// Shared camera backend for parameter control from HTTP handlers.
    pub backend: Arc<Mutex<Box<dyn CameraBackend>>>,
    /// Set to true to trigger a single-frame capture.
    pub capture_requested: AtomicBool,
    /// Set to true when recording is active.
    pub recording: AtomicBool,
    /// Sender for recording messages (set when recording starts).
    pub recording_tx: Mutex<Option<mpsc::Sender<RecordingMessage>>>,
    /// Path of the last completed capture.
    pub last_capture_path: Mutex<Option<String>>,
    /// Path and frame count of the last completed recording.
    pub last_recording_info: Mutex<Option<(String, u64)>>,
}

impl PipelineState {
    /// Create a new PipelineState with the given backend.
    pub fn new(backend: Box<dyn CameraBackend>) -> Self {
        Self {
            view_mode: Arc::new(AtomicU8::new(0)),
            status: Arc::new(tokio::sync::RwLock::new(StreamStatus::default())),
            webrtc: Arc::new(WebRtcState::new()),
            backend: Arc::new(Mutex::new(backend)),
            capture_requested: AtomicBool::new(false),
            recording: AtomicBool::new(false),
            recording_tx: Mutex::new(None),
            last_capture_path: Mutex::new(None),
            last_recording_info: Mutex::new(None),
        }
    }
}

/// Drain all pending frames from the receiver, returning only the latest.
fn drain_to_latest(
    rx: &std::sync::mpsc::Receiver<Frame>,
) -> Option<Frame> {
    let mut latest = None;
    loop {
        match rx.try_recv() {
            Ok(frame) => latest = Some(frame),
            Err(_) => break,
        }
    }
    if latest.is_some() {
        return latest;
    }
    // If nothing was buffered, do a blocking receive with timeout
    match rx.recv_timeout(std::time::Duration::from_millis(100)) {
        Ok(frame) => Some(frame),
        Err(_) => None,
    }
}

/// Start the camera pipeline: connect to camera, begin streaming, and spawn
/// the background processing thread.
pub fn start_pipeline(
    camera_id: &str,
    state: Arc<PipelineState>,
) -> Result<std::thread::JoinHandle<()>, String> {
    {
        let mut backend = state.backend.lock().unwrap();
        backend
            .connect(camera_id)
            .map_err(|e| format!("Failed to connect to camera {camera_id}: {e}"))?;

        info!("Connected to camera {camera_id}");

        // Use PolarizedMono8 for polarization view modes on polarization cameras
        if let Err(e) = backend.set_pixel_format(polaris_core::pixel_format::PixelFormat::PolarizedMono8) {
            info!("Could not set PolarizedMono8: {e} (using current format)");
        } else {
            info!("Set pixel format to PolarizedMono8");
        }
    }

    let frame_rx = {
        let mut backend = state.backend.lock().unwrap();
        backend
            .start_streaming()
            .map_err(|e| format!("Failed to start streaming: {e}"))?
    };

    info!("Camera streaming started");

    let handle = std::thread::Builder::new()
        .name("pipeline".into())
        .spawn(move || {
            pipeline_thread(frame_rx, state);
        })
        .map_err(|e| format!("Failed to spawn pipeline thread: {e}"))?;

    Ok(handle)
}

/// Main pipeline loop running on a dedicated thread.
fn pipeline_thread(
    frame_rx: std::sync::mpsc::Receiver<Frame>,
    state: Arc<PipelineState>,
) {
    info!("Pipeline thread started");

    // Try to initialize CUDA processor
    #[cfg(feature = "cuda")]
    let mut cuda_processor = match CudaProcessor::new() {
        Ok(proc) => {
            info!("CUDA processor initialized");
            Some(proc)
        }
        Err(e) => {
            warn!("CUDA processor init failed, falling back to CPU: {e}");
            None
        }
    };

    // Initialize I420 converter with fixed target resolution (1224x1024)
    #[cfg(feature = "cuda")]
    let mut i420_converter: Option<I420Converter> = if let Some(ref proc) = cuda_processor {
        let ctx = proc.cuda_context();
        let stream = proc.cuda_stream();
        match I420Converter::new(ctx, stream, I420_TARGET_WIDTH, I420_TARGET_HEIGHT) {
            Ok(conv) => {
                info!(
                    "I420 converter initialized (target {}x{}, shared CUDA context)",
                    I420_TARGET_WIDTH, I420_TARGET_HEIGHT
                );
                Some(conv)
            }
            Err(e) => {
                warn!("I420 converter init failed: {e}");
                None
            }
        }
    } else {
        None
    };

    // FPS tracking
    let mut fps_timer = Instant::now();
    let mut fps_count: u64 = 0;
    let mut current_fps: f64 = 0.0;
    let mut total_frames: u64 = 0;

    // I420 host readback buffer (reused across frames, cuda only)
    #[cfg(feature = "cuda")]
    let mut i420_host_buf: Vec<u8> = Vec::new();

    // RGBA host buffer for CPU fallback (reused across frames)
    let mut rgba_buf: Vec<u8> = Vec::new();

    loop {
        let frame = match drain_to_latest(&frame_rx) {
            Some(f) => f,
            None => continue,
        };

        // Handle capture request
        if state.capture_requested.swap(false, Ordering::Relaxed) {
            save_capture_async(&frame, &state);
        }

        // Handle recording
        if state.recording.load(Ordering::Relaxed) {
            if let Ok(tx) = state.recording_tx.lock() {
                if let Some(ref sender) = *tx {
                    let _ = sender.send(RecordingMessage::Frame(frame.clone()));
                }
            }
        }

        #[allow(unused_mut)]
        let mut gpu_ms: f64 = 0.0;
        let mut out_width = frame.width;
        let mut out_height = frame.height;

        let session_active = state.webrtc.session_active.load(Ordering::Relaxed);

        // Process through CUDA if available
        #[cfg(feature = "cuda")]
        let cuda_ok = if let Some(ref mut proc) = cuda_processor {
            let view_mode_val = state.view_mode.load(Ordering::Relaxed);
            let view_mode = GpuViewMode::from_u8(view_mode_val);

            let gpu_start = Instant::now();
            match proc.process_frame(&frame, view_mode) {
                Ok(result) => {
                    gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;
                    out_width = result.width;
                    out_height = result.height;

                    // Convert RGBA → I420 at fixed target resolution, then DtoH copy
                    if session_active {
                        if let Some(ref mut conv) = i420_converter {
                            let output_slice = proc.output_front_slice();
                            match conv.convert(output_slice, out_width, out_height) {
                                Ok((i420_w, i420_h, i420_size)) => {
                                    i420_host_buf.resize(i420_size, 0u8);
                                    match conv.read_output(&mut i420_host_buf) {
                                        Ok(()) => {
                                            let i420_frame = I420Frame {
                                                data: i420_host_buf[..i420_size].to_vec(),
                                                width: i420_w,
                                                height: i420_h,
                                            };
                                            // try_send: drop frame if WebRTC thread is busy
                                            let lock = state.webrtc.frame_tx.lock().unwrap();
                                            if let Some(ref tx) = *lock {
                                                let _ = tx.try_send(i420_frame);
                                            }
                                        }
                                        Err(e) => warn!("I420 DtoH copy failed: {e}"),
                                    }
                                }
                                Err(e) => warn!("I420 convert failed: {e}"),
                            }
                        }
                    }
                    true
                }
                Err(e) => {
                    warn!("GPU process_frame failed: {e}");
                    false
                }
            }
        } else {
            false
        };

        #[cfg(not(feature = "cuda"))]
        let cuda_ok = false;

        if !cuda_ok && session_active {
            // CPU fallback: grayscale → RGBA → I420 at target resolution
            let bpp = frame.pixel_format.bytes_per_pixel();
            let pixel_count = (frame.width * frame.height) as usize;
            rgba_buf.resize(pixel_count * 4, 255u8);
            for i in 0..pixel_count {
                let val = if bpp == 1 {
                    frame.data[i]
                } else if bpp >= 2 && i * bpp + 1 < frame.data.len() {
                    frame.data[i * bpp + 1]
                } else {
                    0
                };
                rgba_buf[i * 4] = val;
                rgba_buf[i * 4 + 1] = val;
                rgba_buf[i * 4 + 2] = val;
                rgba_buf[i * 4 + 3] = 255;
            }

            let i420_data = rgba_to_i420_cpu(
                &rgba_buf,
                frame.width as usize,
                frame.height as usize,
                I420_TARGET_WIDTH as usize,
                I420_TARGET_HEIGHT as usize,
            );
            out_width = I420_TARGET_WIDTH;
            out_height = I420_TARGET_HEIGHT;

            let i420_frame = I420Frame {
                data: i420_data,
                width: out_width,
                height: out_height,
            };
            let lock = state.webrtc.frame_tx.lock().unwrap();
            if let Some(ref tx) = *lock {
                let _ = tx.try_send(i420_frame);
            }
        }

        // Update FPS counter
        fps_count += 1;
        total_frames += 1;
        let elapsed = fps_timer.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            current_fps = fps_count as f64 / elapsed;
            fps_count = 0;
            fps_timer = Instant::now();

            debug!(
                "Pipeline: {:.1} fps, GPU {:.1}ms, {}x{}",
                current_fps, gpu_ms, out_width, out_height
            );
        }

        // Update status (non-blocking)
        {
            let status_data = StreamStatus {
                streaming: true,
                fps: current_fps,
                gpu_ms,
                encode_ms: 0.0,
                width: out_width,
                height: out_height,
                frame_count: total_frames,
            };
            if let Ok(mut s) = state.status.try_write() {
                *s = status_data;
            }
        }
    }
}

/// CPU fallback: convert RGBA8 to I420 at a target resolution.
/// Computes scale factor from input/output ratio (1 or 2).
fn rgba_to_i420_cpu(
    rgba: &[u8],
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    let ow = out_width;
    let oh = out_height;
    let scale = in_width / ow;
    let mut i420 = vec![0u8; ow * oh * 3 / 2];
    let cw = ow / 2;

    for oy in 0..oh {
        for ox in 0..ow {
            let (r, g, b) = if scale <= 1 {
                // 1:1 mapping
                let idx = (oy * in_width + ox) * 4;
                (rgba[idx] as u32, rgba[idx + 1] as u32, rgba[idx + 2] as u32)
            } else {
                // NxN box-average
                let mut ra = 0u32;
                let mut ga = 0u32;
                let mut ba = 0u32;
                let count = (scale * scale) as u32;
                for dy in 0..scale {
                    for dx in 0..scale {
                        let sx = (ox * scale + dx).min(in_width - 1);
                        let sy = (oy * scale + dy).min(in_height - 1);
                        let idx = (sy * in_width + sx) * 4;
                        ra += rgba[idx] as u32;
                        ga += rgba[idx + 1] as u32;
                        ba += rgba[idx + 2] as u32;
                    }
                }
                (ra / count, ga / count, ba / count)
            };

            let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            i420[oy * ow + ox] = y.clamp(16, 235) as u8;

            if ox % 2 == 0 && oy % 2 == 0 {
                let cx = ox / 2;
                let cy = oy / 2;
                let u_off = ow * oh;
                let v_off = ow * oh + cw * (oh / 2);
                let u = (((-(r as i32) * 38 - (g as i32) * 74 + (b as i32) * 112 + 128) >> 8)
                    + 128)
                    .clamp(16, 240) as u8;
                let v = ((((r as i32) * 112 - (g as i32) * 94 - (b as i32) * 18 + 128) >> 8)
                    + 128)
                    .clamp(16, 240) as u8;
                i420[u_off + cy * cw + cx] = u;
                i420[v_off + cy * cw + cx] = v;
            }
        }
    }

    i420
}

// ---------------------------------------------------------------------------
// Capture & Recording
// ---------------------------------------------------------------------------

/// Returns ~/polaris-captures/, creating it if needed.
fn capture_dir() -> PathBuf {
    let dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("polaris-captures");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Timestamp string for filenames: YYYYMMDD_HHMMSS_fff
fn timestamp_string() -> String {
    chrono::Local::now().format("%Y%m%d_%H%M%S_%3f").to_string()
}

/// Save a raw frame as TIFF on a background thread. Stores the path in state.
fn save_capture_async(frame: &Frame, state: &Arc<PipelineState>) {
    let dir = capture_dir();
    let ts = timestamp_string();
    let frame = frame.clone();
    let state = Arc::clone(state);

    std::thread::Builder::new()
        .name("capture-io".into())
        .spawn(move || {
            let tiff_path = dir.join(format!("capture_{ts}_raw.tiff"));
            match save_raw_tiff(&tiff_path, &frame) {
                Ok(()) => {
                    let path_str = tiff_path.display().to_string();
                    info!("Saved capture: {path_str}");
                    *state.last_capture_path.lock().unwrap() = Some(path_str);
                }
                Err(e) => {
                    log::error!("Failed to save capture: {e}");
                }
            }
        })
        .ok();
}

fn save_raw_tiff(path: &PathBuf, frame: &Frame) -> Result<(), Box<dyn std::error::Error>> {
    let bpp = frame.pixel_format.bytes_per_pixel();
    let f = std::fs::File::create(path)?;
    let enc = image::codecs::tiff::TiffEncoder::new(f);
    let color = match bpp {
        1 => image::ExtendedColorType::L8,
        2 => image::ExtendedColorType::L16,
        3 => image::ExtendedColorType::Rgb8,
        _ => image::ExtendedColorType::L8,
    };
    enc.encode(&frame.data, frame.width, frame.height, color)?;
    Ok(())
}

/// Binary recording file header.
const RECORDING_MAGIC: &[u8; 12] = b"POLARIS_RAW\0";
const RECORDING_HEADER_SIZE: u64 = 12 + 4 + 4 + 4 + 4 + 4 + 8; // 40 bytes

/// Start a recording thread. Returns (sender, file_path).
pub fn start_recording(
    width: u32,
    height: u32,
    pixel_format: polaris_core::pixel_format::PixelFormat,
) -> (mpsc::Sender<RecordingMessage>, String) {
    let (tx, rx) = mpsc::channel::<RecordingMessage>();
    let bpp = pixel_format.bytes_per_pixel() as u32;
    let dir = capture_dir();
    let ts = timestamp_string();
    let path = dir.join(format!("recording_{ts}.polraw"));
    let path_str = path.display().to_string();

    std::thread::Builder::new()
        .name("recorder".into())
        .spawn(move || {
            let file = match std::fs::File::create(&path) {
                Ok(f) => f,
                Err(e) => {
                    log::error!("Failed to create recording file: {e}");
                    return;
                }
            };
            let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);

            // Write header with frame_count = 0 (patched on stop)
            let _ = writer.write_all(RECORDING_MAGIC);
            let _ = writer.write_all(&1u32.to_le_bytes()); // version
            let _ = writer.write_all(&width.to_le_bytes());
            let _ = writer.write_all(&height.to_le_bytes());
            let _ = writer.write_all(&(pixel_format.bytes_per_pixel() as u32).to_le_bytes());
            let _ = writer.write_all(&bpp.to_le_bytes());
            let _ = writer.write_all(&0u64.to_le_bytes()); // frame_count placeholder

            let mut frame_count: u64 = 0;
            info!("Recording started: {}", path.display());

            for msg in rx {
                match msg {
                    RecordingMessage::Frame(frame) => {
                        let _ = writer.write_all(&frame.timestamp_ns.to_le_bytes());
                        let _ = writer.write_all(&frame.frame_id.to_le_bytes());
                        let _ = writer.write_all(&frame.data);
                        frame_count += 1;
                    }
                    RecordingMessage::Stop => break,
                }
            }

            // Flush and patch frame_count in header
            if let Err(e) = writer.flush() {
                log::error!("Failed to flush recording: {e}");
            }
            let inner = writer.into_inner().ok();
            if let Some(mut file) = inner {
                let fc_offset = RECORDING_HEADER_SIZE - 8;
                if file.seek(SeekFrom::Start(fc_offset)).is_ok() {
                    let _ = file.write_all(&frame_count.to_le_bytes());
                }
            }
            info!("Recording stopped: {frame_count} frames -> {}", path.display());
        })
        .expect("failed to spawn recording thread");

    (tx, path_str)
}
