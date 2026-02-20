// Camera -> GPU -> I420 -> WebRTC pipeline.
//
// Runs the frame processing loop on a background thread: drains the latest
// frame from the camera backend, processes it through the CUDA pipeline (if
// available), converts to I420 with 2x downscale, and sends the I420 data
// to the WebRTC thread via an mpsc channel for H264 encoding.

use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use log::{debug, info};
#[cfg(feature = "cuda")]
use log::warn;

use polaris_core::backend::CameraBackend;

#[cfg(feature = "cuda")]
use polaris_cuda::{CudaProcessor, GpuViewMode};

#[cfg(feature = "cuda")]
use crate::encode_i420::I420Converter;

use crate::webrtc::{I420Frame, WebRtcState};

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

/// Shared pipeline state, accessible from HTTP handlers and the main
/// pipeline thread.
pub struct PipelineState {
    /// Current view mode (atomic u8 matching GpuViewMode values).
    pub view_mode: Arc<AtomicU8>,
    /// Current stream status, updated by the pipeline thread.
    pub status: Arc<tokio::sync::RwLock<StreamStatus>>,
    /// WebRTC session state.
    pub webrtc: Arc<WebRtcState>,
}

impl PipelineState {
    /// Create a new PipelineState with default values.
    pub fn new() -> Self {
        Self {
            view_mode: Arc::new(AtomicU8::new(0)),
            status: Arc::new(tokio::sync::RwLock::new(StreamStatus::default())),
            webrtc: Arc::new(WebRtcState::new()),
        }
    }
}

/// Drain all pending frames from the receiver, returning only the latest.
fn drain_to_latest(
    rx: &std::sync::mpsc::Receiver<polaris_core::frame::Frame>,
) -> Option<polaris_core::frame::Frame> {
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
    mut backend: Box<dyn CameraBackend>,
    camera_id: &str,
    state: Arc<PipelineState>,
) -> Result<std::thread::JoinHandle<()>, String> {
    backend
        .connect(camera_id)
        .map_err(|e| format!("Failed to connect to camera {camera_id}: {e}"))?;

    info!("Connected to camera {camera_id}");

    let frame_rx = backend
        .start_streaming()
        .map_err(|e| format!("Failed to start streaming: {e}"))?;

    info!("Camera streaming started");

    let handle = std::thread::Builder::new()
        .name("pipeline".into())
        .spawn(move || {
            pipeline_thread(frame_rx, state);
            let _ = backend;
        })
        .map_err(|e| format!("Failed to spawn pipeline thread: {e}"))?;

    Ok(handle)
}

/// Main pipeline loop running on a dedicated thread.
fn pipeline_thread(
    frame_rx: std::sync::mpsc::Receiver<polaris_core::frame::Frame>,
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

    // Initialize I420 converter using the same CUDA context as the processor
    #[cfg(feature = "cuda")]
    let mut i420_converter: Option<I420Converter> = if let Some(ref proc) = cuda_processor {
        let ctx = proc.cuda_context();
        let stream = proc.cuda_stream();
        match I420Converter::new(ctx, stream, 2448, 2048) {
            Ok(conv) => {
                info!("I420 converter initialized (shared CUDA context)");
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

                    // Convert RGBA → I420 with 2x downscale on GPU, then DtoH copy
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
            // CPU fallback: grayscale → RGBA → I420 with 2x downscale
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

            let i420_data =
                rgba_to_i420_cpu_downscale(&rgba_buf, frame.width as usize, frame.height as usize);
            out_width = frame.width / 2;
            out_height = frame.height / 2;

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

/// CPU fallback: convert RGBA8 to I420 with 2x downscale.
/// Output dimensions are `width/2 x height/2`.
fn rgba_to_i420_cpu_downscale(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    let ow = width / 2;
    let oh = height / 2;
    let mut i420 = vec![0u8; ow * oh * 3 / 2];
    let cw = ow / 2;

    // Y plane: average 2x2 input blocks
    for oy in 0..oh {
        for ox in 0..ow {
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sx = (ox * 2 + dx).min(width - 1);
                    let sy = (oy * 2 + dy).min(height - 1);
                    let idx = (sy * width + sx) * 4;
                    r += rgba[idx] as u32;
                    g += rgba[idx + 1] as u32;
                    b += rgba[idx + 2] as u32;
                }
            }
            r >>= 2;
            g >>= 2;
            b >>= 2;

            let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            i420[oy * ow + ox] = y.clamp(16, 235) as u8;

            // U and V at half chroma resolution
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
