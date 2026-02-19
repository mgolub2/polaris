// Camera -> GPU -> encode -> broadcast pipeline.
//
// Runs the frame processing loop on a background thread: drains the latest
// frame from the camera backend, processes it through the CUDA pipeline (if
// available), encodes the RGBA output as both BC1 and JPEG, and broadcasts
// both encoded frames to all connected WebSocket clients via a tokio
// broadcast channel.

use std::sync::atomic::{AtomicU32, AtomicU8};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use log::{debug, error, info, warn};
use tokio::sync::broadcast;

use polaris_core::backend::CameraBackend;

#[cfg(feature = "cuda")]
use polaris_cuda::{CudaProcessor, GpuViewMode};

use crate::JpegEncoder;

#[cfg(feature = "cuda")]
use crate::Bc1Encoder;

/// Format of an encoded frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameFormat {
    Bc1,
    Jpeg,
}

/// An encoded frame ready for transmission over WebSocket.
#[derive(Clone)]
pub struct EncodedFrame {
    pub data: Bytes,
    pub format: FrameFormat,
    pub width: u32,
    pub height: u32,
    pub frame_id: u64,
    pub encode_ms: f64,
    pub gpu_ms: f64,
}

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

/// Shared pipeline state, accessible from WebSocket handlers and the main
/// pipeline thread.
pub struct PipelineState {
    /// Broadcast channel sender for encoded frames.
    pub frame_tx: broadcast::Sender<EncodedFrame>,
    /// Current view mode (atomic u8 matching GpuViewMode values).
    pub view_mode: Arc<AtomicU8>,
    /// Current stream status, updated by the pipeline thread.
    pub status: Arc<tokio::sync::RwLock<StreamStatus>>,
    /// Number of active BC1 stream subscribers.
    pub bc1_subscribers: Arc<AtomicU32>,
    /// Number of active JPEG stream subscribers.
    pub jpeg_subscribers: Arc<AtomicU32>,
}

impl PipelineState {
    /// Create a new PipelineState with default values.
    pub fn new() -> Self {
        let (frame_tx, _) = broadcast::channel(2);
        Self {
            frame_tx,
            view_mode: Arc::new(AtomicU8::new(0)),
            status: Arc::new(tokio::sync::RwLock::new(StreamStatus::default())),
            bc1_subscribers: Arc::new(AtomicU32::new(0)),
            jpeg_subscribers: Arc::new(AtomicU32::new(0)),
        }
    }
}

/// Drain all pending frames from the receiver, returning only the latest.
fn drain_to_latest(rx: &std::sync::mpsc::Receiver<polaris_core::frame::Frame>) -> Option<polaris_core::frame::Frame> {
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
///
/// Returns the JoinHandle for the pipeline thread. The pipeline broadcasts
/// encoded frames to all subscribers via `state.frame_tx`.
pub fn start_pipeline(
    mut backend: Box<dyn CameraBackend>,
    camera_id: &str,
    state: Arc<PipelineState>,
) -> Result<std::thread::JoinHandle<()>, String> {
    // Connect to the camera
    backend.connect(camera_id)
        .map_err(|e| format!("Failed to connect to camera {camera_id}: {e}"))?;

    info!("Connected to camera {camera_id}");

    // Start camera streaming
    let frame_rx = backend.start_streaming()
        .map_err(|e| format!("Failed to start streaming: {e}"))?;

    info!("Camera streaming started");

    // Spawn the pipeline thread (it will update status.streaming once running)
    let handle = std::thread::Builder::new()
        .name("pipeline".into())
        .spawn(move || {
            pipeline_thread(frame_rx, state);
            // When the pipeline thread exits, the backend is dropped which
            // cleans up the camera connection.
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
            warn!("CUDA processor init failed, falling back to JPEG-only: {e}");
            None
        }
    };

    // Initialize BC1 encoder using the same CUDA context as the processor
    #[cfg(feature = "cuda")]
    let mut bc1_encoder: Option<Bc1Encoder> = if let Some(ref proc) = cuda_processor {
        let ctx = proc.cuda_context();
        let stream = proc.cuda_stream();
        match Bc1Encoder::new(ctx, stream, 2448, 2048) {
            Ok(enc) => {
                info!("BC1 encoder initialized (shared CUDA context)");
                Some(enc)
            }
            Err(e) => {
                warn!("BC1 encoder init failed: {e}");
                None
            }
        }
    } else {
        None
    };

    // JPEG encoder (always available)
    let mut jpeg_encoder = match JpegEncoder::new(80) {
        Ok(enc) => enc,
        Err(e) => {
            error!("Failed to create JPEG encoder: {e}");
            return;
        }
    };

    // FPS tracking
    let mut fps_timer = Instant::now();
    let mut fps_count: u64 = 0;
    let mut current_fps: f64 = 0.0;
    let mut total_frames: u64 = 0;

    // RGBA host buffer (reused across frames)
    let mut rgba_buf: Vec<u8> = Vec::new();

    // BC1 host readback buffer (reused across frames)
    #[cfg(feature = "cuda")]
    let mut bc1_host_buf: Vec<u8> = Vec::new();

    loop {
        // Drain to the latest frame
        let frame = match drain_to_latest(&frame_rx) {
            Some(f) => f,
            None => continue,
        };

        let frame_id = frame.frame_id;
        #[allow(unused_mut)]
        let mut gpu_ms: f64 = 0.0;
        let mut encode_ms: f64 = 0.0;
        let mut out_width = frame.width;
        let mut out_height = frame.height;

        // Check if JPEG subscribers need the host RGBA readback
        #[allow(unused_variables)]
        let need_jpeg = state.jpeg_subscribers.load(Ordering::Relaxed) > 0;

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

                    // Only read RGBA output from GPU to host if JPEG subscribers
                    // need it. BC1 encodes directly from the GPU buffer.
                    if need_jpeg {
                        let rgba_size = (out_width * out_height * 4) as usize;
                        rgba_buf.resize(rgba_size, 0u8);
                        match proc.read_output(&mut rgba_buf) {
                            Ok(()) => {}
                            Err(e) => {
                                warn!("GPU read_output failed: {e}");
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

        if !cuda_ok {
            // CPU fallback: treat raw data as grayscale and expand to RGBA
            let bpp = frame.pixel_format.bytes_per_pixel();
            let pixel_count = (frame.width * frame.height) as usize;
            rgba_buf.resize(pixel_count * 4, 255u8);
            for i in 0..pixel_count {
                let val = if bpp == 1 {
                    frame.data[i]
                } else if bpp >= 2 && i * bpp + 1 < frame.data.len() {
                    // 12/16 bit: take high byte
                    frame.data[i * bpp + 1]
                } else {
                    0
                };
                rgba_buf[i * 4] = val;
                rgba_buf[i * 4 + 1] = val;
                rgba_buf[i * 4 + 2] = val;
                rgba_buf[i * 4 + 3] = 255;
            }
            out_width = frame.width;
            out_height = frame.height;
        }

        // Encode BC1 only when there are BC1 subscribers
        #[cfg(feature = "cuda")]
        {
            let want_bc1 = state.bc1_subscribers.load(Ordering::Relaxed) > 0;
            if want_bc1 {
                if let Some(ref mut bc1_enc) = bc1_encoder {
                    if let Some(ref proc) = cuda_processor {
                        let bc1_start = Instant::now();
                        let output_slice = proc.output_front_slice();
                        match bc1_enc.encode(output_slice, out_width, out_height) {
                            Ok(bc1_size) => {
                                let bc1_encode_ms = bc1_start.elapsed().as_secs_f64() * 1000.0;
                                bc1_host_buf.resize(bc1_size, 0u8);
                                match bc1_enc.read_output(&mut bc1_host_buf) {
                                    Ok(()) => {
                                        let bc1_frame = EncodedFrame {
                                            data: Bytes::copy_from_slice(&bc1_host_buf[..bc1_size]),
                                            format: FrameFormat::Bc1,
                                            width: out_width,
                                            height: out_height,
                                            frame_id,
                                            encode_ms: bc1_encode_ms,
                                            gpu_ms,
                                        };
                                        let _ = state.frame_tx.send(bc1_frame);
                                    }
                                    Err(e) => debug!("BC1 read_output failed: {e}"),
                                }
                            }
                            Err(e) => debug!("BC1 encode failed: {e}"),
                        }
                    }
                }
            }
        }

        // Encode JPEG only when there are JPEG subscribers
        {
            let want_jpeg = state.jpeg_subscribers.load(Ordering::Relaxed) > 0;
            if want_jpeg {
                let jpeg_start = Instant::now();
                match jpeg_encoder.encode(&rgba_buf, out_width, out_height) {
                    Ok(jpeg_data) => {
                        encode_ms = jpeg_start.elapsed().as_secs_f64() * 1000.0;
                        let jpeg_frame = EncodedFrame {
                            data: Bytes::from(jpeg_data),
                            format: FrameFormat::Jpeg,
                            width: out_width,
                            height: out_height,
                            frame_id,
                            encode_ms,
                            gpu_ms,
                        };
                        let _ = state.frame_tx.send(jpeg_frame);
                    }
                    Err(e) => warn!("JPEG encode failed: {e}"),
                }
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
                "Pipeline: {:.1} fps, GPU {:.1}ms, encode {:.1}ms, {}x{}",
                current_fps, gpu_ms, encode_ms, out_width, out_height
            );
        }

        // Update status (non-blocking)
        {
            let status_data = StreamStatus {
                streaming: true,
                fps: current_fps,
                gpu_ms,
                encode_ms,
                width: out_width,
                height: out_height,
                frame_count: total_frames,
            };
            // Use try_write to avoid blocking the pipeline thread
            if let Ok(mut s) = state.status.try_write() {
                *s = status_data;
            }
        }
    }
}
