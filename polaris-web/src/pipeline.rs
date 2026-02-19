// Camera -> GPU -> encode -> broadcast pipeline.
//
// Runs the frame processing loop on a background thread: drains the latest
// frame from the camera backend, processes it through the CUDA pipeline (if
// available), encodes the RGBA output as both BC1 and JPEG, and broadcasts
// both encoded frames to all connected WebSocket clients via a tokio
// broadcast channel.

use std::sync::atomic::AtomicU8;
#[cfg(feature = "cuda")]
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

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
    pub data: Arc<Vec<u8>>,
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
}

impl PipelineState {
    /// Create a new PipelineState with default values.
    pub fn new() -> Self {
        let (frame_tx, _) = broadcast::channel(4);
        Self {
            frame_tx,
            view_mode: Arc::new(AtomicU8::new(0)),
            status: Arc::new(tokio::sync::RwLock::new(StreamStatus::default())),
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

    // Update status to streaming
    {
        let status = state.status.clone();
        let rt = tokio::runtime::Handle::current();
        rt.block_on(async {
            let mut s = status.write().await;
            s.streaming = true;
        });
    }

    // Spawn the pipeline thread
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

    // Initialize BC1 encoder with its own CUDA context (will be optimized in Task 6)
    #[cfg(feature = "cuda")]
    let mut bc1_encoder_state: Option<(Bc1Encoder, std::sync::Arc<cudarc::driver::CudaStream>)> = {
        match cudarc::driver::CudaContext::new(0) {
            Ok(bc1_ctx) => {
                let bc1_stream = bc1_ctx.default_stream();
                match Bc1Encoder::new(&bc1_ctx, &bc1_stream, 2448, 2048) {
                    Ok(enc) => {
                        info!("BC1 encoder initialized");
                        Some((enc, bc1_stream))
                    }
                    Err(e) => {
                        warn!("BC1 encoder init failed: {e}");
                        None
                    }
                }
            }
            Err(e) => {
                warn!("BC1 CUDA context init failed: {e}");
                None
            }
        }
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

                    // Read RGBA output from GPU to host
                    let rgba_size = (out_width * out_height * 4) as usize;
                    rgba_buf.resize(rgba_size, 0u8);
                    match proc.read_output(&mut rgba_buf) {
                        Ok(()) => true,
                        Err(e) => {
                            warn!("GPU read_output failed: {e}");
                            false
                        }
                    }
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

        // Encode BC1 (if CUDA available)
        #[cfg(feature = "cuda")]
        {
            if let Some((ref mut bc1_enc, ref bc1_stream)) = bc1_encoder_state {
                let bc1_start = Instant::now();
                let rgba_slice = &rgba_buf[..(out_width * out_height * 4) as usize];

                // Upload RGBA to BC1 encoder's GPU context and encode
                match bc1_stream.memcpy_stod(rgba_slice) {
                    Ok(rgba_device) => {
                        match bc1_enc.encode(&rgba_device, out_width, out_height) {
                            Ok(bc1_size) => {
                                let bc1_encode_ms = bc1_start.elapsed().as_secs_f64() * 1000.0;
                                let mut bc1_data = vec![0u8; bc1_size];
                                match bc1_enc.read_output(&mut bc1_data) {
                                    Ok(()) => {
                                        let bc1_frame = EncodedFrame {
                                            data: Arc::new(bc1_data),
                                            format: FrameFormat::Bc1,
                                            width: out_width,
                                            height: out_height,
                                            frame_id,
                                            encode_ms: bc1_encode_ms,
                                            gpu_ms,
                                        };
                                        // Ignore send error (no subscribers)
                                        let _ = state.frame_tx.send(bc1_frame);
                                    }
                                    Err(e) => debug!("BC1 read_output failed: {e}"),
                                }
                            }
                            Err(e) => debug!("BC1 encode failed: {e}"),
                        }
                    }
                    Err(e) => debug!("BC1 HtoD upload failed: {e}"),
                }
            }
        }

        // Encode JPEG (always)
        {
            let jpeg_start = Instant::now();
            match jpeg_encoder.encode(&rgba_buf, out_width, out_height) {
                Ok(jpeg_data) => {
                    encode_ms = jpeg_start.elapsed().as_secs_f64() * 1000.0;
                    let jpeg_frame = EncodedFrame {
                        data: Arc::new(jpeg_data),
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
