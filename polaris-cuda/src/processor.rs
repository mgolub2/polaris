// CudaProcessor: kernel dispatch per ViewMode + PixelFormat
//
// Orchestrates the full GPU pipeline: upload raw frame data into a ring buffer,
// dispatch the correct CUDA kernel based on pixel format and view mode, and
// make the resulting RGBA image available for readback.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, LaunchConfig, PushKernelArg};
use log::debug;
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;

use crate::buffers::{GpuRingBuffer, OutputBuffer};
use crate::kernels::CompiledKernels;
use crate::Result;

/// Maximum supported sensor width in pixels.
const MAX_WIDTH: u32 = 2448;
/// Maximum supported sensor height in pixels.
const MAX_HEIGHT: u32 = 2048;
/// Maximum bytes per pixel across all supported formats.
const MAX_BPP: u32 = 2;
/// Thread block dimension (16x16 = 256 threads per block).
const BLOCK_DIM: u32 = 16;

/// Result of a single frame processing operation.
pub struct ProcessResult {
    /// Width of the output RGBA image in pixels.
    pub width: u32,
    /// Height of the output RGBA image in pixels.
    pub height: u32,
}

/// GPU-side view mode selector, matching the CUDA kernel `view_mode` parameter.
///
/// Values 0-7 are dispatched to the polarization kernels; QuadView (8) uses
/// a separate kernel that produces full-resolution output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuViewMode {
    Raw = 0,
    Intensity = 1,
    Pol0 = 2,
    Pol45 = 3,
    Pol90 = 4,
    Pol135 = 5,
    AoLP = 6,
    DoLP = 7,
    QuadView = 8,
}

impl GpuViewMode {
    /// Convert a raw u8 to a GpuViewMode, clamping unknown values to Raw.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Raw,
            1 => Self::Intensity,
            2 => Self::Pol0,
            3 => Self::Pol45,
            4 => Self::Pol90,
            5 => Self::Pol135,
            6 => Self::AoLP,
            7 => Self::DoLP,
            8 => Self::QuadView,
            _ => Self::Raw,
        }
    }
}

/// The main CUDA processing pipeline.
///
/// Manages GPU context, compiled kernels, input ring buffer, and double-buffered
/// RGBA output. Call [`process_frame`] to upload and process a raw sensor frame,
/// then [`read_output`] to copy the result back to host memory.
pub struct CudaProcessor {
    // Kept alive to prevent the CUDA context from being destroyed.
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CompiledKernels,
    ring: GpuRingBuffer,
    output: OutputBuffer,
}

impl CudaProcessor {
    /// Initialize the CUDA pipeline: create context, compile kernels, allocate buffers.
    ///
    /// Uses GPU device 0 and the default stream. Buffers are pre-allocated at
    /// maximum dimensions (2448x2048) to avoid runtime reallocation.
    pub fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();

        debug!("Compiling CUDA kernels...");
        let kernels = CompiledKernels::compile(&ctx)?;
        debug!("CUDA kernels compiled successfully");

        let ring = GpuRingBuffer::new(&stream, MAX_WIDTH, MAX_HEIGHT, MAX_BPP)?;
        let output = OutputBuffer::new(&stream, MAX_WIDTH, MAX_HEIGHT)?;

        Ok(Self {
            ctx,
            stream,
            kernels,
            ring,
            output,
        })
    }

    /// Process a raw sensor frame through the GPU pipeline.
    ///
    /// Uploads the frame data into the next ring buffer slot, dispatches the
    /// appropriate CUDA kernel based on the frame's pixel format and the
    /// requested view mode, synchronizes the stream, and swaps the output
    /// double buffer so the result is available via [`read_output`].
    ///
    /// Returns the dimensions of the output RGBA image.
    pub fn process_frame(
        &mut self,
        frame: &Frame,
        view_mode: GpuViewMode,
    ) -> Result<ProcessResult> {
        let raw_w = frame.width as i32;
        let raw_h = frame.height as i32;
        let pixel_format = frame.pixel_format;

        // Upload raw frame data to GPU ring buffer
        let slot_idx = self.ring.push_frame(&self.stream, &frame.data)?;
        let input_buf = self.ring.slot(slot_idx);

        // Determine output dimensions and set them on the output buffer
        let (out_w, out_h) = compute_output_dims(raw_w, raw_h, pixel_format, view_mode);
        self.output.set_dimensions(out_w as u32, out_h as u32);

        let output_buf = self.output.back_mut();

        // Dispatch the correct kernel
        match pixel_format {
            PixelFormat::PolarizedMono8 => {
                if view_mode == GpuViewMode::QuadView {
                    // QuadView: output is same size as input
                    let grid = grid_dim(raw_w as u32, raw_h as u32, BLOCK_DIM);
                    let cfg = LaunchConfig {
                        grid_dim: grid,
                        block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                        shared_mem_bytes: 0,
                    };
                    let max_val_scale: f32 = 1.0;
                    unsafe {
                        self.stream
                            .launch_builder(&self.kernels.quad_view_to_rgba_u8)
                            .arg(input_buf)
                            .arg(output_buf)
                            .arg(&raw_w)
                            .arg(&raw_h)
                            .arg(&max_val_scale)
                            .launch(cfg)
                    }?;
                } else {
                    // Polarization modes 0-7: output is half resolution
                    let grid = grid_dim(out_w as u32, out_h as u32, BLOCK_DIM);
                    let cfg = LaunchConfig {
                        grid_dim: grid,
                        block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                        shared_mem_bytes: 0,
                    };
                    let view_mode_i32 = view_mode as i32;
                    let max_s0: f32 = 1.0;
                    unsafe {
                        self.stream
                            .launch_builder(&self.kernels.polarization_to_rgba_u8)
                            .arg(input_buf)
                            .arg(output_buf)
                            .arg(&raw_w)
                            .arg(&raw_h)
                            .arg(&view_mode_i32)
                            .arg(&max_s0)
                            .launch(cfg)
                    }?;
                }
            }
            PixelFormat::PolarizedMono12 | PixelFormat::PolarizedMono16 => {
                let max_val = pixel_format.max_value() as f32;
                if view_mode == GpuViewMode::QuadView {
                    // QuadView for u16: not yet implemented, fall back to u8 quad
                    // (The quad_view kernel only exists for u8; for u16 polarized
                    // data we would need a quad_view_to_rgba_u16 kernel.
                    // For now, use the polarization kernel in Intensity mode instead.)
                    let grid = grid_dim(out_w as u32, out_h as u32, BLOCK_DIM);
                    let cfg = LaunchConfig {
                        grid_dim: grid,
                        block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                        shared_mem_bytes: 0,
                    };
                    let view_mode_i32 = GpuViewMode::Intensity as i32;
                    let max_s0: f32 = 1.0;
                    unsafe {
                        self.stream
                            .launch_builder(&self.kernels.polarization_to_rgba_u16)
                            .arg(input_buf)
                            .arg(output_buf)
                            .arg(&raw_w)
                            .arg(&raw_h)
                            .arg(&view_mode_i32)
                            .arg(&max_s0)
                            .arg(&max_val)
                            .launch(cfg)
                    }?;
                } else {
                    let grid = grid_dim(out_w as u32, out_h as u32, BLOCK_DIM);
                    let cfg = LaunchConfig {
                        grid_dim: grid,
                        block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                        shared_mem_bytes: 0,
                    };
                    let view_mode_i32 = view_mode as i32;
                    let max_s0: f32 = 1.0;
                    unsafe {
                        self.stream
                            .launch_builder(&self.kernels.polarization_to_rgba_u16)
                            .arg(input_buf)
                            .arg(output_buf)
                            .arg(&raw_w)
                            .arg(&raw_h)
                            .arg(&view_mode_i32)
                            .arg(&max_s0)
                            .arg(&max_val)
                            .launch(cfg)
                    }?;
                }
            }
            PixelFormat::Mono8 => {
                let grid = grid_dim(raw_w as u32, raw_h as u32, BLOCK_DIM);
                let cfg = LaunchConfig {
                    grid_dim: grid,
                    block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.stream
                        .launch_builder(&self.kernels.mono_to_rgba_u8)
                        .arg(input_buf)
                        .arg(output_buf)
                        .arg(&raw_w)
                        .arg(&raw_h)
                        .launch(cfg)
                }?;
            }
            PixelFormat::Mono12 | PixelFormat::Mono16 => {
                let max_val = pixel_format.max_value() as f32;
                let grid = grid_dim(raw_w as u32, raw_h as u32, BLOCK_DIM);
                let cfg = LaunchConfig {
                    grid_dim: grid,
                    block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.stream
                        .launch_builder(&self.kernels.mono_to_rgba_u16)
                        .arg(input_buf)
                        .arg(output_buf)
                        .arg(&raw_w)
                        .arg(&raw_h)
                        .arg(&max_val)
                        .launch(cfg)
                }?;
            }
            _ => {
                // For unsupported formats (RGB8, Bayer), treat as Mono8 for now
                // by just converting the first channel.
                let grid = grid_dim(raw_w as u32, raw_h as u32, BLOCK_DIM);
                let cfg = LaunchConfig {
                    grid_dim: grid,
                    block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.stream
                        .launch_builder(&self.kernels.mono_to_rgba_u8)
                        .arg(input_buf)
                        .arg(output_buf)
                        .arg(&raw_w)
                        .arg(&raw_h)
                        .launch(cfg)
                }?;
            }
        }

        // Synchronize to ensure the kernel has finished before swapping
        self.stream.synchronize()?;

        // Swap output double buffer so the result is on the front
        self.output.swap();

        Ok(ProcessResult {
            width: out_w as u32,
            height: out_h as u32,
        })
    }

    /// Copy the most recently processed RGBA output to a host buffer.
    ///
    /// `dst` must be at least `width * height * 4` bytes, where width and height
    /// are the values returned by the last [`process_frame`] call.
    pub fn read_output(&self, dst: &mut [u8]) -> Result<()> {
        self.output.read_front(&self.stream, dst)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Returns the (width, height) of the most recently processed output.
    pub fn output_dimensions(&self) -> (u32, u32) {
        (self.output.width, self.output.height)
    }

    /// Get a reference to the CUDA context.
    pub fn cuda_context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Get a reference to the CUDA stream.
    pub fn cuda_stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Get a reference to the front output buffer (GPU memory).
    /// Contains the most recently processed RGBA8 frame data.
    /// The stream must be synchronized before accessing.
    pub fn output_front_slice(&self) -> &cudarc::driver::CudaSlice<u8> {
        self.output.front_slice()
    }

    /// Get the byte size of the active output region.
    pub fn output_size(&self) -> usize {
        self.output.size
    }
}

/// Compute output dimensions based on pixel format and view mode.
fn compute_output_dims(
    raw_w: i32,
    raw_h: i32,
    pixel_format: PixelFormat,
    view_mode: GpuViewMode,
) -> (i32, i32) {
    if pixel_format.is_polarized() {
        if view_mode == GpuViewMode::QuadView {
            // QuadView: output is same size as input
            (raw_w, raw_h)
        } else {
            // Polarization modes: output is half resolution
            (raw_w / 2, raw_h / 2)
        }
    } else {
        // Mono / other formats: output is same size as input
        (raw_w, raw_h)
    }
}

/// Compute grid dimensions for a 2D kernel launch.
#[inline]
fn grid_dim(width: u32, height: u32, block_dim: u32) -> (u32, u32, u32) {
    let gx = (width + block_dim - 1) / block_dim;
    let gy = (height + block_dim - 1) / block_dim;
    (gx, gy, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_view_mode_from_u8() {
        assert_eq!(GpuViewMode::from_u8(0), GpuViewMode::Raw);
        assert_eq!(GpuViewMode::from_u8(1), GpuViewMode::Intensity);
        assert_eq!(GpuViewMode::from_u8(7), GpuViewMode::DoLP);
        assert_eq!(GpuViewMode::from_u8(8), GpuViewMode::QuadView);
        assert_eq!(GpuViewMode::from_u8(255), GpuViewMode::Raw);
    }

    #[test]
    fn test_grid_dim() {
        assert_eq!(grid_dim(32, 32, 16), (2, 2, 1));
        assert_eq!(grid_dim(33, 33, 16), (3, 3, 1));
        assert_eq!(grid_dim(1, 1, 16), (1, 1, 1));
        assert_eq!(grid_dim(2448, 2048, 16), (153, 128, 1));
    }

    #[test]
    fn test_compute_output_dims() {
        // Polarized, non-quad: half resolution
        assert_eq!(
            compute_output_dims(2448, 2048, PixelFormat::PolarizedMono8, GpuViewMode::Intensity),
            (1224, 1024)
        );
        // Polarized, quad: full resolution
        assert_eq!(
            compute_output_dims(2448, 2048, PixelFormat::PolarizedMono8, GpuViewMode::QuadView),
            (2448, 2048)
        );
        // Mono: full resolution
        assert_eq!(
            compute_output_dims(640, 480, PixelFormat::Mono8, GpuViewMode::Raw),
            (640, 480)
        );
    }
}
