// CUDA RGBA→I420 conversion with configurable downscale.
//
// Converts RGBA8 frames to I420 (YUV 4:2:0 planar) at a target resolution
// entirely on the GPU via NVRTC. The scale factor (1x or 2x) is computed
// from the ratio of input to output dimensions, so the same kernel handles
// both 1224x1024 (pass-through) and 2448x2048 (2x downscale) inputs.
// Uses BT.601 color matrix for RGB→YUV conversion.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

/// CUDA C source for the RGBA→I420 conversion kernel.
///
/// One thread per output Y pixel. Computes the scale factor from
/// `in_width / out_width` at runtime. When scale == 1, each output pixel
/// maps to one input pixel (no averaging). When scale == 2, a 2x2 block
/// of input pixels is box-averaged. Threads at even (x,y) positions also
/// write U and V chroma planes (4:2:0 subsampling).
const I420_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void rgba_to_i420(
    const unsigned char * __restrict__ rgba_in,
    unsigned char * __restrict__ i420_out,
    int in_width,
    int in_height,
    int out_width,
    int out_height)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ox >= out_width || oy >= out_height) return;

    // Compute scale factor from input/output ratio (1 or 2)
    int scale = in_width / out_width;
    if (scale < 1) scale = 1;

    int r, g, b;

    if (scale == 1) {
        // 1:1 mapping — single pixel lookup
        int idx = (oy * in_width + ox) * 4;
        r = __ldg(&rgba_in[idx + 0]);
        g = __ldg(&rgba_in[idx + 1]);
        b = __ldg(&rgba_in[idx + 2]);
    } else {
        // NxN box-average downscale
        int ix = ox * scale;
        int iy = oy * scale;
        int ra = 0, ga = 0, ba = 0;
        int count = scale * scale;
        for (int dy = 0; dy < scale; dy++) {
            for (int dx = 0; dx < scale; dx++) {
                int sx = ix + dx;
                int sy = iy + dy;
                if (sx >= in_width)  sx = in_width - 1;
                if (sy >= in_height) sy = in_height - 1;
                int idx = (sy * in_width + sx) * 4;
                ra += __ldg(&rgba_in[idx + 0]);
                ga += __ldg(&rgba_in[idx + 1]);
                ba += __ldg(&rgba_in[idx + 2]);
            }
        }
        r = ra / count;
        g = ga / count;
        b = ba / count;
    }

    // BT.601 RGB -> Y
    int y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    if (y < 16) y = 16;
    if (y > 235) y = 235;

    // Write Y plane
    i420_out[oy * out_width + ox] = (unsigned char)y;

    // Write U and V planes (4:2:0 co-located with top-left)
    if ((ox & 1) == 0 && (oy & 1) == 0) {
        int u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
        int v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
        if (u < 16) u = 16; if (u > 240) u = 240;
        if (v < 16) v = 16; if (v > 240) v = 240;

        int chroma_w = out_width / 2;
        int y_plane_size = out_width * out_height;
        int u_plane_size = chroma_w * (out_height / 2);

        int cx = ox / 2;
        int cy = oy / 2;

        i420_out[y_plane_size + cy * chroma_w + cx] = (unsigned char)u;
        i420_out[y_plane_size + u_plane_size + cy * chroma_w + cx] = (unsigned char)v;
    }
}
"#;

/// Thread block dimension for the I420 kernel (16x16 = 256 threads).
const BLOCK_DIM: u32 = 16;

/// CUDA RGBA→I420 converter with configurable target resolution.
///
/// Compiles the conversion kernel via NVRTC at construction time and holds a
/// pre-allocated output buffer for the I420 frame. The output dimensions are
/// fixed at construction (e.g. 1224x1024) and the kernel handles 1:1 or 2:1
/// scaling automatically based on the input dimensions.
pub struct I420Converter {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    #[allow(dead_code)]
    module: Arc<CudaModule>,
    i420_buf: CudaSlice<u8>,
    target_width: u32,
    target_height: u32,
    out_width: u32,
    out_height: u32,
    i420_size: usize,
}

impl I420Converter {
    /// Create a new I420 converter with a fixed target output resolution.
    ///
    /// Compiles the CUDA kernel for `sm_87` (Jetson Orin Nano) and allocates
    /// an output buffer for `target_width x target_height` I420 frames.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        target_width: u32,
        target_height: u32,
    ) -> Result<Self, String> {
        let opts = CompileOptions {
            arch: Some("sm_87"),
            ftz: Some(true),
            prec_div: Some(false),
            fmad: Some(true),
            ..Default::default()
        };

        let ptx = compile_ptx_with_opts(I420_KERNEL_SOURCE, opts)
            .map_err(|e| format!("I420 kernel compilation failed: {e:?}"))?;

        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Failed to load I420 module: {e}"))?;

        let kernel = module
            .load_function("rgba_to_i420")
            .map_err(|e| format!("Failed to load rgba_to_i420 function: {e}"))?;

        let max_i420_size = Self::i420_size_for(target_width, target_height);

        let i420_buf = stream
            .alloc_zeros::<u8>(max_i420_size)
            .map_err(|e| format!("Failed to allocate I420 output buffer: {e}"))?;

        Ok(Self {
            stream: Arc::clone(stream),
            kernel,
            module,
            i420_buf,
            target_width,
            target_height,
            out_width: 0,
            out_height: 0,
            i420_size: 0,
        })
    }

    /// Compute I420 output size in bytes for given dimensions.
    /// I420 = Y (w*h) + U (w*h/4) + V (w*h/4) = w*h*3/2
    pub fn i420_size_for(width: u32, height: u32) -> usize {
        (width as usize) * (height as usize) * 3 / 2
    }

    /// Convert an RGBA8 GPU buffer to I420 at the target resolution.
    ///
    /// `rgba_buf` contains `in_width * in_height * 4` bytes of RGBA8 data.
    /// Output is always `target_width x target_height` I420 planar data.
    /// The kernel computes the scale factor from `in_width / target_width`.
    /// Returns `(out_width, out_height, i420_byte_size)`.
    pub fn convert(
        &mut self,
        rgba_buf: &CudaSlice<u8>,
        in_width: u32,
        in_height: u32,
    ) -> Result<(u32, u32, usize), String> {
        let out_w = self.target_width;
        let out_h = self.target_height;
        let i420_size = Self::i420_size_for(out_w, out_h);

        if i420_size > self.i420_buf.len() {
            return Err(format!(
                "I420 output size {} exceeds buffer capacity {}",
                i420_size,
                self.i420_buf.len()
            ));
        }

        let grid_x = (out_w + BLOCK_DIM - 1) / BLOCK_DIM;
        let grid_y = (out_h + BLOCK_DIM - 1) / BLOCK_DIM;

        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
            shared_mem_bytes: 0,
        };

        let in_w = in_width as i32;
        let in_h = in_height as i32;
        let o_w = out_w as i32;
        let o_h = out_h as i32;

        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(rgba_buf)
                .arg(&mut self.i420_buf)
                .arg(&in_w)
                .arg(&in_h)
                .arg(&o_w)
                .arg(&o_h)
                .launch(config)
        }
        .map_err(|e| format!("I420 kernel launch failed: {e}"))?;

        self.stream
            .synchronize()
            .map_err(|e| format!("Stream sync failed after I420 convert: {e}"))?;

        self.out_width = out_w;
        self.out_height = out_h;
        self.i420_size = i420_size;

        Ok((out_w, out_h, i420_size))
    }

    /// Copy the I420 output from device to host memory.
    pub fn read_output(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.i420_size == 0 {
            return Err("No I420 data available (convert not called yet)".to_string());
        }
        if dst.len() < self.i420_size {
            return Err(format!(
                "Destination buffer too small: {} < {}",
                dst.len(),
                self.i420_size
            ));
        }

        let view = self.i420_buf.slice(..self.i420_size);
        self.stream
            .memcpy_dtoh(&view, &mut dst[..self.i420_size])
            .map_err(|e| format!("I420 DtoH copy failed: {e}"))?;

        Ok(())
    }

    /// Returns the target output dimensions.
    #[allow(dead_code)]
    pub fn output_dimensions(&self) -> (u32, u32) {
        (self.out_width, self.out_height)
    }

    /// Returns the byte size of the most recent I420 output.
    #[allow(dead_code)]
    pub fn current_i420_size(&self) -> usize {
        self.i420_size
    }
}
