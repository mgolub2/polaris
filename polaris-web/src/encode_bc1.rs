// CUDA BC1 (DXT1) texture compression kernel.
//
// Compresses RGBA8 frames to BC1 format (8 bytes per 4x4 pixel block, 8:1
// compression ratio) entirely on the GPU via NVRTC. The browser can upload
// the compressed output directly as a WebGPU compressed texture with zero
// CPU decode.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

/// CUDA C source for the BC1 compression kernel.
///
/// One thread per 4x4 block. Uses bounding-box endpoint selection for fast,
/// acceptable-quality compression.
const BC1_KERNEL_SOURCE: &str = r#"
// BC1 (DXT1) compression kernel.
// One thread per 4x4 pixel block.
//
// Input:  RGBA8 image (unsigned char*, row-major, 4 bytes per pixel)
// Output: BC1 blocks (unsigned long long*, 8 bytes per 4x4 block)
//
// Each output block is 64 bits:
//   bits  0-15: color0 (RGB565, little-endian)
//   bits 16-31: color1 (RGB565, little-endian)
//   bits 32-63: 16 x 2-bit lookup indices (pixel [0][0] in bits 32-33)

extern "C" __global__ void bc1_compress(
    const unsigned char * __restrict__ rgba_in,
    unsigned long long * __restrict__ bc1_out,
    int width,
    int height)
{
    // Block coordinates in the BC1 grid
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;

    int blocks_w = (width + 3) / 4;
    int blocks_h = (height + 3) / 4;

    if (bx >= blocks_w || by >= blocks_h) return;

    // Pixel origin for this 4x4 block
    int px0 = bx * 4;
    int py0 = by * 4;

    // Step 1: Read 16 pixels, find bounding-box min/max RGB
    unsigned char min_r = 255, min_g = 255, min_b = 255;
    unsigned char max_r = 0,   max_g = 0,   max_b = 0;

    unsigned char pixels[16][3];  // RGB for each pixel in the block

    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            // Clamp at image edges
            int px = px0 + i;
            int py = py0 + j;
            if (px >= width)  px = width - 1;
            if (py >= height) py = height - 1;

            int idx = (py * width + px) * 4;
            unsigned char r = __ldg(&rgba_in[idx + 0]);
            unsigned char g = __ldg(&rgba_in[idx + 1]);
            unsigned char b = __ldg(&rgba_in[idx + 2]);
            // Alpha ignored for BC1

            int pidx = j * 4 + i;
            pixels[pidx][0] = r;
            pixels[pidx][1] = g;
            pixels[pidx][2] = b;

            if (r < min_r) min_r = r;
            if (g < min_g) min_g = g;
            if (b < min_b) min_b = b;
            if (r > max_r) max_r = r;
            if (g > max_g) max_g = g;
            if (b > max_b) max_b = b;
        }
    }

    // Step 2: Encode bounding-box endpoints as RGB565
    unsigned short c0 = ((unsigned short)(max_r >> 3) << 11) |
                        ((unsigned short)(max_g >> 2) << 5)  |
                        ((unsigned short)(max_b >> 3));

    unsigned short c1 = ((unsigned short)(min_r >> 3) << 11) |
                        ((unsigned short)(min_g >> 2) << 5)  |
                        ((unsigned short)(min_b >> 3));

    // Step 3: Handle equal endpoints (flat block)
    if (c0 == c1) {
        // All pixels map to the same color; indices are all 0
        unsigned long long block = (unsigned long long)c0 |
                                   ((unsigned long long)c1 << 16);
        // indices = 0, so bits 32-63 are zero
        bc1_out[by * blocks_w + bx] = block;
        return;
    }

    // Step 4: Ensure color0 > color1 for 4-color opaque mode
    // If c0 < c1, swap endpoints (and swap min/max pixels)
    if (c0 < c1) {
        unsigned short tmp = c0;
        c0 = c1;
        c1 = tmp;

        unsigned char tr = min_r; min_r = max_r; max_r = tr;
        unsigned char tg = min_g; min_g = max_g; max_g = tg;
        unsigned char tb = min_b; min_b = max_b; max_b = tb;
    }

    // Step 5: Reconstruct 4 palette colors from RGB565 endpoints
    // Expand color0 back to RGB8
    int r0 = (c0 >> 11) & 0x1F; r0 = (r0 << 3) | (r0 >> 2);
    int g0 = (c0 >> 5)  & 0x3F; g0 = (g0 << 2) | (g0 >> 4);
    int b0 = (c0)       & 0x1F; b0 = (b0 << 3) | (b0 >> 2);

    int r1 = (c1 >> 11) & 0x1F; r1 = (r1 << 3) | (r1 >> 2);
    int g1 = (c1 >> 5)  & 0x3F; g1 = (g1 << 2) | (g1 >> 4);
    int b1 = (c1)       & 0x1F; b1 = (b1 << 3) | (b1 >> 2);

    // 4-color palette (color0 > color1 => opaque mode)
    // palette[0] = color0
    // palette[1] = color1
    // palette[2] = (2*color0 + color1) / 3
    // palette[3] = (color0 + 2*color1) / 3
    int pal_r[4], pal_g[4], pal_b[4];
    pal_r[0] = r0; pal_g[0] = g0; pal_b[0] = b0;
    pal_r[1] = r1; pal_g[1] = g1; pal_b[1] = b1;
    pal_r[2] = (2 * r0 + r1 + 1) / 3;
    pal_g[2] = (2 * g0 + g1 + 1) / 3;
    pal_b[2] = (2 * b0 + b1 + 1) / 3;
    pal_r[3] = (r0 + 2 * r1 + 1) / 3;
    pal_g[3] = (g0 + 2 * g1 + 1) / 3;
    pal_b[3] = (b0 + 2 * b1 + 1) / 3;

    // Step 6: For each pixel, find closest palette color (squared Euclidean)
    unsigned int indices = 0;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            int pidx = j * 4 + i;
            int pr = pixels[pidx][0];
            int pg = pixels[pidx][1];
            int pb = pixels[pidx][2];

            int best_idx = 0;
            int best_dist = 0x7FFFFFFF;

            for (int k = 0; k < 4; k++) {
                int dr = pr - pal_r[k];
                int dg = pg - pal_g[k];
                int db = pb - pal_b[k];
                int dist = dr * dr + dg * dg + db * db;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = k;
                }
            }

            // Pack 2-bit index: pixel [j][i] goes into bits (j*4+i)*2
            int bit_pos = pidx * 2;
            indices |= ((unsigned int)best_idx) << bit_pos;
        }
    }

    // Step 7: Pack into 64-bit block
    unsigned long long block = (unsigned long long)c0 |
                               ((unsigned long long)c1 << 16) |
                               ((unsigned long long)indices << 32);

    bc1_out[by * blocks_w + bx] = block;
}
"#;

/// Thread block dimension for the BC1 kernel (16x16 = 256 threads).
const BLOCK_DIM: u32 = 16;

/// CUDA BC1 (DXT1) texture compressor.
///
/// Compiles the BC1 kernel via NVRTC at construction time and holds a
/// pre-allocated output buffer sized for the maximum frame dimensions.
/// Call [`encode`] to compress an RGBA8 `CudaSlice`, then [`read_output`]
/// to copy the compressed data back to host memory.
pub struct Bc1Encoder {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    #[allow(dead_code)]
    module: Arc<CudaModule>,
    bc1_buf: CudaSlice<u8>,
    bc1_size: usize,
    width: u32,
    height: u32,
}

impl Bc1Encoder {
    /// Create a new BC1 encoder.
    ///
    /// Compiles the CUDA kernel for `sm_87` (Jetson Orin Nano) and allocates
    /// an output buffer large enough for `max_width x max_height` frames.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        max_width: u32,
        max_height: u32,
    ) -> Result<Self, String> {
        // Compile the BC1 kernel with NVRTC
        let opts = CompileOptions {
            arch: Some("sm_87"),
            ftz: Some(true),
            prec_div: Some(false),
            fmad: Some(true),
            ..Default::default()
        };

        let ptx = compile_ptx_with_opts(BC1_KERNEL_SOURCE, opts)
            .map_err(|e| format!("BC1 kernel compilation failed: {e:?}"))?;

        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Failed to load BC1 module: {e}"))?;

        let kernel = module
            .load_function("bc1_compress")
            .map_err(|e| format!("Failed to load bc1_compress function: {e}"))?;

        // Allocate output buffer for maximum BC1 size
        let max_bc1_size = Self::bc1_size_for(max_width, max_height);
        let bc1_buf = stream
            .alloc_zeros::<u8>(max_bc1_size)
            .map_err(|e| format!("Failed to allocate BC1 output buffer: {e}"))?;

        Ok(Self {
            stream: Arc::clone(stream),
            kernel,
            module,
            bc1_buf,
            bc1_size: 0,
            width: 0,
            height: 0,
        })
    }

    /// Compute the BC1 output size in bytes for a given image dimension.
    ///
    /// Each 4x4 pixel block produces 8 bytes. Dimensions are rounded up to
    /// the next multiple of 4.
    pub fn bc1_size_for(width: u32, height: u32) -> usize {
        let blocks_w = ((width + 3) / 4) as usize;
        let blocks_h = ((height + 3) / 4) as usize;
        blocks_w * blocks_h * 8
    }

    /// Compress an RGBA8 image on the GPU.
    ///
    /// `rgba_buf` must contain `width * height * 4` bytes of RGBA8 data.
    /// Returns the size in bytes of the compressed BC1 output.
    pub fn encode(
        &mut self,
        rgba_buf: &CudaSlice<u8>,
        width: u32,
        height: u32,
    ) -> Result<usize, String> {
        let bc1_size = Self::bc1_size_for(width, height);
        if bc1_size > self.bc1_buf.len() {
            return Err(format!(
                "BC1 output size {} exceeds buffer capacity {}",
                bc1_size,
                self.bc1_buf.len()
            ));
        }

        let blocks_w = (width + 3) / 4;
        let blocks_h = (height + 3) / 4;

        let grid_x = (blocks_w + BLOCK_DIM - 1) / BLOCK_DIM;
        let grid_y = (blocks_h + BLOCK_DIM - 1) / BLOCK_DIM;

        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
            shared_mem_bytes: 0,
        };

        let width_i32 = width as i32;
        let height_i32 = height as i32;

        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(rgba_buf)
                .arg(&mut self.bc1_buf)
                .arg(&width_i32)
                .arg(&height_i32)
                .launch(config)
        }
        .map_err(|e| format!("BC1 kernel launch failed: {e}"))?;

        self.stream
            .synchronize()
            .map_err(|e| format!("Stream sync failed after BC1 encode: {e}"))?;

        self.bc1_size = bc1_size;
        self.width = width;
        self.height = height;

        Ok(bc1_size)
    }

    /// Copy the compressed BC1 output from device to host memory.
    ///
    /// `dst` must be at least [`current_bc1_size`] bytes long.
    pub fn read_output(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.bc1_size == 0 {
            return Err("No BC1 data available (encode not called yet)".to_string());
        }
        if dst.len() < self.bc1_size {
            return Err(format!(
                "Destination buffer too small: {} < {}",
                dst.len(),
                self.bc1_size
            ));
        }

        let view = self.bc1_buf.slice(..self.bc1_size);
        self.stream
            .memcpy_dtoh(&view, &mut dst[..self.bc1_size])
            .map_err(|e| format!("BC1 DtoH copy failed: {e}"))?;

        Ok(())
    }

    /// Returns the size in bytes of the most recent BC1 encode output.
    pub fn current_bc1_size(&self) -> usize {
        self.bc1_size
    }
}
