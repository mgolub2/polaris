// CUDA C kernel source and PTX compilation via NVRTC.
//
// Contains the polarization processing kernels that mirror the CPU pipeline
// in polaris-polarization, compiled at runtime for the target GPU architecture.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use crate::{CudaError, Result};

/// CUDA C source for all polarization processing kernels.
///
/// View mode codes (matching `ViewMode::to_u8()` in polaris-ui):
///   Raw=0, Intensity=1, Pol0=2, Pol45=3, Pol90=4, Pol135=5, AoLP=6, DoLP=7, QuadView=8
///
/// Superpixel layout (IMX250MZR):
///   (0,0) = 90 deg   (1,0) = 45 deg
///   (0,1) = 135 deg  (1,1) = 0 deg
pub const KERNEL_SOURCE: &str = r#"
// Define pi constant (normally from math_constants.h, but NVRTC may not find
// the system include path). This matches CUDART_PI_F exactly.
#ifndef CUDART_PI_F
#define CUDART_PI_F 3.141592653589793238462643383279502884197f
#endif

// ---------- HSV to RGB helper ----------
// H in [0, 360), S and V in [0, 1].
// Writes r, g, b in [0, 1].
__device__ void hsv_to_rgb(float h, float s, float v,
                           float *r, float *g, float *b)
{
    h = fmodf(h, 360.0f);
    float c = v * s;
    float x = c * (1.0f - fabsf(fmodf(h / 60.0f, 2.0f) - 1.0f));
    float m = v - c;

    float r1, g1, b1;
    if (h < 60.0f) {
        r1 = c; g1 = x; b1 = 0.0f;
    } else if (h < 120.0f) {
        r1 = x; g1 = c; b1 = 0.0f;
    } else if (h < 180.0f) {
        r1 = 0.0f; g1 = c; b1 = x;
    } else if (h < 240.0f) {
        r1 = 0.0f; g1 = x; b1 = c;
    } else if (h < 300.0f) {
        r1 = x; g1 = 0.0f; b1 = c;
    } else {
        r1 = c; g1 = 0.0f; b1 = x;
    }

    *r = r1 + m;
    *g = g1 + m;
    *b = b1 + m;
}

// ---------- Main polarization kernel (u8 input) ----------
// One thread per output pixel (half resolution).
// raw_in:    raw sensor data, row-major, u8
// rgba_out:  output RGBA8, row-major, 4 bytes per pixel
// raw_w:     full-resolution width of the sensor frame
// raw_h:     full-resolution height of the sensor frame
// view_mode: 0=Raw, 1=Intensity, 2=Pol0, 3=Pol45, 4=Pol90, 5=Pol135, 6=AoLP, 7=DoLP
// max_s0:    pre-computed max S0 value for auto-scaling (intensity / single-channel modes)
extern "C" __global__ void polarization_to_rgba_u8(
    const unsigned char * __restrict__ raw_in,
    unsigned char * __restrict__ rgba_out,
    int raw_w,
    int raw_h,
    int view_mode,
    float max_s0)
{
    int out_w = raw_w / 2;
    int out_h = raw_h / 2;
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h) return;

    // Superpixel origin in raw image
    int sx = ox * 2;
    int sy = oy * 2;

    // Read 4 samples using texture cache (__ldg)
    // IMX250MZR layout:
    //   (sx,   sy  ) = 90 deg
    //   (sx+1, sy  ) = 45 deg
    //   (sx,   sy+1) = 135 deg
    //   (sx+1, sy+1) = 0 deg
    float i_90  = (float)__ldg(&raw_in[sy       * raw_w + sx    ]) / 255.0f;
    float i_45  = (float)__ldg(&raw_in[sy       * raw_w + sx + 1]) / 255.0f;
    float i_135 = (float)__ldg(&raw_in[(sy + 1) * raw_w + sx    ]) / 255.0f;
    float i_0   = (float)__ldg(&raw_in[(sy + 1) * raw_w + sx + 1]) / 255.0f;

    // Stokes parameters
    float s0 = (i_0 + i_45 + i_90 + i_135) / 2.0f;
    float s1 = i_0 - i_90;
    float s2 = i_45 - i_135;

    // AoLP: 0.5 * atan2(s2, s1), wrapped to [0, pi)
    float aolp = 0.5f * atan2f(s2, s1);
    if (aolp < 0.0f) aolp += CUDART_PI_F;

    // DoLP: sqrt(s1^2 + s2^2) / s0, clamped to [0, 1]
    float dolp;
    if (s0 > 1e-6f) {
        dolp = sqrtf(s1 * s1 + s2 * s2) / s0;
        dolp = fminf(fmaxf(dolp, 0.0f), 1.0f);
    } else {
        dolp = 0.0f;
    }

    // Auto-scale factor for intensity/channel modes
    float scale = (max_s0 > 1e-6f) ? (1.0f / max_s0) : 1.0f;

    unsigned char R, G, B;

    switch (view_mode) {
        case 1: { // Intensity (S0) - auto-scaled grayscale
            unsigned char v = (unsigned char)fminf(fmaxf(s0 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 2: { // Pol 0 deg - auto-scaled grayscale
            unsigned char v = (unsigned char)fminf(fmaxf(i_0 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 3: { // Pol 45 deg
            unsigned char v = (unsigned char)fminf(fmaxf(i_45 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 4: { // Pol 90 deg
            unsigned char v = (unsigned char)fminf(fmaxf(i_90 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 5: { // Pol 135 deg
            unsigned char v = (unsigned char)fminf(fmaxf(i_135 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 6: { // AoLP - HSV colormap (hue=angle, sat=DoLP, val=1.0)
            float hue = (aolp / CUDART_PI_F) * 360.0f;
            float sat = dolp;
            float rf, gf, bf;
            hsv_to_rgb(hue, sat, 1.0f, &rf, &gf, &bf);
            R = (unsigned char)(rf * 255.0f);
            G = (unsigned char)(gf * 255.0f);
            B = (unsigned char)(bf * 255.0f);
            break;
        }
        case 7: { // DoLP - grayscale
            unsigned char v = (unsigned char)(dolp * 255.0f);
            R = G = B = v;
            break;
        }
        default: { // Raw (mode 0) - just show raw intensity as grayscale
            // For mode 0 with polarized data, show the raw 90-deg pixel
            unsigned char v = (unsigned char)fminf(fmaxf(i_90 * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
    }

    int out_idx = (oy * out_w + ox) * 4;
    rgba_out[out_idx + 0] = R;
    rgba_out[out_idx + 1] = G;
    rgba_out[out_idx + 2] = B;
    rgba_out[out_idx + 3] = 255;
}

// ---------- Main polarization kernel (u16 input) ----------
// Same as above but reads unsigned short input for 12/16-bit formats.
extern "C" __global__ void polarization_to_rgba_u16(
    const unsigned short * __restrict__ raw_in,
    unsigned char * __restrict__ rgba_out,
    int raw_w,
    int raw_h,
    int view_mode,
    float max_s0,
    float max_val)
{
    int out_w = raw_w / 2;
    int out_h = raw_h / 2;
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h) return;

    int sx = ox * 2;
    int sy = oy * 2;

    // Read 4 samples, normalize by max_val (e.g. 4095 for 12-bit, 65535 for 16-bit)
    float inv_max = 1.0f / max_val;
    float i_90  = (float)__ldg(&raw_in[sy       * raw_w + sx    ]) * inv_max;
    float i_45  = (float)__ldg(&raw_in[sy       * raw_w + sx + 1]) * inv_max;
    float i_135 = (float)__ldg(&raw_in[(sy + 1) * raw_w + sx    ]) * inv_max;
    float i_0   = (float)__ldg(&raw_in[(sy + 1) * raw_w + sx + 1]) * inv_max;

    // Stokes parameters
    float s0 = (i_0 + i_45 + i_90 + i_135) / 2.0f;
    float s1 = i_0 - i_90;
    float s2 = i_45 - i_135;

    float aolp = 0.5f * atan2f(s2, s1);
    if (aolp < 0.0f) aolp += CUDART_PI_F;

    float dolp;
    if (s0 > 1e-6f) {
        dolp = sqrtf(s1 * s1 + s2 * s2) / s0;
        dolp = fminf(fmaxf(dolp, 0.0f), 1.0f);
    } else {
        dolp = 0.0f;
    }

    float scale = (max_s0 > 1e-6f) ? (1.0f / max_s0) : 1.0f;

    unsigned char R, G, B;

    switch (view_mode) {
        case 1: {
            unsigned char v = (unsigned char)fminf(fmaxf(s0 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 2: {
            unsigned char v = (unsigned char)fminf(fmaxf(i_0 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 3: {
            unsigned char v = (unsigned char)fminf(fmaxf(i_45 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 4: {
            unsigned char v = (unsigned char)fminf(fmaxf(i_90 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 5: {
            unsigned char v = (unsigned char)fminf(fmaxf(i_135 * scale * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
        case 6: {
            float hue = (aolp / CUDART_PI_F) * 360.0f;
            float sat = dolp;
            float rf, gf, bf;
            hsv_to_rgb(hue, sat, 1.0f, &rf, &gf, &bf);
            R = (unsigned char)(rf * 255.0f);
            G = (unsigned char)(gf * 255.0f);
            B = (unsigned char)(bf * 255.0f);
            break;
        }
        case 7: {
            unsigned char v = (unsigned char)(dolp * 255.0f);
            R = G = B = v;
            break;
        }
        default: {
            unsigned char v = (unsigned char)fminf(fmaxf(i_90 * 255.0f, 0.0f), 255.0f);
            R = G = B = v;
            break;
        }
    }

    int out_idx = (oy * out_w + ox) * 4;
    rgba_out[out_idx + 0] = R;
    rgba_out[out_idx + 1] = G;
    rgba_out[out_idx + 2] = B;
    rgba_out[out_idx + 3] = 255;
}

// ---------- Quad view kernel (u8 input) ----------
// Writes 4 polarization channels into a 2x2 grid.
// Output size = input size (raw_w x raw_h).
// Quadrants: top-left=0 deg, top-right=45 deg, bottom-left=90 deg, bottom-right=135 deg.
//
// Each quadrant is (raw_w/2) x (raw_h/2) pixels.
// One thread per output pixel.
extern "C" __global__ void quad_view_to_rgba_u8(
    const unsigned char * __restrict__ raw_in,
    unsigned char * __restrict__ rgba_out,
    int raw_w,
    int raw_h,
    float max_val_scale)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= raw_w || py >= raw_h) return;

    int half_w = raw_w / 2;
    int half_h = raw_h / 2;

    // Determine which quadrant this output pixel belongs to
    int qx = px / half_w;  // 0 = left, 1 = right
    int qy = py / half_h;  // 0 = top, 1 = bottom

    // Local coordinate within the quadrant
    int lx = px % half_w;
    int ly = py % half_h;

    // Map quadrant to superpixel offset within 2x2 block
    // top-left (qx=0,qy=0) = 0 deg  -> superpixel (1,1)
    // top-right(qx=1,qy=0) = 45 deg -> superpixel (1,0)
    // bot-left (qx=0,qy=1) = 90 deg -> superpixel (0,0)
    // bot-right(qx=1,qy=1) = 135deg -> superpixel (0,1)
    int dx, dy;
    if (qx == 0 && qy == 0) {
        // 0 deg
        dx = 1; dy = 1;
    } else if (qx == 1 && qy == 0) {
        // 45 deg
        dx = 1; dy = 0;
    } else if (qx == 0 && qy == 1) {
        // 90 deg
        dx = 0; dy = 0;
    } else {
        // 135 deg
        dx = 0; dy = 1;
    }

    int raw_x = lx * 2 + dx;
    int raw_y = ly * 2 + dy;
    float val = (float)__ldg(&raw_in[raw_y * raw_w + raw_x]) / 255.0f;

    // Apply auto-scale
    unsigned char v = (unsigned char)fminf(fmaxf(val * max_val_scale * 255.0f, 0.0f), 255.0f);

    int out_idx = (py * raw_w + px) * 4;
    rgba_out[out_idx + 0] = v;
    rgba_out[out_idx + 1] = v;
    rgba_out[out_idx + 2] = v;
    rgba_out[out_idx + 3] = 255;
}

// ---------- Mono8 passthrough ----------
// Simple grayscale to RGBA conversion for non-polarized Mono8 frames.
extern "C" __global__ void mono_to_rgba_u8(
    const unsigned char * __restrict__ in_data,
    unsigned char * __restrict__ rgba_out,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char v = __ldg(&in_data[y * width + x]);

    int out_idx = (y * width + x) * 4;
    rgba_out[out_idx + 0] = v;
    rgba_out[out_idx + 1] = v;
    rgba_out[out_idx + 2] = v;
    rgba_out[out_idx + 3] = 255;
}

// ---------- Mono12/16 passthrough ----------
// Grayscale to RGBA for 12/16-bit mono formats, scaled by max_val.
extern "C" __global__ void mono_to_rgba_u16(
    const unsigned short * __restrict__ in_data,
    unsigned char * __restrict__ rgba_out,
    int width,
    int height,
    float max_val)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float val = (float)__ldg(&in_data[y * width + x]);
    float inv_max = (max_val > 0.0f) ? (1.0f / max_val) : 1.0f;
    unsigned char v = (unsigned char)fminf(val * inv_max * 255.0f, 255.0f);

    int out_idx = (y * width + x) * 4;
    rgba_out[out_idx + 0] = v;
    rgba_out[out_idx + 1] = v;
    rgba_out[out_idx + 2] = v;
    rgba_out[out_idx + 3] = 255;
}
"#;

/// Holds the compiled CUDA module and function handles for all kernels.
pub struct CompiledKernels {
    /// The loaded CUDA module containing all kernels.
    pub module: Arc<CudaModule>,
    /// Polarization processing kernel for u8 input.
    pub polarization_to_rgba_u8: CudaFunction,
    /// Polarization processing kernel for u16 input.
    pub polarization_to_rgba_u16: CudaFunction,
    /// Quad-view kernel for u8 input.
    pub quad_view_to_rgba_u8: CudaFunction,
    /// Mono8 grayscale passthrough.
    pub mono_to_rgba_u8: CudaFunction,
    /// Mono12/16 grayscale passthrough.
    pub mono_to_rgba_u16: CudaFunction,
}

impl CompiledKernels {
    /// Compile the CUDA kernel source with NVRTC and load all function handles.
    ///
    /// Uses `sm_87` (Jetson Orin Nano) as the target architecture with
    /// flush-to-zero, fast multiply-add, and relaxed precision division.
    pub fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let opts = CompileOptions {
            arch: Some("sm_87"),
            ftz: Some(true),
            prec_div: Some(false),
            fmad: Some(true),
            ..Default::default()
        };

        let ptx = compile_ptx_with_opts(KERNEL_SOURCE, opts)
            .map_err(|e| CudaError::Compile(format!("{e:?}")))?;

        let module = ctx.load_module(ptx)?;

        let polarization_to_rgba_u8 = module.load_function("polarization_to_rgba_u8")?;
        let polarization_to_rgba_u16 = module.load_function("polarization_to_rgba_u16")?;
        let quad_view_to_rgba_u8 = module.load_function("quad_view_to_rgba_u8")?;
        let mono_to_rgba_u8 = module.load_function("mono_to_rgba_u8")?;
        let mono_to_rgba_u16 = module.load_function("mono_to_rgba_u16")?;

        Ok(Self {
            module,
            polarization_to_rgba_u8,
            polarization_to_rgba_u16,
            quad_view_to_rgba_u8,
            mono_to_rgba_u8,
            mono_to_rgba_u16,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_compilation() {
        let ctx = CudaContext::new(0).expect("Failed to create CUDA context (no GPU?)");
        let kernels = CompiledKernels::compile(&ctx)
            .expect("Failed to compile CUDA kernels");

        // Verify all function handles are valid by printing their debug repr
        println!("Module: {:?}", kernels.module);
        println!("polarization_to_rgba_u8: {:?}", kernels.polarization_to_rgba_u8);
        println!("polarization_to_rgba_u16: {:?}", kernels.polarization_to_rgba_u16);
        println!("quad_view_to_rgba_u8: {:?}", kernels.quad_view_to_rgba_u8);
        println!("mono_to_rgba_u8: {:?}", kernels.mono_to_rgba_u8);
        println!("mono_to_rgba_u16: {:?}", kernels.mono_to_rgba_u16);
    }
}
