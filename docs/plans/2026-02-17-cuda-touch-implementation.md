# CUDA Pipeline & Touch UI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add CUDA-accelerated polarization processing and Hasselblad-style touch UI to Polaris, targeting Jetson Orin Nano with a 7" touchscreen.

**Architecture:** New `polaris-cuda` crate wraps cudarc 0.16.x for CUDA context/kernel management. A fused CUDA C kernel (compiled via NVRTC at startup) replaces the CPU polarization pipeline. The egui UI gains a gesture state machine for swipe/pinch/pan/tap touch interactions, with a pull-up controls drawer replacing the sidebar on touch displays.

**Tech Stack:** Rust, cudarc 0.16.x (CUDA 12.6, NVRTC), egui/eframe 0.31, aravis GigE Vision

---

### Task 1: Create polaris-cuda crate scaffold

**Files:**
- Create: `polaris-cuda/Cargo.toml`
- Create: `polaris-cuda/src/lib.rs`
- Modify: `Cargo.toml:2-6` (workspace members)

**Step 1: Add polaris-cuda to workspace**

Edit `Cargo.toml` workspace members:
```toml
[workspace]
members = [
    "polaris-core",
    "polaris-polarization",
    "polaris-cuda",
    "polaris-ui",
]
resolver = "2"
```

**Step 2: Create polaris-cuda/Cargo.toml**

```toml
[package]
name = "polaris-cuda"
version = "0.1.0"
edition = "2021"

[dependencies]
polaris-core = { path = "../polaris-core" }
cudarc = { version = "0.16", features = ["cuda-12060", "nvrtc"] }
log = "0.4"
thiserror = "2"
```

**Step 3: Create polaris-cuda/src/lib.rs with error types and re-exports**

```rust
pub mod buffers;
pub mod kernels;
pub mod processor;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum CudaError {
    #[error("CUDA driver error: {0}")]
    Driver(#[from] cudarc::driver::DriverError),
    #[error("NVRTC compilation error: {0}")]
    Compile(String),
    #[error("No CUDA device found")]
    NoDevice,
    #[error("Kernel not found: {0}")]
    KernelNotFound(String),
    #[error("Buffer size mismatch: expected {expected}, got {got}")]
    BufferSize { expected: usize, got: usize },
}

pub type Result<T> = std::result::Result<T, CudaError>;
```

**Step 4: Create stub modules**

Create `polaris-cuda/src/buffers.rs`:
```rust
// GPU ring buffer and pinned output buffer management
```

Create `polaris-cuda/src/kernels.rs`:
```rust
// CUDA C kernel source and PTX compilation
```

Create `polaris-cuda/src/processor.rs`:
```rust
// CudaProcessor: kernel dispatch per ViewMode + PixelFormat
```

**Step 5: Verify it compiles**

Run: `cargo check -p polaris-cuda`
Expected: Compiles with warnings about empty modules

**Step 6: Commit**

```bash
git add polaris-cuda/ Cargo.toml
git commit -m "feat: add polaris-cuda crate scaffold with cudarc dependency"
```

---

### Task 2: Implement CUDA kernel source and compilation

**Files:**
- Modify: `polaris-cuda/src/kernels.rs`

**Step 1: Write the CUDA C kernel source**

The kernel source is a `const &str` containing all three kernels. The polarization kernel implements the same math as `polaris-polarization/src/extract.rs:73-83`, `stokes.rs:44-75`, and `colormap.rs:1-124` but fused into a single GPU pass.

Write `polaris-cuda/src/kernels.rs`:
```rust
use std::sync::Arc;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use crate::{CudaError, Result};

/// CUDA C source for all Polaris processing kernels.
/// Compiled at startup via NVRTC, cached as PTX.
pub const KERNEL_SOURCE: &str = r#"
#include <math_constants.h>

// View mode constants (must match ViewMode::to_u8 in viewport.rs)
#define VIEW_RAW       0
#define VIEW_INTENSITY 1
#define VIEW_POL0      2
#define VIEW_POL45     3
#define VIEW_POL90     4
#define VIEW_POL135    5
#define VIEW_AOLP      6
#define VIEW_DOLP      7
#define VIEW_QUAD      8

// IMX250MZR superpixel layout:
//   (0,0) = 90°   (1,0) = 45°
//   (0,1) = 135°  (1,1) = 0°

__device__ void hsv_to_rgb(float h, float s, float v,
                           unsigned char* r, unsigned char* g, unsigned char* b) {
    float c = v * s;
    float hp = fmodf(h / 60.0f, 6.0f);
    float x = c * (1.0f - fabsf(fmodf(hp, 2.0f) - 1.0f));
    float m = v - c;

    float r1, g1, b1;
    if (hp < 1.0f)      { r1 = c; g1 = x; b1 = 0; }
    else if (hp < 2.0f) { r1 = x; g1 = c; b1 = 0; }
    else if (hp < 3.0f) { r1 = 0; g1 = c; b1 = x; }
    else if (hp < 4.0f) { r1 = 0; g1 = x; b1 = c; }
    else if (hp < 5.0f) { r1 = x; g1 = 0; b1 = c; }
    else                { r1 = c; g1 = 0; b1 = x; }

    *r = (unsigned char)fminf((r1 + m) * 255.0f, 255.0f);
    *g = (unsigned char)fminf((g1 + m) * 255.0f, 255.0f);
    *b = (unsigned char)fminf((b1 + m) * 255.0f, 255.0f);
}

// Fused polarization pipeline: raw superpixel -> Stokes -> colormap -> RGBA
// One thread per OUTPUT pixel (half-res).
// Output dimensions: out_w = width/2, out_h = height/2
extern "C" __global__ void polarization_to_rgba_u8(
    const unsigned char* __restrict__ raw,
    unsigned char* __restrict__ rgba,
    int width,          // input width (full sensor)
    int height,         // input height (full sensor)
    int out_w,          // output width = width/2
    int out_h,          // output height = height/2
    int view_mode,
    float max_val       // 255.0 for 8-bit
) {
    int sx = blockIdx.x * blockDim.x + threadIdx.x;
    int sy = blockIdx.y * blockDim.y + threadIdx.y;
    if (sx >= out_w || sy >= out_h) return;

    // Read 2x2 superpixel
    int x = sx * 2;
    int y = sy * 2;
    float p90  = __ldg(&raw[y * width + x])         / max_val;  // (0,0) = 90 deg
    float p45  = __ldg(&raw[y * width + x + 1])     / max_val;  // (1,0) = 45 deg
    float p135 = __ldg(&raw[(y+1) * width + x])     / max_val;  // (0,1) = 135 deg
    float p0   = __ldg(&raw[(y+1) * width + x + 1]) / max_val;  // (1,1) = 0 deg

    // Stokes parameters
    float s0 = (p0 + p45 + p90 + p135) * 0.5f;
    float s1 = p0 - p90;
    float s2 = p45 - p135;

    unsigned char r, g, b;

    switch (view_mode) {
        case VIEW_RAW:
        case VIEW_INTENSITY: {
            // Auto-scale: use raw s0 * 255 (already normalized, so scale back)
            unsigned char v = (unsigned char)fminf(s0 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL0: {
            unsigned char v = (unsigned char)fminf(p0 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL45: {
            unsigned char v = (unsigned char)fminf(p45 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL90: {
            unsigned char v = (unsigned char)fminf(p90 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL135: {
            unsigned char v = (unsigned char)fminf(p135 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_AOLP: {
            float aolp = 0.5f * atan2f(s2, s1);
            if (aolp < 0.0f) aolp += CUDART_PI_F;
            float dolp = (s0 > 1e-6f)
                ? fminf(sqrtf(s1*s1 + s2*s2) / s0, 1.0f)
                : 0.0f;
            // Map [0, pi) -> [0, 360) hue
            float hue = (aolp / CUDART_PI_F) * 360.0f;
            hsv_to_rgb(hue, dolp, 1.0f, &r, &g, &b);
            break;
        }
        case VIEW_DOLP: {
            float dolp = (s0 > 1e-6f)
                ? fminf(sqrtf(s1*s1 + s2*s2) / s0, 1.0f)
                : 0.0f;
            unsigned char v = (unsigned char)(dolp * 255.0f);
            r = g = b = v;
            break;
        }
        default: {
            // QuadView handled separately
            r = g = b = (unsigned char)fminf(s0 * 255.0f, 255.0f);
            break;
        }
    }

    int oidx = (sy * out_w + sx) * 4;
    rgba[oidx]     = r;
    rgba[oidx + 1] = g;
    rgba[oidx + 2] = b;
    rgba[oidx + 3] = 255;  // alpha
}

// Same as above but for 16-bit (12-bit in 16-bit container) input
extern "C" __global__ void polarization_to_rgba_u16(
    const unsigned short* __restrict__ raw,
    unsigned char* __restrict__ rgba,
    int width, int height, int out_w, int out_h,
    int view_mode, float max_val
) {
    int sx = blockIdx.x * blockDim.x + threadIdx.x;
    int sy = blockIdx.y * blockDim.y + threadIdx.y;
    if (sx >= out_w || sy >= out_h) return;

    int x = sx * 2;
    int y = sy * 2;
    float p90  = (float)__ldg(&raw[y * width + x])         / max_val;
    float p45  = (float)__ldg(&raw[y * width + x + 1])     / max_val;
    float p135 = (float)__ldg(&raw[(y+1) * width + x])     / max_val;
    float p0   = (float)__ldg(&raw[(y+1) * width + x + 1]) / max_val;

    float s0 = (p0 + p45 + p90 + p135) * 0.5f;
    float s1 = p0 - p90;
    float s2 = p45 - p135;

    unsigned char r, g, b;

    switch (view_mode) {
        case VIEW_RAW:
        case VIEW_INTENSITY: {
            unsigned char v = (unsigned char)fminf(s0 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL0: {
            unsigned char v = (unsigned char)fminf(p0 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL45: {
            unsigned char v = (unsigned char)fminf(p45 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL90: {
            unsigned char v = (unsigned char)fminf(p90 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_POL135: {
            unsigned char v = (unsigned char)fminf(p135 * 255.0f, 255.0f);
            r = g = b = v;
            break;
        }
        case VIEW_AOLP: {
            float aolp = 0.5f * atan2f(s2, s1);
            if (aolp < 0.0f) aolp += CUDART_PI_F;
            float dolp = (s0 > 1e-6f)
                ? fminf(sqrtf(s1*s1 + s2*s2) / s0, 1.0f)
                : 0.0f;
            float hue = (aolp / CUDART_PI_F) * 360.0f;
            hsv_to_rgb(hue, dolp, 1.0f, &r, &g, &b);
            break;
        }
        case VIEW_DOLP: {
            float dolp = (s0 > 1e-6f)
                ? fminf(sqrtf(s1*s1 + s2*s2) / s0, 1.0f)
                : 0.0f;
            unsigned char v = (unsigned char)(dolp * 255.0f);
            r = g = b = v;
            break;
        }
        default: {
            r = g = b = (unsigned char)fminf(s0 * 255.0f, 255.0f);
            break;
        }
    }

    int oidx = (sy * out_w + sx) * 4;
    rgba[oidx]     = r;
    rgba[oidx + 1] = g;
    rgba[oidx + 2] = b;
    rgba[oidx + 3] = 255;
}

// QuadView kernel: writes 4 channels into a 2x2 grid output
extern "C" __global__ void quad_view_to_rgba_u8(
    const unsigned char* __restrict__ raw,
    unsigned char* __restrict__ rgba,
    int width, int height,
    int out_w, int out_h,   // out_w = width, out_h = height (same as input!)
    float max_val
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int hw = width / 2;
    int hh = height / 2;
    if (ox >= width || oy >= height) return;

    // Determine which quadrant and source pixel
    int qx = ox / hw;  // 0 or 1
    int qy = oy / hh;  // 0 or 1
    int sx = ox % hw;
    int sy = oy % hh;

    // Read the corresponding superpixel
    int x = sx * 2;
    int y = sy * 2;
    float p90  = __ldg(&raw[y * width + x])         / max_val;
    float p45  = __ldg(&raw[y * width + x + 1])     / max_val;
    float p135 = __ldg(&raw[(y+1) * width + x])     / max_val;
    float p0   = __ldg(&raw[(y+1) * width + x + 1]) / max_val;

    // Select channel based on quadrant:
    // top-left=0 deg, top-right=45 deg, bottom-left=90 deg, bottom-right=135 deg
    float val;
    if (qx == 0 && qy == 0) val = p0;
    else if (qx == 1 && qy == 0) val = p45;
    else if (qx == 0 && qy == 1) val = p90;
    else val = p135;

    unsigned char v = (unsigned char)fminf(val * 255.0f, 255.0f);
    int oidx = (oy * out_w + ox) * 4;
    rgba[oidx]     = v;
    rgba[oidx + 1] = v;
    rgba[oidx + 2] = v;
    rgba[oidx + 3] = 255;
}

// Simple mono8 passthrough to RGBA
extern "C" __global__ void mono_to_rgba_u8(
    const unsigned char* __restrict__ raw,
    unsigned char* __restrict__ rgba,
    int width, int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    unsigned char v = __ldg(&raw[y * width + x]);
    int oidx = (y * width + x) * 4;
    rgba[oidx]     = v;
    rgba[oidx + 1] = v;
    rgba[oidx + 2] = v;
    rgba[oidx + 3] = 255;
}

// Mono 16-bit (12-bit in 16-bit container) to RGBA
extern "C" __global__ void mono_to_rgba_u16(
    const unsigned short* __restrict__ raw,
    unsigned char* __restrict__ rgba,
    int width, int height, float max_val
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float val = (float)__ldg(&raw[y * width + x]) / max_val;
    unsigned char v = (unsigned char)fminf(val * 255.0f, 255.0f);
    int oidx = (y * width + x) * 4;
    rgba[oidx]     = v;
    rgba[oidx + 1] = v;
    rgba[oidx + 2] = v;
    rgba[oidx + 3] = 255;
}
"#;

/// Compiled kernel module with function handles.
pub struct CompiledKernels {
    pub module: Arc<CudaModule>,
    pub polarization_to_rgba_u8: CudaFunction,
    pub polarization_to_rgba_u16: CudaFunction,
    pub quad_view_to_rgba_u8: CudaFunction,
    pub mono_to_rgba_u8: CudaFunction,
    pub mono_to_rgba_u16: CudaFunction,
}

impl CompiledKernels {
    /// Compile kernels via NVRTC and load into the given CUDA context.
    pub fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        log::info!("Compiling CUDA kernels via NVRTC...");
        let opts = CompileOptions {
            arch: Some("sm_87"),  // Orin Nano compute capability 8.7
            ftz: Some(true),
            prec_div: Some(false),
            fmad: Some(true),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(KERNEL_SOURCE, opts)
            .map_err(|e| CudaError::Compile(format!("{:?}", e)))?;
        log::info!("CUDA kernel compilation successful");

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
```

**Step 2: Write test for kernel compilation**

Add to bottom of `polaris-cuda/src/kernels.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_compilation() {
        let ctx = CudaContext::new(0).expect("No CUDA device");
        let kernels = CompiledKernels::compile(&ctx).expect("Kernel compilation failed");
        // If we got here, all 5 kernels compiled and loaded successfully
        let _ = kernels;
    }
}
```

**Step 3: Run test**

Run: `cargo test -p polaris-cuda test_kernel_compilation -- --nocapture`
Expected: PASS (on Orin Nano with CUDA 12.6)

**Step 4: Commit**

```bash
git add polaris-cuda/src/kernels.rs
git commit -m "feat(cuda): add CUDA C kernel source and NVRTC compilation"
```

---

### Task 3: Implement GPU buffer management

**Files:**
- Modify: `polaris-cuda/src/buffers.rs`

**Step 1: Implement GpuRingBuffer and PinnedOutput**

Write `polaris-cuda/src/buffers.rs`:
```rust
use std::sync::Arc;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use crate::Result;

const NUM_SLOTS: usize = 4;
const ALIGNMENT: usize = 64;

/// Align a value up to the given alignment.
fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) / align * align
}

/// 4-slot GPU ring buffer for incoming raw frames.
/// Modeled after fastvideo gpu-camera-sample's FrameBuffer.
pub struct GpuRingBuffer {
    slots: Vec<CudaSlice<u8>>,
    write_idx: usize,
    slot_size: usize,
    pub pitch: u32,
}

impl GpuRingBuffer {
    /// Create a ring buffer sized for frames of `max_width * max_height * bytes_per_pixel`.
    pub fn new(stream: &Arc<CudaStream>, max_width: u32, max_height: u32, max_bpp: u32) -> Result<Self> {
        let pitch = align_up(max_width as usize * max_bpp as usize, ALIGNMENT);
        let slot_size = pitch * max_height as usize;

        let mut slots = Vec::with_capacity(NUM_SLOTS);
        for _ in 0..NUM_SLOTS {
            slots.push(stream.alloc_zeros::<u8>(slot_size)?);
        }

        Ok(Self {
            slots,
            write_idx: 0,
            slot_size,
            pitch: pitch as u32,
        })
    }

    /// Copy a raw frame into the next ring buffer slot.
    /// Returns the slot index written to.
    pub fn push_frame(&mut self, stream: &Arc<CudaStream>, data: &[u8]) -> Result<usize> {
        let idx = self.write_idx % NUM_SLOTS;
        let copy_len = data.len().min(self.slot_size);
        stream.memcpy_htod(&data[..copy_len], &mut self.slots[idx])?;
        self.write_idx = self.write_idx.wrapping_add(1);
        Ok(idx)
    }

    /// Get a reference to a ring buffer slot for kernel input.
    pub fn slot(&self, idx: usize) -> &CudaSlice<u8> {
        &self.slots[idx % NUM_SLOTS]
    }
}

/// Double-buffered RGBA output. GPU writes to back, CPU reads from front.
pub struct OutputBuffer {
    buffers: [CudaSlice<u8>; 2],
    front: usize,
    pub width: u32,
    pub height: u32,
    pub size: usize,
}

impl OutputBuffer {
    pub fn new(stream: &Arc<CudaStream>, max_width: u32, max_height: u32) -> Result<Self> {
        let size = max_width as usize * max_height as usize * 4; // RGBA
        let buf0 = stream.alloc_zeros::<u8>(size)?;
        let buf1 = stream.alloc_zeros::<u8>(size)?;
        Ok(Self {
            buffers: [buf0, buf1],
            front: 0,
            width: max_width,
            height: max_height,
            size,
        })
    }

    /// Get the back buffer for GPU to write into.
    pub fn back_mut(&mut self) -> &mut CudaSlice<u8> {
        let back = 1 - self.front;
        &mut self.buffers[back]
    }

    /// Swap front and back after GPU write is complete.
    pub fn swap(&mut self) {
        self.front = 1 - self.front;
    }

    /// Read the front buffer (last completed frame) to a CPU slice.
    pub fn read_front(&self, stream: &Arc<CudaStream>, dst: &mut [u8]) -> Result<()> {
        stream.memcpy_dtoh(&self.buffers[self.front], dst)?;
        Ok(())
    }

    /// Update the output dimensions (for when resolution changes).
    pub fn set_dimensions(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }
}
```

**Step 2: Write tests**

Add to bottom of `polaris-cuda/src/buffers.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    #[test]
    fn test_ring_buffer_creation() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let ring = GpuRingBuffer::new(&stream, 2448, 2048, 1).unwrap();
        assert!(ring.pitch >= 2448);
        assert!(ring.pitch as usize % ALIGNMENT == 0);
    }

    #[test]
    fn test_ring_buffer_push_and_wrap() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut ring = GpuRingBuffer::new(&stream, 4, 4, 1).unwrap();
        let data = vec![42u8; 16];
        // Push 5 frames (wraps around the 4-slot buffer)
        for i in 0..5 {
            let idx = ring.push_frame(&stream, &data).unwrap();
            assert_eq!(idx, i % NUM_SLOTS);
        }
    }

    #[test]
    fn test_output_buffer_roundtrip() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut out = OutputBuffer::new(&stream, 4, 4).unwrap();
        // Write to back buffer, swap, read from front
        let data = vec![128u8; 64]; // 4x4x4 RGBA
        stream.memcpy_htod(&data, out.back_mut()).unwrap();
        out.swap();
        let mut result = vec![0u8; 64];
        out.read_front(&stream, &mut result).unwrap();
        assert_eq!(result, data);
    }
}
```

**Step 3: Run tests**

Run: `cargo test -p polaris-cuda -- --nocapture`
Expected: All 4 tests pass (1 from kernels + 3 from buffers)

**Step 4: Commit**

```bash
git add polaris-cuda/src/buffers.rs
git commit -m "feat(cuda): add GPU ring buffer and double-buffered output"
```

---

### Task 4: Implement CudaProcessor (kernel dispatch)

**Files:**
- Modify: `polaris-cuda/src/processor.rs`
- Modify: `polaris-cuda/src/lib.rs`

**Step 1: Implement CudaProcessor**

Write `polaris-cuda/src/processor.rs`:
```rust
use std::sync::Arc;
use cudarc::driver::{CudaContext, CudaStream, LaunchConfig};
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;
use crate::buffers::{GpuRingBuffer, OutputBuffer};
use crate::kernels::CompiledKernels;
use crate::Result;

/// Maximum supported sensor dimensions.
const MAX_WIDTH: u32 = 2448;
const MAX_HEIGHT: u32 = 2048;
/// CUDA thread block dimensions (16x16 = 256 threads).
const BLOCK_DIM: u32 = 16;

/// View mode for kernel dispatch. Mirrors polaris-ui ViewMode::to_u8.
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
            _ => Self::QuadView,
        }
    }
}

pub struct ProcessResult {
    pub width: u32,
    pub height: u32,
}

/// Owns CUDA context, kernels, and buffers. Processes frames on the GPU.
pub struct CudaProcessor {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CompiledKernels,
    ring: GpuRingBuffer,
    output: OutputBuffer,
}

impl CudaProcessor {
    /// Initialize CUDA, compile kernels, allocate buffers.
    pub fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        log::info!("CUDA device: {}", ctx.name().unwrap_or_default());

        let kernels = CompiledKernels::compile(&ctx)?;
        let stream = ctx.default_stream();

        // Allocate for max dimensions. Max bpp=2 for 12/16-bit formats.
        let ring = GpuRingBuffer::new(&stream, MAX_WIDTH, MAX_HEIGHT, 2)?;
        // Output buffer at max possible size: full-res for quad view = input dims
        let output = OutputBuffer::new(&stream, MAX_WIDTH, MAX_HEIGHT)?;

        Ok(Self { ctx, stream, kernels, ring, output })
    }

    /// Submit a raw frame and process it with the given view mode.
    /// Returns the output RGBA dimensions.
    pub fn process_frame(
        &mut self,
        frame: &Frame,
        view_mode: GpuViewMode,
    ) -> Result<ProcessResult> {
        // Upload raw frame to GPU ring buffer
        let slot_idx = self.ring.push_frame(&self.stream, &frame.data)?;
        let input = self.ring.slot(slot_idx);

        let w = frame.width as i32;
        let h = frame.height as i32;
        let max_val = frame.pixel_format.max_value() as f32;

        let is_polarized = frame.pixel_format.is_polarized();
        let bpp = frame.pixel_format.bytes_per_pixel();

        if is_polarized && view_mode == GpuViewMode::QuadView {
            // QuadView: output is same size as input
            let out_w = w;
            let out_h = h;
            self.output.set_dimensions(out_w as u32, out_h as u32);

            let cfg = LaunchConfig {
                grid_dim: (
                    (out_w as u32 + BLOCK_DIM - 1) / BLOCK_DIM,
                    (out_h as u32 + BLOCK_DIM - 1) / BLOCK_DIM,
                    1,
                ),
                block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                shared_mem_bytes: 0,
            };

            let output_buf = self.output.back_mut();
            let mut builder = self.stream.launch_builder(&self.kernels.quad_view_to_rgba_u8);
            builder.arg(input);
            builder.arg(output_buf);
            builder.arg(&w);
            builder.arg(&h);
            builder.arg(&out_w);
            builder.arg(&out_h);
            builder.arg(&max_val);
            unsafe { builder.launch(cfg) }?;

        } else if is_polarized {
            // Polarization modes: output is half-res
            let out_w = w / 2;
            let out_h = h / 2;
            self.output.set_dimensions(out_w as u32, out_h as u32);
            let view_mode_i32 = view_mode as i32;

            let cfg = LaunchConfig {
                grid_dim: (
                    (out_w as u32 + BLOCK_DIM - 1) / BLOCK_DIM,
                    (out_h as u32 + BLOCK_DIM - 1) / BLOCK_DIM,
                    1,
                ),
                block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                shared_mem_bytes: 0,
            };

            let output_buf = self.output.back_mut();

            if bpp == 1 {
                let mut builder = self.stream.launch_builder(&self.kernels.polarization_to_rgba_u8);
                builder.arg(input);
                builder.arg(output_buf);
                builder.arg(&w);
                builder.arg(&h);
                builder.arg(&out_w);
                builder.arg(&out_h);
                builder.arg(&view_mode_i32);
                builder.arg(&max_val);
                unsafe { builder.launch(cfg) }?;
            } else {
                let mut builder = self.stream.launch_builder(&self.kernels.polarization_to_rgba_u16);
                builder.arg(input);
                builder.arg(output_buf);
                builder.arg(&w);
                builder.arg(&h);
                builder.arg(&out_w);
                builder.arg(&out_h);
                builder.arg(&view_mode_i32);
                builder.arg(&max_val);
                unsafe { builder.launch(cfg) }?;
            }
        } else {
            // Non-polarized: mono passthrough at full res
            self.output.set_dimensions(frame.width, frame.height);

            let cfg = LaunchConfig {
                grid_dim: (
                    (frame.width + BLOCK_DIM - 1) / BLOCK_DIM,
                    (frame.height + BLOCK_DIM - 1) / BLOCK_DIM,
                    1,
                ),
                block_dim: (BLOCK_DIM, BLOCK_DIM, 1),
                shared_mem_bytes: 0,
            };

            let output_buf = self.output.back_mut();

            if bpp == 1 {
                let mut builder = self.stream.launch_builder(&self.kernels.mono_to_rgba_u8);
                builder.arg(input);
                builder.arg(output_buf);
                builder.arg(&w);
                builder.arg(&h);
                unsafe { builder.launch(cfg) }?;
            } else {
                let mut builder = self.stream.launch_builder(&self.kernels.mono_to_rgba_u16);
                builder.arg(input);
                builder.arg(output_buf);
                builder.arg(&w);
                builder.arg(&h);
                builder.arg(&max_val);
                unsafe { builder.launch(cfg) }?;
            }
        }

        // Sync and swap
        self.stream.synchronize()?;
        self.output.swap();

        Ok(ProcessResult {
            width: self.output.width,
            height: self.output.height,
        })
    }

    /// Read the latest processed RGBA frame into `dst`.
    pub fn read_output(&self, dst: &mut [u8]) -> Result<()> {
        self.output.read_front(&self.stream, dst)
    }

    /// Current output dimensions (changes with view mode / resolution).
    pub fn output_dimensions(&self) -> (u32, u32) {
        (self.output.width, self.output.height)
    }
}
```

**Step 2: Update lib.rs re-exports**

Add to `polaris-cuda/src/lib.rs`:
```rust
pub use processor::{CudaProcessor, GpuViewMode, ProcessResult};
```

**Step 3: Write integration test with synthetic data**

Create `polaris-cuda/tests/processor_test.rs`:
```rust
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;
use polaris_cuda::{CudaProcessor, GpuViewMode};

/// Build a 4x4 PolarizedMono8 frame with known superpixel values.
fn make_test_frame() -> Frame {
    // 4x4 -> 2x2 output
    // Each superpixel: 90°=100, 45°=150, 135°=50, 0°=200
    #[rustfmt::skip]
    let data = vec![
        100, 150, 100, 150,
         50, 200,  50, 200,
        100, 150, 100, 150,
         50, 200,  50, 200,
    ];
    Frame::new(data, 4, 4, PixelFormat::PolarizedMono8, 0, 0)
}

#[test]
fn test_cuda_polarization_intensity() {
    let mut proc = CudaProcessor::new().expect("CUDA init failed");
    let frame = make_test_frame();
    let result = proc.process_frame(&frame, GpuViewMode::Intensity).unwrap();
    assert_eq!(result.width, 2);
    assert_eq!(result.height, 2);

    let mut rgba = vec![0u8; 2 * 2 * 4];
    proc.read_output(&mut rgba).unwrap();

    // S0 = (200 + 150 + 100 + 50) / 2 / 255 = 250/255 ~= 0.98
    // Output should be ~250 as grayscale
    // Allow +/-5 for float rounding
    for y in 0..2 {
        for x in 0..2 {
            let idx = (y * 2 + x) * 4;
            let r = rgba[idx];
            assert!(r > 240 && r <= 255,
                "Intensity pixel ({x},{y}) R={r}, expected ~250");
            assert_eq!(rgba[idx + 3], 255, "Alpha should be 255");
        }
    }
}

#[test]
fn test_cuda_dolp() {
    let mut proc = CudaProcessor::new().expect("CUDA init failed");
    let frame = make_test_frame();
    let result = proc.process_frame(&frame, GpuViewMode::DoLP).unwrap();
    assert_eq!(result.width, 2);
    assert_eq!(result.height, 2);

    let mut rgba = vec![0u8; 2 * 2 * 4];
    proc.read_output(&mut rgba).unwrap();

    // With I_0=200/255, I_90=100/255: S1 = 100/255 ~= 0.392
    // With I_45=150/255, I_135=50/255: S2 = 100/255 ~= 0.392
    // S0 = 500/2/255 ~= 0.98
    // DoLP = sqrt(0.392^2 + 0.392^2) / 0.98 ~= 0.566
    // Pixel value ~= 144
    for y in 0..2 {
        for x in 0..2 {
            let idx = (y * 2 + x) * 4;
            let v = rgba[idx];
            assert!(v > 120 && v < 170,
                "DoLP pixel ({x},{y}) val={v}, expected ~144");
        }
    }
}

#[test]
fn test_cuda_mono8_passthrough() {
    let mut proc = CudaProcessor::new().expect("CUDA init failed");
    let data = vec![128u8; 16]; // 4x4 mono8
    let frame = Frame::new(data, 4, 4, PixelFormat::Mono8, 0, 0);
    let result = proc.process_frame(&frame, GpuViewMode::Raw).unwrap();
    assert_eq!(result.width, 4);
    assert_eq!(result.height, 4);

    let mut rgba = vec![0u8; 4 * 4 * 4];
    proc.read_output(&mut rgba).unwrap();
    for i in 0..16 {
        let idx = i * 4;
        assert_eq!(rgba[idx], 128);
        assert_eq!(rgba[idx + 1], 128);
        assert_eq!(rgba[idx + 2], 128);
        assert_eq!(rgba[idx + 3], 255);
    }
}
```

**Step 4: Run tests**

Run: `cargo test -p polaris-cuda -- --nocapture`
Expected: All tests pass

**Step 5: Commit**

```bash
git add polaris-cuda/
git commit -m "feat(cuda): implement CudaProcessor with kernel dispatch for all view modes"
```

---

### Task 5: Integrate CUDA into the UI pipeline

**Files:**
- Modify: `polaris-ui/Cargo.toml`
- Modify: `polaris-ui/src/pipeline.rs`

**Step 1: Add polaris-cuda dependency**

Edit `polaris-ui/Cargo.toml`:
```toml
[features]
default = ["aravis-backend", "cuda"]
aravis-backend = ["polaris-core/aravis-backend"]
cuda = ["dep:polaris-cuda"]

[dependencies]
polaris-cuda = { path = "../polaris-cuda", optional = true }
```

**Step 2: Modify pipeline.rs to use CUDA when available**

The processing thread (`processing_thread` at line 237) needs to use `CudaProcessor` instead of CPU rendering when CUDA is available. The key change is inside the `processing_thread` function.

Replace the `processing_thread` function and add CUDA-aware code. The CPU fallback path remains for `--no-default-features` builds.

In `polaris-ui/src/pipeline.rs`, add a conditional import at the top:
```rust
#[cfg(feature = "cuda")]
use polaris_cuda::{CudaProcessor, GpuViewMode};
```

Replace the `processing_thread` function body (lines 237-295) with a version that tries CUDA first:

```rust
fn processing_thread(
    raw_rx: Receiver<Frame>,
    processed_tx: mpsc::Sender<ProcessedFrame>,
    view_mode: Arc<AtomicU8>,
    capture_flag: Arc<AtomicBool>,
    recording_flag: Arc<AtomicBool>,
    recording_tx: Sender<RecordingMessage>,
) {
    // Try to initialize CUDA
    #[cfg(feature = "cuda")]
    let mut cuda_proc = match CudaProcessor::new() {
        Ok(p) => {
            log::info!("CUDA processing enabled");
            Some(p)
        }
        Err(e) => {
            log::warn!("CUDA init failed, falling back to CPU: {e}");
            None
        }
    };

    // CPU fallback buffers
    let mut channels = PolarizationChannels::empty();
    let mut stokes = StokesResult::empty();
    let mut rgb_buf = Vec::new();
    let mut color32_buf: Vec<egui::Color32> = Vec::new();
    #[cfg(feature = "cuda")]
    let mut rgba_buf: Vec<u8> = Vec::new();

    loop {
        let frame = match drain_to_latest(&raw_rx) {
            Some(f) => f,
            None => break,
        };

        if recording_flag.load(Ordering::Relaxed) {
            let _ = recording_tx.send(RecordingMessage::Frame(frame.clone()));
        }

        let do_capture = capture_flag
            .compare_exchange(true, false, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();

        let mode_u8 = view_mode.load(Ordering::Relaxed);
        let mode = ViewMode::from_u8(mode_u8);

        // Try CUDA path
        #[cfg(feature = "cuda")]
        if let Some(ref mut cuda) = cuda_proc {
            let gpu_mode = GpuViewMode::from_u8(mode_u8);
            match cuda.process_frame(&frame, gpu_mode) {
                Ok(result) => {
                    let npix = (result.width * result.height) as usize;
                    rgba_buf.resize(npix * 4, 0);
                    if cuda.read_output(&mut rgba_buf).is_ok() {
                        // Convert RGBA u8 -> Color32
                        color32_buf.clear();
                        color32_buf.reserve(npix);
                        for chunk in rgba_buf.chunks_exact(4) {
                            color32_buf.push(egui::Color32::from_rgba_premultiplied(
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ));
                        }

                        let processed = ProcessedFrame {
                            pixels: std::mem::take(&mut color32_buf),
                            width: result.width,
                            height: result.height,
                            source_width: frame.width,
                            source_height: frame.height,
                            pixel_format: frame.pixel_format,
                            frame_id: frame.frame_id,
                            captured_frame: if do_capture { Some(frame) } else { None },
                        };

                        if processed_tx.send(processed).is_err() {
                            break;
                        }
                        continue; // Skip CPU path
                    }
                }
                Err(e) => {
                    log::warn!("CUDA process failed, falling back to CPU: {e}");
                    cuda_proc = None;
                }
            }
        }

        // CPU fallback path (original code)
        let (w, h) = match render_frame_into(&frame, mode, &mut channels, &mut stokes, &mut rgb_buf) {
            Some(dims) => dims,
            None => continue,
        };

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
            break;
        }
    }

    let _ = recording_tx.send(RecordingMessage::Stop);
}
```

**Step 3: Verify it compiles**

Run: `cargo check -p polaris-ui`
Expected: Compiles successfully

Run: `cargo check -p polaris-ui --no-default-features --features aravis-backend`
Expected: Compiles without CUDA (CPU fallback only)

**Step 4: Test with real camera**

Run: `cargo run -p polaris-ui --release`
Expected: Connect to camera at 192.168.4.162, stream frames, see "CUDA processing enabled" in logs. Verify all 9 view modes display correctly.

**Step 5: Commit**

```bash
git add polaris-ui/Cargo.toml polaris-ui/src/pipeline.rs
git commit -m "feat: integrate CUDA pipeline into UI with CPU fallback"
```

---

### Task 6: Add touch gesture state machine

**Files:**
- Create: `polaris-ui/src/gestures.rs`
- Modify: `polaris-ui/src/main.rs:1` (add `mod gestures;`)

**Step 1: Implement gesture recognition**

Create `polaris-ui/src/gestures.rs`:
```rust
use eframe::egui::{self, Pos2, Vec2};
use std::time::Instant;

/// Minimum drag distance to recognize a swipe (pixels).
const SWIPE_THRESHOLD: f32 = 40.0;
/// Maximum duration for a tap (seconds).
const TAP_MAX_DURATION: f32 = 0.3;
/// Maximum movement for a tap (pixels).
const TAP_MAX_MOVEMENT: f32 = 10.0;
/// Duration to recognize a long press (seconds).
const LONG_PRESS_DURATION: f32 = 0.5;
/// Minimum distance change to recognize a pinch (pixels).
const PINCH_THRESHOLD: f32 = 10.0;
/// Bottom edge zone for drawer pull-up (pixels).
const DRAWER_ZONE: f32 = 40.0;
/// Vertical drag to open/close drawer (pixels).
const DRAWER_THRESHOLD: f32 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GesturePhase {
    Idle,
    Tracking,
    Swiping,
    Panning,
    Pinching,
    LongPressing,
    ControlsDrag,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GestureEvent {
    None,
    Tap,
    SwipeLeft,
    SwipeRight,
    LongPress,
    PinchUpdate { scale_delta: f32 },
    PanUpdate { delta: Vec2 },
    DrawerOpen,
    DrawerClose,
}

pub struct GestureState {
    phase: GesturePhase,
    touch_start: Option<Pos2>,
    touch_start_time: Option<Instant>,
    last_pos: Option<Pos2>,
    pinch_start_distance: Option<f32>,

    pub zoom_level: f32,
    pub pan_offset: Vec2,
    pub show_controls: bool,
    pub show_hud: bool,
}

impl GestureState {
    pub fn new() -> Self {
        Self {
            phase: GesturePhase::Idle,
            touch_start: None,
            touch_start_time: None,
            last_pos: None,
            pinch_start_distance: None,
            zoom_level: 1.0,
            pan_offset: Vec2::ZERO,
            show_controls: false,
            show_hud: true,
        }
    }

    /// Process input events and return a gesture event (if any).
    /// Call this each frame from the viewport area.
    pub fn update(&mut self, ui: &egui::Ui, viewport_rect: egui::Rect) -> GestureEvent {
        let mut event = GestureEvent::None;

        // Check for multi-touch (pinch)
        let touches: Vec<_> = ui.input(|i| {
            i.multi_touch().map(|mt| (mt.num_touches, mt.zoom_delta, mt.translation_delta))
        });

        if let Some((num_touches, zoom_delta, translation_delta)) = touches {
            if num_touches >= 2 {
                self.phase = GesturePhase::Pinching;
                let scale_delta = zoom_delta - 1.0;
                if scale_delta.abs() > 0.001 {
                    self.zoom_level = (self.zoom_level * zoom_delta).clamp(1.0, 8.0);
                    event = GestureEvent::PinchUpdate { scale_delta };
                }
                if self.zoom_level > 1.0 {
                    self.pan_offset += translation_delta;
                }
                return event;
            }
        }

        // Single-touch / pointer tracking
        let response = ui.interact(viewport_rect, ui.id().with("gestures"), egui::Sense::click_and_drag());

        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                self.touch_start = Some(pos);
                self.touch_start_time = Some(Instant::now());
                self.last_pos = Some(pos);

                // Check if starting from drawer zone
                if pos.y > viewport_rect.max.y - DRAWER_ZONE && !self.show_controls {
                    self.phase = GesturePhase::ControlsDrag;
                } else if self.show_controls && pos.y > viewport_rect.max.y * 0.5 {
                    self.phase = GesturePhase::ControlsDrag;
                } else {
                    self.phase = GesturePhase::Tracking;
                }
            }
        }

        if response.dragged() {
            if let (Some(start), Some(current)) = (self.touch_start, response.interact_pointer_pos()) {
                let delta = current - start;
                let frame_delta = current - self.last_pos.unwrap_or(current);
                self.last_pos = Some(current);

                match self.phase {
                    GesturePhase::Tracking => {
                        let dx = delta.x.abs();
                        let dy = delta.y.abs();

                        if dx > SWIPE_THRESHOLD && dx > 2.0 * dy {
                            self.phase = GesturePhase::Swiping;
                        } else if self.zoom_level > 1.0 && (dx > 5.0 || dy > 5.0) {
                            self.phase = GesturePhase::Panning;
                        }
                    }
                    GesturePhase::Panning => {
                        self.pan_offset += frame_delta;
                        event = GestureEvent::PanUpdate { delta: frame_delta };
                    }
                    GesturePhase::ControlsDrag => {
                        // Track vertical movement for drawer
                    }
                    _ => {}
                }
            }
        }

        if response.drag_stopped() || response.clicked() {
            if let Some(start) = self.touch_start {
                let end = response.interact_pointer_pos().unwrap_or(start);
                let delta = end - start;
                let duration = self.touch_start_time
                    .map(|t| t.elapsed().as_secs_f32())
                    .unwrap_or(0.0);

                match self.phase {
                    GesturePhase::Tracking => {
                        // Classify as tap or long press
                        if duration < TAP_MAX_DURATION && delta.length() < TAP_MAX_MOVEMENT {
                            event = GestureEvent::Tap;
                            self.show_hud = !self.show_hud;
                        } else if duration >= LONG_PRESS_DURATION && delta.length() < TAP_MAX_MOVEMENT {
                            event = GestureEvent::LongPress;
                        }
                    }
                    GesturePhase::Swiping => {
                        if delta.x < -SWIPE_THRESHOLD {
                            event = GestureEvent::SwipeLeft;
                        } else if delta.x > SWIPE_THRESHOLD {
                            event = GestureEvent::SwipeRight;
                        }
                    }
                    GesturePhase::ControlsDrag => {
                        if delta.y < -DRAWER_THRESHOLD {
                            self.show_controls = true;
                            event = GestureEvent::DrawerOpen;
                        } else if delta.y > DRAWER_THRESHOLD {
                            self.show_controls = false;
                            event = GestureEvent::DrawerClose;
                        }
                    }
                    _ => {}
                }
            }

            // Reset tracking state
            self.phase = GesturePhase::Idle;
            self.touch_start = None;
            self.touch_start_time = None;
            self.last_pos = None;
        }

        // Clamp pan to image bounds when zoomed
        if self.zoom_level <= 1.0 {
            self.pan_offset = Vec2::ZERO;
        }

        event
    }

    /// Reset zoom to 1:1 fit.
    pub fn reset_zoom(&mut self) {
        self.zoom_level = 1.0;
        self.pan_offset = Vec2::ZERO;
    }
}
```

**Step 2: Register module**

Add `mod gestures;` to `polaris-ui/src/main.rs` after line 3.

**Step 3: Verify it compiles**

Run: `cargo check -p polaris-ui`

**Step 4: Commit**

```bash
git add polaris-ui/src/gestures.rs polaris-ui/src/main.rs
git commit -m "feat(ui): add touch gesture state machine (swipe, pinch, pan, tap, drawer)"
```

---

### Task 7: Redesign UI for touch with Hasselblad-style layout

**Files:**
- Modify: `polaris-ui/src/app.rs`
- Modify: `polaris-ui/src/viewport.rs`

This task rewires `PolarisApp` to use the gesture system and replaces the sidebar with a pull-up controls drawer. The viewport gains zoom/pan support.

**Step 1: Add gesture state and touch layout to PolarisApp**

In `polaris-ui/src/app.rs`, add to the `PolarisApp` struct:
```rust
use crate::gestures::{GestureEvent, GestureState};

// Add field to PolarisApp struct:
gestures: GestureState,
```

Initialize in `PolarisApp::new`:
```rust
gestures: GestureState::new(),
```

**Step 2: Modify the update() method**

Replace the `eframe::App::update` implementation to:
- Use `gestures.show_hud` to control HUD visibility (tap toggles)
- Use `gestures.show_controls` for the bottom drawer instead of sidebar
- Handle swipe left/right to change view modes
- Handle long press for capture
- Pass gesture state to viewport for zoom/pan

Key changes to `update()`:

After the keyboard shortcuts block (~line 137), add gesture-driven view mode switching:

```rust
// Handle gesture events from last frame
// (gesture events are processed in the viewport area below)
```

Replace the sidebar section (lines 364-379) with a conditional bottom drawer:

```rust
if self.gestures.show_controls {
    egui::TopBottomPanel::bottom("controls_drawer")
        .frame(
            egui::Frame::new()
                .fill(egui::Color32::from_gray(14))
                .inner_margin(egui::Margin::symmetric(16, 8)),
        )
        .resizable(false)
        .show(ctx, |ui| {
            self.connection.ui(ui, &mut self.pipeline);
            self.controls.ui(ui, &mut self.pipeline);
        });
}
```

In the central panel viewport section, integrate gesture handling:

```rust
egui::CentralPanel::default()
    .frame(
        egui::Frame::new()
            .fill(egui::Color32::BLACK)
            .inner_margin(egui::Margin::ZERO),
    )
    .show(ctx, |ui| {
        let viewport_rect = ui.available_rect_before_wrap();
        let gesture_event = self.gestures.update(ui, viewport_rect);

        match gesture_event {
            GestureEvent::SwipeLeft => {
                let idx = self.viewport.view_mode.to_u8();
                if idx < 8 {
                    self.viewport.view_mode = ViewMode::from_u8(idx + 1);
                }
            }
            GestureEvent::SwipeRight => {
                let idx = self.viewport.view_mode.to_u8();
                if idx > 0 {
                    self.viewport.view_mode = ViewMode::from_u8(idx - 1);
                }
            }
            GestureEvent::LongPress => {
                if let Some(p) = &self.pipeline {
                    p.request_capture();
                    self.capture_flash = Some(Instant::now());
                }
            }
            _ => {}
        }

        self.viewport.ui_with_zoom(ui, self.gestures.zoom_level, self.gestures.pan_offset);

        // View mode page dots
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
            ui.horizontal(|ui| {
                for mode in ViewMode::ALL {
                    let is_current = *mode == self.viewport.view_mode;
                    let size = if is_current { 8.0 } else { 5.0 };
                    let color = if is_current {
                        egui::Color32::WHITE
                    } else {
                        egui::Color32::from_gray(100)
                    };
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(size + 4.0, size + 4.0),
                        egui::Sense::hover(),
                    );
                    ui.painter().circle_filled(rect.center(), size / 2.0, color);
                }
            });
        });
    });
```

**Step 3: Add `ui_with_zoom` to Viewport**

In `polaris-ui/src/viewport.rs`, add method to `Viewport`:
```rust
/// Render the viewport with zoom and pan applied.
pub fn ui_with_zoom(&self, ui: &mut egui::Ui, zoom: f32, pan: egui::Vec2) {
    if let Some(tex) = &self.texture {
        let available = ui.available_size();
        let tex_size = tex.size_vec2();
        let base_scale = (available.x / tex_size.x).min(available.y / tex_size.y);
        let scale = base_scale * zoom;
        let display_size = tex_size * scale;

        // Center + pan offset
        let center = ui.min_rect().min + available * 0.5;
        let top_left = center - display_size * 0.5 + pan;
        let rect = egui::Rect::from_min_size(top_left, display_size);

        // Clip to viewport
        let clip = ui.clip_rect();
        ui.set_clip_rect(clip.intersect(ui.min_rect()));

        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
        });

        ui.set_clip_rect(clip);
    } else {
        self.ui(ui);
    }
}
```

**Step 4: Verify it compiles and test**

Run: `cargo check -p polaris-ui`
Run: `cargo run -p polaris-ui --release`

Test on touchscreen:
- Tap viewport: HUD toggles
- Swipe left/right: view mode changes
- Pinch: zoom in/out
- Drag when zoomed: pan
- Swipe up from bottom: controls drawer opens
- Swipe down on drawer: controls close
- Long press: capture

**Step 5: Commit**

```bash
git add polaris-ui/src/app.rs polaris-ui/src/viewport.rs
git commit -m "feat(ui): Hasselblad-style touch UI with swipe modes, pinch zoom, drawer controls"
```

---

### Task 8: Integration test with real camera

**Files:**
- Create: `polaris-cuda/tests/camera_cuda_test.rs`

**Step 1: Write integration test**

```rust
//! Integration test: CUDA pipeline with real camera at 192.168.4.162
//! Run with: cargo test -p polaris-cuda --test camera_cuda_test -- --ignored --nocapture

use polaris_core::backend::aravis::AravisBackend;
use polaris_core::backend::CameraBackend;
use polaris_cuda::{CudaProcessor, GpuViewMode};
use std::time::Instant;

#[test]
#[ignore] // Requires real camera
fn test_cuda_pipeline_with_camera() {
    let mut backend = AravisBackend::new();
    let cameras = backend.enumerate().expect("Failed to enumerate cameras");
    assert!(!cameras.is_empty(), "No cameras found");

    backend.connect("192.168.4.162").expect("Failed to connect");
    let params = backend.get_params().expect("Failed to get params");
    println!("Camera: {}x{} {:?}", params.width, params.height, params.pixel_format);

    let mut cuda = CudaProcessor::new().expect("CUDA init failed");
    let rx = backend.start_streaming().expect("Failed to start streaming");

    let mut frame_count = 0u64;
    let mut total_gpu_ms = 0.0f64;
    let start = Instant::now();

    // Process 100 frames through CUDA pipeline
    while frame_count < 100 {
        let frame = match rx.recv_timeout(std::time::Duration::from_secs(2)) {
            Ok(f) => f,
            Err(_) => panic!("Timeout waiting for frame {}", frame_count),
        };

        let gpu_start = Instant::now();
        let result = cuda.process_frame(&frame, GpuViewMode::AoLP)
            .expect("CUDA process failed");
        let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;
        total_gpu_ms += gpu_ms;

        let mut rgba = vec![0u8; (result.width * result.height * 4) as usize];
        cuda.read_output(&mut rgba).expect("Read output failed");

        frame_count += 1;
        if frame_count % 10 == 0 {
            println!("Frame {}: {}x{} GPU={:.2}ms",
                frame_count, result.width, result.height, gpu_ms);
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let avg_gpu = total_gpu_ms / frame_count as f64;
    let fps = frame_count as f64 / elapsed;

    println!("\n--- Results ---");
    println!("Frames: {frame_count}");
    println!("Total time: {elapsed:.2}s");
    println!("Average FPS: {fps:.1}");
    println!("Average GPU time: {avg_gpu:.2}ms");

    backend.stop_streaming().expect("Failed to stop");
    backend.disconnect().expect("Failed to disconnect");

    assert!(fps >= 20.0, "FPS too low: {fps:.1}");
    assert!(avg_gpu < 10.0, "GPU time too high: {avg_gpu:.2}ms");
}
```

**Step 2: Run integration test**

Run: `cargo test -p polaris-cuda --test camera_cuda_test -- --ignored --nocapture`
Expected: 100 frames processed, FPS >= 20, GPU time < 10ms per frame

**Step 3: Commit**

```bash
git add polaris-cuda/tests/camera_cuda_test.rs
git commit -m "test: add CUDA pipeline integration test with real camera"
```

---

### Task 9: Performance profiling and final verification

**Step 1: Run full app with camera and verify all view modes**

Run: `cargo run -p polaris-ui --release 2>&1 | tee /tmp/polaris_cuda.log`

Verify in logs:
- "CUDA processing enabled"
- No CUDA errors

Verify on display:
- All 9 view modes render correctly via touch swipe
- Pinch zoom works
- Controls drawer works
- Capture via long-press works
- Recording via R key works

**Step 2: Check GPU utilization**

Run in separate terminal: `tegrastats --interval 1000`
Expected: GPU usage < 10% while streaming at 30fps (confirms massive headroom)

**Step 3: Compare CPU vs CUDA output quality**

Run CPU-only build:
```bash
cargo run -p polaris-ui --release --no-default-features --features aravis-backend
```
Visually compare AoLP colormap output between CPU and CUDA builds. Colors should match.

**Step 4: Final commit with any fixes**

```bash
git add -A
git commit -m "fix: address integration testing feedback"
```
