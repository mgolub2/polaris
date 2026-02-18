# CUDA-Accelerated Pipeline & Touch UI Design

**Date:** 2026-02-17
**Target:** Jetson Orin Nano 8GB, CUDA 12.6, 7" 800x480 touchscreen
**Camera:** Lucid Vision Phoenix 5.0 MP (IMX250MZR) at 192.168.4.162

## Problem

The current Polaris pipeline processes 5MP polarization frames on a single CPU core. On the Orin Nano's Cortex-A78AE, the atan2/sqrt-heavy Stokes computation consumes ~25ms of the 33ms frame budget at 30fps, leaving no headroom. The UI uses desktop-sized mouse controls on a 7" touchscreen.

## Architecture

Modeled after fastvideo/gpu-camera-sample's proven 4-thread pattern, replacing their proprietary SDK with custom NVRTC-compiled CUDA kernels.

### Thread Model

```
Thread 1: Aravis Acquisition
  aravis stream_pop_buffer → memcpy into GPU ring buffer slot
  → wake Thread 2 via Condvar

Thread 2: CUDA Processing
  blocks on Condvar
  launch fused polarization kernel (view_mode dispatched)
  output RGBA → pinned buffer
  → send ProcessedFrame to UI via mpsc

Thread 3: egui UI + Touch
  try_recv ProcessedFrame
  upload texture, render viewport
  gesture state machine (swipe, pinch, drag)

Thread 4: Recording (existing, unchanged)
  receives raw frames for .polraw recording
```

### Memory Layout

All buffers use 64-byte pitch alignment for coalesced GPU memory access.

```
GPU Ring Buffer (4 slots, cudaMalloc):
  slot[0..3]: width_aligned * height * bpp bytes each
  Write pointer advances on each aravis frame
  Read pointer follows, skipping if behind

Pinned Output Buffer (cudaMallocHost):
  output_w * output_h * 4 bytes (RGBA8)
  GPU writes via kernel, CPU reads directly (Jetson shared memory)
  Double-buffered: GPU writes to back, UI reads from front, swap on completion
```

`cudaMallocHost` is used for the output buffer because RidgeRun benchmarks show it outperforms `cudaMallocManaged` and `cudaHostAlloc(Mapped)` for CPU readback on Orin. The GPU ring buffer uses standard `cudaMalloc` since only the GPU reads from it after the initial HtoD copy.

### CUDA Kernel Design

One CUDA C source file embedded as a Rust string literal, compiled at startup via NVRTC and cached as PTX. Contains multiple `__global__` entry points:

**`polarization_to_rgba`** — The core fused kernel for PolarizedMono8/12/16:
- Grid: one thread per output pixel (half-res: 1224x1024 for full sensor)
- Each thread reads a 2x2 superpixel from the raw buffer
- Extracts I_0, I_45, I_90, I_135 per IMX250MZR layout
- Computes S0, S1, S2 (always needed for any polarization view)
- Branches on `view_mode` parameter to select output:
  - Raw: average superpixel, grayscale
  - Intensity: S0 auto-scaled
  - Pol0/45/90/135: single channel auto-scaled
  - AoLP: `atan2f(S2,S1)*0.5f` mapped to HSV colorwheel (hue=angle, sat=DoLP, val=1.0)
  - DoLP: `sqrtf(S1*S1+S2*S2)/S0` as grayscale
  - QuadView: writes into quadrant of 2x output buffer
- Writes RGBA8 to pinned output buffer

**`mono_to_rgba`** — Simple passthrough for Mono8/12/16 formats:
- One thread per pixel, normalize to 0-255, write grayscale RGBA

**`bayer_to_rgba`** — Nearest-neighbor demosaic for BayerRG8/12/16:
- One thread per output pixel, sample 2x2 Bayer neighborhood

All kernels use `__restrict__` pointers and read input via `__ldg()` (texture cache path) for bandwidth efficiency.

### HSV Colormap (AoLP kernel)

The AoLP→HSV→RGB conversion runs entirely in-kernel:
```
hue = aolp_angle / PI          // [0, 1)
sat = dolp                     // [0, 1]
val = 1.0

// Standard HSV to RGB sector math
h_i = floor(hue * 6)
f = hue * 6 - h_i
p = val * (1 - sat)
q = val * (1 - sat * f)
t = val * (1 - sat * (1 - f))
// switch on h_i for R,G,B assignment
```

### Auto-Scaling

For intensity/channel views, a two-pass approach:
1. Reduction kernel finds min/max across the frame (shared memory reduction, ~0.1ms)
2. Main kernel reads min/max from device memory and scales output

For the first implementation, we can skip the reduction and use a fixed scale (0-255 for 8-bit, 0-4095 for 12-bit) to avoid the extra kernel launch. Auto-scaling can be added later if needed.

## New Crate: polaris-cuda

A new workspace member crate that owns all CUDA interaction:

```
polaris-cuda/
  Cargo.toml          # depends on cudarc
  src/
    lib.rs            # public API: CudaPipeline
    kernels.rs        # CUDA C source as const &str, PTX cache
    buffers.rs        # GpuRingBuffer, PinnedOutputBuffer
    processor.rs      # CudaProcessor: kernel dispatch per ViewMode + PixelFormat
```

### Public API

```rust
pub struct CudaPipeline {
    // Owns CUDA context, compiled kernels, GPU buffers
}

impl CudaPipeline {
    pub fn new(max_width: u32, max_height: u32) -> Result<Self>;
    pub fn submit_frame(&self, frame: &Frame) -> Result<()>;
    // Copies raw frame data into next ring buffer slot via cudaMemcpyHtoD
    pub fn process(&self, view_mode: ViewMode, pixel_format: PixelFormat) -> Result<ProcessedGpuFrame>;
    // Launches appropriate kernel, returns handle to pinned output
    pub fn read_rgba(&self, processed: &ProcessedGpuFrame, dst: &mut [u8]) -> Result<(u32, u32)>;
    // Copies RGBA from pinned buffer to caller's slice (or returns pointer for zero-copy)
}
```

### cudarc Usage

```rust
use cudarc::driver::{CudaDevice, CudaFunction, LaunchConfig};
use cudarc::nvrtc::Ptx;

// At init:
let dev = CudaDevice::new(0)?;
let ptx = cudarc::nvrtc::compile_ptx(KERNEL_SOURCE)?;
dev.load_ptx(ptx, "polaris", &["polarization_to_rgba", "mono_to_rgba", "bayer_to_rgba"])?;

// Per frame:
let func = dev.get_func("polaris", "polarization_to_rgba")?;
let cfg = LaunchConfig {
    grid_dim: (output_w.div_ceil(16), output_h.div_ceil(16), 1),
    block_dim: (16, 16, 1),
    shared_mem_bytes: 0,
};
unsafe { func.launch(cfg, (input_ptr, output_ptr, width, height, pitch, view_mode, scale)) }?;
```

### Ring Buffer

4 slots, matching fastvideo's `FrameBuffer` pattern:
```rust
pub struct GpuRingBuffer {
    slots: [CudaSlice<u8>; 4],
    write_idx: AtomicUsize,
    last_read_idx: AtomicUsize,
    slot_size: usize,
    pitch: u32,  // 64-byte aligned
}
```
Write pointer advances mod 4, skips `last_read_idx` to prevent overwrite during processing. The processing thread sets `last_read_idx` before launching kernels.

### Pinned Output Double Buffer

```rust
pub struct PinnedOutputBuffer {
    buffers: [*mut u8; 2],  // cudaMallocHost'd
    front: AtomicUsize,     // UI reads from front
    size: usize,
}
```
GPU writes to `back = 1 - front`. After kernel completion, swap `front`. UI always reads a complete frame.

## Pipeline Integration

### Changes to polaris-ui/src/pipeline.rs

The existing `FramePipeline` spawns a "polaris-processor" thread. This thread currently calls CPU functions from `polaris-core::convert` and `polaris-polarization`. The change:

```rust
// Before (CPU):
let rgb = render_frame_into(&frame, mode, ...);

// After (GPU):
cuda_pipeline.submit_frame(&frame)?;
let processed = cuda_pipeline.process(mode, frame.pixel_format)?;
cuda_pipeline.read_rgba(&processed, &mut rgba_buf)?;
```

The `ProcessedFrame` sent to the UI thread changes from `Vec<egui::Color32>` to contain RGBA bytes directly (the pinned buffer contents), avoiding the `rgb8_to_color32` conversion step since the CUDA kernel outputs RGBA directly.

### Fallback

If CUDA initialization fails (no GPU, driver mismatch), fall back to the existing CPU pipeline. The `CudaPipeline::new()` returns an error, and `FramePipeline` uses the CPU path. This keeps the mock backend and non-Jetson development working.

## Touch UI Design

### Layout for 7" 800x480

```
Default state (controls hidden):
+-----------------------------------------------+
| POLARIS          30fps  2448x2048  #42    [R] | <- 32px HUD bar, semi-transparent
|                                               |
|                                               |
|            Full-screen Viewport               | <- Touch-interactive area
|            (aspect-ratio preserved)            |
|                                               |
|                                               |
|  [Intensity]                                  | <- View mode label, fades after 2s
|                         . o . . . . . . .     | <- Page dots for view modes
+-----------------------------------------------+

Controls pulled up (swipe up from bottom):
+-----------------------------------------------+
| POLARIS          30fps  2448x2048  #42    [R] |
|                                               |
|            Viewport (compressed)              |
|                                               |
+-----------------------------------------------+
| Exposure =====[====]===============  10.0ms   | <- 48px tall touch slider
| Gain     =[]=========================  0.0dB  | <- 48px tall touch slider
| FPS      ===================[====]==  30.0fps | <- 48px tall touch slider
| [PolarMono8 v]  [2448x2048 v]  [Disconnect]  | <- 48px tall button row
+-----------------------------------------------+
```

### Gesture State Machine

```rust
pub struct GestureState {
    phase: GesturePhase,
    touch_start: Option<Pos2>,
    touch_start_time: Instant,
    pinch_start_distance: Option<f32>,
    zoom_level: f32,       // 1.0 = fit, up to 8.0
    pan_offset: Vec2,      // pixel offset when zoomed
    swipe_velocity: f32,
}

pub enum GesturePhase {
    Idle,
    Tracking,        // Single finger down, waiting to classify
    Swiping,         // Horizontal swipe detected (dx > dy threshold)
    Panning,         // Zoomed in + single finger drag
    Pinching,        // Two fingers detected
    LongPressing,    // Finger held > 500ms without movement
    ControlsDrag,    // Dragging the controls drawer
}
```

### Gesture Recognition

| Gesture | Detection | Action |
|---|---|---|
| Swipe left/right | Single touch, `abs(dx) > 40px && abs(dx) > 2*abs(dy)` | Next/previous ViewMode |
| Pinch in/out | Two touches, distance change > 10px | Zoom in/out (1x-8x) |
| Pan | Single touch while `zoom_level > 1.0`, drag | Pan the zoomed viewport |
| Tap | Single touch, duration < 300ms, movement < 10px | Toggle HUD visibility |
| Long press | Single touch, duration > 500ms, movement < 10px | Trigger single capture |
| Swipe up from bottom 40px | Touch starts in bottom 40px zone, `dy > 60px` upward | Show controls drawer |
| Swipe down on drawer | Touch on drawer, `dy > 60px` downward | Hide controls drawer |

### Touch-Friendly Controls

All interactive elements have minimum 48x48px hit targets (Google Material Design guideline for touch). Sliders use a custom `touch_slider` widget:

- 48px tall track with 32px diameter thumb
- Value label displayed above thumb while dragging
- Logarithmic mapping for exposure (matching current behavior)
- Snap-to-preset points for common values (optional)

ComboBox replaced with full-screen modal picker on touch (list of large 48px-tall rows).

### View Mode Transition Animation

On swipe, the viewport cross-fades between old and new view mode over 150ms. The page indicator dots at the bottom highlight the current mode. Nine modes in order: Raw, Intensity, Pol0, Pol45, Pol90, Pol135, AoLP, DoLP, QuadView.

### Pinch-to-Zoom

When zoomed (`zoom_level > 1.0`):
- The viewport shows a cropped region of the full-resolution output
- The CUDA kernel still processes the full frame (output is always full-res)
- Zoom and pan are applied during texture display (UV coordinate manipulation in egui)
- A small minimap overlay in the corner shows the zoom region position

## Build System Changes

### Workspace Cargo.toml

```toml
[workspace]
members = ["polaris-core", "polaris-polarization", "polaris-cuda", "polaris-ui"]
```

### polaris-cuda/Cargo.toml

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

The `cuda-12060` feature matches the installed CUDA 12.6. cudarc dynamically loads `libcuda.so` and `libnvrtc.so` at runtime.

### polaris-ui/Cargo.toml additions

```toml
[dependencies]
polaris-cuda = { path = "../polaris-cuda", optional = true }

[features]
default = ["cuda"]
cuda = ["polaris-cuda"]
```

### Environment

`CUDA_PATH=/usr/local/cuda-12.6` must be set, or cudarc's dynamic loader finds `libcuda.so` via standard library search paths (already present on Jetson).

## Testing Strategy

### Unit Tests (polaris-cuda)

- Kernel compilation: verify NVRTC compiles all kernels without error
- Buffer management: ring buffer wrap-around, double-buffer swap correctness
- Known-input tests: feed synthetic PolarizedMono8 frames with known Stokes parameters, verify RGBA output matches expected colormap values (within floating-point tolerance)

### Integration Test (requires camera at 192.168.4.162)

- Stream 100 frames through the full CUDA pipeline
- Verify frame rate >= 25fps sustained
- Verify no CUDA errors or memory leaks (`cuda-memcheck` if available)
- Compare CUDA output against CPU pipeline output for bit-accuracy (allow +/-1 per channel for float rounding)

### Touch UI Testing

- Manual testing on 7" touchscreen
- Verify all gestures: swipe mode change, pinch zoom, pan, tap HUD toggle, long-press capture
- Verify controls drawer open/close
- Verify minimum 48px touch targets on all interactive elements

## Performance Targets

| Metric | Target | Budget |
|---|---|---|
| Frame-to-display latency | < 10ms | 33ms available at 30fps |
| CUDA kernel time (5MP polarization) | < 3ms | Orin Nano 512 cores |
| GPU memory usage | < 200MB | 8GB shared with system |
| UI frame rate | 30fps stable | Match camera frame rate |
| Touch gesture response | < 100ms | Perceptible immediacy |
| First-launch NVRTC compile | < 3s | One-time cost, PTX cached |

## Risk Mitigation

**cudarc API compatibility:** Pin to a specific cudarc version. The crate is actively maintained and has been stable since v0.12+.

**NVRTC availability:** If `libnvrtc.so` is missing, fall back to pre-compiled PTX shipped as a binary asset, or fall back to CPU pipeline entirely.

**Orin Nano thermal throttling:** At sustained 30fps GPU processing using < 5% GPU capacity, thermal should not be an issue. Monitor with `tegrastats` during integration testing.

**egui touch regressions:** Pin eframe/egui version. The winit 0.30.5 touch fix is in eframe 0.29+; our 0.31 should be fine. Force X11 backend via `WINIT_UNIX_BACKEND=x11` if Wayland causes issues.
