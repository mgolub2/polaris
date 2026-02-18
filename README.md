# Polaris

Real-time polarization camera control and visualization for the **Lucid Vision Phoenix 5.0 MP** (Sony IMX250MZR sensor, 2448x2048). Targets NVIDIA Jetson Orin Nano with GPU-accelerated processing via CUDA, and includes a touch-friendly egui/eframe live-view application with a Hasselblad-inspired dark UI.

## Architecture

```
                        ┌──────────────────────┐
                        │     polaris-ui        │  egui/eframe application
                        │  (touch gestures,     │  with GPU texture upload
                        │   HUD, drawer panel)  │
                        └──────┬───────┬────────┘
                               │       │
                    ┌──────────┘       └──────────┐
                    ▼                              ▼
        ┌───────────────────┐          ┌─────────────────────┐
        │  polaris-cuda     │          │ polaris-polarization │
        │  (NVRTC kernels,  │          │ (CPU fallback:       │
        │   ring buffer,    │          │  extract, stokes,    │
        │   double-buffered │          │  colormap)           │
        │   RGBA output)    │          └──────────┬───────────┘
        └───────────┬───────┘                     │
                    │                              │
                    └──────────┬───────────────────┘
                               ▼
                    ┌──────────────────────┐
                    │    polaris-core       │
                    │  (CameraBackend      │
                    │   trait, Frame,       │
                    │   PixelFormat,        │
                    │   aravis + mock       │
                    │   backends)           │
                    └──────────────────────┘
```

The UI spawns a background **processing thread** that receives raw frames from the camera backend via `mpsc::channel`. On Jetson, frames are uploaded to the GPU ring buffer and processed by CUDA kernels; on systems without CUDA, it falls back to the CPU polarization pipeline. The UI thread only handles texture upload and rendering.

## Workspace crates

### polaris-core

Camera abstraction layer with a trait-based backend system.

| Module | Purpose |
|--------|---------|
| `backend/mod.rs` | `CameraBackend` trait: enumerate, connect, stream, control exposure/gain/fps/format/resolution |
| `backend/aravis.rs` | GigE Vision backend using aravis (libaravis-0.8). Handles GVCP discovery, packet size negotiation, threaded frame acquisition |
| `backend/mock.rs` | Mock backend with 5 synthetic test patterns for development without hardware |
| `frame.rs` | `Frame` struct: raw bytes + width/height/pixel format/timestamp/frame ID |
| `pixel_format.rs` | 10 pixel formats: Mono8/12/16, PolarizedMono8/12/16, RGB8, BayerRG8/12/16 |
| `convert.rs` | Basic frame-to-RGB8 conversion (mono normalization, Bayer demosaic, polarized intensity) |

### polaris-polarization

CPU-side polarization math implementing the Stokes parameter pipeline.

| Module | Purpose |
|--------|---------|
| `extract.rs` | Quad-Bayer demux using IMX250MZR superpixel layout into four half-resolution float channels |
| `stokes.rs` | Stokes parameter computation: S0, S1, S2, AoLP, DoLP |
| `colormap.rs` | AoLP to HSV color wheel, DoLP to grayscale, auto-scaled intensity |

### polaris-cuda

GPU-accelerated processing pipeline targeting Jetson Orin Nano (sm_87).

| Module | Purpose |
|--------|---------|
| `kernels.rs` | CUDA C source compiled at runtime via NVRTC. 6 kernels for polarization, quad-view, and mono formats |
| `processor.rs` | `CudaProcessor`: orchestrates upload, kernel dispatch, synchronization, and readback |
| `buffers.rs` | `GpuRingBuffer` (4-slot, 64-byte aligned pitch) + `OutputBuffer` (double-buffered RGBA) |

### polaris-ui

Touch-friendly egui/eframe application with Hasselblad-inspired dark theme.

| Module | Purpose |
|--------|---------|
| `app.rs` | Main app: HUD bars, drawer panel, keyboard/gesture dispatch, FPS counter |
| `pipeline.rs` | `FramePipeline`: owns backend + processing thread, CUDA-first with CPU fallback |
| `viewport.rs` | 9 view modes, GPU texture management, zoom/pan rendering |
| `gestures.rs` | Touch gesture state machine: tap, swipe, long-press, pinch-zoom, pan, drawer open/close |
| `controls.rs` | Exposure, gain, frame rate sliders; pixel format and resolution selectors |
| `connection.rs` | Backend selector, camera enumeration, connect/disconnect/stream controls |
| `capture.rs` | Single-frame PNG capture (Space key / long-press) and TIFF sequence recording (R key) |

## Algorithms

### Polarization pipeline

The Sony IMX250MZR sensor has a quad-Bayer polarization filter array where each 2x2 superpixel contains four wire-grid polarizers at 0, 45, 90, and 135 degrees:

```
┌────────┬────────┐
│ 90 deg │ 45 deg │
├────────┼────────┤
│135 deg │  0 deg │
└────────┴────────┘
```

**Stokes parameters** are computed per superpixel from the four intensity measurements (I_0, I_45, I_90, I_135):

- **S0** = (I_0 + I_45 + I_90 + I_135) / 2 — total intensity
- **S1** = I_0 - I_90 — horizontal vs vertical polarization preference
- **S2** = I_45 - I_135 — diagonal polarization preference
- **AoLP** = 0.5 * atan2(S2, S1), wrapped to [0, pi) — angle of linear polarization
- **DoLP** = sqrt(S1^2 + S2^2) / S0, clamped to [0, 1] — degree of linear polarization (0 = unpolarized, 1 = fully polarized)

**Colormap**: AoLP is rendered as an HSV color wheel (hue = angle, saturation = DoLP, value = 1.0). This gives an intuitive visualization where color indicates polarization angle and saturation indicates how strongly polarized the light is. Unpolarized regions appear white.

### CUDA kernels

Six kernels handle all pixel format and view mode combinations:

| Kernel | Input | Output | Purpose |
|--------|-------|--------|---------|
| `polarization_to_rgba_u8` | PolarizedMono8 | Half-res RGBA | Stokes + colormap in one pass |
| `polarization_to_rgba_u16` | PolarizedMono12/16 | Half-res RGBA | Same with 16-bit normalization |
| `quad_view_to_rgba_u8` | PolarizedMono8 | Full-res RGBA | 2x2 grid of all four angle channels |
| `mono_to_rgba_u8` | Mono8 | Same-res RGBA | Grayscale passthrough |
| `mono_to_rgba_u16` | Mono12/16 | Same-res RGBA | Grayscale with normalization |

Each kernel thread processes one output pixel. Polarization kernels read four input pixels (one 2x2 superpixel) and compute Stokes parameters, AoLP/DoLP, and the final RGBA color entirely in registers. The `__ldg` intrinsic is used for texture-cache-friendly reads.

Compilation targets `sm_87` (Orin Nano compute capability 8.7) with flush-to-zero, fast multiply-add, and relaxed precision division for maximum throughput.

**Performance**: 1.65ms average per frame at 2448x2048 on Jetson Orin Nano 8GB, achieving 21+ FPS end-to-end with camera acquisition.

### GPU buffer management

- **Ring buffer**: 4 GPU-side slots for incoming raw frames. Pitch-aligned to 64 bytes for coalesced memory access. New frames overwrite the oldest slot in round-robin order.
- **Double buffering**: Two RGBA output buffers — the GPU writes to the back buffer while the CPU reads the front buffer. `swap()` after kernel completion makes the result available without synchronization conflicts.
- **Pre-allocation**: All GPU memory is allocated at maximum dimensions (2448x2048) during initialization. No runtime allocation or reallocation.

### Frame pipeline threading

```
Camera (aravis)          Processing thread          UI thread
     │                         │                        │
     │──── raw Frame ─────────>│                        │
     │     via mpsc::channel   │                        │
     │                         │── GPU upload ──>       │
     │                         │── kernel launch ──>    │
     │                         │── sync + readback ──>  │
     │                         │                        │
     │                         │── ProcessedFrame ─────>│
     │                         │   via mpsc::channel    │
     │                         │                        │── texture upload
     │                         │                        │── render
```

The processing thread drains the raw frame channel to get the latest frame (dropping intermediates), processes it on the GPU, and sends the result to the UI thread. The UI thread similarly drains to the latest processed frame and uploads to an egui texture. This design ensures the UI never blocks on the GPU and always displays the most recent data.

## View modes

| Mode | Description |
|------|-------------|
| **Raw** | Direct pixel values as grayscale |
| **Intensity (S0)** | Total intensity from Stokes parameter S0, auto-scaled |
| **Pol 0/45/90/135** | Individual polarization angle channels, auto-scaled |
| **AoLP** | Angle of linear polarization as HSV color wheel (hue = angle, saturation = DoLP) |
| **DoLP** | Degree of linear polarization as grayscale (bright = highly polarized) |
| **Quad View** | 2x2 grid showing all four angle channels at full resolution |

## Requirements

- Rust 1.75+ (2021 edition)
- Linux (X11 or Wayland for the UI)
- **For GigE Vision cameras**: libaravis-0.8 (`sudo apt install libaravis-dev`)
- **For GPU acceleration**: NVIDIA GPU with CUDA 12.x (JetPack 6.x on Jetson)

## Quick start

```bash
# Run the UI with mock camera (no hardware needed)
cargo run -p polaris-ui --no-default-features

# Run the UI with aravis camera backend + CUDA
cargo run -p polaris-ui --release

# Run all unit/integration tests
cargo test --workspace --release

# Run camera integration tests (requires connected camera on same subnet)
cargo test -p polaris-cuda --features camera-test --test camera_cuda_test \
    --release -- --ignored --nocapture --test-threads=1
```

### Touch gestures

| Gesture | Action |
|---------|--------|
| Swipe left/right | Cycle through view modes |
| Tap | Toggle HUD overlay |
| Long press | Capture single frame |
| Pinch | Zoom in/out (1x-8x) |
| Drag (while zoomed) | Pan the viewport |
| Swipe up from bottom | Open controls drawer |

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| Space | Capture single frame (saved as PNG) |
| R | Toggle raw frame recording (saved as TIFF sequence) |

## Tests

**34 tests** across the workspace:

| Crate | Tests | Coverage |
|-------|-------|----------|
| polaris-core | 6 | Mock backend lifecycle, streaming, parameter validation, pattern generation |
| polaris-cuda | 13 | Kernel compilation, ring buffer alignment/wrap, output buffer roundtrip, processor creation, view mode dispatch, multi-frame sequential processing |
| polaris-polarization | 15 | Stokes math for all polarization states, S0 calculation, AoLP/DoLP accuracy, colormap correctness, channel extraction |

Plus 2 camera integration tests (ignored by default, require hardware):
- **test_cuda_pipeline_with_camera**: 100-frame throughput benchmark
- **test_cuda_all_view_modes_with_camera**: All 9 view modes produce valid output

## GigE Vision camera setup

The camera and host must be on the **same IP subnet with L2 connectivity** (same VLAN). GigE Vision streaming uses UDP multicast which does not traverse routers.

1. Connect camera to the same switch/VLAN as the host
2. Ensure both are on the same subnet (e.g., camera at 192.168.13.162, host at 192.168.13.89/24)
3. Install `libaravis-dev` and `libusb-1.0-0-dev`
4. Run `cargo run -p polaris-ui --release`

## Dependencies

Minimal dependency set for embedded deployment:

| Crate | Key Dependencies |
|-------|-----------------|
| polaris-core | `thiserror`, `log`, `aravis` (optional) |
| polaris-polarization | `polaris-core`, `thiserror`, `log` |
| polaris-cuda | `polaris-core`, `cudarc` (CUDA 12.x + NVRTC), `thiserror`, `log` |
| polaris-ui | `polaris-core`, `polaris-polarization`, `polaris-cuda` (optional), `eframe`, `image`, `chrono` |
