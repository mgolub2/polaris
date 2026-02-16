# Polaris

Rust library and live-view application for polarization camera control, targeting the **Lucid Vision Phoenix 5.0 MP Polarized camera** (Sony IMX250MZR sensor, 2448x2048, quad-Bayer polarization filter array with 0/45/90/135 degree filters).

The project uses a trait-based camera abstraction with a **mock backend** that generates realistic synthetic polarization frames, enabling full pipeline development and UI testing without physical hardware.

## Workspace layout

```
polaris/
├── polaris-core/             Camera abstraction and image processing
│   └── src/
│       ├── error.rs          PolarisError enum
│       ├── pixel_format.rs   Mono8/12/16, RGB8, BayerRG8/12/16, PolarizedMono8/12/16
│       ├── frame.rs          Frame struct (data, dimensions, format, timestamp)
│       ├── convert.rs        frame_to_rgb8() — mono, Bayer demosaic, polarized intensity
│       └── backend/
│           ├── mod.rs         CameraBackend trait, CameraInfo, CameraParams
│           ├── mock.rs        MockBackend with 5 test patterns and threaded streaming
│           └── cameleon.rs    Stub for future cameleon-rs GigE Vision support
├── polaris-polarization/     Polarization-specific processing
│   └── src/
│       ├── extract.rs        Quad-Bayer demux → four angle images (half resolution)
│       ├── stokes.rs         Stokes parameters: S0, S1, S2, AoLP, DoLP
│       └── colormap.rs       AoLP → HSV color wheel, DoLP → grayscale
└── polaris-ui/               egui/eframe live-view application
    └── src/
        ├── main.rs           Entry point
        ├── app.rs            Top-level layout, FPS counter, dark theme
        ├── viewport.rs       9 view modes with GPU texture updates
        ├── controls.rs       Exposure, gain, frame rate sliders; pixel format selector
        ├── connection.rs     Backend selector, enumerate/connect/stream controls
        └── pipeline.rs       Owns backend + mpsc receiver, drains to latest frame
```

## Requirements

- Rust 1.75+ (2021 edition)
- Linux with X11 or Wayland (for the UI; core and polarization crates are platform-independent)

## Quick start

```bash
# Run the live-view UI with the mock camera
cargo run -p polaris-ui

# Run all tests
cargo test --workspace
```

### Using the UI

1. Click **Enumerate Cameras** in the left sidebar (Mock backend is selected by default).
2. Select the discovered camera and click **Connect**.
3. Click **Start Stream** to begin receiving frames.
4. Use the **View Mode** radio buttons to switch between visualization modes.
5. Adjust **Exposure**, **Gain**, and **Frame Rate** sliders while streaming.

## View modes

| Mode | Description |
|------|-------------|
| **Raw** | Direct pixel values converted to grayscale/RGB |
| **Intensity (S0)** | Total intensity from Stokes parameter S0 |
| **Pol 0/45/90/135** | Individual polarization angle channels |
| **AoLP (color)** | Angle of Linear Polarization mapped to an HSV color wheel, with DoLP as saturation |
| **DoLP** | Degree of Linear Polarization as grayscale (bright = highly polarized) |
| **Quad View** | 2x2 grid showing all four angle channels simultaneously |

## Architecture

### CameraBackend trait

All camera interaction goes through the `CameraBackend` trait, which provides:

- Device enumeration and connection
- Parameter control (exposure, gain, frame rate, pixel format)
- Threaded streaming via `std::sync::mpsc` — `start_streaming()` spawns a producer thread and returns a `Receiver<Frame>`

The UI calls `try_recv()` each frame and drains to the latest, dropping intermediate frames to maintain responsiveness.

### Mock backend

The mock backend generates synthetic frames with five test patterns:

- **HorizontalGradient** — smooth intensity ramp
- **Checkerboard** — alternating bright/dark blocks
- **ColorBars** — SMPTE-style color bars (luminance for mono formats, full color for RGB)
- **PolarizationSimulation** — spatially varying polarization state using Malus's law: left region is horizontally polarized, center is 45-degree, right is vertically polarized, top/bottom borders are unpolarized
- **MovingStripe** — animated bright stripe for testing frame rate

Exposure and gain controls affect the simulated brightness via a normalized model.

### Polarization pipeline

For polarized frames, the processing pipeline is:

1. **Extract** — Quad-Bayer demux using the IMX250MZR superpixel layout: `(0,0)=90deg, (1,0)=45deg, (0,1)=135deg, (1,1)=0deg`. Produces four half-resolution float images normalized to [0, 1].
2. **Stokes** — Computes Stokes parameters:
   - S0 = (I\_0 + I\_45 + I\_90 + I\_135) / 2
   - S1 = I\_0 - I\_90
   - S2 = I\_45 - I\_135
   - AoLP = 0.5 * atan2(S2, S1), wrapped to [0, pi)
   - DoLP = sqrt(S1^2 + S2^2) / S0, clamped to [0, 1]
3. **Colormap** — AoLP is rendered as an HSV color wheel (hue = angle, saturation = DoLP). DoLP is rendered as grayscale. Intensity channels are auto-scaled.

### Pixel formats

The library supports 10 pixel formats across three camera types:

| Category | Formats |
|----------|---------|
| Monochrome | Mono8, Mono12, Mono16 |
| Color | RGB8, BayerRG8, BayerRG12, BayerRG16 |
| Polarized | PolarizedMono8, PolarizedMono12, PolarizedMono16 |

12-bit formats use 16-bit storage (little-endian). Bayer formats use nearest-neighbor demosaic for display.

## Tests

```
cargo test --workspace
```

**21 tests** across the workspace:

- **polaris-core** (6): Mock backend lifecycle, streaming, parameter validation, pattern generation
- **polaris-polarization** (14): Stokes math for unpolarized/horizontal/vertical/45-degree/135-degree light, S0 calculation, AoLP-to-RGB colormap accuracy, DoLP grayscale, channel extraction from known superpixel data
- **Integration** (1): End-to-end pipeline — mock backend generates a 2448x2048 polarization frame, extracts channels, computes Stokes parameters, and validates that AoLP is in [0, pi), DoLP is in [0, 1], and the simulated scene contains both polarized and unpolarized regions

## Dependencies

Minimal dependency set for fast compile times — all image processing is implemented directly without `image`, `ndarray`, or `opencv`:

| Crate | Dependencies |
|-------|-------------|
| polaris-core | `thiserror`, `log` |
| polaris-polarization | `polaris-core`, `thiserror`, `log` |
| polaris-ui | `polaris-core`, `polaris-polarization`, `eframe`, `log`, `env_logger` |

## Future work

- **GigE Vision support** via `cameleon-rs` v0.2 (stub backend is in place at `polaris-core/src/backend/cameleon.rs`)
- GenICam parameter introspection
- Frame recording and playback
- ROI selection
- Histogram display
