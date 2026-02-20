# polaris-convert: WASM Polarization Image/Video Converter

## Overview

`polaris-convert` is a pure client-side WASM web app for viewing and converting `.polraw` recordings and raw TIFF captures from the Polaris polarization camera. All processing runs in the browser — no server required.

## Architecture

New crate `polaris-convert/` compiling to `wasm32-unknown-unknown` via `wasm-pack`. Depends on `polaris-core` and `polaris-polarization` with default features disabled (no aravis, no CUDA — pure Rust, WASM-safe).

### WASM API

```rust
#[wasm_bindgen]
pub struct PolrawFile {
    header: Header,        // width, height, bpp, frame_count
    data: Vec<u8>,         // entire file bytes
    // Pre-allocated working buffers
    channels: PolarizationChannels,
    stokes: StokesResult,
    rgba_buf: Vec<u8>,
}

#[wasm_bindgen]
impl PolrawFile {
    pub fn from_bytes(data: Vec<u8>) -> Result<PolrawFile, String>;
    pub fn width(&self) -> u32;
    pub fn height(&self) -> u32;
    pub fn frame_count(&self) -> u64;
    pub fn bpp(&self) -> u32;
    pub fn render_frame(&mut self, index: u64, mode: u8) -> Vec<u8>;  // RGBA8
    pub fn export_png(&mut self, index: u64, mode: u8) -> Vec<u8>;
    pub fn export_jpeg(&mut self, index: u64, mode: u8, quality: u8) -> Vec<u8>;
}

#[wasm_bindgen]
pub struct RawCapture { /* same pattern, single frame from TIFF */ }

#[wasm_bindgen]
impl RawCapture {
    pub fn from_tiff_bytes(data: Vec<u8>) -> Result<RawCapture, String>;
    pub fn render(&mut self, mode: u8) -> Vec<u8>;
    pub fn export_png(&mut self, mode: u8) -> Vec<u8>;
    pub fn export_jpeg(&mut self, mode: u8, quality: u8) -> Vec<u8>;
}
```

View modes: 0=Raw, 1=Intensity(S0), 2=Pol0, 3=Pol45, 4=Pol90, 5=Pol135, 6=AoLP, 7=DoLP.

### Processing Pipeline (per frame)

1. Extract raw bytes from file at frame offset
2. Construct `Frame` with inferred pixel format (bpp=1 -> PolarizedMono8, bpp=2 -> PolarizedMono16)
3. `polaris_polarization::extract::extract_channels()` -> `PolarizationChannels` at half resolution
4. `polaris_polarization::stokes::compute_stokes()` -> `StokesResult` (s0, s1, s2, aolp, dolp)
5. Colormap function based on mode -> RGBA8 buffer
6. For Raw mode: display the raw sensor data as grayscale (no polarization processing)

Output resolution is half the sensor in each axis (1224x1024 for 2448x2048 input) since `extract_channels` demosaics the 2x2 superpixels.

## File Format Handling

### .polraw

Binary format, little-endian:
- Header (40 bytes): magic "POLARIS_RAW\0" (12B), version u32, width u32, height u32, pixel_format u32 (=bpp), bpp u32, frame_count u64
- Per frame (repeated): timestamp_ns u64, frame_id u64, data [u8; width * height * bpp]

Frame N is at offset `40 + N * (16 + width * height * bpp)` — O(1) random access.

Pixel format inference: bpp=1 -> PolarizedMono8, bpp=2 -> PolarizedMono16.

### Raw TIFF

Parsed via the `image` crate's TIFF decoder. L8 -> PolarizedMono8, L16 -> PolarizedMono16. Single-frame only.

## Web UI

Single `index.html` with embedded CSS/JS. Dark theme matching polaris-web (black background, monospace font, #64B4FF accent).

### Layout

```
+--------------------------------------------------+
| POLARIS CONVERT         filename.polraw      [x]  |  <- top bar
+--------------------------------------------------+
|                                                   |
|              <canvas> rendered frame              |  <- viewport
|                                                   |
+--------------------------------------------------+
| <<  ||  >>  ---------o----------- Frame 42/1200  |  <- timeline (polraw)
+--------------------------------------------------+
| Raw  S0  P0  P45  P90  P135  AoLP  DoLP          |  <- mode buttons
| [Save PNG] [Save JPEG] [Export Video]             |  <- export actions
+--------------------------------------------------+
```

When no file is loaded, shows a drop zone: "Drop .polraw or raw .tiff here, or click to browse."

### Interactions

- **Drag & drop** or file picker for .polraw / .tiff files
- **Timeline scrubber** with play/pause/frame-step for .polraw recordings
- **Mode buttons** re-render current frame in selected view mode
- **Save PNG/JPEG** exports current frame + mode, triggers browser download
- **Export Video** batch-renders frames via canvas -> MediaRecorder -> WebM download with progress bar

### Playback

`requestAnimationFrame` loop. Reads frame at scrubber position, calls `render_frame(index, mode)`, writes RGBA to `<canvas>` via `putImageData()`.

### Video Export

1. `canvas.captureStream()` -> MediaStream
2. `new MediaRecorder(stream, { mimeType: 'video/webm; codecs=vp9' })`
3. Loop: render_frame() -> putImageData() -> wait for recorder
4. Stop recorder, collect blob, trigger download

## Project Structure

```
polaris-convert/
  Cargo.toml
  src/
    lib.rs          # wasm_bindgen API (PolrawFile, RawCapture)
    polraw.rs       # .polraw parser (header, frame extraction)
    render.rs       # Frame -> RGBA8 pipeline (extract -> stokes -> colormap)
    export.rs       # PNG/JPEG encoding via image crate
  web/
    index.html      # Self-contained UI (HTML + CSS + JS)
  build.sh          # wasm-pack build + copy artifacts
```

### Build

```bash
cd polaris-convert
wasm-pack build --target web --release
# Produces: pkg/polaris_convert.js, pkg/polaris_convert_bg.wasm
```

`build.sh` runs wasm-pack and copies `pkg/` into `web/pkg/` for a self-contained deployable directory.

### Dependencies

```toml
[dependencies]
polaris-core = { path = "../polaris-core", default-features = false }
polaris-polarization = { path = "../polaris-polarization", default-features = false }
wasm-bindgen = "0.2"
js-sys = "0.3"
web-sys = { version = "0.3", features = [...] }
image = { version = "0.25", default-features = false, features = ["png", "jpeg"] }
```

### Testing

`cargo test` runs natively — unit tests for polraw parser, render pipeline, export. The wasm_bindgen layer is thin; core logic is testable without a browser.

## Memory

Entire .polraw file loaded into WASM linear memory. Typical 1-minute recording: 2448x2048 x 1bpp x 21fps x 60s ~ 300MB — within browser limits. Working buffers (channels, stokes, rgba) pre-allocated once and reused across frame renders.
