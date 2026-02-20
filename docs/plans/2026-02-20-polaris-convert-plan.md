# polaris-convert Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a pure client-side WASM web app for viewing and converting .polraw recordings and raw TIFF captures into PNG/JPEG images and WebM videos, with interactive playback and 8 polarization view modes.

**Architecture:** New `polaris-convert` crate compiled to WASM via `wasm-pack`. Depends on `polaris-core` and `polaris-polarization` (both with `default-features = false` to avoid aravis/CUDA). Exposes `PolrawFile` and `RawCapture` structs via `wasm-bindgen`. Single `index.html` frontend loads the WASM module and provides drag-and-drop file loading, timeline scrubbing, mode switching, and export.

**Tech Stack:** Rust + wasm-bindgen + wasm-pack, polaris-polarization (extract/stokes/colormap), image crate (PNG/JPEG encoding), vanilla HTML/CSS/JS frontend.

**Design doc:** `docs/plans/2026-02-20-polaris-convert-design.md`

---

### Task 1: Install WASM tooling and create crate skeleton

**Files:**
- Create: `polaris-convert/Cargo.toml`
- Create: `polaris-convert/src/lib.rs` (minimal wasm-bindgen hello world)
- Modify: `Cargo.toml` (add to workspace members)

**Step 1: Install wasm-pack and add WASM target**

```bash
cargo install wasm-pack
rustup target add wasm32-unknown-unknown
```

**Step 2: Create Cargo.toml**

```toml
[package]
name = "polaris-convert"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
polaris-core = { path = "../polaris-core", default-features = false }
polaris-polarization = { path = "../polaris-polarization", default-features = false }
wasm-bindgen = "0.2"
image = { version = "0.25", default-features = false, features = ["png", "jpeg"] }
```

Note: `cdylib` for WASM output, `rlib` for native `cargo test`.

**Step 3: Create minimal lib.rs**

```rust
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    "polaris-convert 0.1.0".into()
}
```

**Step 4: Add to workspace**

Add `"polaris-convert"` to the `members` array in the root `Cargo.toml`.

**Step 5: Verify native build**

Run: `cargo build -p polaris-convert`
Expected: compiles with zero errors

**Step 6: Verify WASM build**

Run: `wasm-pack build polaris-convert --target web --release`
Expected: produces `polaris-convert/pkg/` with `.wasm` and `.js` files

**Step 7: Commit**

```bash
git add polaris-convert/ Cargo.toml
git commit -m "feat(convert): scaffold polaris-convert WASM crate"
```

---

### Task 2: Implement .polraw parser

**Files:**
- Create: `polaris-convert/src/polraw.rs`
- Modify: `polaris-convert/src/lib.rs` (add module)

**Step 1: Write tests for the polraw parser**

In `polaris-convert/src/polraw.rs`, add tests at the bottom:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_polraw(width: u32, height: u32, bpp: u32, frame_count: u64) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"POLARIS_RAW\0");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&width.to_le_bytes());
        data.extend_from_slice(&height.to_le_bytes());
        data.extend_from_slice(&bpp.to_le_bytes()); // pixel_format
        data.extend_from_slice(&bpp.to_le_bytes()); // bpp
        data.extend_from_slice(&frame_count.to_le_bytes());
        let frame_data_size = (width * height * bpp) as usize;
        for i in 0..frame_count {
            data.extend_from_slice(&(i * 1000).to_le_bytes()); // timestamp_ns
            data.extend_from_slice(&i.to_le_bytes()); // frame_id
            data.extend(vec![((i & 0xFF) as u8); frame_data_size]); // pixel data
        }
        data
    }

    #[test]
    fn test_parse_header() {
        let data = make_test_polraw(4, 4, 1, 3);
        let header = PolrawHeader::parse(&data).unwrap();
        assert_eq!(header.width, 4);
        assert_eq!(header.height, 4);
        assert_eq!(header.bpp, 1);
        assert_eq!(header.frame_count, 3);
    }

    #[test]
    fn test_parse_rejects_bad_magic() {
        let mut data = make_test_polraw(4, 4, 1, 1);
        data[0] = b'X';
        assert!(PolrawHeader::parse(&data).is_err());
    }

    #[test]
    fn test_frame_extraction() {
        let data = make_test_polraw(4, 4, 1, 5);
        let header = PolrawHeader::parse(&data).unwrap();
        let frame = extract_frame(&data, &header, 2).unwrap();
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 4);
        assert_eq!(frame.frame_id, 2);
        assert_eq!(frame.data.len(), 16); // 4*4*1
        assert!(frame.data.iter().all(|&b| b == 2)); // fill byte = frame_index & 0xFF
    }

    #[test]
    fn test_frame_out_of_bounds() {
        let data = make_test_polraw(4, 4, 1, 3);
        let header = PolrawHeader::parse(&data).unwrap();
        assert!(extract_frame(&data, &header, 3).is_err());
    }
}
```

**Step 2: Run tests to verify they fail**

Run: `cargo test -p polaris-convert`
Expected: FAIL — `PolrawHeader`, `extract_frame` not defined

**Step 3: Implement the polraw parser**

In `polaris-convert/src/polraw.rs`:

```rust
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;

const MAGIC: &[u8; 12] = b"POLARIS_RAW\0";
const HEADER_SIZE: usize = 40;
const FRAME_HEADER_SIZE: usize = 16; // timestamp_ns (8) + frame_id (8)

pub struct PolrawHeader {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub frame_count: u64,
}

impl PolrawHeader {
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        if data.len() < HEADER_SIZE {
            return Err("File too small for polraw header".into());
        }
        if &data[0..12] != MAGIC {
            return Err("Invalid polraw magic bytes".into());
        }
        let width = u32::from_le_bytes(data[16..20].try_into().unwrap());
        let height = u32::from_le_bytes(data[20..24].try_into().unwrap());
        let bpp = u32::from_le_bytes(data[28..32].try_into().unwrap());
        let frame_count = u64::from_le_bytes(data[32..40].try_into().unwrap());
        Ok(Self { width, height, bpp, frame_count })
    }

    pub fn pixel_format(&self) -> PixelFormat {
        match self.bpp {
            2 => PixelFormat::PolarizedMono16,
            _ => PixelFormat::PolarizedMono8,
        }
    }

    pub fn frame_data_size(&self) -> usize {
        (self.width * self.height * self.bpp) as usize
    }

    pub fn frame_total_size(&self) -> usize {
        FRAME_HEADER_SIZE + self.frame_data_size()
    }
}

pub fn extract_frame(data: &[u8], header: &PolrawHeader, index: u64) -> Result<Frame, String> {
    if index >= header.frame_count {
        return Err(format!("Frame index {index} out of range (count={})", header.frame_count));
    }
    let offset = HEADER_SIZE + (index as usize) * header.frame_total_size();
    let end = offset + header.frame_total_size();
    if end > data.len() {
        return Err(format!("Frame {index} extends beyond file"));
    }
    let timestamp_ns = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
    let frame_id = u64::from_le_bytes(data[offset + 8..offset + 16].try_into().unwrap());
    let pixel_data = data[offset + FRAME_HEADER_SIZE..end].to_vec();
    Ok(Frame::new(pixel_data, header.width, header.height, header.pixel_format(), timestamp_ns, frame_id))
}
```

Add `mod polraw;` to `lib.rs`.

**Step 4: Run tests to verify they pass**

Run: `cargo test -p polaris-convert`
Expected: all 4 tests PASS

**Step 5: Commit**

```bash
git add polaris-convert/src/
git commit -m "feat(convert): implement polraw file parser"
```

---

### Task 3: Implement render pipeline (Frame -> RGBA8)

**Files:**
- Create: `polaris-convert/src/render.rs`
- Modify: `polaris-convert/src/lib.rs` (add module)

**Step 1: Write tests for the render pipeline**

In `polaris-convert/src/render.rs`, at the bottom:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use polaris_core::frame::Frame;
    use polaris_core::pixel_format::PixelFormat;

    fn make_polarized_frame() -> Frame {
        // 4x4 PolarizedMono8 frame
        // IMX250MZR: (0,0)=90°, (1,0)=45°, (0,1)=135°, (1,1)=0°
        #[rustfmt::skip]
        let data = vec![
            100, 150, 100, 150,  // row 0
             50, 200,  50, 200,  // row 1
            100, 150, 100, 150,  // row 2
             50, 200,  50, 200,  // row 3
        ];
        Frame::new(data, 4, 4, PixelFormat::PolarizedMono8, 0, 0)
    }

    #[test]
    fn test_render_intensity() {
        let frame = make_polarized_frame();
        let rgba = render_frame(&frame, ViewMode::Intensity);
        // Output is 2x2 (half res), 4 bytes per pixel (RGBA)
        assert_eq!(rgba.len(), 2 * 2 * 4);
    }

    #[test]
    fn test_render_all_modes() {
        let frame = make_polarized_frame();
        for mode_val in 0..=7u8 {
            let mode = ViewMode::from_u8(mode_val);
            let rgba = render_frame(&frame, mode);
            // Raw mode: full res (4x4), all others: half res (2x2)
            if mode_val == 0 {
                assert_eq!(rgba.len(), 4 * 4 * 4, "Raw mode should be full res");
            } else {
                assert_eq!(rgba.len(), 2 * 2 * 4, "Mode {mode_val} should be half res");
            }
        }
    }

    #[test]
    fn test_render_raw_grayscale() {
        let frame = make_polarized_frame();
        let rgba = render_frame(&frame, ViewMode::Raw);
        // First pixel (0,0) value = 100, should map to gray
        assert_eq!(rgba[0], 100); // R
        assert_eq!(rgba[1], 100); // G
        assert_eq!(rgba[2], 100); // B
        assert_eq!(rgba[3], 255); // A
    }
}
```

**Step 2: Run tests to verify they fail**

Run: `cargo test -p polaris-convert`
Expected: FAIL — `render_frame`, `ViewMode` not defined

**Step 3: Implement the render pipeline**

In `polaris-convert/src/render.rs`:

```rust
use polaris_core::frame::Frame;
use polaris_polarization::colormap;
use polaris_polarization::extract::{self, PolarizationChannels};
use polaris_polarization::stokes::{self, StokesResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Raw = 0,
    Intensity = 1,
    Pol0 = 2,
    Pol45 = 3,
    Pol90 = 4,
    Pol135 = 5,
    AoLP = 6,
    DoLP = 7,
}

impl ViewMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Intensity,
            2 => Self::Pol0,
            3 => Self::Pol45,
            4 => Self::Pol90,
            5 => Self::Pol135,
            6 => Self::AoLP,
            7 => Self::DoLP,
            _ => Self::Raw,
        }
    }
}

/// Render a frame to RGBA8 pixels in the given view mode.
/// Returns (rgba_bytes, width, height).
pub fn render_frame_sized(frame: &Frame, mode: ViewMode) -> (Vec<u8>, u32, u32) {
    if mode == ViewMode::Raw {
        return render_raw(frame);
    }

    // Polarization processing: extract -> stokes -> colormap
    let channels = match extract::extract_channels(frame) {
        Ok(ch) => ch,
        Err(_) => return render_raw(frame), // fallback for non-polarized
    };

    let stokes = stokes::compute_stokes(&channels);
    let w = channels.width;
    let h = channels.height;

    let rgb = match mode {
        ViewMode::Intensity => colormap::intensity_map_to_rgb8(&stokes.s0, w, h),
        ViewMode::Pol0 => colormap::channel_to_rgb8(&channels.i_0, w, h),
        ViewMode::Pol45 => colormap::channel_to_rgb8(&channels.i_45, w, h),
        ViewMode::Pol90 => colormap::channel_to_rgb8(&channels.i_90, w, h),
        ViewMode::Pol135 => colormap::channel_to_rgb8(&channels.i_135, w, h),
        ViewMode::AoLP => colormap::aolp_map_to_rgb8(&stokes.aolp, &stokes.dolp, w, h),
        ViewMode::DoLP => colormap::dolp_map_to_rgb8(&stokes.dolp, w, h),
        ViewMode::Raw => unreachable!(),
    };

    let rgba = rgb_to_rgba(&rgb);
    (rgba, w, h)
}

/// Convenience wrapper returning just the RGBA bytes (used by wasm API).
pub fn render_frame(frame: &Frame, mode: ViewMode) -> Vec<u8> {
    render_frame_sized(frame, mode).0
}

/// Render raw sensor data as grayscale RGBA at full resolution.
fn render_raw(frame: &Frame) -> (Vec<u8>, u32, u32) {
    let bpp = frame.pixel_format.bytes_per_pixel();
    let max_val = frame.pixel_format.max_value() as f32;
    let npix = (frame.width * frame.height) as usize;
    let mut rgba = Vec::with_capacity(npix * 4);

    for i in 0..npix {
        let val = match bpp {
            1 => frame.data[i],
            2 => {
                let idx = i * 2;
                let v16 = u16::from_le_bytes([frame.data[idx], frame.data[idx + 1]]);
                (v16 as f32 / max_val * 255.0) as u8
            }
            _ => 0,
        };
        rgba.push(val);
        rgba.push(val);
        rgba.push(val);
        rgba.push(255);
    }

    (rgba, frame.width, frame.height)
}

/// Convert RGB8 buffer to RGBA8 (append alpha=255).
fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let npix = rgb.len() / 3;
    let mut rgba = Vec::with_capacity(npix * 4);
    for i in 0..npix {
        rgba.push(rgb[i * 3]);
        rgba.push(rgb[i * 3 + 1]);
        rgba.push(rgb[i * 3 + 2]);
        rgba.push(255);
    }
    rgba
}
```

Add `mod render;` to `lib.rs`.

**Step 4: Run tests to verify they pass**

Run: `cargo test -p polaris-convert`
Expected: all tests PASS (polraw + render)

**Step 5: Commit**

```bash
git add polaris-convert/src/
git commit -m "feat(convert): implement frame render pipeline (extract -> stokes -> colormap)"
```

---

### Task 4: Implement PNG/JPEG export

**Files:**
- Create: `polaris-convert/src/export.rs`
- Modify: `polaris-convert/src/lib.rs` (add module)

**Step 1: Write tests**

In `polaris-convert/src/export.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_png() {
        // 2x2 red image
        let rgba = vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let png = encode_png(&rgba, 2, 2).unwrap();
        assert!(!png.is_empty());
        assert_eq!(&png[1..4], b"PNG"); // PNG signature
    }

    #[test]
    fn test_encode_jpeg() {
        let rgba = vec![128u8; 2 * 2 * 4];
        let jpeg = encode_jpeg(&rgba, 2, 2, 85).unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // JPEG SOI marker
    }
}
```

**Step 2: Run tests — expect failure**

Run: `cargo test -p polaris-convert`
Expected: FAIL

**Step 3: Implement export**

```rust
use std::io::Cursor;
use image::{ImageEncoder, RgbaImage};
use image::codecs::png::PngEncoder;
use image::codecs::jpeg::JpegEncoder;

pub fn encode_png(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let encoder = PngEncoder::new(Cursor::new(&mut buf));
    encoder
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(buf)
}

pub fn encode_jpeg(rgba: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>, String> {
    // JPEG needs RGB, not RGBA — strip alpha
    let rgb: Vec<u8> = rgba.chunks(4).flat_map(|c| &c[..3]).copied().collect();
    let mut buf = Vec::new();
    let encoder = JpegEncoder::new_with_quality(Cursor::new(&mut buf), quality);
    encoder
        .write_image(&rgb, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("JPEG encode failed: {e}"))?;
    Ok(buf)
}
```

Add `mod export;` to `lib.rs`.

**Step 4: Run tests — expect pass**

Run: `cargo test -p polaris-convert`
Expected: all tests PASS

**Step 5: Commit**

```bash
git add polaris-convert/src/
git commit -m "feat(convert): implement PNG and JPEG export"
```

---

### Task 5: Implement wasm-bindgen API

**Files:**
- Modify: `polaris-convert/src/lib.rs` (add PolrawFile, RawCapture structs with wasm_bindgen)

**Step 1: Write tests for the WASM API (native)**

These test the public API without wasm_bindgen annotations (which are no-ops in native tests):

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_polraw_bytes() -> Vec<u8> {
        // 4x4 PolarizedMono8, 3 frames
        let mut data = Vec::new();
        data.extend_from_slice(b"POLARIS_RAW\0");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes()); // width
        data.extend_from_slice(&4u32.to_le_bytes()); // height
        data.extend_from_slice(&1u32.to_le_bytes()); // pixel_format
        data.extend_from_slice(&1u32.to_le_bytes()); // bpp
        data.extend_from_slice(&3u64.to_le_bytes()); // frame_count
        for i in 0u64..3 {
            data.extend_from_slice(&(i * 1000).to_le_bytes());
            data.extend_from_slice(&i.to_le_bytes());
            // IMX250MZR pattern: 90°=100, 45°=150, 135°=50, 0°=200
            let frame_data: Vec<u8> = (0..16).map(|idx| {
                let x = idx % 4; let y = idx / 4;
                match (x % 2, y % 2) {
                    (0, 0) => 100, (1, 0) => 150, (0, 1) => 50, _ => 200,
                }
            }).collect();
            data.extend_from_slice(&frame_data);
        }
        data
    }

    #[test]
    fn test_polraw_file_api() {
        let bytes = make_test_polraw_bytes();
        let mut f = PolrawFile::from_bytes(bytes).unwrap();
        assert_eq!(f.width(), 4);
        assert_eq!(f.height(), 4);
        assert_eq!(f.frame_count(), 3);

        let rgba = f.render_frame(0, 0); // Raw mode
        assert_eq!(rgba.len(), 4 * 4 * 4); // full res

        let rgba = f.render_frame(1, 6); // AoLP mode
        assert_eq!(rgba.len(), 2 * 2 * 4); // half res
    }

    #[test]
    fn test_polraw_export() {
        let bytes = make_test_polraw_bytes();
        let mut f = PolrawFile::from_bytes(bytes).unwrap();
        let png = f.export_png(0, 1);
        assert!(!png.is_empty());
        assert_eq!(&png[1..4], b"PNG");
    }
}
```

**Step 2: Run tests — expect failure**

**Step 3: Implement the wasm_bindgen API in lib.rs**

```rust
use wasm_bindgen::prelude::*;

mod polraw;
mod render;
mod export;

use polraw::{PolrawHeader, extract_frame};
use render::ViewMode;

#[wasm_bindgen]
pub fn version() -> String {
    "polaris-convert 0.1.0".into()
}

#[wasm_bindgen]
pub struct PolrawFile {
    header: PolrawHeader,
    data: Vec<u8>,
}

#[wasm_bindgen]
impl PolrawFile {
    #[wasm_bindgen(constructor)]
    pub fn from_bytes(data: Vec<u8>) -> Result<PolrawFile, String> {
        let header = PolrawHeader::parse(&data)?;
        Ok(Self { header, data })
    }

    pub fn width(&self) -> u32 { self.header.width }
    pub fn height(&self) -> u32 { self.header.height }
    pub fn frame_count(&self) -> u64 { self.header.frame_count }
    pub fn bpp(&self) -> u32 { self.header.bpp }

    /// Output width after polarization processing (half input width, except Raw mode).
    pub fn output_width(&self, mode: u8) -> u32 {
        if mode == 0 { self.header.width } else { self.header.width / 2 }
    }

    /// Output height after polarization processing.
    pub fn output_height(&self, mode: u8) -> u32 {
        if mode == 0 { self.header.height } else { self.header.height / 2 }
    }

    pub fn render_frame(&mut self, index: u64, mode: u8) -> Vec<u8> {
        let frame = match extract_frame(&self.data, &self.header, index) {
            Ok(f) => f,
            Err(_) => return Vec::new(),
        };
        render::render_frame(&frame, ViewMode::from_u8(mode))
    }

    pub fn export_png(&mut self, index: u64, mode: u8) -> Vec<u8> {
        let frame = match extract_frame(&self.data, &self.header, index) {
            Ok(f) => f,
            Err(_) => return Vec::new(),
        };
        let (rgba, w, h) = render::render_frame_sized(&frame, ViewMode::from_u8(mode));
        export::encode_png(&rgba, w, h).unwrap_or_default()
    }

    pub fn export_jpeg(&mut self, index: u64, mode: u8, quality: u8) -> Vec<u8> {
        let frame = match extract_frame(&self.data, &self.header, index) {
            Ok(f) => f,
            Err(_) => return Vec::new(),
        };
        let (rgba, w, h) = render::render_frame_sized(&frame, ViewMode::from_u8(mode));
        export::encode_jpeg(&rgba, w, h, quality).unwrap_or_default()
    }

    /// Get frame timestamp in nanoseconds.
    pub fn frame_timestamp_ns(&self, index: u64) -> f64 {
        let frame = match extract_frame(&self.data, &self.header, index) {
            Ok(f) => f,
            Err(_) => return 0.0,
        };
        frame.timestamp_ns as f64
    }
}

/// Single raw TIFF capture.
#[wasm_bindgen]
pub struct RawCapture {
    frame: polaris_core::frame::Frame,
}

#[wasm_bindgen]
impl RawCapture {
    #[wasm_bindgen(constructor)]
    pub fn from_tiff_bytes(data: Vec<u8>) -> Result<RawCapture, String> {
        use image::io::Reader as ImageReader;
        use std::io::Cursor;

        let reader = ImageReader::new(Cursor::new(&data))
            .with_guessed_format()
            .map_err(|e| format!("Failed to read TIFF: {e}"))?;
        let img = reader.decode().map_err(|e| format!("Failed to decode TIFF: {e}"))?;

        let gray = img.to_luma8();
        let width = gray.width();
        let height = gray.height();
        let pixel_data = gray.into_raw();

        let frame = polaris_core::frame::Frame::new(
            pixel_data, width, height,
            polaris_core::pixel_format::PixelFormat::PolarizedMono8,
            0, 0,
        );
        Ok(Self { frame })
    }

    pub fn width(&self) -> u32 { self.frame.width }
    pub fn height(&self) -> u32 { self.frame.height }

    pub fn output_width(&self, mode: u8) -> u32 {
        if mode == 0 { self.frame.width } else { self.frame.width / 2 }
    }

    pub fn output_height(&self, mode: u8) -> u32 {
        if mode == 0 { self.frame.height } else { self.frame.height / 2 }
    }

    pub fn render(&mut self, mode: u8) -> Vec<u8> {
        render::render_frame(&self.frame, ViewMode::from_u8(mode))
    }

    pub fn export_png(&mut self, mode: u8) -> Vec<u8> {
        let (rgba, w, h) = render::render_frame_sized(&self.frame, ViewMode::from_u8(mode));
        export::encode_png(&rgba, w, h).unwrap_or_default()
    }

    pub fn export_jpeg(&mut self, mode: u8, quality: u8) -> Vec<u8> {
        let (rgba, w, h) = render::render_frame_sized(&self.frame, ViewMode::from_u8(mode));
        export::encode_jpeg(&rgba, w, h, quality).unwrap_or_default()
    }
}
```

Note: `RawCapture::from_tiff_bytes` requires adding the `tiff` feature to the `image` dependency. Update Cargo.toml:
```toml
image = { version = "0.25", default-features = false, features = ["png", "jpeg", "tiff"] }
```

**Step 4: Run tests — expect pass**

Run: `cargo test -p polaris-convert`
Expected: all tests PASS

**Step 5: Verify WASM build**

Run: `wasm-pack build polaris-convert --target web --release`
Expected: successful build, `pkg/` directory updated

**Step 6: Commit**

```bash
git add polaris-convert/
git commit -m "feat(convert): implement wasm-bindgen API (PolrawFile, RawCapture)"
```

---

### Task 6: Build the web frontend

**Files:**
- Create: `polaris-convert/web/index.html`
- Create: `polaris-convert/build.sh`

**Step 1: Create build.sh**

```bash
#!/bin/bash
set -e
cd "$(dirname "$0")"
wasm-pack build --target web --release
rm -rf web/pkg
cp -r pkg web/pkg
echo "Build complete. Serve with: python3 -m http.server 8000 --directory web"
```

**Step 2: Create index.html**

This is the full web UI. Use the `frontend-design` skill to implement it. The UI must:

- Load WASM module from `./pkg/polaris_convert.js`
- Drag & drop zone accepting `.polraw` and `.tiff` files
- Canvas viewport for rendered frames
- Timeline scrubber with play/pause/step (for .polraw)
- 8 mode buttons: Raw, S0, P0, P45, P90, P135, AoLP, DoLP
- Save PNG button (triggers download)
- Save JPEG button (triggers download)
- Export Video button (MediaRecorder -> WebM download with progress)
- Dark theme matching polaris-web (black bg, monospace, #64B4FF accent)
- Touch-friendly (44px min touch targets)

Key JS patterns:

```javascript
import init, { PolrawFile, RawCapture } from './pkg/polaris_convert.js';

// Load WASM
await init();

// On file drop:
const bytes = new Uint8Array(await file.arrayBuffer());
if (file.name.endsWith('.polraw')) {
    polraw = new PolrawFile(bytes);
} else {
    capture = new RawCapture(bytes);
}

// Render frame to canvas:
const rgba = polraw.render_frame(frameIndex, modeId);
const w = polraw.output_width(modeId);
const h = polraw.output_height(modeId);
const imageData = new ImageData(new Uint8ClampedArray(rgba), w, h);
ctx.putImageData(imageData, 0, 0);

// Export PNG:
const pngBytes = polraw.export_png(frameIndex, modeId);
const blob = new Blob([pngBytes], { type: 'image/png' });
const url = URL.createObjectURL(blob);
// trigger download via <a>

// Video export (MediaRecorder):
const stream = canvas.captureStream(0); // manual frame control
const recorder = new MediaRecorder(stream, { mimeType: 'video/webm; codecs=vp9' });
for (let i = 0; i < frameCount; i++) {
    // render frame i to canvas
    stream.getVideoTracks()[0].requestFrame();
    await new Promise(r => setTimeout(r, 48)); // ~21fps
}
recorder.stop();
```

**Step 3: Build and test**

```bash
chmod +x polaris-convert/build.sh
./polaris-convert/build.sh
python3 -m http.server 8000 --directory polaris-convert/web
```

Open http://localhost:8000, drop a .polraw file, verify:
- Frame renders on canvas
- Mode switching works
- Timeline scrubbing works
- PNG/JPEG download works
- Video export produces a .webm file

**Step 4: Commit**

```bash
git add polaris-convert/web/ polaris-convert/build.sh
git commit -m "feat(convert): add web UI with timeline, mode switching, and export"
```

---

### Task 7: Final verification and push

**Step 1: Run all tests**

```bash
cargo test -p polaris-convert
cargo test -p polaris-core
cargo test -p polaris-polarization
```

Expected: all pass

**Step 2: Verify native build**

Run: `cargo build -p polaris-convert`
Expected: zero errors, zero warnings

**Step 3: Verify WASM build**

Run: `wasm-pack build polaris-convert --target web --release`
Expected: successful, `pkg/` directory with .wasm and .js

**Step 4: Push**

```bash
git push origin feature/webrtc-streaming
```
