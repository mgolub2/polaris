use wasm_bindgen::prelude::*;

pub mod polraw;
pub mod render;
pub mod export;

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

    pub fn output_width(&self, mode: u8) -> u32 {
        if mode == 0 { self.header.width } else { self.header.width / 2 }
    }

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

    pub fn frame_timestamp_ns(&self, index: u64) -> f64 {
        let frame = match extract_frame(&self.data, &self.header, index) {
            Ok(f) => f,
            Err(_) => return 0.0,
        };
        frame.timestamp_ns as f64
    }
}

#[wasm_bindgen]
pub struct RawCapture {
    frame: polaris_core::frame::Frame,
}

#[wasm_bindgen]
impl RawCapture {
    #[wasm_bindgen(constructor)]
    pub fn from_tiff_bytes(data: Vec<u8>) -> Result<RawCapture, String> {
        use image::ImageReader;
        use std::io::Cursor;

        let reader = ImageReader::new(Cursor::new(&data))
            .with_guessed_format()
            .map_err(|e| format!("Failed to read image: {e}"))?;
        let img = reader.decode().map_err(|e| format!("Failed to decode image: {e}"))?;

        let is_16bit = matches!(
            img.color(),
            image::ColorType::L16 | image::ColorType::La16
                | image::ColorType::Rgb16 | image::ColorType::Rgba16
        );

        let (pixel_data, width, height, pixel_format) = if is_16bit {
            let gray = img.to_luma16();
            let width = gray.width();
            let height = gray.height();
            let raw_u16 = gray.into_raw();
            let pixel_data: Vec<u8> = raw_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            (pixel_data, width, height, polaris_core::pixel_format::PixelFormat::PolarizedMono16)
        } else {
            let gray = img.to_luma8();
            let width = gray.width();
            let height = gray.height();
            let pixel_data = gray.into_raw();
            (pixel_data, width, height, polaris_core::pixel_format::PixelFormat::PolarizedMono8)
        };

        let frame = polaris_core::frame::Frame::new(pixel_data, width, height, pixel_format, 0, 0);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_polraw_bytes() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"POLARIS_RAW\0");
        data.extend_from_slice(&1u32.to_le_bytes());     // version
        data.extend_from_slice(&4u32.to_le_bytes());     // width
        data.extend_from_slice(&4u32.to_le_bytes());     // height
        data.extend_from_slice(&1u32.to_le_bytes());     // pixel_format
        data.extend_from_slice(&1u32.to_le_bytes());     // bpp
        data.extend_from_slice(&3u64.to_le_bytes());     // frame_count
        for i in 0u64..3 {
            data.extend_from_slice(&(i * 1000).to_le_bytes()); // timestamp_ns
            data.extend_from_slice(&i.to_le_bytes());          // frame_id
            let frame_data: Vec<u8> = (0..16).map(|idx| {
                let x = idx % 4;
                let y = idx / 4;
                match (x % 2, y % 2) {
                    (0, 0) => 100,
                    (1, 0) => 150,
                    (0, 1) => 50,
                    _      => 200,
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
