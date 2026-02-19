use turbojpeg::{Compressor, Image, PixelFormat as TjPixelFormat};

pub struct JpegEncoder {
    compressor: Compressor,
    quality: i32,
}

impl JpegEncoder {
    pub fn new(quality: i32) -> Result<Self, String> {
        let compressor = Compressor::new()
            .map_err(|e| format!("Failed to create JPEG compressor: {e}"))?;
        Ok(Self { compressor, quality })
    }

    /// Encode RGBA8 pixel data to JPEG bytes.
    /// `rgba` must be `width * height * 4` bytes.
    pub fn encode(&mut self, rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
        self.compressor.set_quality(self.quality)
            .map_err(|e| format!("Failed to set quality: {e}"))?;

        let image = Image {
            pixels: rgba,
            width: width as usize,
            pitch: width as usize * 4,
            height: height as usize,
            format: TjPixelFormat::RGBA,
        };

        self.compressor.compress_to_vec(image)
            .map_err(|e| format!("JPEG encode error: {e}"))
    }
}
