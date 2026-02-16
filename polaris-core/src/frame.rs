use crate::pixel_format::PixelFormat;

#[derive(Debug, Clone)]
pub struct Frame {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub pixel_format: PixelFormat,
    pub timestamp_ns: u64,
    pub frame_id: u64,
}

impl Frame {
    pub fn new(
        data: Vec<u8>,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        timestamp_ns: u64,
        frame_id: u64,
    ) -> Self {
        Self {
            data,
            width,
            height,
            pixel_format,
            timestamp_ns,
            frame_id,
        }
    }

    /// Expected buffer size in bytes for this frame's dimensions and pixel format.
    pub fn expected_size(&self) -> usize {
        self.width as usize * self.height as usize * self.pixel_format.bytes_per_pixel()
    }

    /// Read a single sample at (x, y) as u16 (8-bit values are zero-extended).
    pub fn sample_u16(&self, x: u32, y: u32) -> u16 {
        let bpp = self.pixel_format.bytes_per_pixel();
        let idx = (y as usize * self.width as usize + x as usize) * bpp;
        match bpp {
            1 => self.data[idx] as u16,
            2 => u16::from_le_bytes([self.data[idx], self.data[idx + 1]]),
            3 => self.data[idx] as u16, // RGB8: returns R channel
            _ => 0,
        }
    }
}
