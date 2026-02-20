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
        Ok(Self {
            width,
            height,
            bpp,
            frame_count,
        })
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
        return Err(format!(
            "Frame index {index} out of range (count={})",
            header.frame_count
        ));
    }
    let offset = HEADER_SIZE + (index as usize) * header.frame_total_size();
    let end = offset + header.frame_total_size();
    if end > data.len() {
        return Err(format!("Frame {index} extends beyond file"));
    }
    let timestamp_ns = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
    let frame_id = u64::from_le_bytes(data[offset + 8..offset + 16].try_into().unwrap());
    let pixel_data = data[offset + FRAME_HEADER_SIZE..end].to_vec();
    Ok(Frame::new(
        pixel_data,
        header.width,
        header.height,
        header.pixel_format(),
        timestamp_ns,
        frame_id,
    ))
}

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
            let fill = (i & 0xFF) as u8;
            data.extend(vec![fill; frame_data_size]); // pixel data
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
