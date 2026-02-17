use polaris_core::error::{PolarisError, Result};
use polaris_core::frame::Frame;

/// Four polarization angle channels extracted from a quad-Bayer frame.
/// Each channel is half the resolution of the original frame.
#[derive(Debug, Clone)]
pub struct PolarizationChannels {
    pub i_0: Vec<f32>,
    pub i_45: Vec<f32>,
    pub i_90: Vec<f32>,
    pub i_135: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

impl PolarizationChannels {
    /// Create an empty channels struct for use with `extract_channels_into`.
    pub fn empty() -> Self {
        Self {
            i_0: Vec::new(),
            i_45: Vec::new(),
            i_90: Vec::new(),
            i_135: Vec::new(),
            width: 0,
            height: 0,
        }
    }
}

/// Extract four polarization channels from a quad-Bayer polarization frame.
///
/// IMX250MZR superpixel layout:
/// ```text
///   (0,0) = 90°   (1,0) = 45°
///   (0,1) = 135°  (1,1) = 0°
/// ```
///
/// Output images are half the resolution of the input in each dimension.
pub fn extract_channels(frame: &Frame) -> Result<PolarizationChannels> {
    if !frame.pixel_format.is_polarized() {
        return Err(PolarisError::UnsupportedPixelFormat(frame.pixel_format));
    }
    if frame.width % 2 != 0 || frame.height % 2 != 0 {
        return Err(PolarisError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }

    let w = frame.width as usize;
    let h = frame.height as usize;
    let hw = w / 2;
    let hh = h / 2;
    let npix = hw * hh;
    let max_val = frame.pixel_format.max_value() as f32;

    let mut i_0 = Vec::with_capacity(npix);
    let mut i_45 = Vec::with_capacity(npix);
    let mut i_90 = Vec::with_capacity(npix);
    let mut i_135 = Vec::with_capacity(npix);

    let sample = |x: usize, y: usize| -> f32 {
        match frame.pixel_format.bytes_per_pixel() {
            1 => frame.data[y * w + x] as f32 / max_val,
            2 => {
                let idx = (y * w + x) * 2;
                u16::from_le_bytes([frame.data[idx], frame.data[idx + 1]]) as f32 / max_val
            }
            _ => 0.0,
        }
    };

    for sy in 0..hh {
        for sx in 0..hw {
            let x = sx * 2;
            let y = sy * 2;
            // IMX250MZR layout
            i_90.push(sample(x, y));       // (0,0) = 90°
            i_45.push(sample(x + 1, y));   // (1,0) = 45°
            i_135.push(sample(x, y + 1));  // (0,1) = 135°
            i_0.push(sample(x + 1, y + 1)); // (1,1) = 0°
        }
    }

    Ok(PolarizationChannels {
        i_0,
        i_45,
        i_90,
        i_135,
        width: hw as u32,
        height: hh as u32,
    })
}

/// Like `extract_channels`, but reuses the buffers in `out` to avoid allocation.
pub fn extract_channels_into(frame: &Frame, out: &mut PolarizationChannels) -> Result<()> {
    if !frame.pixel_format.is_polarized() {
        return Err(PolarisError::UnsupportedPixelFormat(frame.pixel_format));
    }
    if frame.width % 2 != 0 || frame.height % 2 != 0 {
        return Err(PolarisError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }

    let w = frame.width as usize;
    let h = frame.height as usize;
    let hw = w / 2;
    let hh = h / 2;
    let max_val = frame.pixel_format.max_value() as f32;

    out.width = hw as u32;
    out.height = hh as u32;
    out.i_0.clear();
    out.i_45.clear();
    out.i_90.clear();
    out.i_135.clear();
    let npix = hw * hh;
    out.i_0.reserve(npix);
    out.i_45.reserve(npix);
    out.i_90.reserve(npix);
    out.i_135.reserve(npix);

    let sample = |x: usize, y: usize| -> f32 {
        match frame.pixel_format.bytes_per_pixel() {
            1 => frame.data[y * w + x] as f32 / max_val,
            2 => {
                let idx = (y * w + x) * 2;
                u16::from_le_bytes([frame.data[idx], frame.data[idx + 1]]) as f32 / max_val
            }
            _ => 0.0,
        }
    };

    for sy in 0..hh {
        for sx in 0..hw {
            let x = sx * 2;
            let y = sy * 2;
            out.i_90.push(sample(x, y));
            out.i_45.push(sample(x + 1, y));
            out.i_135.push(sample(x, y + 1));
            out.i_0.push(sample(x + 1, y + 1));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use polaris_core::pixel_format::PixelFormat;

    #[test]
    fn test_extract_channels_basic() {
        // 4x4 frame -> 2x2 output
        #[rustfmt::skip]
        let data = vec![
            // Row 0: (0,0)=90°=100, (1,0)=45°=150, (2,0)=90°=100, (3,0)=45°=150
            100, 150, 100, 150,
            // Row 1: (0,1)=135°=50, (1,1)=0°=200, (2,1)=135°=50, (3,1)=0°=200
            50, 200, 50, 200,
            // Row 2: same as row 0
            100, 150, 100, 150,
            // Row 3: same as row 1
            50, 200, 50, 200,
        ];
        let frame = Frame::new(data, 4, 4, PixelFormat::PolarizedMono8, 0, 0);
        let ch = extract_channels(&frame).unwrap();

        assert_eq!(ch.width, 2);
        assert_eq!(ch.height, 2);
        assert_eq!(ch.i_0.len(), 4);

        // All superpixels identical, so all channels uniform
        let tol = 0.01;
        for i in 0..4 {
            assert!((ch.i_0[i] - 200.0 / 255.0).abs() < tol);
            assert!((ch.i_45[i] - 150.0 / 255.0).abs() < tol);
            assert!((ch.i_90[i] - 100.0 / 255.0).abs() < tol);
            assert!((ch.i_135[i] - 50.0 / 255.0).abs() < tol);
        }
    }

    #[test]
    fn test_extract_rejects_non_polarized() {
        let frame = Frame::new(vec![0; 16], 4, 4, PixelFormat::Mono8, 0, 0);
        assert!(extract_channels(&frame).is_err());
    }
}
