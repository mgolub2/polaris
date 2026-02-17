use crate::error::Result;
use crate::frame::Frame;
use crate::pixel_format::PixelFormat;

/// Like `frame_to_rgb8`, but reuses the output buffer to avoid allocation.
/// Returns (output_width, output_height).
pub fn frame_to_rgb8_into(frame: &Frame, out: &mut Vec<u8>) -> Result<(u32, u32)> {
    match frame.pixel_format {
        PixelFormat::Mono8 => {
            mono8_to_rgb8_into(&frame.data, frame.width, frame.height, out);
            Ok((frame.width, frame.height))
        }
        PixelFormat::PolarizedMono8 => {
            polarized8_to_intensity_rgb8_into(&frame.data, frame.width, frame.height, out);
            Ok((frame.width / 2, frame.height / 2))
        }
        _ => {
            // Fallback for less common formats: allocate and swap
            let (rgb, w, h) = frame_to_rgb8(frame)?;
            *out = rgb;
            Ok((w, h))
        }
    }
}

/// Convert any supported frame to an RGB8 buffer suitable for display.
/// Returns (rgb_data, width, height).
pub fn frame_to_rgb8(frame: &Frame) -> Result<(Vec<u8>, u32, u32)> {
    match frame.pixel_format {
        PixelFormat::Mono8 => Ok(mono8_to_rgb8(&frame.data, frame.width, frame.height)),
        PixelFormat::Mono12 | PixelFormat::Mono16 => {
            Ok(mono16_to_rgb8(&frame.data, frame.width, frame.height, frame.pixel_format.max_value()))
        }
        PixelFormat::RGB8 => Ok((frame.data.clone(), frame.width, frame.height)),
        PixelFormat::BayerRG8 => Ok(bayer_rg8_to_rgb8(&frame.data, frame.width, frame.height)),
        PixelFormat::BayerRG12 | PixelFormat::BayerRG16 => {
            Ok(bayer_rg16_to_rgb8(&frame.data, frame.width, frame.height, frame.pixel_format.max_value()))
        }
        PixelFormat::PolarizedMono8 => {
            Ok(polarized8_to_intensity_rgb8(&frame.data, frame.width, frame.height))
        }
        PixelFormat::PolarizedMono12 | PixelFormat::PolarizedMono16 => {
            Ok(polarized16_to_intensity_rgb8(&frame.data, frame.width, frame.height, frame.pixel_format.max_value()))
        }
    }
}

fn mono8_to_rgb8(data: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let mut out = Vec::new();
    mono8_to_rgb8_into(data, width, height, &mut out);
    (out, width, height)
}

fn mono8_to_rgb8_into(data: &[u8], width: u32, height: u32, out: &mut Vec<u8>) {
    let npix = (width * height) as usize;
    out.clear();
    out.reserve(npix * 3);
    for &v in &data[..npix] {
        out.push(v);
        out.push(v);
        out.push(v);
    }
}

fn mono16_to_rgb8(data: &[u8], width: u32, height: u32, max_val: u16) -> (Vec<u8>, u32, u32) {
    let npix = (width * height) as usize;
    let scale = 255.0 / max_val as f32;
    let mut rgb = Vec::with_capacity(npix * 3);
    for i in 0..npix {
        let v = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
        let g = (v as f32 * scale).min(255.0) as u8;
        rgb.push(g);
        rgb.push(g);
        rgb.push(g);
    }
    (rgb, width, height)
}

/// Simple nearest-neighbor Bayer RG8 demosaic.
pub fn bayer_rg8_to_rgb8(data: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let w = width as usize;
    let h = height as usize;
    let mut rgb = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            // RG/GB Bayer pattern
            let idx = y * w + x;
            let oidx = idx * 3;
            let (r, g, b) = match (x % 2, y % 2) {
                (0, 0) => {
                    // R pixel
                    let r = data[idx];
                    let g = neighbor_avg_u8(data, w, h, x, y, &[(1, 0), (0, 1)]);
                    let b = neighbor_avg_u8(data, w, h, x, y, &[(1, 1)]);
                    (r, g, b)
                }
                (1, 0) => {
                    // G pixel (R row)
                    let r = neighbor_avg_u8(data, w, h, x, y, &[(-1i32 as usize, 0)]);
                    let g = data[idx];
                    let b = neighbor_avg_u8(data, w, h, x, y, &[(0, 1)]);
                    (r, g, b)
                }
                (0, 1) => {
                    // G pixel (B row)
                    let r = neighbor_avg_u8(data, w, h, x, y, &[(0, -1i32 as usize)]);
                    let g = data[idx];
                    let b = neighbor_avg_u8(data, w, h, x, y, &[(1, 0)]);
                    (r, g, b)
                }
                _ => {
                    // B pixel
                    let r = neighbor_avg_u8(data, w, h, x, y, &[(-1i32 as usize, -1i32 as usize)]);
                    let g = neighbor_avg_u8(data, w, h, x, y, &[(-1i32 as usize, 0), (0, -1i32 as usize)]);
                    let b = data[idx];
                    (r, g, b)
                }
            };
            rgb[oidx] = r;
            rgb[oidx + 1] = g;
            rgb[oidx + 2] = b;
        }
    }
    (rgb, width, height)
}

fn neighbor_avg_u8(data: &[u8], w: usize, h: usize, x: usize, y: usize, offsets: &[(usize, usize)]) -> u8 {
    let mut sum = 0u32;
    let mut count = 0u32;
    for &(dx, dy) in offsets {
        let nx = x.wrapping_add(dx);
        let ny = y.wrapping_add(dy);
        if nx < w && ny < h {
            sum += data[ny * w + nx] as u32;
            count += 1;
        }
    }
    if count > 0 { (sum / count) as u8 } else { 0 }
}

/// Simple nearest-neighbor Bayer RG 16-bit demosaic.
fn bayer_rg16_to_rgb8(data: &[u8], width: u32, height: u32, max_val: u16) -> (Vec<u8>, u32, u32) {
    let w = width as usize;
    let h = height as usize;
    let scale = 255.0 / max_val as f32;
    let mut rgb = vec![0u8; w * h * 3];

    let sample = |x: usize, y: usize| -> u16 {
        if x < w && y < h {
            let idx = (y * w + x) * 2;
            u16::from_le_bytes([data[idx], data[idx + 1]])
        } else {
            0
        }
    };

    for y in 0..h {
        for x in 0..w {
            let oidx = (y * w + x) * 3;
            let (r, g, b) = match (x % 2, y % 2) {
                (0, 0) => (sample(x, y), sample(x + 1, y), sample(x + 1, y + 1)),
                (1, 0) => (sample(x.wrapping_sub(1), y), sample(x, y), sample(x, y + 1)),
                (0, 1) => (sample(x, y.wrapping_sub(1)), sample(x, y), sample(x + 1, y)),
                _ => (sample(x.wrapping_sub(1), y.wrapping_sub(1)), sample(x.wrapping_sub(1), y), sample(x, y)),
            };
            rgb[oidx] = (r as f32 * scale).min(255.0) as u8;
            rgb[oidx + 1] = (g as f32 * scale).min(255.0) as u8;
            rgb[oidx + 2] = (b as f32 * scale).min(255.0) as u8;
        }
    }
    (rgb, width, height)
}

/// Polarized quad-Bayer 8-bit -> intensity (S0) as RGB8 grayscale.
fn polarized8_to_intensity_rgb8(data: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let mut out = Vec::new();
    polarized8_to_intensity_rgb8_into(data, width, height, &mut out);
    let hw = width as usize / 2;
    let hh = height as usize / 2;
    (out, hw as u32, hh as u32)
}

fn polarized8_to_intensity_rgb8_into(data: &[u8], width: u32, height: u32, out: &mut Vec<u8>) {
    let hw = width as usize / 2;
    let hh = height as usize / 2;
    let w = width as usize;
    out.clear();
    out.reserve(hw * hh * 3);

    for sy in 0..hh {
        for sx in 0..hw {
            let y = sy * 2;
            let x = sx * 2;
            let p00 = data[y * w + x] as u32;
            let p10 = data[y * w + x + 1] as u32;
            let p01 = data[(y + 1) * w + x] as u32;
            let p11 = data[(y + 1) * w + x + 1] as u32;
            let avg = ((p00 + p10 + p01 + p11) / 4) as u8;
            out.push(avg);
            out.push(avg);
            out.push(avg);
        }
    }
}

/// Polarized quad-Bayer 16-bit -> intensity (S0) as RGB8 grayscale.
fn polarized16_to_intensity_rgb8(data: &[u8], width: u32, height: u32, max_val: u16) -> (Vec<u8>, u32, u32) {
    let hw = width as usize / 2;
    let hh = height as usize / 2;
    let w = width as usize;
    let scale = 255.0 / max_val as f32;
    let mut rgb = Vec::with_capacity(hw * hh * 3);

    let sample = |x: usize, y: usize| -> u16 {
        let idx = (y * w + x) * 2;
        u16::from_le_bytes([data[idx], data[idx + 1]])
    };

    for sy in 0..hh {
        for sx in 0..hw {
            let y = sy * 2;
            let x = sx * 2;
            let avg = (sample(x, y) as f32 + sample(x + 1, y) as f32
                + sample(x, y + 1) as f32 + sample(x + 1, y + 1) as f32)
                / 4.0;
            let g = (avg * scale).min(255.0) as u8;
            rgb.push(g);
            rgb.push(g);
            rgb.push(g);
        }
    }
    (rgb, hw as u32, hh as u32)
}
