use polaris_core::frame::Frame;
use polaris_polarization::colormap;
use polaris_polarization::extract;
use polaris_polarization::stokes;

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

    // extract_channels -> compute_stokes -> colormap
    let channels = match extract::extract_channels(frame) {
        Ok(ch) => ch,
        Err(_) => return render_raw(frame),
    };
    let stokes_result = stokes::compute_stokes(&channels);
    let w = channels.width;
    let h = channels.height;

    let rgb = match mode {
        ViewMode::Intensity => colormap::intensity_map_to_rgb8(&stokes_result.s0, w, h),
        ViewMode::Pol0 => colormap::channel_to_rgb8(&channels.i_0, w, h),
        ViewMode::Pol45 => colormap::channel_to_rgb8(&channels.i_45, w, h),
        ViewMode::Pol90 => colormap::channel_to_rgb8(&channels.i_90, w, h),
        ViewMode::Pol135 => colormap::channel_to_rgb8(&channels.i_135, w, h),
        ViewMode::AoLP => colormap::aolp_map_to_rgb8(&stokes_result.aolp, &stokes_result.dolp, w, h),
        ViewMode::DoLP => colormap::dolp_map_to_rgb8(&stokes_result.dolp, w, h),
        ViewMode::Raw => unreachable!(),
    };

    let rgba = rgb_to_rgba(&rgb);
    (rgba, w, h)
}

/// Render a frame to RGBA8 pixels in the given view mode.
/// Convenience wrapper that returns only the pixel data.
pub fn render_frame(frame: &Frame, mode: ViewMode) -> Vec<u8> {
    render_frame_sized(frame, mode).0
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use polaris_core::frame::Frame;
    use polaris_core::pixel_format::PixelFormat;

    fn make_polarized_frame() -> Frame {
        // 4x4 PolarizedMono8 frame
        // IMX250MZR: (0,0)=90deg, (1,0)=45deg, (0,1)=135deg, (1,1)=0deg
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
