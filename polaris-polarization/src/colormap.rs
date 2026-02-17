/// Convert AoLP (in radians, [0, pi)) to an RGB color using HSV color wheel.
/// Maps the full [0, pi) range to [0, 360) degrees of hue.
pub fn aolp_to_rgb(aolp: f32, dolp: f32) -> (u8, u8, u8) {
    let hue = (aolp / std::f32::consts::PI) * 360.0;
    let saturation = dolp.clamp(0.0, 1.0);
    let value = 1.0;
    hsv_to_rgb(hue, saturation, value)
}

/// Convert DoLP ([0, 1]) to grayscale RGB.
pub fn dolp_to_rgb(dolp: f32) -> (u8, u8, u8) {
    let v = (dolp.clamp(0.0, 1.0) * 255.0) as u8;
    (v, v, v)
}

/// Convert normalized intensity ([0, 1]) to auto-scaled grayscale RGB.
pub fn intensity_to_rgb(intensity: f32, max_intensity: f32) -> (u8, u8, u8) {
    let scale = if max_intensity > 1e-6 {
        1.0 / max_intensity
    } else {
        1.0
    };
    let v = (intensity * scale * 255.0).clamp(0.0, 255.0) as u8;
    (v, v, v)
}

/// Render an AoLP map to an RGB8 buffer, modulated by DoLP for saturation.
pub fn aolp_map_to_rgb8(aolp: &[f32], dolp: &[f32], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    aolp_map_to_rgb8_into(aolp, dolp, width, height, &mut out);
    out
}

/// Like `aolp_map_to_rgb8`, but reuses the output buffer.
pub fn aolp_map_to_rgb8_into(aolp: &[f32], dolp: &[f32], width: u32, height: u32, out: &mut Vec<u8>) {
    let n = (width * height) as usize;
    out.clear();
    out.reserve(n * 3);
    for i in 0..n {
        let (r, g, b) = aolp_to_rgb(aolp[i], dolp[i]);
        out.push(r);
        out.push(g);
        out.push(b);
    }
}

/// Render a DoLP map to an RGB8 buffer.
pub fn dolp_map_to_rgb8(dolp: &[f32], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    dolp_map_to_rgb8_into(dolp, width, height, &mut out);
    out
}

/// Like `dolp_map_to_rgb8`, but reuses the output buffer.
pub fn dolp_map_to_rgb8_into(dolp: &[f32], width: u32, height: u32, out: &mut Vec<u8>) {
    let n = (width * height) as usize;
    out.clear();
    out.reserve(n * 3);
    for i in 0..n {
        let (r, g, b) = dolp_to_rgb(dolp[i]);
        out.push(r);
        out.push(g);
        out.push(b);
    }
}

/// Render an intensity (S0) map to an auto-scaled RGB8 buffer.
pub fn intensity_map_to_rgb8(s0: &[f32], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    intensity_map_to_rgb8_into(s0, width, height, &mut out);
    out
}

/// Like `intensity_map_to_rgb8`, but reuses the output buffer.
pub fn intensity_map_to_rgb8_into(s0: &[f32], width: u32, height: u32, out: &mut Vec<u8>) {
    let n = (width * height) as usize;
    let max_val = s0.iter().cloned().fold(0.0f32, f32::max);
    out.clear();
    out.reserve(n * 3);
    for i in 0..n {
        let (r, g, b) = intensity_to_rgb(s0[i], max_val);
        out.push(r);
        out.push(g);
        out.push(b);
    }
}

/// Render a single polarization channel to an auto-scaled RGB8 buffer.
pub fn channel_to_rgb8(channel: &[f32], width: u32, height: u32) -> Vec<u8> {
    intensity_map_to_rgb8(channel, width, height)
}

/// Like `channel_to_rgb8`, but reuses the output buffer.
pub fn channel_to_rgb8_into(channel: &[f32], width: u32, height: u32, out: &mut Vec<u8>) {
    intensity_map_to_rgb8_into(channel, width, height, out);
}

/// HSV to RGB conversion. H in [0, 360), S and V in [0, 1].
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let h = h % 360.0;
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;

    let (r1, g1, b1) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    (
        ((r1 + m) * 255.0) as u8,
        ((g1 + m) * 255.0) as u8,
        ((b1 + m) * 255.0) as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aolp_0_is_red() {
        let (r, g, _b) = aolp_to_rgb(0.0, 1.0);
        assert!(r > 200, "Red channel should be high for AoLP=0: r={r}");
        assert!(g < 50, "Green should be low for AoLP=0: g={g}");
    }

    #[test]
    fn test_aolp_quarter_pi_is_greenish() {
        // pi/4 maps to hue = 90deg -> green-ish
        let (_r, g, _b) = aolp_to_rgb(std::f32::consts::FRAC_PI_4, 1.0);
        assert!(g > 200, "Green should be high for AoLP=pi/4: g={g}");
    }

    #[test]
    fn test_aolp_half_pi_is_cyan() {
        // pi/2 maps to hue = 180deg -> cyan
        let (r, g, b) = aolp_to_rgb(std::f32::consts::FRAC_PI_2, 1.0);
        assert!(g > 200, "Green should be high for AoLP=pi/2: g={g}");
        assert!(b > 200, "Blue should be high for AoLP=pi/2: b={b}");
        assert!(r < 50, "Red should be low for AoLP=pi/2: r={r}");
    }

    #[test]
    fn test_dolp_zero_is_black() {
        let (r, g, b) = dolp_to_rgb(0.0);
        assert_eq!(r, 0);
        assert_eq!(g, 0);
        assert_eq!(b, 0);
    }

    #[test]
    fn test_dolp_one_is_white() {
        let (r, g, b) = dolp_to_rgb(1.0);
        assert_eq!(r, 255);
        assert_eq!(g, 255);
        assert_eq!(b, 255);
    }

    #[test]
    fn test_unpolarized_aolp_is_white() {
        // DoLP=0 means saturation=0 -> white regardless of hue
        let (r, g, b) = aolp_to_rgb(0.5, 0.0);
        assert_eq!(r, 255);
        assert_eq!(g, 255);
        assert_eq!(b, 255);
    }
}
