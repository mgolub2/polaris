use crate::extract::PolarizationChannels;

/// Stokes parameter results computed from polarization channels.
#[derive(Debug, Clone)]
pub struct StokesResult {
    /// Total intensity: S0 = (I_0 + I_45 + I_90 + I_135) / 2
    pub s0: Vec<f32>,
    /// S1 = I_0 - I_90
    pub s1: Vec<f32>,
    /// S2 = I_45 - I_135
    pub s2: Vec<f32>,
    /// Angle of Linear Polarization: 0.5 * atan2(S2, S1), in [0, pi)
    pub aolp: Vec<f32>,
    /// Degree of Linear Polarization: sqrt(S1^2 + S2^2) / S0, in [0, 1]
    pub dolp: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

impl StokesResult {
    /// Create an empty result struct for use with `compute_stokes_into`.
    pub fn empty() -> Self {
        Self {
            s0: Vec::new(),
            s1: Vec::new(),
            s2: Vec::new(),
            aolp: Vec::new(),
            dolp: Vec::new(),
            width: 0,
            height: 0,
        }
    }
}

/// Compute Stokes parameters from extracted polarization channels.
pub fn compute_stokes(channels: &PolarizationChannels) -> StokesResult {
    let n = channels.i_0.len();
    let mut s0 = Vec::with_capacity(n);
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut aolp = Vec::with_capacity(n);
    let mut dolp = Vec::with_capacity(n);

    for i in 0..n {
        let i0 = channels.i_0[i];
        let i45 = channels.i_45[i];
        let i90 = channels.i_90[i];
        let i135 = channels.i_135[i];

        let s0_val = (i0 + i45 + i90 + i135) / 2.0;
        let s1_val = i0 - i90;
        let s2_val = i45 - i135;

        let aolp_val = {
            let a = 0.5 * s2_val.atan2(s1_val);
            // Wrap to [0, pi)
            if a < 0.0 {
                a + std::f32::consts::PI
            } else {
                a
            }
        };

        let dolp_val = if s0_val > 1e-6 {
            ((s1_val * s1_val + s2_val * s2_val).sqrt() / s0_val).clamp(0.0, 1.0)
        } else {
            0.0
        };

        s0.push(s0_val);
        s1.push(s1_val);
        s2.push(s2_val);
        aolp.push(aolp_val);
        dolp.push(dolp_val);
    }

    StokesResult {
        s0,
        s1,
        s2,
        aolp,
        dolp,
        width: channels.width,
        height: channels.height,
    }
}

/// Like `compute_stokes`, but reuses the buffers in `out` to avoid allocation.
pub fn compute_stokes_into(channels: &PolarizationChannels, out: &mut StokesResult) {
    let n = channels.i_0.len();
    out.width = channels.width;
    out.height = channels.height;
    out.s0.clear();
    out.s1.clear();
    out.s2.clear();
    out.aolp.clear();
    out.dolp.clear();
    out.s0.reserve(n);
    out.s1.reserve(n);
    out.s2.reserve(n);
    out.aolp.reserve(n);
    out.dolp.reserve(n);

    for i in 0..n {
        let i0 = channels.i_0[i];
        let i45 = channels.i_45[i];
        let i90 = channels.i_90[i];
        let i135 = channels.i_135[i];

        let s0_val = (i0 + i45 + i90 + i135) / 2.0;
        let s1_val = i0 - i90;
        let s2_val = i45 - i135;

        let aolp_val = {
            let a = 0.5 * s2_val.atan2(s1_val);
            if a < 0.0 {
                a + std::f32::consts::PI
            } else {
                a
            }
        };

        let dolp_val = if s0_val > 1e-6 {
            ((s1_val * s1_val + s2_val * s2_val).sqrt() / s0_val).clamp(0.0, 1.0)
        } else {
            0.0
        };

        out.s0.push(s0_val);
        out.s1.push(s1_val);
        out.s2.push(s2_val);
        out.aolp.push(aolp_val);
        out.dolp.push(dolp_val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::PolarizationChannels;
    use std::f32::consts::PI;

    fn make_channels(i_0: f32, i_45: f32, i_90: f32, i_135: f32) -> PolarizationChannels {
        PolarizationChannels {
            i_0: vec![i_0],
            i_45: vec![i_45],
            i_90: vec![i_90],
            i_135: vec![i_135],
            width: 1,
            height: 1,
        }
    }

    #[test]
    fn test_unpolarized() {
        // All channels equal -> DoLP ~ 0
        let ch = make_channels(0.5, 0.5, 0.5, 0.5);
        let st = compute_stokes(&ch);
        assert!((st.s0[0] - 1.0).abs() < 0.01);
        assert!(st.dolp[0] < 0.01);
    }

    #[test]
    fn test_horizontal_polarization() {
        // Horizontal: I_0 max, I_90 min -> AoLP ~ 0
        let ch = make_channels(1.0, 0.5, 0.0, 0.5);
        let st = compute_stokes(&ch);
        assert!(st.dolp[0] > 0.8, "DoLP should be high: {}", st.dolp[0]);
        // AoLP should be near 0 (or near pi, same physical angle)
        assert!(
            st.aolp[0] < 0.1 || (PI - st.aolp[0]).abs() < 0.1,
            "AoLP should be ~0: {}",
            st.aolp[0]
        );
    }

    #[test]
    fn test_vertical_polarization() {
        // Vertical: I_90 max, I_0 min -> AoLP ~ pi/2
        let ch = make_channels(0.0, 0.5, 1.0, 0.5);
        let st = compute_stokes(&ch);
        assert!(st.dolp[0] > 0.8, "DoLP should be high: {}", st.dolp[0]);
        assert!(
            (st.aolp[0] - PI / 2.0).abs() < 0.1,
            "AoLP should be ~pi/2: {}",
            st.aolp[0]
        );
    }

    #[test]
    fn test_45deg_polarization() {
        // 45 deg: I_45 max, I_135 min -> AoLP ~ pi/4
        let ch = make_channels(0.5, 1.0, 0.5, 0.0);
        let st = compute_stokes(&ch);
        assert!(st.dolp[0] > 0.8, "DoLP should be high: {}", st.dolp[0]);
        assert!(
            (st.aolp[0] - PI / 4.0).abs() < 0.1,
            "AoLP should be ~pi/4: {}",
            st.aolp[0]
        );
    }

    #[test]
    fn test_135deg_polarization() {
        // 135 deg: I_135 max, I_45 min -> AoLP ~ 3*pi/4
        let ch = make_channels(0.5, 0.0, 0.5, 1.0);
        let st = compute_stokes(&ch);
        assert!(st.dolp[0] > 0.8, "DoLP should be high: {}", st.dolp[0]);
        assert!(
            (st.aolp[0] - 3.0 * PI / 4.0).abs() < 0.1,
            "AoLP should be ~3*pi/4: {}",
            st.aolp[0]
        );
    }

    #[test]
    fn test_stokes_s0() {
        let ch = make_channels(0.8, 0.6, 0.2, 0.4);
        let st = compute_stokes(&ch);
        let expected_s0 = (0.8 + 0.6 + 0.2 + 0.4) / 2.0;
        assert!((st.s0[0] - expected_s0).abs() < 0.001);
    }
}
