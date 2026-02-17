use eframe::egui;

use polaris_core::convert::frame_to_rgb8;
use polaris_core::frame::Frame;
use polaris_polarization::colormap;
use polaris_polarization::extract::extract_channels;
use polaris_polarization::stokes::compute_stokes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Raw,
    Intensity,
    Pol0,
    Pol45,
    Pol90,
    Pol135,
    AoLP,
    DoLP,
    QuadView,
}

impl ViewMode {
    pub const ALL: &[ViewMode] = &[
        Self::Raw,
        Self::Intensity,
        Self::Pol0,
        Self::Pol45,
        Self::Pol90,
        Self::Pol135,
        Self::AoLP,
        Self::DoLP,
        Self::QuadView,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Raw => "Raw",
            Self::Intensity => "Intensity (S0)",
            Self::Pol0 => "Pol 0°",
            Self::Pol45 => "Pol 45°",
            Self::Pol90 => "Pol 90°",
            Self::Pol135 => "Pol 135°",
            Self::AoLP => "AoLP (color)",
            Self::DoLP => "DoLP",
            Self::QuadView => "Quad View",
        }
    }

}

pub struct Viewport {
    pub view_mode: ViewMode,
    texture: Option<egui::TextureHandle>,
}

impl Viewport {
    pub fn new() -> Self {
        Self {
            view_mode: ViewMode::Raw,
            texture: None,
        }
    }

    pub fn update_texture(&mut self, ctx: &egui::Context, frame: &Frame) {
        let (rgb, w, h) = match self.render_frame(frame) {
            Some(result) => result,
            None => return,
        };

        let image = egui::ColorImage::from_rgb([w as usize, h as usize], &rgb);
        match &mut self.texture {
            Some(tex) => tex.set(image, egui::TextureOptions::NEAREST),
            None => {
                self.texture = Some(ctx.load_texture("viewport", image, egui::TextureOptions::NEAREST));
            }
        }
    }

    pub fn ui(&self, ui: &mut egui::Ui) {
        if let Some(tex) = &self.texture {
            let available = ui.available_size();
            let tex_size = tex.size_vec2();
            // Fill available space while maintaining aspect ratio (allows upscaling)
            let scale = (available.x / tex_size.x).min(available.y / tex_size.y);
            let display_size = tex_size * scale;
            // Center the image
            let pad = (available - display_size) * 0.5;
            let min = ui.min_rect().min + egui::vec2(pad.x, pad.y);
            let rect = egui::Rect::from_min_size(min, display_size);
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rect), |ui| {
                ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
            });
        } else {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("No image — connect and start streaming")
                        .color(egui::Color32::from_gray(80))
                        .size(16.0),
                );
            });
        }
    }

    fn render_frame(&self, frame: &Frame) -> Option<(Vec<u8>, u32, u32)> {
        if !frame.pixel_format.is_polarized() || self.view_mode == ViewMode::Raw {
            // Non-polarized or raw view: just convert to RGB8
            return frame_to_rgb8(frame).ok();
        }

        let channels = extract_channels(frame).ok()?;
        let stokes = compute_stokes(&channels);
        let w = channels.width;
        let h = channels.height;

        match self.view_mode {
            ViewMode::Raw => unreachable!(),
            ViewMode::Intensity => {
                Some((colormap::intensity_map_to_rgb8(&stokes.s0, w, h), w, h))
            }
            ViewMode::Pol0 => {
                Some((colormap::channel_to_rgb8(&channels.i_0, w, h), w, h))
            }
            ViewMode::Pol45 => {
                Some((colormap::channel_to_rgb8(&channels.i_45, w, h), w, h))
            }
            ViewMode::Pol90 => {
                Some((colormap::channel_to_rgb8(&channels.i_90, w, h), w, h))
            }
            ViewMode::Pol135 => {
                Some((colormap::channel_to_rgb8(&channels.i_135, w, h), w, h))
            }
            ViewMode::AoLP => {
                Some((colormap::aolp_map_to_rgb8(&stokes.aolp, &stokes.dolp, w, h), w, h))
            }
            ViewMode::DoLP => {
                Some((colormap::dolp_map_to_rgb8(&stokes.dolp, w, h), w, h))
            }
            ViewMode::QuadView => Some(self.render_quad_view(&channels)),
        }
    }

    /// 2x2 grid: top-left=0°, top-right=45°, bottom-left=90°, bottom-right=135°
    fn render_quad_view(
        &self,
        channels: &polaris_polarization::extract::PolarizationChannels,
    ) -> (Vec<u8>, u32, u32) {
        let cw = channels.width as usize;
        let ch = channels.height as usize;
        let out_w = cw * 2;
        let out_h = ch * 2;
        let mut rgb = vec![0u8; out_w * out_h * 3];

        let panels: [&Vec<f32>; 4] = [
            &channels.i_0,
            &channels.i_45,
            &channels.i_90,
            &channels.i_135,
        ];

        // Find global max for uniform scaling
        let global_max = panels
            .iter()
            .flat_map(|p| p.iter())
            .cloned()
            .fold(0.0f32, f32::max);
        let scale = if global_max > 1e-6 {
            255.0 / global_max
        } else {
            1.0
        };

        for (panel_idx, panel_data) in panels.iter().enumerate() {
            let ox = (panel_idx % 2) * cw;
            let oy = (panel_idx / 2) * ch;

            for py in 0..ch {
                for px in 0..cw {
                    let v = (panel_data[py * cw + px] * scale).clamp(0.0, 255.0) as u8;
                    let out_idx = ((oy + py) * out_w + (ox + px)) * 3;
                    rgb[out_idx] = v;
                    rgb[out_idx + 1] = v;
                    rgb[out_idx + 2] = v;
                }
            }
        }

        (rgb, out_w as u32, out_h as u32)
    }
}
