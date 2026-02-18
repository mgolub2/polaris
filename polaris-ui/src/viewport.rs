use eframe::egui;

use polaris_core::convert::frame_to_rgb8_into;
use polaris_core::frame::Frame;
use polaris_polarization::colormap;
use polaris_polarization::extract::{extract_channels_into, PolarizationChannels};
use polaris_polarization::stokes::{compute_stokes_into, StokesResult};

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

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Raw => 0,
            Self::Intensity => 1,
            Self::Pol0 => 2,
            Self::Pol45 => 3,
            Self::Pol90 => 4,
            Self::Pol135 => 5,
            Self::AoLP => 6,
            Self::DoLP => 7,
            Self::QuadView => 8,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Raw,
            1 => Self::Intensity,
            2 => Self::Pol0,
            3 => Self::Pol45,
            4 => Self::Pol90,
            5 => Self::Pol135,
            6 => Self::AoLP,
            7 => Self::DoLP,
            _ => Self::QuadView,
        }
    }
}

/// Render a frame into an RGB8 buffer according to the given view mode,
/// reusing intermediate buffers to avoid allocation.
/// Returns `Some((output_width, output_height))` on success, writing RGB data into `rgb_buf`.
pub fn render_frame_into(
    frame: &Frame,
    mode: ViewMode,
    channels: &mut PolarizationChannels,
    stokes: &mut StokesResult,
    rgb_buf: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    if !frame.pixel_format.is_polarized() || mode == ViewMode::Raw {
        return frame_to_rgb8_into(frame, rgb_buf).ok();
    }

    extract_channels_into(frame, channels).ok()?;
    compute_stokes_into(channels, stokes);
    let w = channels.width;
    let h = channels.height;

    match mode {
        ViewMode::Raw => unreachable!(),
        ViewMode::Intensity => {
            colormap::intensity_map_to_rgb8_into(&stokes.s0, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::Pol0 => {
            colormap::channel_to_rgb8_into(&channels.i_0, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::Pol45 => {
            colormap::channel_to_rgb8_into(&channels.i_45, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::Pol90 => {
            colormap::channel_to_rgb8_into(&channels.i_90, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::Pol135 => {
            colormap::channel_to_rgb8_into(&channels.i_135, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::AoLP => {
            colormap::aolp_map_to_rgb8_into(&stokes.aolp, &stokes.dolp, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::DoLP => {
            colormap::dolp_map_to_rgb8_into(&stokes.dolp, w, h, rgb_buf);
            Some((w, h))
        }
        ViewMode::QuadView => Some(render_quad_view_into(channels, rgb_buf)),
    }
}

/// 2x2 grid: top-left=0°, top-right=45°, bottom-left=90°, bottom-right=135°
fn render_quad_view_into(
    channels: &PolarizationChannels,
    out: &mut Vec<u8>,
) -> (u32, u32) {
    let cw = channels.width as usize;
    let ch = channels.height as usize;
    let out_w = cw * 2;
    let out_h = ch * 2;

    out.clear();
    out.resize(out_w * out_h * 3, 0);

    let panels: [&Vec<f32>; 4] = [
        &channels.i_0,
        &channels.i_45,
        &channels.i_90,
        &channels.i_135,
    ];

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
                out[out_idx] = v;
                out[out_idx + 1] = v;
                out[out_idx + 2] = v;
            }
        }
    }

    (out_w as u32, out_h as u32)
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

    /// Upload pre-rendered Color32 pixels as the viewport texture (zero-copy move).
    pub fn update_texture(&mut self, ctx: &egui::Context, pixels: Vec<egui::Color32>, width: u32, height: u32) {
        let image = egui::ColorImage {
            size: [width as usize, height as usize],
            pixels,
        };
        match &mut self.texture {
            Some(tex) => tex.set(image, egui::TextureOptions::NEAREST),
            None => {
                self.texture = Some(ctx.load_texture("viewport", image, egui::TextureOptions::NEAREST));
            }
        }
    }

    pub fn ui_with_zoom(&self, ui: &mut egui::Ui, zoom: f32, pan: egui::Vec2) {
        if let Some(tex) = &self.texture {
            let available = ui.available_size();
            let tex_size = tex.size_vec2();
            let base_scale = (available.x / tex_size.x).min(available.y / tex_size.y);
            let scale = base_scale * zoom;
            let display_size = tex_size * scale;
            let center = ui.min_rect().min + available * 0.5;
            let top_left = center - display_size * 0.5 + pan;
            let rect = egui::Rect::from_min_size(top_left, display_size);
            let clip = ui.clip_rect();
            ui.set_clip_rect(clip.intersect(ui.min_rect()));
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rect), |ui| {
                ui.image(egui::load::SizedTexture::new(tex.id(), display_size));
            });
            ui.set_clip_rect(clip);
        } else {
            self.ui(ui);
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
}
