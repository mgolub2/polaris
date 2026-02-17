use eframe::egui;

use polaris_core::backend::{CameraParams, RESOLUTION_PRESETS};
use polaris_core::pixel_format::PixelFormat;

use crate::pipeline::FramePipeline;

pub struct ControlsPanel {
    pub exposure_us: f64,
    pub gain_db: f64,
    pub frame_rate: f64,
    pub selected_format: PixelFormat,
    pub selected_resolution: (u32, u32),
    params_loaded: bool,
}

impl ControlsPanel {
    pub fn new() -> Self {
        Self {
            exposure_us: 10000.0,
            gain_db: 0.0,
            frame_rate: 30.0,
            selected_format: PixelFormat::PolarizedMono8,
            selected_resolution: (2448, 2048),
            params_loaded: false,
        }
    }

    pub fn load_params(&mut self, params: &CameraParams) {
        self.exposure_us = params.exposure_us;
        self.gain_db = params.gain_db;
        self.frame_rate = params.frame_rate;
        self.selected_format = params.pixel_format;
        self.selected_resolution = (params.width, params.height);
        self.params_loaded = true;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, pipeline: &mut Option<FramePipeline>) {
        let Some(p) = pipeline.as_mut() else {
            return;
        };
        if !p.is_connected() {
            return;
        }

        // Load initial params
        if !self.params_loaded {
            if let Ok(params) = p.get_params() {
                self.load_params(&params);
            }
        }

        let params = match p.get_params() {
            Ok(params) => params,
            Err(_) => return,
        };

        ui.add_space(8.0);
        ui.heading("Camera Controls");
        ui.separator();

        // Exposure slider
        ui.label("Exposure (μs):");
        let exp_slider = egui::Slider::new(
            &mut self.exposure_us,
            params.exposure_range.0..=params.exposure_range.1,
        )
        .logarithmic(true)
        .clamping(egui::SliderClamping::Always);
        if ui.add(exp_slider).changed() {
            let _ = p.set_exposure(self.exposure_us);
        }

        ui.add_space(4.0);

        // Gain slider
        ui.label("Gain (dB):");
        let gain_slider = egui::Slider::new(
            &mut self.gain_db,
            params.gain_range.0..=params.gain_range.1,
        )
        .clamping(egui::SliderClamping::Always);
        if ui.add(gain_slider).changed() {
            let _ = p.set_gain(self.gain_db);
        }

        ui.add_space(4.0);

        // Frame rate slider
        ui.label("Frame Rate (fps):");
        let fps_slider = egui::Slider::new(
            &mut self.frame_rate,
            params.frame_rate_range.0..=params.frame_rate_range.1,
        )
        .clamping(egui::SliderClamping::Always);
        if ui.add(fps_slider).changed() {
            let _ = p.set_frame_rate(self.frame_rate);
        }

        ui.add_space(4.0);

        // Pixel format combo
        let is_streaming = p.is_streaming();
        ui.horizontal(|ui| {
            ui.label("Pixel Format:");
            ui.add_enabled_ui(!is_streaming, |ui| {
                egui::ComboBox::from_id_salt("pixel_format")
                    .selected_text(self.selected_format.display_name())
                    .show_ui(ui, |ui| {
                        for fmt in &params.available_formats {
                            if ui
                                .selectable_value(
                                    &mut self.selected_format,
                                    *fmt,
                                    fmt.display_name(),
                                )
                                .changed()
                            {
                                let _ = p.set_pixel_format(*fmt);
                            }
                        }
                    });
            });
        });

        ui.add_space(4.0);

        // Resolution combo
        let current_label = RESOLUTION_PRESETS
            .iter()
            .find(|(w, h, _)| *w == self.selected_resolution.0 && *h == self.selected_resolution.1)
            .map(|(_, _, label)| *label)
            .unwrap_or("Custom");
        ui.horizontal(|ui| {
            ui.label("Resolution:");
            ui.add_enabled_ui(!is_streaming, |ui| {
                egui::ComboBox::from_id_salt("resolution")
                    .selected_text(current_label)
                    .show_ui(ui, |ui| {
                        for &(w, h, label) in RESOLUTION_PRESETS {
                            if ui
                                .selectable_value(
                                    &mut self.selected_resolution,
                                    (w, h),
                                    label,
                                )
                                .changed()
                            {
                                let _ = p.set_resolution(w, h);
                            }
                        }
                    });
            });
        });
    }
}
