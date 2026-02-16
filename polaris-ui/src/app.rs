use std::time::Instant;

use eframe::egui;

use crate::connection::ConnectionPanel;
use crate::controls::ControlsPanel;
use crate::pipeline::FramePipeline;
use crate::viewport::{ViewMode, Viewport};

pub struct PolarisApp {
    pipeline: Option<FramePipeline>,
    connection: ConnectionPanel,
    controls: ControlsPanel,
    viewport: Viewport,

    // FPS tracking
    fps: f64,
    frame_count: u64,
    fps_timer: Instant,
}

impl PolarisApp {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        // Dark theme with custom accent colors
        let mut visuals = egui::Visuals::dark();
        visuals.selection.bg_fill = egui::Color32::from_rgb(40, 100, 180);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(50, 110, 190);
        visuals.window_shadow = egui::epaint::Shadow::NONE;
        cc.egui_ctx.set_visuals(visuals);

        let mut style = (*cc.egui_ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(8.0, 4.0);
        cc.egui_ctx.set_style(style);

        Self {
            pipeline: None,
            connection: ConnectionPanel::new(),
            controls: ControlsPanel::new(),
            viewport: Viewport::new(),
            fps: 0.0,
            frame_count: 0,
            fps_timer: Instant::now(),
        }
    }
}

impl eframe::App for PolarisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Poll for new frames
        let got_new = if let Some(p) = &mut self.pipeline {
            p.poll()
        } else {
            false
        };

        if got_new {
            self.frame_count += 1;
        }

        // Update FPS counter every second
        let elapsed = self.fps_timer.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.fps = self.frame_count as f64 / elapsed;
            self.frame_count = 0;
            self.fps_timer = Instant::now();
        }

        // Update viewport texture if we have a new frame
        if got_new {
            if let Some(p) = &self.pipeline {
                if let Some(frame) = p.latest_frame() {
                    self.viewport.update_texture(ctx, frame);
                }
            }
        }

        // Request continuous repaint while streaming
        if self.pipeline.as_ref().is_some_and(|p| p.is_streaming()) {
            ctx.request_repaint();
        }

        // --- Top bar ---
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Polaris");
                ui.separator();

                if let Some(p) = &self.pipeline {
                    if p.is_streaming() {
                        ui.label(format!("FPS: {:.1}", self.fps));
                        ui.separator();
                        if let Some(frame) = p.latest_frame() {
                            ui.label(format!(
                                "{}x{} {}",
                                frame.width,
                                frame.height,
                                frame.pixel_format.display_name()
                            ));
                            ui.separator();
                            ui.label(format!("Frame #{}", frame.frame_id));
                        }
                    } else if p.is_connected() {
                        ui.label("Connected");
                    }
                } else {
                    ui.label("No camera");
                }
            });
        });

        // --- Left sidebar ---
        egui::SidePanel::left("sidebar")
            .default_width(260.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.connection.ui(ui, &mut self.pipeline);
                    self.controls.ui(ui, &mut self.pipeline);

                    // View mode selector
                    if self.pipeline.as_ref().is_some_and(|p| p.is_connected()) {
                        ui.add_space(8.0);
                        ui.heading("View Mode");
                        ui.separator();
                        for mode in ViewMode::ALL {
                            ui.radio_value(
                                &mut self.viewport.view_mode,
                                *mode,
                                mode.label(),
                            );
                        }
                    }
                });
            });

        // --- Central viewport ---
        egui::CentralPanel::default().show(ctx, |ui| {
            self.viewport.ui(ui);
        });
    }
}
