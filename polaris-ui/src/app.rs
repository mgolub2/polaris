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

    // UI state
    show_sidebar: bool,
}

impl PolarisApp {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        // Pure dark theme — Hasselblad-inspired
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_gray(10);
        visuals.window_fill = egui::Color32::from_gray(10);
        visuals.extreme_bg_color = egui::Color32::BLACK;
        visuals.faint_bg_color = egui::Color32::from_gray(18);
        visuals.selection.bg_fill = egui::Color32::from_rgb(40, 100, 180);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(50, 110, 190);
        visuals.widgets.noninteractive.bg_fill = egui::Color32::from_gray(20);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_gray(28);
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
            show_sidebar: true,
        }
    }
}

impl eframe::App for PolarisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Sync view mode to processing thread (cheap AtomicU8 store)
        if let Some(p) = &self.pipeline {
            p.set_view_mode(self.viewport.view_mode);
        }

        // Poll for new processed frames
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

        // Upload pre-rendered RGB to texture (cheap — no processing)
        if got_new {
            if let Some(p) = &self.pipeline {
                if let Some(pf) = p.latest_processed() {
                    self.viewport.update_texture_rgb(ctx, &pf.rgb, pf.width, pf.height);
                }
            }
        }

        // Request continuous repaint while streaming
        let is_streaming = self.pipeline.as_ref().is_some_and(|p| p.is_streaming());
        if is_streaming {
            ctx.request_repaint();
        }

        // --- Floating top HUD bar ---
        egui::TopBottomPanel::top("hud_top")
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(180))
                    .inner_margin(egui::Margin::symmetric(12, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Toggle sidebar button
                    let icon = if self.show_sidebar { "<<" } else { ">>" };
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(icon)
                                    .color(egui::Color32::WHITE)
                                    .size(14.0),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        self.show_sidebar = !self.show_sidebar;
                    }

                    ui.separator();

                    // Title
                    ui.label(
                        egui::RichText::new("POLARIS")
                            .color(egui::Color32::WHITE)
                            .size(14.0)
                            .strong(),
                    );

                    ui.separator();

                    if is_streaming {
                        if let Some(p) = &self.pipeline {
                            if let Some(pf) = p.latest_processed() {
                                // FPS
                                ui.label(
                                    egui::RichText::new(format!("{:.1} fps", self.fps))
                                        .color(egui::Color32::WHITE)
                                        .size(14.0),
                                );
                                ui.separator();

                                // Resolution + format (source dimensions)
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}x{} {}",
                                        pf.source_width,
                                        pf.source_height,
                                        pf.pixel_format.display_name()
                                    ))
                                    .color(egui::Color32::from_gray(200))
                                    .size(14.0),
                                );
                                ui.separator();

                                // Frame ID
                                ui.label(
                                    egui::RichText::new(format!("#{}", pf.frame_id))
                                        .color(egui::Color32::from_gray(160))
                                        .size(14.0),
                                );
                            }
                        }
                    } else if self.pipeline.as_ref().is_some_and(|p| p.is_connected()) {
                        ui.label(
                            egui::RichText::new("CONNECTED")
                                .color(egui::Color32::from_rgb(100, 200, 100))
                                .size(14.0),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("NO CAMERA")
                                .color(egui::Color32::from_gray(120))
                                .size(14.0),
                        );
                    }

                    // View mode on the right
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(self.viewport.view_mode.label())
                                .color(egui::Color32::from_rgb(100, 180, 255))
                                .size(14.0),
                        );
                    });
                });
            });

        // --- Floating bottom HUD bar (exposure/gain/fps values) ---
        egui::TopBottomPanel::bottom("hud_bottom")
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(180))
                    .inner_margin(egui::Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if let Some(p) = &mut self.pipeline {
                        if let Ok(params) = p.get_params() {
                            // Exposure
                            let exp_text = if params.exposure_us >= 1000.0 {
                                format!("{:.1}ms", params.exposure_us / 1000.0)
                            } else {
                                format!("{:.0}us", params.exposure_us)
                            };
                            ui.label(
                                egui::RichText::new(exp_text)
                                    .color(egui::Color32::WHITE)
                                    .size(18.0)
                                    .strong(),
                            );

                            ui.add_space(24.0);

                            // Gain
                            ui.label(
                                egui::RichText::new(format!("{:.1}dB", params.gain_db))
                                    .color(egui::Color32::WHITE)
                                    .size(18.0)
                                    .strong(),
                            );

                            ui.add_space(24.0);

                            // Frame rate
                            ui.label(
                                egui::RichText::new(format!("{:.1}fps", params.frame_rate))
                                    .color(egui::Color32::WHITE)
                                    .size(18.0)
                                    .strong(),
                            );
                        }
                    }

                    // View mode selector on the right
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        for mode in ViewMode::ALL.iter().rev() {
                            let is_selected = self.viewport.view_mode == *mode;
                            let color = if is_selected {
                                egui::Color32::from_rgb(100, 180, 255)
                            } else {
                                egui::Color32::from_gray(120)
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(mode.label())
                                            .color(color)
                                            .size(11.0),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                self.viewport.view_mode = *mode;
                            }
                        }
                    });
                });
            });

        // --- Optional sidebar (controls) ---
        if self.show_sidebar {
            egui::SidePanel::left("sidebar")
                .default_width(260.0)
                .resizable(true)
                .frame(
                    egui::Frame::new()
                        .fill(egui::Color32::from_gray(14))
                        .inner_margin(egui::Margin::same(8)),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.connection.ui(ui, &mut self.pipeline);
                        self.controls.ui(ui, &mut self.pipeline);
                    });
                });
        }

        // --- Central viewport (pure black background, image fills space) ---
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::BLACK)
                    .inner_margin(egui::Margin::ZERO),
            )
            .show(ctx, |ui| {
                self.viewport.ui(ui);
            });
    }
}
