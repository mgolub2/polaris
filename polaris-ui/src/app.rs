use std::time::{Duration, Instant};

use eframe::egui;

use crate::capture;
use crate::connection::ConnectionPanel;
use crate::controls::ControlsPanel;
use crate::gestures::{GestureEvent, GestureState};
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

    // Frame metadata (from latest processed frame)
    last_source_width: u32,
    last_source_height: u32,
    last_pixel_format_name: &'static str,
    last_frame_id: u64,

    // UI state
    gestures: GestureState,
    capture_flash: Option<Instant>,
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
            last_source_width: 0,
            last_source_height: 0,
            last_pixel_format_name: "",
            last_frame_id: 0,
            gestures: GestureState::new(),
            capture_flash: None,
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

        // Take the latest processed frame (moves pixels out, no clone)
        if got_new {
            if let Some(p) = &mut self.pipeline {
                if let Some(pf) = p.take_latest_processed() {
                    // Store metadata for HUD
                    self.last_source_width = pf.source_width;
                    self.last_source_height = pf.source_height;
                    self.last_pixel_format_name = pf.pixel_format.display_name();
                    self.last_frame_id = pf.frame_id;

                    // Handle single capture
                    if let Some(raw_frame) = pf.captured_frame.as_ref() {
                        capture::save_capture(raw_frame.clone(), &pf.pixels, pf.width, pf.height);
                        self.capture_flash = Some(Instant::now());
                    }

                    // Move pixels into viewport texture (zero-copy)
                    self.viewport.update_texture(ctx, pf.pixels, pf.width, pf.height);
                }
            }
        }

        // Keyboard shortcuts
        let is_streaming = self.pipeline.as_ref().is_some_and(|p| p.is_streaming());
        if is_streaming {
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Space) {
                    if let Some(p) = &self.pipeline {
                        p.request_capture();
                    }
                }
                if i.key_pressed(egui::Key::R) {
                    if let Some(p) = &self.pipeline {
                        if p.is_recording() {
                            p.stop_recording();
                        } else {
                            p.start_recording();
                        }
                    }
                }
            });
        }

        // Request repaint while streaming (with small delay to avoid 100% CPU spin)
        if is_streaming {
            ctx.request_repaint_after(Duration::from_millis(2));
        }

        let is_recording = self.pipeline.as_ref().is_some_and(|p| p.is_recording());

        // --- Floating top HUD bar ---
        if self.gestures.show_hud {
            egui::TopBottomPanel::top("hud_top")
                .frame(
                    egui::Frame::new()
                        .fill(egui::Color32::from_black_alpha(180))
                        .inner_margin(egui::Margin::symmetric(12, 6)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        // Title
                        ui.label(
                            egui::RichText::new("POLARIS")
                                .color(egui::Color32::WHITE)
                                .size(14.0)
                                .strong(),
                        );

                        ui.separator();

                        if is_streaming && self.last_source_width > 0 {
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
                                    self.last_source_width,
                                    self.last_source_height,
                                    self.last_pixel_format_name,
                                ))
                                .color(egui::Color32::from_gray(200))
                                .size(14.0),
                            );
                            ui.separator();

                            // Frame ID
                            ui.label(
                                egui::RichText::new(format!("#{}", self.last_frame_id))
                                    .color(egui::Color32::from_gray(160))
                                    .size(14.0),
                            );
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

                        // Right side: capture/record buttons + view mode
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            // View mode label
                            ui.label(
                                egui::RichText::new(self.viewport.view_mode.label())
                                    .color(egui::Color32::from_rgb(100, 180, 255))
                                    .size(14.0),
                            );

                            if is_streaming {
                                ui.separator();

                                // Capture button
                                let capture_color = if self.capture_flash.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
                                    egui::Color32::from_rgb(255, 255, 100)
                                } else {
                                    egui::Color32::WHITE
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("Capture [Space]")
                                                .color(capture_color)
                                                .size(12.0),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    if let Some(p) = &self.pipeline {
                                        p.request_capture();
                                    }
                                }

                                // REC button
                                let rec_color = if is_recording {
                                    egui::Color32::from_rgb(255, 60, 60)
                                } else {
                                    egui::Color32::WHITE
                                };
                                let rec_label = if is_recording { "REC [R]" } else { "REC [R]" };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(rec_label)
                                                .color(rec_color)
                                                .size(12.0),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    if let Some(p) = &self.pipeline {
                                        if p.is_recording() {
                                            p.stop_recording();
                                        } else {
                                            p.start_recording();
                                        }
                                    }
                                }
                            }
                        });
                    });
                });
        }

        // --- Floating bottom HUD bar (exposure/gain/fps values) ---
        if self.gestures.show_hud {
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
        }

        // --- Bottom controls drawer (replaces sidebar) ---
        if self.gestures.show_controls {
            egui::TopBottomPanel::bottom("controls_drawer")
                .frame(
                    egui::Frame::new()
                        .fill(egui::Color32::from_gray(14))
                        .inner_margin(egui::Margin::symmetric(16, 8)),
                )
                .resizable(false)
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
                let viewport_rect = ui.available_rect_before_wrap();
                let gesture_event = self.gestures.update(ui, viewport_rect);

                match gesture_event {
                    GestureEvent::SwipeLeft => {
                        let idx = self.viewport.view_mode.to_u8();
                        if idx < 8 {
                            self.viewport.view_mode = ViewMode::from_u8(idx + 1);
                        }
                    }
                    GestureEvent::SwipeRight => {
                        let idx = self.viewport.view_mode.to_u8();
                        if idx > 0 {
                            self.viewport.view_mode = ViewMode::from_u8(idx - 1);
                        }
                    }
                    GestureEvent::LongPress => {
                        if let Some(p) = &self.pipeline {
                            p.request_capture();
                            self.capture_flash = Some(Instant::now());
                        }
                    }
                    _ => {}
                }

                // Render the viewport with zoom and pan
                self.viewport
                    .ui_with_zoom(ui, self.gestures.zoom_level, self.gestures.pan_offset);

                // Page indicator dots
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        for mode in ViewMode::ALL {
                            let is_current = *mode == self.viewport.view_mode;
                            let size = if is_current { 8.0 } else { 5.0 };
                            let color = if is_current {
                                egui::Color32::WHITE
                            } else {
                                egui::Color32::from_gray(100)
                            };
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(size + 4.0, size + 4.0),
                                egui::Sense::hover(),
                            );
                            ui.painter()
                                .circle_filled(rect.center(), size / 2.0, color);
                        }
                    });
                });
            });
    }
}
