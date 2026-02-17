use eframe::egui;

use polaris_core::backend::mock::MockBackend;
use polaris_core::backend::CameraInfo;

use crate::pipeline::FramePipeline;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Mock,
    Aravis,
}

impl BackendKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Mock => "Mock (Simulated)",
            Self::Aravis => "Aravis (GigE)",
        }
    }
}

pub struct ConnectionPanel {
    pub selected_backend: BackendKind,
    pub cameras: Vec<CameraInfo>,
    pub selected_camera_idx: usize,
    pub status_msg: String,
}

impl ConnectionPanel {
    pub fn new() -> Self {
        Self {
            selected_backend: BackendKind::Aravis,
            cameras: Vec::new(),
            selected_camera_idx: 0,
            status_msg: "Disconnected".into(),
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, pipeline: &mut Option<FramePipeline>) {
        ui.heading("Connection");
        ui.separator();

        // Backend selector
        ui.horizontal(|ui| {
            ui.label("Backend:");
            egui::ComboBox::from_id_salt("backend_select")
                .selected_text(self.selected_backend.label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.selected_backend,
                        BackendKind::Aravis,
                        BackendKind::Aravis.label(),
                    );
                    ui.selectable_value(
                        &mut self.selected_backend,
                        BackendKind::Mock,
                        BackendKind::Mock.label(),
                    );
                });
        });

        ui.add_space(4.0);

        let is_connected = pipeline.as_ref().is_some_and(|p| p.is_connected());
        let is_streaming = pipeline.as_ref().is_some_and(|p| p.is_streaming());

        // Enumerate / Connect / Disconnect
        if !is_connected {
            if ui.button("Enumerate Cameras").clicked() {
                self.enumerate_cameras(pipeline);
            }

            if !self.cameras.is_empty() {
                ui.horizontal(|ui| {
                    ui.label("Camera:");
                    egui::ComboBox::from_id_salt("camera_select")
                        .selected_text(if self.cameras.is_empty() {
                            "None".to_string()
                        } else {
                            format!(
                                "{} ({})",
                                self.cameras[self.selected_camera_idx].model,
                                self.cameras[self.selected_camera_idx].serial
                            )
                        })
                        .show_ui(ui, |ui| {
                            for (i, cam) in self.cameras.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.selected_camera_idx,
                                    i,
                                    format!("{} ({})", cam.model, cam.serial),
                                );
                            }
                        });
                });

                if ui.button("Connect").clicked() {
                    self.connect_camera(pipeline);
                }
            }
        } else {
            // Connected state
            if !is_streaming {
                ui.horizontal(|ui| {
                    if ui.button("Start Stream").clicked() {
                        if let Some(p) = pipeline.as_mut() {
                            match p.start_streaming() {
                                Ok(()) => self.status_msg = "Streaming".into(),
                                Err(e) => self.status_msg = format!("Error: {e}"),
                            }
                        }
                    }
                    if ui.button("Disconnect").clicked() {
                        if let Some(p) = pipeline.as_mut() {
                            let _ = p.disconnect();
                        }
                        *pipeline = None;
                        self.cameras.clear();
                        self.status_msg = "Disconnected".into();
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    if ui.button("Stop Stream").clicked() {
                        if let Some(p) = pipeline.as_mut() {
                            match p.stop_streaming() {
                                Ok(()) => self.status_msg = "Connected (stopped)".into(),
                                Err(e) => self.status_msg = format!("Error: {e}"),
                            }
                        }
                    }
                    if ui.button("Disconnect").clicked() {
                        if let Some(p) = pipeline.as_mut() {
                            let _ = p.disconnect();
                        }
                        *pipeline = None;
                        self.cameras.clear();
                        self.status_msg = "Disconnected".into();
                    }
                });
            }
        }

        ui.add_space(4.0);
        ui.label(format!("Status: {}", self.status_msg));
    }

    fn enumerate_cameras(&mut self, pipeline: &mut Option<FramePipeline>) {
        let backend: Box<dyn polaris_core::backend::CameraBackend> = match self.selected_backend {
            BackendKind::Mock => Box::new(MockBackend::new()),
            BackendKind::Aravis => {
                #[cfg(feature = "aravis-backend")]
                {
                    Box::new(polaris_core::backend::aravis::AravisBackend::new())
                }
                #[cfg(not(feature = "aravis-backend"))]
                {
                    self.status_msg = "Aravis backend not compiled in".into();
                    return;
                }
            }
        };

        let mut p = FramePipeline::new(backend);
        match p.enumerate() {
            Ok(cams) => {
                self.status_msg = format!("Found {} camera(s)", cams.len());
                self.cameras = cams;
                self.selected_camera_idx = 0;
                *pipeline = Some(p);
            }
            Err(e) => {
                self.status_msg = format!("Enumerate error: {e}");
            }
        }
    }

    fn connect_camera(&mut self, pipeline: &mut Option<FramePipeline>) {
        if self.cameras.is_empty() {
            return;
        }
        let cam_id = self.cameras[self.selected_camera_idx].id.clone();
        if let Some(p) = pipeline.as_mut() {
            match p.connect(&cam_id) {
                Ok(()) => {
                    self.status_msg = format!("Connected to {cam_id}");
                }
                Err(e) => {
                    self.status_msg = format!("Connect error: {e}");
                }
            }
        }
    }
}
