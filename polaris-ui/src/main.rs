mod app;
mod capture;
mod connection;
mod controls;
mod gestures;
mod pipeline;
mod viewport;

fn main() -> eframe::Result {
    env_logger::init();

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("Polaris — Polarization Camera Control"),
        ..Default::default()
    };

    eframe::run_native(
        "Polaris",
        options,
        Box::new(|cc| Ok(Box::new(app::PolarisApp::new(cc)))),
    )
}
