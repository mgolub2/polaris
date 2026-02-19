use std::net::SocketAddr;
use std::sync::Arc;

use log::info;

#[tokio::main]
async fn main() {
    env_logger::init();

    let state = Arc::new(polaris_web::PipelineState::new());

    // Start camera pipeline
    #[cfg(feature = "aravis-backend")]
    {
        use polaris_core::backend::CameraBackend;
        use polaris_core::backend::aravis::AravisBackend;
        let mut backend = AravisBackend::new();
        match backend.enumerate() {
            Ok(cameras) => {
                if let Some(cam) = cameras.first() {
                    info!("Found camera: {} ({})", cam.model, cam.id);
                    match polaris_web::start_pipeline(
                        Box::new(AravisBackend::new()),
                        &cam.id,
                        Arc::clone(&state),
                    ) {
                        Ok(_handle) => info!("Pipeline started"),
                        Err(e) => info!("Pipeline start failed: {e}"),
                    }
                } else {
                    info!("No cameras found, server starting without camera");
                }
            }
            Err(e) => info!("Camera enumeration failed: {e}"),
        }
    }

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    info!("Polaris web server on http://{addr}");
    let app = polaris_web::server::create_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
