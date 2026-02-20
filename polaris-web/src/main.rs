use std::net::SocketAddr;
use std::sync::Arc;

use log::info;

#[tokio::main]
async fn main() {
    env_logger::init();

    // Start camera pipeline
    #[cfg(feature = "aravis-backend")]
    let state = {
        use polaris_core::backend::CameraBackend;
        use polaris_core::backend::aravis::AravisBackend;
        let mut enumerator = AravisBackend::new();
        match enumerator.enumerate() {
            Ok(cameras) => {
                if let Some(cam) = cameras.first() {
                    info!("Found camera: {} ({})", cam.model, cam.id);
                    let backend = Box::new(AravisBackend::new()) as Box<dyn CameraBackend>;
                    let state = Arc::new(polaris_web::PipelineState::new(backend));
                    match polaris_web::start_pipeline(&cam.id, Arc::clone(&state)) {
                        Ok(_handle) => info!("Pipeline started"),
                        Err(e) => info!("Pipeline start failed: {e}"),
                    }
                    state
                } else {
                    info!("No cameras found, server starting without camera");
                    let backend = Box::new(AravisBackend::new()) as Box<dyn CameraBackend>;
                    Arc::new(polaris_web::PipelineState::new(backend))
                }
            }
            Err(e) => {
                info!("Camera enumeration failed: {e}");
                let backend = Box::new(AravisBackend::new()) as Box<dyn CameraBackend>;
                Arc::new(polaris_web::PipelineState::new(backend))
            }
        }
    };

    #[cfg(not(feature = "aravis-backend"))]
    let state = {
        use polaris_core::backend::CameraBackend;
        use polaris_core::backend::mock::MockBackend;
        let backend = Box::new(MockBackend::new()) as Box<dyn CameraBackend>;
        Arc::new(polaris_web::PipelineState::new(backend))
    };

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    info!("Polaris web server on http://{addr}");
    let app = polaris_web::server::create_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
