// HTTP and WebSocket server router.
//
// Sets up all routes: static HTML, REST API endpoints, and WebSocket
// upgrade endpoints for streaming and control.

use std::sync::Arc;

use axum::extract::{State, WebSocketUpgrade};
use axum::response::{Html, IntoResponse};
use axum::routing::get;
use axum::Router;

use crate::control::handle_control_ws;
use crate::pipeline::PipelineState;
use crate::stream::handle_stream_ws;

/// Embedded placeholder HTML served at `/`.
const INDEX_HTML: &str = include_str!("static/index.html");

/// Create the axum Router with all routes and shared pipeline state.
pub fn create_router(state: Arc<PipelineState>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/api/modes", get(modes_handler))
        .route("/api/status", get(status_handler))
        .route("/ws/stream", get(ws_stream_handler))
        .route("/ws/control", get(ws_control_handler))
        .with_state(state)
}

/// Serve the embedded HTML page.
async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

/// Return the list of available view modes as JSON.
async fn modes_handler() -> impl IntoResponse {
    let modes = serde_json::json!([
        {"id": 0, "name": "raw", "label": "Raw"},
        {"id": 1, "name": "intensity", "label": "Intensity"},
        {"id": 2, "name": "pol0", "label": "Pol 0\u{00b0}"},
        {"id": 3, "name": "pol45", "label": "Pol 45\u{00b0}"},
        {"id": 4, "name": "pol90", "label": "Pol 90\u{00b0}"},
        {"id": 5, "name": "pol135", "label": "Pol 135\u{00b0}"},
        {"id": 6, "name": "aolp", "label": "AoLP"},
        {"id": 7, "name": "dolp", "label": "DoLP"},
        {"id": 8, "name": "quad", "label": "Quad View"},
    ]);
    axum::Json(modes)
}

/// Return the current pipeline stream status as JSON.
async fn status_handler(
    State(state): State<Arc<PipelineState>>,
) -> impl IntoResponse {
    let status = state.status.read().await;
    let json = serde_json::json!({
        "streaming": status.streaming,
        "fps": status.fps,
        "gpu_ms": status.gpu_ms,
        "encode_ms": status.encode_ms,
        "width": status.width,
        "height": status.height,
        "frame_count": status.frame_count,
    });
    axum::Json(json)
}

/// WebSocket upgrade handler for /ws/stream.
async fn ws_stream_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<PipelineState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_stream_ws(socket, state))
}

/// WebSocket upgrade handler for /ws/control.
async fn ws_control_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<PipelineState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_control_ws(socket, state))
}
