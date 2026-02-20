// HTTP server router.
//
// Sets up all routes: static HTML, REST API endpoints for status and mode
// switching, and the WebRTC SDP exchange endpoint.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::Router;
use log::info;

use crate::pipeline::PipelineState;
use crate::webrtc;

/// Embedded HTML served at `/`.
const INDEX_HTML: &str = include_str!("static/index.html");

/// Create the axum Router with all routes and shared pipeline state.
pub fn create_router(state: Arc<PipelineState>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/api/modes", get(modes_handler))
        .route("/api/status", get(status_handler))
        .route("/api/mode", post(mode_handler))
        .route("/api/webrtc/offer", post(webrtc_offer_handler))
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
async fn status_handler(State(state): State<Arc<PipelineState>>) -> impl IntoResponse {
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

/// Set the view mode via POST /api/mode.
///
/// Request body: `{"mode": "aolp"}`
async fn mode_handler(
    State(state): State<Arc<PipelineState>>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> impl IntoResponse {
    let mode_str = match body.get("mode").and_then(|v| v.as_str()) {
        Some(s) => s,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "missing 'mode' field"})),
            );
        }
    };

    let mode_val = mode_string_to_u8(mode_str);
    state.view_mode.store(mode_val, Ordering::Relaxed);
    info!("View mode set to {mode_str} ({mode_val})");

    (
        StatusCode::OK,
        axum::Json(serde_json::json!({"mode": mode_str, "id": mode_val})),
    )
}

/// WebRTC SDP offer exchange via POST /api/webrtc/offer.
///
/// Request body: `{"type": "offer", "sdp": "v=0\r\n..."}`
/// Response: `{"type": "answer", "sdp": "v=0\r\n..."}`
async fn webrtc_offer_handler(
    State(state): State<Arc<PipelineState>>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> impl IntoResponse {
    let offer_sdp = match body.get("sdp").and_then(|v| v.as_str()) {
        Some(s) => s,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "missing 'sdp' field"})),
            );
        }
    };

    match webrtc::handle_offer(offer_sdp, &state.webrtc) {
        Ok(answer_sdp) => (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "type": "answer",
                "sdp": answer_sdp,
            })),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({"error": e})),
        ),
    }
}

/// Map mode name strings to GpuViewMode u8 values.
fn mode_string_to_u8(mode: &str) -> u8 {
    match mode {
        "raw" => 0,
        "intensity" => 1,
        "pol0" => 2,
        "pol45" => 3,
        "pol90" => 4,
        "pol135" => 5,
        "aolp" => 6,
        "dolp" => 7,
        "quad" => 8,
        _ => 0,
    }
}
