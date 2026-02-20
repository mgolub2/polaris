// HTTP server router.
//
// Sets up all routes: static HTML, REST API endpoints for status, mode
// switching, camera parameter control, capture, recording, and the WebRTC
// SDP exchange endpoint.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::Router;
use log::info;

use crate::pipeline::{self, PipelineState, RecordingMessage};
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
        .route("/api/params", get(params_handler))
        .route("/api/exposure", post(exposure_handler))
        .route("/api/gain", post(gain_handler))
        .route("/api/capture", post(capture_handler))
        .route("/api/record/start", post(record_start_handler))
        .route("/api/record/stop", post(record_stop_handler))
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

    // Include camera params in status if available
    let (exposure_us, gain_db, auto_exposure) = {
        if let Ok(backend) = state.backend.lock() {
            if let Ok(params) = backend.get_params() {
                let ae = backend.auto_exposure().unwrap_or(false);
                (Some(params.exposure_us), Some(params.gain_db), Some(ae))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        }
    };

    let json = serde_json::json!({
        "streaming": status.streaming,
        "fps": status.fps,
        "gpu_ms": status.gpu_ms,
        "encode_ms": status.encode_ms,
        "width": status.width,
        "height": status.height,
        "frame_count": status.frame_count,
        "exposure_us": exposure_us,
        "gain_db": gain_db,
        "auto_exposure": auto_exposure,
        "recording": state.recording.load(Ordering::Relaxed),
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

/// Return current camera parameters as JSON.
///
/// GET /api/params
async fn params_handler(State(state): State<Arc<PipelineState>>) -> impl IntoResponse {
    let backend = match state.backend.lock() {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({"error": "backend lock poisoned"})),
            );
        }
    };

    let params = match backend.get_params() {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(serde_json::json!({"error": format!("camera not available: {e}")})),
            );
        }
    };

    let auto_exp = backend.auto_exposure().unwrap_or(false);

    (
        StatusCode::OK,
        axum::Json(serde_json::json!({
            "exposure_us": params.exposure_us,
            "gain_db": params.gain_db,
            "frame_rate": params.frame_rate,
            "auto_exposure": auto_exp,
            "exposure_range": [params.exposure_range.0, params.exposure_range.1],
            "gain_range": [params.gain_range.0, params.gain_range.1],
            "frame_rate_range": [params.frame_rate_range.0, params.frame_rate_range.1],
            "width": params.width,
            "height": params.height,
        })),
    )
}

/// Set exposure via POST /api/exposure.
///
/// Request body: `{"value": 10000}` or `{"auto": true}`
async fn exposure_handler(
    State(state): State<Arc<PipelineState>>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> impl IntoResponse {
    let mut backend = match state.backend.lock() {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({"error": "backend lock poisoned"})),
            );
        }
    };

    // Handle auto-exposure toggle
    if let Some(auto) = body.get("auto").and_then(|v| v.as_bool()) {
        if let Err(e) = backend.set_auto_exposure(auto) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({"error": format!("set auto exposure: {e}")})),
            );
        }
        return (
            StatusCode::OK,
            axum::Json(serde_json::json!({"auto_exposure": auto})),
        );
    }

    // Handle manual exposure value
    let value = match body.get("value").and_then(|v| v.as_f64()) {
        Some(v) => v,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "missing 'value' or 'auto' field"})),
            );
        }
    };

    if let Err(e) = backend.set_exposure(value) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({"error": format!("set exposure: {e}")})),
        );
    }

    (
        StatusCode::OK,
        axum::Json(serde_json::json!({"exposure_us": value})),
    )
}

/// Set gain via POST /api/gain.
///
/// Request body: `{"value": 6.0}`
async fn gain_handler(
    State(state): State<Arc<PipelineState>>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> impl IntoResponse {
    let mut backend = match state.backend.lock() {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({"error": "backend lock poisoned"})),
            );
        }
    };

    let value = match body.get("value").and_then(|v| v.as_f64()) {
        Some(v) => v,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "missing 'value' field"})),
            );
        }
    };

    if let Err(e) = backend.set_gain(value) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({"error": format!("set gain: {e}")})),
        );
    }

    (
        StatusCode::OK,
        axum::Json(serde_json::json!({"gain_db": value})),
    )
}

/// Trigger a single-frame capture.
///
/// POST /api/capture
async fn capture_handler(State(state): State<Arc<PipelineState>>) -> impl IntoResponse {
    state.capture_requested.store(true, Ordering::Relaxed);
    // Wait briefly for capture to complete
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    let path = state.last_capture_path.lock().unwrap().clone();
    (
        StatusCode::OK,
        axum::Json(serde_json::json!({
            "status": "captured",
            "path": path,
        })),
    )
}

/// Start recording raw frames.
///
/// POST /api/record/start
async fn record_start_handler(State(state): State<Arc<PipelineState>>) -> impl IntoResponse {
    if state.recording.load(Ordering::Relaxed) {
        return (
            StatusCode::CONFLICT,
            axum::Json(serde_json::json!({"error": "already recording"})),
        );
    }

    // Get current frame dimensions from backend
    let (width, height, pixel_format) = {
        let backend = match state.backend.lock() {
            Ok(b) => b,
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    axum::Json(serde_json::json!({"error": "backend lock poisoned"})),
                );
            }
        };
        match backend.get_params() {
            Ok(p) => (p.width, p.height, p.pixel_format),
            Err(e) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    axum::Json(serde_json::json!({"error": format!("camera not available: {e}")})),
                );
            }
        }
    };

    let (tx, path) = pipeline::start_recording(width, height, pixel_format);
    *state.recording_tx.lock().unwrap() = Some(tx);
    state.recording.store(true, Ordering::Relaxed);

    (
        StatusCode::OK,
        axum::Json(serde_json::json!({"status": "recording", "path": path})),
    )
}

/// Stop recording.
///
/// POST /api/record/stop
async fn record_stop_handler(State(state): State<Arc<PipelineState>>) -> impl IntoResponse {
    if !state.recording.load(Ordering::Relaxed) {
        return (
            StatusCode::CONFLICT,
            axum::Json(serde_json::json!({"error": "not recording"})),
        );
    }

    state.recording.store(false, Ordering::Relaxed);

    // Send stop message and drop sender
    {
        let mut tx_lock = state.recording_tx.lock().unwrap();
        if let Some(tx) = tx_lock.take() {
            let _ = tx.send(RecordingMessage::Stop);
        }
    }

    // Wait for recording thread to finish writing
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    let info = state.last_recording_info.lock().unwrap().clone();
    (
        StatusCode::OK,
        axum::Json(serde_json::json!({
            "status": "stopped",
            "path": info.as_ref().map(|(p, _)| p.as_str()),
            "frames": info.as_ref().map(|(_, f)| f),
        })),
    )
}

/// WebRTC SDP offer exchange via POST /api/webrtc/offer.
///
/// Request body: `{"type": "offer", "sdp": "v=0\r\n..."}`
/// Response: `{"type": "answer", "sdp": "v=0\r\n..."}`
async fn webrtc_offer_handler(
    State(state): State<Arc<PipelineState>>,
    headers: axum::http::HeaderMap,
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

    // Extract server IP from the Host header (e.g. "192.168.13.89:8080")
    let host_val = headers
        .get("host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("127.0.0.1");
    let host_str = host_val.split(':').next().unwrap_or("127.0.0.1");
    let server_ip: std::net::IpAddr = match host_str.parse() {
        Ok(ip) => ip,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "cannot parse host IP"})),
            );
        }
    };

    match webrtc::handle_offer(offer_sdp, &state.webrtc, server_ip) {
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
