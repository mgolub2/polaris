// WebSocket /ws/control handler.
//
// Accepts commands from the browser client (e.g. set view mode) and sends
// periodic status updates back. Uses tokio::select! to multiplex incoming
// commands with an outgoing status ticker.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket};
use log::{debug, info, warn};
use tokio::time::{interval, Duration};

use crate::pipeline::PipelineState;

/// Handle a WebSocket connection on /ws/control.
///
/// Protocol:
/// - Incoming: `{"cmd":"set_mode","mode":"aolp"}` to change view mode
/// - Outgoing: periodic status JSON every 1 second:
///   `{"evt":"status","streaming":true,"fps":30.0,"gpu_ms":2.1,"encode_ms":1.3,"width":1224,"height":1024,"frame_count":150}`
pub async fn handle_control_ws(mut ws: WebSocket, state: Arc<PipelineState>) {
    info!("Control WebSocket connected");

    let mut status_interval = interval(Duration::from_secs(1));

    loop {
        tokio::select! {
            // Outgoing: periodic status updates
            _ = status_interval.tick() => {
                let status = state.status.read().await;
                let msg = serde_json::json!({
                    "evt": "status",
                    "streaming": status.streaming,
                    "fps": status.fps,
                    "gpu_ms": status.gpu_ms,
                    "encode_ms": status.encode_ms,
                    "width": status.width,
                    "height": status.height,
                    "frame_count": status.frame_count,
                });
                if let Err(e) = ws.send(Message::Text(msg.to_string().into())).await {
                    debug!("Control WS: send failed: {e}");
                    break;
                }
            }

            // Incoming: client commands
            msg = ws.recv() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        handle_command(&text, &state);
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        info!("Control WS: client disconnected");
                        break;
                    }
                    Some(Ok(_)) => {
                        // Ignore binary/ping/pong
                    }
                    Some(Err(e)) => {
                        warn!("Control WS: receive error: {e}");
                        break;
                    }
                }
            }
        }
    }

    info!("Control WebSocket disconnected");
}

/// Process an incoming control command.
fn handle_command(text: &str, state: &Arc<PipelineState>) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(text) else {
        warn!("Control WS: invalid JSON: {text}");
        return;
    };

    let cmd = val.get("cmd").and_then(|v| v.as_str()).unwrap_or("");

    match cmd {
        "set_mode" => {
            if let Some(mode_str) = val.get("mode").and_then(|v| v.as_str()) {
                let mode_val = mode_string_to_u8(mode_str);
                state.view_mode.store(mode_val, Ordering::Relaxed);
                info!("Control WS: view mode set to {mode_str} ({mode_val})");
            } else {
                warn!("Control WS: set_mode missing 'mode' field");
            }
        }
        _ => {
            warn!("Control WS: unknown command: {cmd}");
        }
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
        _ => {
            warn!("Unknown mode '{mode}', defaulting to raw");
            0
        }
    }
}
