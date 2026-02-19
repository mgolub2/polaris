// WebSocket /ws/stream handler.
//
// Streams encoded frames (BC1 or JPEG) to browser clients. The client sends
// a capabilities message indicating its preferred format, and the server
// filters the broadcast channel to send only matching frames as binary
// WebSocket messages.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket};
use log::{debug, info, warn};

use crate::pipeline::{FrameFormat, PipelineState};

#[cfg(feature = "cuda")]
use crate::Bc1Encoder;

/// Handle a WebSocket connection on /ws/stream.
///
/// Protocol:
/// 1. Client sends JSON capabilities: {"type":"capabilities","webgpu":true,"bc1":true,"preferred":"bc1"}
/// 2. Server determines format from client preferences
/// 3. Server sends config JSON: {"type":"config","format":"bc1","width":W,"height":H,"bc1_size":N}
/// 4. Server streams binary frames matching the chosen format
pub async fn handle_stream_ws(mut ws: WebSocket, state: Arc<PipelineState>) {
    info!("Stream WebSocket connected");

    // Wait for client capabilities message
    let format = match ws.recv().await {
        Some(Ok(Message::Text(text))) => {
            parse_preferred_format(&text)
        }
        Some(Ok(_)) => {
            debug!("Stream WS: non-text first message, defaulting to JPEG");
            FrameFormat::Jpeg
        }
        _ => {
            debug!("Stream WS: connection closed before capabilities");
            return;
        }
    };

    info!("Stream WS: client requested format {:?}", format);

    // Register this subscriber so the pipeline produces the needed format
    let subscriber_counter = match format {
        FrameFormat::Bc1 => &state.bc1_subscribers,
        FrameFormat::Jpeg => &state.jpeg_subscribers,
    };
    subscriber_counter.fetch_add(1, Ordering::Relaxed);

    // Read current dimensions from status
    let (width, height) = {
        let status = state.status.read().await;
        (status.width, status.height)
    };

    // Send config message
    let config = if format == FrameFormat::Bc1 {
        #[cfg(feature = "cuda")]
        let bc1_size = Bc1Encoder::bc1_size_for(width, height);
        #[cfg(not(feature = "cuda"))]
        let bc1_size = 0usize;

        serde_json::json!({
            "type": "config",
            "format": "bc1",
            "width": width,
            "height": height,
            "bc1_size": bc1_size,
        })
    } else {
        serde_json::json!({
            "type": "config",
            "format": "jpeg",
            "width": width,
            "height": height,
        })
    };

    if let Err(e) = ws.send(Message::Text(config.to_string().into())).await {
        warn!("Stream WS: failed to send config: {e}");
        subscriber_counter.fetch_sub(1, Ordering::Relaxed);
        return;
    }

    // Subscribe to frame broadcast
    let mut rx = state.frame_tx.subscribe();

    // Stream loop
    loop {
        match rx.recv().await {
            Ok(frame) => {
                // Filter by format
                if frame.format != format {
                    continue;
                }

                // Send frame data as binary (Bytes::clone is O(1) refcount bump)
                let data = frame.data.clone();
                if let Err(e) = ws.send(Message::Binary(data.into())).await {
                    debug!("Stream WS: send failed (client disconnected?): {e}");
                    break;
                }
            }
            Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                debug!("Stream WS: lagged by {n} frames, continuing");
                continue;
            }
            Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                info!("Stream WS: broadcast channel closed");
                break;
            }
        }
    }

    // Unregister subscriber
    subscriber_counter.fetch_sub(1, Ordering::Relaxed);

    info!("Stream WebSocket disconnected");
}

/// Parse the client's preferred frame format from the capabilities JSON.
fn parse_preferred_format(text: &str) -> FrameFormat {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(text) {
        if let Some(preferred) = val.get("preferred").and_then(|v| v.as_str()) {
            match preferred {
                "bc1" => {
                    #[cfg(feature = "cuda")]
                    return FrameFormat::Bc1;
                    #[cfg(not(feature = "cuda"))]
                    {
                        debug!("Client requested BC1 but CUDA not available, using JPEG");
                        return FrameFormat::Jpeg;
                    }
                }
                _ => return FrameFormat::Jpeg,
            }
        }
    }
    FrameFormat::Jpeg
}
