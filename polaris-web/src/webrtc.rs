// WebRTC session manager.
//
// Manages a single WebRTC session for streaming H264 video to a browser.
// Uses str0m (sans-I/O WebRTC) for the protocol stack and openh264 for
// software H264 encoding. The pipeline sends I420 frames via an mpsc
// channel; the WebRTC thread encodes them to H264 and transmits via UDP.

use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use log::{debug, error, info, warn};

use str0m::change::SdpOffer;
use str0m::media::{MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, Rtc, RtcConfig};

use crate::encode_h264::H264Encoder;

/// I420 frame data sent from the pipeline to the WebRTC thread.
pub struct I420Frame {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Shared WebRTC state, accessible from the pipeline and HTTP handlers.
pub struct WebRtcState {
    /// Channel sender for I420 frames from the pipeline. Replaced on each
    /// new session; None when no session is active.
    pub frame_tx: Mutex<Option<mpsc::SyncSender<I420Frame>>>,
    /// Set by the WebRTC thread when the remote peer requests a keyframe.
    pub keyframe_requested: AtomicBool,
    /// Whether a WebRTC session is currently active.
    pub session_active: AtomicBool,
}

impl WebRtcState {
    pub fn new() -> Self {
        Self {
            frame_tx: Mutex::new(None),
            keyframe_requested: AtomicBool::new(false),
            session_active: AtomicBool::new(false),
        }
    }
}

/// Handle an SDP offer from the browser, set up WebRTC, return answer SDP.
///
/// Tears down any existing session before creating a new one (single session
/// at a time). Binds a fresh UDP socket, creates the str0m Rtc with ICE Lite,
/// and spawns the WebRTC event loop thread.
pub fn handle_offer(
    offer_sdp: &str,
    state: &Arc<WebRtcState>,
    server_ip: std::net::IpAddr,
) -> Result<String, String> {
    // Tear down any existing session
    if state.session_active.swap(false, Ordering::SeqCst) {
        info!("Tearing down existing WebRTC session");
        // Give old thread time to notice and exit
        std::thread::sleep(Duration::from_millis(100));
    }

    // Parse the SDP offer
    let offer = SdpOffer::from_sdp_string(offer_sdp)
        .map_err(|e| format!("Invalid SDP offer: {e}"))?;

    // Build Rtc with ICE Lite and H264 only
    let mut rtc = RtcConfig::new()
        .set_ice_lite(true)
        .clear_codecs()
        .enable_h264(true)
        .build();

    // Bind UDP socket on an ephemeral port
    let socket =
        UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("Failed to bind UDP socket: {e}"))?;
    let local_port = socket
        .local_addr()
        .map_err(|e| format!("Failed to get local addr: {e}"))?
        .port();

    // Use the actual server IP (from the HTTP Host header) for the ICE candidate
    let candidate_addr = std::net::SocketAddr::new(server_ip, local_port);
    info!("WebRTC UDP bound to 0.0.0.0:{local_port}, candidate {candidate_addr}");

    // Add local ICE candidate
    let candidate = Candidate::host(candidate_addr, "udp")
        .map_err(|e| format!("Failed to create candidate: {e}"))?;
    rtc.add_local_candidate(candidate);

    // Accept the offer and generate answer
    let answer = rtc
        .sdp_api()
        .accept_offer(offer)
        .map_err(|e| format!("Failed to accept SDP offer: {e}"))?;
    let answer_sdp = answer.to_sdp_string();

    // Create I420 frame channel (capacity 1 — pipeline drops if full)
    let (tx, rx) = mpsc::sync_channel::<I420Frame>(1);

    // Store the sender so the pipeline can send frames
    {
        let mut lock = state.frame_tx.lock().unwrap();
        *lock = Some(tx);
    }

    // Mark session as active
    state.session_active.store(true, Ordering::SeqCst);

    // Spawn WebRTC thread
    let state_clone = Arc::clone(state);
    std::thread::Builder::new()
        .name("webrtc".into())
        .spawn(move || {
            webrtc_thread(rtc, socket, rx, state_clone, candidate_addr);
        })
        .map_err(|e| format!("Failed to spawn WebRTC thread: {e}"))?;

    Ok(answer_sdp)
}

/// WebRTC event loop running on a dedicated thread.
///
/// Polls str0m for outputs, encodes I420 frames to H264, and transmits them
/// via UDP. Also receives incoming UDP packets (STUN, DTLS, RTCP) and feeds
/// them back to str0m.
fn webrtc_thread(
    mut rtc: Rtc,
    socket: UdpSocket,
    frame_rx: mpsc::Receiver<I420Frame>,
    state: Arc<WebRtcState>,
    local_candidate_addr: std::net::SocketAddr,
) {
    info!("WebRTC thread started");

    let mut buf = vec![0u8; 2000];
    let mut video_mid: Option<Mid> = None;
    let mut encoder: Option<H264Encoder> = None;
    let mut frame_count: u64 = 0;

    loop {
        // Check if session should end
        if !state.session_active.load(Ordering::Relaxed) {
            info!("WebRTC session teardown requested");
            break;
        }

        // Phase 1: Poll all str0m outputs until we get a timeout
        let timeout = poll_outputs(&mut rtc, &socket, &mut video_mid, &state);

        // Phase 2: Encode and send any pending I420 frames
        if let Some(mid) = video_mid {
            send_pending_frames(
                &mut rtc,
                mid,
                &frame_rx,
                &state,
                &mut encoder,
                &mut frame_count,
            );
        }

        // Phase 3: Wait for UDP input or timeout, then feed to str0m
        let wait = timeout
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        let _ = socket.set_read_timeout(Some(wait));

        let input = match socket.recv_from(&mut buf) {
            Ok((n, source)) => match (&buf[..n]).try_into() {
                Ok(contents) => Input::Receive(
                    Instant::now(),
                    Receive {
                        proto: Protocol::Udp,
                        source,
                        destination: local_candidate_addr,
                        contents,
                    },
                ),
                Err(_) => Input::Timeout(Instant::now()),
            },
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                Input::Timeout(Instant::now())
            }
            Err(e) => {
                warn!("WebRTC UDP recv error: {e}");
                Input::Timeout(Instant::now())
            }
        };

        if let Err(e) = rtc.handle_input(input) {
            error!("WebRTC handle_input error: {e}");
        }
    }

    // Cleanup: remove the channel sender
    {
        let mut lock = state.frame_tx.lock().unwrap();
        *lock = None;
    }

    info!("WebRTC thread exited");
}

/// Poll all str0m outputs, sending UDP packets and handling events.
/// Returns the next timeout from str0m.
fn poll_outputs(
    rtc: &mut Rtc,
    socket: &UdpSocket,
    video_mid: &mut Option<Mid>,
    state: &Arc<WebRtcState>,
) -> Instant {
    loop {
        match rtc.poll_output() {
            Ok(Output::Timeout(t)) => return t,
            Ok(Output::Transmit(t)) => {
                if let Err(e) = socket.send_to(&t.contents, t.destination) {
                    warn!("WebRTC UDP send failed: {e}");
                }
            }
            Ok(Output::Event(e)) => {
                handle_event(&e, video_mid, state);
            }
            Err(e) => {
                error!("WebRTC poll_output error: {e}");
                return Instant::now() + Duration::from_millis(50);
            }
        }
    }
}

/// Handle a str0m event.
fn handle_event(event: &Event, video_mid: &mut Option<Mid>, state: &Arc<WebRtcState>) {
    match event {
        Event::Connected => {
            info!("WebRTC: ICE+DTLS connected");
        }
        Event::IceConnectionStateChange(s) => {
            info!("WebRTC: ICE state: {s:?}");
        }
        Event::MediaAdded(media) => {
            info!("WebRTC: media added: {:?}", media.mid);
            *video_mid = Some(media.mid);
        }
        Event::KeyframeRequest(_) => {
            state.keyframe_requested.store(true, Ordering::Relaxed);
        }
        _ => {}
    }
}

/// Try to send pending I420 frames as H264 via the WebRTC writer.
fn send_pending_frames(
    rtc: &mut Rtc,
    mid: Mid,
    frame_rx: &mpsc::Receiver<I420Frame>,
    state: &Arc<WebRtcState>,
    encoder: &mut Option<H264Encoder>,
    frame_count: &mut u64,
) {
    // Handle keyframe requests
    if state.keyframe_requested.swap(false, Ordering::Relaxed) {
        if let Some(ref mut enc) = encoder {
            enc.request_keyframe();
            info!("WebRTC: keyframe requested");
        }
    }

    // Drain to latest frame
    let mut latest_frame: Option<I420Frame> = None;
    while let Ok(frame) = frame_rx.try_recv() {
        latest_frame = Some(frame);
    }

    let frame = match latest_frame {
        Some(f) => f,
        None => return,
    };

    // Lazy-init encoder on first frame
    if encoder.is_none() {
        match H264Encoder::new(frame.width, frame.height) {
            Ok(enc) => {
                info!(
                    "H264 encoder initialized: {}x{}",
                    frame.width, frame.height
                );
                *encoder = Some(enc);
            }
            Err(e) => {
                error!("H264 encoder init failed: {e}");
                return;
            }
        }
    }

    let enc = match encoder.as_mut() {
        Some(e) => e,
        None => return,
    };

    match enc.encode(frame.data) {
        Ok(Some(h264_frame)) => {
            let writer = match rtc.writer(mid) {
                Some(w) => w,
                None => {
                    debug!("WebRTC: no writer available yet for mid {:?}", mid);
                    return;
                }
            };

            let pt = match writer.payload_params().next() {
                Some(pp) => pp.pt(),
                None => {
                    warn!("WebRTC: no payload params for video writer");
                    return;
                }
            };

            // 90kHz clock, ~4286 ticks per frame at 21fps
            let rtp_time = MediaTime::from_90khz(*frame_count * 4286);

            if let Err(e) = writer.write(pt, Instant::now(), rtp_time, h264_frame.data) {
                debug!("WebRTC write failed: {e}");
            }

            *frame_count += 1;
        }
        Ok(None) => {
            // Frame was skipped by encoder
        }
        Err(e) => {
            warn!("H264 encode failed: {e}");
        }
    }
}
