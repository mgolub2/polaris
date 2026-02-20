// H264 encoder wrapper using openh264.
//
// Wraps the openh264 software encoder with a low-latency configuration
// suitable for real-time WebRTC streaming. Accepts I420 planar frames and
// produces H264 NAL units in Annex B format.

use std::time::Instant;

use openh264::encoder::{
    BitRate, Encoder, EncoderConfig, FrameRate, FrameType, RateControlMode,
};
use openh264::formats::YUVBuffer;
use openh264::OpenH264API;

/// An encoded H264 frame ready for WebRTC transmission.
#[allow(dead_code)]
pub struct H264Frame {
    /// H264 bitstream in Annex B format (with start codes).
    pub data: Vec<u8>,
    /// Whether this frame is a keyframe (IDR).
    pub is_keyframe: bool,
    /// Time taken to encode this frame in milliseconds.
    pub encode_ms: f64,
}

/// H264 software encoder for WebRTC streaming.
///
/// Configured for low-latency encoding at ~4Mbps, suitable for real-time
/// camera streams at 21fps on ARM64 (Jetson Orin Nano).
pub struct H264Encoder {
    encoder: Encoder,
    width: usize,
    height: usize,
}

impl H264Encoder {
    /// Create a new H264 encoder for frames of the given dimensions.
    ///
    /// Configures openh264 with:
    /// - ~4 Mbps target bitrate
    /// - 21 fps max frame rate
    /// - Bitrate rate control mode
    /// - Frame skipping disabled
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        let config = EncoderConfig::new()
            .bitrate(BitRate::from_bps(4_000_000))
            .max_frame_rate(FrameRate::from_hz(21.0))
            .rate_control_mode(RateControlMode::Bitrate)
            .skip_frames(false);

        let api = OpenH264API::from_source();
        let encoder = Encoder::with_api_config(api, config)
            .map_err(|e| format!("Failed to create H264 encoder: {e}"))?;

        Ok(Self {
            encoder,
            width: width as usize,
            height: height as usize,
        })
    }

    /// Encode an I420 frame to H264.
    ///
    /// `i420_data` must be exactly `width * height * 3 / 2` bytes of I420
    /// planar data (Y plane, then U plane, then V plane).
    ///
    /// Returns `None` if the encoder skipped the frame.
    pub fn encode(&mut self, i420_data: Vec<u8>) -> Result<Option<H264Frame>, String> {
        let expected = self.width * self.height * 3 / 2;
        if i420_data.len() != expected {
            return Err(format!(
                "I420 data size mismatch: got {} expected {}",
                i420_data.len(),
                expected
            ));
        }

        let start = Instant::now();

        let yuv = YUVBuffer::from_vec(i420_data, self.width, self.height);

        let bitstream = self
            .encoder
            .encode(&yuv)
            .map_err(|e| format!("H264 encode error: {e}"))?;

        let frame_type = bitstream.frame_type();

        if matches!(frame_type, FrameType::Skip | FrameType::Invalid) {
            return Ok(None);
        }

        let is_keyframe = matches!(frame_type, FrameType::IDR | FrameType::I);
        let data = bitstream.to_vec();
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(Some(H264Frame {
            data,
            is_keyframe,
            encode_ms,
        }))
    }

    /// Request that the next encoded frame be a keyframe (IDR).
    ///
    /// Called in response to WebRTC PLI (Picture Loss Indication) from the
    /// remote peer.
    pub fn request_keyframe(&mut self) {
        self.encoder.force_intra_frame();
    }
}
