use std::sync::mpsc::Receiver;

use polaris_core::backend::{CameraBackend, CameraInfo, CameraParams};
use polaris_core::error::Result;
use polaris_core::frame::Frame;
use polaris_core::pixel_format::PixelFormat;

/// Owns a camera backend and manages the streaming pipeline.
/// Drains the mpsc receiver each tick and keeps only the latest frame.
pub struct FramePipeline {
    backend: Box<dyn CameraBackend>,
    receiver: Option<Receiver<Frame>>,
    latest_frame: Option<Frame>,
    frames_received: u64,
}

impl FramePipeline {
    pub fn new(backend: Box<dyn CameraBackend>) -> Self {
        Self {
            backend,
            receiver: None,
            latest_frame: None,
            frames_received: 0,
        }
    }

    pub fn enumerate(&mut self) -> Result<Vec<CameraInfo>> {
        self.backend.enumerate()
    }

    pub fn connect(&mut self, camera_id: &str) -> Result<()> {
        self.backend.connect(camera_id)
    }

    pub fn disconnect(&mut self) -> Result<()> {
        if self.is_streaming() {
            self.stop_streaming()?;
        }
        self.backend.disconnect()
    }

    pub fn is_connected(&self) -> bool {
        self.backend.is_connected()
    }

    pub fn get_params(&self) -> Result<CameraParams> {
        self.backend.get_params()
    }

    pub fn set_exposure(&mut self, exposure_us: f64) -> Result<()> {
        self.backend.set_exposure(exposure_us)
    }

    pub fn set_gain(&mut self, gain_db: f64) -> Result<()> {
        self.backend.set_gain(gain_db)
    }

    pub fn set_frame_rate(&mut self, fps: f64) -> Result<()> {
        self.backend.set_frame_rate(fps)
    }

    pub fn set_pixel_format(&mut self, format: PixelFormat) -> Result<()> {
        self.backend.set_pixel_format(format)
    }

    pub fn start_streaming(&mut self) -> Result<()> {
        let rx = self.backend.start_streaming()?;
        self.receiver = Some(rx);
        self.latest_frame = None;
        self.frames_received = 0;
        Ok(())
    }

    pub fn stop_streaming(&mut self) -> Result<()> {
        self.backend.stop_streaming()?;
        self.receiver = None;
        Ok(())
    }

    pub fn is_streaming(&self) -> bool {
        self.backend.is_streaming()
    }

    /// Drain the channel and keep only the most recent frame.
    /// Returns true if a new frame was received this tick.
    pub fn poll(&mut self) -> bool {
        let Some(rx) = &self.receiver else {
            return false;
        };
        let mut got_new = false;
        while let Ok(frame) = rx.try_recv() {
            self.latest_frame = Some(frame);
            self.frames_received += 1;
            got_new = true;
        }
        got_new
    }

    pub fn latest_frame(&self) -> Option<&Frame> {
        self.latest_frame.as_ref()
    }

}
