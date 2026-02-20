#[cfg(feature = "aravis-backend")]
pub mod aravis;
pub mod cameleon;
pub mod mock;

use crate::error::Result;
use crate::frame::Frame;
use crate::pixel_format::PixelFormat;

/// Metadata about a discovered camera.
#[derive(Debug, Clone)]
pub struct CameraInfo {
    pub id: String,
    pub model: String,
    pub serial: String,
    pub vendor: String,
}

/// Current camera parameter state.
#[derive(Debug, Clone)]
pub struct CameraParams {
    pub exposure_us: f64,
    pub gain_db: f64,
    pub frame_rate: f64,
    pub pixel_format: PixelFormat,
    pub width: u32,
    pub height: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub exposure_range: (f64, f64),
    pub gain_range: (f64, f64),
    pub frame_rate_range: (f64, f64),
    pub available_formats: Vec<PixelFormat>,
}

/// Standard resolution presets: (width, height, label).
pub const RESOLUTION_PRESETS: &[(u32, u32, &str)] = &[
    (2448, 2048, "Full 2448x2048"),
    (1224, 1024, "Half 1224x1024"),
    (612, 512, "Quarter 612x512"),
];

/// Abstraction over different camera backends.
pub trait CameraBackend: Send {
    fn enumerate(&mut self) -> Result<Vec<CameraInfo>>;
    fn connect(&mut self, camera_id: &str) -> Result<()>;
    fn disconnect(&mut self) -> Result<()>;
    fn is_connected(&self) -> bool;
    fn get_params(&self) -> Result<CameraParams>;
    fn set_exposure(&mut self, exposure_us: f64) -> Result<()>;
    fn set_gain(&mut self, gain_db: f64) -> Result<()>;
    fn set_frame_rate(&mut self, fps: f64) -> Result<()>;
    fn set_pixel_format(&mut self, format: PixelFormat) -> Result<()>;
    fn set_resolution(&mut self, width: u32, height: u32) -> Result<()>;
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()>;
    fn auto_exposure(&self) -> Result<bool>;
    fn start_streaming(&mut self) -> Result<std::sync::mpsc::Receiver<Frame>>;
    fn stop_streaming(&mut self) -> Result<()>;
    fn is_streaming(&self) -> bool;
}
