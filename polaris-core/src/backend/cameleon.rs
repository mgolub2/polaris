use crate::backend::{CameraBackend, CameraInfo, CameraParams};
use crate::error::{PolarisError, Result};
use crate::frame::Frame;
use crate::pixel_format::PixelFormat;

/// Stub backend for cameleon-rs GigE Vision support.
/// Will be implemented when cameleon v0.2 ships with GigE support.
pub struct CameleonBackend;

impl CameleonBackend {
    pub fn new() -> Result<Self> {
        Err(PolarisError::BackendNotAvailable(
            "cameleon GigE Vision support is not yet available (planned for v0.2)".into(),
        ))
    }
}

impl CameraBackend for CameleonBackend {
    fn enumerate(&mut self) -> Result<Vec<CameraInfo>> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn connect(&mut self, _camera_id: &str) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn disconnect(&mut self) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn is_connected(&self) -> bool {
        false
    }

    fn get_params(&self) -> Result<CameraParams> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_exposure(&mut self, _exposure_us: f64) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_gain(&mut self, _gain_db: f64) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_frame_rate(&mut self, _fps: f64) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_pixel_format(&mut self, _format: PixelFormat) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_auto_exposure(&mut self, _enabled: bool) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn auto_exposure(&self) -> Result<bool> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn set_resolution(&mut self, _width: u32, _height: u32) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn start_streaming(&mut self) -> Result<std::sync::mpsc::Receiver<Frame>> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn stop_streaming(&mut self) -> Result<()> {
        Err(PolarisError::BackendNotAvailable("cameleon".into()))
    }

    fn is_streaming(&self) -> bool {
        false
    }
}
