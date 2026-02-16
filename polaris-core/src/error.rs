use crate::pixel_format::PixelFormat;

pub type Result<T> = std::result::Result<T, PolarisError>;

#[derive(Debug, thiserror::Error)]
pub enum PolarisError {
    #[error("no camera connected")]
    NotConnected,

    #[error("camera already connected")]
    AlreadyConnected,

    #[error("camera not found: {0}")]
    CameraNotFound(String),

    #[error("already streaming")]
    AlreadyStreaming,

    #[error("not streaming")]
    NotStreaming,

    #[error("backend not available: {0}")]
    BackendNotAvailable(String),

    #[error("unsupported pixel format: {0:?}")]
    UnsupportedPixelFormat(PixelFormat),

    #[error("invalid frame dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("parameter out of range: {name} = {value} (valid: {min}..={max})")]
    ParameterOutOfRange {
        name: String,
        value: f64,
        min: f64,
        max: f64,
    },

    #[error("{0}")]
    Other(String),
}
