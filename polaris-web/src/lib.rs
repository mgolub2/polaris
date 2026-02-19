#[cfg(feature = "cuda")]
mod encode_bc1;
mod encode_jpeg;

#[cfg(feature = "cuda")]
pub use encode_bc1::Bc1Encoder;
pub use encode_jpeg::JpegEncoder;
