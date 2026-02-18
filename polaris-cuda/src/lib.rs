pub mod buffers;
pub mod kernels;
pub mod processor;

pub use processor::{CudaProcessor, GpuViewMode, ProcessResult};

use thiserror::Error;

#[derive(Error, Debug)]
pub enum CudaError {
    #[error("CUDA driver error: {0}")]
    Driver(#[from] cudarc::driver::DriverError),
    #[error("NVRTC compilation error: {0}")]
    Compile(String),
    #[error("No CUDA device found")]
    NoDevice,
    #[error("Kernel not found: {0}")]
    KernelNotFound(String),
    #[error("Buffer size mismatch: expected {expected}, got {got}")]
    BufferSize { expected: usize, got: usize },
}

pub type Result<T> = std::result::Result<T, CudaError>;
