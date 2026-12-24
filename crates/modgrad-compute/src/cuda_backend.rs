//! CUDA compute backend stub (cudarc).
//!
//! PTX kernels from the external `candle-kernels` crate were removed so the
//! workspace builds cleanly from a standalone clone. Use `modgrad-device`'s
//! CUDA backend or CPU dispatch instead.
//!
//! Feature-gated: `cargo build --features cuda`

#[cfg(feature = "cuda")]
mod inner {
    use super::super::backend::ComputeBackend;
    use cudarc::driver::CudaDevice;
    use std::sync::Arc;

    /// CUDA compute backend handle (PTX kernels not bundled).
    pub struct CudaBackend {
        dev: Arc<CudaDevice>,
    }

    impl CudaBackend {
        /// Create a CUDA backend on device 0.
        pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
            Err("CUDA PTX ComputeBackend kernels are not bundled; use modgrad-device::cuda or CPU".into())
        }

        /// Create on a specific device ordinal.
        pub fn on_device(_ordinal: usize) -> Result<Self, Box<dyn std::error::Error>> {
            Err("CUDA PTX ComputeBackend kernels are not bundled; use modgrad-device::cuda or CPU".into())
        }

        /// Get the underlying cudarc device.
        pub fn device(&self) -> &Arc<CudaDevice> {
            &self.dev
        }
    }

    impl ComputeBackend for CudaBackend {}
}

#[cfg(feature = "cuda")]
pub use inner::CudaBackend;
