//! Tensor storage — reused from `modgrad-compute` (2D row-major slab), the same
//! type the kernels operate on. We add only two tiny helpers; no reimplementation.

pub use modgrad_compute::tensor::Tensor;

/// Construct from owned data (avoids the copy `Tensor::from_slice` would make).
pub(crate) fn owned(data: Vec<f32>, rows: usize, cols: usize) -> Tensor {
    debug_assert_eq!(data.len(), rows * cols);
    Tensor { data, rows, cols }
}

/// Zero tensor with the same shape.
pub(crate) fn zeros_like(t: &Tensor) -> Tensor {
    Tensor::zeros(t.rows, t.cols)
}
