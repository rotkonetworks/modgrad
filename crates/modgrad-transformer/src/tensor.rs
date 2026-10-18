//! Typed tensor: compile-time dimension tagging.
//!
//! `Tensor2<R, C>` is a row-major matrix where R and C are dimension newtypes.
//! This prevents passing the wrong projection matrix to the wrong operation.

use std::marker::PhantomData;

/// bf16 bits → f32 (exact: bf16 is the upper half of an f32).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// f32 → bf16 bits, round to nearest even (NaN stays NaN).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() { return ((bits >> 16) | 0x40) as u16; }
    let round = 0x7FFF + ((bits >> 16) & 1);
    ((bits + round) >> 16) as u16
}

/// Read-only view of a weight matrix's storage, for kernels that accept
/// either precision (they widen bf16 to f32 per tile and accumulate in f32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightView<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl WeightView<'_> {
    pub fn len(&self) -> usize { match self { WeightView::F32(w) => w.len(), WeightView::Bf16(w) => w.len() } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

/// A frozen weight's copy in device memory (uploaded once, explicitly; see
/// `GptModel::upload_weights_to_device`). Opaque here: the backend that
/// made it reads it back. `bf16` says which precision it holds.
pub struct DeviceWeight { pub handle: Box<dyn std::any::Any + Send + Sync>, pub bf16: bool, pub rows: usize, pub cols: usize }

impl std::fmt::Debug for DeviceWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceWeight({}×{}, {})", self.rows, self.cols, if self.bf16 { "bf16" } else { "f32" })
    }
}

/// A 2D row-major tensor tagged with dimension newtypes.
///
/// The phantom types R and C carry the semantic meaning (e.g., ModelDim, HeadDim)
/// but the actual shape is stored as plain usize for runtime flexibility.
///
/// Storage is f32 (`data`) or bf16 (`bf16`), never both: a bf16 tensor has an
/// empty `data`. bf16 is for frozen weights read through [`Tensor2::view`];
/// the f32 accessors (`as_slice`, `row`, …) refuse a bf16 tensor, so paths
/// that train or upload f32 fail loudly instead of reading nothing.
#[derive(Debug, Clone)]
pub struct Tensor2<R, C> {
    pub data: Vec<f32>,
    pub bf16: Vec<u16>,
    pub rows: usize,
    pub cols: usize,
    /// Device copy of a frozen weight, if uploaded. Must not outlive a change
    /// to the host data: the f32 mutators drop it.
    pub dev: Option<std::sync::Arc<DeviceWeight>>,
    _phantom: PhantomData<(R, C)>,
}

impl<R, C> Tensor2<R, C> {
    /// Create a new tensor, verifying data length matches shape.
    pub fn new(data: Vec<f32>, rows: usize, cols: usize) -> Option<Self> {
        if data.len() == rows * cols {
            Some(Self { data, bf16: Vec::new(), rows, cols, dev: None, _phantom: PhantomData })
        } else {
            None
        }
    }

    /// Create a zero-filled tensor.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0; rows * cols],
            bf16: Vec::new(),
            rows,
            cols,
            dev: None,
            _phantom: PhantomData,
        }
    }

    /// A bf16-stored tensor from raw bf16 bits.
    pub fn new_bf16(bits: Vec<u16>, rows: usize, cols: usize) -> Option<Self> {
        (bits.len() == rows * cols && rows * cols > 0)
            .then(|| Self { data: Vec::new(), bf16: bits, rows, cols, dev: None, _phantom: PhantomData })
    }

    pub fn is_bf16(&self) -> bool { !self.bf16.is_empty() }

    /// Convert to bf16 storage (round to nearest even), freeing the f32.
    /// Exact for weights that were bf16 to begin with.
    pub fn into_bf16(mut self) -> Self { self.make_bf16(); self }

    /// [`into_bf16`](Self::into_bf16) in place.
    pub fn make_bf16(&mut self) {
        self.dev = None;
        if !self.is_bf16() && !self.data.is_empty() {
            self.bf16 = self.data.iter().map(|&x| f32_to_bf16(x)).collect();
            self.data = Vec::new();
        }
    }

    /// Add i.i.d. N(0, sigma²) noise to every weight (a seeded stream; bf16
    /// storage is widened, perturbed and rounded back). Drops any device copy.
    pub fn add_gaussian(&mut self, sigma: f32, seed: u64) {
        self.dev = None;
        let mut s = seed;
        let mut next = move || {
            // splitmix64 → uniform in (0, 1]
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 + f64::EPSILON
        };
        let mut gauss = move || ((-2.0 * next().ln()).sqrt() * (std::f64::consts::TAU * next()).cos()) as f32 * sigma;
        if self.is_bf16() {
            for b in &mut self.bf16 { *b = f32_to_bf16(bf16_to_f32(*b) + gauss()); }
        } else {
            for x in &mut self.data { *x += gauss(); }
        }
    }

    #[track_caller]
    fn f32_only(&self) {
        assert!(!self.is_bf16(), "Tensor2 {}×{} is stored as bf16; this path needs f32 weights (read it through view())", self.rows, self.cols);
    }

    /// The storage, whichever precision it is.
    #[inline]
    pub fn view(&self) -> WeightView<'_> {
        if self.is_bf16() { WeightView::Bf16(&self.bf16) } else { WeightView::F32(&self.data) }
    }

    /// The whole matrix as f32: borrowed if stored f32, widened if bf16.
    pub fn to_f32(&self) -> std::borrow::Cow<'_, [f32]> {
        if self.is_bf16() { std::borrow::Cow::Owned(self.bf16.iter().map(|&b| bf16_to_f32(b)).collect()) }
        else { std::borrow::Cow::Borrowed(&self.data) }
    }

    /// Row `r` widened to f32 (a copy), for either precision.
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let span = r * self.cols..(r + 1) * self.cols;
        if self.is_bf16() { self.bf16[span].iter().map(|&b| bf16_to_f32(b)).collect() } else { self.data[span].to_vec() }
    }

    /// Row slice (no copy). f32 storage only.
    #[inline]
    #[track_caller]
    pub fn row(&self, r: usize) -> &[f32] {
        self.f32_only();
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Mutable row slice. f32 storage only.
    #[inline]
    #[track_caller]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        self.f32_only();
        self.dev = None;
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Full data as slice. f32 storage only.
    #[inline]
    #[track_caller]
    pub fn as_slice(&self) -> &[f32] { self.f32_only(); &self.data }

    /// Full data as mutable slice. f32 storage only.
    #[inline]
    #[track_caller]
    pub fn as_mut_slice(&mut self) -> &mut [f32] { self.f32_only(); self.dev = None; &mut self.data }
}

/// A 1D vector tagged with a dimension newtype.
#[derive(Debug, Clone)]
pub struct Tensor1<D> {
    pub data: Vec<f32>,
    _phantom: PhantomData<D>,
}

impl<D> Tensor1<D> {
    pub fn new(data: Vec<f32>) -> Self {
        Self { data, _phantom: PhantomData }
    }

    pub fn zeros(len: usize) -> Self {
        Self { data: vec![0.0; len], _phantom: PhantomData }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] { &self.data }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] { &mut self.data }

    #[inline]
    pub fn len(&self) -> usize { self.data.len() }

    #[inline]
    pub fn is_empty(&self) -> bool { self.data.is_empty() }
}

/// Bias-free weight matrix for transformer linears.
/// Distinct from the existing `Linear` (which has bias) in ctm.rs.
pub type WeightMatrix<R, C> = Tensor2<R, C>;

#[cfg(test)]
mod bf16_tests {
    use super::*;

    #[test]
    fn bf16_round_trip_and_rounding() {
        // Values that are already bf16 survive exactly.
        for x in [0.0f32, 1.0, -2.5, 3.140625, 1e-20, -6.5e30] {
            let b = f32_to_bf16(x);
            assert_eq!(bf16_to_f32(f32_to_bf16(bf16_to_f32(b))), bf16_to_f32(b));
        }
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        // Round to nearest even: 1 + 2^-8 is halfway between 1 and 1 + 2^-7.
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 3.0 / 256.0)), 1.0 + 4.0 / 256.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn bf16_tensor_refuses_f32_access() {
        let t: Tensor2<(), ()> = Tensor2::new(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap().into_bf16();
        assert!(t.is_bf16() && t.data.is_empty());
        assert_eq!(t.row_f32(1), vec![3.0, 4.0]);
        assert!(matches!(t.view(), WeightView::Bf16(b) if b.len() == 4));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.as_slice().len())).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_noise_has_the_asked_scale_and_is_seeded() {
        let mut a: Tensor2<(), ()> = Tensor2::zeros(200, 500);
        a.add_gaussian(0.0025, 7);
        let x = a.as_slice();
        let m = x.iter().sum::<f32>() / x.len() as f32;
        let sd = (x.iter().map(|v| (v - m).powi(2)).sum::<f32>() / x.len() as f32).sqrt();
        assert!(m.abs() < 5e-5 && (sd - 0.0025).abs() < 5e-5, "mean {m} sd {sd}");
        let mut b: Tensor2<(), ()> = Tensor2::zeros(200, 500);
        b.add_gaussian(0.0025, 7);
        assert_eq!(a.as_slice(), b.as_slice());
        let mut c = Tensor2::<(), ()>::new(vec![0.5; 64], 8, 8).unwrap().into_bf16();
        let before = c.bf16.clone();
        c.add_gaussian(0.0, 1);
        assert_eq!(c.bf16, before);
    }
}
