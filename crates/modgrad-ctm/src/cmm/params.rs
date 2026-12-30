//! Named, flat parameter storage for the Ops-generic core.
//!
//! All trainable tensors live in ONE `Vec<f32>` (so the optimiser is a single
//! `modgrad_traits::optim::adamw_update` over a flat slice) with a table of
//! `(name, offset, rows, cols)` entries. Components register their tensors at
//! construction and keep the returned [`P`] handles; the forward indexes the
//! lifted values by handle. Registration and lookup are the same call, so
//! there is no second, positional list that could fall out of sync.
//!
//! Checkpoints store tensors **by name** (`ParamStore::to_named` /
//! `load_named`), never by position.

use modgrad_autograd::{Ops, Tape, Tensor, Var};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

/// Handle to a registered tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P(pub usize);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

/// How a freshly registered tensor is initialised.
#[derive(Debug, Clone)]
pub enum Init {
    Zeros,
    Ones,
    Const(f32),
    /// `N(0, std²)`.
    Normal(f32),
    /// `U(−a, a)`.
    Uniform(f32),
    /// Copy these values (used to import existing `CtmWeights` tensors).
    From(Vec<f32>),
}

#[derive(Debug, Clone, Default)]
pub struct ParamStore {
    pub data: Vec<f32>,
    pub entries: Vec<Entry>,
}

impl ParamStore {
    pub fn new() -> Self { Self::default() }

    /// Register a `[rows × cols]` tensor; returns its handle.
    pub fn add(&mut self, name: impl Into<String>, rows: usize, cols: usize, init: Init, rng: &mut SimpleRng) -> P {
        let name = name.into();
        assert!(self.entries.iter().all(|e| e.name != name), "duplicate parameter name {name}");
        let n = rows * cols;
        let offset = self.data.len();
        match init {
            Init::Zeros => self.data.extend(std::iter::repeat(0.0).take(n)),
            Init::Ones => self.data.extend(std::iter::repeat(1.0).take(n)),
            Init::Const(c) => self.data.extend(std::iter::repeat(c).take(n)),
            Init::Normal(s) => self.data.extend((0..n).map(|_| rng.next_normal() * s)),
            Init::Uniform(a) => self.data.extend((0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * a)),
            Init::From(v) => {
                assert_eq!(v.len(), n, "Init::From length for {name}");
                self.data.extend_from_slice(&v);
            }
        }
        self.entries.push(Entry { name, offset, rows, cols });
        P(self.entries.len() - 1)
    }

    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }

    pub fn slice(&self, p: P) -> &[f32] {
        let e = &self.entries[p.0];
        &self.data[e.offset..e.offset + e.rows * e.cols]
    }

    pub fn slice_mut(&mut self, p: P) -> &mut [f32] {
        let e = &self.entries[p.0];
        let (o, n) = (e.offset, e.rows * e.cols);
        &mut self.data[o..o + n]
    }

    pub fn find(&self, name: &str) -> Option<P> {
        self.entries.iter().position(|e| e.name == name).map(P)
    }

    /// Lift every tensor into backend values (Eager: copies, Tape: leaves).
    pub fn lift<O: Ops>(&self, o: &mut O) -> Vec<O::Val> {
        self.entries.iter()
            .map(|e| o.constant(Tensor::from_slice(&self.data[e.offset..e.offset + e.rows * e.cols], e.rows, e.cols)))
            .collect()
    }

    /// Gather the gradients of lifted leaves back into the flat layout.
    pub fn collect_grads(&self, grads: &modgrad_autograd::Grads, leaves: &[Var]) -> Vec<f32> {
        let mut g = vec![0.0f32; self.data.len()];
        for (e, v) in self.entries.iter().zip(leaves) {
            g[e.offset..e.offset + e.rows * e.cols].copy_from_slice(&grads.get(*v).data);
        }
        g
    }

    /// Accumulate tape gradients directly into an existing flat buffer (zero per-sample allocation).
    pub fn accumulate_grads(&self, grads: &modgrad_autograd::Grads, leaves: &[Var], dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.data.len());
        for (e, v) in self.entries.iter().zip(leaves) {
            let src = &grads.get(*v).data;
            let out = &mut dst[e.offset..e.offset + e.rows * e.cols];
            for (d, &s) in out.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }

    /// Lift onto a tape and return the leaf handles (for `collect_grads`).
    pub fn lift_tape(&self, t: &mut Tape) -> Vec<Var> { self.lift(t) }

    /// Tensors by name, for checkpoints.
    pub fn to_named(&self) -> Vec<(String, Vec<f32>)> {
        self.entries.iter()
            .map(|e| (e.name.clone(), self.data[e.offset..e.offset + e.rows * e.cols].to_vec()))
            .collect()
    }

    /// Load tensors by name. Every registered tensor must be present with the
    /// right size; extra names in `named` are an error (a mismatched model).
    pub fn load_named(&mut self, named: &[(String, Vec<f32>)]) -> Result<(), String> {
        for (name, v) in named {
            let p = self.find(name).ok_or_else(|| format!("checkpoint tensor {name} not in model"))?;
            let dst = self.slice_mut(p);
            if dst.len() != v.len() { return Err(format!("{name}: size {} vs model {}", v.len(), dst.len())); }
            dst.copy_from_slice(v);
        }
        for e in &self.entries {
            if !named.iter().any(|(n, _)| n == &e.name) { return Err(format!("checkpoint missing {}", e.name)); }
        }
        Ok(())
    }

    /// Parameter count of tensors whose name starts with `prefix`.
    pub fn count_prefix(&self, prefix: &str) -> usize {
        self.entries.iter().filter(|e| e.name.starts_with(prefix)).map(|e| e.rows * e.cols).sum()
    }

    /// Build flat `(offset, rows, cols)` shape descriptors for Muon, splitting
    /// multi-head attention projections (`.wq`, `.wk`, `.wv`) along rows when
    /// `heads > 1 && rows % heads == 0`.
    pub fn muon_head_split_shapes(&self, heads: usize) -> Vec<(usize, usize, usize)> {
        let mut shapes = Vec::with_capacity(self.entries.len() + heads * 3);
        for e in &self.entries {
            let is_qkv =
                e.name.ends_with(".wq") || e.name.ends_with(".wk") || e.name.ends_with(".wv");
            if is_qkv && heads > 1 && e.rows % heads == 0 {
                let d_head = e.rows / heads;
                let stride = d_head * e.cols;
                for h in 0..heads {
                    shapes.push((e.offset + h * stride, d_head, e.cols));
                }
            } else {
                shapes.push((e.offset, e.rows, e.cols));
            }
        }
        shapes
    }

    /// Zero-copy views of a pinned [`GpuParamSlab`] matching `self.entries`.
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    pub fn lift_gpu_slab_eager(&self, slab: &modgrad_autograd::GpuParamSlab) -> Vec<modgrad_autograd::DevBuf> {
        self.entries
            .iter()
            .map(|e| slab.slice(e.offset, e.rows, e.cols))
            .collect()
    }

    /// Register zero-copy leaves on a [`RocmTape`] backed by a pinned [`GpuParamSlab`].
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    pub fn lift_gpu_slab_tape(
        &self,
        tape: &mut modgrad_autograd::RocmTape<'_>,
        slab: &modgrad_autograd::GpuParamSlab,
    ) -> Vec<modgrad_autograd::Var> {
        self.entries
            .iter()
            .map(|e| tape.leaf_view(slab.slice(e.offset, e.rows, e.cols)))
            .collect()
    }

    /// Map lifted leaf `Var`s to their flat byte/element offsets inside the `ParamStore` gradient slab.
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    pub fn leaf_targets(&self, leaves: &[modgrad_autograd::Var]) -> Vec<(modgrad_autograd::Var, usize)> {
        debug_assert_eq!(self.entries.len(), leaves.len());
        self.entries
            .iter()
            .zip(leaves.iter())
            .map(|(e, &v)| (v, e.offset))
            .collect()
    }
}
