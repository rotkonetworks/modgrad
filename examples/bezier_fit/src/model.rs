//! Boundary-Bezier regressor built from modgrad ops.
//!
//! modgrad has NO autograd — the backward pass is hand-composed here,
//! following the pattern in `modgrad-transformer/src/train.rs`.
//!
//! Architecture (see task spec):
//!   mask [n×1×H×W]
//!    → Conv2d(1→32,  k3,s2,p1) → leaky_relu
//!    → Conv2d(32→64, k3,s2,p1) → leaky_relu
//!    → Conv2d(64→128,k3,s2,p1) → leaky_relu
//!    → global avg pool → 128-d
//!    → Linear(128→256) → SiLU
//!    → Linear(256→2N)
//!
//! modgrad building blocks used:
//!   - `modgrad_codec::retina::Conv2d` (forward_with_patches / backward)
//!   - `modgrad_compute::tensor::{Tensor, linear_forward, linear_backward,
//!      silu_forward, silu_backward}`
//!   - `modgrad_training::optim::{AdamW, AdamWState, OptimizerConfig, Optimizer}`
//!
//! Layouts:
//!   - Conv "flat" layout: `[ch × (n·np)]`, column = b*np + p  (what
//!     `Conv2d::forward_with_patches` returns and `backward` consumes).
//!   - Conv "image" layout: `[n × ch × np]`, index = b*ch*np + c*np + p
//!     (what `Conv2d::forward_with_patches` expects as input).

use modgrad_codec::retina::Conv2d;
use modgrad_compute::tensor::{
    linear_backward, linear_forward, silu_backward, silu_forward, Tensor,
};
use modgrad_training::optim::{AdamW, AdamWState, Optimizer, OptimizerConfig};

use crate::synth::N_CTRL;

const LEAK: f32 = 0.1; // leaky_relu slope (matches retina.rs)

fn leaky_relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= LEAK;
        }
    }
}
/// Backward through leaky_relu given the POST-activation values (post<0
/// ⟺ pre<0). Mirrors retina.rs `leaky_relu_backward`.
fn leaky_relu_backward(d: &mut [f32], post: &[f32]) {
    for (g, &p) in d.iter_mut().zip(post) {
        if p < 0.0 {
            *g *= LEAK;
        }
    }
}

/// flat `[ch × (n·np)]` → image `[n × ch × np]`.
fn flat_to_images(flat: &[f32], n: usize, ch: usize, np: usize) -> Vec<f32> {
    let total = n * np;
    let mut out = vec![0.0f32; n * ch * np];
    for b in 0..n {
        for c in 0..ch {
            let src = c * total + b * np;
            let dst = b * ch * np + c * np;
            out[dst..dst + np].copy_from_slice(&flat[src..src + np]);
        }
    }
    out
}
/// image `[n × ch × np]` → flat `[ch × (n·np)]` (inverse of above).
fn images_to_flat(img: &[f32], n: usize, ch: usize, np: usize) -> Vec<f32> {
    let total = n * np;
    let mut out = vec![0.0f32; ch * total];
    for b in 0..n {
        for c in 0..ch {
            let src = b * ch * np + c * np;
            let dst = c * total + b * np;
            out[dst..dst + np].copy_from_slice(&img[src..src + np]);
        }
    }
    out
}

pub struct Model {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub conv3: Conv2d,
    pub w1: Tensor, // [256 × 128]
    pub b1: Vec<f32>,
    pub w2: Tensor, // [2N × 256]
    pub b2: Vec<f32>,
    pub h: usize,
    pub w: usize,
}

/// Everything cached from forward that backward needs.
pub struct Cache {
    n: usize,
    // conv spatial dims
    oh1: usize, ow1: usize,
    oh2: usize, ow2: usize,
    oh3: usize, ow3: usize,
    // im2col buffers
    col1: Vec<f32>,
    col2: Vec<f32>,
    col3: Vec<f32>,
    // post-activation flat buffers (for leaky backward)
    post1: Vec<f32>,
    post2: Vec<f32>,
    post3: Vec<f32>,
    pooled: Tensor, // [n × 128]
    h_pre: Tensor,  // [n × 256] pre-SiLU
    h_act: Tensor,  // [n × 256] post-SiLU
}

pub const HID: usize = 256;
pub const C1: usize = 32;
pub const C2: usize = 64;
pub const C3: usize = 128;
pub const OUT: usize = 2 * N_CTRL;

fn rng_normal(state: &mut u64, scale: f32) -> f32 {
    // Box-Muller-ish via two LCG uniforms.
    let u = |s: &mut u64| -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32).clamp(1e-7, 1.0 - 1e-7)
    };
    let u1 = u(state);
    let u2 = u(state);
    let mag = (-2.0 * u1.ln()).sqrt();
    mag * (2.0 * std::f32::consts::PI * u2).cos() * scale
}

impl Model {
    pub fn new(h: usize, w: usize) -> Self {
        // He-ish init for the linear layers.
        let mut s = 0xC0FFEEu64;
        let w1_scale = (2.0 / C3 as f32).sqrt();
        let w2_scale = (2.0 / HID as f32).sqrt();
        let w1: Vec<f32> = (0..HID * C3).map(|_| rng_normal(&mut s, w1_scale)).collect();
        let w2: Vec<f32> = (0..OUT * HID).map(|_| rng_normal(&mut s, w2_scale)).collect();
        Self {
            conv1: Conv2d::new(1, C1, 3, 2, 1),
            conv2: Conv2d::new(C1, C2, 3, 2, 1),
            conv3: Conv2d::new(C2, C3, 3, 2, 1),
            w1: Tensor::from_slice(&w1, HID, C3),
            b1: vec![0.0; HID],
            w2: Tensor::from_slice(&w2, OUT, HID),
            b2: vec![0.0; OUT],
            h,
            w,
        }
    }

    /// Forward on a batch of `n` masks packed `[n × 1 × H × W]`.
    /// Returns (predictions `[n × 2N]`, cache).
    pub fn forward(&self, masks: &[f32], n: usize) -> (Tensor, Cache) {
        let (h, w) = (self.h, self.w);

        // --- conv1 ---
        let (y1, oh1, ow1, col1) = self.conv1.forward_with_patches(masks, n, h, w);
        let mut post1 = y1;
        leaky_relu_inplace(&mut post1);
        let np1 = oh1 * ow1;
        let img1 = flat_to_images(&post1, n, C1, np1);

        // --- conv2 ---
        let (y2, oh2, ow2, col2) = self.conv2.forward_with_patches(&img1, n, oh1, ow1);
        let mut post2 = y2;
        leaky_relu_inplace(&mut post2);
        let np2 = oh2 * ow2;
        let img2 = flat_to_images(&post2, n, C2, np2);

        // --- conv3 ---
        let (y3, oh3, ow3, col3) = self.conv3.forward_with_patches(&img2, n, oh2, ow2);
        let mut post3 = y3;
        leaky_relu_inplace(&mut post3);
        let np3 = oh3 * ow3;

        // --- global average pool: post3 flat [128 × (n·np3)] → [n × 128] ---
        let total3 = n * np3;
        let mut pooled = Tensor::zeros(n, C3);
        for b in 0..n {
            for c in 0..C3 {
                let base = c * total3 + b * np3;
                let s: f32 = post3[base..base + np3].iter().sum();
                pooled.data[b * C3 + c] = s / np3 as f32;
            }
        }

        // --- Linear(128→256) → SiLU ---
        let h_pre = linear_forward(&pooled, &self.w1, &self.b1);
        let h_act = silu_forward(&h_pre);

        // --- Linear(256→2N) ---
        let pred = linear_forward(&h_act, &self.w2, &self.b2);

        let cache = Cache {
            n, oh1, ow1, oh2, ow2, oh3, ow3,
            col1, col2, col3, post1, post2, post3,
            pooled, h_pre, h_act,
        };
        (pred, cache)
    }

    /// Backward. `d_pred` is dL/dpred `[n × 2N]` (already scaled by 2/OUT,
    /// NOT by 1/n — linear_backward supplies the 1/n on weight grads, and
    /// we divide conv grads by n manually for a consistent mean gradient).
    /// Returns per-parameter gradient buffers in a `Grads`.
    pub fn backward(&self, d_pred: &Tensor, c: &Cache) -> Grads {
        let n = c.n;

        // --- Linear2 backward ---
        let (d_hact, dw2, db2) = linear_backward(d_pred, &c.h_act, &self.w2);
        // --- SiLU backward ---
        let d_hpre = silu_backward(&d_hact, &c.h_pre);
        // --- Linear1 backward ---
        let (d_pooled, dw1, db1) = linear_backward(&d_hpre, &c.pooled, &self.w1);

        // --- pool backward: d_pooled [n×128] → d_post3 flat [128×(n·np3)] ---
        let np3 = c.oh3 * c.ow3;
        let total3 = n * np3;
        let mut d_post3 = vec![0.0f32; C3 * total3];
        let inv = 1.0 / np3 as f32;
        for b in 0..n {
            for cc in 0..C3 {
                let g = d_pooled.data[b * C3 + cc] * inv;
                let base = cc * total3 + b * np3;
                for p in 0..np3 {
                    d_post3[base + p] = g;
                }
            }
        }

        // --- conv3 backward ---
        leaky_relu_backward(&mut d_post3, &c.post3);
        let (mut dw3c, mut db3c, d_in3) =
            self.conv3.backward(&d_post3, &c.col3, n, c.oh2, c.ow2, c.oh3, c.ow3);
        scale_inplace(&mut dw3c, 1.0 / n as f32);
        scale_inplace(&mut db3c, 1.0 / n as f32);

        // d_in3 image [n×64×np2] → flat, then leaky backward vs post2
        let np2 = c.oh2 * c.ow2;
        let mut d_post2 = images_to_flat(&d_in3, n, C2, np2);
        leaky_relu_backward(&mut d_post2, &c.post2);
        let (mut dw2c, mut db2c, d_in2) =
            self.conv2.backward(&d_post2, &c.col2, n, c.oh1, c.ow1, c.oh2, c.ow2);
        scale_inplace(&mut dw2c, 1.0 / n as f32);
        scale_inplace(&mut db2c, 1.0 / n as f32);

        // d_in2 image [n×32×np1] → flat, leaky backward vs post1
        let np1 = c.oh1 * c.ow1;
        let mut d_post1 = images_to_flat(&d_in2, n, C1, np1);
        leaky_relu_backward(&mut d_post1, &c.post1);
        let (mut dw1c, mut db1c, _d_in1) =
            self.conv1.backward(&d_post1, &c.col1, n, self.h, self.w, c.oh1, c.ow1);
        scale_inplace(&mut dw1c, 1.0 / n as f32);
        scale_inplace(&mut db1c, 1.0 / n as f32);

        Grads {
            dw1c, db1c, dw2c, db2c, dw3c, db3c,
            dw1: dw1.data, db1, dw2: dw2.data, db2,
        }
    }
}

fn scale_inplace(v: &mut [f32], s: f32) {
    for x in v.iter_mut() {
        *x *= s;
    }
}

pub struct Grads {
    pub dw1c: Vec<f32>, pub db1c: Vec<f32>,
    pub dw2c: Vec<f32>, pub db2c: Vec<f32>,
    pub dw3c: Vec<f32>, pub db3c: Vec<f32>,
    pub dw1: Vec<f32>, pub db1: Vec<f32>,
    pub dw2: Vec<f32>, pub db2: Vec<f32>,
}

/// AdamW state for every parameter group.
pub struct Opt {
    cfg: OptimizerConfig,
    s_w1c: AdamWState, s_b1c: AdamWState,
    s_w2c: AdamWState, s_b2c: AdamWState,
    s_w3c: AdamWState, s_b3c: AdamWState,
    s_w1: AdamWState, s_b1: AdamWState,
    s_w2: AdamWState, s_b2: AdamWState,
}

impl Opt {
    pub fn new(m: &Model, cfg: OptimizerConfig) -> Self {
        Self {
            s_w1c: AdamW::init(m.conv1.weight.len(), &cfg),
            s_b1c: AdamW::init(m.conv1.bias.len(), &cfg),
            s_w2c: AdamW::init(m.conv2.weight.len(), &cfg),
            s_b2c: AdamW::init(m.conv2.bias.len(), &cfg),
            s_w3c: AdamW::init(m.conv3.weight.len(), &cfg),
            s_b3c: AdamW::init(m.conv3.bias.len(), &cfg),
            s_w1: AdamW::init(m.w1.data.len(), &cfg),
            s_b1: AdamW::init(m.b1.len(), &cfg),
            s_w2: AdamW::init(m.w2.data.len(), &cfg),
            s_b2: AdamW::init(m.b2.len(), &cfg),
            cfg,
        }
    }

    pub fn step(&mut self, m: &mut Model, g: Grads, lr: f32) {
        let clip = self.cfg.grad_clip;
        macro_rules! upd {
            ($w:expr, $grad:expr, $st:expr) => {
                // AdamWState is not Copy; swap out, step, put back.
                let st = std::mem::replace(&mut $st, AdamW::init(0, &self.cfg));
                $st = AdamW::step($w, &$grad, st, lr, clip);
            };
        }
        upd!(&mut m.conv1.weight, g.dw1c, self.s_w1c);
        upd!(&mut m.conv1.bias, g.db1c, self.s_b1c);
        upd!(&mut m.conv2.weight, g.dw2c, self.s_w2c);
        upd!(&mut m.conv2.bias, g.db2c, self.s_b2c);
        upd!(&mut m.conv3.weight, g.dw3c, self.s_w3c);
        upd!(&mut m.conv3.bias, g.db3c, self.s_b3c);
        upd!(&mut m.w1.data, g.dw1, self.s_w1);
        upd!(&mut m.b1, g.db1, self.s_b1);
        upd!(&mut m.w2.data, g.dw2, self.s_w2);
        upd!(&mut m.b2, g.db2, self.s_b2);
    }
}

/// Mean-squared-error loss and its gradient wrt predictions.
/// Returns (mean MSE over all n*OUT elements, d_pred where each element
/// is 2*(pred-gt)/OUT — the 1/n is applied downstream by linear_backward).
pub fn mse_loss(pred: &Tensor, gt: &Tensor) -> (f32, Tensor) {
    let n = pred.rows;
    let out = pred.cols;
    let mut d = Tensor::zeros(n, out);
    let mut loss = 0.0f32;
    for i in 0..n * out {
        let diff = pred.data[i] - gt.data[i];
        loss += diff * diff;
        d.data[i] = 2.0 * diff / out as f32;
    }
    (loss / (n * out) as f32, d)
}
