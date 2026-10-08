//! Arm-1 (task #56), Slice 1b — the VIN replacement: a size-agnostic
//! CONV-RECURRENT net that IS the decision-maker (no folded VIN, no BFS-move
//! imitation). A shared 3×3 conv block iterated T times over the maze grid →
//! per-cell distance-to-goal field; the move comes from greedy descent on that
//! field (scored by the maze_reach_eval instrument).
//!
//! Because every op is a conv, the SAME weights run at any H×W — that's what
//! makes size/OOD generalization even askable (a flat net can't).
//!
//! This file is step 1: FORWARD only, proven size-agnostic. Backward + gradcheck
//! come next (the bug-sensitive part — no result is claimed until gradcheck passes).
//!
//! Run: `cargo test -p modgrad-ctm --test maze_ctm_model -- --nocapture`

// tiny deterministic RNG for weight init
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    // ~N(0,1) via sum of 6 uniforms (crude, fine for init)
    fn normal(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..6 {
            s += (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        }
        (s - 3.0) * 0.5
    }
}

/// 3×3 same-conv (stride 1, zero pad 1). Weights `[out_c × in_c × 3 × 3]`.
struct Conv3x3 {
    w: Vec<f32>,
    b: Vec<f32>,
    in_c: usize,
    out_c: usize,
}

impl Conv3x3 {
    fn new(in_c: usize, out_c: usize, rng: &mut Rng) -> Self {
        // He-ish init: scale by sqrt(2 / fan_in).
        let fan_in = in_c * 9;
        let scale = (2.0 / fan_in as f32).sqrt();
        let w = (0..out_c * in_c * 9).map(|_| rng.normal() * scale).collect();
        let b = vec![0.0f32; out_c];
        Self { w, b, in_c, out_c }
    }

    /// `x`: `[in_c × h × w]` → `[out_c × h × w]`.
    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out_c * h * w];
        for oc in 0..self.out_c {
            let bias = self.b[oc];
            for oy in 0..h {
                for ox in 0..w {
                    let mut acc = bias;
                    for ic in 0..self.in_c {
                        for ky in 0..3usize {
                            let iy = oy as isize + ky as isize - 1;
                            if iy < 0 || iy as usize >= h {
                                continue;
                            }
                            for kx in 0..3usize {
                                let ix = ox as isize + kx as isize - 1;
                                if ix < 0 || ix as usize >= w {
                                    continue;
                                }
                                let xv = x[(ic * h + iy as usize) * w + ix as usize];
                                let wv = self.w[((oc * self.in_c + ic) * 3 + ky) * 3 + kx];
                                acc += wv * xv;
                            }
                        }
                    }
                    y[(oc * h + oy) * w + ox] = acc;
                }
            }
        }
        y
    }
}

fn relu(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
}

/// The recurrent conv net: encode → T shared residual conv ticks → read one
/// scalar (distance) per cell. Weight-shared across ticks = "iterate the same
/// operator longer," the adaptive-compute thesis under test.
struct ConvRecNet {
    enc: Conv3x3,  // in_c → hidden
    rec: Conv3x3,  // hidden → hidden (SHARED across ticks)
    read: Conv3x3, // hidden → 1
    hidden: usize,
}

impl ConvRecNet {
    fn new(in_c: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        Self {
            enc: Conv3x3::new(in_c, hidden, &mut rng),
            rec: Conv3x3::new(hidden, hidden, &mut rng),
            read: Conv3x3::new(hidden, 1, &mut rng),
            hidden,
        }
    }

    /// `input`: `[in_c × h × w]` → distance field `[h × w]`. `ticks` = number of
    /// shared recurrent applications (the test-time-compute knob).
    fn forward(&self, input: &[f32], h: usize, w: usize, ticks: usize) -> Vec<f32> {
        let mut s = self.enc.forward(input, h, w);
        relu(&mut s);
        for _ in 0..ticks {
            let mut d = self.rec.forward(&s, h, w);
            // residual + relu (highway-lite): s ← relu(s + rec(s))
            for (si, di) in s.iter_mut().zip(d.iter()) {
                *si += *di;
            }
            let _ = &mut d;
            relu(&mut s);
        }
        // read → [1 × h × w] == [h × w]
        self.read.forward(&s, h, w)
    }
}

#[test]
fn conv_rec_net_is_size_agnostic() {
    let in_c = 2; // channel 0 = open-mask, channel 1 = goal-onehot
    let hidden = 16;
    let net = ConvRecNet::new(in_c, hidden, 0xC0FFEE);

    // run the SAME weights at two grid sizes — this is the whole point.
    for &size in &[15usize, 31] {
        let n = size * size;
        // dummy input: open everywhere, goal at center.
        let mut input = vec![0.0f32; in_c * n];
        for i in 0..n {
            input[i] = 1.0; // open-mask
        }
        input[n + (size / 2) * size + size / 2] = 1.0; // goal-onehot

        let field = net.forward(&input, size, size, 12);
        assert_eq!(field.len(), n, "output must be one distance per cell");
        assert!(field.iter().all(|x| x.is_finite()), "field must be finite at {size}");
        let (mn, mx) = field.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        println!("size {size:>2}: field len {n:>4}  range [{mn:.3}, {mx:.3}]  (same weights)");
    }

    // ticks are a runtime knob, not a shape change — more ticks still valid.
    let size = 15;
    let n = size * size;
    let mut input = vec![1.0f32; in_c * n];
    input[n] = 1.0;
    for &t in &[1usize, 8, 40] {
        let f = net.forward(&input, size, size, t);
        assert_eq!(f.len(), n);
        assert!(f.iter().all(|x| x.is_finite()), "field finite at ticks={t}");
    }
    println!("size-agnostic forward OK; ticks knob 1..40 OK. (forward only — gradcheck next)");
}
