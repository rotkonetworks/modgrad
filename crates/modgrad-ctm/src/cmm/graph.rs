//! `Graph { blocks, edges }`: CTM blocks composed by one update rule on one
//! clock (docs/design/brain-graph.md).
//!
//! - **One clock (Jacobi).** At tick `t` every block's input is the sum of its
//!   incoming edges, computed from the observation and the blocks' states
//!   after tick `t−1`; then every block takes exactly one step. Order of
//!   evaluation cannot matter.
//! - **One edge type.** `Fixed` is a learned projection. `Routed` is the same
//!   projection scaled by a learned gate `σ(w · z_to + b)` read from the
//!   target's previous state: routing is weights over the same edge set, not
//!   a second wiring path (the old router path dropped the observation).
//! - **Checked at construction** ([`GraphError`]): indices valid; at least one
//!   observation edge; every block reachable from the observation; the
//!   minimum readout tick ≥ the diameter (the largest observation→block
//!   distance), so every block has seen input-derived signal by readout.
//! - **Roles are types** only where the mechanism differs: [`BlockKind`] is
//!   `Plain` or `Memory` (a CMM working memory). Names are plain strings.
//!
//! A single block is the one-block graph, so "graph vs single block" runs
//! through identical code.

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::ctm::{BlockState, Ctm, CtmCoreConfig};
use super::memory::{CmmConfig, CmmMemory, CmmState, NoMemory, Reset};
use super::params::{Init, ParamStore, P};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source { Observation, Block(usize) }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EdgeKind { Fixed, Routed }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge { pub from: Source, pub to: usize, pub kind: EdgeKind }

/// The one role that changes the mechanism.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BlockKind { Plain, Memory(CmmConfig) }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockSpec {
    pub name: String,
    pub kind: BlockKind,
    /// Neurons.
    pub d: usize,
    pub m_s: usize,
    pub nlm_hidden: usize,
    pub n_sync: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphSpec {
    pub obs_dim: usize,
    pub out_dims: usize,
    /// Width of every block's input (the sum of its projected edges).
    pub block_in: usize,
    pub blocks: Vec<BlockSpec>,
    pub edges: Vec<Edge>,
    /// Block whose readout is the graph's answer.
    pub readout: usize,
    /// Fewest ticks the answer is ever read at (training and inference).
    pub min_ticks: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GraphError {
    NoBlocks,
    BadIndex { edge: usize },
    BadReadout(usize),
    NoObservationEdge,
    Unreachable { block: usize, name: String },
    TooFewTicks { min_ticks: usize, diameter: usize },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for GraphError {}

impl GraphSpec {
    /// Shortest edge-count distance from the observation to every block
    /// (`None` = unreachable).
    pub fn distances(&self) -> Vec<Option<usize>> {
        let n = self.blocks.len();
        let mut dist = vec![None; n];
        let mut frontier: Vec<usize> = self.edges.iter()
            .filter(|e| e.from == Source::Observation).map(|e| e.to).collect();
        frontier.sort_unstable();
        frontier.dedup();
        for &b in &frontier { dist[b] = Some(1); }
        let mut depth = 1;
        while !frontier.is_empty() {
            depth += 1;
            let mut next = Vec::new();
            for e in &self.edges {
                if let Source::Block(f) = e.from {
                    if frontier.contains(&f) && dist[e.to].is_none() {
                        dist[e.to] = Some(depth);
                        next.push(e.to);
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            frontier = next;
        }
        dist
    }

    /// The largest observation→block distance (every block reachable).
    pub fn diameter(&self) -> Option<usize> {
        self.distances().into_iter().collect::<Option<Vec<_>>>()?.into_iter().max()
    }

    /// Every construction-time invariant.
    pub fn check(&self) -> Result<(), GraphError> {
        let n = self.blocks.len();
        if n == 0 { return Err(GraphError::NoBlocks); }
        if self.readout >= n { return Err(GraphError::BadReadout(self.readout)); }
        for (i, e) in self.edges.iter().enumerate() {
            let from_ok = match e.from { Source::Observation => true, Source::Block(b) => b < n };
            if !from_ok || e.to >= n { return Err(GraphError::BadIndex { edge: i }); }
        }
        if !self.edges.iter().any(|e| e.from == Source::Observation) {
            return Err(GraphError::NoObservationEdge);
        }
        let dist = self.distances();
        if let Some(b) = dist.iter().position(|d| d.is_none()) {
            return Err(GraphError::Unreachable { block: b, name: self.blocks[b].name.clone() });
        }
        let diameter = dist.into_iter().flatten().max().unwrap();
        if self.min_ticks < diameter {
            return Err(GraphError::TooFewTicks { min_ticks: self.min_ticks, diameter });
        }
        Ok(())
    }
}

enum Block { Plain(Ctm<NoMemory>), Memory(Ctm<CmmMemory>) }

enum State<V: Clone> { Plain(BlockState<V, ()>), Memory(BlockState<V, CmmState<V>>) }

impl<V: Clone> State<V> {
    fn z(&self) -> &V { match self { State::Plain(s) => &s.z, State::Memory(s) => &s.z } }
}

struct EdgeParams { w: P, b: P, gate: Option<(P, P)> }

pub struct Graph {
    pub spec: GraphSpec,
    blocks: Vec<Block>,
    edges: Vec<EdgeParams>,
}

/// One episode's outputs: readout logits per tick, and every block's state
/// before and after the last tick (for the settle penalty).
pub struct GraphRun<V> {
    pub logits: Vec<V>,
    pub z_prev: Vec<V>,
    pub z_last: Vec<V>,
}

impl Graph {
    pub fn build(spec: GraphSpec, store: &mut ParamStore, rng: &mut SimpleRng) -> Result<Graph, GraphError> {
        spec.check()?;
        let blocks = spec.blocks.iter().enumerate().map(|(i, b)| {
            let out = if i == spec.readout { spec.out_dims } else { 1 };
            let cfg = CtmCoreConfig { d_in: spec.block_in, d: b.d, m_s: b.m_s, nlm_hidden: b.nlm_hidden, n_sync: b.n_sync, out_dims: out, syn_depth: 1 };
            let prefix = format!("g.{i}.{}", b.name);
            match &b.kind {
                BlockKind::Plain => Block::Plain(Ctm::build_prefixed(&prefix, cfg, &(), store, rng)),
                BlockKind::Memory(m) => Block::Memory(Ctm::build_prefixed(&prefix, cfg, m, store, rng)),
            }
        }).collect();
        let edges = spec.edges.iter().enumerate().map(|(i, e)| {
            let src = match e.from { Source::Observation => spec.obs_dim, Source::Block(b) => spec.blocks[b].d };
            let w = store.add(format!("g.edge{i}.w"), spec.block_in, src, Init::Normal(1.0 / (src as f32).sqrt()), rng);
            let b = store.add(format!("g.edge{i}.b"), 1, spec.block_in, Init::Zeros, rng);
            let gate = match e.kind {
                EdgeKind::Fixed => None,
                EdgeKind::Routed => Some((
                    store.add(format!("g.edge{i}.gate.w"), 1, spec.blocks[e.to].d, Init::Zeros, rng),
                    store.add(format!("g.edge{i}.gate.b"), 1, 1, Init::Zeros, rng),
                )),
            };
            EdgeParams { w, b, gate }
        }).collect();
        Ok(Graph { spec, blocks, edges })
    }

    /// Run `xs.len()` ticks (`xs[t]` = observation `[batch, obs_dim]`).
    pub fn run<O: Ops>(&self, o: &mut O, p: &[O::Val], xs: &[O::Val], batch: usize) -> GraphRun<O::Val> {
        let mut states: Vec<State<O::Val>> = self.blocks.iter().map(|b| match b {
            Block::Plain(c) => State::Plain(c.init(o, p, batch, &Reset::Learned)),
            Block::Memory(c) => State::Memory(c.init(o, p, batch, &Reset::Learned)),
        }).collect();
        let ones = o.constant(Tensor::from_slice(&vec![1.0f32; self.spec.block_in], 1, self.spec.block_in));
        let mut logits = Vec::with_capacity(xs.len());
        let mut z_prev = Vec::new();
        for (t, x) in xs.iter().enumerate() {
            // Jacobi: every input reads the states after the previous tick.
            let zs: Vec<O::Val> = states.iter().map(|s| s.z().clone()).collect();
            let mut inputs: Vec<Option<O::Val>> = vec![None; self.blocks.len()];
            for (e, ep) in self.spec.edges.iter().zip(&self.edges) {
                let src = match e.from { Source::Observation => x, Source::Block(b) => &zs[b] };
                let mut v = o.linear(src, &p[ep.w.0], Some(&p[ep.b.0]));
                if let Some((gw, gb)) = ep.gate {
                    let g = o.linear(&zs[e.to], &p[gw.0], Some(&p[gb.0]));
                    let g = o.sigmoid(&g);
                    let g = o.matmul(&g, &ones); // [batch, 1] → [batch, block_in]
                    v = o.mul(&v, &g);
                }
                inputs[e.to] = Some(match inputs[e.to].take() { None => v, Some(a) => o.add(&a, &v) });
            }
            if t + 1 == xs.len() { z_prev = zs; }
            let mut out = None;
            for (i, (b, s)) in self.blocks.iter().zip(states.iter_mut()).enumerate() {
                let inp = inputs[i].take().expect("reachable blocks have an input");
                let y = match (b, s) {
                    (Block::Plain(c), State::Plain(s)) => c.step(o, p, s, &inp, batch),
                    (Block::Memory(c), State::Memory(s)) => c.step(o, p, s, &inp, batch),
                    _ => unreachable!("block and state kinds are built together"),
                };
                if i == self.spec.readout { out = Some(y); }
            }
            logits.push(out.unwrap());
        }
        let z_last = states.iter().map(|s| s.z().clone()).collect();
        GraphRun { logits, z_prev, z_last }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(name: &str) -> BlockSpec {
        BlockSpec { name: name.into(), kind: BlockKind::Plain, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 12 }
    }

    fn spec(edges: Vec<Edge>, n: usize, min_ticks: usize) -> GraphSpec {
        GraphSpec { obs_dim: 4, out_dims: 2, block_in: 6, blocks: (0..n).map(|i| blk(&format!("b{i}"))).collect(),
            edges, readout: n - 1, min_ticks }
    }

    fn e(from: Source, to: usize) -> Edge { Edge { from, to, kind: EdgeKind::Fixed } }

    #[test]
    fn construction_checks() {
        use Source::*;
        // Chain obs → 0 → 1 → 2: diameter 3.
        let chain = vec![e(Observation, 0), e(Block(0), 1), e(Block(1), 2)];
        assert_eq!(spec(chain.clone(), 3, 3).diameter(), Some(3));
        assert!(spec(chain.clone(), 3, 3).check().is_ok());
        assert_eq!(spec(chain.clone(), 3, 2).check(), Err(GraphError::TooFewTicks { min_ticks: 2, diameter: 3 }));
        // Block 2 has no path from the observation.
        let cut = vec![e(Observation, 0), e(Block(0), 1), e(Block(2), 2)];
        assert!(matches!(spec(cut, 3, 5).check(), Err(GraphError::Unreachable { block: 2, .. })));
        assert_eq!(spec(vec![e(Block(0), 0)], 1, 1).check(), Err(GraphError::NoObservationEdge));
        assert_eq!(spec(vec![e(Observation, 3)], 2, 1).check(), Err(GraphError::BadIndex { edge: 0 }));
    }

    /// obs → A(plain) → B(memory) ⇄ A, with a routed edge B → A.
    fn mixed() -> (Graph, ParamStore) {
        use Source::*;
        let mut sp = spec(vec![e(Observation, 0), e(Block(0), 1),
            Edge { from: Block(1), to: 0, kind: EdgeKind::Routed }], 2, 2);
        sp.blocks[1].kind = BlockKind::Memory(CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() });
        let mut store = ParamStore::new();
        let g = Graph::build(sp, &mut store, &mut SimpleRng::new(4)).unwrap();
        // Off the init values that sit at kinks/zeros (decay bound, zero gates).
        for en in &store.entries.clone() {
            let r = en.offset..en.offset + en.rows * en.cols;
            if en.name.ends_with("sync.decay") { for v in &mut store.data[r] { *v = 0.3; } }
            else if en.name.ends_with("gamma") || en.name.ends_with("gate.w") { for (k, v) in store.data[r].iter_mut().enumerate() { *v = 0.3 * ((k as f32) * 0.7).sin() + 0.2; } }
        }
        (g, store)
    }

    fn xs(batch: usize, ticks: usize, d: usize, s: f32) -> Vec<Vec<f32>> {
        (0..ticks).map(|t| (0..batch * d).map(|i| ((t * 13 + i) as f32 * s).sin()).collect()).collect()
    }

    fn tape_loss(g: &Graph, store: &ParamStore, x: &[Vec<f32>]) -> (f32, Vec<f32>) {
        use modgrad_autograd::Tape;
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let xv: Vec<_> = x.iter().map(|v| t.constant(Tensor::from_slice(v, 2, 4))).collect();
        let run = g.run(&mut t, &leaves, &xv, 2);
        let mut tot = None;
        for (k, y) in run.logits.iter().enumerate() {
            let l = t.softmax_cross_entropy(*y, vec![k % 2, (k + 1) % 2]);
            tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
        }
        let pen = super::super::ctm::settle_penalty(&mut t, &run.z_prev[1], &run.z_last[1], 0.5);
        let root = t.add(tot.unwrap(), pen);
        let loss = t.vals[root.0].data[0];
        (loss, store.collect_grads(&t.backward(root), &leaves))
    }

    #[test]
    fn eager_and_tape_agree_and_output_depends_on_input() {
        use modgrad_autograd::{Eager, Tape};
        let (g, store) = mixed();
        let (xa, xb) = (xs(2, 4, 4, 0.37), xs(2, 4, 4, 0.91));
        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let run = |o: &mut Eager, x: &[Vec<f32>]| { let xv: Vec<_> = x.iter().map(|v| o.constant(Tensor::from_slice(v, 2, 4))).collect(); g.run(o, &pe, &xv, 2).logits };
        let (ya, yb) = (run(&mut ea, &xa), run(&mut ea, &xb));
        let mut t = Tape::new();
        let pt = store.lift_tape(&mut t);
        let xv: Vec<_> = xa.iter().map(|v| t.constant(Tensor::from_slice(v, 2, 4))).collect();
        let yt = g.run(&mut t, &pt, &xv, 2).logits;
        for (a, b) in ya.iter().zip(&yt) { assert_eq!(a.data, t.vals[b.0].data); }
        let diff: f32 = ya.last().unwrap().data.iter().zip(&yb.last().unwrap().data).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-5, "graph readout independent of input");
    }

    #[test]
    fn gradients_match_finite_differences() {
        let (g, mut store) = mixed();
        let x = xs(2, 4, 4, 0.53);
        let (_, grad) = tape_loss(&g, &store, &x);
        let mut probe = SimpleRng::new(9);
        let mut worst = 0.0f32;
        for _ in 0..60 {
            let i = probe.below(store.data.len());
            let mut best = f32::MAX;
            for eps in [3e-3f32, 1e-3] {
                let orig = store.data[i];
                store.data[i] = orig + eps; let (lp, _) = tape_loss(&g, &store, &x);
                store.data[i] = orig - eps; let (lm, _) = tape_loss(&g, &store, &x);
                store.data[i] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                best = best.min((fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2));
            }
            if best > 5e-2 {
                let en = store.entries.iter().find(|en| i >= en.offset && i < en.offset + en.rows * en.cols).unwrap();
                eprintln!("FD MISMATCH {} rel {best}", en.name);
            }
            worst = worst.max(best);
        }
        assert!(worst < 5e-2, "graph FD worst rel {worst}");
    }
}
