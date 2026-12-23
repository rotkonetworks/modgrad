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

use super::ctm::{BlockState, CoreOptions, Ctm, CtmCoreConfig};
use super::memory::{CmmConfig, CmmMemory, CmmState, NoMemory, Reset};
use super::params::{Init, ParamStore, P};

fn default_one() -> usize { 1 }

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
    /// Per-block `SynapseUNET` depth (`1` = single GLU layer; `4..8` = U-Net).
    #[serde(default = "default_one")]
    pub syn_depth: usize,
    /// Multi-clock divider (`1` = fires every step; `N > 1` = slow hierarchical
    /// block firing every `N`-th step over a differentiable EMA of its inputs,
    /// holding its `z` across intermediate steps).
    #[serde(default = "default_one")]
    pub clock_div: usize,
    /// Internal CTM deliberation ticks per firing (`1` = standard single tick;
    /// `K > 1` = multi-tick deliberation via `Ctm::step_ticks` with 0 extra params).
    #[serde(default = "default_one")]
    pub inner_ticks: usize,
}

impl BlockSpec {
    pub fn new(name: impl Into<String>, kind: BlockKind, d: usize, m_s: usize, nlm_hidden: usize, n_sync: usize) -> Self {
        Self {
            name: name.into(),
            kind,
            d,
            m_s,
            nlm_hidden,
            n_sync,
            syn_depth: 1,
            clock_div: 1,
            inner_ticks: 1,
        }
    }

    pub fn with_syn_depth(mut self, syn_depth: usize) -> Self {
        self.syn_depth = syn_depth.max(1);
        self
    }

    pub fn with_clock_div(mut self, clock_div: usize) -> Self {
        self.clock_div = clock_div.max(1);
        self
    }

    pub fn with_inner_ticks(mut self, inner_ticks: usize) -> Self {
        self.inner_ticks = inner_ticks.max(1);
        self
    }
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

#[derive(Clone)]
enum State<V: Clone> { Plain(BlockState<V, ()>), Memory(BlockState<V, CmmState<V>>) }

impl<V: Clone> State<V> {
    fn z(&self) -> &V { match self { State::Plain(s) => &s.z, State::Memory(s) => &s.z } }
    fn ltm_b(&self) -> Option<&V> {
        match self {
            State::Plain(_) => None,
            State::Memory(s) => Some(&s.memory().b),
        }
    }
}

/// Carried streaming state of a [`Graph`] across ticks (supports both `Eager`
/// real-time inference and `Tape` truncated-BPTT training).
#[derive(Clone)]
pub struct GraphState<V: Clone> {
    states: Vec<State<V>>,
    inp_ema: Vec<Option<V>>,
    last_out: Option<V>,
    step_idx: usize,
}

impl<V: Clone> GraphState<V> {
    /// Post-activation `z` of block `idx`.
    pub fn z(&self, idx: usize) -> &V { self.states[idx].z() }
    /// Working-memory bank `B` of block `idx` (if it is a `BlockKind::Memory` block).
    pub fn ltm_b(&self, idx: usize) -> Option<&V> { self.states[idx].ltm_b() }
    /// Outer steps taken since [`Graph::init`].
    pub fn steps(&self) -> usize { self.step_idx }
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
        Self::build_with(spec, CoreOptions::default(), store, rng)
    }

    /// Like [`Self::build`] with explicit [`CoreOptions`] (e.g. [`CoreOptions::cmm_v4`]).
    /// Blocks with `syn_depth > 1` automatically disable redundant `syn_out_ln`.
    pub fn build_with(spec: GraphSpec, opts: CoreOptions, store: &mut ParamStore, rng: &mut SimpleRng) -> Result<Graph, GraphError> {
        spec.check()?;
        let blocks = spec.blocks.iter().enumerate().map(|(i, b)| {
            let out = if i == spec.readout { spec.out_dims } else { 1 };
            let sd = b.syn_depth.max(1);
            let mut b_opts = opts;
            if sd > 1 { b_opts.syn_out_ln = false; }
            let cfg = CtmCoreConfig {
                d_in: spec.block_in,
                d: b.d,
                m_s: b.m_s,
                nlm_hidden: b.nlm_hidden,
                n_sync: b.n_sync,
                out_dims: out,
                syn_depth: sd,
            };
            let prefix = format!("g.{i}.{}", b.name);
            match &b.kind {
                BlockKind::Plain => Block::Plain(Ctm::build_with(&prefix, cfg, b_opts, &(), store, rng)),
                BlockKind::Memory(m) => Block::Memory(Ctm::build_with(&prefix, cfg, b_opts, m, store, rng)),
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

    /// Fresh episode state for streaming [`Self::step`] execution.
    pub fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize) -> GraphState<O::Val> {
        let states = self.blocks.iter().map(|b| match b {
            Block::Plain(c) => State::Plain(c.init(o, p, batch, &Reset::Learned)),
            Block::Memory(c) => State::Memory(c.init(o, p, batch, &Reset::Learned)),
        }).collect();
        GraphState {
            states,
            inp_ema: vec![None; self.blocks.len()],
            last_out: None,
            step_idx: 0,
        }
    }

    /// Advance the graph by one outer observation `x` (`[batch, obs_dim]`).
    ///
    /// Fast blocks (`clock_div == 1`) fire every step; slow hierarchical blocks
    /// (`clock_div > 1`) accumulate a differentiable EMA of their incoming edges
    /// and fire `inner_ticks` CTM steps only when `step_idx % clock_div == 0`,
    /// holding their cached `z` on intermediate steps so gradients flow back
    /// from every fast step that reads them.
    pub fn step<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut GraphState<O::Val>, x: &O::Val, batch: usize) -> O::Val {
        let ones = o.constant(Tensor::from_slice(&vec![1.0f32; self.spec.block_in], 1, self.spec.block_in));
        let zs: Vec<O::Val> = st.states.iter().map(|s| s.z().clone()).collect();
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
        let mut out = None;
        for (i, (b, s)) in self.blocks.iter().zip(st.states.iter_mut()).enumerate() {
            let inp = inputs[i].take().expect("reachable blocks have an input");
            let div = self.spec.blocks[i].clock_div.max(1);
            let k_ticks = self.spec.blocks[i].inner_ticks.max(1);
            let effective_inp = if div == 1 {
                inp
            } else {
                let alpha = 1.0 / div as f32;
                let ema = match st.inp_ema[i].take() {
                    None => inp,
                    Some(prev) => {
                        let a = o.scalar_mul(&prev, 1.0 - alpha);
                        let b = o.scalar_mul(&inp, alpha);
                        o.add(&a, &b)
                    }
                };
                st.inp_ema[i] = Some(ema.clone());
                ema
            };
            if st.step_idx % div == 0 {
                let y = match (b, s) {
                    (Block::Plain(c), State::Plain(s)) => c.step_ticks(o, p, s, &effective_inp, batch, k_ticks),
                    (Block::Memory(c), State::Memory(s)) => c.step_ticks(o, p, s, &effective_inp, batch, k_ticks),
                    _ => unreachable!("block and state kinds are built together"),
                };
                if i == self.spec.readout {
                    st.last_out = Some(y.clone());
                    out = Some(y);
                }
            } else if i == self.spec.readout {
                out = st.last_out.clone();
            }
        }
        st.step_idx += 1;
        out.expect("readout block must have produced an output")
    }

    /// Map every value inside a [`GraphState`] through `f` (e.g. `to_tensor` to detach off a `Tape`).
    pub fn map_state<A: Clone, B: Clone>(&self, st: &GraphState<A>, f: &mut dyn FnMut(&A) -> B) -> GraphState<B> {
        let states = self.blocks.iter().zip(&st.states).map(|(b, s)| match (b, s) {
            (Block::Plain(c), State::Plain(s)) => State::Plain(c.map_state(s, f)),
            (Block::Memory(c), State::Memory(s)) => State::Memory(c.map_state(s, f)),
            _ => unreachable!("block and state kinds are built together"),
        }).collect();
        GraphState {
            states,
            inp_ema: st.inp_ema.iter().map(|opt| opt.as_ref().map(&mut *f)).collect(),
            last_out: st.last_out.as_ref().map(&mut *f),
            step_idx: st.step_idx,
        }
    }

    /// Lift a detached host `GraphState<Tensor>` onto `o` as truncated-BPTT constants.
    pub fn lift_state<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &GraphState<Tensor>) -> GraphState<O::Val> {
        let states = self.blocks.iter().zip(&st.states).map(|(b, s)| match (b, s) {
            (Block::Plain(c), State::Plain(s)) => State::Plain(c.lift_state(o, p, s)),
            (Block::Memory(c), State::Memory(s)) => State::Memory(c.lift_state(o, p, s)),
            _ => unreachable!("block and state kinds are built together"),
        }).collect();
        GraphState {
            states,
            inp_ema: st.inp_ema.iter().map(|opt| opt.as_ref().map(|t| o.constant(t.clone()))).collect(),
            last_out: st.last_out.as_ref().map(|t| o.constant(t.clone())),
            step_idx: st.step_idx,
        }
    }

    /// Run `xs.len()` ticks (`xs[t]` = observation `[batch, obs_dim]`).
    pub fn run<O: Ops>(&self, o: &mut O, p: &[O::Val], xs: &[O::Val], batch: usize) -> GraphRun<O::Val> {
        let mut st = self.init(o, p, batch);
        let mut logits = Vec::with_capacity(xs.len());
        let mut z_prev = Vec::new();
        for (t, x) in xs.iter().enumerate() {
            if t + 1 == xs.len() {
                z_prev = st.states.iter().map(|s| s.z().clone()).collect();
            }
            let y = self.step(o, p, &mut st, x, batch);
            logits.push(y);
        }
        let z_last = st.states.iter().map(|s| s.z().clone()).collect();
        GraphRun { logits, z_prev, z_last }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(name: &str) -> BlockSpec {
        BlockSpec::new(name, BlockKind::Plain, 8, 3, 2, 12)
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

    #[test]
    fn multi_clock_hierarchical_graph_eager_tape_and_fd() {
        use modgrad_autograd::{Eager, Tape};
        use Source::*;
        // Fast Plain reflex block (clock_div=1, syn_depth=4) <-> Slow Memory strategist (clock_div=3, inner_ticks=2)
        let sp = GraphSpec {
            obs_dim: 4,
            out_dims: 2,
            block_in: 6,
            blocks: vec![
                BlockSpec::new("fast", BlockKind::Plain, 8, 3, 2, 10).with_syn_depth(4),
                BlockSpec::new(
                    "slow",
                    BlockKind::Memory(CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() }),
                    8,
                    3,
                    2,
                    10,
                )
                .with_clock_div(3)
                .with_inner_ticks(2),
            ],
            edges: vec![
                e(Observation, 0),
                e(Observation, 1),
                e(Block(0), 1),
                Edge { from: Block(1), to: 0, kind: EdgeKind::Routed },
            ],
            readout: 0,
            min_ticks: 2,
        };
        let mut store = ParamStore::new();
        let g = Graph::build_with(sp, CoreOptions::cmm_v4(4), &mut store, &mut SimpleRng::new(7)).unwrap();
        super::super::ctm::init_log_spaced_decay(&mut store, 0.35, 3.0);
        for en in &store.entries.clone() {
            let r = en.offset..en.offset + en.rows * en.cols;
            if en.name.ends_with("gamma") || en.name.ends_with("gate.w") {
                for (k, v) in store.data[r].iter_mut().enumerate() {
                    *v = 0.25 * ((k as f32) * 0.6).sin() + 0.2;
                }
            }
        }
        let x = xs(2, 6, 4, 0.43);

        // Eager vs Tape bit-exact across 6 ticks (slow block fires on ticks 0 and 3!)
        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = x.iter().map(|v| ea.constant(Tensor::from_slice(v, 2, 4))).collect();
        let y_e = g.run(&mut ea, &pe, &x_e, 2).logits;

        let eval = |st_store: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_store.lift_tape(&mut t);
            let xv: Vec<_> = x.iter().map(|v| t.constant(Tensor::from_slice(v, 2, 4))).collect();
            let run = g.run(&mut t, &p, &xv, 2);
            let ys: Vec<Vec<f32>> = run.logits.iter().map(|v| t.vals[v.0].data.clone()).collect();
            let mut tot = None;
            for (k, y) in run.logits.iter().enumerate() {
                let l = t.softmax_cross_entropy(*y, vec![k % 2, (k + 1) % 2]);
                tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
            }
            let root = tot.unwrap();
            let loss = t.vals[root.0].data[0];
            (loss, st_store.collect_grads(&t.backward(root), &p), ys)
        };

        let (_, grad, y_t) = eval(&store);
        for (a, b) in y_e.iter().zip(&y_t) {
            assert_eq!(a.data, *b);
        }
        // Verify gradients flow into slow strategist block even though readout is on fast block!
        let slow_grad: f32 = store
            .entries
            .iter()
            .filter(|en| en.name.starts_with("g.1.slow"))
            .flat_map(|en| &grad[en.offset..en.offset + en.rows * en.cols])
            .map(|v| v.abs())
            .sum();
        assert!(slow_grad > 1e-5, "expected non-zero gradients in slow block, got {slow_grad}");

        // Finite-difference check on 40 random parameters across both blocks & edges
        let mut probe = SimpleRng::new(23);
        let mut worst = 0.0f32;
        for _ in 0..40 {
            let i = probe.below(store.data.len());
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps;
            let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps;
            let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "multi-clock graph FD worst rel={worst}");
    }
}
