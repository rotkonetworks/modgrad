//! JG-0 (docs/design/jepa-cmm.md): does a good-view objective make a CMM
//! store facts instead of wording? This binary is the whole harness: worlds
//! and renderings (`modgrad_lm_memory_bench::jg0`), the six arms, the
//! frozen-writer readouts and the metrics. The pre-registration is the
//! spec; nothing here changes it.
//!
//!   MODGRAD_BACKEND=cpu cargo run --release -p modgrad-lm-memory-bench --bin jg0_views -- \
//!       --arm gv --seed 0 --steps N --out run.jsonl [--ckpt run.ckpt] [--threads 16]
//!   ... --probe 5            # s/step of every arm (or --arm X), then exit
//!
//! One process = one (arm, seed). JSON lines: `config`, `resume`, `eval`
//! (every `--rank-every` writer steps: mean losses, tokens and renderings
//! per step, effective rank of e on the dev worlds), `heads` (M1 / M1-e head
//! training summary), `final` (M1 per attribute and kind, raw and
//! chance-corrected; M1-e; M2 with TF-IDF and BAG references; M3; final
//! effective rank). `--steps` has no default: it is fixed from the probe
//! and written into the spec before any training run (§6).
//!
//! Arms (§3): `gv`, `bv`, `ntp`, `ntp2`, `sup`, `bag`. Writer:
//! `Ctm<CmmMemory>`, `CoreOptions::cmm_paper()`, U-Net synapse depth 8,
//! M_S 10, M_L 32, J 1, 4 heads, Plain residual (the cmm_repro `cmm` arm
//! on recall), width `d` = the largest multiple of the heads with
//! ≤ `--budget` parameters (500K; the count includes the core's sync
//! readout sized to the closed vocabulary, present in every arm so the
//! writers are identical at init; only NTP/NTP-2 train it). Input per step:
//! the frozen SmolLM2-360M input-embedding row of the token (960-d, no LM
//! forward); masked tokens are a zero vector. The LTM resets to B⁰ per
//! sequence (NTP-2: per concatenated pair).
//!
//! Memory embedding e = mean of the M_L LTM rows after the sequence's last
//! input step (`CmmMemory::ltm_mean`). Sequences of different lengths share
//! a batch: every row starts at tick 0 and its e (or LTM rows) is read
//! after its own last token; later ticks of a finished row see zero input
//! and are never read (no padding enters any read state).
//!
//! `--threads T` splits each batch into T shards (sorted by length, so a
//! shard's rows have similar lengths) on T tapes. SIGReg and the
//! invariance term are computed once on the whole batch: the shards'
//! projected embeddings are gathered onto one loss tape, its gradient is
//! scattered back and each shard tape runs a seeded backward. So the update
//! does not depend on T (up to float summation order).

use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor, Var};
use modgrad_compute::neuron::{mix_seed, SimpleRng};
use modgrad_ctm::cmm::{
    invariance, sigreg_sampled, BlockState, CmmConfig, CmmMemory, CoreOptions, Ctm, CtmCoreConfig, EppsPulleyGrid, InvReduce,
    NoMemory, ParamStore, Projector, Reset, Residual, Views, WorkingMemory, P, Init,
};
use modgrad_ctm::health::{HealthAcc, HealthConfig};
use modgrad_lm_memory_bench::jg0::{
    all_pieces, kind_classes, kind_name, render, tokens_of, ExcerptViews, Question, Rendering, Split, World, FEEL_KIND, N_ATTRS, N_CLASSES, N_KINDS,
};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

// ─── closed vocabulary + frozen input embeddings ────────────

/// The generator's closed vocabulary (dense ids) and the frozen input
/// embedding row of each id.
struct Env {
    de: usize,
    /// `[V, de]`, row = dense id.
    emb: Vec<f32>,
    /// `" " + sentence` → dense ids (every string the generator can emit).
    tok: HashMap<String, Vec<u32>>,
    v: usize,
    /// Separator for NTP-2 (`<|endoftext|>` with the real tokenizer).
    sep: u32,
    source: String,
}

impl Env {
    fn row(&self, id: u32) -> &[f32] { &self.emb[id as usize * self.de..(id as usize + 1) * self.de] }

    fn tokf(&self) -> impl Fn(&str) -> Vec<u32> + '_ {
        move |s: &str| self.tok.get(s).unwrap_or_else(|| panic!("not in the closed vocabulary: {s:?}")).clone()
    }

    /// Mean frozen embedding of `" " + text`'s tokens.
    fn mean_emb(&self, text: &str) -> Vec<f32> {
        let ids = &self.tok[&format!(" {text}")];
        let mut m = vec![0.0f32; self.de];
        for &i in ids { for (a, b) in m.iter_mut().zip(self.row(i)) { *a += b; } }
        for a in &mut m { *a /= ids.len() as f32; }
        m
    }

    /// SmolLM2-360M from the local HF cache: tokenizer + input embedding
    /// table only (the model is loaded with 0 decoder layers).
    fn from_hf() -> Env {
        use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
        use modgrad_io::tokenizer::HfTokenizer;
        let name = "HuggingFaceTB/SmolLM2-360M";
        let Some(snap) = hf_cache_snapshot(name) else {
            eprintln!("{name} is not in the local HF cache; JG-0 needs its input embedding (no downloads).");
            std::process::exit(2);
        };
        let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
        assert_eq!(tok.decode(&[0]).unwrap(), "<|endoftext|>", "separator token id 0");
        let raw: Vec<(String, Vec<u32>)> = all_pieces().into_iter().map(|k| { let ids = tok.encode(&k).unwrap(); (k, ids) }).collect();
        let mut ids: BTreeSet<u32> = raw.iter().flat_map(|(_, v)| v.iter().copied()).collect();
        ids.insert(0);
        let vocab: Vec<u32> = ids.into_iter().collect();
        let dense: HashMap<u32, u32> = vocab.iter().enumerate().map(|(i, &t)| (t, i as u32)).collect();
        // The vocabulary tokenizes renderings piecewise (per sentence, stamps cut
        // before " and they"). Check that this equals tokenizing the whole text.
        let mut bad = 0;
        let mut rng = SimpleRng::new(0xB9E);
        let rawmap: HashMap<&str, &Vec<u32>> = raw.iter().map(|(k, v)| (k.as_str(), v)).collect();
        for i in 0..200u64 {
            let split = if i % 2 == 0 { Split::Train } else { Split::HeldOut };
            let r = render(&World::sample(&mut rng, split), split, &mut rng);
            let piecewise: Vec<u32> = r.sents.iter().flat_map(|s| s.pieces.iter().flat_map(|p| rawmap[p.as_str()].iter().copied())).collect();
            bad += (tok.encode(&format!(" {}", r.text())).unwrap() != piecewise) as usize;
        }
        assert_eq!(bad, 0, "piecewise tokenization differs from whole-text tokenization in {bad}/200 renderings");
        eprintln!("jg0: piecewise tokenization == whole-text tokenization on 200/200 sample renderings");
        let model = load_hf_llama_family(&snap, 64, Some(0)).unwrap();
        let de = model.config.model_dim.get();
        let emb = model.embed_seq(&vocab);
        let tok = raw.into_iter().map(|(k, v)| (k, v.iter().map(|t| dense[t]).collect())).collect();
        Env { de, emb, tok, v: vocab.len(), sep: dense[&0], source: name.into() }
    }

    /// Test stand-in: whitespace/punctuation word pieces, random rows.
    #[cfg(test)]
    fn synthetic(de: usize, seed: u64) -> Env {
        let pieces = |s: &str| -> Vec<String> {
            let mut out: Vec<String> = s.split_whitespace().map(|w| w.trim_end_matches(|c: char| c.is_ascii_punctuation()).to_string()).collect();
            out.push(".".into());
            out
        };
        let mut dict: HashMap<String, u32> = HashMap::new();
        dict.insert("<sep>".into(), 0);
        let mut tok = HashMap::new();
        for s in all_pieces() {
            let ids: Vec<u32> = pieces(&s).into_iter().map(|p| { let n = dict.len() as u32; *dict.entry(p).or_insert(n) }).collect();
            tok.insert(s, ids);
        }
        let v = dict.len();
        let mut r = SimpleRng::new(seed);
        let emb = (0..v * de).map(|_| r.next_normal() * 0.05).collect();
        Env { de, emb, tok, v, sep: 0, source: "synthetic".into() }
    }
}

// ─── sequences and the writer ───────────────────────────────

#[derive(Clone, Debug)]
struct Seq { toks: Vec<u32>, masked: Vec<bool> }

impl Seq {
    fn plain(toks: Vec<u32>) -> Seq { let n = toks.len(); Seq { toks, masked: vec![false; n] } }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm { Gv, Bv, Ntp, Ntp2, Sup, Bag }

impl Arm {
    fn parse(s: &str) -> Arm {
        match s { "gv" => Arm::Gv, "bv" => Arm::Bv, "ntp" => Arm::Ntp, "ntp2" => Arm::Ntp2, "sup" => Arm::Sup, "bag" => Arm::Bag, _ => panic!("unknown arm {s}") }
    }
    fn name(self) -> &'static str {
        match self { Arm::Gv => "gv", Arm::Bv => "bv", Arm::Ntp => "ntp", Arm::Ntp2 => "ntp2", Arm::Sup => "sup", Arm::Bag => "bag" }
    }
    fn jepa(self) -> bool { matches!(self, Arm::Gv | Arm::Bv) }
}

/// Rows the M1 head reads from the plain CTM's sync vector.
const SYNC_ROWS: usize = 32;

/// The writer core: the CMM (`Ctm<CmmMemory>`; e = mean of the LTM rows,
/// M1 rows = the LTM rows) or the plain CTM (`Ctm<NoMemory>`; e = the sync
/// vector after the last step, M1 rows = that vector split into
/// [`SYNC_ROWS`] equal rows).
trait Core: WorkingMemory + Sized + Sync {
    const NAME: &'static str;
    fn opts() -> CoreOptions;
    fn mem_cfg(cfg: &Cfg) -> Self::Config;
    /// Width granularity (the CMM's heads; the CTM's sync rows).
    fn width_step(cfg: &Cfg) -> usize;
    fn needs_sync() -> bool;
    /// `(rows per sequence, row width)` for the M1 head.
    fn rows_shape(w: &Ctm<Self>) -> (usize, usize);
    fn e_dim(w: &Ctm<Self>) -> usize;
    /// e `[n, e_dim]` after the current tick.
    fn e<O: Ops>(w: &Ctm<Self>, o: &mut O, st: &BlockState<O::Val, Self::State<O::Val>>, sync: Option<&O::Val>, n: usize) -> O::Val;
    /// M1 rows `[n·rows, row_width]`, batch-major.
    fn rows<O: Ops>(w: &Ctm<Self>, o: &mut O, st: &BlockState<O::Val, Self::State<O::Val>>, sync: Option<&O::Val>, n: usize) -> O::Val;
}

impl Core for CmmMemory {
    const NAME: &'static str = "cmm";
    fn opts() -> CoreOptions { CoreOptions::cmm_paper() }
    fn mem_cfg(cfg: &Cfg) -> CmmConfig { cfg.cmm() }
    fn width_step(cfg: &Cfg) -> usize { cfg.heads }
    fn needs_sync() -> bool { false }
    fn rows_shape(w: &Ctm<Self>) -> (usize, usize) { (w.mem.m_l(), w.cfg.d) }
    fn e_dim(w: &Ctm<Self>) -> usize { w.cfg.d }
    fn e<O: Ops>(w: &Ctm<Self>, o: &mut O, st: &BlockState<O::Val, Self::State<O::Val>>, _: Option<&O::Val>, n: usize) -> O::Val { w.mem.ltm_mean(o, st.memory(), n) }
    fn rows<O: Ops>(w: &Ctm<Self>, o: &mut O, st: &BlockState<O::Val, Self::State<O::Val>>, _: Option<&O::Val>, n: usize) -> O::Val { w.mem.ltm_rows(o, st.memory(), n) }
}

impl Core for NoMemory {
    const NAME: &'static str = "ctm";
    fn opts() -> CoreOptions { CoreOptions::ctm_paper() }
    fn mem_cfg(_: &Cfg) {}
    fn width_step(_: &Cfg) -> usize { SYNC_ROWS }
    fn needs_sync() -> bool { true }
    fn rows_shape(w: &Ctm<Self>) -> (usize, usize) { (SYNC_ROWS, w.cfg.n_sync / SYNC_ROWS) }
    fn e_dim(w: &Ctm<Self>) -> usize { w.cfg.n_sync }
    fn e<O: Ops>(_: &Ctm<Self>, _: &mut O, _: &BlockState<O::Val, ()>, sync: Option<&O::Val>, _: usize) -> O::Val { sync.expect("sync").clone() }
    fn rows<O: Ops>(w: &Ctm<Self>, o: &mut O, _: &BlockState<O::Val, ()>, sync: Option<&O::Val>, n: usize) -> O::Val {
        assert_eq!(w.cfg.n_sync % SYNC_ROWS, 0, "n_sync {} not divisible by {SYNC_ROWS}", w.cfg.n_sync);
        o.reshape(sync.expect("sync"), n * SYNC_ROWS, w.cfg.n_sync / SYNC_ROWS)
    }
}

/// Every knob of one run (CLI flags; defaults = the registration).
#[derive(Clone, Debug)]
struct Cfg {
    arm: Arm,
    core: String,
    seed: u64,
    budget: usize,
    d: Option<usize>,
    m_s: usize, m_l: usize, blocks: usize, heads: usize, syn_depth: usize,
    batch: usize,
    steps: usize,
    lr: f32, wd: f32, clip: f32,
    lambda: f32, slices: usize, proj_hidden: usize, proj_out: usize, inv_reduce: InvReduce,
    n_global: usize, n_local: usize, mask_p: f32,
    head_steps: usize, head_lr: f32, head_wd: f32, head_batch: usize, head_dim: usize, head_hidden: usize,
    test_n: usize, dev_n: usize, rank_every: usize, rho_k: usize,
    threads: usize,
    ckpt: Option<String>,
}

impl Cfg {
    fn from_kv(kv: &HashMap<String, String>) -> Cfg {
        let g = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16);
        Cfg {
            arm: Arm::parse(&g("arm", "gv")),
            core: g("core", "cmm"),
            seed: g("seed", "0").parse().unwrap(),
            budget: g("budget", "500000").parse().unwrap(),
            d: kv.get("d").map(|v| v.parse().unwrap()),
            m_s: g("m-s", "10").parse().unwrap(), m_l: g("m-l", "32").parse().unwrap(), blocks: g("blocks", "1").parse().unwrap(),
            heads: g("heads", "4").parse().unwrap(), syn_depth: g("syn-depth", "8").parse().unwrap(),
            batch: g("batch", "32").parse().unwrap(),
            steps: g("steps", "0").parse().unwrap(),
            lr: g("lr", "5e-4").parse().unwrap(), wd: g("wd", "0.05").parse().unwrap(), clip: g("clip", "1.0").parse().unwrap(),
            lambda: g("lambda", "0.02").parse().unwrap(), slices: g("slices", "1024").parse().unwrap(),
            proj_hidden: g("proj-hidden", "512").parse().unwrap(), proj_out: g("proj-out", "512").parse().unwrap(),
            inv_reduce: match g("inv-reduce", "sqdist").as_str() { "sqdist" => InvReduce::SquaredDistance, "perdim" => InvReduce::PerDim, x => panic!("inv-reduce {x}") },
            n_global: g("n-global", "2").parse().unwrap(), n_local: g("n-local", "6").parse().unwrap(), mask_p: g("mask", "0.15").parse().unwrap(),
            head_steps: g("head-steps", "3000").parse().unwrap(), head_lr: g("head-lr", "1e-3").parse().unwrap(), head_wd: g("head-wd", "0.05").parse().unwrap(),
            head_batch: g("head-batch", "32").parse().unwrap(), head_dim: g("head-dim", "128").parse().unwrap(), head_hidden: g("head-hidden", "256").parse().unwrap(),
            test_n: g("test-n", "1000").parse().unwrap(), dev_n: g("dev-n", "500").parse().unwrap(),
            rank_every: g("rank-every", "500").parse().unwrap(), rho_k: g("rho-k", "32").parse().unwrap(),
            threads: g("threads", &threads.to_string()).parse().unwrap(),
            ckpt: kv.get("ckpt").cloned(),
        }
    }

    fn core(&self, env: &Env, d: usize) -> CtmCoreConfig {
        // CMM App. A.3: d sync pairs; one readout over the closed vocabulary.
        CtmCoreConfig { d_in: env.de, d, m_s: self.m_s, nlm_hidden: 1, n_sync: d, out_dims: env.v, syn_depth: self.syn_depth }
    }
    fn cmm(&self) -> CmmConfig { CmmConfig { m_l: self.m_l, blocks: self.blocks, heads: self.heads, residual: Residual::Plain, ..Default::default() } }

    fn writer_params<M: Core>(&self, env: &Env, d: usize) -> usize {
        let mut st = ParamStore::new();
        let _: Ctm<M> = Ctm::build_with("ctm", self.core(env, d), M::opts(), &M::mem_cfg(self), &mut st, &mut SimpleRng::new(0));
        st.len()
    }

    /// The registration's width: largest multiple of the core's width step
    /// within the budget (same budget for both cores).
    fn width<M: Core>(&self, env: &Env) -> usize {
        if let Some(d) = self.d { return d; }
        let step = M::width_step(self);
        let mut d = 16usize.next_multiple_of(step);
        while self.writer_params::<M>(env, d + step) <= self.budget { d += step; }
        d
    }
}

/// Inputs at tick `t` for `seqs` (zero rows: masked token or finished row).
fn x_rows(env: &Env, seqs: &[&Seq], t: usize) -> Vec<f32> {
    let de = env.de;
    let mut x = vec![0.0f32; seqs.len() * de];
    for (b, s) in seqs.iter().enumerate() {
        if t < s.toks.len() && !s.masked[t] { x[b * de..(b + 1) * de].copy_from_slice(env.row(s.toks[t])); }
    }
    x
}

struct Enc<V> {
    /// `[n, e_dim]`: e per sequence, in the given order.
    e: Option<V>,
    /// `[n·R, row_dim]`: M1 rows per sequence (batch-major), given order.
    rows: Option<V>,
    /// Logits `[n, V]` per tick (all rows; rows past their end are junk).
    logits: Vec<V>,
}

/// Run the writer over `seqs` (sorted by length, longest first) on `o`.
#[allow(clippy::too_many_arguments)]
fn encode<O: Ops, M: Core>(o: &mut O, w: &Ctm<M>, p: &[O::Val], env: &Env, seqs: &[&Seq], want_e: bool, want_rows: bool, want_logits: bool) -> Enc<O::Val> {
    let n = seqs.len();
    assert!(n > 0 && seqs.windows(2).all(|a| a[0].toks.len() >= a[1].toks.len()), "encode: sequences must be sorted longest first");
    assert!(seqs.iter().all(|s| !s.toks.is_empty()), "encode: empty sequence");
    assert!(!(want_logits && (want_e || want_rows)), "encode: logits and e are separate passes");
    let m_l = M::rows_shape(w).0;
    let mut st = w.init(o, p, n, &Reset::Learned);
    let (mut pe, mut pr, mut logits) = (Vec::new(), Vec::new(), Vec::new());
    let len = seqs[0].toks.len();
    for t in 0..len {
        let x = o.constant(Tensor::from_slice(&x_rows(env, seqs, t), n, env.de));
        let sync = if want_logits { logits.push(w.step(o, p, &mut st, &x, n)); None }
            else if M::needs_sync() { Some(w.step_sync(o, p, &mut st, &x, n)) }
            else { w.tick(o, p, &mut st, &x, n); None };
        let now = seqs.iter().take_while(|s| s.toks.len() > t).count();
        let next = seqs.iter().take_while(|s| s.toks.len() > t + 1).count();
        if next < now {
            let cnt = now - next;
            if want_e {
                let e = M::e(w, o, &st, sync.as_ref(), n);
                pe.push(o.slice_rows(&e, next, cnt));
            }
            if want_rows {
                let r = M::rows(w, o, &st, sync.as_ref(), n);
                pr.push(o.slice_rows(&r, next * m_l, cnt * m_l));
            }
        }
    }
    // Harvested shortest first; reverse to the given (longest-first) order.
    pe.reverse();
    pr.reverse();
    Enc { e: want_e.then(|| o.vcat(&pe)), rows: want_rows.then(|| o.vcat(&pr)), logits }
}

/// Indices sorted by sequence length, longest first (stable).
fn by_len(seqs: &[Seq]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..seqs.len()).collect();
    idx.sort_by(|&a, &b| seqs[b].toks.len().cmp(&seqs[a].toks.len()));
    idx
}

/// Split `items` into at most `t` contiguous chunks.
fn chunks<T: Clone>(items: &[T], t: usize) -> Vec<Vec<T>> {
    let t = t.max(1).min(items.len().max(1));
    let size = items.len().div_ceil(t);
    items.chunks(size.max(1)).map(|c| c.to_vec()).collect()
}

fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    if items.len() <= 1 { return items.into_iter().map(&f).collect(); }
    std::thread::scope(|sc| {
        let hs: Vec<_> = items.into_iter().map(|x| { let f = &f; sc.spawn(move || f(x)) }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

/// Frozen writer (Eager): e `[n, e_dim]` and optionally the M1 rows
/// `[n·R, row_dim]`, both in the order of `seqs`.
fn writer_embed<M: Core>(w: &Ctm<M>, store: &ParamStore, env: &Env, seqs: &[Seq], threads: usize, want_rows: bool) -> (Vec<f32>, Option<Vec<f32>>) {
    let d = M::e_dim(w);
    let (r_n, r_d) = M::rows_shape(w);
    let rl = r_n * r_d;
    let order = by_len(seqs);
    // Sub-batches of ≤ 64 sequences, in parallel.
    let parts: Vec<Vec<usize>> = order.chunks(64.min(seqs.len().div_ceil(threads.max(1))).max(1)).map(|c| c.to_vec()).collect();
    let mut e = vec![0.0f32; seqs.len() * d];
    let mut rows = want_rows.then(|| vec![0.0f32; seqs.len() * rl]);
    let outs = par_map_bounded(parts, threads, |idx: Vec<usize>| {
        let mut o = Eager;
        let p = store.lift(&mut o);
        let refs: Vec<&Seq> = idx.iter().map(|&i| &seqs[i]).collect();
        let enc = encode(&mut o, w, &p, env, &refs, true, want_rows, false);
        (idx, enc.e.unwrap(), enc.rows)
    });
    for (idx, ev, rv) in outs {
        for (k, &i) in idx.iter().enumerate() {
            e[i * d..(i + 1) * d].copy_from_slice(&ev.data[k * d..(k + 1) * d]);
            if let (Some(r), Some(rv)) = (rows.as_mut(), rv.as_ref()) {
                r[i * rl..(i + 1) * rl].copy_from_slice(&rv.data[k * rl..(k + 1) * rl]);
            }
        }
    }
    (e, rows)
}

/// `par_map` with at most `threads` jobs running at once.
fn par_map_bounded<T: Send, R: Send>(items: Vec<T>, threads: usize, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let mut out = Vec::with_capacity(items.len());
    let mut it = items.into_iter().peekable();
    while it.peek().is_some() {
        let wave: Vec<T> = it.by_ref().take(threads.max(1)).collect();
        out.extend(par_map(wave, &f));
    }
    out
}

// ─── readout heads (M1, M1-e) ───────────────────────────────

/// M1 head: query = MLP(mean question embedding), single-head cross-attention
/// over a world's rows, linear to the 60 answer classes (masked to the
/// attribute's values).
struct AttnHead { q1w: P, q1b: P, q2w: P, q2b: P, wk: P, wv: P, ow: P, ob: P, a: usize }

impl AttnHead {
    fn build(prefix: &str, row_dim: usize, q_dim: usize, hidden: usize, a: usize, st: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let n = |x: &str| format!("{prefix}.{x}");
        let nrm = |k: usize| Init::Normal(1.0 / (k as f32).sqrt());
        AttnHead {
            q1w: st.add(n("q1.w"), hidden, q_dim, nrm(q_dim), rng), q1b: st.add(n("q1.b"), 1, hidden, Init::Zeros, rng),
            q2w: st.add(n("q2.w"), a, hidden, nrm(hidden), rng), q2b: st.add(n("q2.b"), 1, a, Init::Zeros, rng),
            wk: st.add(n("k.w"), a, row_dim, nrm(row_dim), rng), wv: st.add(n("v.w"), a, row_dim, nrm(row_dim), rng),
            ow: st.add(n("o.w"), N_CLASSES, a, nrm(a), rng), ob: st.add(n("o.b"), 1, N_CLASSES, Init::Zeros, rng),
            a,
        }
    }

    /// `rows [w·m, row_dim]` (world-major), `q [w·qpw, q_dim]`, optional
    /// additive key bias `[w·qpw, m]` (−1e4 on padding) → logits `[w·qpw, 64]`.
    #[allow(clippy::too_many_arguments)]
    fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], rows: &O::Val, key_bias: Option<&O::Val>, q: &O::Val, w: usize, m: usize, qpw: usize) -> O::Val {
        let h = o.linear(q, &p[self.q1w.0], Some(&p[self.q1b.0]));
        let h = o.gelu(&h);
        let qa = o.linear(&h, &p[self.q2w.0], Some(&p[self.q2b.0]));
        let k = o.linear(rows, &p[self.wk.0], None);
        let v = o.linear(rows, &p[self.wv.0], None);
        let s = o.bmm(&qa, &k, w, qpw, self.a, m, true);
        let s = o.scalar_mul(&s, 1.0 / (self.a as f32).sqrt());
        let s = match key_bias { Some(b) => o.add(&s, b), None => s };
        let att = o.softmax_rows(&s);
        let out = o.bmm(&att, &v, w, qpw, m, self.a, false);
        o.linear(&out, &p[self.ow.0], Some(&p[self.ob.0]))
    }
}

/// M1-e head: MLP on [e; mean question embedding].
struct EHead { w1: P, b1: P, w2: P, b2: P }

impl EHead {
    fn build(prefix: &str, d_in: usize, hidden: usize, st: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let n = |x: &str| format!("{prefix}.{x}");
        EHead {
            w1: st.add(n("w1"), hidden, d_in, Init::Normal(1.0 / (d_in as f32).sqrt()), rng), b1: st.add(n("b1"), 1, hidden, Init::Zeros, rng),
            w2: st.add(n("w2"), N_CLASSES, hidden, Init::Normal(1.0 / (hidden as f32).sqrt()), rng), b2: st.add(n("b2"), 1, N_CLASSES, Init::Zeros, rng),
        }
    }
    fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], x: &O::Val) -> O::Val {
        let h = o.linear(x, &p[self.w1.0], Some(&p[self.b1.0]));
        let h = o.gelu(&h);
        o.linear(&h, &p[self.w2.0], Some(&p[self.b2.0]))
    }
}

/// Question tensors for worlds in a given order (12 questions each):
/// mean embeddings `[nq, de]`, target classes, additive class mask `[nq, 64]`.
struct QBatch { q: Vec<f32>, targets: Vec<usize>, mask: Vec<f32>, qs: Vec<Question> }

fn qbatch(env: &Env, qs: Vec<Question>) -> QBatch {
    let mut q = Vec::with_capacity(qs.len() * env.de);
    let mut mask = vec![-1e4f32; qs.len() * N_CLASSES];
    for (i, x) in qs.iter().enumerate() {
        q.extend(env.mean_emb(&x.text));
        let (off, n) = kind_classes(x.kind);
        for c in off..off + n { mask[i * N_CLASSES + c] = 0.0; }
    }
    QBatch { targets: qs.iter().map(|x| x.class()).collect(), q, mask, qs }
}

// ─── data: world ids and renderings ─────────────────────────

const TRAIN_TAG: u64 = 0x7_4A11;
const HEAD_TAG: u64 = 0x4EAD;
const TEST_BASE: u64 = 0x7E57_0000_0000;
const DEV_BASE: u64 = 0xDE70_0000_0000;

/// Writer-training world `b` of step `step` (depends on the seed only, so
/// every arm sees the same worlds in the same order).
fn train_world(seed: u64, tag: u64, step: usize, b: usize) -> u64 { mix_seed(mix_seed(seed, tag), ((step as u64) << 20) | b as u64) }

fn tokens(env: &Env, r: &Rendering) -> Vec<u32> { tokens_of(&r.sents, &env.tokf()) }

/// A fixed held-out world's `j`-th rendering (identical for every arm and seed).
fn fixed_rendering(w: &World, id: u64, j: u64) -> Rendering {
    render(w, Split::HeldOut, &mut SimpleRng::new(mix_seed(id, 0x5E7_0000 + j)))
}

// ─── optimiser + checkpoints ────────────────────────────────

struct Adam { m: Vec<f32>, v: Vec<f32> }

impl Adam {
    fn new(n: usize) -> Adam { Adam { m: vec![0.0; n], v: vec![0.0; n] } }
    /// AdamW with global-norm clip; returns the pre-clip norm.
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, wd: f32, clip: f32, t: usize) -> f32 {
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(norm.is_finite(), "non-finite gradient norm at step {t}");
        let scale = if norm > clip { clip / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, t as u32);
        adamw_update(w, g, &mut self.m, &mut self.v, lr, 0.9, 0.999, 1e-8, wd, c1, c2, scale);
        norm
    }
}

/// cmm_repro's format: params, Adam m, Adam v (per store), then the step.
fn save_ckpt(path: &str, parts: &[&[f32]], step: usize) {
    let mut b = Vec::new();
    for v in parts.iter().flat_map(|p| p.iter()).chain(std::iter::once(&(step as f32))) { b.extend_from_slice(&v.to_le_bytes()); }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &b).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn load_ckpt(path: &str, parts: &mut [&mut [f32]]) -> Option<usize> {
    let bytes = std::fs::read(path).ok()?;
    let f: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n: usize = parts.iter().map(|p| p.len()).sum();
    assert_eq!(f.len(), n + 1, "checkpoint {path} does not match this model ({} vs {})", f.len(), n + 1);
    let mut o = 0;
    for p in parts.iter_mut() { let l = p.len(); p.copy_from_slice(&f[o..o + l]); o += l; }
    Some(f[n] as usize)
}

// ─── output ─────────────────────────────────────────────────

struct Out(Option<std::fs::File>);

impl Out {
    fn emit(&mut self, v: serde_json::Value) {
        let line = v.to_string();
        println!("{line}");
        if let Some(f) = &mut self.0 { writeln!(f, "{line}").unwrap(); f.flush().unwrap(); }
    }
}

// ─── writer training (arms GV, BV, NTP, NTP-2, SUP) ─────────

struct Model<M: Core> {
    store: ParamStore,
    w: Ctm<M>,
    proj: Option<Projector>,
    sup: Option<AttnHead>,
}

fn build_model<M: Core>(cfg: &Cfg, env: &Env, d: usize) -> Model<M> {
    // Writer first, from the same RNG in every arm: identical writer init.
    let mut rng = SimpleRng::new(cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(17));
    let mut store = ParamStore::new();
    let w: Ctm<M> = Ctm::build_with("ctm", cfg.core(env, d), M::opts(), &M::mem_cfg(cfg), &mut store, &mut rng);
    let proj = cfg.arm.jepa().then(|| Projector::build("proj", M::e_dim(&w), cfg.proj_hidden, cfg.proj_out, &mut store, &mut rng));
    let row_dim = M::rows_shape(&w).1;
    let sup = (cfg.arm == Arm::Sup).then(|| AttnHead::build("sup", row_dim, env.de, cfg.head_hidden, cfg.head_dim, &mut store, &mut rng));
    Model { store, w, proj, sup }
}

struct StepOut { loss: f32, parts: Vec<(&'static str, f32)>, grad: Vec<f32>, tokens: usize, renderings: usize }

fn sum_grads(n: usize, gs: Vec<Vec<f32>>) -> Vec<f32> {
    let mut g = vec![0.0f32; n];
    for x in gs { for (a, b) in g.iter_mut().zip(&x) { *a += b; } }
    g
}

fn writer_step<M: Core>(cfg: &Cfg, env: &Env, m: &Model<M>, step: usize) -> StepOut {
    let b = cfg.batch;
    let n = m.store.len();
    let tokf = env.tokf();
    let mut srng = SimpleRng::new(mix_seed(mix_seed(cfg.seed, 0x5163), step as u64));
    match cfg.arm {
        Arm::Gv | Arm::Bv => {
            let k = cfg.n_global + cfg.n_local;
            let views = ExcerptViews { tok: &tokf, split: Split::Train, n_global: cfg.n_global, one_rendering: cfg.arm == Arm::Bv, mask_p: cfg.mask_p };
            let mut seqs = vec![Seq::plain(vec![]); k * b];
            for wi in 0..b {
                let id = train_world(cfg.seed, TRAIN_TAG, step, wi);
                let mut r = SimpleRng::new(mix_seed(id, 0x0B5));
                for (v, ob) in views.sample(id, k, &mut r).into_iter().enumerate() { seqs[v * b + wi] = Seq { toks: ob.toks, masked: ob.masked }; }
            }
            let tokens: usize = seqs.iter().map(|s| s.toks.len()).sum();
            let proj = m.proj.as_ref().unwrap();
            let po = proj.out;
            // Phase 1: shard tapes up to the projected embeddings.
            let shards = chunks(&by_len(&seqs), cfg.threads);
            let tapes = par_map(shards, |idx: Vec<usize>| {
                let mut t = Tape::new();
                let leaves = m.store.lift_tape(&mut t);
                let refs: Vec<&Seq> = idx.iter().map(|&i| &seqs[i]).collect();
                let enc = encode(&mut t, &m.w, &leaves, env, &refs, true, false, false);
                let z = proj.forward(&mut t, &leaves, &enc.e.unwrap());
                (t, leaves, z, idx)
            });
            let mut zall = vec![0.0f32; k * b * po];
            for (t, _, z, idx) in &tapes {
                let zv = &t.vals[z.0].data;
                for (r, &i) in idx.iter().enumerate() { zall[i * po..(i + 1) * po].copy_from_slice(&zv[r * po..(r + 1) * po]); }
            }
            // The LeJEPA loss on the whole batch, on one tape.
            let mut lt = Tape::new();
            let zl = lt.leaf(Tensor::from_slice(&zall, k * b, po));
            let vs: Vec<Var> = (0..k).map(|v| lt.slice_reshape(zl, v * b * po, b, po)).collect();
            let inv = invariance(&mut lt, &vs, cfg.n_global, cfg.inv_reduce);
            let grid = EppsPulleyGrid::lejepa();
            let mut sg: Option<Var> = None;
            for v in &vs {
                let s = sigreg_sampled(&mut lt, v, cfg.slices, &mut srng, &grid);
                sg = Some(match sg { None => s, Some(a) => lt.add(a, s) });
            }
            let sg = lt.scalar_mul(sg.unwrap(), 1.0 / k as f32);
            let lam = lt.scalar_mul(sg, cfg.lambda);
            let root = lt.add(inv, lam);
            let (inv_v, sg_v, loss) = (lt.vals[inv.0].data[0], lt.vals[sg.0].data[0], lt.vals[root.0].data[0]);
            let gz = lt.backward(root).get(zl).data.clone();
            // Phase 2: seeded backward per shard.
            let gs = par_map(tapes, |(t, leaves, z, idx): (Tape, Vec<Var>, Var, Vec<usize>)| {
                let mut seed = vec![0.0f32; idx.len() * po];
                for (r, &i) in idx.iter().enumerate() { seed[r * po..(r + 1) * po].copy_from_slice(&gz[i * po..(i + 1) * po]); }
                m.store.collect_grads(&t.backward_seeded(z, &seed), &leaves)
            });
            let rend = if cfg.arm == Arm::Gv { k * b } else { b };
            StepOut { loss, parts: vec![("inv", inv_v), ("sigreg", sg_v)], grad: sum_grads(n, gs), tokens, renderings: rend }
        }
        Arm::Ntp | Arm::Ntp2 => {
            let mut seqs = Vec::with_capacity(b);
            for wi in 0..b {
                let id = train_world(cfg.seed, TRAIN_TAG, step, wi);
                let w = World::from_id(id, Split::Train);
                let mut r = SimpleRng::new(mix_seed(id, 0x0B5));
                let mut t = tokens(env, &render(&w, Split::Train, &mut r));
                if cfg.arm == Arm::Ntp2 { t.push(env.sep); t.extend(tokens(env, &render(&w, Split::Train, &mut r))); }
                seqs.push(Seq::plain(t));
            }
            let tokens: usize = seqs.iter().map(|s| s.toks.len()).sum();
            let targets: usize = seqs.iter().map(|s| s.toks.len() - 1).sum();
            let shards = chunks(&by_len(&seqs), cfg.threads);
            let outs = par_map(shards, |idx: Vec<usize>| {
                let mut t = Tape::new();
                let leaves = m.store.lift_tape(&mut t);
                let refs: Vec<&Seq> = idx.iter().map(|&i| &seqs[i]).collect();
                let enc = encode(&mut t, &m.w, &leaves, env, &refs, false, false, true);
                let mut tot: Option<Var> = None;
                for (tk, lg) in enc.logits.iter().enumerate() {
                    let mm = refs.iter().take_while(|s| s.toks.len() > tk + 1).count();
                    if mm == 0 { break; }
                    let sl = t.slice_reshape(*lg, 0, mm, env.v);
                    let tg: Vec<usize> = refs[..mm].iter().map(|s| s.toks[tk + 1] as usize).collect();
                    let ce = t.softmax_cross_entropy(sl, tg);
                    let ce = t.scalar_mul(ce, mm as f32);
                    tot = Some(match tot { None => ce, Some(a) => t.add(a, ce) });
                }
                let root = t.scalar_mul(tot.unwrap(), 1.0 / targets as f32);
                let l = t.vals[root.0].data[0];
                (l, m.store.collect_grads(&t.backward(root), &leaves))
            });
            let loss = outs.iter().map(|x| x.0).sum();
            let rend = if cfg.arm == Arm::Ntp2 { 2 * b } else { b };
            StepOut { loss, parts: vec![("nll", loss)], grad: sum_grads(n, outs.into_iter().map(|x| x.1).collect()), tokens, renderings: rend }
        }
        Arm::Sup => {
            let mut seqs = Vec::with_capacity(b);
            let mut qss = Vec::with_capacity(b);
            for wi in 0..b {
                let id = train_world(cfg.seed, TRAIN_TAG, step, wi);
                let w = World::from_id(id, Split::Train);
                let mut r = SimpleRng::new(mix_seed(id, 0x0B5));
                seqs.push(Seq::plain(tokens(env, &render(&w, Split::Train, &mut r))));
                qss.push(w.questions(&mut r, Split::Train));
            }
            let tokens: usize = seqs.iter().map(|s| s.toks.len()).sum();
            let total_q: usize = qss.iter().map(|q| q.len()).sum();
            let head = m.sup.as_ref().unwrap();
            let m_l = M::rows_shape(&m.w).0;
            let shards = chunks(&by_len(&seqs), cfg.threads);
            let outs = par_map(shards, |idx: Vec<usize>| {
                let mut t = Tape::new();
                let leaves = m.store.lift_tape(&mut t);
                let refs: Vec<&Seq> = idx.iter().map(|&i| &seqs[i]).collect();
                let enc = encode(&mut t, &m.w, &leaves, env, &refs, false, true, false);
                let qb = qbatch(env, idx.iter().flat_map(|&i| qss[i].clone()).collect());
                let nq = qb.targets.len();
                let qv = t.leaf(Tensor::from_slice(&qb.q, nq, env.de));
                let lg = head.forward(&mut t, &leaves, &enc.rows.unwrap(), None, &qv, idx.len(), m_l, nq / idx.len());
                let mk = t.leaf(Tensor::from_slice(&qb.mask, nq, N_CLASSES));
                let lg = t.add(lg, mk);
                let ce = t.softmax_cross_entropy(lg, qb.targets);
                let root = t.scalar_mul(ce, nq as f32 / total_q as f32);
                let l = t.vals[root.0].data[0];
                (l, m.store.collect_grads(&t.backward(root), &leaves))
            });
            let loss = outs.iter().map(|x| x.0).sum();
            StepOut { loss, parts: vec![("ce", loss)], grad: sum_grads(n, outs.into_iter().map(|x| x.1).collect()), tokens, renderings: b }
        }
        Arm::Bag => unreachable!("BAG has no writer"),
    }
}

/// e of the dev worlds (one fixed held-out rendering each) → participation-ratio
/// effective rank (`modgrad_ctm::health`, tr(C)²/‖C‖²_F).
fn dev_erank<M: Core>(cfg: &Cfg, env: &Env, m: &Model<M>) -> f32 {
    let seqs: Vec<Seq> = (0..cfg.dev_n as u64).map(|i| {
        let id = DEV_BASE + i;
        Seq::plain(tokens(env, &fixed_rendering(&World::from_id(id, Split::HeldOut), id, 0)))
    }).collect();
    let (e, _) = writer_embed(&m.w, &m.store, env, &seqs, cfg.threads, false);
    erank(&e, M::e_dim(&m.w))
}

fn erank(x: &[f32], d: usize) -> f32 {
    let mut acc = HealthAcc::new("e", d, HealthConfig::default());
    for r in x.chunks(d) { acc.observe_row(r); }
    acc.finish().erank
}

fn train_writer<M: Core>(cfg: &Cfg, env: &Env, m: &mut Model<M>, out: &mut Out) {
    let n = m.store.len();
    let mut adam = Adam::new(n);
    let mut start = 1;
    if let Some(path) = &cfg.ckpt {
        if let Some(s) = load_ckpt(path, &mut [&mut m.store.data, &mut adam.m, &mut adam.v]) {
            start = s + 1;
            out.emit(serde_json::json!({"kind": "resume", "phase": "writer", "step": s}));
        }
    }
    let t0 = Instant::now();
    let (mut acc, mut parts, mut toks, mut rend, mut cnt) = (0.0f64, vec![0.0f64; 2], 0usize, 0usize, 0usize);
    let mut names: Vec<&str> = Vec::new();
    for step in start..=cfg.steps {
        let so = writer_step(cfg, env, m, step);
        assert!(so.loss.is_finite(), "non-finite loss at step {step}");
        let norm = adam_step_store(&mut adam, &mut m.store.data, &so.grad, cfg.lr, cfg.wd, cfg.clip, step);
        let _ = norm;
        acc += so.loss as f64;
        if names.is_empty() { names = so.parts.iter().map(|p| p.0).collect(); }
        for (i, p) in so.parts.iter().enumerate() { parts[i] += p.1 as f64; }
        toks += so.tokens; rend += so.renderings; cnt += 1;
        if step % cfg.rank_every == 0 || step == cfg.steps {
            let er = dev_erank(cfg, env, m);
            let mut j = serde_json::json!({"kind": "eval", "step": step, "loss": acc / cnt as f64,
                "tokens_per_step": toks as f64 / cnt as f64, "renderings_per_step": rend as f64 / cnt as f64,
                "dev_erank": er, "dev_erank_frac": er / M::e_dim(&m.w) as f32, "secs": t0.elapsed().as_secs_f64()});
            for (i, nm) in names.iter().enumerate() { j[*nm] = serde_json::json!(parts[i] / cnt as f64); }
            out.emit(j);
            (acc, toks, rend, cnt) = (0.0, 0, 0, 0);
            parts = vec![0.0; 2];
            if let Some(path) = &cfg.ckpt { save_ckpt(path, &[&m.store.data, &adam.m, &adam.v], step); }
        }
    }
}

fn adam_step_store(adam: &mut Adam, w: &mut [f32], g: &[f32], lr: f32, wd: f32, clip: f32, t: usize) -> f32 { adam.step(w, g, lr, wd, clip, t) }

// ─── frozen features, M1 / M1-e ─────────────────────────────

/// What the heads read for a batch of worlds (one rendering each).
struct Feats {
    /// `[w·m, row_dim]`, world-major.
    rows: Vec<f32>,
    m: usize,
    row_dim: usize,
    /// `[w, m]`: true = padding (BAG only).
    pad: Option<Vec<bool>>,
    /// `[w, e_dim]`.
    e: Vec<f32>,
    e_dim: usize,
}

/// Writer arms: LTM rows and e of the frozen writer. BAG: the
/// context-free token embeddings of the rendering (padded) and their mean.
fn features<M: Core>(arm: Arm, m: Option<&Model<M>>, env: &Env, seqs: &[Seq], threads: usize) -> Feats {
    match (arm, m) {
        (Arm::Bag, _) => {
            let mx = seqs.iter().map(|s| s.toks.len()).max().unwrap();
            let de = env.de;
            let mut rows = vec![0.0f32; seqs.len() * mx * de];
            let mut pad = vec![true; seqs.len() * mx];
            let mut e = vec![0.0f32; seqs.len() * de];
            for (w, s) in seqs.iter().enumerate() {
                for (j, &t) in s.toks.iter().enumerate() {
                    rows[(w * mx + j) * de..(w * mx + j + 1) * de].copy_from_slice(env.row(t));
                    pad[w * mx + j] = false;
                    for (a, b) in e[w * de..(w + 1) * de].iter_mut().zip(env.row(t)) { *a += b / s.toks.len() as f32; }
                }
            }
            Feats { rows, m: mx, row_dim: de, pad: Some(pad), e, e_dim: de }
        }
        (_, Some(m)) => {
            let (e, rows) = writer_embed(&m.w, &m.store, env, seqs, threads, true);
            let (rn, rd) = M::rows_shape(&m.w);
            Feats { rows: rows.unwrap(), m: rn, row_dim: rd, pad: None, e, e_dim: M::e_dim(&m.w) }
        }
        _ => unreachable!(),
    }
}

/// Embedding used for M2 / M3 / rank: e (writer arms) or the mean token
/// embedding (BAG).
fn embed<M: Core>(arm: Arm, m: Option<&Model<M>>, env: &Env, seqs: &[Seq], threads: usize) -> (Vec<f32>, usize) {
    match (arm, m) {
        (Arm::Bag, _) => { let f = features::<M>(Arm::Bag, None, env, seqs, threads); (f.e, f.e_dim) }
        (_, Some(m)) => (writer_embed(&m.w, &m.store, env, seqs, threads, false).0, M::e_dim(&m.w)),
        _ => unreachable!(),
    }
}

struct Heads { st1: ParamStore, h1: AttnHead, st2: ParamStore, h2: EHead }

/// Head logits for a batch (Tape for training, Eager for test).
fn head_logits<O: Ops>(o: &mut O, hs: &Heads, p1: &[O::Val], p2: &[O::Val], f: &Feats, qb: &QBatch, de: usize) -> (O::Val, O::Val) {
    let w = f.e.len() / f.e_dim;
    let nq = qb.targets.len();
    let qpw = nq / w;
    let rows = o.constant(Tensor::from_slice(&f.rows, w * f.m, f.row_dim));
    let q = o.constant(Tensor::from_slice(&qb.q, nq, de));
    let kb = f.pad.as_ref().map(|pad| {
        let mut b = vec![0.0f32; nq * f.m];
        for i in 0..nq { let wi = i / qpw; for j in 0..f.m { if pad[wi * f.m + j] { b[i * f.m + j] = -1e4; } } }
        o.constant(Tensor::from_slice(&b, nq, f.m))
    });
    let mk = o.constant(Tensor::from_slice(&qb.mask, nq, N_CLASSES));
    let l1 = hs.h1.forward(o, p1, &rows, kb.as_ref(), &q, w, f.m, qpw);
    let l1 = o.add(&l1, &mk);
    // M1-e input: [e of the question's world ; question mean embedding].
    let mut x = Vec::with_capacity(nq * (f.e_dim + de));
    for i in 0..nq { let wi = i / qpw; x.extend_from_slice(&f.e[wi * f.e_dim..(wi + 1) * f.e_dim]); x.extend_from_slice(&qb.q[i * de..(i + 1) * de]); }
    let x = o.constant(Tensor::from_slice(&x, nq, f.e_dim + de));
    let l2 = hs.h2.forward(o, p2, &x);
    let l2 = o.add(&l2, &mk);
    (l1, l2)
}

/// Head-training batch `step`: train worlds (head domain), one training
/// rendering each, the 12 training questions.
fn head_batch(cfg: &Cfg, env: &Env, step: usize) -> (Vec<Seq>, QBatch) {
    let mut seqs = Vec::new();
    let mut qs = Vec::new();
    for wi in 0..cfg.head_batch {
        let id = train_world(cfg.seed, HEAD_TAG, step, wi);
        let w = World::from_id(id, Split::Train);
        let mut r = SimpleRng::new(mix_seed(id, 0x0B5));
        seqs.push(Seq::plain(tokens(env, &render(&w, Split::Train, &mut r))));
        qs.extend(w.questions(&mut r, Split::Train));
    }
    (seqs, qbatch(env, qs))
}

fn build_heads(cfg: &Cfg, env: &Env, row_dim: usize, e_dim: usize) -> Heads {
    // Same head seed for every arm at a seed (paired).
    let mut rng = SimpleRng::new(mix_seed(cfg.seed, HEAD_TAG));
    let mut st1 = ParamStore::new();
    let h1 = AttnHead::build("m1", row_dim, env.de, cfg.head_hidden, cfg.head_dim, &mut st1, &mut rng);
    let mut st2 = ParamStore::new();
    let h2 = EHead::build("m1e", e_dim + env.de, cfg.head_hidden, &mut st2, &mut rng);
    Heads { st1, h1, st2, h2 }
}

/// One step of both heads on the same batch; returns (loss M1, loss M1-e, grads).
fn head_step<M: Core>(cfg: &Cfg, env: &Env, m: Option<&Model<M>>, hs: &Heads, step: usize) -> (f32, f32, Vec<f32>, Vec<f32>) {
    let (seqs, qb) = head_batch(cfg, env, step);
    let f = features(cfg.arm, m, env, &seqs, cfg.threads);
    let mut t = Tape::new();
    let p1 = hs.st1.lift_tape(&mut t);
    let p2 = hs.st2.lift_tape(&mut t);
    let (l1, l2) = head_logits(&mut t, hs, &p1, &p2, &f, &qb, env.de);
    let c1 = t.softmax_cross_entropy(l1, qb.targets.clone());
    let c2 = t.softmax_cross_entropy(l2, qb.targets.clone());
    let root = t.add(c1, c2);
    let gr = t.backward(root);
    (t.vals[c1.0].data[0], t.vals[c2.0].data[0], hs.st1.collect_grads(&gr, &p1), hs.st2.collect_grads(&gr, &p2))
}

fn train_heads<M: Core>(cfg: &Cfg, env: &Env, m: Option<&Model<M>>, hs: &mut Heads, out: &mut Out) {
    let (n1, n2) = (hs.st1.len(), hs.st2.len());
    let (mut a1, mut a2) = (Adam::new(n1), Adam::new(n2));
    let path = cfg.ckpt.as_ref().map(|p| format!("{p}.heads"));
    let mut start = 1;
    if let Some(p) = &path {
        if let Some(s) = load_ckpt(p, &mut [&mut hs.st1.data, &mut a1.m, &mut a1.v, &mut hs.st2.data, &mut a2.m, &mut a2.v]) {
            start = s + 1;
            out.emit(serde_json::json!({"kind": "resume", "phase": "heads", "step": s}));
        }
    }
    let t0 = Instant::now();
    let (mut s1, mut s2, mut c) = (0.0f64, 0.0f64, 0usize);
    for step in start..=cfg.head_steps {
        let (l1, l2, g1, g2) = head_step(cfg, env, m, hs, step);
        a1.step(&mut hs.st1.data, &g1, cfg.head_lr, cfg.head_wd, cfg.clip, step);
        a2.step(&mut hs.st2.data, &g2, cfg.head_lr, cfg.head_wd, cfg.clip, step);
        s1 += l1 as f64; s2 += l2 as f64; c += 1;
        if step % cfg.rank_every == 0 || step == cfg.head_steps {
            out.emit(serde_json::json!({"kind": "heads", "step": step, "m1_ce": s1 / c as f64, "m1e_ce": s2 / c as f64, "secs": t0.elapsed().as_secs_f64()}));
            (s1, s2, c) = (0.0, 0.0, 0);
            if let Some(p) = &path { save_ckpt(p, &[&hs.st1.data, &a1.m, &a1.v, &hs.st2.data, &a2.m, &a2.v], step); }
        }
    }
}

/// Correct counts per attribute slot (0..3 relation slots, 3 day, 4 place,
/// 5 feeling) and per kind (8).
#[derive(Default, Clone)]
struct Acc { slot: [(usize, usize); N_ATTRS], kind: [(usize, usize); N_KINDS] }

impl Acc {
    fn add(&mut self, q: &Question, ok: bool) {
        self.slot[q.attr].0 += ok as usize; self.slot[q.attr].1 += 1;
        self.kind[q.kind].0 += ok as usize; self.kind[q.kind].1 += 1;
    }
    fn json(&self) -> serde_json::Value {
        let acc = |(a, n): (usize, usize)| if n == 0 { f64::NAN } else { a as f64 / n as f64 };
        let chance = |s: usize| match s { 3 => 1.0 / 6.0, 4 | 5 => 0.25, _ => 0.1 };
        let raw: Vec<f64> = (0..N_ATTRS).map(|s| acc(self.slot[s])).collect();
        let cc: Vec<f64> = (0..N_ATTRS).map(|s| (raw[s] - chance(s)) / (1.0 - chance(s))).collect();
        let kinds: serde_json::Map<String, serde_json::Value> = (0..N_KINDS).map(|k| (kind_name(k).to_string(), serde_json::json!(acc(self.kind[k])))).collect();
        let fk = acc(self.kind[FEEL_KIND]);
        serde_json::json!({"mean_raw": raw.iter().sum::<f64>() / N_ATTRS as f64, "mean_cc": cc.iter().sum::<f64>() / N_ATTRS as f64,
            "feeling_raw": fk, "feeling_cc": (fk - 0.25) / 0.75,
            "slots_raw": raw, "slots_cc": cc, "kinds": kinds, "n": self.slot.iter().map(|x| x.1).sum::<usize>()})
    }
}

fn argmax(x: &[f32]) -> usize { x.iter().enumerate().fold((0, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 }

/// The test worlds (held-out names), one fixed held-out rendering each,
/// all 12 questions with held-out templates.
fn test_set(cfg: &Cfg, env: &Env) -> Vec<(Seq, Vec<Question>)> {
    (0..cfg.test_n as u64).map(|i| {
        let id = TEST_BASE + i;
        let w = World::from_id(id, Split::HeldOut);
        let s = Seq::plain(tokens(env, &fixed_rendering(&w, id, 0)));
        let qs = w.questions(&mut SimpleRng::new(mix_seed(id, 0x0E57)), Split::HeldOut);
        (s, qs)
    }).collect()
}

fn eval_heads<M: Core>(cfg: &Cfg, env: &Env, m: Option<&Model<M>>, hs: &Heads) -> (Acc, Acc) {
    let test = test_set(cfg, env);
    let (mut a1, mut a2) = (Acc::default(), Acc::default());
    let mut e = Eager;
    let p1 = hs.st1.lift(&mut e);
    let p2 = hs.st2.lift(&mut e);
    for chunk in test.chunks(50) {
        let seqs: Vec<Seq> = chunk.iter().map(|x| x.0.clone()).collect();
        let qb = qbatch(env, chunk.iter().flat_map(|x| x.1.clone()).collect());
        let f = features(cfg.arm, m, env, &seqs, cfg.threads);
        let (l1, l2) = head_logits(&mut e, hs, &p1, &p2, &f, &qb, env.de);
        for (i, q) in qb.qs.iter().enumerate() {
            a1.add(q, argmax(&l1.data[i * N_CLASSES..(i + 1) * N_CLASSES]) == q.class());
            a2.add(q, argmax(&l2.data[i * N_CLASSES..(i + 1) * N_CLASSES]) == q.class());
        }
    }
    (a1, a2)
}

/// SUP's own end-to-end head on the test set (reported beside M1).
fn eval_sup_e2e<M: Core>(cfg: &Cfg, env: &Env, m: &Model<M>) -> Acc {
    let test = test_set(cfg, env);
    let head = m.sup.as_ref().unwrap();
    let mut acc = Acc::default();
    let mut e = Eager;
    let p = m.store.lift(&mut e);
    for chunk in test.chunks(50) {
        let seqs: Vec<Seq> = chunk.iter().map(|x| x.0.clone()).collect();
        let qb = qbatch(env, chunk.iter().flat_map(|x| x.1.clone()).collect());
        let f = features(cfg.arm, Some(m), env, &seqs, cfg.threads);
        let nq = qb.targets.len();
        let rows = Tensor::from_slice(&f.rows, seqs.len() * f.m, f.row_dim);
        let q = Tensor::from_slice(&qb.q, nq, env.de);
        let lg = head.forward(&mut e, &p, &rows, None, &q, seqs.len(), f.m, nq / seqs.len());
        for (i, qq) in qb.qs.iter().enumerate() {
            let row: Vec<f32> = (0..N_CLASSES).map(|c| lg.data[i * N_CLASSES + c] + qb.mask[i * N_CLASSES + c]).collect();
            acc.add(qq, argmax(&row) == qq.class());
        }
    }
    acc
}

// ─── M2 (near-twin retrieval), M3 (scene-explained fraction) ─

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) { ab += (*x as f64) * (*y as f64); aa += (*x as f64).powi(2); bb += (*y as f64).powi(2); }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

/// R@1 among the 4 candidates (index 0 = the true world). Ties count as misses.
fn r_at_1(q: &[f32], cands: &[&[f32]]) -> bool {
    let s: Vec<f64> = cands.iter().map(|c| cosine(q, c)).collect();
    s[1..].iter().all(|&x| s[0] > x)
}

fn tfidf(docs: &[Vec<u32>], v: usize) -> Vec<Vec<f32>> {
    let mut df = vec![0usize; v];
    for d in docs { let mut u: Vec<u32> = d.clone(); u.sort(); u.dedup(); for t in u { df[t as usize] += 1; } }
    let n = docs.len() as f32;
    docs.iter().map(|d| {
        let mut x = vec![0.0f32; v];
        for &t in d { x[t as usize] += 1.0; }
        for (t, xv) in x.iter_mut().enumerate() { if *xv > 0.0 { *xv *= (n / df[t] as f32).ln(); } }
        x
    }).collect()
}

/// M2: for each test world, 3 siblings (one field changed); candidates =
/// one held-out rendering of each of the 4 worlds, query = another held-out
/// rendering of the true world. R@1 of e, TF-IDF and BAG mean-embedding.
fn m2<M: Core>(cfg: &Cfg, env: &Env, m: Option<&Model<M>>) -> serde_json::Value {
    let mut seqs = Vec::new();
    for i in 0..cfg.test_n as u64 {
        let id = TEST_BASE + i;
        let w = World::from_id(id, Split::HeldOut);
        let sibs = w.siblings(&mut SimpleRng::new(mix_seed(id, 0x51B5)));
        seqs.push(Seq::plain(tokens(env, &fixed_rendering(&w, id, 1)))); // query
        seqs.push(Seq::plain(tokens(env, &fixed_rendering(&w, id, 2)))); // true candidate
        for (j, s) in sibs.iter().enumerate() { seqs.push(Seq::plain(tokens(env, &fixed_rendering(s, id, 10 + j as u64)))); }
    }
    let score = |x: &[f32], dim: usize| -> f64 {
        let mut hit = 0;
        for i in 0..cfg.test_n {
            let r = |k: usize| &x[(i * 5 + k) * dim..(i * 5 + k + 1) * dim];
            hit += r_at_1(r(0), &[r(1), r(2), r(3), r(4)]) as usize;
        }
        hit as f64 / cfg.test_n as f64
    };
    let (e, d) = embed(cfg.arm, m, env, &seqs, cfg.threads);
    let tf: Vec<f32> = tfidf(&seqs.iter().map(|s| s.toks.clone()).collect::<Vec<_>>(), env.v).concat();
    let bag = features::<M>(Arm::Bag, None, env, &seqs, cfg.threads);
    serde_json::json!({"r1_e": score(&e, d), "r1_tfidf": score(&tf, env.v), "r1_bag": score(&bag.e, env.de), "n": cfg.test_n})
}

/// M3 (as implemented; the paper's App. C definition was not available
/// offline): embeddings of `R` = 5 held-out renderings per test world,
/// centred, projected on their top-`k` principal directions (k = 32,
/// subspace iteration); ρ = between-world variance / total variance in that
/// subspace. Also reported: the same ratio in the full space.
fn m3<M: Core>(cfg: &Cfg, env: &Env, m: Option<&Model<M>>) -> serde_json::Value {
    let reps = 5;
    let mut seqs = Vec::new();
    for i in 0..cfg.test_n as u64 {
        let id = TEST_BASE + i;
        let w = World::from_id(id, Split::HeldOut);
        for j in 0..reps { seqs.push(Seq::plain(tokens(env, &fixed_rendering(&w, id, 20 + j)))); }
    }
    let (e, d) = embed(cfg.arm, m, env, &seqs, cfg.threads);
    let (rho_k, rho_full, k) = scene_explained(&e, d, cfg.test_n, reps as usize, cfg.rho_k);
    serde_json::json!({"rho": rho_k, "k": k, "rho_full": rho_full, "renderings": reps, "n": cfg.test_n})
}

/// `(ρ in the top-k PCA subspace, ρ in the full space, k used)`.
fn scene_explained(e: &[f32], d: usize, worlds: usize, reps: usize, k: usize) -> (f64, f64, usize) {
    let n = worlds * reps;
    let mu: Vec<f64> = (0..d).map(|j| (0..n).map(|i| e[i * d + j] as f64).sum::<f64>() / n as f64).collect();
    let x: Vec<f64> = (0..n * d).map(|t| e[t] as f64 - mu[t % d]).collect();
    let ratio = |x: &[f64], dim: usize| -> f64 {
        let tot: f64 = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let mut between = 0.0;
        for w in 0..worlds {
            for j in 0..dim {
                let m: f64 = (0..reps).map(|r| x[(w * reps + r) * dim + j]).sum::<f64>() / reps as f64;
                between += reps as f64 * m * m;
            }
        }
        if tot <= 0.0 { 0.0 } else { between / n as f64 / tot }
    };
    let full = ratio(&x, d);
    let k = k.min(d).min(n);
    // Subspace iteration for the top-k eigenvectors of XᵀX.
    let mut rng = SimpleRng::new(0x9CA);
    let mut q: Vec<f64> = (0..d * k).map(|_| rng.next_normal() as f64).collect(); // [d, k]
    let orth = |q: &mut Vec<f64>| {
        for c in 0..k {
            for p in 0..c {
                let dot: f64 = (0..d).map(|r| q[r * k + c] * q[r * k + p]).sum();
                for r in 0..d { q[r * k + c] -= dot * q[r * k + p]; }
            }
            let nn = (0..d).map(|r| q[r * k + c].powi(2)).sum::<f64>().sqrt().max(1e-30);
            for r in 0..d { q[r * k + c] /= nn; }
        }
    };
    orth(&mut q);
    for _ in 0..60 {
        let mut y = vec![0.0f64; n * k]; // X Q
        for i in 0..n { for c in 0..k { y[i * k + c] = (0..d).map(|r| x[i * d + r] * q[r * k + c]).sum(); } }
        let mut z = vec![0.0f64; d * k]; // Xᵀ Y
        for i in 0..n { for r in 0..d { let xv = x[i * d + r]; if xv != 0.0 { for c in 0..k { z[r * k + c] += xv * y[i * k + c]; } } } }
        q = z;
        orth(&mut q);
    }
    let mut p = vec![0.0f64; n * k];
    for i in 0..n { for c in 0..k { p[i * k + c] = (0..d).map(|r| x[i * d + r] * q[r * k + c]).sum(); } }
    (ratio(&p, k), full, k)
}

// ─── driver ─────────────────────────────────────────────────

fn parse_kv(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let k = args[i].trim_start_matches("--").to_string();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        m.insert(k, v);
        i += 2;
    }
    m
}

fn renderings_per_world(cfg: &Cfg) -> usize {
    match cfg.arm { Arm::Gv => cfg.n_global + cfg.n_local, Arm::Bv | Arm::Ntp | Arm::Sup => 1, Arm::Ntp2 => 2, Arm::Bag => 0 }
}

fn config_line(cfg: &Cfg, env: &Env, d: usize, params: usize, train_params: usize) -> serde_json::Value {
    serde_json::json!({"kind": "config", "arm": cfg.arm.name(), "core": cfg.core, "seed": cfg.seed, "embeddings": env.source, "vocab": env.v, "d_in": env.de,
        "d": d, "writer_params": params, "train_params": train_params, "m_s": cfg.m_s, "m_l": cfg.m_l, "blocks": cfg.blocks, "heads": cfg.heads,
        "syn_depth": cfg.syn_depth, "batch_worlds": cfg.batch, "steps": cfg.steps, "lr": cfg.lr, "wd": cfg.wd, "clip": cfg.clip,
        "lambda": cfg.lambda, "slices": cfg.slices, "proj": [d, cfg.proj_hidden, cfg.proj_out], "inv_reduce": format!("{:?}", cfg.inv_reduce),
        "views": [cfg.n_global, cfg.n_local], "mask": cfg.mask_p, "renderings_per_world": renderings_per_world(cfg),
        "head_steps": cfg.head_steps, "head_lr": cfg.head_lr, "head_wd": cfg.head_wd, "head_batch": cfg.head_batch, "head_dim": cfg.head_dim,
        "test_n": cfg.test_n, "dev_n": cfg.dev_n, "threads": cfg.threads})
}

/// Writer training, heads, metrics: one (arm, seed) run.
fn run<M: Core>(cfg: &Cfg, env: &Env, out: &mut Out) -> serde_json::Value {
    let t0 = Instant::now();
    assert_eq!(cfg.core, M::NAME);
    let d = cfg.width::<M>(env);
    let mut model = (cfg.arm != Arm::Bag).then(|| build_model::<M>(cfg, env, d));
    let wp = if cfg.arm == Arm::Bag { 0 } else { cfg.writer_params::<M>(env, d) };
    out.emit(config_line(cfg, env, d, wp, model.as_ref().map_or(0, |m| m.store.len())));
    if let Some(m) = model.as_mut() {
        assert!(cfg.steps > 0, "--steps is required (fixed from the probe, §6)");
        train_writer(cfg, env, m, out);
    }
    let m = model.as_ref();
    let (row_dim, e_dim) = match m { None => (env.de, env.de), Some(mm) => (M::rows_shape(&mm.w).1, M::e_dim(&mm.w)) };
    let mut hs = build_heads(cfg, env, row_dim, e_dim);
    train_heads(cfg, env, m, &mut hs, out);
    let (m1, m1e) = eval_heads(cfg, env, m, &hs);
    let m2v = m2(cfg, env, m);
    let m3v = m3(cfg, env, m);
    let er = m.map(|mm| dev_erank(cfg, env, mm)).unwrap_or_else(|| {
        let seqs: Vec<Seq> = (0..cfg.dev_n as u64).map(|i| { let id = DEV_BASE + i; Seq::plain(tokens(env, &fixed_rendering(&World::from_id(id, Split::HeldOut), id, 0))) }).collect();
        let (e, dd) = embed::<M>(Arm::Bag, None, env, &seqs, cfg.threads);
        erank(&e, dd)
    });
    let mut fin = serde_json::json!({"kind": "final", "arm": cfg.arm.name(), "core": cfg.core, "seed": cfg.seed, "m1": m1.json(), "m1e": m1e.json(),
        "m2": m2v, "m3": m3v, "dev_erank": er, "dev_erank_frac": er / e_dim as f32, "secs": t0.elapsed().as_secs_f64()});
    if cfg.arm == Arm::Sup { fin["sup_e2e"] = eval_sup_e2e(cfg, env, model.as_ref().unwrap()).json(); }
    out.emit(fin.clone());
    fin
}

/// `--probe N`: seconds per writer step for each arm (and per head step),
/// on fresh models; nothing is trained beyond the N steps, nothing saved.
fn probe<M: Core>(cfg: &Cfg, env: &Env, n: usize, only: Option<Arm>, out: &mut Out) {
    let arms = [Arm::Gv, Arm::Bv, Arm::Ntp, Arm::Ntp2, Arm::Sup, Arm::Bag];
    for arm in arms.into_iter().filter(|a| only.is_none_or(|o| o == *a)) {
        let c = Cfg { arm, ckpt: None, ..cfg.clone() };
        let d = c.width::<M>(env);
        let (mut wsecs, mut toks) = (f64::NAN, 0usize);
        let mut model = (arm != Arm::Bag).then(|| build_model::<M>(&c, env, d));
        if let Some(m) = model.as_mut() {
            let mut adam = Adam::new(m.store.len());
            let t = Instant::now();
            for step in 1..=n {
                let so = writer_step(&c, env, m, step);
                assert!(so.loss.is_finite());
                adam.step(&mut m.store.data, &so.grad, c.lr, c.wd, c.clip, step);
                toks += so.tokens;
            }
            wsecs = t.elapsed().as_secs_f64() / n as f64;
        }
        let (row_dim, e_dim) = match model.as_ref() { None => (env.de, env.de), Some(mm) => (M::rows_shape(&mm.w).1, M::e_dim(&mm.w)) };
        let hs = build_heads(&c, env, row_dim, e_dim);
        let t = Instant::now();
        for step in 1..=n { let _ = head_step(&c, env, model.as_ref(), &hs, step); }
        let hsecs = t.elapsed().as_secs_f64() / n as f64;
        out.emit(serde_json::json!({"kind": "probe", "core": M::NAME, "arm": arm.name(), "d": d, "writer_params": if arm == Arm::Bag { 0 } else { c.writer_params::<M>(env, d) },
            "batch_worlds": c.batch, "steps": n, "threads": c.threads, "secs_per_writer_step": wsecs,
            "tokens_per_step": if n > 0 && arm != Arm::Bag { toks as f64 / n as f64 } else { 0.0 },
            "renderings_per_world": renderings_per_world(&c), "secs_per_head_step": hsecs, "head_batch": c.head_batch}));
    }
}

fn main() {
    if std::env::var("MODGRAD_BACKEND").as_deref() != Ok("cpu") {
        eprintln!("jg0_views: run with MODGRAD_BACKEND=cpu (CPU-only harness).");
        std::process::exit(2);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kv = parse_kv(&args);
    let cfg = Cfg::from_kv(&kv);
    let mut out = Out(kv.get("out").map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap()));
    let env = Env::from_hf();
    eprintln!("jg0: {} closed vocabulary {} tokens, d_in {}", env.source, env.v, env.de);
    if let Some(n) = kv.get("probe") {
        let only = kv.get("arm").map(|a| Arm::parse(a));
        match cfg.core.as_str() {
            "cmm" => probe::<CmmMemory>(&cfg, &env, n.parse().unwrap(), only, &mut out),
            "ctm" => probe::<NoMemory>(&cfg, &env, n.parse().unwrap(), only, &mut out),
            c => panic!("--core {c}: cmm or ctm"),
        }
        return;
    }
    match cfg.core.as_str() {
        "cmm" => { run::<CmmMemory>(&cfg, &env, &mut out); }
        "ctm" => { run::<NoMemory>(&cfg, &env, &mut out); }
        c => panic!("--core {c}: cmm or ctm"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(arm: Arm) -> Cfg { tiny_core(arm, "cmm") }

    /// Tiny config; the CTM core gets d = 32 (its sync vector splits into 32 rows).
    fn tiny_core(arm: Arm, core: &str) -> Cfg {
        let mut kv = HashMap::new();
        kv.insert("arm".to_string(), arm.name().to_string());
        kv.insert("core".to_string(), core.to_string());
        let mut c = Cfg::from_kv(&kv);
        c.d = Some(if core == "ctm" { 32 } else { 8 }); c.m_s = 3; c.m_l = 4; c.heads = 2; c.syn_depth = 2;
        c.batch = 4; c.steps = 3; c.slices = 16; c.proj_hidden = 16; c.proj_out = 12;
        c.head_steps = 3; c.head_batch = 3; c.head_dim = 8; c.head_hidden = 8;
        c.test_n = 6; c.dev_n = 6; c.rank_every = 2; c.rho_k = 4; c.threads = 2;
        c
    }

    fn finite(v: &serde_json::Value) -> bool {
        match v {
            serde_json::Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
            serde_json::Value::Array(a) => a.iter().all(finite),
            serde_json::Value::Object(o) => o.values().all(finite),
            _ => true,
        }
    }

    /// Every arm, on both cores, runs 3 writer steps and 3 head steps on a
    /// tiny config with finite losses; M1, M1-e, M2, M3 and the effective
    /// rank run on 6 worlds.
    fn smoke<M: Core>(core: &str) {
        let env = Env::synthetic(24, 1);
        for arm in [Arm::Gv, Arm::Bv, Arm::Ntp, Arm::Ntp2, Arm::Sup, Arm::Bag] {
            let cfg = tiny_core(arm, core);
            if arm != Arm::Bag {
                let m = build_model::<M>(&cfg, &env, cfg.d.unwrap());
                for step in 1..=3 {
                    let so = writer_step(&cfg, &env, &m, step);
                    assert!(so.loss.is_finite() && so.grad.iter().all(|g| g.is_finite()), "{core} {arm:?} step {step}: loss {}", so.loss);
                    assert!(so.grad.iter().any(|&g| g != 0.0), "{core} {arm:?}: zero gradient");
                }
            }
            let fin = run::<M>(&cfg, &env, &mut Out(None));
            assert!(fin["m1"]["n"].as_u64() == Some(72), "{core} {arm:?}: {fin}");
            assert!(finite(&fin["m1"]) && finite(&fin["m1e"]) && finite(&fin["m2"]) && finite(&fin["m3"]), "{core} {arm:?}: non-finite metric {fin}");
        }
    }

    #[test]
    fn smoke_every_arm_cmm() { smoke::<CmmMemory>("cmm"); }

    #[test]
    fn smoke_every_arm_ctm() { smoke::<NoMemory>("ctm"); }

    /// The shard count does not change the JEPA update (the loss is
    /// computed once on the whole batch), nor the NTP one.
    #[test]
    fn sharding_does_not_change_the_update() {
        let env = Env::synthetic(24, 2);
        for arm in [Arm::Gv, Arm::Ntp2, Arm::Sup] {
            let mut c1 = tiny(arm);
            c1.threads = 1;
            let mut c3 = c1.clone();
            c3.threads = 3;
            let m = build_model::<CmmMemory>(&c1, &env, 8);
            let (a, b) = (writer_step(&c1, &env, &m, 1), writer_step(&c3, &env, &m, 1));
            assert!((a.loss - b.loss).abs() < 1e-4 * a.loss.abs().max(1.0), "{arm:?}: {} vs {}", a.loss, b.loss);
            let diff = a.grad.iter().zip(&b.grad).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let scale = a.grad.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-3 * scale.max(1e-6), "{arm:?}: grad diff {diff} of {scale}");
        }
    }

    /// Batched mixed-length encoding gives each sequence the e it gets alone.
    fn mixed_length<M: Core>(core: &str) {
        let env = Env::synthetic(24, 3);
        let cfg = tiny_core(Arm::Gv, core);
        let m = build_model::<M>(&cfg, &env, cfg.d.unwrap());
        let (ed, (rn, rd)) = (M::e_dim(&m.w), M::rows_shape(&m.w));
        let seqs: Vec<Seq> = [7usize, 3, 5, 1].iter().map(|&l| Seq { toks: (0..l as u32).map(|t| 1 + t).collect(), masked: (0..l).map(|t| t == 2).collect() }).collect();
        let (e, rows) = writer_embed(&m.w, &m.store, &env, &seqs, 2, true);
        for (i, s) in seqs.iter().enumerate() {
            let (e1, r1) = writer_embed(&m.w, &m.store, &env, std::slice::from_ref(s), 1, true);
            for j in 0..ed { assert!((e[i * ed + j] - e1[j]).abs() < 1e-5, "{core} seq {i}"); }
            let (r, r1) = (rows.as_ref().unwrap(), r1.unwrap());
            for j in 0..rn * rd { assert!((r[i * rn * rd + j] - r1[j]).abs() < 1e-5); }
        }
    }

    #[test]
    fn mixed_length_batch_equals_single() { mixed_length::<CmmMemory>("cmm"); mixed_length::<NoMemory>("ctm"); }

    /// The CTM core's e is its sync vector (the readout's input), and its M1
    /// rows are that vector cut into 32 rows.
    #[test]
    fn ctm_core_e_is_the_sync_vector() {
        let env = Env::synthetic(24, 5);
        let cfg = tiny_core(Arm::Gv, "ctm");
        let m = build_model::<NoMemory>(&cfg, &env, 32);
        let s = Seq::plain(vec![1, 2, 3, 4]);
        let (e, rows) = writer_embed(&m.w, &m.store, &env, std::slice::from_ref(&s), 1, true);
        assert_eq!(e, rows.unwrap());
        let mut o = Eager;
        let p = m.store.lift(&mut o);
        let mut st = m.w.init(&mut o, &p, 1, &Reset::Learned);
        let mut last = None;
        for t in 0..4 { let x = Tensor::from_slice(&x_rows(&env, &[&s], t), 1, env.de); last = Some(m.w.step_sync(&mut o, &p, &mut st, &x, 1)); }
        assert_eq!(e, last.unwrap().data);
    }

    #[test]
    fn checkpoint_resumes_exactly() {
        let env = Env::synthetic(24, 4);
        let dir = std::env::temp_dir().join(format!("jg0_ckpt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.ckpt").to_str().unwrap().to_string();
        let mut c = tiny(Arm::Ntp);
        c.steps = 4; c.rank_every = 2;
        // Straight 4 steps.
        let mut a = build_model::<CmmMemory>(&c, &env, 8);
        train_writer(&c, &env, &mut a, &mut Out(None));
        // 2 steps, checkpoint, fresh model, resume to 4.
        let mut c2 = c.clone(); c2.steps = 2; c2.ckpt = Some(path.clone());
        let mut b = build_model::<CmmMemory>(&c2, &env, 8);
        train_writer(&c2, &env, &mut b, &mut Out(None));
        let mut c4 = c.clone(); c4.ckpt = Some(path.clone());
        let mut b2 = build_model::<CmmMemory>(&c4, &env, 8);
        train_writer(&c4, &env, &mut b2, &mut Out(None));
        assert_eq!(a.store.data, b2.store.data, "resume is not exact");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scene_explained_extremes() {
        // Renderings identical within a world: ρ = 1; pure noise: ρ ≈ 1/reps.
        let (w, r, d) = (40, 5, 6);
        let mut rng = SimpleRng::new(1);
        let centers: Vec<f32> = (0..w * d).map(|_| rng.next_normal()).collect();
        let same: Vec<f32> = (0..w * r * d).map(|t| centers[(t / (r * d)) * d + t % d]).collect();
        assert!((scene_explained(&same, d, w, r, 4).0 - 1.0).abs() < 1e-6);
        let noise: Vec<f32> = (0..w * r * d).map(|_| rng.next_normal()).collect();
        let (rk, rf, _) = scene_explained(&noise, d, w, r, 4);
        assert!((rf - 0.2).abs() < 0.05 && (rk - 0.2).abs() < 0.08, "noise ρ {rk} / {rf}");
    }
}
