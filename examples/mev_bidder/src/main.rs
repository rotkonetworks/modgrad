//! `mev_bidder` — train & backtest a `modgrad` `Ctm<CmmMemory>` adaptive Flare MEV bidder
//! against exact counterfactual post-Helicon (SAE) FLR P&L.
//!
//! Run:
//!   cargo run --release -p mev_bidder -- \
//!     --data /path/to/mev_races_nov_dec_2026.jsonl \
//!     --out  /path/to/models/cmm_bidder_v1.json

use std::collections::VecDeque;
use std::fs;
use std::num::NonZeroU32;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::consolidation::{consolidate_reverse, SalienceBuffer};
use modgrad_ctm::cmm::lejepa::{sigreg_sampled, EppsPulleyGrid};
use modgrad_ctm::cmm::{
    init_log_spaced_decay, settle_penalty, CmmConfig, CmmMemory, CoreOptions, Ctm, CtmCoreConfig,
    NoMemory, ParamStore, Reset, Residual, WorkingMemory,
};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};
use serde::{Deserialize, Serialize};

const OBS_DIM: usize = 16;
const ACT_DIM: usize = 17; // 0 = SKIP, 1..=16 = TIP_FRACS[a-1]
const TIP_FRACS: [f64; 16] = [
    0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.29, 0.37,
    0.46, 0.55, 0.65, 0.75, 0.84, 0.90, 0.95, 0.99,
];
const MODEL_SEED: u64 = 2026;
const MODEL_PREFIX: &str = "mev";
const D_MODEL: usize = 64;
const M_S: usize = 6;
const NLM_HIDDEN: usize = 8;
const SYN_DEPTH: usize = 4;
const M_L: usize = 8;

#[derive(Debug, Deserialize)]
struct RaceRecord {
    date: String,
    #[allow(dead_code)]
    ts_ns: u128,
    eval_block: u64,
    strategy: String,
    #[allow(dead_code)]
    route: String,
    est_profit_wflr: f64,
    quote_size_wflr: f64,
    spread_pct: f64,
    base_gas: u128,
    trigger_gas_price: u128,
    trigger_tx_hash: Option<String>,
    race_mode: String,
    clearing_gwei: f64,
    winner_gas_used: u64,
    n_reverts: u64,
}

#[derive(Debug, Clone)]
struct Race {
    date: String,
    eval_block: u64,
    strategy: String,
    est_profit_wflr: f64,
    base_fee_gwei: f64,
    est_gas_used: f64,
    gas_limit: f64,
    safe_tip_budget_gwei: f64,
    clearing_gwei: f64,
    n_reverts: u64,
    /// Strictly causal input features (uses only settled races with eval_block + 2 < current eval_block).
    features: [f32; OBS_DIM],
    /// Exact unclipped FLR P&L per action `0..ACT_DIM`.
    pnl_exact: [f64; ACT_DIM],
    /// Normalized & clipped reward for training loss only.
    reward_train: [f32; ACT_DIM],
    /// Best action index under exact P&L.
    best_action: usize,
    /// `eval_block - prev_eval_block` for pause-time consolidation trigger.
    delta_blocks: u64,
    /// Whether this record has `safe_tip_budget_gwei > 0`.
    can_fire: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Checkpoint {
    version: u32,
    prefix: String,
    seed: u64,
    obs_dim: usize,
    act_dim: usize,
    tip_fracs: [f64; 16],
    core_cfg: CtmCoreConfig,
    mem_cfg: CmmConfig,
    opts: CoreOptions,
    pairs_l: Vec<usize>,
    pairs_r: Vec<usize>,
    named_tensors: Vec<(String, Vec<f32>)>,
}

struct Args {
    data_path: String,
    out_path: String,
    steps: usize,
    batch: usize,
    seq_len: usize,
    lr: f32,
    seed: u64,
    eval_every: usize,
}

fn parse_args() -> Args {
    let mut args = Args {
        data_path: String::new(),
        out_path: "cmm_bidder_v1.json".into(),
        steps: 360,
        batch: 16,
        seq_len: 32,
        lr: 3e-3,
        seed: 42,
        eval_every: 40,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--data" => args.data_path = it.next().unwrap_or_default(),
            "--out" => args.out_path = it.next().unwrap_or(args.out_path),
            "--steps" => args.steps = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.steps),
            "--batch" => args.batch = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.batch),
            "--seq-len" => args.seq_len = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.seq_len),
            "--lr" => args.lr = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.lr),
            "--seed" => args.seed = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.seed),
            "--eval-every" => args.eval_every = it.next().and_then(|s| s.parse().ok()).unwrap_or(args.eval_every),
            _ => {}
        }
    }
    if args.data_path.is_empty() {
        eprintln!("Usage: mev_bidder --data <jsonl> [--out <model.json>] [--steps 360] [--batch 16] [--seq-len 32] [--lr 3e-3] [--seed 42]");
        std::process::exit(1);
    }
    args
}

fn strat_default_gas(s: &str) -> f64 {
    match s {
        "xpool" | "spark" => 800_000.0,
        _ => 1_200_000.0,
    }
}

fn pnl_for_bid(r: &RaceRecord, est_gas_used: f64, gas_limit: f64, base_fee_gwei: f64, safe_tip_budget_gwei: f64, tip_frac: f64) -> (f64, i8) {
    if safe_tip_budget_gwei <= 0.0 || tip_frac <= 0.0 {
        return (0.0, 0); // skipped / blocked by fee floor
    }
    let bid_gwei = base_fee_gwei + tip_frac * safe_tip_budget_gwei;
    if r.clearing_gwei <= 0.0 || bid_gwei > r.clearing_gwei {
        let pnl = r.est_profit_wflr - est_gas_used * bid_gwei * 1e-9;
        (pnl, 1) // win
    } else {
        let pnl = -0.5 * gas_limit * bid_gwei * 1e-9;
        (pnl, -1) // revert
    }
}

fn load_races(path: &str) -> (Vec<Race>, usize) {
    let text = fs::read_to_string(path).expect("read dataset jsonl");
    let mut raw: Vec<RaceRecord> = Vec::new();
    let mut gt500 = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let rec: RaceRecord = serde_json::from_str(line).expect("parse race jsonl line");
        if rec.est_profit_wflr > 500.0 {
            gt500 += 1;
        }
        raw.push(rec);
    }
    raw.sort_by_key(|r| (r.eval_block, r.ts_ns));

    // Strictly causal feedback queue: only apply outcome of race i once i.eval_block + 2 < current.eval_block.
    let mut pending: VecDeque<(u64, f64, u64)> = VecDeque::new(); // (settle_block, clearing_gwei, n_reverts)
    let mut prev_clearing_gwei = 0.0f64;
    let mut ema_clearing_gwei = 0.0f64;
    let mut prev_n_reverts = 0.0f64;
    let mut prev_block = raw.first().map(|r| r.eval_block).unwrap_or(0);

    let mut races = Vec::with_capacity(raw.len());
    for r in &raw {
        while let Some(&(settle_b, cg, nr)) = pending.front() {
            if settle_b < r.eval_block {
                pending.pop_front();
                if cg > 0.0 {
                    prev_clearing_gwei = cg;
                    ema_clearing_gwei = if ema_clearing_gwei <= 0.0 {
                        cg
                    } else {
                        0.8 * ema_clearing_gwei + 0.2 * cg
                    };
                }
                prev_n_reverts = nr as f64;
            } else {
                break;
            }
        }

        let est_gas_used = if (150_000..=2_500_000).contains(&r.winner_gas_used) {
            r.winner_gas_used as f64
        } else {
            strat_default_gas(&r.strategy)
        };
        let gas_limit = (est_gas_used * 1.35).round();
        let base_fee_gwei = (r.base_gas as f64 / 1e9).max(25.0);
        let profit_cap_gwei = r.est_profit_wflr / (1.1 * gas_limit * 1e-9);
        let safe_tip_budget_gwei = (profit_cap_gwei - base_fee_gwei).max(0.0);
        let delta_blocks = r.eval_block.saturating_sub(prev_block);
        prev_block = r.eval_block;

        let mut features = [0.0f32; OBS_DIM];
        features[0] = (r.est_profit_wflr.max(0.0) as f32).ln_1p() / 5.0;
        features[1] = (r.quote_size_wflr.max(0.0) as f32).ln_1p() / 14.0;
        features[2] = (r.spread_pct.clamp(0.0, 5.0) as f32) / 5.0;
        features[3] = (base_fee_gwei as f32).ln_1p() / 8.0;
        features[4] = (profit_cap_gwei.max(0.0) as f32).ln_1p() / 12.0;
        features[5] = ((r.trigger_gas_price as f64 / 1e9).max(0.0) as f32).ln_1p() / 12.0;
        features[6] = if r.trigger_tx_hash.is_some() { 1.0 } else { 0.0 };
        features[7] = if r.race_mode == "Frontrun" { 1.0 } else { 0.0 };
        match r.strategy.as_str() {
            "xpool" => features[8] = 1.0,
            "spark" => features[9] = 1.0,
            "cycle" => features[10] = 1.0,
            _ => features[11] = 1.0,
        }
        features[12] = (prev_clearing_gwei as f32).ln_1p() / 12.0;
        features[13] = (ema_clearing_gwei as f32).ln_1p() / 12.0;
        features[14] = (prev_n_reverts as f32).ln_1p() / 3.0;
        features[15] = (delta_blocks as f32).ln_1p() / 10.0;

        let mut pnl_exact = [0.0f64; ACT_DIM];
        let mut reward_train = [0.0f32; ACT_DIM];
        let mut best_action = 0usize;
        let mut best_pnl = 0.0f64;
        for a in 1..ACT_DIM {
            let (p, _code) = pnl_for_bid(r, est_gas_used, gas_limit, base_fee_gwei, safe_tip_budget_gwei, TIP_FRACS[a - 1]);
            pnl_exact[a] = p;
            // Cap training reward only to prevent a single 70k FLR outlier from hijacking gradients.
            let p_cap = if p >= 0.0 { p.min(100.0) } else { p.max(-50.0) };
            reward_train[a] = (p_cap / 10.0) as f32;
            if p > best_pnl {
                best_pnl = p;
                best_action = a;
            }
        }

        // Enqueue settlement for future decisions ONLY (strictly causal).
        pending.push_back((r.eval_block + 2, r.clearing_gwei, r.n_reverts));

        races.push(Race {
            date: r.date.clone(),
            eval_block: r.eval_block,
            strategy: r.strategy.clone(),
            est_profit_wflr: r.est_profit_wflr,
            base_fee_gwei,
            est_gas_used,
            gas_limit,
            safe_tip_budget_gwei,
            clearing_gwei: r.clearing_gwei,
            n_reverts: r.n_reverts,
            features,
            pnl_exact,
            reward_train,
            best_action,
            delta_blocks,
            can_fire: safe_tip_budget_gwei > 0.0,
        });
    }
    (races, gt500)
}

#[derive(Default, Clone)]
struct EvalStats {
    pnl: f64,
    pnl_cap500: f64,
    wins: usize,
    reverts: usize,
    skips: usize,
    revert_gas_flr: f64,
    tip_sum: f64,
    tip_n: usize,
}

impl EvalStats {
    fn record(&mut self, pnl: f64, pnl_cap: f64, code: i8, tip_frac: f64) {
        self.pnl += pnl;
        self.pnl_cap500 += pnl_cap;
        match code {
            1 => {
                self.wins += 1;
                self.tip_sum += tip_frac;
                self.tip_n += 1;
            }
            -1 => {
                self.reverts += 1;
                self.revert_gas_flr += -pnl;
                self.tip_sum += tip_frac;
                self.tip_n += 1;
            }
            _ => self.skips += 1,
        }
    }

    fn print_row(&self, name: &str, oracle_pnl: f64) {
        let fires = self.wins + self.reverts;
        let wr = if fires > 0 {
            100.0 * self.wins as f64 / fires as f64
        } else {
            0.0
        };
        let pct_oracle = if oracle_pnl > 0.0 {
            100.0 * self.pnl / oracle_pnl
        } else {
            0.0
        };
        let avg_tip = if self.tip_n > 0 {
            self.tip_sum / self.tip_n as f64
        } else {
            0.0
        };
        println!(
            "  {:<20} | {:>10.1} | {:>9.1} | {:>5} | {:>7} | {:>5} | {:>5.1}% | {:>10.1} | {:>6.2} | {:>6.1}%",
            name, self.pnl, self.pnl_cap500, self.wins, self.reverts, self.skips, wr, self.revert_gas_flr, avg_tip, pct_oracle
        );
    }
}

fn cap500_pnl(r: &Race, pnl: f64, code: i8) -> f64 {
    if code == 1 && r.est_profit_wflr > 500.0 {
        pnl - (r.est_profit_wflr - 500.0)
    } else {
        pnl
    }
}

fn eval_static(races: &[Race], tip_frac: f64) -> EvalStats {
    let mut st = EvalStats::default();
    for r in races {
        if !r.can_fire || tip_frac <= 0.0 {
            st.record(0.0, 0.0, 0, 0.0);
            continue;
        }
        let bid_gwei = r.base_fee_gwei + tip_frac * r.safe_tip_budget_gwei;
        if r.clearing_gwei <= 0.0 || bid_gwei > r.clearing_gwei {
            let p = r.est_profit_wflr - r.est_gas_used * bid_gwei * 1e-9;
            st.record(p, cap500_pnl(r, p, 1), 1, tip_frac);
        } else {
            let p = -0.5 * r.gas_limit * bid_gwei * 1e-9;
            st.record(p, p, -1, tip_frac);
        }
    }
    st
}

fn eval_oracle(races: &[Race]) -> EvalStats {
    let mut st = EvalStats::default();
    for r in races {
        let a = r.best_action;
        if a == 0 {
            st.record(0.0, 0.0, 0, 0.0);
        } else {
            let p = r.pnl_exact[a];
            let c = if p >= 0.0 && (r.clearing_gwei <= 0.0 || r.base_fee_gwei + TIP_FRACS[a - 1] * r.safe_tip_budget_gwei > r.clearing_gwei) { 1 } else { -1 };
            st.record(p, cap500_pnl(r, p, c), c, TIP_FRACS[a - 1]);
        }
    }
    st
}

/// Chronological replay mirroring `src/bidding/adaptive.rs` EMA premium logic
/// on top of base `TIP_SHARE=0.25` (strictly causal settlement queue).
fn eval_ema_adaptive(races: &[Race], val_start: usize, test_start: usize) -> (EvalStats, EvalStats) {
    use std::collections::HashMap;
    let mut prem: HashMap<String, u64> = HashMap::new();
    let mut pending: VecDeque<(u64, String, u64, u64)> = VecDeque::new();
    let mut val_st = EvalStats::default();
    let mut test_st = EvalStats::default();
    let smoothing_n = 16u64;
    let max_prem_gwei = 20_000u64;

    for (i, r) in races.iter().enumerate() {
        while let Some((sb, ..)) = pending.front() {
            if *sb < r.eval_block {
                let (_, strat, our_b, win_g) = pending.pop_front().unwrap();
                let cur = *prem.get(&strat).unwrap_or(&0);
                let next = if win_g > our_b {
                    let bump = (win_g - our_b) / smoothing_n;
                    cur.saturating_add(bump.max(1)).min(max_prem_gwei)
                } else {
                    (cur * 7) / 8
                };
                prem.insert(strat, next);
            } else {
                break;
            }
        }
        let (pnl, code, our_bid_gwei) = if !r.can_fire {
            (0.0, 0i8, 0u64)
        } else {
            let cap = r.base_fee_gwei + r.safe_tip_budget_gwei;
            let p_add = *prem.get(&r.strategy).unwrap_or(&0) as f64;
            let bid_gwei = (r.base_fee_gwei + 0.25 * r.safe_tip_budget_gwei + p_add).min(cap);
            if r.clearing_gwei <= 0.0 || bid_gwei > r.clearing_gwei {
                (r.est_profit_wflr - r.est_gas_used * bid_gwei * 1e-9, 1, bid_gwei as u64)
            } else {
                (-0.5 * r.gas_limit * bid_gwei * 1e-9, -1, bid_gwei as u64)
            }
        };
        if code != 0 {
            let win_g = if code == -1 {
                (r.clearing_gwei.ceil() as u64).max(our_bid_gwei.saturating_add(1))
            } else {
                r.clearing_gwei.ceil() as u64
            };
            pending.push_back((r.eval_block + 2, r.strategy.clone(), our_bid_gwei, win_g));
        }
        let tf = if code != 0 && r.safe_tip_budget_gwei > 0.0 {
            ((our_bid_gwei as f64 - r.base_fee_gwei) / r.safe_tip_budget_gwei).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pc = cap500_pnl(r, pnl, code);
        if i >= test_start {
            test_st.record(pnl, pc, code, tf);
        } else if i >= val_start {
            val_st.record(pnl, pc, code, tf);
        }
    }
    (val_st, test_st)
}

fn core_cfg() -> CtmCoreConfig {
    CtmCoreConfig {
        d_in: OBS_DIM,
        d: D_MODEL,
        m_s: M_S,
        nlm_hidden: NLM_HIDDEN,
        n_sync: D_MODEL,
        out_dims: ACT_DIM,
        syn_depth: SYN_DEPTH,
    }
}

fn mem_cfg() -> CmmConfig {
    CmmConfig {
        m_l: M_L,
        blocks: 1,
        heads: 4,
        residual: Residual::Gated,
        cadence: NonZeroU32::new(1).unwrap(),
        recall_k: 2,
        ..Default::default()
    }
}

fn build_cmm(seed: u64) -> (Ctm<CmmMemory>, ParamStore, CmmConfig, CoreOptions) {
    let mut store = ParamStore::new();
    let mut rng = SimpleRng::new(seed);
    let opts = CoreOptions::cmm_v4(SYN_DEPTH);
    let mc = mem_cfg();
    let ctm = Ctm::<CmmMemory>::build_with(MODEL_PREFIX, core_cfg(), opts, &mc, &mut store, &mut rng);
    init_log_spaced_decay(&mut store, 0.35, 4.5);
    (ctm, store, mc, opts)
}

fn build_nomem(seed: u64) -> (Ctm<NoMemory>, ParamStore) {
    let mut store = ParamStore::new();
    let mut rng = SimpleRng::new(seed);
    let opts = CoreOptions::cmm_v4(SYN_DEPTH);
    let ctm = Ctm::<NoMemory>::build_with(MODEL_PREFIX, core_cfg(), opts, &(), &mut store, &mut rng);
    init_log_spaced_decay(&mut store, 0.35, 4.5);
    (ctm, store)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn action_code(r: &Race, a: usize) -> i8 {
    if a == 0 || !r.can_fire {
        return 0;
    }
    let bid_gwei = r.base_fee_gwei + TIP_FRACS[a - 1] * r.safe_tip_budget_gwei;
    if r.clearing_gwei <= 0.0 || bid_gwei > r.clearing_gwei { 1 } else { -1 }
}

/// Chronological online evaluation in Eager mode over ALL races (Train -> Val -> Test)
/// so recurrent/CMM memory `B` continuously adapts across the Dec 15 regime shift!
fn eval_model<M: WorkingMemory>(
    ctm: &Ctm<M>,
    store: &ParamStore,
    races: &[Race],
    val_start: usize,
    test_start: usize,
    use_consolidation: bool,
) -> (EvalStats, EvalStats, f64) {
    let mut ea = Eager;
    let pe = store.lift(&mut ea);
    let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
    let mut salience = SalienceBuffer::new(16);
    let mut pending_sal: VecDeque<(u64, f32, modgrad_autograd::Tensor)> = VecDeque::new();
    let mut val_st = EvalStats::default();
    let mut test_st = EvalStats::default();

    let t0 = Instant::now();
    for (i, r) in races.iter().enumerate() {
        if use_consolidation {
            while let Some((sb, ..)) = pending_sal.front() {
                if *sb < r.eval_block {
                    let (_, sal, x_old) = pending_sal.pop_front().unwrap();
                    salience.push(sal, x_old);
                } else {
                    break;
                }
            }
            if r.delta_blocks > 30 && !salience.is_empty() {
                let replay = salience.drain_reverse_salient(4);
                consolidate_reverse(ctm, &mut ea, &pe, &mut st, &replay, 1);
            }
        }

        let x = Ctm::<M>::input(&mut ea, &r.features, 1, OBS_DIM);
        let logits = ctm.step(&mut ea, &pe, &mut st, &x, 1);
        let a = argmax(&logits.data);

        let (pnl, code, tf) = if !r.can_fire || a == 0 {
            (0.0, 0, 0.0)
        } else {
            (r.pnl_exact[a], action_code(r, a), TIP_FRACS[a - 1])
        };
        let pc = cap500_pnl(r, pnl, code);
        if i >= test_start {
            test_st.record(pnl, pc, code, tf);
        } else if i >= val_start {
            val_st.record(pnl, pc, code, tf);
        }

        if use_consolidation {
            let best_p = r.pnl_exact[r.best_action].max(0.0);
            let sal = (best_p.ln_1p() + r.clearing_gwei.ln_1p() * 0.5) as f32;
            pending_sal.push_back((r.eval_block + 2, sal, x));
        }
    }
    let us_per_step = (t0.elapsed().as_secs_f64() * 1e6) / races.len().max(1) as f64;
    (val_st, test_st, us_per_step)
}

fn train_model<M: WorkingMemory>(
    label: &str,
    ctm: &Ctm<M>,
    store: &mut ParamStore,
    races: &[Race],
    train_end: usize,
    val_start: usize,
    test_start: usize,
    args: &Args,
    use_consolidation: bool,
) -> (Vec<f32>, f64) {
    let mut rng = SimpleRng::new(args.seed);
    let grid = EppsPulleyGrid::default();
    let opt_cfg = OptimizerConfig {
        lr: args.lr,
        grad_clip: 1.0,
        ..Default::default()
    };
    let mut opt_state = AdamW::init(store.data.len(), &opt_cfg);
    let max_start = train_end.saturating_sub(args.seq_len);
    assert!(max_start > 0, "train split smaller than seq_len");

    let mut best_val_pnl = f64::NEG_INFINITY;
    let mut best_data = store.data.clone();
    let mut best_test_pnl = f64::NEG_INFINITY;

    let t_start = Instant::now();
    for step in 0..args.steps {
        let mut starts = Vec::with_capacity(args.batch);
        for _ in 0..args.batch {
            starts.push(rng.below(max_start));
        }

        let mut tape = Tape::new();
        let p = store.lift_tape(&mut tape);
        let mut st = ctm.init(&mut tape, &p, args.batch, &Reset::Learned);
        let mut prev_z = st.z.clone();
        let mut obj_acc = None;
        let mut ce_acc = None;
        let mut settle_acc = None;
        let mut z_last = None;
        let mut expected_r_sum = 0.0f32;

        for t in 0..args.seq_len {
            let mut x_buf = Vec::with_capacity(args.batch * OBS_DIM);
            let mut r_buf = Vec::with_capacity(args.batch * ACT_DIM);
            let mut best_acts = Vec::with_capacity(args.batch);
            for &s in &starts {
                let r = &races[s + t];
                x_buf.extend_from_slice(&r.features);
                r_buf.extend_from_slice(&r.reward_train);
                best_acts.push(r.best_action);
            }
            let x = Ctm::<M>::input(&mut tape, &x_buf, args.batch, OBS_DIM);
            let r_var = Ctm::<M>::input(&mut tape, &r_buf, args.batch, ACT_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st, &x, args.batch);

            // Differentiable expected counterfactual P&L + entropy bonus
            let probs = Ops::softmax_rows(&mut tape, &logits);
            let log_probs = Ops::log_softmax_rows(&mut tape, &logits);
            let exp_prod = Ops::mul(&mut tape, &probs, &r_var);
            let exp_r = Ops::sum(&mut tape, &exp_prod);
            expected_r_sum += tape.val(exp_r).data[0];

            let plogp = Ops::mul(&mut tape, &probs, &log_probs);
            let neg_ent = Ops::sum(&mut tape, &plogp);
            let ent_term = Ops::scalar_mul(&mut tape, &neg_ent, 0.05);
            let step_obj = Ops::sub(&mut tape, &ent_term, &exp_r); // minimize -E[R] + 0.05 * sum(p log p)
            obj_acc = Some(match obj_acc {
                None => step_obj,
                Some(prev) => Ops::add(&mut tape, &prev, &step_obj),
            });

            let ce = tape.softmax_cross_entropy(logits, best_acts);
            ce_acc = Some(match ce_acc {
                None => ce,
                Some(prev) => Ops::add(&mut tape, &prev, &ce),
            });

            if t >= args.seq_len - 2 {
                let sp = settle_penalty(&mut tape, &prev_z, &st.z, 0.01);
                settle_acc = Some(match settle_acc {
                    None => sp,
                    Some(prev) => Ops::add(&mut tape, &prev, &sp),
                });
            }
            prev_z = st.z.clone();
            if t == args.seq_len - 1 {
                z_last = Some(st.z.clone());
            }
        }

        let norm = 1.0 / (args.batch * args.seq_len) as f32;
        let obj_mean = Ops::scalar_mul(&mut tape, &obj_acc.unwrap(), norm);
        let ce_mean = Ops::scalar_mul(&mut tape, &ce_acc.unwrap(), 0.05 / args.seq_len as f32);
        let sig_raw = sigreg_sampled(&mut tape, z_last.as_ref().unwrap(), 16, &mut rng, &grid);
        let sig = Ops::scalar_mul(&mut tape, &sig_raw, 0.02);
        let l0 = Ops::add(&mut tape, &obj_mean, &ce_mean);
        let l1 = Ops::add(&mut tape, &l0, &sig);
        let loss = Ops::add(&mut tape, &l1, &settle_acc.unwrap());
        let lv = tape.val(loss).data[0];

        let frac = step as f32 / args.steps.max(1) as f32;
        let lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = store.collect_grads(&g, &p);
        opt_state = AdamW::step(&mut store.data, &grads, opt_state, lr, opt_cfg.grad_clip);

        if step == 0 || (step + 1) % args.eval_every == 0 || step + 1 == args.steps {
            let (vs, ts, _us) = eval_model(ctm, store, races, val_start, test_start, use_consolidation);
            let marker = if vs.pnl > best_val_pnl {
                best_val_pnl = vs.pnl;
                best_test_pnl = ts.pnl;
                best_data = store.data.clone();
                " *BEST*"
            } else {
                ""
            };
            println!(
                "  [{label}] step {:3}/{:<3} loss={lv:+.4} E[R]={:+.3} | val={:>9.1} (W{}/R{}) | test={:>8.1} (W{}/R{}) lr={lr:.5}{marker}",
                step + 1,
                args.steps,
                expected_r_sum * norm,
                vs.pnl, vs.wins, vs.reverts,
                ts.pnl, ts.wins, ts.reverts,
            );
        }
    }
    println!(
        "  [{label}] done in {:.1}s (best val={best_val_pnl:.1}, corresponding test={best_test_pnl:.1})",
        t_start.elapsed().as_secs_f32()
    );
    (best_data, best_val_pnl)
}

fn main() {
    let args = parse_args();
    println!("=== modgrad MEV Bidder (Ctm<CmmMemory> vs Ctm<NoMemory> vs Baselines) ===");
    let (races, gt500) = load_races(&args.data_path);
    let val_start = races.iter().position(|r| r.date.as_str() >= "2026-12-01").expect("val split");
    let test_start = races.iter().position(|r| r.date.as_str() >= "2026-12-15").expect("test split");
    let train_slice = &races[..val_start];
    let val_slice = &races[val_start..test_start];
    let test_slice = &races[test_start..];
    println!(
        "Loaded {} races (>500 FLR count={}): train={} (Nov 15-30), val={} (Dec 1-14), test={} (Dec 15-28)",
        races.len(), gt500, train_slice.len(), val_slice.len(), test_slice.len()
    );

    // 1. Train Ctm<NoMemory> baseline ablation
    let (ctm_nm, mut store_nm) = build_nomem(MODEL_SEED);
    println!("\n[1/2] Training Ctm<NoMemory> (d={D_MODEL}, syn_depth={SYN_DEPTH}, params={})", store_nm.data.len());
    let (best_nm, _) = train_model("NoMem", &ctm_nm, &mut store_nm, &races, val_start, val_start, test_start, &args, false);
    store_nm.data = best_nm;

    // 2. Train Ctm<CmmMemory> bidder
    let (ctm_cmm, mut store_cmm, mc, opts) = build_cmm(MODEL_SEED);
    println!(
        "\n[2/2] Training Ctm<CmmMemory> (d={D_MODEL}, syn_depth={SYN_DEPTH}, m_l={M_L}, params={}, int8≈{} KB)",
        store_cmm.data.len(),
        store_cmm.data.len() / 1024
    );
    let (best_cmm, _) = train_model("CMM", &ctm_cmm, &mut store_cmm, &races, val_start, val_start, test_start, &args, true);
    store_cmm.data = best_cmm;

    // 3. Full chronological evaluation across all 7 strategies
    let (ema_val, ema_test) = eval_ema_adaptive(&races, val_start, test_start);
    let (nm_val, nm_test, nm_us) = eval_model(&ctm_nm, &store_nm, &races, val_start, test_start, false);
    let (cmm_val, cmm_test, cmm_us) = eval_model(&ctm_cmm, &store_cmm, &races, val_start, test_start, true);
    let (cmm_noc_val, cmm_noc_test, _) = eval_model(&ctm_cmm, &store_cmm, &races, val_start, test_start, false);

    let oracle_val = eval_oracle(val_slice);
    let oracle_test = eval_oracle(test_slice);

    for (title, slice, oracle, ema, nm, cmm_noc, cmm) in [
        ("VAL (Dec 1-14)", val_slice, &oracle_val, &ema_val, &nm_val, &cmm_noc_val, &cmm_val),
        ("TEST HELD-OUT (Dec 15-28 Regime Shift)", test_slice, &oracle_test, &ema_test, &nm_test, &cmm_noc_test, &cmm_test),
    ] {
        println!("\n=== {title} ===");
        println!("  {:<20} | {:>10} | {:>9} | {:>5} | {:>7} | {:>5} | {:>6} | {:>10} | {:>6} | {:>7}", "Strategy", "Net FLR", "Cap500FLR", "Wins", "Reverts", "Skips", "Win%", "RevGas FLR", "AvgTip", "%Oracle");
        println!("  {}", "-".repeat(113));
        eval_static(slice, 0.03).print_row("Static-0.03", oracle.pnl);
        eval_static(slice, 0.25).print_row("Static-0.25", oracle.pnl);
        eval_static(slice, 0.55).print_row("Static-0.55", oracle.pnl);
        ema.print_row("EMA-Adaptive", oracle.pnl);
        nm.print_row("CTM-NoMemory", oracle.pnl);
        cmm_noc.print_row("CMM (no dream)", oracle.pnl);
        cmm.print_row("CMM-Bidder", oracle.pnl);
        oracle.print_row("Oracle-Upper-Bound", oracle.pnl);
    }

    println!("\nLatency (single-core CPU Eager): CTM-NoMemory={nm_us:.1} µs/bid | CMM-Bidder={cmm_us:.1} µs/bid");

    // 4. Export best CMM checkpoint
    let (pl, pr) = ctm_cmm.pairs();
    let ckpt = Checkpoint {
        version: 1,
        prefix: MODEL_PREFIX.into(),
        seed: MODEL_SEED,
        obs_dim: OBS_DIM,
        act_dim: ACT_DIM,
        tip_fracs: TIP_FRACS,
        core_cfg: core_cfg(),
        mem_cfg: mc,
        opts,
        pairs_l: pl.to_vec(),
        pairs_r: pr.to_vec(),
        named_tensors: store_cmm.to_named(),
    };
    if let Some(parent) = std::path::Path::new(&args.out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create model dir");
        }
    }
    let json = serde_json::to_string(&ckpt).expect("serialize checkpoint");
    let bytes = json.len();
    fs::write(&args.out_path, json).expect("write checkpoint");
    println!(
        "Exported checkpoint: {} ({} params, {:.1} KB JSON, ~{:.1} KB i8)",
        args.out_path,
        store_cmm.data.len(),
        bytes as f64 / 1024.0,
        store_cmm.data.len() as f64 / 1024.0
    );
}
