//! Mouth smoke test: frozen SmolLM3-3B + trivial expert encoder + gated
//! cross-attention bridge. Only the bridge and the encoder train.
//!
//! Task (synthetic, no chess engine in this workspace): a random "board" of
//! `--squares` (default 8: a1..h1; 64 = full board) squares, each holding one of 7 classes {empty, pawn, knight, bishop,
//! castle(=rook), queen, king}. The text asks "what is on square e4?"; the answer is
//! NOT in the text — only in the encoder states. Encoder = learned
//! piece-embedding + square-embedding per square → one state of `enc_dim` per square.
//! Answers are balanced over the 7 classes, so a text-only model is at
//! chance (1/7) at best. Baseline = the same model with all gates closed
//! (α = 0 ⇒ bit-identical to frozen SmolLM3).
//!
//! The encoder implements `ExpertMemory` (one token per square, role 0, tick 0) — the
//! bridge sees nothing else, so the brain / an Lc0 net can be swapped in.
//! Side-channel checks at the end: accuracy with α forced to 0, with the
//! memory masked, and with memory from a different board.
//!
//! usage: mouth_smoke [--steps N] [--batch B] [--lr X] [--place front|top] [--blocks K]

use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_mouth::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::optim::adamw::AdamW;
use modgrad_transformer::seq::{cross_entropy_rows, single_segment, Segment};

// " rook" is two SmolLM3 tokens; " castle" stands in for it.
const CLASSES: [&str; 7] = [" empty", " pawn", " knight", " bishop", " castle", " queen", " king"];

struct Ex { toks: Vec<u32>, board: Vec<u8>, ans: usize, prefix: Vec<f32> }

struct Encoder { e: usize, piece: Vec<f32>, square: Vec<f32>, op: AdamW, os: AdamW }
impl Encoder {
    fn new(e: usize, rng: &mut SimpleRng, lr: f32) -> Self {
        let piece = (0..7 * e).map(|_| rng.next_normal()).collect();
        let square = (0..64 * e).map(|_| rng.next_normal()).collect();
        Self { e, piece, square, op: AdamW::new(7 * e, lr).with_weight_decay(0.0), os: AdamW::new(64 * e, lr).with_weight_decay(0.0) }
    }
    fn view<'a>(&'a self, board: &'a [u8]) -> BoardView<'a> { BoardView { enc: self, board } }
    fn step(&mut self, boards: &[&[u8]], d: &[Vec<f32>], lr: f32, scale: f32) {
        let e = self.e;
        let mut gp = vec![0.0f32; 7 * e];
        let mut gs = vec![0.0f32; 64 * e];
        for (b, ds) in boards.iter().zip(d) {
            for q in 0..b.len() {
                let p = b[q] as usize;
                for i in 0..e {
                    let g = ds[q * e + i] * scale;
                    gp[p * e + i] += g;
                    gs[q * e + i] += g;
                }
            }
        }
        self.op.lr = lr; self.os.lr = lr;
        self.op.step(&mut self.piece, &gp);
        self.os.step(&mut self.square, &gs);
    }
}

/// The trivial expert: one memory token per square, vec = piece + square embedding.
struct BoardView<'a> { enc: &'a Encoder, board: &'a [u8] }
impl ExpertMemory for BoardView<'_> {
    fn memory_tokens(&self) -> Vec<MemToken> {
        let e = self.enc.e;
        (0..self.board.len()).map(|q| {
            let p = self.board[q] as usize;
            MemToken { role: 0, tick: 0, pos: q as u32,
                vec: (0..e).map(|i| self.enc.piece[p * e + i] + self.enc.square[q * e + i]).collect() }
        }).collect()
    }
}

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let steps: usize = arg("--steps", 150);
    let batch: usize = arg("--batch", 8);
    let lr: f32 = arg("--lr", 1e-3);
    let n_blocks: usize = arg("--blocks", 8);
    let place: String = arg("--place", "front".to_string());
    let n_train: usize = arg("--n-train", 320);
    let n_test: usize = arg("--n-test", 70);
    let enc_dim: usize = arg("--enc-dim", 256);
    let eval_every: usize = arg("--eval-every", 50);
    // Board size: 64 = full board; default 8 = rank 1 (a1..h1) keeps the
    // square-name ↔ memory-token alignment learnable in a few minutes.
    let n_sq: usize = arg("--squares", 8);

    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B not in HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let ans_tok: Vec<u32> = CLASSES.iter().map(|w| {
        let ids = tok.encode(w).unwrap();
        assert_eq!(ids.len(), 1, "answer word {w:?} is {} tokens", ids.len());
        ids[0]
    }).collect();
    let t0 = Instant::now();
    let lm: GptModel = load_hf_llama_family(&snap, 256, None).expect("load");
    eprintln!("SmolLM3 loaded in {:.1}s", t0.elapsed().as_secs_f32());
    let nl = lm.blocks.len();
    let vocab = lm.config.vocab_size.get();
    let d = lm.config.model_dim.get();

    let layers: Vec<usize> = match place.as_str() {
        "front" => every_other_front(n_blocks),
        "top" => (0..n_blocks).map(|i| nl - 2 * n_blocks + 2 * i).collect(),
        o => panic!("--place {o}"),
    };
    let cfg = GatedXAttnConfig { lm_dim: d, enc_dim, num_heads: 4, head_dim: 64, norm_eps: 1e-6 };
    let mut bridge = Bridge::new(cfg, layers.clone(), 1, 1, 1234, 0.0).unwrap();
    for b in &mut bridge.blocks { b.alpha_lr_mult = 10.0; }
    let mut rng = SimpleRng::new(42);
    let mut enc = Encoder::new(enc_dim, &mut rng, lr);
    let n_params = bridge.param_count();
    println!("bridge: {} blocks before decoder layers {:?}, each attends to all memory tokens; attn {}x{}={}, enc_dim {enc_dim} → {} params ({:.2}M); encoder tables {} params",
        layers.len(), layers, cfg.num_heads, cfg.head_dim, cfg.num_heads * cfg.head_dim, n_params, n_params as f64 / 1e6, 71 * enc_dim);

    // ── data ──
    let lo = bridge.first_layer();
    let mut make = |n: usize, rng: &mut SimpleRng| -> Vec<Ex> {
        (0..n).map(|i| {
            let mut board: Vec<u8> = (0..n_sq).map(|_| if rng.next_f32() < 0.5 { 0 } else { 1 + (rng.next_u64() % 6) as u8 }).collect();
            let sq = (rng.next_u64() % n_sq as u64) as usize;
            let ans = i % 7; // balanced answers
            board[sq] = ans as u8;
            let name = format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1);
            let text = format!("A chess position is given. Question: what is on square {name}? Answer:");
            let toks = tok.encode(&text).unwrap();
            // Frozen prefix below the lowest bridge block: computed once.
            let mut prefix = lm.embed_seq(&toks);
            lm.forward_blocks_seq(&mut prefix, &single_segment(toks.len()), 0..lo);
            Ex { toks, board, ans, prefix }
        }).collect()
    };
    let train = make(n_train, &mut rng);
    let test = make(n_test, &mut rng);
    println!("board: {n_sq} squares → {n_sq} memory tokens per question");
    println!("data: {n_train} train / {n_test} test questions, ~{} tokens each; prefix cached below layer {lo}", train[0].toks.len());

    let pack = |exs: &[&Ex]| -> (Vec<f32>, Vec<Segment>, Vec<usize>) {
        let mut h = Vec::new();
        let mut segs = Vec::new();
        let mut rows = Vec::new();
        let mut start = 0;
        for e in exs {
            h.extend_from_slice(&e.prefix);
            segs.push(Segment { start, len: e.toks.len() });
            start += e.toks.len();
            rows.push(start - 1);
        }
        (h, segs, rows)
    };

    // Ablation modes: 0 normal, 1 memory masked, 2 memory from another board.
    let evaluate_mode = |bridge: &Bridge, enc: &Encoder, set: &[Ex], mode: u8| -> (f32, f32, f32) {
        let (mut c_full, mut c7, mut nll) = (0usize, 0usize, 0.0f64);
        for chunk in set.chunks(16) {
            let exs: Vec<&Ex> = chunk.iter().collect();
            let (h, segs, rows) = pack(&exs);
            let mems: Vec<Vec<MemToken>> = exs.iter().enumerate().map(|(i, e)| {
                let b = if mode == 2 { &exs[(i + 1) % exs.len()].board } else { &e.board };
                enc.view(b).memory_tokens()
            }).collect();
            let mr: Vec<&[MemToken]> = mems.iter().map(|m| &m[..]).collect();
            let w = forward(&lm, bridge, h, lo, &segs, &mr, mode == 1, false).unwrap();
            let (lg, _) = lm.logits_rows(&w.h, &rows);
            for (i, e) in exs.iter().enumerate() {
                let r = &lg[i * vocab..(i + 1) * vocab];
                let am = r.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                if am as u32 == ans_tok[e.ans] { c_full += 1; }
                let a7 = (0..7).max_by(|&a, &b| r[ans_tok[a] as usize].partial_cmp(&r[ans_tok[b] as usize]).unwrap()).unwrap();
                if a7 == e.ans { c7 += 1; }
                let (l, _) = cross_entropy_rows(r, &[ans_tok[e.ans]], vocab);
                nll += l as f64;
            }
        }
        let n = set.len() as f32;
        (c_full as f32 / n, c7 as f32 / n, (nll / set.len() as f64) as f32)
    };
    let evaluate = |bridge: &Bridge, enc: &Encoder, set: &[Ex]| evaluate_mode(bridge, enc, set, 0);

    let t = Instant::now();
    let (bf, b7, bn) = evaluate(&bridge, &enc, &test);
    println!("baseline (α=0 ⇒ frozen text-only SmolLM3) test: acc {:.1}% | 7-way acc {:.1}% | answer NLL {bn:.3} | chance 14.3% ({:.1}s)",
        bf * 100.0, b7 * 100.0, t.elapsed().as_secs_f32());

    let mut order: Vec<usize> = (0..n_train).collect();
    let mut ptr = n_train;
    let (mut t_fwd, mut t_bwd, mut t_opt) = (0.0f32, 0.0f32, 0.0f32);
    for step in 1..=steps {
        if ptr + batch > n_train {
            for i in (1..n_train).rev() { let j = (rng.next_u64() % (i as u64 + 1)) as usize; order.swap(i, j); }
            ptr = 0;
        }
        let exs: Vec<&Ex> = order[ptr..ptr + batch].iter().map(|&i| &train[i]).collect();
        ptr += batch;
        let (h, segs, rows) = pack(&exs);
        let mems: Vec<Vec<MemToken>> = exs.iter().map(|e| enc.view(&e.board).memory_tokens()).collect();
        let mr: Vec<&[MemToken]> = mems.iter().map(|m| &m[..]).collect();
        let tg: Vec<u32> = exs.iter().map(|e| ans_tok[e.ans]).collect();

        let t1 = Instant::now();
        bridge.zero_grads().unwrap();
        let w = forward(&lm, &bridge, h, lo, &segs, &mr, false, true).unwrap();
        let (lg, _) = lm.logits_rows(&w.h, &rows);
        let (loss, dl) = cross_entropy_rows(&lg, &tg, vocab);
        t_fwd += t1.elapsed().as_secs_f32();
        let t2 = Instant::now();
        let mut dh = vec![0.0f32; w.h.len()];
        lm.backward_logits_rows(&w.h, &rows, &dl, &mut dh);
        let d_enc = backward(&lm, &mut bridge, &w, dh, &segs, &mr, false).unwrap();
        t_bwd += t2.elapsed().as_secs_f32();
        let t3 = Instant::now();
        // grads are already batch-mean (CE averaged over rows).
        bridge.adamw_step(lr, 1.0).unwrap();
        let boards: Vec<&[u8]> = exs.iter().map(|e| &e.board[..]).collect();
        enc.step(&boards, &d_enc, lr, 1.0);
        t_opt += t3.elapsed().as_secs_f32();
        let alphas: Vec<String> = bridge.blocks.iter().map(|b| format!("{:.3}", b.alpha)).collect();
        println!("step {step:>4} | loss {loss:.4} | α [{}] | fwd {:.2}s bwd {:.2}s opt {:.2}s per step (avg)",
            alphas.join(" "), t_fwd / step as f32, t_bwd / step as f32, t_opt / step as f32);
        if step % eval_every == 0 || step == steps {
            let (f, a7, n) = evaluate(&bridge, &enc, &test);
            let (tf, _, _) = evaluate(&bridge, &enc, &train[..(n_test / 2).min(n_train)]);
            println!("EVAL step {step}: test acc {:.1}% | 7-way {:.1}% | answer NLL {n:.3} | train-subset acc {:.1}%",
                f * 100.0, a7 * 100.0, tf * 100.0);
        }
    }

    // ── side-channel / ablation checks on the trained bridge ──
    let (f, a7, n) = evaluate_mode(&bridge, &enc, &test, 1);
    println!("ABLATION memory masked (vecs zeroed): test acc {:.1}% | 7-way {:.1}% | NLL {n:.3}", f * 100.0, a7 * 100.0);
    let (f, a7, n) = evaluate_mode(&bridge, &enc, &test, 2);
    println!("ABLATION memory from a different board: test acc {:.1}% | 7-way {:.1}% | NLL {n:.3}", f * 100.0, a7 * 100.0);
    let saved: Vec<f32> = bridge.blocks.iter().map(|b| b.alpha).collect();
    bridge.set_alpha(0.0);
    let (f, a7, n) = evaluate(&bridge, &enc, &test);
    println!("ABLATION α forced to 0: test acc {:.1}% | 7-way {:.1}% | NLL {n:.3} (baseline was {:.1}% / {:.1}%)", f * 100.0, a7 * 100.0, bf * 100.0, b7 * 100.0);
    for (b, a) in bridge.blocks.iter_mut().zip(saved) { b.alpha = a; }
}
