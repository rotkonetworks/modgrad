//! J0 (ctm-lm.md §15): is there a J-space at our scale? The workspace paper
//! (Gurnee, Sofroniew, Lindsey et al. 2026) finds, in Claude-scale models,
//! a small sparse set of verbalizable directions (the J-lens vectors) that
//! carries what the model can report and reason with: ~25 active at a time,
//! < 10% of the variance, readouts sharply peaked. Before storing memories
//! in that format (J1), check it exists in SmolLM2-360M at the moment layer.
//!   cargo run --release -p modgrad-lm-memory-bench --bin j0_jspace
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16, layer 22 (69% depth: inside the paper's workspace
//!   band, 38–92%). Full J by reverse mode (`lens::jacobian`) over 10
//!   prompts × 128 tokens sampled from the model itself (temperature 1,
//!   top-p 0.95; text from its own pretraining-like distribution; the paper
//!   finds 10 prompts enough). J-lens vectors for the whole vocabulary.
//!   (Fix after the first launch, before any result: a sample that ends
//!   before 128 tokens is redrawn with the next seed.)
//! - Rows: content rows (header rows excluded) of moments from E8 dev
//!   worlds 0–7; centring mean from training timelines 0–19.
//! - (1) Peakedness: mean excess kurtosis of the readout over the
//!   vocabulary, J-lens vs logit lens vs a random dictionary.
//! - (2) Capacity: fraction of (centred) variance explained by k = 25
//!   non-negative atoms (`lens::sparse_nonneg`), J-lens vs logit lens vs
//!   random Gaussian dictionary of the same size; 400 rows.
//! - (3) Content in the workspace: for each E9 question's answer turn, the
//!   rank of the gold value's first token in the readout of the turn's last
//!   two rows (after the value is said; best of the two), J-lens vs logit
//!   lens; reported as median rank and % in the top 25.
//! - J-SPACE PRESENT if J's FVE exceeds random's by ≥ 2 points and the
//!   value is in J's top 25 at least 10 points more often than in the logit
//!   lens's.
//! - Prediction: kurtosis J > logit > random; FVE excess ≈ 3 points (the
//!   paper: never above 10); value top-25 J ≈ 40% vs logit ≈ 25%: PRESENT,
//!   weakly.
//!
//! RESULT (2026-10-18): J-SPACE PRESENT: NO. J fitted in 31 min (10 × 128
//! self-sampled tokens). Readout excess kurtosis J 0.7, logit 0.5, random
//! 0.0 (peaked a little, far from the paper's sharp readouts). FVE at k =
//! 25: J 4.8% (decomposition stops at 18.9 atoms on average: no positively
//! correlated atom left), logit lens 15.3%, random 30.3% — the J-lens
//! vectors crowd into a narrow subspace. The answer value after it is said:
//! median rank 14199 (J) / 20569 (logit) of 49152, top-25 0% for both. At
//! SmolLM2-360M layer 22 there is no usable J-space; J1 (J-space memory) is
//! not run at this scale (the paper's evidence is at Claude scale; a 3B
//! check is the next place to look).

use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::moment_read::{header, world, World};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline};
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_transformer::lens::{jacobian, lens_vectors, reconstruct, sparse_nonneg, token_cotangent, LensCorpus};

const L: usize = 22;
const K: usize = 25;
const STARTS: [&str; 10] = ["The", "In", "I", "It", "A", "When", "After", "This", "We", "She"];

fn kurtosis(x: &[f32]) -> f32 {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let v2 = x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n;
    let v4 = x.iter().map(|&v| (v as f64 - m).powi(4)).sum::<f64>() / n;
    (v4 / (v2 * v2) - 3.0) as f32
}

fn readout(dict: &[f32], d: usize, h: &[f32]) -> Vec<f32> {
    dict.chunks(d).map(|v| v.iter().zip(h).map(|(a, b)| a * b).sum()).collect()
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let (d, vocab) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get());
    let out = "benchmarks/j0_jspace";
    let _ = std::fs::create_dir_all(out);

    // Corpus sampled from the model, then J.
    let t0 = Instant::now();
    let jpath = format!("{out}/jac_l{L}.bin");
    let jac: Vec<f32> = match std::fs::read(&jpath) {
        Ok(b) => bincode::deserialize(&b).expect("decode J"),
        Err(_) => {
            let prompts: Vec<Vec<u32>> = STARTS.iter().enumerate().map(|(i, s)| {
                // A sample that ends early (end of text) is redrawn with the next seed.
                for r in 0..50u64 {
                    let text = lm.generate_sampled(&lm.encode(s), &LmInputs::default(), 160, &[], 1.0, 0.95, 0xA0 + i as u64 + 1000 * r);
                    let mut t = lm.encode(&format!("{s}{text}"));
                    if t.len() >= 128 { t.truncate(128); return t; }
                }
                panic!("no 128-token sample from {s:?} in 50 draws")
            }).collect();
            eprintln!("corpus sampled ({:.0}s); first: {:?}", t0.elapsed().as_secs_f32(), lm.tok.decode(&prompts[0]).unwrap_or_default().chars().take(160).collect::<String>());
            let corpus = LensCorpus::new(&lm.model, L, &prompts);
            let j = jacobian(&lm.model, &corpus, 8);
            std::fs::write(&jpath, bincode::serialize(&j).unwrap()).expect("save J");
            j
        }
    };
    eprintln!("J ready ({:.0}s)", t0.elapsed().as_secs_f32());
    let jl = lens_vectors(&lm.model, &jac);
    let ll: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let mut s = 0x10_0000u64;
    let mut gauss = || {
        let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64 / (1u64 << 53) as f64).max(1e-12) };
        ((-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
    };
    let rnd: Vec<f32> = (0..vocab * d).map(|_| gauss()).collect();

    // Rows.
    let content = |w: &World| -> Vec<Vec<f32>> {
        w.moments.iter().enumerate().flat_map(|(i, m)| {
            let t = &w.t.turns[i];
            let hn = lm.encode(&format!("{}\n", header(t.day, t.place))).len();
            m.rows.chunks(d).skip(hn).map(|r| r.to_vec()).collect::<Vec<_>>()
        }).collect()
    };
    let train: Vec<World> = (0..20).map(|w| world(&lm, L, training_timeline(w))).collect();
    let dev: Vec<World> = (0..8).map(|w| world(&lm, L, timeline(w))).collect();
    let all: Vec<Vec<f32>> = train.iter().flat_map(content).collect();
    let mut centre = vec![0f32; d];
    for r in &all { for (c, x) in centre.iter_mut().zip(r) { *c += x / all.len() as f32; } }
    let rows: Vec<Vec<f32>> = dev.iter().flat_map(content).collect();
    let step = (rows.len() / 400).max(1);
    let sample: Vec<Vec<f32>> = rows.iter().step_by(step).take(400).map(|r| r.iter().zip(&centre).map(|(a, b)| a - b).collect()).collect();
    println!("J0 J-space, {name} layer {L}: J from 10 × 128 self-sampled tokens ({:.0}s); {} content rows, {} sampled", t0.elapsed().as_secs_f32(), rows.len(), sample.len());

    let dicts: [(&str, &[f32]); 3] = [("J-lens", &jl), ("logit lens", &ll), ("random", &rnd)];
    // (1) kurtosis, (2) FVE.
    let flat: Vec<f32> = sample.concat();
    let mut fve = [0f32; 3];
    for (di, (nm, dict)) in dicts.iter().enumerate() {
        let k: f32 = sample.iter().take(100).map(|h| kurtosis(&readout(dict, d, h))).sum::<f32>() / 100.0;
        let t1 = Instant::now();
        let codes = sparse_nonneg(dict, vocab, d, &flat, sample.len(), K);
        let (mut num, mut den) = (0f64, 0f64);
        for (h, c) in sample.iter().zip(&codes) {
            let r = reconstruct(dict, d, c);
            num += h.iter().zip(&r).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
            den += h.iter().map(|a| (*a as f64).powi(2)).sum::<f64>();
        }
        fve[di] = 100.0 * (1.0 - num / den) as f32;
        let mean_k = codes.iter().map(|c| c.len()).sum::<usize>() as f32 / codes.len() as f32;
        println!("  {nm:10}: readout excess kurtosis {k:7.1} | FVE at k = {K}: {:5.1}% (mean atoms {mean_k:.1}, {:.0}s)", fve[di], t1.elapsed().as_secs_f32());
    }

    // (3) Value in the workspace after it is said.
    let (mut ranks_j, mut ranks_l) = (Vec::new(), Vec::new());
    for w in &dev {
        for q in &w.t.questions {
            let Some(&ti) = q.resolved.last() else { continue };
            let gold = lm.encode(&format!(" {}", q.candidates[0]))[0] as usize;
            let m = &w.moments[ti];
            let n = m.rows.len() / d;
            let best = |dict: &[f32]| -> usize {
                (n.saturating_sub(2)..n).map(|r| {
                    let h: Vec<f32> = m.rows[r * d..(r + 1) * d].iter().zip(&centre).map(|(a, b)| a - b).collect();
                    let sc = readout(dict, d, &h);
                    sc.iter().filter(|&&x| x > sc[gold]).count()
                }).min().unwrap()
            };
            ranks_j.push(best(&jl));
            ranks_l.push(best(&ll));
        }
    }
    let summary = |r: &mut Vec<usize>| { r.sort_unstable(); (r[r.len() / 2], 100.0 * r.iter().filter(|&&x| x < 25).count() as f32 / r.len() as f32) };
    let ((mj, tj), (ml, tl)) = (summary(&mut ranks_j), summary(&mut ranks_l));
    println!("  value after it is said ({} answer turns): J-lens median rank {mj}, top-25 {tj:.1}% | logit lens median {ml}, top-25 {tl:.1}%", ranks_j.len());
    let present = fve[0] - fve[2] >= 2.0 && tj - tl >= 10.0;
    println!("J-SPACE PRESENT: {} (FVE J − random {:+.1}, value top-25 J − logit {:+.1})", if present { "YES" } else { "NO" }, fve[0] - fve[2], tj - tl);
}
