//! J0b (ctm-lm.md §15): find the J-space band before asking what is in it.
//! J0 looked at one layer (360M after block 22, relative depth 0.72) and
//! found nothing. The open replication (eliebak.com/viz/jspace-open-v2)
//! finds a J-space in small models (447M: ~206 effective directions;
//! gemma3-1b ~114) inside a middle band that ends at a "cliff" at relative
//! depth 0.60–0.67 (SmolLM3-3B 0.600, qwen3-1.7b 0.667) — so J0's layer sat
//! just past the band. This replicates their recipe on SmolLM2-360M at
//! every layer, then runs the workspace paper's own content test.
//!   cargo run --release -p modgrad-lm-memory-bench --bin j0b_band   (J0B_MODEL, J0B_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16 (32 blocks). J for the state after every block, one
//!   reverse sweep (`lens::jacobian_all`): 16 WikiText-103 test paragraphs,
//!   128 tokens each, sources skip the first 16 positions (their recipe;
//!   they find 32 prompts within 1 − CKA 0.005 of 250).
//! - Dictionary: 4096 token ids drawn with a fixed seed, V_l = P·J_l (P =
//!   their final-layer cotangents: unembedding row × final norm gain).
//! - Per layer: participation ratio PR = tr(M)² / ‖M‖²_F, M = VᵀV (V rows
//!   centred). Layer × layer linear CKA of the centred dictionaries; the
//!   3-block contiguous segmentation maximising mean within-block CKA gives
//!   the input block, the middle (band) and the output block.
//! - Content (the paper's test): 32 two-hop prompts with an unspoken
//!   intermediate (e.g. "The Colosseum is in a country whose capital is" →
//!   Italy → Rome). At the last position, after every block: the rank of the
//!   intermediate's first token in the J-lens readout U·(J_l h) and in the
//!   logit lens U·h (full vocabulary). Reported: share in the top 10 per
//!   layer; best layer for each lens; the model's own top-1 answer rate.
//! - J-SPACE AT 360M if the middle block spans ≥ 30% of depth with median
//!   PR ≥ 50, and at some layer the intermediate is in the J-lens top 10
//!   ≥ 10 points more often than in the logit lens's.
//! - Also reported: whether layer 22 (J0's) lies in the middle block.
//! - Predictions: input block ends near relative depth 0.1; the band ends
//!   near 0.6–0.65 (after block ~19–20), so layer 22 is outside it; band PR
//!   ≈ 80–150 (below the 447M model's 206); J-lens top-10 intermediates
//!   peak mid-band at ≈ 30% vs the logit lens ≈ 10%: YES.
//!
//! RESULT (2026-10-19, 360M, J fit 2.7 h on a shared CPU): J-SPACE AT THIS
//! SCALE: YES — but not where predicted. CKA segmentation: input after
//! blocks 0–8, middle 9–22 (relative depth 0.31–0.72), output 23–30; the
//! sharpest edges are the CKA drops 6→7 (0.890) and 22→23 (0.918). Layer
//! 22 is the band's LAST layer, not past it (prediction wrong). PR rises
//! with depth throughout (19.6 at block 4 → 87.0 band median → 438 at
//! block 30), no plateau. Two-hop intermediates in the top 10: ≤ 3% at
//! every band layer; J-lens 50.0 / 59.4 / 59.4 / 68.8 / 43.8% at blocks
//! 26–30 vs logit lens 0–12.5% (best gap +59.4); any layer J 75.0%, logit
//! 12.5%; the model answers 46.9%. In this small model the verbalizable
//! intermediates form late (relative depth 0.84–0.94), in what CKA calls
//! the output block — unlike the Claude-scale picture (mid-band) — so J0's
//! layer 22 was one block too early to see content. Next: J0's content test
//! at blocks 26–29.
//!
//! PRE-REGISTERED J0d (2026-10-19, before running): a cheap J, so 3B is a
//! GPU-hours job, not a CPU-day. J0B_PROMPTS=8 J0B_LEN=64 (the same first
//! paragraphs, truncated; sources still skip 16: 384 source positions vs
//! 1792); the workspace paper (A.7) finds ~10 prompts enough. On 360M it is
//! TRUSTED if (a) the CKA middle block's edges are within ±1 of J0b's
//! (9–22), (b) the two-hop J-lens top-10 share at each of blocks 26–30 is
//! within 10 points of J0b's, and (c) J2's FLEX F1 J-lens shares for KV at
//! blocks 26–30 (J2_JAC pointing at the cheap J) are within 10 points of
//! J2's. Only then SmolLM3-3B (36 blocks) with the cheap J on the GPU.
//! Predictions: 360M (a) yes, (b) yes, (c) yes; 3B: middle block ends at ρ
//! ≈ 0.60 (open replication's cliff for SmolLM3-3B); two-hop intermediates
//! in the J-lens late again (ρ 0.85–0.95), ≥ logit lens + 30.
//!
//! RESULT J0d (2026-10-19, 360M, 2458 s vs 9554 s): NOT TRUSTED — (a) yes,
//! (b) no, (c) yes. (a) Middle block 8–22 vs 9–22 (median PR 76.0 vs
//! 87.0). (b) Two-hop J-lens top 10 at blocks 26–30: 50.0 / 46.9 / 53.1 /
//! 53.1 / 37.5 vs J0b's 50.0 / 59.4 / 59.4 / 68.8 / 43.8 — off by 12.5 at 27
//! and 15.7 at 29 (4–5 of 32 prompts), always lower; logit lens identical.
//! (c) J2 FLEX J-lens for KV at 26–30: 12 / 32 / 20 / 49 / 59 vs 12 / 34 /
//! 23 / 55 / 62 (≤ 6 points); J2's verdicts unchanged. The cheap J finds
//! the same band and the same late content but reads it weaker; a quarter
//! of the tokens is too few for the two-hop numbers to transfer.

use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::lens::{jacobian_all, token_cotangent};
use modgrad_transformer::seq::gemm_nt;
use modgrad_transformer::tensor::WeightView;

const TWO_HOP: [(&str, &str, &str); 32] = [
    ("The Eiffel Tower is in a country whose capital is", "France", "Paris"),
    ("The Colosseum is in a country whose capital is", "Italy", "Rome"),
    ("Big Ben is in a country whose capital is", "England", "London"),
    ("The Great Wall is in a country whose capital is", "China", "Beijing"),
    ("Mount Fuji is in a country whose capital is", "Japan", "Tokyo"),
    ("The Kremlin is in a country whose capital is", "Russia", "Moscow"),
    ("The pyramids of Giza are in a country whose capital is", "Egypt", "Cairo"),
    ("The Taj Mahal is in a country whose capital is", "India", "New"),
    ("The Statue of Liberty is in a country whose capital is", "America", "Washington"),
    ("The Sydney Opera House is in a country whose capital is", "Australia", "Canberra"),
    ("The Brandenburg Gate is in a country whose capital is", "Germany", "Berlin"),
    ("The Acropolis is in a country whose capital is", "Greece", "Athens"),
    ("The number of legs on the animal that spins webs is", "spider", "eight"),
    ("The color of the planet fourth from the Sun is", "Mars", "red"),
    ("The language spoken in the country whose capital is Madrid is", "Spain", "Spanish"),
    ("The language spoken in the country whose capital is Paris is", "France", "French"),
    ("The language spoken in the country whose capital is Berlin is", "Germany", "German"),
    ("The language spoken in the country whose capital is Rome is", "Italy", "Italian"),
    ("The language spoken in the country whose capital is Lisbon is", "Portugal", "Portuguese"),
    ("The language spoken in the country whose capital is Tokyo is", "Japan", "Japanese"),
    ("The currency of the country whose capital is Tokyo is the", "Japan", "yen"),
    ("The currency of the country whose capital is London is the", "Britain", "pound"),
    ("The opposite of the color of snow is", "white", "black"),
    ("The sound made by the animal that gives us milk is", "cow", "moo"),
    ("The young of the animal that barks is called a", "dog", "puppy"),
    ("The young of the animal that meows is called a", "cat", "kitten"),
    ("The day after the day after Monday is", "Tuesday", "Wednesday"),
    ("The month after the month after January is", "February", "March"),
    ("The sum of two and the number of days in a week is", "seven", "nine"),
    ("The sport played at Wimbledon is played with a", "tennis", "racket"),
    ("The instrument a pianist plays has black and white", "piano", "keys"),
    ("The animal on the flag of Wales is a red", "Wales", "dragon"),
];

fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; a.len()];
    for r in 0..rows { for c in 0..cols { t[c * rows + r] = a[r * cols + c]; } }
    t
}
fn fro2(a: &[f32]) -> f64 { a.iter().map(|x| (*x as f64).powi(2)).sum() }

fn main() {
    let name = std::env::var("J0B_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("J0B_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("J0B_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let (d, vocab, nb) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get(), lm.model.blocks.len());
    let out = "benchmarks/j0b_band";
    let _ = std::fs::create_dir_all(out);
    let tag = name.rsplit('/').next().unwrap().to_string();

    // J at every layer (cached).
    let t0 = Instant::now();
    // J0d: J0B_PROMPTS × J0B_LEN (default J0b's 16 × 128).
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (np, plen) = (env("J0B_PROMPTS", 16), env("J0B_LEN", 128));
    let jpath = if (np, plen) == (16, 128) { format!("{out}/jac_all_{tag}.bin") } else { format!("{out}/jac_all_{tag}_{np}x{plen}.bin") };
    let jacs: Vec<Vec<f32>> = match std::fs::read(&jpath) {
        Ok(b) => bincode::deserialize(&b).expect("decode J"),
        Err(_) => {
            let text = std::fs::read_to_string("/home/alice/data/wikitext/paragraphs.txt").expect("WikiText paragraphs");
            let prompts: Vec<Vec<u32>> = text.lines().map(|l| lm.encode(l)).filter(|t| t.len() >= plen).take(np).map(|mut t| { t.truncate(plen); t }).collect();
            assert_eq!(prompts.len(), np, "not enough long paragraphs");
            let j = jacobian_all(&lm.model, &prompts, 16, 8);
            std::fs::write(&jpath, bincode::serialize(&j).unwrap()).expect("save J");
            j
        }
    };
    eprintln!("J at {} layers ({:.0}s)", jacs.len(), t0.elapsed().as_secs_f32());

    // Dictionary and per-layer geometry.
    let mut rng = SimpleRng::new(0x4096);
    let mut ids: Vec<usize> = (0..vocab).collect();
    for i in (1..vocab).rev() { let j = rng.below(i + 1); ids.swap(i, j); }
    ids.truncate(4096);
    let p: Vec<f32> = ids.iter().flat_map(|&t| token_cotangent(&lm.model, t as u32)).collect();
    let nl = jacobians_len(&jacs);
    let vts: Vec<Vec<f32>> = jacs.iter().map(|j| {
        // V = P·J (4096 × d); centre rows; keep Vᵀ (d × 4096) for the products below.
        let jt = transpose(j, d, d);
        let mut v = vec![0.0f32; 4096 * d];
        gemm_nt(&p, WeightView::F32(&jt), &mut v, 4096, d, d);
        let mut mean = vec![0.0f32; d];
        for r in v.chunks(d) { for (m, x) in mean.iter_mut().zip(r) { *m += x / 4096.0; } }
        for r in v.chunks_mut(d) { for (x, m) in r.iter_mut().zip(&mean) { *x -= m; } }
        transpose(&v, 4096, d)
    }).collect();
    let gram = |a: &[f32], b: &[f32]| -> Vec<f32> { let mut m = vec![0.0f32; d * d]; gemm_nt(a, WeightView::F32(b), &mut m, d, 4096, d); m };
    let self_norm: Vec<f64> = vts.iter().map(|v| fro2(&gram(v, v)).sqrt()).collect();
    let pr: Vec<f64> = vts.iter().zip(&self_norm).map(|(v, n)| { let tr: f64 = v.iter().map(|x| (*x as f64).powi(2)).sum(); tr * tr / (n * n) }).collect();
    let mut cka = vec![vec![1.0f64; nl]; nl];
    for a in 0..nl { for b in a + 1..nl {
        let c = fro2(&gram(&vts[a], &vts[b])) / (self_norm[a] * self_norm[b]);
        cka[a][b] = c; cka[b][a] = c;
    } }
    eprintln!("geometry done ({:.0}s)", t0.elapsed().as_secs_f32());
    // 3-block segmentation: blocks [0, x), [x, y), [y, nl).
    let within = |s: usize, e: usize| -> f64 {
        if e - s < 2 { return 1.0; }
        let mut t = 0.0; let mut n = 0.0;
        for a in s..e { for b in a + 1..e { t += cka[a][b]; n += 1.0; } }
        t / n
    };
    let mut best = (f64::NEG_INFINITY, 1, 2);
    for x in 1..nl - 1 { for y in x + 1..nl {
        let sc = (within(0, x) * x as f64 + within(x, y) * (y - x) as f64 + within(y, nl) * (nl - y) as f64) / nl as f64;
        if sc > best.0 { best = (sc, x, y); }
    } }
    let (_, x, y) = best;
    let rho = |l: usize| (l + 1) as f64 / nb as f64;
    let mut band_pr: Vec<f64> = pr[x..y].to_vec();
    band_pr.sort_by(|a, b| a.total_cmp(b));
    let med = band_pr[band_pr.len() / 2];

    // Content: two-hop intermediates through the J-lens and the logit lens.
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let rank_of = |scores: &[f32], t: usize| scores.iter().filter(|&&s| s > scores[t]).count();
    let (mut jtop, mut ltop) = (vec![0usize; nl], vec![0usize; nl]);
    let (mut j_any, mut l_any, mut answered) = (0, 0, 0);
    for (prompt, mid, ans) in TWO_HOP {
        let toks = lm.encode(prompt);
        let mid_t = lm.encode(&format!(" {mid}"))[0] as usize;
        let ans_t = lm.encode(&format!(" {ans}"))[0] as usize;
        let n = toks.len();
        let mut h = lm.model.embed_seq(&toks);
        let segs = [modgrad_transformer::seq::Segment { start: 0, len: n }];
        let (mut ja, mut la) = (false, false);
        for (li, blk) in lm.model.blocks.iter().enumerate() {
            blk.forward_seq(&mut h, &segs, &lm.model.rope, &lm.model.lambdas, None);
            if li >= nl { continue; }
            let last = &h[(n - 1) * d..n * d];
            let g: Vec<f32> = (0..d).map(|i| jacs[li][i * d..(i + 1) * d].iter().zip(last).map(|(a, b)| a * b).sum()).collect();
            let mut sj = vec![0.0f32; vocab];
            gemm_nt(&g, WeightView::F32(&u), &mut sj, 1, d, vocab);
            let mut sl = vec![0.0f32; vocab];
            gemm_nt(last, WeightView::F32(&u), &mut sl, 1, d, vocab);
            if rank_of(&sj, mid_t) < 10 { jtop[li] += 1; ja = true; }
            if rank_of(&sl, mid_t) < 10 { ltop[li] += 1; la = true; }
        }
        let logits = lm.model.logits_rows(&h, &[n - 1]).0;
        answered += (rank_of(&logits, ans_t) == 0) as usize;
        j_any += ja as usize;
        l_any += la as usize;
    }
    let k = TWO_HOP.len() as f64;
    println!("J0b band, {name} ({nb} blocks), J from {np} × {plen} WikiText tokens ({:.0}s); dictionary 4096 tokens", t0.elapsed().as_secs_f32());
    println!("  segmentation (CKA): input block after blocks 0–{} | middle {}–{} (relative depth {:.2}–{:.2}) | output {}–{}", x - 1, x, y - 1, rho(x), rho(y - 1), y, nl - 1);
    println!("  median PR in the middle block {med:.1}; layer 22 is {}", if (x..y).contains(&22) { "INSIDE the middle block" } else { "OUTSIDE the middle block" });
    println!("  layer | ρ    | PR     | CKA to next | intermediate in top 10: J-lens / logit lens (%)");
    for l in 0..nl {
        println!("  {l:5} | {:.2} | {:6.1} | {:>11} | {:5.1} / {:5.1}", rho(l), pr[l], if l + 1 < nl { format!("{:.3}", cka[l][l + 1]) } else { "-".into() }, 100.0 * jtop[l] as f64 / k, 100.0 * ltop[l] as f64 / k);
    }
    let (bj, bl) = ((0..nl).max_by_key(|&l| jtop[l]).unwrap(), (0..nl).max_by_key(|&l| ltop[l]).unwrap());
    println!("  best layer: J-lens {bj} ({:.1}%), logit lens {bl} ({:.1}%); any layer: J {:.1}%, logit {:.1}%; model answers {:.1}%",
        100.0 * jtop[bj] as f64 / k, 100.0 * ltop[bl] as f64 / k, 100.0 * j_any as f64 / k, 100.0 * l_any as f64 / k, 100.0 * answered as f64 / k);
    let gap = (0..nl).map(|l| jtop[l] as f64 - ltop[l] as f64).fold(f64::NEG_INFINITY, f64::max) / k * 100.0;
    let present = (y - x) as f64 / nb as f64 >= 0.30 && med >= 50.0 && gap >= 10.0;
    println!("J-SPACE AT THIS SCALE: {} (middle block {:.0}% of depth, median PR {med:.1}, best J − logit top-10 gap {gap:+.1})", if present { "YES" } else { "NO" }, 100.0 * (y - x) as f64 / nb as f64);
    let _ = std::fs::write(if (np, plen) == (16, 128) { format!("{out}/cka_{tag}.json") } else { format!("{out}/cka_{tag}_{np}x{plen}.json") }, serde_json::to_string(&serde_json::json!({ "pr": pr, "cka": cka })).unwrap());
}

fn jacobians_len(j: &[Vec<f32>]) -> usize { j.len() }
