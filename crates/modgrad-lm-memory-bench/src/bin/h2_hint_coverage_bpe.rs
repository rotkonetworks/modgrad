//! H2: n-gram hint coverage and precision on BPE tokens, the article's way
//! (orders 6, 10, 20; a compact frozen table), after H1 found long byte
//! matches nearly absent at 48 MB.
//!   cargo run --release -p modgrad-lm-memory-bench --bin h2_hint_coverage_bpe -- <train.txt> <val.txt>
//!
//! Text is tokenised with SmolLM2's tokenizer (vocab 49152) in parallel
//! ~1 MB chunks cut at blank lines; the token arrays are cached as u16 next
//! to the text (`<file>.smollm2.u16`). The table ([`CompactHints`]) is built
//! from the first S tokens of train for S in H2_SIZES (M tokens; 0 = all),
//! then the first H2_VAL M tokens of val are looked up (hint for the next
//! token). Reported as H1: per order alone and longest-match, coverage and
//! precision, plus precision per count bucket for the longest match.
//!
//! PRE-REGISTERED (2026-10-29, before running; train ~190M tokens, ~200×
//! less than the article's 37B, where 20-grams cover 10.7% of validation at
//! 97.7% and 6-grams 35.5% at 54.1%):
//! - HINTS INFORMATIVE (BPE) if at the full size some order covers ≥ 5% of
//!   val at ≥ 80% precision.
//! - HINTS GROW if longest-match coverage × precision rises with every size.
//! - Predictions at full size: 6-gram 20% / 50%, 10-gram 5% / 70%, 20-gram
//!   1.5% / 90%, longest 20% / 55%; INFORMATIVE NO (near, the 10-gram),
//!   GROW YES. (A small LM gets ~35–40% of next BPE tokens right, so a hint
//!   at ≥ 50% carries information H1's byte hints did not.)
//!
//! RESULT (2026-10-29; benchmarks/h2_hint_coverage_bpe/result.txt; train
//! 166.4M tokens, table 6.44 GB): HINTS INFORMATIVE (BPE) NO, HINTS GROW
//! YES. Full size, coverage / precision: 20-gram 0.5% / 95.8%; 10-gram
//! 1.5% / 72.3%; 6-gram 9.0% / 40.3%; longest 9.0% / 40.5%. Longest-match
//! coverage × precision 1.2 → 2.1 → 3.7 over 12 → 48 → 166M tokens: 6-gram
//! coverage ×1.6–1.7 per ~4× data, so the article's 35.5% needs ~4 more
//! doublings-of-four (~10B tokens, a ~400 GB table at 8 bytes per n-gram;
//! this host has 93 GB). Precision matches the article's shape (long
//! hints near-certain, 6-grams ~40–54%) but coverage is 20× under it. My
//! predictions: coverage 2–3× high at every order, precision close.

use modgrad_io::hf_llama::hf_cache_snapshot;
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_memory::ngram_hints::{CompactHints, HintConfig};
use rayon::prelude::*;

fn tokens(path: &str, tok: &HfTokenizer) -> Vec<u32> {
    let cache = format!("{path}.smollm2.u16");
    if let Ok(b) = std::fs::read(&cache) {
        return b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect();
    }
    let text = std::fs::read_to_string(path).unwrap();
    let mut cuts = vec![0usize];
    while *cuts.last().unwrap() < text.len() {
        let s = *cuts.last().unwrap();
        let mut e = (s + (1 << 20)).min(text.len());
        while e < text.len() && !text.is_char_boundary(e) { e += 1; }
        let e = text[e..].find("\n\n").map_or(text.len(), |i| e + i + 2);
        cuts.push(e);
    }
    let t0 = std::time::Instant::now();
    let ids: Vec<Vec<u32>> = cuts.par_windows(2).map(|w| tok.encode(&text[w[0]..w[1]]).unwrap()).collect();
    let ids: Vec<u32> = ids.concat();
    eprintln!("tokenised {path}: {} tokens in {:.0}s", ids.len(), t0.elapsed().as_secs_f32());
    assert!(ids.iter().all(|&t| t < 1 << 16));
    std::fs::write(&cache, ids.iter().flat_map(|&t| (t as u16).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    ids
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 2, "usage: <train.txt> <val.txt>");
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("SmolLM2 snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let train = tokens(&a[0], &tok);
    let val = tokens(&a[1], &tok);
    let val = &val[..(env("H2_VAL", "1").parse::<usize>().unwrap() * 1_000_000).min(val.len())];
    let orders: Vec<usize> = env("H2_ORDERS", "6,10,20").split(',').map(|x| x.trim().parse().unwrap()).collect();
    let sizes: Vec<usize> = env("H2_SIZES", "12,48,0").split(',').map(|x| x.trim().parse::<usize>().unwrap() * 1_000_000)
        .map(|s| if s == 0 || s > train.len() { train.len() } else { s }).collect();
    println!("H2 hint coverage (BPE, SmolLM2 tokenizer); orders {orders:?}; train {} tokens; val {} tokens", train.len(), val.len());
    for &s in &sizes {
        let t0 = std::time::Instant::now();
        let cfg = HintConfig::new(orders.clone());
        let c = CompactHints::build(cfg.clone(), &train[..s]);
        let no = c.orders().len();
        let nc = cfg.n_count();
        let res: Vec<(Vec<(bool, bool)>, Option<(usize, bool)>)> = (0..val.len() - 1).into_par_iter().map(|t| {
            let ctx = &val[t.saturating_sub(c.orders()[0])..=t];
            let next = val[t + 1];
            let per = (0..no).map(|oi| c.lookup_at(ctx, oi).map_or((false, false), |h| (true, h.token == next))).collect();
            let l = c.lookup(ctx).map(|h| ((h.bucket / cfg.n_purity()) % nc, h.token == next));
            (per, l)
        }).collect();
        let n = res.len();
        let pc = |x: usize, d: usize| 100.0 * x as f64 / d.max(1) as f64;
        println!("== train {:.1}M tokens (built + scored in {:.0}s; table {:.2} GB)", s as f64 / 1e6, t0.elapsed().as_secs_f32(), c.bytes() as f64 / 1e9);
        for oi in 0..no {
            let cov = res.iter().filter(|r| r.0[oi].0).count();
            let hit = res.iter().filter(|r| r.0[oi].1).count();
            println!("  order {:3}: coverage {:5.1}%  precision {:5.1}%", c.orders()[oi], pc(cov, n), pc(hit, cov));
        }
        let lcov = res.iter().filter(|r| r.1.is_some()).count();
        let lhit = res.iter().filter(|r| r.1.map_or(false, |x| x.1)).count();
        println!("  longest  : coverage {:5.1}%  precision {:5.1}%  (cov×prec {:.1})", pc(lcov, n), pc(lhit, lcov), pc(lhit, n));
        println!("  by count bucket (edges {:?}): {}", cfg.count_edges, (0..nc).map(|b| {
            let cv = res.iter().filter(|r| r.1.map_or(false, |x| x.0 == b)).count();
            let ht = res.iter().filter(|r| r.1.map_or(false, |x| x.0 == b && x.1)).count();
            format!("{:.1}%@{:.0}", pc(cv, n), pc(ht, cv))
        }).collect::<Vec<_>>().join("  "));
    }
}
