//! H1: n-gram hint coverage and precision on a byte corpus, before any
//! training (the hinted-LM article's gain rides on long exact matches: from
//! 37B BPE tokens its 20-gram hints cover 10.7% of validation tokens at
//! 97.7% precision, its 6-gram hints 35.5% at 54.1%).
//!   cargo run --release -p modgrad-lm-memory-bench --bin h1_hint_coverage -- <train.txt> <val.txt>
//!
//! Bytes are tokens (as `lm_validate`). The table is built from the first
//! S bytes of train for S in H1_SIZES (MB), then every position of the first
//! H1_VAL MB of val is looked up (hint for the next byte). Per order alone:
//! coverage (a hint exists) and precision (the hint is the next byte); for
//! the longest-match hint: the same, and its precision per count bucket.
//! Leakage: val positions whose longest order (64 bytes) matches at all.
//!
//! PRE-REGISTERED (2026-10-29, before running; orders 8, 16, 32, 64 bytes
//! ≈ 2, 4, 8, 16 BPE tokens; train 4, 16, 48 MB ≈ 1–12M tokens, ~3000×
//! less than the article):
//! - HINTS INFORMATIVE if at 48 MB some order covers ≥ 5% of val at ≥ 80%
//!   precision.
//! - HINTS GROW if longest-match coverage × precision rises with every
//!   size step.
//! - Predictions at 48 MB: order 8 coverage ≈ 85% precision ≈ 45%; 16:
//!   40% / 60%; 32: 8% / 75%; 64: 2% / 85% (leakage 2%); longest-match
//!   85% / 50%. INFORMATIVE no (near, at 32); GROW yes. Note a byte LM
//!   at ~1.2 bits per byte already gets ~70% of next bytes right, so a
//!   hint below that precision tells it little.
//!
//! RESULT (2026-10-29; benchmarks/h1_hint_coverage/result.txt): HINTS
//! INFORMATIVE NO, HINTS GROW YES. At 48 MB (coverage / precision): order 8
//! 85.5% / 64.1%; 16: 22.4% / 68.9%; 32: 0.7% / 81.5%; 64: 0.05% / 96.6%;
//! longest-match 85.5% / 64.6%. Longest-match coverage × precision 42.0 →
//! 50.4 → 55.3 over 4 → 16 → 48 MB; order 16's coverage roughly +7 points
//! per 3–4× data, order 32's +0.3. Leakage (64-byte matches) 0.05%. Long
//! matches, where the article's precision is, are nearly absent at our
//! scale (my order-32 prediction 8% was 11× high; precision ran higher than
//! predicted at every order). What we can build is mostly 8–16-byte hints
//! at ~65% precision, below what a byte LM already gets right on its own.

use modgrad_memory::ngram_hints::{HintConfig, HintTable};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 2, "usage: <train.txt> <val.txt>");
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
    let sizes: Vec<usize> = env("H1_SIZES", "4,16,48").split(',').map(|x| x.trim().parse::<usize>().unwrap() << 20).collect();
    let val_n: usize = env("H1_VAL", "2").parse::<usize>().unwrap() << 20;
    let orders: Vec<usize> = env("H1_ORDERS", "8,16,32,64").split(',').map(|x| x.trim().parse().unwrap()).collect();
    let read = |p: &str, n: usize| -> Vec<u32> {
        use std::io::Read;
        let mut b = Vec::with_capacity(n);
        std::fs::File::open(p).unwrap().take(n as u64).read_to_end(&mut b).unwrap();
        b.into_iter().map(u32::from).collect()
    };
    let max = *sizes.iter().max().unwrap();
    let train = read(&a[0], max);
    let val = read(&a[1], val_n);
    println!("H1 hint coverage; orders {orders:?} bytes; val {} bytes", val.len());
    let mut table = HintTable::new(HintConfig::new(orders.clone()));
    let mut done = 0;
    for &s in &sizes {
        let t0 = std::time::Instant::now();
        table.observe(&train[done..s.min(train.len())]);
        done = s.min(train.len());
        let no = table.orders().len();
        let (mut cov, mut hit) = (vec![0usize; no], vec![0usize; no]);
        let (mut lcov, mut lhit) = (0usize, 0usize);
        let nc = table.cfg.n_count();
        let (mut bcov, mut bhit) = (vec![0usize; nc], vec![0usize; nc]);
        let (mut uni, mut n) = (0usize, 0usize);
        for t in 0..val.len() - 1 {
            let ctx = &val[t.saturating_sub(table.orders()[0])..=t];
            let next = val[t + 1];
            n += 1;
            for oi in 0..no {
                if let Some(h) = table.lookup_at(ctx, oi) { cov[oi] += 1; hit[oi] += (h.token == next) as usize; }
            }
            if let Some(h) = table.lookup(ctx) {
                lcov += 1; lhit += (h.token == next) as usize;
                let c = table.cfg.count_edges.iter().take_while(|&&e| h.count >= e).count();
                bcov[c] += 1; bhit[c] += (h.token == next) as usize;
            }
            uni += (next == b' ' as u32) as usize;
        }
        let pc = |x: usize, d: usize| 100.0 * x as f64 / d.max(1) as f64;
        println!("== train {} MB ({:.0}s; n-grams per order {:?})", done >> 20, t0.elapsed().as_secs_f32(), table.sizes());
        for oi in 0..no { println!("  order {:3}: coverage {:5.1}%  precision {:5.1}%", table.orders()[oi], pc(cov[oi], n), pc(hit[oi], cov[oi])); }
        println!("  longest  : coverage {:5.1}%  precision {:5.1}%  (cov×prec {:.1})", pc(lcov, n), pc(lhit, lcov), pc(lhit, n));
        println!("  by count bucket (edges {:?}): {}", table.cfg.count_edges,
            (0..nc).map(|c| format!("{:.1}%@{:.0}", pc(bcov[c], n), pc(bhit[c], bcov[c]))).collect::<Vec<_>>().join("  "));
        println!("  leakage (order {} matches): {:.2}%   (next byte is a space: {:.1}%)", table.orders()[0], pc(cov[0], n), pc(uni, n));
    }
}
