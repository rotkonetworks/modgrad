//! H3: slot-index coverage, precision and leakage on FineWeb GPT-2 tokens,
//! the record's way (brunborg.com/n-gram-hinted-lm, record #367): the
//! approximate 6/10/20-gram row index ([`SlotIndex`]) built over the first
//! H3_SHARDS training shards, queried at the first H3_VAL_TOKENS validation
//! tokens.
//!   cargo run --release -p modgrad-lm-memory-bench --bin h3_slot_coverage -- <shard dir>
//!   cargo run --release -p modgrad-lm-memory-bench --bin h3_slot_coverage -- --selftest
//!
//! Shards are modded-nanogpt's: a 1024-byte header of 256 i32 (magic
//! 20240520, version 1, token count), then u16 tokens;
//! `fineweb_train_*.bin` (sorted, the first H3_SHARDS) and
//! `fineweb_val_000000.bin`. Queries segment at BOS (50256), as the
//! record's validation does; the build hashes straight across BOS.
//!
//! Env: H3_SHARDS (1), H3_VAL_TOKENS (10485760), H3_ARENA_GB (8, entries
//! gathered per build pass), H3_PART_BITS / H3_BUCKET_BITS (14 / 14, the
//! record's table; smaller only for trials), H3_LEAK_NS ("20,32"; empty
//! skips leakage), RAYON_NUM_THREADS.
//!
//! Output is `key value` lines on stdout:
//! - build: `train_tokens`, `slots`, `passes`, `entries`, `dropped`,
//!   `table_bytes`, `read_s`, `build_s`, `rss_after_build`, `rss_peak`
//!   (VmHWM), `hash_simd` / `hash_simd_agree` (AVX-512 hash equals the
//!   scalar one on the first 1M tokens; -1 without AVX-512).
//! - per depth d ∈ {6, 10, 20} (the row's depth; `any` = all matches):
//!   `match_d` (fraction of val positions), `prec_top_d` (gold == the most
//!   counted candidate), `gold_prob_d` (mean count share of gold),
//!   `distinct_mean_d`, `total_mean_d`. Over positions with a gold next
//!   token: val tokens 0..H3_VAL_TOKENS - 1.
//! - `cell_<id> <count>` for every occurring cell (0 = no match).
//! - leakage per n in H3_LEAK_NS: `leak<n>_eligible` (positions with n
//!   tokens of segment context), `leak<n>_frac` (positions whose last n
//!   context tokens + gold occur verbatim in the indexed shards, over all
//!   positions), `leak<n>_frac_d<d>` / `leak<n>_frac_none` (the same within
//!   each row depth / without a row). Exact: hash hits are verified token
//!   by token.
//!
//! PRE-REGISTERED H3 (2026-10-30, before running): the record's slot index
//! over FineWeb GPT-2 train shards 1..10 (1B tokens) and 1..40 (4B), the
//! first 10,485,760 val tokens queried (the record's val), leakage n 20, 32.
//! The record's post: 20-gram matches on 11% of val tokens at 37B (6.6%
//! after fuzzy dedup); its val gain 3.7454 → 3.274, and 1.2B → 3.656, 4.8B
//! → 3.583 (corpus scaling, no saturation).
//! - INDEX FAITHFUL if hash_simd_agree 1 and dropped_frac ≤ 5% at both
//!   sizes (two-choice buckets rarely overflow below the hot keys).
//! - FITS if rss_peak at 4B ≤ 90 GB (the container is 128 GB, shared).
//! - Reported: match_any and match_d6/d10/d20, precision of the top
//!   candidate and the gold's count-weighted share per depth, the cell
//!   histogram, leak20/leak32, build and query time, both sizes.
//! - Predictions (H2's ×1.6 coverage per 4× data, and the post's 11% at
//!   37B scaled down by (37/4)^(log 1.6 / log 4) ≈ 2.1): at 4B leak20 ≈ 5%,
//!   match_d20 ≈ 5%, match_any ≈ 60%; top-candidate precision ≈ 85% at
//!   depth 20, ≈ 60% at depth 10, ≈ 35% at depth 6; 1B → 4B raises
//!   match_d20 by ≈ ×1.6. Build ≤ 5 min at 4B on 16 threads.
//!
//! RESULT H3 (2026-10-30; benchmarks/h3_slot_coverage/result_h3_shards*;
//! bkk07, 16 threads): INDEX FAITHFUL YES, FITS YES. 1B / 4B:
//!   hash_simd_agree 1 / 1; dropped 2.4% / 2.8%; build 2.5 s / 20.0 s (4
//!   passes); rss_peak 27.2 / 67.5 GB; query of 10.5M val 0.5 / 1.0 s.
//!   match_any 11.7 / 17.8%: d6 9.3 / 13.6, d10 1.06 / 1.66, d20 1.32 /
//!   2.48 (×1.88 from 1B to 4B).
//!   Top-candidate precision at 4B: d6 32.5%, d10 73.2%, d20 95.5%
//!   (gold's count-weighted share 27.6 / 72.0 / 95.2); any 45.1%.
//!   leak20 1.28 / 2.36%, leak32 0.91 / 1.76%; of the depth-20 rows at 4B,
//!   92.5% are a verbatim 20-gram of the corpus (69.6% a 32-gram).
//! The index is the record's and fits on one CPU box at 4B. The hints are
//! sparse: 82% of val positions get none, and the deep, accurate ones
//! are mostly val text that the corpus already holds verbatim. My
//! predictions: match_any 60% (it is 17.8: wrong by ×3.4), d20 5% (2.5),
//! leak20 5% (2.4), precisions 85 / 60 / 35 (95 / 73 / 32), ×1.6 per 4×
//! (×1.9).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use modgrad_memory::slot_index::{CELLS, SlotConfig, SlotIndex};
use rayon::prelude::*;

const BOS: u16 = 50256;
const MAGIC: i32 = 20240520;
const HEADER: usize = 1024;

fn env(k: &str, d: &str) -> String { std::env::var(k).unwrap_or_else(|_| d.into()) }

/// The first `limit` tokens of a shard (all of them if `None`).
fn read_shard(path: &std::path::Path, limit: Option<usize>) -> Vec<u16> {
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut h = [0u8; HEADER];
    f.read_exact(&mut h).unwrap();
    let word = |i: usize| i32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
    let n = word(2);
    let len = f.metadata().unwrap().len();
    assert!(word(0) == MAGIC && word(1) == 1 && n >= 0 && len == (HEADER + 2 * n as usize) as u64, "invalid shard {}", path.display());
    let n = limit.map_or(n as usize, |l| l.min(n as usize));
    let mut t = vec![0u16; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr().cast::<u8>(), 2 * n) };
    f.read_exact(bytes).unwrap();
    if cfg!(target_endian = "big") { for x in &mut t { *x = u16::from_le(*x); } }
    t
}

fn write_shard(path: &std::path::Path, t: &[u16]) {
    let mut h = [0i32; 256];
    (h[0], h[1], h[2]) = (MAGIC, 1, t.len() as i32);
    let mut b: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
    b.extend(t.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::File::create(path).unwrap().write_all(&b).unwrap();
}

/// A `/proc/self/status` field in bytes.
fn status_bytes(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).map_or(0, |kb| kb * 1024)
}

/// A synthetic shard directory: documents (BOS first) of phrases from one
/// bank with noise, so the val shard shares n-grams of every length with train.
fn selftest_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("h3_selftest_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move |n: u64| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s % n };
    let bank: Vec<Vec<u16>> = (0..400).map(|_| { let n = 3 + rnd(30) as usize; (0..n).map(|_| rnd(50000) as u16).collect() }).collect();
    let mut stream = |n: usize| -> Vec<u16> {
        let mut t = Vec::with_capacity(n);
        while t.len() < n {
            match rnd(40) { 0 => t.push(BOS), 1..=8 => t.push(rnd(50000) as u16), _ => t.extend_from_slice(&bank[rnd(bank.len() as u64) as usize]) }
        }
        t.truncate(n);
        t
    };
    for i in 1..=3 { write_shard(&dir.join(format!("fineweb_train_{i:06}.bin")), &stream(300_000)); }
    write_shard(&dir.join("fineweb_val_000000.bin"), &stream(200_000));
    dir
}

/// Tokens of r's segment through r (BOS starts a segment), capped at `cap`.
fn segment_lengths(val: &[u16], cap: usize) -> Vec<usize> {
    let mut seg = 0;
    (0..val.len()).map(|r| { if val[r] == BOS { seg = r; } (r + 1 - seg).min(cap) }).collect()
}

const P: u64 = 0x9e37_79b1_85eb_ca87;
fn mix(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}
/// Polynomial of a window (rolled in `leakage`), before `mix`.
fn poly(w: &[u16]) -> u64 { w.iter().fold(0u64, |h, &x| h.wrapping_mul(P).wrapping_add(x as u64 + 1)) }

#[derive(Default)]
struct IdHash(u64);
impl std::hash::Hasher for IdHash {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, _: &[u8]) { unreachable!() }
    fn write_u64(&mut self, x: u64) { self.0 = x; }
}
type IdMap = HashMap<u64, u32, std::hash::BuildHasherDefault<IdHash>>;

/// Per val position: whether its last `n` context tokens and its gold next
/// token occur verbatim in `corpus` (positions with fewer than `n` tokens of
/// segment, or no gold, are false). Returns the flags and the eligible count.
fn leakage(corpus: &[Vec<u16>], val: &[u16], seg: &[usize], n: usize) -> (Vec<bool>, usize) {
    let w = n + 1;
    let window = |r: usize| &val[r + 1 - n..r + 2];
    let eligible: Vec<usize> = (0..val.len().saturating_sub(1)).filter(|&r| seg[r] >= n).collect();
    let hashes: Vec<u64> = eligible.par_iter().map(|&r| mix(poly(window(r)))).collect();
    let mut ids = IdMap::default();
    let mut reps: Vec<usize> = Vec::new();
    for (&r, &h) in eligible.iter().zip(&hashes) { ids.entry(h).or_insert_with(|| { reps.push(r); (reps.len() - 1) as u32 }); }
    const FILTER_BITS: u32 = 27;
    let mut filter = vec![0u64; 1 << (FILTER_BITS - 6)];
    for &h in ids.keys() { let b = h >> (64 - FILTER_BITS); filter[(b >> 6) as usize] |= 1 << (b & 63); }
    let found: Vec<AtomicBool> = (0..reps.len()).map(|_| AtomicBool::new(false)).collect();
    let pw = (1..w).fold(1u64, |a, _| a.wrapping_mul(P));
    const PIECE: usize = 1 << 20;
    let jobs: Vec<(usize, usize)> = corpus.iter().enumerate().flat_map(|(s, t)| (0..t.len().saturating_sub(w - 1)).step_by(PIECE).map(move |a| (s, a))).collect();
    jobs.par_iter().for_each(|&(s, a)| {
        let t = &corpus[s];
        let b = (a + PIECE).min(t.len() + 1 - w);
        let mut h = poly(&t[a..a + w]);
        for i in a..b {
            if i > a { h = h.wrapping_sub((t[i - 1] as u64 + 1).wrapping_mul(pw)).wrapping_mul(P).wrapping_add(t[i + w - 1] as u64 + 1); }
            let m = mix(h);
            let bit = m >> (64 - FILTER_BITS);
            if filter[(bit >> 6) as usize] >> (bit & 63) & 1 == 0 { continue; }
            if let Some(&id) = ids.get(&m) { if t[i..i + w] == *window(reps[id as usize]) { found[id as usize].store(true, Relaxed); } }
        }
    });
    let mut leaked = vec![false; val.len()];
    for (&r, h) in eligible.iter().zip(&hashes) {
        let id = ids[h] as usize;
        leaked[r] = found[id].load(Relaxed) && window(r) == window(reps[id]);
    }
    (leaked, eligible.len())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 1, "usage: <shard dir> | --selftest");
    let selftest = a[0] == "--selftest";
    let dir = if selftest { selftest_dir() } else { std::path::PathBuf::from(&a[0]) };
    let small = if selftest { "8" } else { "14" };
    let shards: usize = env("H3_SHARDS", if selftest { "3" } else { "1" }).parse().unwrap();
    let n_val: usize = env("H3_VAL_TOKENS", "10485760").parse().unwrap();
    let cfg = SlotConfig {
        part_bits: env("H3_PART_BITS", small).parse().unwrap(),
        bucket_bits: env("H3_BUCKET_BITS", small).parse().unwrap(),
        slots: None,
        arena_bytes: (env("H3_ARENA_GB", "8").parse::<f64>().unwrap() * (1u64 << 30) as f64) as usize,
    };
    let leak_ns: Vec<usize> = env("H3_LEAK_NS", "20,32").split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap()).collect();

    let mut train: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("fineweb_train_") && n.ends_with(".bin"))).collect();
    train.sort();
    assert!(train.len() >= shards, "{} train shards in {}, H3_SHARDS = {shards}", train.len(), dir.display());
    train.truncate(shards);
    println!("dir {}", dir.display());
    println!("threads {}", rayon::current_num_threads());
    println!("train_shards {shards}");
    println!("part_bits {}", cfg.part_bits);
    println!("bucket_bits {}", cfg.bucket_bits);
    println!("arena_bytes {}", cfg.arena_bytes);

    let t0 = std::time::Instant::now();
    let corpus: Vec<Vec<u16>> = train.par_iter().map(|p| read_shard(p, None)).collect();
    let val = read_shard(&dir.join("fineweb_val_000000.bin"), Some(n_val));
    let tokens: usize = corpus.iter().map(|s| s.len()).sum();
    println!("read_s {:.2}", t0.elapsed().as_secs_f64());
    println!("train_tokens {tokens}");
    println!("val_tokens {}", val.len());
    println!("table_bytes_planned {}", cfg.table_bytes(tokens));

    let t0 = std::time::Instant::now();
    let refs: Vec<&[u16]> = corpus.iter().map(|s| s.as_slice()).collect();
    let idx = SlotIndex::build(&refs, &cfg);
    let st = idx.stats();
    println!("build_s {:.2}", t0.elapsed().as_secs_f64());
    println!("slots {}", st.slots);
    println!("passes {}", st.passes);
    println!("entries {}", st.entries);
    println!("dropped {}", st.dropped);
    println!("dropped_frac {:.6}", st.dropped as f64 / st.entries.max(1) as f64);
    println!("table_bytes {}", idx.table_bytes());
    println!("rss_after_build {}", status_bytes("VmRSS:"));
    let probe = &corpus[0][..corpus[0].len().min(1 << 20)];
    match SlotIndex::hash_selfcheck(probe) {
        Some(ok) => { println!("hash_simd 1"); println!("hash_simd_agree {}", ok as u8); }
        None => { println!("hash_simd 0"); println!("hash_simd_agree -1"); }
    }

    // Rows of every val position with a gold next token, in pieces.
    let t0 = std::time::Instant::now();
    let n_pos = val.len().saturating_sub(1);
    let mut depth = vec![-1i8; n_pos];
    let mut cells = vec![0u64; CELLS];
    // per depth (0, 1, 2, any): matches, top hits, gold prob sum, distinct sum, total sum
    let mut acc = [[0f64; 5]; 4];
    const PIECE: usize = 1 << 20;
    for a in (0..n_pos).step_by(PIECE) {
        let b = (a + PIECE).min(n_pos);
        let rows = idx.query_range(&val, Some(BOS), a..b);
        for i in 0..b - a {
            let r = a + i;
            cells[rows.cell(i)] += 1;
            let Some(d) = rows.depth(i) else { continue };
            depth[r] = d as i8;
            let gold = val[r + 1] as u32;
            let total = rows.total(i) as f64;
            let top = rows.top(i).unwrap().token;
            let g = rows.candidates(i).iter().find(|c| c.token == gold).map_or(0, |c| c.count) as f64;
            for k in [d, 3] {
                acc[k][0] += 1.0;
                acc[k][1] += (top == gold) as u8 as f64;
                acc[k][2] += g / total;
                acc[k][3] += rows.candidates(i).len() as f64;
                acc[k][4] += total;
            }
        }
    }
    println!("query_s {:.2}", t0.elapsed().as_secs_f64());
    println!("positions {n_pos}");
    let names = ["d6", "d10", "d20", "any"];
    for (k, name) in names.iter().enumerate() {
        let m = acc[k][0].max(1.0);
        println!("match_{name} {:.6}", acc[k][0] / n_pos.max(1) as f64);
        println!("prec_top_{name} {:.6}", acc[k][1] / m);
        println!("gold_prob_{name} {:.6}", acc[k][2] / m);
        println!("distinct_mean_{name} {:.3}", acc[k][3] / m);
        println!("total_mean_{name} {:.3}", acc[k][4] / m);
    }
    for (c, &n) in cells.iter().enumerate() { if n > 0 { println!("cell_{c} {n}"); } }

    if !leak_ns.is_empty() {
        let t0 = std::time::Instant::now();
        let seg = segment_lengths(&val, leak_ns.iter().copied().max().unwrap());
        for &n in &leak_ns {
            let (leaked, eligible) = leakage(&corpus, &val, &seg, n);
            let leaked = &leaked[..n_pos];
            println!("leak{n}_eligible {eligible}");
            println!("leak{n}_frac {:.6}", leaked.iter().filter(|&&x| x).count() as f64 / n_pos.max(1) as f64);
            for (d, name) in [(0i8, "d6"), (1, "d10"), (2, "d20"), (-1, "none")] {
                let (mut k, mut l) = (0usize, 0usize);
                for (r, &x) in leaked.iter().enumerate() { if depth[r] == d { k += 1; l += x as usize; } }
                println!("leak{n}_frac_{name} {:.6}", l as f64 / k.max(1) as f64);
            }
        }
        println!("leak_s {:.2}", t0.elapsed().as_secs_f64());
    }
    println!("rss_peak {}", status_bytes("VmHWM:"));
    if selftest { std::fs::remove_dir_all(&dir).ok(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leakage_matches_brute_force() {
        let mut s = 7u64;
        let mut rnd = move |n: u64| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 33) % n };
        let corpus: Vec<Vec<u16>> = (0..2).map(|_| (0..3000).map(|_| rnd(4) as u16).collect()).collect();
        let mut val: Vec<u16> = (0..2000).map(|_| rnd(4) as u16).collect();
        for i in (0..2000).step_by(97) { val[i] = BOS; }
        for n in [5usize, 8] {
            let seg = segment_lengths(&val, 64);
            let (got, eligible) = leakage(&corpus, &val, &seg, n);
            let mut want_eligible = 0;
            for r in 0..val.len() - 1 {
                let ok = seg[r] >= n;
                want_eligible += ok as usize;
                let want = ok && corpus.iter().any(|t| t.windows(n + 1).any(|x| x == &val[r + 1 - n..r + 2]));
                assert_eq!(got[r], want, "n {n} r {r}");
            }
            assert_eq!(eligible, want_eligible);
            assert!(got.iter().any(|&x| x) && got.iter().any(|&x| !x));
        }
    }
}
