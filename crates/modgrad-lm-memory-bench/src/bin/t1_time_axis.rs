//! T1 (ctm-lm.md §15): does the model carry *when* on its own axis? Ordinal
//! quantities (counts, dates, days) sit on low-dimensional curved manifolds
//! that the model reads by rotation (Gurnee et al. 2025, "When Models
//! Manipulate Manifolds"; Engels et al. 2025, weekday circles). If the day a
//! moment was lived is on such an axis in the stored rows, time can be kept
//! in a few native coordinates instead of a text stamp, and moving a moment
//! along the axis should move its answer to "when".
//!   cargo run --release -p modgrad-lm-memory-bench --bin t1_time_axis
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16, moments after block 22 (as E9/E11), E11's trained
//!   K/V read (read_seed0.bin).
//! - (a) Geometry. 40 neutral carriers × 7 weekdays ("On {day}, …"), state
//!   at the day token; per-day means, centred; PCA. Reported: variance in
//!   PC1–2 and PC1–3, and whether the 7 days' angles in PC1–2 run in
//!   weekday order around the circle (CIRCULAR if the cyclic order matches
//!   up to rotation and direction).
//! - (b) Readable from the content. Day subspace = top 3 PCs of the 6
//!   timeline days' means over *content* rows (not header rows) of moments
//!   from training timelines 0–79 (disjoint from evaluation). Each dev turn
//!   (E8 dev worlds 0–7) is classified by the nearest day mean in that
//!   subspace, from its content rows (mean) and, separately, its header
//!   rows. Chance 16.7.
//! - (c) Causal. For each When question (dev worlds 0–7), the answer turns'
//!   moments are shifted from the gold day to the first distractor day:
//!   r ← r + P(μ_target − μ_gold), header rows with header means, content
//!   rows with content means. Arms: NONE (unshifted), SUBSPACE (P = the
//!   3-dim day subspace), FULL (P = identity: the whole mean difference),
//!   RANDOM (a random 3-dim subspace, shift rescaled to SUBSPACE's norm).
//!   Read through the trained read; calibrated 4-way. Reported: % answering
//!   the target day, % still gold.
//! - Place, exploratory: the same (b) and (c) with the 4 places for Where
//!   questions (categorical: no circle expected).
//! - TIME IS ON A NATIVE AXIS if CIRCULAR, content-row readout ≥ 50, and
//!   SUBSPACE moves ≥ 50% of When answers to the target with RANDOM ≤ 15%.
//! - Predictions: CIRCULAR yes (weekdays are the textbook case); content
//!   readout ≈ 40 (the day lives mostly in the header rows; E15's open When
//!   answers needed the stamp tag); header readout ≈ 95; SUBSPACE ≈ 60,
//!   FULL ≈ 80, RANDOM ≈ 5. So likely a partial: the axis exists and is
//!   causal, but the content rows carry little of it.
//!
//! RESULT (2026-10-18): PARTIAL by the bar, and (b)/(c) were badly
//! designed. (a) CIRCULAR: the 7 weekday means run in order around PC1–2
//! (59.7% of variance; 73.0% in PC1–3). (b) day readout from header rows
//! 16.1 (chance 16.7) while place reads 100.0: the header *mean* holds the
//! day word in 1 of ~8 rows and the multi-token place phrase dominates it;
//! content rows 21.1 (day), 40.6 (place). (c) no shift moved a single When
//! answer (all arms 100% gold): the shift was a mean difference spread over
//! every row, not a change to the day word's own row. Where answers moved
//! a little (SUBSPACE/FULL gold 79.2, RANDOM 93.8, target ≤ 4.2).
//!
//! PRE-REGISTERED T1b (2026-10-18, before running; T1_ROW=1): read and move
//! the day where it is said. Day statistics from the header's day-word row
//! only (row 1, after "On"), per-day means from training timelines 0–79;
//! (b) readout of that row in dev moments (nearest mean in its 3-dim
//! subspace); (c) the same four arms, shifting only that row. Bar for T1b:
//! row readout ≥ 90 and SUBSPACE moves ≥ 50% of When answers with RANDOM ≤
//! 15. Prediction: readout ≈ 100; FULL ≈ 85, SUBSPACE ≈ 60, RANDOM ≈ 2.
//!
//! RESULT T1b (2026-10-18): THE DAY IS ON A MOVABLE NATIVE AXIS. The
//! day-word row reads 100.0 (6 days, chance 16.7); shifting only that row
//! within the 3-dim day subspace moves 87.5% of When answers to the target
//! day (gold 10.4), the full mean difference 100%, a random 3-dim shift of
//! the same norm 0%. A stored moment's "when" is ~3 coordinates on the
//! model's own weekday circle, and editing them re-dates the memory.
//! (Predictions: readout right; SUBSPACE 87.5 vs predicted 60, FULL 100 vs
//! 85: the axis is cleaner than expected.)

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::{header, world, World};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline, Kind, DAYS, PLACES};
use modgrad_lm_memory::{FrozenLm, LmInputs};

const L: usize = 22;
const K: usize = 3;
const WEEK: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const CARRIERS: [&str; 40] = [
    "we met for coffee", "the parcel arrived", "it rained all day", "she called her mother", "the shop was closed",
    "he fixed the bike", "they went swimming", "the train was late", "I cleaned the kitchen", "we watched a film",
    "the meeting ran long", "she baked bread", "he read the paper", "the power went out", "they painted the fence",
    "I lost my keys", "we walked the dog", "the school was shut", "she wrote a letter", "he cooked dinner",
    "the bus was full", "they played chess", "I paid the bills", "we visited friends", "the market was busy",
    "she planted tulips", "he went running", "the bank was quiet", "they sang songs", "I fixed the sink",
    "we had a picnic", "the cat got lost", "she learned to knit", "he washed the car", "the lift broke down",
    "they moved house", "I called the doctor", "we lit a fire", "the road was icy", "she won a prize",
];

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn sub(a: &[f32], b: &[f32]) -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() }
fn mean_rows(rows: &[Vec<f32>], d: usize) -> Vec<f32> {
    let mut m = vec![0f32; d];
    for r in rows { for (a, x) in m.iter_mut().zip(r) { *a += x; } }
    m.iter_mut().for_each(|x| *x /= rows.len().max(1) as f32);
    m
}

/// Top-`k` principal directions (unit, `[d]` each) of the centred `means`,
/// with their variance shares, via the Gram matrix's eigenvectors (Jacobi).
fn pca(means: &[Vec<f32>], k: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let n = means.len();
    let c = mean_rows(means, means[0].len());
    let x: Vec<Vec<f32>> = means.iter().map(|m| sub(m, &c)).collect();
    let mut g: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| dot(&x[i], &x[j]) as f64).collect()).collect();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| (i == j) as u8 as f64).collect()).collect();
    for _ in 0..100 {
        for p in 0..n { for q in p + 1..n {
            if g[p][q].abs() < 1e-12 { continue; }
            let th = 0.5 * (2.0 * g[p][q]).atan2(g[q][q] - g[p][p]);
            let (cs, sn) = (th.cos(), th.sin());
            for r in 0..n { let (a, b) = (g[r][p], g[r][q]); g[r][p] = cs * a - sn * b; g[r][q] = sn * a + cs * b; }
            for r in 0..n { let (a, b) = (g[p][r], g[q][r]); g[p][r] = cs * a - sn * b; g[q][r] = sn * a + cs * b; }
            for r in 0..n { let (a, b) = (v[r][p], v[r][q]); v[r][p] = cs * a - sn * b; v[r][q] = sn * a + cs * b; }
        } }
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| g[b][b].total_cmp(&g[a][a]));
    let total: f64 = (0..n).map(|i| g[i][i].max(0.0)).sum();
    let d = x[0].len();
    let dirs: Vec<Vec<f32>> = ord.iter().take(k).map(|&e| {
        let mut u = vec![0f32; d];
        for i in 0..n { for (a, xi) in u.iter_mut().zip(&x[i]) { *a += v[i][e] as f32 * xi; } }
        let nn = dot(&u, &u).sqrt().max(1e-12);
        u.iter_mut().for_each(|a| *a /= nn);
        u
    }).collect();
    let share: Vec<f32> = ord.iter().map(|&e| (g[e][e].max(0.0) / total) as f32).collect();
    (dirs, share)
}

fn project(b: &[Vec<f32>], v: &[f32]) -> Vec<f32> { b.iter().map(|u| dot(u, v)).collect() }
fn lift(b: &[Vec<f32>], c: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0f32; d];
    for (u, x) in b.iter().zip(c) { for (o, ui) in out.iter_mut().zip(u) { *o += x * ui; } }
    out
}

/// Header-row count and per-group row means of `w`'s moments by label.
struct Groups { head: Vec<Vec<Vec<f32>>>, body: Vec<Vec<Vec<f32>>> }

/// The header row holding the day word's last token (T1b), checked against
/// the header's own tokenization.
fn day_row(lm: &FrozenLm, day: usize, place: usize) -> usize {
    let h = lm.encode(&format!("{}\n", header(day, place)));
    let pre = lm.encode("On");
    let dt = lm.encode(&format!(" {}", DAYS[day]));
    assert_eq!(&h[..pre.len() + dt.len()], &[pre.clone(), dt.clone()].concat()[..], "day tokens differ in the header");
    pre.len() + dt.len() - 1
}
fn row_mode() -> bool { std::env::var("T1_ROW").is_ok_and(|v| v == "1") }

fn collect(lm: &FrozenLm, ws: &[World], label: &dyn Fn(&World, usize) -> usize, n: usize, d: usize, day_word: bool) -> Groups {
    let mut g = Groups { head: vec![Vec::new(); n], body: vec![Vec::new(); n] };
    for w in ws {
        for (i, m) in w.moments.iter().enumerate() {
            let t = &w.t.turns[i];
            let hn = lm.encode(&format!("{}\n", header(t.day, t.place))).len();
            let rows: Vec<Vec<f32>> = m.rows.chunks(d).map(|r| r.to_vec()).collect();
            let y = label(w, i);
            g.head[y].push(if day_word { rows[day_row(lm, t.day, t.place)].clone() } else { mean_rows(&rows[..hn], d) });
            g.body[y].push(mean_rows(&rows[hn..], d));
        }
    }
    g
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    println!("T1 time axis, {name} bf16, layer {L}, subspace k = {K}");

    // (a) Weekday geometry at the day token.
    let week_means: Vec<Vec<f32>> = WEEK.iter().map(|day| {
        let rows: Vec<Vec<f32>> = CARRIERS.iter().map(|c| {
            let pre = lm.encode("On");
            let toks = lm.encode(&format!("On {day}, {c}."));
            let h = lm.token_hidden(&toks, L);
            // The last token of the day name.
            let dt = lm.encode(&format!(" {day}"));
            assert_eq!(&toks[..pre.len() + dt.len()], &[pre.clone(), dt.clone()].concat()[..], "day tokens differ in context");
            let day_end = pre.len() + dt.len() - 1;
            h[day_end * d..(day_end + 1) * d].to_vec()
        }).collect();
        mean_rows(&rows, d)
    }).collect();
    let (wb, wshare) = pca(&week_means, 3);
    let c = mean_rows(&week_means, d);
    let ang: Vec<f32> = week_means.iter().map(|m| { let p = project(&wb, &sub(m, &c)); p[1].atan2(p[0]) }).collect();
    let mut ord: Vec<usize> = (0..7).collect();
    ord.sort_by(|&a, &b| ang[a].total_cmp(&ang[b]));
    let cyc = |dir: i32| (0..7).all(|i| (ord[(i + 1) % 7] as i32 - ord[i] as i32 - dir).rem_euclid(7) == 0);
    let circular = cyc(1) || cyc(-1);
    println!("(a) weekday means: PC1–2 {:.1}%, PC1–3 {:.1}% of variance; angular order {:?} → {}",
        100.0 * (wshare[0] + wshare[1]), 100.0 * (wshare[0] + wshare[1] + wshare[2]),
        ord.iter().map(|&i| &WEEK[i][..3]).collect::<Vec<_>>(), if circular { "CIRCULAR" } else { "not circular" });

    // Subspaces from training timelines.
    let train: Vec<World> = (0..80).map(|w| world(&lm, L, training_timeline(w))).collect();
    let dev: Vec<World> = (0..8).map(|w| world(&lm, L, timeline(w))).collect();
    let mut verdict = (circular, false, false);
    for (what, n, label) in [
        ("day", DAYS.len(), (|w: &World, i: usize| w.t.turns[i].day) as fn(&World, usize) -> usize),
        ("place", PLACES.len(), |w: &World, i: usize| w.t.turns[i].place),
    ] {
        let day_word = row_mode() && what == "day";
        let g = collect(&lm, &train, &label, n, d, day_word);
        let mh: Vec<Vec<f32>> = g.head.iter().map(|r| mean_rows(r, d)).collect();
        let mb: Vec<Vec<f32>> = g.body.iter().map(|r| mean_rows(r, d)).collect();
        let (bh, sh) = pca(&mh, K);
        let (bb, sb) = pca(&mb, K);
        let (ch, cb) = (mean_rows(&mh, d), mean_rows(&mb, d));
        // (b) nearest mean in the subspace.
        let classify = |b: &[Vec<f32>], means: &[Vec<f32>], cen: &[f32], v: &[f32]| -> usize {
            let p = project(b, &sub(v, cen));
            (0..n).min_by(|&x, &y| {
                let dist = |k: usize| { let q = project(b, &sub(&means[k], cen)); p.iter().zip(&q).map(|(a, b)| (a - b).powi(2)).sum::<f32>() };
                dist(x).total_cmp(&dist(y))
            }).unwrap()
        };
        let te = collect(&lm, &dev, &label, n, d, day_word);
        let (mut rh, mut rb, mut nn) = (0, 0, 0);
        for y in 0..n {
            for v in &te.head[y] { rh += (classify(&bh, &mh, &ch, v) == y) as usize; nn += 1; }
            for v in &te.body[y] { rb += (classify(&bb, &mb, &cb, v) == y) as usize; }
        }
        let (acc_h, acc_b) = (100.0 * rh as f32 / nn as f32, 100.0 * rb as f32 / nn as f32);
        println!("(b) {what}: subspace variance header {:.1}% / content {:.1}% (top {K}); readout header {acc_h:.1} | content {acc_b:.1} (chance {:.1})",
            100.0 * sh.iter().take(K).sum::<f32>(), 100.0 * sb.iter().take(K).sum::<f32>(), 100.0 / n as f32);

        // (c) shift the answer turns' moments toward a distractor value.
        let kind = if what == "day" { Kind::When } else { Kind::Where };
        let mut rng = SimpleRng::new(0x71_0000);
        let rand_basis = |rng: &mut SimpleRng| -> Vec<Vec<f32>> {
            let mut b: Vec<Vec<f32>> = Vec::new();
            for _ in 0..K {
                let mut u: Vec<f32> = (0..d).map(|_| rng.below(2001) as f32 / 1000.0 - 1.0).collect();
                for p in &b { let a = dot(&u, p); for (x, y) in u.iter_mut().zip(p) { *x -= a * y; } }
                let nn = dot(&u, &u).sqrt();
                u.iter_mut().for_each(|x| *x /= nn);
                b.push(u);
            }
            b
        };
        let arms = ["NONE", "SUBSPACE", "FULL", "RANDOM"];
        let (mut to_target, mut still_gold, mut nq) = ([0usize; 4], [0usize; 4], 0usize);
        let none = LmInputs::default();
        for w in &dev {
            for q in w.t.questions.iter().filter(|q| q.kind == kind) {
                let value_of = |s: &str| -> usize { if what == "day" { DAYS.iter().position(|x| *x == s).unwrap() } else { PLACES.iter().position(|x| x.ends_with(s) || *x == s).unwrap() } };
                let (gold, target) = (value_of(&q.candidates[0]), value_of(&q.candidates[1]));
                let rb_ = rand_basis(&mut rng);
                let prior = scores(&lm, &none, &q.text, &q.candidates);
                nq += 1;
                for a in 0..4 {
                    let mut rows: Vec<f32> = Vec::new();
                    for &ti in &q.resolved {
                        let t = &w.t.turns[ti];
                        let hn = lm.encode(&format!("{}\n", header(t.day, t.place))).len();
                        let (dh, db) = (sub(&mh[target], &mh[gold]), sub(&mb[target], &mb[gold]));
                        let shift = |delta: &[f32], basis: &[Vec<f32>]| -> Vec<f32> {
                            match a {
                                0 => vec![0f32; d],
                                1 => lift(basis, &project(basis, delta), d),
                                2 => delta.to_vec(),
                                _ => {
                                    let s = lift(basis, &project(basis, delta), d);
                                    let r = lift(&rb_, &project(&rb_, delta), d);
                                    let (ns, nr) = (dot(&s, &s).sqrt(), dot(&r, &r).sqrt().max(1e-12));
                                    r.iter().map(|x| x * ns / nr).collect()
                                }
                            }
                        };
                        let (sh_, sb_) = (shift(&dh, &bh), shift(&db, &bb));
                        let dr = day_row(&lm, t.day, t.place);
                        let zero = vec![0f32; d];
                        for (ri, row) in w.moments[ti].rows.chunks(d).enumerate() {
                            // T1b: only the day word's row moves.
                            let s = if day_word { if ri == dr { &sh_ } else { &zero } } else if ri < hn { &sh_ } else { &sb_ };
                            rows.extend(row.iter().zip(s).map(|(x, y)| x + y));
                        }
                    }
                    let inp = LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() };
                    let s = scores(&lm, &inp, &q.text, &q.candidates);
                    let pick = argmax(&s.iter().zip(&prior).map(|(x, y)| x - y).collect::<Vec<_>>());
                    to_target[a] += (pick == 1) as usize;
                    still_gold[a] += (pick == 0) as usize;
                }
            }
        }
        let pct = |x: usize| 100.0 * x as f32 / nq.max(1) as f32;
        println!("(c) {what}, {nq} {kind:?} questions: {}", arms.iter().enumerate().map(|(a, nm)| format!("{nm} → target {:.1} / gold {:.1}", pct(to_target[a]), pct(still_gold[a]))).collect::<Vec<_>>().join(" | "));
        if what == "day" { verdict.1 = acc_b >= 50.0; verdict.2 = pct(to_target[1]) >= 50.0 && pct(to_target[3]) <= 15.0; }
        if day_word {
            let ok = acc_h >= 90.0 && pct(to_target[1]) >= 50.0 && pct(to_target[3]) <= 15.0;
            println!("T1b (day-word row): readout {acc_h:.1}, SUBSPACE moves {:.1}%, RANDOM {:.1}% → {}", pct(to_target[1]), pct(to_target[3]), if ok { "THE DAY IS ON A MOVABLE NATIVE AXIS" } else { "no" });
        }
    }
    println!("TIME IS ON A NATIVE AXIS: {} (circular {}, content readout ≥ 50 {}, subspace moves answers {})",
        if verdict.0 && verdict.1 && verdict.2 { "YES" } else if verdict.0 || verdict.2 { "PARTIAL" } else { "NO" }, verdict.0, verdict.1, verdict.2);
}
