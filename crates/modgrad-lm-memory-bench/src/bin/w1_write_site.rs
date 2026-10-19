//! W1 (ctm-lm.md §15): where should a moment be taken? The bench binaries
//! take moments after block 22 on SmolLM2-360M and 25 on SmolLM3-3B, picked
//! by proportion, never measured. J0c showed the J-space holds what is about
//! to be said, not what was stored, so the write site needs its own
//! criterion: the block whose state of a turn keeps the turn's day and
//! place recoverable. Probe method after Gurnee & Tegmark's space/time
//! probes; their result (world knowledge, mid-layer plateau) is not a
//! prediction here: this is episodic binding of arbitrary context.
//!   cargo run --release -p modgrad-lm-memory-bench --bin w1_write_site   (W1_MODEL, W1_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - Each conversation run once (header "On {day}, {place}." then its
//!   turns, as `capture_session`); the state after every block (and the
//!   embeddings, "block −1") kept for the TURN's rows only. A stored moment
//!   also holds the header's rows, so the day word itself is in memory; the
//!   question here is whether the turn's own rows carry it, which they can
//!   only by reading the header through attention (that binding is what a
//!   moment without its header must keep).
//! - Features: turn MEAN (its rows' mean) and turn LAST (its "\n" row).
//!   Labels: DAY (6), PLACE (4) of its conversation; VALUE (the stated value
//!   word, last row; copy-prone: the word is 1–2 rows back, reported only).
//! - Probe: ridge least-squares one-vs-rest on standardised features (train
//!   statistics), λ = 0.01 · tr(XᵀX)/d, argmax. Fit on `training_timeline`
//!   worlds 0–23 (disjoint names and values), test on E8 dev worlds 0–15;
//!   VALUE fit dev 0–11, test 12–15.
//! - Nulls: block −1 (embeddings: turn text alone); SHUFFLED labels (fit on
//!   permuted training labels); HEADER-ABSENT (probe fit as above, tested on
//!   the same test turns captured with an empty-ish header "Today."), which
//!   must be near chance or the labels leak through the turn text.
//!   PARAPHRASE: tested on turns captured under "It is {day}, {place}."
//!   (reported: does the binding survive the header's wording).
//! - Choice: DAY+PLACE = mean of the two MEAN-feature accuracies. 200
//!   bootstrap resamples of test turns give each block's SE; the WRITE SITE
//!   is the earliest block whose DAY+PLACE ≥ the best block's − its SE.
//!   Relative depth (l + 1)/L reported.
//! - ACCEPTANCE GATE (is the probe measuring what recall uses?): untrained
//!   moment K/V read (`MomentKvRead::from_model(l)`) at l = 16, 22, 27, on
//!   When and Where questions of dev worlds 0–15, memory = the resolved
//!   turns' moments WITHOUT header rows plus 6 random turns of other
//!   conversations (header rows also stripped), 4-way calibrated against
//!   no memory (E11). GATE PASSES if the recall-best of the three is the
//!   one nearest the write site (ties within 2 points count for either);
//!   UNINFORMATIVE if the three are within 3 points of each other. With
//!   header rows kept, reported.
//! - Output: benchmarks/w1_write_site/curve_{model}.csv (block, ρ, each
//!   probe, nulls) for the heatmap beside J0b's J-lens and PR.
//! - Predictions (360M): block −1 at chance (16.7 / 25); DAY and PLACE rise
//!   over blocks 1–8 and plateau ≥ 90 from ≈ block 8; WRITE SITE ≈ 8–12 (ρ
//!   0.3–0.4), well before 22. HEADER-ABSENT and SHUFFLED at chance.
//!   PARAPHRASE ≥ 80 past block 8. VALUE ≥ 90 from block 1 (copy). Gate:
//!   recall 16 ≈ 22 > 27 by a few points: UNINFORMATIVE or PASS.
//!   3B (run only if the 360M gate passes): write site ρ ≈ 0.3, the J0b band
//!   end ≈ 0.60 (open replication).
//!
//! RESULT (2026-10-19, 360M): WRITE SITE block 31 (ρ 1.00) by the rule;
//! GATE: FAIL. A turn's MEAN state carries its place early and weakly and
//! its day late and weakly: DAY 19.9 (embeddings) → 33 by block 7 → 47–52
//! at 28–31; PLACE 30 at block 0 → 55–63 from block 7 on (chance 16.7 / 25).
//! The turn's LAST row carries far more: PLACE 88 at block 1 and 85–90
//! throughout; DAY 56–71 at blocks 0–11, ≈ 46 at 15–23, then 81 at 24 and
//! 91–94 at 28–31. Nulls hold: SHUFFLED 15–20, HEADER-ABSENT 19–24 (no leak
//! through the turn text); PARAPHRASE ("It is …") 30–45, so the binding is
//! partly to the header's wording. VALUE on the last row 100 at blocks 1–2,
//! falling to 21–48 later (copy, as predicted, then overwritten). Gate (When
//! + Where, resolved + 6 other conversations' turns, untrained K/V read):
//! 17.2 / 26.0 / 21.9 at blocks 16 / 22 / 27 without header rows, 22.9 /
//! 20.3 / 30.2 with them, i.e. all near chance (25). With distractors from
//! other days the untrained read cannot tell which turn's day to report
//! (E11's 97.9 had the resolved turns only), so the gate could not have
//! agreed with any probe; the 3-point UNINFORMATIVE margin was tighter than
//! the noise (SE ≈ 3 at n = 192). Predictions wrong: no plateau ≥ 90 on the
//! mean, no mid-depth site; the day is bound into a turn's closing row,
//! and late. For memory: a moment should keep its turn's last row (or its
//! header), and the day is readable there from block 24 on.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline, Kind, Timeline, DAYS, PLACES};

const GATE: [usize; 3] = [16, 22, 27];

/// Per turn: label set and, per block (index 0 = embeddings), MEAN and LAST features.
struct Turn { day: usize, place: usize, value: Option<String>, mean: Vec<Vec<f32>>, last: Vec<Vec<f32>> }

fn header(fmt: usize, day: usize, place: usize) -> String {
    match fmt { 0 => format!("On {}, {}.", DAYS[day], PLACES[place]), 1 => format!("It is {}, {}.", DAYS[day], PLACES[place]), _ => "Today.".into() }
}

/// Run each conversation of `t` once; per turn, features at every block.
fn turns(lm: &FrozenLm, t: &Timeline, fmt: usize, values: &[&str]) -> Vec<Turn> {
    let d = lm.model.config.model_dim.get();
    let nb = lm.model.blocks.len();
    let n_s = t.turns.iter().map(|x| x.session).max().unwrap() + 1;
    let mut out = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..t.turns.len()).filter(|&i| t.turns[i].session == s).collect();
        let (day, place) = (t.turns[idx[0]].day, t.turns[idx[0]].place);
        let mut toks = lm.encode(&format!("{}\n", header(fmt, day, place)));
        let mut spans = Vec::new();
        for &i in &idx { let tt = lm.encode(&format!("{}\n", t.turns[i].text)); spans.push((toks.len(), tt.len())); toks.extend(tt); }
        let mut hs = vec![lm.model.embed_seq(&toks)];
        lm.logits_tapped(&toks, &LmInputs::default(), &mut |_, h| hs.push(h.to_vec()));
        assert_eq!(hs.len(), nb + 1);
        for (&i, &(st, n)) in idx.iter().zip(&spans) {
            let mean = hs.iter().map(|h| { let mut m = vec![0.0f32; d]; for r in st..st + n { for (a, x) in m.iter_mut().zip(&h[r * d..(r + 1) * d]) { *a += x / n as f32; } } m }).collect();
            let last = hs.iter().map(|h| h[(st + n - 1) * d..(st + n) * d].to_vec()).collect();
            let value = values.iter().find(|v| t.turns[i].text.contains(&format!(" {v}."))).map(|v| v.to_string());
            out.push(Turn { day, place, value, mean, last });
        }
    }
    out
}

/// Ridge one-vs-rest probe: (mean, sd, W [d × k]).
struct Probe { mu: Vec<f32>, sd: Vec<f32>, w: Vec<f64>, k: usize }
fn fit(xs: &[&[f32]], ys: &[usize], k: usize) -> Probe {
    let (n, d) = (xs.len(), xs[0].len());
    let mu: Vec<f32> = (0..d).map(|j| xs.iter().map(|x| x[j]).sum::<f32>() / n as f32).collect();
    let sd: Vec<f32> = (0..d).map(|j| (xs.iter().map(|x| (x[j] - mu[j]).powi(2)).sum::<f32>() / n as f32).sqrt().max(1e-6)).collect();
    let z: Vec<Vec<f64>> = xs.iter().map(|x| (0..d).map(|j| ((x[j] - mu[j]) / sd[j]) as f64).collect()).collect();
    let mut a = vec![0.0f64; d * d];
    for r in &z { for i in 0..d { let ri = r[i]; if ri == 0.0 { continue; } for j in i..d { a[i * d + j] += ri * r[j]; } } }
    for i in 0..d { for j in 0..i { a[i * d + j] = a[j * d + i]; } }
    let lam = 0.01 * (0..d).map(|i| a[i * d + i]).sum::<f64>() / d as f64;
    for i in 0..d { a[i * d + i] += lam; }
    let mut b = vec![0.0f64; d * k];
    for (r, &y) in z.iter().zip(ys) { for i in 0..d { for c in 0..k { b[i * k + c] += r[i] * if c == y { 1.0 } else { -1.0 / (k - 1) as f64 }; } } }
    // Cholesky solve A W = B.
    let mut l = vec![0.0f64; d * d];
    for i in 0..d { for j in 0..=i {
        let s: f64 = a[i * d + j] - (0..j).map(|p| l[i * d + p] * l[j * d + p]).sum::<f64>();
        l[i * d + j] = if i == j { s.sqrt() } else { s / l[j * d + j] };
    } }
    let mut w = b;
    for c in 0..k {
        for i in 0..d { let s: f64 = w[i * k + c] - (0..i).map(|p| l[i * d + p] * w[p * k + c]).sum::<f64>(); w[i * k + c] = s / l[i * d + i]; }
        for i in (0..d).rev() { let s: f64 = w[i * k + c] - (i + 1..d).map(|p| l[p * d + i] * w[p * k + c]).sum::<f64>(); w[i * k + c] = s / l[i * d + i]; }
    }
    Probe { mu, sd, w, k }
}
fn predict(p: &Probe, x: &[f32]) -> usize {
    let d = x.len();
    (0..p.k).max_by(|&a, &b| {
        let s = |c: usize| (0..d).map(|i| ((x[i] - p.mu[i]) / p.sd[i]) as f64 * p.w[i * p.k + c]).sum::<f64>();
        s(a).total_cmp(&s(b))
    }).unwrap()
}
fn hits(p: &Probe, xs: &[&[f32]], ys: &[usize]) -> Vec<bool> { xs.iter().zip(ys).map(|(x, &y)| predict(p, x) == y).collect() }
fn feats(ts: &[Turn], b: usize, last: bool) -> Vec<&[f32]> { ts.iter().map(|t| if last { t.last[b].as_slice() } else { t.mean[b].as_slice() }).collect() }
fn pct(h: &[bool]) -> f32 { 100.0 * h.iter().filter(|&&b| b).count() as f32 / h.len().max(1) as f32 }

fn main() {
    let name = std::env::var("W1_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if std::env::var("W1_GPU").is_ok() {
        #[cfg(feature = "rocm")]
        model.upload_weights_to_device().expect("upload");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let nb = lm.model.blocks.len();
    let tag = name.rsplit('/').next().unwrap().to_string();
    let out = "benchmarks/w1_write_site";
    std::fs::create_dir_all(out).unwrap();
    println!("W1 write site, {name} ({nb} blocks)");

    let values: Vec<&str> = {
        let t = timeline(0);
        let mut v: Vec<&str> = Vec::new();
        for q in &t.questions { for c in &q.candidates { if !v.contains(&c.as_str()) { v.push(Box::leak(c.clone().into_boxed_str())); } } }
        v.retain(|c| !DAYS.contains(c) && !PLACES.contains(c));
        v
    };
    let t0 = std::time::Instant::now();
    let train: Vec<Turn> = (0..24).flat_map(|w| turns(&lm, &training_timeline(w), 0, &[])).collect();
    let dev_t: Vec<Timeline> = (0..16).map(timeline).collect();
    let test: Vec<Turn> = dev_t.iter().flat_map(|t| turns(&lm, t, 0, &values)).collect();
    let para: Vec<Turn> = dev_t.iter().flat_map(|t| turns(&lm, t, 1, &[])).collect();
    let absent: Vec<Turn> = dev_t.iter().flat_map(|t| turns(&lm, t, 2, &[])).collect();
    let per_world: Vec<usize> = dev_t.iter().map(|t| t.turns.len()).collect();
    eprintln!("features: {} train / {} test turns ({:.0}s)", train.len(), test.len(), t0.elapsed().as_secs_f32());

    let mut rng = SimpleRng::new(0x1f1);
    let mut perm: Vec<usize> = (0..train.len()).collect();
    for i in (1..perm.len()).rev() { let j = rng.below(i + 1); perm.swap(i, j); }
    let n_val_train: usize = per_world[..12].iter().sum();
    let vtrain: Vec<usize> = (0..n_val_train).filter(|&i| test[i].value.is_some()).collect();
    let vtest: Vec<usize> = (n_val_train..test.len()).filter(|&i| test[i].value.is_some()).collect();
    let vid = |s: &str| values.iter().position(|v| *v == s).unwrap();

    let mut csv = String::from("block,rho,day,place,dayplace,se,day_last,place_last,shuffled,absent,paraphrase,value_last\n");
    let mut rows: Vec<(usize, f32, f32)> = Vec::new(); // (block index, day+place, se)
    println!("block | ρ    | DAY  PLACE (mean) | last-row DAY PLACE | SHUFFLED | HEADER-ABSENT | PARAPHRASE | VALUE (last)");
    for b in 0..=nb {
        let dy: Vec<usize> = train.iter().map(|t| t.day).collect();
        let py: Vec<usize> = train.iter().map(|t| t.place).collect();
        let (pd, pp) = (fit(&feats(&train, b, false), &dy, 6), fit(&feats(&train, b, false), &py, 4));
        let (td, tp): (Vec<usize>, Vec<usize>) = (test.iter().map(|t| t.day).collect(), test.iter().map(|t| t.place).collect());
        let (hd, hp) = (hits(&pd, &feats(&test, b, false), &td), hits(&pp, &feats(&test, b, false), &tp));
        let dp: Vec<f32> = hd.iter().zip(&hp).map(|(a, c)| 50.0 * (*a as u8 + *c as u8) as f32).collect();
        let m = dp.iter().sum::<f32>() / dp.len() as f32;
        let mut brng = SimpleRng::new(0xb00 + b as u64);
        let bs: Vec<f32> = (0..200).map(|_| (0..dp.len()).map(|_| dp[brng.below(dp.len())]).sum::<f32>() / dp.len() as f32).collect();
        let se = (bs.iter().map(|x| (x - m).powi(2)).sum::<f32>() / 199.0).sqrt();
        let (ld, lp) = (fit(&feats(&train, b, true), &dy, 6), fit(&feats(&train, b, true), &py, 4));
        let (hld, hlp) = (pct(&hits(&ld, &feats(&test, b, true), &td)), pct(&hits(&lp, &feats(&test, b, true), &tp)));
        let sdy: Vec<usize> = perm.iter().map(|&i| dy[i]).collect();
        let sh = pct(&hits(&fit(&feats(&train, b, false), &sdy, 6), &feats(&test, b, false), &td));
        let ab = (pct(&hits(&pd, &feats(&absent, b, false), &td)) + pct(&hits(&pp, &feats(&absent, b, false), &tp))) / 2.0;
        let pa = (pct(&hits(&pd, &feats(&para, b, false), &td)) + pct(&hits(&pp, &feats(&para, b, false), &tp))) / 2.0;
        let vx: Vec<&[f32]> = vtrain.iter().map(|&i| test[i].last[b].as_slice()).collect();
        let vy: Vec<usize> = vtrain.iter().map(|&i| vid(test[i].value.as_deref().unwrap())).collect();
        let vp = fit(&vx, &vy, values.len());
        let va = pct(&hits(&vp, &vtest.iter().map(|&i| test[i].last[b].as_slice()).collect::<Vec<_>>(), &vtest.iter().map(|&i| vid(test[i].value.as_deref().unwrap())).collect::<Vec<_>>()));
        let rho = b as f32 / nb as f32; // b = 0 embeddings; b ≥ 1 after block b − 1: (l + 1)/L
        println!("{:5} | {rho:.2} | {:5.1} {:5.1}       | {hld:5.1} {hlp:5.1}       | {sh:5.1}    | {ab:5.1}         | {pa:5.1}      | {va:5.1}", b as i64 - 1, pct(&hd), pct(&hp));
        csv += &format!("{},{rho:.3},{:.2},{:.2},{m:.2},{se:.2},{hld:.2},{hlp:.2},{sh:.2},{ab:.2},{pa:.2},{va:.2}\n", b as i64 - 1, pct(&hd), pct(&hp));
        rows.push((b, m, se));
    }
    std::fs::write(format!("{out}/curve_{tag}.csv"), csv).unwrap();
    let (bb, bm, bse) = rows.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    let site = rows.iter().find(|r| r.1 >= bm - bse).unwrap().0 as i64 - 1; // block index, −1 = embeddings
    println!("best block {} (DAY+PLACE {bm:.1} ± {bse:.1}); WRITE SITE block {site} (ρ {:.2})", bb as i64 - 1, (site + 1) as f32 / nb as f32);

    // Acceptance gate: real recall at three spread blocks.
    let none = LmInputs::default();
    let score = |inp: &LmInputs, q: &str, cands: &[String]| -> Vec<f32> {
        let prompt = lm.encode(&format!("Q: {q}\nA:"));
        let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
        lm.score(&prompt, &conts, inp)
    };
    let mut rec = Vec::new();
    for &l in &GATE {
        let read = MomentKvRead::from_model(&lm.model, l);
        let (mut right, mut right_h, mut n) = (0, 0, 0);
        let mut grng = SimpleRng::new(0x6a7e);
        for t in &dev_t {
            let ms = modgrad_lm_memory_bench::moment_read::world(&lm, l, t.clone());
            for q in t.questions.iter().filter(|q| matches!(q.kind, Kind::When | Kind::Where)) {
                let sess: Vec<usize> = q.resolved.iter().map(|&i| t.turns[i].session).collect();
                let mut mem = q.resolved.clone();
                while mem.len() < q.resolved.len() + 6 { let j = grng.below(t.turns.len()); if !sess.contains(&t.turns[j].session) && !mem.contains(&j) { mem.push(j); } }
                let d = lm.model.config.model_dim.get();
                let strip = |i: usize| -> Vec<f32> {
                    let hn = lm.encode(&format!("{}\n", header(0, t.turns[i].day, t.turns[i].place))).len();
                    ms.moments[i].rows[hn * d..].to_vec()
                };
                let rows: Vec<f32> = mem.iter().flat_map(|&i| strip(i)).collect();
                let rows_h: Vec<f32> = mem.iter().flat_map(|&i| ms.moments[i].rows.clone()).collect();
                let prior = score(&none, &q.text, &q.candidates);
                let cal = |inp: LmInputs| { let s = score(&inp, &q.text, &q.candidates); (1..4).all(|k| s[0] - prior[0] > s[k] - prior[k]) };
                right += cal(LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() }) as usize;
                right_h += cal(LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows_h))), ..Default::default() }) as usize;
                n += 1;
            }
        }
        let (a, ah) = (100.0 * right as f32 / n as f32, 100.0 * right_h as f32 / n as f32);
        println!("gate: K/V read from block {l}: When+Where {a:.1} without header rows | {ah:.1} with ({n} questions)");
        rec.push(a);
    }
    let best = rec.iter().copied().fold(f32::MIN, f32::max);
    let nearest = (0..3).min_by_key(|&i| (GATE[i] as i64 - site).abs()).unwrap();
    let spread = best - rec.iter().copied().fold(f32::MAX, f32::min);
    let verdict = if spread < 3.0 { "UNINFORMATIVE" } else if rec[nearest] >= best - 2.0 { "PASS" } else { "FAIL" };
    println!("GATE: {verdict} (write site {site} → nearest gate block {}; recall {:?})", GATE[nearest], rec);
}
