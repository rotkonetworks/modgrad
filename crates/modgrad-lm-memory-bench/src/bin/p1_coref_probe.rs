//! P1 (ctm-lm.md §13): is the context in the stored moment at all? For a
//! pronoun turn ("She has taken up judo." after "I ran into Ansel …",
//! later "… Corin came over." / "She has taken up chess."), can a linear
//! readout of the turn's stored states tell which of the two people "she"
//! is? E10 found the trained read couldn't use it; this decides whether
//! the information is there (then the read is the bottleneck) or not (then
//! we store the wrong thing).
//!   cargo run --release -p modgrad-lm-memory-bench --bin p1_coref_probe
//!
//! PRE-REGISTERED (written 2026-10-17, before the first run):
//! - SmolLM2-360M frozen. Feature of a fact turn at layer ℓ: (a) the mean of
//!   the turn's own rows, (b) the "She" row, both from its live
//!   conversation (as E10 stores them). Candidate person: the layer-ℓ mean
//!   state of the name's tokens in "This is <name>.".
//! - Probe: ridge map feature → person state (λ chosen on a 20% validation
//!   split of the training pairs), scored by cosine: right if the referent's
//!   state is closer than the other person's (chance 50%). Also reported
//!   unmapped (raw cosine).
//! - Training: 300 conversations, synthetic names, hobbies not in E10.
//!   Test: E10's pronoun items, worlds 0–39 (240 turns). (Fixed before any
//!   result: the first build's de-duplication dropped pairs, leaving 116.)
//! - Control ALONE: the same turns taken with only their header (no
//!   introductions); must be near 50%, or the probe reads something other
//!   than context.
//! - Primary cell: layer 22, mean feature, mapped (what E10 stored).
//!   PRESENT if ≥ 75% with ALONE ≤ 60%; ABSENT if ≤ 60%; else WEAK.
//!   Layers 8 / 16 / 28 and the "She" row are exploratory.
//! - Prediction: PRESENT at 22 (attention from "She" to the last-named
//!   person is the model's own coreference), so E10's read is the
//!   bottleneck.
//!
//! RESULT (2026-10-17, 240 test turns): WEAK. Primary (layer 22, mean,
//! mapped) 63.8, ALONE 46.2. Exploratory: the "She" row 69.6 / 73.8 / 76.7 /
//! 68.8 at layers 8 / 16 / 22 / 28; mean 67.5 / 59.6 / 63.8 / 69.2; raw
//! (unmapped) ≈ 50 everywhere; ALONE 46–52 everywhere. The referent is
//! partly in the stored states (best in the pronoun's own row at 22), and
//! E10's read, which was handed those rows, got 48: the read (never trained
//! on pronouns) is a bottleneck, not only the storage.

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::synthetic_name;
use modgrad_lm_memory_bench::contextual::{contextual, CKind};
use modgrad_lm_memory_bench::moment_read::header;
use modgrad_lm_memory::moments::capture_session;
use modgrad_lm_memory::FrozenLm;

const LAYERS: [usize; 4] = [8, 16, 22, 28];
const PRIMARY: usize = 22;
const TRAIN_HOBBIES: &[&str] = &["surfing", "cycling", "boxing", "dancing", "golf", "hiking", "skating", "bowling", "origami", "kayaking"];
const FILLER: &str = "The tram was packed this morning.";

/// One pronoun fact: the conversation, the index of its fact turn, who it
/// is about (0 = first-introduced, 1 = second), and both names.
struct Item { header: String, turns: Vec<String>, fact: usize, who: usize, names: [String; 2] }

fn pair_items(header: String, p: &str, q: &str, h0: &str, h1: &str, filler: &str) -> [Item; 2] {
    let turns = vec![format!("I ran into {p} at the market."), format!("She has taken up {h0}."), filler.to_string(),
                     format!("Later {q} came over."), format!("She has taken up {h1}.")];
    let names = [p.to_string(), q.to_string()];
    [Item { header: header.clone(), turns: turns.clone(), fact: 1, who: 0, names: names.clone() },
     Item { header, turns, fact: 4, who: 1, names }]
}

/// (mean of the turn's rows, its first row) at `layer`, in context or alone.
fn features(lm: &FrozenLm, it: &Item, layer: usize, alone: bool) -> (Vec<f32>, Vec<f32>) {
    let d = lm.model.config.model_dim.get();
    let hn = lm.encode(&format!("{}\n", it.header)).len();
    let m = if alone { capture_session(lm, layer, &it.header, &it.turns[it.fact..=it.fact]).remove(0) }
            else { capture_session(lm, layer, &it.header, &it.turns).remove(it.fact) };
    let own = &m.rows[hn * d..];
    let n = own.len() / d;
    let mean: Vec<f32> = (0..d).map(|j| (0..n).map(|r| own[r * d + j]).sum::<f32>() / n as f32).collect();
    (mean, own[..d].to_vec())
}

fn person(lm: &FrozenLm, name: &str, layer: usize) -> Vec<f32> {
    let d = lm.model.config.model_dim.get();
    let full = lm.encode(&format!("This is {name}."));
    let pre = lm.encode("This is").len();
    let h = lm.token_hidden(&full, layer);
    let span = pre..full.len() - 1;
    let n = span.len().max(1);
    (0..d).map(|j| span.clone().map(|r| h[r * d + j]).sum::<f32>() / n as f32).collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let (ab, aa, bb) = a.iter().zip(b).fold((0.0, 0.0, 0.0), |(s, x, y), (p, q)| (s + p * q, x + p * p, y + q * q));
    ab / (aa.sqrt() * bb.sqrt()).max(1e-12)
}

/// Ridge regression Y ≈ X M (rows are samples), solved by Cholesky in f64.
fn ridge(x: &[Vec<f32>], y: &[Vec<f32>], lambda: f64) -> Vec<f64> {
    let d = x[0].len();
    let mut a = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d * d];
    for (xi, yi) in x.iter().zip(y) {
        for i in 0..d {
            let xv = xi[i] as f64;
            for j in 0..d { a[i * d + j] += xv * xi[j] as f64; b[i * d + j] += xv * yi[j] as f64; }
        }
    }
    let tr: f64 = (0..d).map(|i| a[i * d + i]).sum::<f64>() / d as f64;
    for i in 0..d { a[i * d + i] += lambda * tr; }
    // Cholesky A = L Lᵀ (in place, lower).
    for j in 0..d {
        let mut s = a[j * d + j];
        for k in 0..j { s -= a[j * d + k] * a[j * d + k]; }
        let l = s.max(1e-12).sqrt();
        a[j * d + j] = l;
        for i in j + 1..d {
            let mut s = a[i * d + j];
            for k in 0..j { s -= a[i * d + k] * a[j * d + k]; }
            a[i * d + j] = s / l;
        }
    }
    // Solve L Lᵀ M = B, column by column of B.
    let mut m = vec![0.0f64; d * d];
    for c in 0..d {
        let mut z = vec![0.0f64; d];
        for i in 0..d { let mut s = b[i * d + c]; for k in 0..i { s -= a[i * d + k] * z[k]; } z[i] = s / a[i * d + i]; }
        for i in (0..d).rev() { let mut s = z[i]; for k in i + 1..d { s -= a[k * d + i] * m[k * d + c]; } m[i * d + c] = s / a[i * d + i]; }
    }
    m
}

fn apply(m: &[f64], x: &[f32]) -> Vec<f32> {
    let d = x.len();
    (0..d).map(|j| (0..d).map(|i| x[i] as f64 * m[i * d + j]).sum::<f64>() as f32).collect()
}

/// Share of items whose referent is the closer candidate.
fn acc(pred: &[Vec<f32>], cands: &[[Vec<f32>; 2]], who: &[usize]) -> f32 {
    pred.iter().zip(cands).zip(who).filter(|((p, c), w)| cos(p, &c[**w]) > cos(p, &c[1 - **w])).count() as f32 / pred.len() as f32
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family(&snap, 2048, None).unwrap(), tok, name: name.into() };

    let mut rng = SimpleRng::new(0x9_0BE);
    let mut train: Vec<Item> = Vec::new();
    for i in 0..300 {
        let (p, q) = loop { let (p, q) = (synthetic_name(&mut rng), synthetic_name(&mut rng)); if p != q { break (p, q); } };
        let (a, b) = loop { let (a, b) = (rng.below(TRAIN_HOBBIES.len()), rng.below(TRAIN_HOBBIES.len())); if a != b { break (a, b); } };
        train.extend(pair_items(header(i % 6, rng.below(4)), &p, &q, TRAIN_HOBBIES[a], TRAIN_HOBBIES[b], FILLER));
    }
    let mut test: Vec<Item> = Vec::new();
    for w in 0..40 {
        let c = contextual(w);
        // Each pair asks two questions over the same two fact turns; take
        // the pair once.
        for q in c.questions.iter().filter(|q| q.kind == CKind::Pronoun).step_by(2) {
            let (a, b) = (q.fact_turns[0], q.fact_turns[1]);
            let s = c.turns[a].session;
            let conv: Vec<String> = c.turns.iter().filter(|t| t.session == s).map(|t| t.text.clone()).collect();
            let who = |t: &str| t.split_whitespace().find(|x| x.chars().next().is_some_and(char::is_uppercase) && *x != "I" && *x != "Later").unwrap().to_string();
            let (p, q2) = (who(&conv[0]), who(&conv[3]));
            let h = header(c.turns[a].day, c.turns[a].place);
            let fa = conv.iter().position(|t| *t == c.turns[a].text).unwrap();
            let fb = conv.iter().rposition(|t| *t == c.turns[b].text).unwrap();
            test.push(Item { header: h.clone(), turns: conv.clone(), fact: fa, who: 0, names: [p.clone(), q2.clone()] });
            test.push(Item { header: h, turns: conv, fact: fb, who: 1, names: [p, q2] });
        }
    }
    eprintln!("{} training, {} test turns", train.len(), test.len());

    println!("P1 coreference probe, {name}: is who \"she\" is decodable from a pronoun turn's stored states? (chance 50)");
    println!("{:>6} {:>8} {:>10} {:>10} {:>10} {:>12}", "layer", "feature", "mapped", "raw", "ALONE", "λ");
    let mut primary = (0.0, 0.0);
    for &layer in &LAYERS {
        let cands = |items: &[Item]| -> Vec<[Vec<f32>; 2]> { items.iter().map(|it| [person(&lm, &it.names[0], layer), person(&lm, &it.names[1], layer)]).collect() };
        let (ctr, cte) = (cands(&train), cands(&test));
        let ftr: Vec<(Vec<f32>, Vec<f32>)> = train.iter().map(|it| features(&lm, it, layer, false)).collect();
        let fte: Vec<(Vec<f32>, Vec<f32>)> = test.iter().map(|it| features(&lm, it, layer, false)).collect();
        let fal: Vec<(Vec<f32>, Vec<f32>)> = test.iter().map(|it| features(&lm, it, layer, true)).collect();
        let who_tr: Vec<usize> = train.iter().map(|i| i.who).collect();
        let who_te: Vec<usize> = test.iter().map(|i| i.who).collect();
        let ytr: Vec<Vec<f32>> = train.iter().zip(&ctr).map(|(it, c)| c[it.who].clone()).collect();
        for (fi, fname) in ["mean", "She"].iter().enumerate() {
            let pick = |f: &[(Vec<f32>, Vec<f32>)]| -> Vec<Vec<f32>> { f.iter().map(|x| if fi == 0 { x.0.clone() } else { x.1.clone() }).collect() };
            let (xtr, xte, xal) = (pick(&ftr), pick(&fte), pick(&fal));
            // λ on a validation split.
            let cut = xtr.len() * 4 / 5;
            let mut best = (f32::NEG_INFINITY, 1.0);
            for lam in [1e-3, 1e-2, 1e-1, 1.0] {
                let m = ridge(&xtr[..cut], &ytr[..cut], lam);
                let a = acc(&xtr[cut..].iter().map(|x| apply(&m, x)).collect::<Vec<_>>(), &ctr[cut..], &who_tr[cut..]);
                if a > best.0 { best = (a, lam); }
            }
            let m = ridge(&xtr, &ytr, best.1);
            let mapped = acc(&xte.iter().map(|x| apply(&m, x)).collect::<Vec<_>>(), &cte, &who_te);
            let raw = acc(&xte, &cte, &who_te);
            let alone = acc(&xal.iter().map(|x| apply(&m, x)).collect::<Vec<_>>(), &cte, &who_te);
            println!("{layer:>6} {fname:>8} {:>10.1} {:>10.1} {:>10.1} {:>12}", mapped * 100.0, raw * 100.0, alone * 100.0, best.1);
            if layer == PRIMARY && fi == 0 { primary = (mapped, alone); }
        }
    }
    let (m, a) = primary;
    let verdict = if m >= 0.75 && a <= 0.60 { "PRESENT" } else if m <= 0.60 { "ABSENT" } else { "WEAK" };
    println!("primary (layer {PRIMARY}, mean, mapped): {:.1}, ALONE {:.1} → {verdict}", m * 100.0, a * 100.0);
}
