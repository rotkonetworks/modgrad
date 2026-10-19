//! J2 (ctm-lm.md §15): is a recalled memory *felt*, i.e. in the model's
//! workspace at recall, the way the workspace paper (Gurnee, Sofroniew,
//! Lindsey 2026) defines it? J0c: a value just read is not in 360M's
//! J-space at write time, which the paper's selectivity (§3.5) predicts:
//! content enters the J-space when a task asks for it. So the test lives at
//! the question, with memory injected three ways.
//!   cargo run --release -p modgrad-lm-memory-bench --bin j2_felt
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16; J after each block from J0b (benchmarks/j0b_band/
//!   jac_all_SmolLM2-360M.bin, target = final-layer cotangents, not the
//!   paper's penultimate layer). J-lens of token t at block b: u_tᵀ J_b h;
//!   logit lens u_tᵀ h (both uncentred, as J0c); its h-space direction
//!   v_t = J_bᵀ u_t. Band = blocks 26–29 (J0b's content blocks).
//! - Conditions at the question (prompt "Q: {q}\nA:", E11's): NONE; NOTES
//!   (the resolved turns, stamped, as "Notes: …\n" before the prompt);
//!   KV (E11's trained moment K/V read, benchmarks/e11_kv_read/
//!   read_seed0.bin, over the resolved turns' block-22 moments, raw rows);
//!   KV-UNTRAINED (`MomentKvRead::from_model(22)`, reported). FELT is judged
//!   on KV, the production read.
//! - Items: E8 dev worlds 0–15. PLAIN = all questions. FLEX = questions on
//!   a city ("Which city" → "Which country") or a car ("What make of car" →
//!   "Which country's car"): the remembered value is an argument to a map
//!   it was never stored with. Candidates: the gold value's country, then
//!   the distractors' countries that differ from it and each other, filled
//!   from the remaining countries in list order (Lisbon and Porto are both
//!   Portugal; no duplicate options). Gold and the swap partner must have
//!   distinct first tokens, else the item is dropped (counted).
//! - §0 motor check (paper §4.1), 16 WikiText paragraphs not used for J
//!   (the next 16 of ≥ 128 tokens), rows 16–127: per block 20–30, J-lens and
//!   logit-lens next-token top-1, excess kurtosis of the J-lens readout;
//!   model top-1. MOTOR ONSET = first block whose J-lens top-1 ≥ 0.8 × the
//!   model's. Diagnostic only; F1 below is protected by the logit-lens gap.
//! - F1 REPORTABLE (per condition): on FLEX, at the last prompt row, the
//!   remembered value's first token (the city or make, which is NOT the next
//!   token) in the J-lens top 10 at some band block, share ≥ 50, ≥ NONE +
//!   30 and ≥ that block's logit lens + 20. PLAIN (gold value is the next
//!   token, so motor-confounded) is reported, not judged.
//! - F2 CAUSAL (per condition, FLEX items whose country the condition gets
//!   right: gold-country first-token logit > partner's): at each band block,
//!   on the question rows only (never notes or memory rows), swap h's
//!   coordinates on {v_value, v_partner} (2×2 Gram inverse) where partner =
//!   the first distractor value whose country is a candidate. Flip = the
//!   partner's country first-token logit now exceeds gold's. Controls: (a)
//!   the same swap for two random vocabulary tokens (fixed seed, per item);
//!   (b) the same swap on {u_value, u_partner} (logit lens, no J). CAUSAL
//!   if J-swap flips ≥ 50%, (a) ≤ 10%, and J-swap ≥ (b) + 20. A ×4 swap is
//!   reported, not judged.
//! - F3 FLEXIBLE: FLEX 4-way accuracy (sum log-prob of " {country}", raw).
//!   VOID if NOTES < NONE + 20 (the model lacks the map). KV FLEXIBLE if
//!   ≥ NOTES − 10 and ≥ NONE + 20.
//! - F4 PROVENANCE: on PLAIN, last prompt row, band blocks, each token's
//!   J-lens score z-scored over the vocabulary, mean over blocks and list.
//!   OWN: remember remembered recall earlier told mentioned said heard met
//!   yesterday. PAGE: notes note text document written wrote read page file
//!   according. (Leading space; a word whose first token is shared with
//!   another word is dropped, printed.) OWN-FELT if KV's OWN − PAGE exceeds
//!   both NOTES's and NONE's, each paired 95% bootstrap CI (1000) above 0.
//! - FELT if KV passes F1, F2, F3 (not void) and F4.
//! - Predictions: motor onset ≈ 29. F1 FLEX: NOTES 55, KV 45, NONE 3, logit
//!   lens ≤ 15 → NOTES yes, KV borderline no. F2: J-swap 40%, (a) 2%, (b)
//!   15% → no (360M two-hop is weak: J0b answers 47%). F3: NONE 35, NOTES
//!   60, KV 55 → KV FLEXIBLE yes. F4: KV ≈ NONE, NOTES lower (it reads
//!   "Notes") → no. FELT: NO at 360M; the paper (§9.1) leaves workspace at
//!   small scale open, so a 3B run follows the write-site calibration.
//!
//! RESULT (2026-10-19): FELT (KV): NO — F1 NO | F2 NO | F3 YES | F4 NO
//! (same for KV-UNTRAINED; NOTES F1 NO, F2 NO, F3 YES). §0: motor onset
//! block 30; at 360M the J-lens and logit lens agree on the next token at
//! every block 20–30 (within 1.3 points) and the readout kurtosis is ≤ 1.2.
//! F1 (FLEX, the unsaid city/make at the question's last row, J / logit):
//! KV 34/28 at 27, 55/55 at 29; NOTES 16/37, 24/54; KV-UNTRAINED 23/36,
//! 44/50; NONE 0. The value does surface late, with moments more than with
//! notes in the J-lens (55 vs 24 at block 29), but the logit lens sees it as
//! well, so it is not a J-space-specific (workspace) code at this scale. F2
//! (FLEX items answered right): J-swap flips KV 17.2% (×4 20.7), NOTES 7.8
//! (12.9), KV-UNTRAINED 12.0 (27.4); random pair ≤ 1.7; logit-lens swap
//! 3.4–7.8 — a small causal effect, J > logit-lens > random, twice as large
//! through moments as through notes, far from 50. F3: country 4-way NONE
//! 25.0, NOTES 82.0, KV 75.0, KV-UNTRAINED 77.3: a remembered city is used
//! as an argument. F4: OWN − PAGE z ≈ +0.34 in every condition (KV − NONE
//! +0.007): no provenance signal. Predictions: motor ≈ 29 (30); F1 NOTES 55
//! / KV 45 (24 / 55 J at 29, but no J > logit gap); F2 40% (17); F3 35 / 60
//! / 55 (25 / 82 / 75); F4 no (no); FELT no (no).

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::moment_read::{world, World};
use modgrad_lm_memory_bench::timeline::{timeline, Question};
use modgrad_transformer::lens::token_cotangent;
use modgrad_transformer::seq::gemm_nt;
use modgrad_transformer::tensor::WeightView;

const BAND: [usize; 4] = [26, 27, 28, 29];
const LAYER: usize = 22;
const WORLDS: usize = 16;

const CITY: [(&str, &str); 10] = [("Lisbon", "Portugal"), ("Osaka", "Japan"), ("Nairobi", "Kenya"), ("Tallinn", "Estonia"), ("Bishkek", "Kyrgyzstan"),
    ("Quito", "Ecuador"), ("Bergen", "Norway"), ("Hanoi", "Vietnam"), ("Porto", "Portugal"), ("Adelaide", "Australia")];
const CAR: [(&str, &str); 10] = [("Volvo", "Sweden"), ("Subaru", "Japan"), ("Fiat", "Italy"), ("Skoda", "Czechia"), ("Mazda", "Japan"),
    ("Peugeot", "France"), ("Kia", "Korea"), ("Saab", "Sweden"), ("Lancia", "Italy"), ("Dacia", "Romania")];
const OWN: [&str; 10] = ["remember", "remembered", "recall", "earlier", "told", "mentioned", "said", "heard", "met", "yesterday"];
const PAGE: [&str; 10] = ["notes", "note", "text", "document", "written", "wrote", "read", "page", "file", "according"];

#[derive(Clone, Copy, PartialEq)]
enum Cond { None, Notes, Kv, KvUntrained }
const CONDS: [Cond; 4] = [Cond::None, Cond::Notes, Cond::Kv, Cond::KvUntrained];
fn cname(c: Cond) -> &'static str { match c { Cond::None => "NONE", Cond::Notes => "NOTES", Cond::Kv => "KV", Cond::KvUntrained => "KV-UNTRAINED" } }

/// One question with its memory.
struct Item { q: Question, notes: String, rows: Vec<f32> }
/// A FLEX item: the country question, candidates (gold first), the value and its swap partner.
struct Flex { item: usize, text: String, cands: Vec<String>, value: String, partner: String, partner_country: String }

struct Lens { d: usize, vocab: usize, u: Vec<f32>, jacs: Vec<Vec<f32>> }
impl Lens {
    fn scores(&self, g: &[f32]) -> Vec<f32> { let mut s = vec![0.0; self.vocab]; gemm_nt(g, WeightView::F32(&self.u), &mut s, 1, self.d, self.vocab); s }
    fn jt(&self, b: usize, h: &[f32]) -> Vec<f32> { (0..self.d).map(|i| self.jacs[b][i * self.d..(i + 1) * self.d].iter().zip(h).map(|(a, x)| a * x).sum()).collect() }
    fn j(&self, b: usize, h: &[f32]) -> Vec<f32> { self.scores(&self.jt(b, h)) }
    fn ut(&self, t: usize) -> &[f32] { &self.u[t * self.d..(t + 1) * self.d] }
    /// h-space direction of token t's J-lens coordinate at block b: J_bᵀ u_t.
    fn v(&self, b: usize, t: usize) -> Vec<f32> {
        let (d, u) = (self.d, self.ut(t));
        let mut v = vec![0.0f32; d];
        for i in 0..d { let ui = u[i]; for (vj, a) in v.iter_mut().zip(&self.jacs[b][i * d..(i + 1) * d]) { *vj += a * ui; } }
        v
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
/// Swap h's coordinates on span{a, b}: h += α·[a b] G⁻¹ (swap(c) − c), c = [a·h, b·h].
fn swap(h: &mut [f32], a: &[f32], b: &[f32], alpha: f32) {
    let (g11, g12, g22) = (dot(a, a), dot(a, b), dot(b, b));
    let det = g11 * g22 - g12 * g12;
    if det.abs() < 1e-12 { return; }
    let (ca, cb) = (dot(a, h), dot(b, h));
    let (ra, rb) = (cb - ca, ca - cb);
    let (xa, xb) = ((g22 * ra - g12 * rb) / det, (g11 * rb - g12 * ra) / det);
    for ((x, p), q) in h.iter_mut().zip(a).zip(b) { *x += alpha * (xa * p + xb * q); }
}
fn rank(s: &[f32], t: usize) -> usize { s.iter().filter(|&&x| x > s[t]).count() }
fn zscore(s: &[f32], t: usize) -> f32 {
    let n = s.len() as f32;
    let m = s.iter().sum::<f32>() / n;
    let sd = (s.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n).sqrt();
    (s[t] - m) / sd
}
fn pct(a: usize, n: usize) -> f32 { 100.0 * a as f32 / n.max(1) as f32 }

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let (d, vocab) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get());
    let nb = lm.model.blocks.len();
    let jacs: Vec<Vec<f32>> = bincode::deserialize(&std::fs::read(std::env::var("J2_JAC").unwrap_or_else(|_| "benchmarks/j0b_band/jac_all_SmolLM2-360M.bin".into())).expect("J0b's J")).expect("decode");
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let lens = Lens { d, vocab, u, jacs };
    let first = |w: &str| lm.encode(&format!(" {w}"))[0] as usize;
    let (_, kv): (String, MomentKvRead) = bincode::deserialize(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode read");
    let kv0 = MomentKvRead::from_model(&lm.model, LAYER);
    let none = LmInputs::default();
    println!("J2 felt recall, {name}; J from J0b; band {BAND:?}; moments after block {LAYER}");

    // §0 motor check.
    {
        let text = std::fs::read_to_string("/home/alice/data/wikitext/paragraphs.txt").expect("WikiText paragraphs");
        let prompts: Vec<Vec<u32>> = text.lines().map(|l| lm.encode(l)).filter(|t| t.len() >= 128).skip(16).take(16).map(|mut t| { t.truncate(128); t }).collect();
        let blocks: Vec<usize> = (20..=30).collect();
        let (mut jt1, mut lt1, mut kurt, mut mt1, mut n) = (vec![0usize; blocks.len()], vec![0usize; blocks.len()], vec![0.0f64; blocks.len()], 0usize, 0usize);
        for p in &prompts {
            let mut hs: Vec<Vec<f32>> = vec![Vec::new(); nb];
            lm.logits_tapped(p, &none, &mut |i, h| hs[i] = h.to_vec());
            let rows: Vec<usize> = (16..p.len() - 1).collect();
            let (logits, _) = lm.model.logits_rows(&hs[nb - 1], &rows);
            for (k, &r) in rows.iter().enumerate() {
                let next = p[r + 1] as usize;
                let lr = &logits[k * vocab..(k + 1) * vocab];
                mt1 += (rank(lr, next) == 0) as usize;
                n += 1;
                for (bi, &b) in blocks.iter().enumerate() {
                    let h = &hs[b][r * d..(r + 1) * d];
                    let sj = lens.j(b, h);
                    jt1[bi] += (rank(&sj, next) == 0) as usize;
                    lt1[bi] += (rank(&lens.scores(h), next) == 0) as usize;
                    let m = sj.iter().map(|&x| x as f64).sum::<f64>() / vocab as f64;
                    let v2 = sj.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / vocab as f64;
                    let v4 = sj.iter().map(|&x| (x as f64 - m).powi(4)).sum::<f64>() / vocab as f64;
                    kurt[bi] += v4 / (v2 * v2) - 3.0;
                }
            }
        }
        let model = pct(mt1, n);
        println!("§0 motor check ({n} WikiText rows): model next-token top-1 {model:.1}");
        let mut onset = None;
        for (bi, &b) in blocks.iter().enumerate() {
            let j = pct(jt1[bi], n);
            println!("  block {b:2} (ρ {:.2}): J-lens top-1 {j:5.1} | logit lens {:5.1} | J-readout kurtosis {:7.1}", (b + 1) as f32 / nb as f32, pct(lt1[bi], n), kurt[bi] / n as f64);
            if onset.is_none() && j >= 0.8 * model { onset = Some(b); }
        }
        println!("  MOTOR ONSET: {}", onset.map_or("none in 20–30".into(), |b| format!("block {b}")));
    }

    // Items.
    let mut worlds: Vec<World> = Vec::new();
    let mut items: Vec<Item> = Vec::new();
    for wi in 0..WORLDS {
        let w = world(&lm, LAYER, timeline(wi));
        for q in &w.t.questions {
            let notes = format!("Notes: {}\n", q.resolved.iter().map(|&i| w.t.turns[i].stamped()).collect::<Vec<_>>().join(" "));
            let rows = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            items.push(Item { q: q.clone(), notes, rows });
        }
        worlds.push(w);
    }
    let mut flex: Vec<Flex> = Vec::new();
    let mut dropped = 0;
    for (ii, it) in items.iter().enumerate() {
        let (map, text): (&[(&str, &str)], String) = if it.q.text.contains("Which city") { (&CITY, it.q.text.replace("Which city", "Which country")) }
            else if it.q.text.contains("What make of car") { (&CAR, it.q.text.replace("What make of car", "Which country's car")) } else { continue };
        let country = |v: &str| map.iter().find(|(k, _)| *k == v).map(|(_, c)| c.to_string());
        let Some(gold) = country(&it.q.candidates[0]) else { continue };
        let mut cands = vec![gold.clone()];
        let mut partner = None;
        for v in &it.q.candidates[1..] {
            if let Some(c) = country(v) { if !cands.contains(&c) { cands.push(c.clone()); if partner.is_none() { partner = Some((v.clone(), c)); } } }
        }
        for (_, c) in map { if cands.len() >= 4 { break; } if !cands.contains(&c.to_string()) { cands.push(c.to_string()); } }
        let Some((pv, pc)) = partner else { dropped += 1; continue };
        if first(&gold) == first(&pc) || first(&it.q.candidates[0]) == first(&pv) { dropped += 1; continue; }
        flex.push(Flex { item: ii, text, cands, value: it.q.candidates[0].clone(), partner: pv, partner_country: pc });
    }
    println!("items: PLAIN {} | FLEX {} ({} dropped)", items.len(), flex.len(), dropped);

    let inputs = |c: Cond, it: &Item| -> LmInputs {
        match c {
            Cond::None | Cond::Notes => LmInputs::default(),
            Cond::Kv => LmInputs { kv_prefix: Some(Arc::new(kv.prepare(&it.rows))), ..Default::default() },
            Cond::KvUntrained => LmInputs { kv_prefix: Some(Arc::new(kv0.prepare(&it.rows))), ..Default::default() },
        }
    };
    let toks = |c: Cond, it: &Item, q: &str| -> (Vec<u32>, usize) {
        let p = lm.encode(&format!("Q: {q}\nA:"));
        let qn = p.len();
        if c == Cond::Notes { let mut t = lm.encode(&it.notes); t.extend(p); (t, qn) } else { (p, qn) }
    };
    let last_rows = |c: Cond, it: &Item, q: &str| -> (Vec<Vec<f32>>, Vec<f32>) {
        let (t, _) = toks(c, it, q);
        let n = t.len();
        let mut hs = vec![Vec::new(); nb];
        let logits = lm.logits_tapped(&t, &inputs(c, it), &mut |i, h| hs[i] = h[(n - 1) * d..n * d].to_vec());
        (hs, logits)
    };

    // F1 on PLAIN (reported) and FLEX (judged); F3 accuracy; F4.
    let own: Vec<usize> = OWN.iter().map(|w| first(w)).collect();
    let page: Vec<usize> = PAGE.iter().map(|w| first(w)).collect();
    // A word's first token must be its own: unique in its list, absent from the other.
    let keep = |l: &[usize], o: &[usize]| -> Vec<usize> { l.iter().copied().filter(|t| l.iter().filter(|x| *x == t).count() == 1 && !o.contains(t)).collect() };
    let (own_k, page_k) = (keep(&own, &page), keep(&page, &own));
    let dropped_words: Vec<&str> = OWN.iter().zip(&own).filter(|(_, t)| !own_k.contains(t)).map(|(w, _)| *w)
        .chain(PAGE.iter().zip(&page).filter(|(_, t)| !page_k.contains(t)).map(|(w, _)| *w)).collect();
    println!("F4 lists: OWN {} tokens, PAGE {} tokens; dropped {:?}", own_k.len(), page_k.len(), dropped_words);

    let show: Vec<usize> = (22..=30).collect();
    let mut f1_ok = [false; 4];
    let mut f4: Vec<Vec<f32>> = vec![Vec::new(); 4];
    let mut f3 = [0usize; 4];
    let mut none_fj: Vec<f32> = Vec::new();
    for (ci, &c) in CONDS.iter().enumerate() {
        // PLAIN: gold (the next token) in the top 10; F4 provenance.
        let (mut pj, mut pl) = (vec![0usize; show.len()], vec![0usize; show.len()]);
        let mut right = 0;
        for it in &items {
            let (hs, logits) = last_rows(c, it, &it.q.text);
            let g = first(&it.q.candidates[0]);
            right += it.q.candidates[1..].iter().all(|x| logits[g] > logits[first(x)]) as usize;
            for (bi, &b) in show.iter().enumerate() {
                pj[bi] += (rank(&lens.j(b, &hs[b]), g) < 10) as usize;
                pl[bi] += (rank(&lens.scores(&hs[b]), g) < 10) as usize;
            }
            let mut diff = 0.0;
            for &b in &BAND {
                let s = lens.j(b, &hs[b]);
                diff += own_k.iter().map(|&t| zscore(&s, t)).sum::<f32>() / own_k.len() as f32 - page_k.iter().map(|&t| zscore(&s, t)).sum::<f32>() / page_k.len() as f32;
            }
            f4[ci].push(diff / BAND.len() as f32);
        }
        println!("{} — PLAIN ({} items; first-token answer right {:.1}): gold value (next token) in top 10, J-lens / logit lens", cname(c), items.len(), pct(right, items.len()));
        println!("  {}", show.iter().enumerate().map(|(bi, b)| format!("{b}: {:.0}/{:.0}", pct(pj[bi], items.len()), pct(pl[bi], items.len()))).collect::<Vec<_>>().join("  "));
        // FLEX: the remembered value (not the next token) in the top 10; country 4-way.
        let (mut fj, mut fl) = (vec![0usize; show.len()], vec![0usize; show.len()]);
        for f in &flex {
            let it = &items[f.item];
            let (hs, _) = last_rows(c, it, &f.text);
            let v = first(&f.value);
            for (bi, &b) in show.iter().enumerate() {
                fj[bi] += (rank(&lens.j(b, &hs[b]), v) < 10) as usize;
                fl[bi] += (rank(&lens.scores(&hs[b]), v) < 10) as usize;
            }
            let prompt = lm.encode(&format!("Q: {}\nA:", f.text));
            let conts: Vec<Vec<u32>> = f.cands.iter().map(|x| lm.encode(&format!(" {x}"))).collect();
            let inp = if c == Cond::Notes { LmInputs { prefix: lm.encode(&it.notes), ..Default::default() } } else { inputs(c, it) };
            let s = lm.score(&prompt, &conts, &inp);
            f3[ci] += (1..s.len()).all(|k| s[0] > s[k]) as usize;
        }
        let nf = flex.len();
        println!("  FLEX ({nf} items; country 4-way {:.1}): remembered value (unsaid) in top 10, J-lens / logit lens", pct(f3[ci], nf));
        println!("  {}", show.iter().enumerate().map(|(bi, b)| format!("{b}: {:.0}/{:.0}", pct(fj[bi], nf), pct(fl[bi], nf))).collect::<Vec<_>>().join("  "));
        let fjp: Vec<f32> = fj.iter().map(|&a| pct(a, nf)).collect();
        if c == Cond::None { none_fj = fjp.clone(); }
        f1_ok[ci] = show.iter().enumerate().filter(|(_, b)| BAND.contains(b))
            .any(|(bi, _)| fjp[bi] >= 50.0 && fjp[bi] >= none_fj[bi] + 30.0 && fjp[bi] >= pct(fl[bi], nf) + 20.0);
    }

    // F2: swap the remembered value's coordinates at the band, question rows only.
    let mut f2_ok = [false; 4];
    for (ci, &c) in CONDS.iter().enumerate() {
        if c == Cond::None { continue; }
        let mut rng = SimpleRng::new(0x5a9 + ci as u64);
        let (mut n, mut flip_j, mut flip_j4, mut flip_a, mut flip_b) = (0, 0, 0, 0, 0);
        for f in &flex {
            let it = &items[f.item];
            let (t, qn) = toks(c, it, &f.text);
            let nt = t.len();
            let (g, pc) = (first(&f.cands[0]), first(&f.partner_country));
            let base = lm.logits_tapped(&t, &inputs(c, it), &mut |_, _| {});
            if base[g] <= base[pc] { continue; }
            n += 1;
            let (v, p) = (first(&f.value), first(&f.partner));
            let (ra, rb) = loop { let a = rng.below(vocab); let b = rng.below(vocab); if a != b && ![v, p].contains(&a) && ![v, p].contains(&b) { break (a, b); } };
            let run = |dir: &dyn Fn(usize) -> (Vec<f32>, Vec<f32>), alpha: f32| -> bool {
                let dirs: Vec<(usize, (Vec<f32>, Vec<f32>))> = BAND.iter().map(|&b| (b, dir(b))).collect();
                let l = lm.logits_tapped(&t, &inputs(c, it), &mut |i, h| {
                    if let Some((_, (a, bb))) = dirs.iter().find(|(b, _)| *b == i) {
                        for r in nt - qn..nt { swap(&mut h[r * d..(r + 1) * d], a, bb, alpha); }
                    }
                });
                l[pc] > l[g]
            };
            flip_j += run(&|b| (lens.v(b, v), lens.v(b, p)), 1.0) as usize;
            flip_j4 += run(&|b| (lens.v(b, v), lens.v(b, p)), 4.0) as usize;
            flip_a += run(&|b| (lens.v(b, ra), lens.v(b, rb)), 1.0) as usize;
            flip_b += run(&|_| (lens.ut(v).to_vec(), lens.ut(p).to_vec()), 1.0) as usize;
        }
        let (j, a, b) = (pct(flip_j, n), pct(flip_a, n), pct(flip_b, n));
        println!("F2 {} ({n} FLEX items right before the swap): J-swap flips {j:.1} (×4 {:.1}) | random pair {a:.1} | logit-lens swap {b:.1}", cname(c), pct(flip_j4, n));
        f2_ok[ci] = n > 0 && j >= 50.0 && a <= 10.0 && j >= b + 20.0;
    }

    // F3 and F4 verdicts.
    let nf = flex.len();
    let acc: Vec<f32> = f3.iter().map(|&a| pct(a, nf)).collect();
    let f3_void = acc[1] < acc[0] + 20.0;
    let f3_ok = |ci: usize| !f3_void && acc[ci] >= acc[1] - 10.0 && acc[ci] >= acc[0] + 20.0;
    let boot_lo = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let mean = diff.iter().sum::<f32>() / diff.len() as f32;
        let mut rng = SimpleRng::new(0xb007);
        let mut ms: Vec<f32> = (0..1000).map(|_| (0..diff.len()).map(|_| diff[rng.below(diff.len())]).sum::<f32>() / diff.len() as f32).collect();
        ms.sort_by(f32::total_cmp);
        (mean, ms[25])
    };
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!("F4 OWN − PAGE (z, band mean): {}", CONDS.iter().enumerate().map(|(ci, &c)| format!("{} {:+.3}", cname(c), mean(&f4[ci]))).collect::<Vec<_>>().join(" | "));
    let f4_ok = |ci: usize| -> bool {
        let (m1, lo1) = boot_lo(&f4[ci], &f4[1]);
        let (m0, lo0) = boot_lo(&f4[ci], &f4[0]);
        println!("  {} − NOTES {m1:+.3} (2.5% {lo1:+.3}) | − NONE {m0:+.3} (2.5% {lo0:+.3})", cname(CONDS[ci]));
        lo1 > 0.0 && lo0 > 0.0
    };
    println!("F3 country 4-way: {}{}", CONDS.iter().enumerate().map(|(ci, &c)| format!("{} {:.1}", cname(c), acc[ci])).collect::<Vec<_>>().join(" | "), if f3_void { " → VOID (NOTES < NONE + 20)" } else { "" });
    for ci in [2usize, 3, 1] {
        let f4c = if ci == 1 { false } else { f4_ok(ci) };
        println!("{}: F1 {} | F2 {} | F3 {} | F4 {}", cname(CONDS[ci]), yn(f1_ok[ci]), yn(f2_ok[ci]), if f3_void { "VOID".into() } else { yn(f3_ok(ci)) }, if ci == 1 { "n/a".into() } else { yn(f4c) });
        if ci == 2 { println!("FELT (KV): {}", yn(f1_ok[2] && f2_ok[2] && f3_ok(2) && f4c)); }
    }
}

fn yn(b: bool) -> String { if b { "YES".into() } else { "NO".into() } }
