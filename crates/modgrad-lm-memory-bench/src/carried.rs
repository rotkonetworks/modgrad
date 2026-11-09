//! Carried state across contexts: the machinery shared by the benchmarks
//! that read a changing state in chunks, each chunk in a fresh context, and
//! ask about the final state in a context that holds only what a system
//! carried (`bin/bf_chess`, docs/design/blindfold-chess.md; `bin/state_track`,
//! docs/design/state-tracking.md).
//!
//! * the six conditions ([`Condition`], domain-named by [`CondNames`]);
//! * the NOTES loop ([`notes_prompt`], [`carry_notes`], [`greedy_note`]);
//! * log-probability scoring over an answer space with a token trie
//!   ([`score_trie_sums`], [`score_context`]), summed and per-token mean;
//! * the WRONG-unit derangements ([`derangements`]);
//! * accuracy cells, the bootstrap over units, and per-label timing;
//! * the reader (an HF llama-family checkpoint) and the `dota2` check.
//!
//! Item generation and the summaries' layout stay with each benchmark.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{CachePolicy, FrozenLm};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::LayerCache;

// ---------------------------------------------------------------- rng

/// SplitMix64: small, seeded, reproducible across platforms.
#[derive(Clone, Debug)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed ^ 0x9E37_79B9_7F4A_7C15) }
    /// A child stream keyed by `(seed, a, b)`.
    pub fn keyed(seed: u64, a: u64, b: u64) -> Self {
        let mut r = Rng::new(seed);
        let x = r.next_u64() ^ a.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut r = Rng::new(x);
        let y = r.next_u64() ^ b.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7);
        Rng::new(y)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() { let j = self.below(i + 1); v.swap(i, j); }
    }
}

// ---------------------------------------------------------------- conditions

/// The six reader conditions (blindfold-chess §2, state-tracking §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Condition {
    /// Only what the system carried.
    Memory,
    /// The last chunk in context, nothing carried (recency floor).
    LastChunk,
    /// Nothing (prior floor).
    None,
    /// Every chunk in one context (in-context ceiling).
    Full,
    /// The true state, compactly (FEN, ORACLE-STATE).
    Oracle,
    /// The memory carried from another unit (specificity).
    Wrong,
}

/// A benchmark's names for the two domain-named conditions.
#[derive(Clone, Copy, Debug)]
pub struct CondNames { pub oracle: &'static str, pub wrong: &'static str }

impl Condition {
    pub fn label(self, n: &CondNames) -> &'static str {
        match self {
            Condition::Memory => "MEMORY", Condition::LastChunk => "LAST-CHUNK", Condition::None => "NONE",
            Condition::Full => "FULL", Condition::Oracle => n.oracle, Condition::Wrong => n.wrong,
        }
    }
    /// Does the context depend on the carrying system?
    pub fn per_system(self) -> bool { matches!(self, Condition::Memory | Condition::Wrong) }
}

/// The WRONG-unit donors: up to 3 fixed derangements within each group
/// (`group[i]` is unit `i`'s key: units are only paired within a key).
/// `donors[i]` lists unit `i`'s donors, one per derangement (fewer if the
/// group is smaller than 4; none for a group of one). Derangement `k` is a
/// cyclic shift by `k` over a seeded order of the group (stream
/// `Rng::keyed(seed, 7, key)`), so it never pairs a unit with itself.
pub fn derangements(group: &[u64], seed: u64) -> Vec<Vec<usize>> {
    let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, g) in group.iter().enumerate() { groups.entry(*g).or_default().push(i); }
    let mut donors = vec![Vec::new(); group.len()];
    let mut keys: Vec<u64> = groups.keys().copied().collect();
    keys.sort();
    for key in keys {
        let mut order = groups[&key].clone();
        Rng::keyed(seed, 7, key).shuffle(&mut order);
        let m = order.len();
        for k in 1..=3.min(m.saturating_sub(1)) {
            for (j, &g) in order.iter().enumerate() { donors[g].push(order[(j + k) % m]); }
        }
    }
    donors
}

// ---------------------------------------------------------------- NOTES

/// The NOTES writer's prompt for one chunk: `header`, the previous note (the
/// line is left out before the first chunk: a placeholder such as "(none)"
/// is copied verbatim by a small base LM), the new chunk under `new_label`,
/// and the writing instruction.
pub fn notes_prompt(header: &str, prev: &str, new_label: &str, chunk: &str, instruction: &str) -> String {
    let prev = prev.trim();
    let notes = if prev.is_empty() { String::new() } else { format!("Your notes so far: {prev}\n") };
    format!("{header}{notes}{new_label}: {chunk}\n{instruction}\nNotes:")
}

/// The note-writing prompt as `model` should see it. A chat model
/// (SmolLM3) gets the prompt as one user turn of its own chat template, with
/// thinking off and the generation prompt open, and without the base-model
/// cue "Notes:" (the assistant turn is the note; it ends at `<|im_end|>`,
/// one of SmolLM3's EOS ids). Base models get the prompt unchanged.
/// (state-tracking.md open item 5; blindfold-chess.md amendment 7.)
pub fn for_reader(model: &str, prompt: String) -> String {
    if !is_chat_model(model) { return prompt; }
    let body = prompt.strip_suffix("\nNotes:").unwrap_or(&prompt);
    modgrad_chess::queen::render_chat_prompt(&[modgrad_chess::queen::Message::User(body)], false, true)
}

pub fn is_chat_model(model: &str) -> bool { model.contains("SmolLM3") }

pub fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

/// Greedy decoding after `prompt`, stopping only at EOS or `budget` tokens
/// (not at a newline: the note is truncated to the budget). Token ids.
pub fn greedy_tokens(m: &GptModel, prompt: &[u32], budget: usize, eos: &[u32]) -> Vec<u32> {
    let d = m.config.model_dim.get();
    let vocab = m.config.vocab_size.get();
    let mut caches = vec![LayerCache::default(); m.blocks.len()];
    let mut h = m.embed_seq(prompt);
    let mut out: Vec<u32> = Vec::new();
    while out.len() < budget {
        for (i, blk) in m.blocks.iter().enumerate() { blk.forward_incremental(&mut h, &m.rope, &m.lambdas, &mut caches[i], None); }
        let (logits, _) = m.logits_rows(&h, &[h.len() / d - 1]);
        let next = argmax(&logits[..vocab]) as u32;
        if eos.contains(&next) { break; }
        out.push(next);
        h = m.embed_seq(&[next]);
    }
    out
}

/// [`greedy_tokens`] decoded and trimmed, with its token count.
pub fn greedy_note(lm: &FrozenLm, prompt: &[u32], budget: usize, eos: &[u32]) -> (String, usize) {
    let out = greedy_tokens(&lm.model, prompt, budget, eos);
    (lm.tok.decode(&out).unwrap_or_default().trim().to_string(), out.len())
}

/// The NOTES loop over one unit's chunks: after each chunk the reader writes
/// its note from `prompt(previous note, chunk)`. Returns the note (and its
/// token count) after every chunk; the last is the carried memory.
pub fn carry_notes(lm: &FrozenLm, eos: &[u32], budget: usize, chunks: &[String], prompt: &dyn Fn(&str, &str) -> String) -> Vec<(String, usize)> {
    let mut note = String::new();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let (n, ntok) = greedy_note(lm, &lm.encode(&prompt(&note, chunk)), budget, eos);
        note = n.clone();
        out.push((n, ntok));
    }
    out
}

// ---------------------------------------------------------------- scoring

/// Run `toks` through the model on top of `caches` (in place); the
/// log-softmax of the last row's logits.
pub fn advance(model: &GptModel, caches: &mut [LayerCache], toks: &[u32]) -> Vec<f32> {
    assert!(!toks.is_empty(), "advance: no tokens");
    let d = model.config.model_dim.get();
    let vocab = model.config.vocab_size.get();
    let mut h = model.embed_seq(toks);
    for (i, blk) in model.blocks.iter().enumerate() {
        blk.forward_incremental(&mut h, &model.rope, &model.lambdas, &mut caches[i], None);
    }
    let (logits, _) = model.logits_rows(&h, &[h.len() / d - 1]);
    let row = &logits[..vocab];
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
    row.iter().map(|x| x - lse).collect()
}

/// Summed log-probability of each continuation after `prompt`, continuing
/// from the context's `caches` (left untouched). Candidates sharing a token
/// prefix share its forward pass (a trie): " white pawn" … " white king"
/// cost one pass for " white", not six. Continuations must be non-empty.
pub fn score_trie_sums(model: &GptModel, caches: &[LayerCache], prompt: &[u32], conts: &[Vec<u32>]) -> Vec<f32> {
    assert!(conts.iter().all(|c| !c.is_empty()), "score_trie: empty continuation");
    let mut cs = caches.to_vec();
    let dist = advance(model, &mut cs, prompt);
    let mut total = vec![0.0f32; conts.len()];
    let idx: Vec<usize> = (0..conts.len()).collect();
    trie(model, &cs, &dist, 0, &idx, conts, &mut total);
    total
}

/// Mean (per-token) log-probability of each continuation: [`score_trie_sums`]
/// over the token counts. The same numbers as `FrozenLm::score_cached`.
pub fn score_trie(model: &GptModel, caches: &[LayerCache], prompt: &[u32], conts: &[Vec<u32>]) -> Vec<f32> {
    let total = score_trie_sums(model, caches, prompt, conts);
    total.iter().zip(conts).map(|(t, c)| t / c.len() as f32).collect()
}

fn trie(model: &GptModel, caches: &[LayerCache], dist: &[f32], depth: usize, idx: &[usize], conts: &[Vec<u32>], total: &mut [f32]) {
    for &i in idx { total[i] += dist[conts[i][depth] as usize]; }
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    for &i in idx.iter().filter(|&&i| conts[i].len() > depth + 1) {
        let t = conts[i][depth];
        match groups.iter_mut().find(|g| g.0 == t) { Some(g) => g.1.push(i), None => groups.push((t, vec![i])) }
    }
    for (t, g) in groups {
        let mut cs = caches.to_vec();
        let next = advance(model, &mut cs, &[t]);
        trie(model, &cs, &next, depth + 1, &g, conts, total);
    }
}

/// One question's scores: summed log-probability per candidate and the
/// candidate's token count.
#[derive(Clone, Debug, PartialEq)]
pub struct Scored { pub sum: Vec<f32>, pub len: Vec<usize> }
impl Scored {
    /// Mean per-token log-probability (the same division as [`score_trie`]).
    pub fn mean(&self) -> Vec<f32> { self.sum.iter().zip(&self.len).map(|(t, &n)| t / n as f32).collect() }
}

/// Token-level scoring of several questions after one context (in `caches`).
/// `items[i] = (prompt tokens, candidate token lists)`.
pub fn score_items(model: &GptModel, caches: &[LayerCache], items: &[(Vec<u32>, Vec<Vec<u32>>)]) -> Vec<Scored> {
    items.iter().map(|(prompt, conts)| Scored { sum: score_trie_sums(model, caches, prompt, conts), len: conts.iter().map(Vec::len).collect() }).collect()
}

/// Scores of every question under one context: the context runs once into
/// a K/V cache; each question (`(prompt, candidates)`) continues from a copy
/// of it, its candidates encoded as `" {c}"`.
pub fn score_context(lm: &FrozenLm, ctx: &str, questions: &[(String, Vec<String>)]) -> Vec<Scored> {
    let toks = lm.encode(ctx);
    let caches = lm.stream(&toks, toks.len().max(1), CachePolicy::Full);
    let items: Vec<(Vec<u32>, Vec<Vec<u32>>)> = questions.iter()
        .map(|(p, cs)| (lm.encode(p), cs.iter().map(|c| lm.encode(&format!(" {c}"))).collect())).collect();
    score_items(&lm.model, &caches, &items)
}

/// `score - base` per candidate (the calibration against a base context).
pub fn calibrate(score: &[f32], base: &[f32]) -> Vec<f32> { score.iter().zip(base).map(|(x, y)| x - y).collect() }

// ---------------------------------------------------------------- reader

pub fn user_playing() -> bool {
    std::process::Command::new("pgrep").args(["-x", "dota2"]).output().map(|o| o.status.success()).unwrap_or(false)
}

pub fn eos_ids(snap: &Path) -> Vec<u32> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json")).unwrap()).unwrap();
    match &cfg["eos_token_id"] {
        serde_json::Value::Number(n) => vec![n.as_u64().unwrap() as u32],
        serde_json::Value::Array(v) => v.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
        _ => Vec::new(),
    }
}

/// Load a frozen reader (an HF llama-family checkpoint from the HF cache;
/// SmolLM2 and SmolLM3) and its EOS ids.
pub fn load_reader(model: &str, bf16: bool) -> (FrozenLm, Vec<u32>) {
    let snap = hf_cache_snapshot(model).expect("model not in the HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let m = (if bf16 { load_hf_llama_family_bf16(&snap, 2048, None) } else { load_hf_llama_family(&snap, 2048, None) }).unwrap();
    (FrozenLm { model: m, tok, name: model.to_string() }, eos_ids(&snap))
}

// ---------------------------------------------------------------- summaries

/// Accuracy cell: (correct raw, correct calibrated, n).
#[derive(Default, Clone, Copy, Debug)]
pub struct Cell { pub raw: usize, pub cal: usize, pub n: usize }
impl Cell {
    pub fn add(&mut self, raw: bool, cal: bool) { self.raw += raw as usize; self.cal += cal as usize; self.n += 1; }
    pub fn pct(&self, raw: bool) -> String {
        if self.n == 0 { return "    -".into() }
        format!("{:5.1}", 100.0 * (if raw { self.raw } else { self.cal }) as f64 / self.n as f64)
    }
    pub fn acc(&self, raw: bool) -> Option<f64> {
        (self.n > 0).then(|| 100.0 * (if raw { self.raw } else { self.cal }) as f64 / self.n as f64)
    }
}

/// Paired bootstrap of an accuracy difference with units (games, episodes)
/// as the resampled units. `x[i] = (correct, n)` of unit `i` under one
/// condition, `y[i]` under the other; `idx` are the units to use. Returns
/// (difference in points, bootstrap std); 1000 draws from `Rng::new(seed)`.
pub fn boot_diff(x: &[(usize, usize)], y: &[(usize, usize)], idx: &[usize], seed: u64) -> (f64, f64) {
    if idx.is_empty() { return (f64::NAN, f64::NAN); }
    let acc = |sel: &[usize], v: &[(usize, usize)]| { let (c, n) = sel.iter().fold((0, 0), |a, &i| (a.0 + v[i].0, a.1 + v[i].1)); 100.0 * c as f64 / n as f64 };
    let d0 = acc(idx, x) - acc(idx, y);
    let mut rng = Rng::new(seed);
    let ds: Vec<f64> = (0..1000).map(|_| { let s: Vec<usize> = (0..idx.len()).map(|_| idx[rng.below(idx.len())]).collect(); acc(&s, x) - acc(&s, y) }).collect();
    let m = ds.iter().sum::<f64>() / ds.len() as f64;
    (d0, (ds.iter().map(|d| (d - m).powi(2)).sum::<f64>() / (ds.len() - 1) as f64).sqrt())
}

/// The NOTES verdict (blindfold-chess §5): YES if Δ_mem ≥ 10 points and
/// > 2 × its bootstrap std and specificity ≥ 10; NO if Δ_mem ≤ 2.
pub fn notes_verdict(d_mem: f64, d_std: f64, specificity: f64) -> &'static str {
    if d_mem.is_nan() { "n/a" } else if d_mem >= 10.0 && d_mem > 2.0 * d_std && specificity >= 10.0 { "YES" } else if d_mem <= 2.0 { "NO" } else { "INCONCLUSIVE" }
}

/// Wall time per label, accumulated over units.
#[derive(Default)]
pub struct Timing(pub BTreeMap<String, (f64, usize)>);
impl Timing {
    pub fn add(&mut self, label: &str, secs: f64) { let e = self.0.entry(label.to_string()).or_default(); e.0 += secs; e.1 += 1; }
    /// `f()` timed under `label`.
    pub fn time<T>(&mut self, label: &str, f: impl FnOnce() -> T) -> T {
        let t = std::time::Instant::now();
        let r = f();
        self.add(label, t.elapsed().as_secs_f64());
        r
    }
    /// One line per label: seconds per call, and the call count, in `unit`s.
    pub fn lines(&self, unit: &str) -> String {
        self.0.iter().map(|(k, (s, n))| format!("  {k:40} {:7.2} s/{unit} ({n} {unit}s)\n", s / *n as f64)).collect()
    }
    pub fn per_unit(&self) -> BTreeMap<String, f64> { self.0.iter().map(|(k, (s, n))| (k.clone(), s / *n as f64)).collect() }
}

// ---------------------------------------------------------------- tests

/// `Q: {question}\nOptions: {a}, {b}, ….\nA:` with the options sorted. Listing every candidate
/// puts each in the scored context and in the calibration base alike, so calibration cannot favour
/// a candidate merely because the base never mentions it; sorting keeps option order independent
/// of the gold.
pub fn options_prompt(question: &str, candidates: &[String]) -> String {
    let mut opts: Vec<&str> = candidates.iter().map(String::as_str).collect();
    opts.sort_unstable();
    format!("Q: {question}\nOptions: {}.\nA:", opts.join(", "))
}

#[cfg(test)]
mod tests {
    #[test]
    fn chat_readers_get_the_template_base_readers_do_not() {
        let p = notes_prompt("H\n", "", "New events", "e1", "Write the current state compactly.");
        assert_eq!(for_reader("HuggingFaceTB/SmolLM2-360M", p.clone()), p);
        let c = for_reader("HuggingFaceTB/SmolLM3-3B", p);
        assert!(c.starts_with("<|im_start|>system\n"));
        assert!(c.ends_with("Write the current state compactly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"), "{c:?}");
        assert!(!c.contains("Notes:"));
    }

    use super::*;
    use crate::bf_chess;

    /// Word-hash token ids for the tiny model (vocab 50, max_seq_len 64):
    /// the last `keep` words of `s`.
    fn enc(s: &str, keep: usize) -> Vec<u32> {
        let v: Vec<u32> = s.split_whitespace().map(|w| { let mut h: u32 = 2166136261; for b in w.bytes() { h = (h ^ b as u32).wrapping_mul(16777619); } h % 50 }).collect();
        v[v.len().saturating_sub(keep)..].to_vec()
    }

    /// bf_chess before and after the refactor into this module: the item
    /// scores of a small run (3 random games, cut 40, five conditions, the
    /// first five items of game 0) on the tiny model, and the WRONG-GAME
    /// donors, equal the values captured from the pre-refactor code (bit
    /// for bit).
    #[test]
    fn bf_chess_scores_pinned_across_the_refactor() {
        use bf_chess::{Condition, GameKind};
        let model = modgrad_transformer::seq::tiny_llama_model(5);
        let (ps, _, _) = bf_chess::build(None, 3, &[40], 0);
        let groups: Vec<(GameKind, usize)> = ps.iter().map(|p| (p.game.kind, p.game.cut)).collect();
        assert_eq!(bf_chess::derangements(&groups, 0), vec![vec![2], vec![], vec![0]]);
        let big: Vec<(GameKind, usize)> = [GameKind::Real, GameKind::Random].iter().flat_map(|&k| (0..12).map(move |i| (k, bf_chess::cut_of(i, &[40, 60, 80])))).collect();
        let want_big: Vec<Vec<usize>> = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23, 12, 13, 14, 15, 16, 17].iter().map(|&d| vec![d]).collect();
        assert_eq!(bf_chess::derangements(&big, 3), want_big);
        let p = &ps[0];
        let mut got: Vec<Vec<u32>> = Vec::new();
        for (cond, mem) in [(Condition::None, None), (Condition::LastChunk, None), (Condition::Full, None), (Condition::Fen, None), (Condition::Memory, Some(p.fens.last().unwrap().as_str()))] {
            let ctx = enc(&bf_chess::context(p, cond, mem), 20);
            let mut caches = vec![LayerCache::default(); model.blocks.len()];
            advance(&model, &mut caches, &ctx);
            let items: Vec<(Vec<u32>, Vec<Vec<u32>>)> = p.items.iter().take(5).map(|it| (enc(&format!("Q: {}\nA:", it.question), 10), // the pre-options prompt the pins were taken with: this test pins the scoring arithmetic, not the prompt
                it.candidates.iter().map(|c| { let mut e = enc(&format!("x {c}"), 3); if e.is_empty() { e.push(1) } e }).collect())).collect();
            for (s, (prompt, conts)) in score_items(&model, &caches, &items).iter().zip(&items) {
                // The mean path bf_chess decides on, and the old entry point.
                assert_eq!(s.mean(), score_trie(&model, &caches, prompt, conts));
                got.push(s.mean().iter().map(|x| x.to_bits()).collect());
            }
        }
        assert_eq!(got, pinned_bits());
    }

    /// Captured from the pre-refactor `bf_chess::score_trie` (2026-11-03).
    fn pinned_bits() -> Vec<Vec<u32>> {
        vec![
            vec![3238596191, 3236702550, 3233299618, 3233511924],
            vec![3238782432, 3233735519, 3231970375, 3234196898],
            vec![3235458151, 3238874876, 3235566749, 3235458151],
            vec![3236703737, 3235567608, 3232048599, 3231183084],
            vec![3237330446, 3240791618],
            vec![3239712880, 3238711115, 3236937459, 3237458920],
            vec![3238776976, 3239063940, 3234354467, 3234962083],
            vec![3241556901, 3239217330, 3238636984, 3241556901],
            vec![3240072668, 3238697692, 3238605103, 3234670906],
            vec![3239810343, 3244122274],
            vec![3240613356, 3239032772, 3238688305, 3238078390],
            vec![3239343380, 3238731422, 3235263477, 3234991639],
            vec![3241487079, 3238434631, 3239068149, 3241487079],
            vec![3238420572, 3239169886, 3238296300, 3236848038],
            vec![3240634130, 3244766244],
            vec![3238811782, 3232216429, 3235521812, 3238838201],
            vec![3239507710, 3240230896, 3233740280, 3234280251],
            vec![3239515096, 3239694844, 3236411070, 3239515096],
            vec![3242028818, 3238601194, 3239416774, 3233108044],
            vec![3239189327, 3242550131],
            vec![3236705954, 3230742955, 3233783920, 3237788824],
            vec![3236952637, 3238170518, 3230380391, 3232010555],
            vec![3238167051, 3238092061, 3233191011, 3238167051],
            vec![3240491409, 3236137142, 3237352817, 3231077678],
            vec![3237956550, 3241559424],
        ]
    }

    #[test]
    fn derangements_never_pair_a_unit_with_itself() {
        for m in 1..60 {
            let group: Vec<u64> = (0..m).map(|i| (i % 5) as u64).collect();
            for seed in 0..3 {
                let d = derangements(&group, seed);
                for (i, ds) in d.iter().enumerate() {
                    for &j in ds { assert_ne!(i, j); assert_eq!(group[i], group[j]); }
                    let n = group.iter().filter(|g| **g == group[i]).count();
                    assert_eq!(ds.len(), 3.min(n - 1));
                }
            }
        }
    }

    #[test]
    fn greedy_respects_budget_and_eos() {
        let model = modgrad_transformer::seq::tiny_llama_model(5);
        let full = greedy_tokens(&model, &[3, 17, 42], 6, &[]);
        assert_eq!(full.len(), 6);
        // Stopping at the first generated token as EOS gives nothing.
        assert!(greedy_tokens(&model, &[3, 17, 42], 6, &[full[0]]).is_empty());
    }

    #[test]
    fn notes_prompt_leaves_out_an_empty_note() {
        assert_eq!(notes_prompt("H.\n", "  ", "New moves", "1. e4", "Write."), "H.\nNew moves: 1. e4\nWrite.\nNotes:");
        assert_eq!(notes_prompt("H.\n", "x", "New", "c", "W."), "H.\nYour notes so far: x\nNew: c\nW.\nNotes:");
    }

    /// Calibration on the tiny model: a context calibrated against itself
    /// is exactly zero; sums and means are the same scores; and the
    /// calibrated sum equals Σ log p(c | ctx, prompt) − Σ log p(c | base,
    /// prompt) computed by plain full forwards (the answer's PMI with what
    /// the context adds to the base).
    #[test]
    fn calibration_sanity_on_the_tiny_model() {
        use modgrad_transformer::seq::{tiny_llama_model, Segment};
        let model = tiny_llama_model(5);
        let vocab = model.config.vocab_size.get();
        let base: Vec<u32> = vec![3, 17, 42, 8];
        let ctx: Vec<u32> = base.iter().copied().chain([11, 30, 11, 30, 7, 2]).collect();
        let prompt: Vec<u32> = vec![22, 9];
        let conts: Vec<Vec<u32>> = vec![vec![4], vec![11, 30], vec![11, 30, 7], vec![2, 7, 40]];
        let run = |c: &[u32]| { let mut caches = vec![LayerCache::default(); model.blocks.len()]; advance(&model, &mut caches, c); score_items(&model, &caches, &[(prompt.clone(), conts.clone())]).remove(0) };
        let (sb, sc) = (run(&base), run(&ctx));
        assert!(calibrate(&sb.sum, &sb.sum).iter().all(|x| *x == 0.0));
        for s in [&sb, &sc] {
            for ((m, t), n) in s.mean().iter().zip(&s.sum).zip(&s.len) { assert!((m * *n as f32 - t).abs() < 1e-5); }
        }
        let full = |pre: &[u32], c: &[u32]| -> f32 {
            let toks: Vec<u32> = pre.iter().chain(&prompt).chain(c).copied().collect();
            let mut h = model.embed_seq(&toks);
            for blk in &model.blocks { blk.forward_seq(&mut h, &[Segment { start: 0, len: toks.len() }], &model.rope, &model.lambdas, None); }
            let at = pre.len() + prompt.len();
            let rows: Vec<usize> = (0..c.len()).map(|j| at + j - 1).collect();
            let (lg, _) = model.logits_rows(&h, &rows);
            lg.chunks(vocab).zip(c).map(|(row, &t)| {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row[t as usize] - (m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln())
            }).sum()
        };
        let cal = calibrate(&sc.sum, &sb.sum);
        for (i, c) in conts.iter().enumerate() {
            let want = full(&ctx, c) - full(&base, c);
            assert!((cal[i] - want).abs() < 1e-4, "{c:?}: {} vs {want}", cal[i]);
        }
        // The context changes the scores (the check above is not 0 = 0).
        assert!(cal.iter().any(|x| x.abs() > 1e-3));
    }
}
