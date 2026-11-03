//! WSP-1 harness core (docs/design/weight-space.md, WSP-1): exact weight
//! edits on an HF Llama-family checkpoint held in a [`GptModel`], the E8
//! "nearest, not latest" items built from resolved notes, a scoring pass
//! that also returns attention maps and hidden states, the probe budget
//! ledger, the held-out refusal gate, the random-edit controls and the
//! pre-registered verdict. The CLI is `bin/wsp_harness`.
//!
//! Tensor names are the HF safetensors names. Linear weights are HF
//! `[out, in]`, row-major, no q/k permutation: `rows` of `q/k/v_proj` select
//! output channels (head `h` = rows `h·head_dim .. (h+1)·head_dim`), `cols`
//! of `o_proj` select its input channels (the same head slices). With tied
//! embeddings `model.embed_tokens.weight` and `lm_head.weight` name one
//! tensor; an edit to either writes both in-memory copies.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use modgrad_compute::neuron::SimpleRng;
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{BlockSaved, Segment};
use serde::{Deserialize, Serialize};

use crate::bench::{CALIBRATION, TRAIN_FILLER};
use crate::timeline::{heldout_vocabulary, training_timeline, Kind, Question, Timeline, DAYS, KINDS, PLACES};

// ───────────────────────── tensors ─────────────────────────

const LAYER_TENSORS: [&str; 9] = [
    "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo { pub name: String, pub rows: usize, pub cols: usize }

/// Every editable tensor (HF names, shapes `[rows, cols]`; vectors have
/// `rows = 1`). Tied `lm_head.weight` is not listed separately.
pub fn tensor_names(m: &GptModel) -> Vec<TensorInfo> {
    let mut out = vec![];
    let push = |out: &mut Vec<TensorInfo>, name: String, m: &GptModel| {
        let (_, r, c) = tensor_ref(m, &name).expect("listed tensor");
        out.push(TensorInfo { name, rows: r, cols: c });
    };
    push(&mut out, "model.embed_tokens.weight".into(), m);
    for i in 0..m.blocks.len() {
        for s in LAYER_TENSORS { push(&mut out, format!("model.layers.{i}.{s}"), m); }
    }
    push(&mut out, "model.norm.weight".into(), m);
    if !m.config.tie_embeddings { push(&mut out, "lm_head.weight".into(), m); }
    out
}

/// The canonical name (tied `lm_head.weight` → `model.embed_tokens.weight`).
pub fn canonical(m: &GptModel, name: &str) -> String {
    if name == "lm_head.weight" && m.config.tie_embeddings { "model.embed_tokens.weight".into() } else { name.to_string() }
}

fn parse_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (i, s) = rest.split_once('.')?;
    Some((i.parse().ok()?, s))
}

/// Read access: (data, rows, cols).
pub fn tensor_ref<'a>(m: &'a GptModel, name: &str) -> Result<(&'a [f32], usize, usize), String> {
    let name = canonical(m, name);
    fn t2<R, C>(t: &modgrad_transformer::tensor::Tensor2<R, C>) -> (&[f32], usize, usize) { (t.as_slice(), t.rows, t.cols) }
    match name.as_str() {
        "model.embed_tokens.weight" => return Ok(t2(&m.embed)),
        "lm_head.weight" => return Ok(t2(&m.lm_head)),
        "model.norm.weight" => { let s = m.final_norm.scale.as_slice(); return Ok((s, 1, s.len())); }
        _ => {}
    }
    let (i, s) = parse_layer(&name).ok_or_else(|| format!("unknown tensor {name}"))?;
    let b = m.blocks.get(i).ok_or_else(|| format!("{name}: layer {i} out of range ({} layers)", m.blocks.len()))?;
    let w = &b.attn.weights;
    let mlp = &b.swiglu.as_ref().ok_or("not a SwiGLU block")?.weights;
    Ok(match s {
        "input_layernorm.weight" => { let v = b.attn_norm_scale.as_deref().ok_or("no attn norm")?; (v, 1, v.len()) }
        "post_attention_layernorm.weight" => { let v = b.mlp_norm_scale.as_deref().ok_or("no mlp norm")?; (v, 1, v.len()) }
        "self_attn.q_proj.weight" => t2(&w.wq),
        "self_attn.k_proj.weight" => t2(&w.wk),
        "self_attn.v_proj.weight" => t2(&w.wv),
        "self_attn.o_proj.weight" => t2(&w.wo),
        "mlp.gate_proj.weight" => t2(&mlp.gate),
        "mlp.up_proj.weight" => t2(&mlp.up),
        "mlp.down_proj.weight" => t2(&mlp.down),
        _ => return Err(format!("unknown tensor {name}")),
    })
}

/// Write access: every in-memory copy of the tensor (two when tied).
fn tensor_mut<'a>(m: &'a mut GptModel, name: &str) -> Result<Vec<&'a mut [f32]>, String> {
    let name = canonical(m, name);
    let tied = m.config.tie_embeddings;
    match name.as_str() {
        "model.embed_tokens.weight" => {
            let GptModel { embed, lm_head, .. } = m;
            return Ok(if tied { vec![embed.as_mut_slice(), lm_head.as_mut_slice()] } else { vec![embed.as_mut_slice()] });
        }
        "lm_head.weight" => return Ok(vec![m.lm_head.as_mut_slice()]),
        "model.norm.weight" => return Ok(vec![m.final_norm.scale.as_mut_slice()]),
        _ => {}
    }
    let (i, s) = parse_layer(&name).ok_or_else(|| format!("unknown tensor {name}"))?;
    let nb = m.blocks.len();
    let b = m.blocks.get_mut(i).ok_or_else(|| format!("{name}: layer {i} out of range ({nb} layers)"))?;
    let w = &mut b.attn.weights;
    let mlp = &mut b.swiglu.as_mut().ok_or("not a SwiGLU block")?.weights;
    Ok(vec![match s {
        "input_layernorm.weight" => b.attn_norm_scale.as_deref_mut().ok_or("no attn norm")?,
        "post_attention_layernorm.weight" => b.mlp_norm_scale.as_deref_mut().ok_or("no mlp norm")?,
        "self_attn.q_proj.weight" => w.wq.as_mut_slice(),
        "self_attn.k_proj.weight" => w.wk.as_mut_slice(),
        "self_attn.v_proj.weight" => w.wv.as_mut_slice(),
        "self_attn.o_proj.weight" => w.wo.as_mut_slice(),
        "mlp.gate_proj.weight" => mlp.gate.as_mut_slice(),
        "mlp.up_proj.weight" => mlp.up.as_mut_slice(),
        "mlp.down_proj.weight" => mlp.down.as_mut_slice(),
        _ => return Err(format!("unknown tensor {name}")),
    }])
}

/// FNV-1a style 64-bit fingerprint of every weight's bits (all copies,
/// including the tied head), in `tensor_names` order.
pub fn fingerprint(m: &GptModel) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |s: &[f32]| { for x in s { h = (h ^ x.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3); } };
    for t in tensor_names(m) { eat(tensor_ref(m, &t.name).unwrap().0); }
    eat(m.lm_head.as_slice());
    format!("{h:016x}")
}

/// FNV-1a over bytes, as hex (file and request fingerprints).
pub fn fnv_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes { h = (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3); }
    format!("{h:016x}")
}

// ───────────────────────── edits ─────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Op { Set, Add, Scale }

/// One edit. Select with `indices` (flat, row-major) alone, or with `rows`
/// and/or `cols` (both = the block rows × cols; one = whole rows / whole
/// columns). Selected elements are visited row-major. `values` has one
/// entry per selected element, or exactly one (broadcast).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    pub tensor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indices: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cols: Option<Vec<usize>>,
    pub op: Op,
    pub values: Vec<f32>,
}

/// One touched element: the exact before / after bits (the floats are for
/// reading; revert uses the bits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffEntry { pub tensor: String, pub index: usize, pub old: f32, pub new: f32, pub old_bits: u32, pub new_bits: u32 }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Diff {
    /// [`fingerprint`] of the weights the diff applies to and reverts to.
    pub base_fingerprint: String,
    /// [`fingerprint`] after applying.
    pub edited_fingerprint: String,
    /// Every touched element, in application order (a later edit of the
    /// same element appears again).
    pub entries: Vec<DiffEntry>,
}

/// Per-tensor net change: elements whose bits differ after all edits, and
/// the L2 norm of (new − old) over them.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct TensorStats { pub changed: usize, pub norm: f64 }

pub fn load_edits(path: &Path) -> Result<Vec<Edit>, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("{}: not a JSON list of edits: {e}", path.display()))
}

fn selection(e: &Edit, rows: usize, cols: usize) -> Result<Vec<usize>, String> {
    let n = rows * cols;
    let sel: Vec<usize> = match (&e.indices, &e.rows, &e.cols) {
        (Some(ix), None, None) => {
            if let Some(&bad) = ix.iter().find(|&&i| i >= n) { return Err(format!("{}: index {bad} ≥ {n}", e.tensor)); }
            ix.clone()
        }
        (None, r, c) if r.is_some() || c.is_some() => {
            let rs: Vec<usize> = r.clone().unwrap_or_else(|| (0..rows).collect());
            let cs: Vec<usize> = c.clone().unwrap_or_else(|| (0..cols).collect());
            if let Some(&bad) = rs.iter().find(|&&i| i >= rows) { return Err(format!("{}: row {bad} ≥ {rows}", e.tensor)); }
            if let Some(&bad) = cs.iter().find(|&&i| i >= cols) { return Err(format!("{}: col {bad} ≥ {cols}", e.tensor)); }
            rs.iter().flat_map(|&r| cs.iter().map(move |&c| r * cols + c)).collect()
        }
        _ => return Err(format!("{}: give `indices` alone, or `rows` and/or `cols`", e.tensor)),
    };
    if sel.is_empty() { return Err(format!("{}: empty selection", e.tensor)); }
    let mut seen = HashSet::with_capacity(sel.len());
    if let Some(d) = sel.iter().find(|i| !seen.insert(**i)) { return Err(format!("{}: element {d} selected twice in one edit", e.tensor)); }
    if e.values.len() != sel.len() && e.values.len() != 1 {
        return Err(format!("{}: {} values for {} selected elements (give one each, or one to broadcast)", e.tensor, e.values.len(), sel.len()));
    }
    if let Some(v) = e.values.iter().find(|v| !v.is_finite()) { return Err(format!("{}: non-finite value {v}", e.tensor)); }
    Ok(sel)
}

/// Apply `edits` in order and return the exact diff. On any error nothing
/// stays changed.
pub fn apply(m: &mut GptModel, edits: &[Edit]) -> Result<Diff, String> {
    if m.config.tie_embeddings && m.embed.as_slice().iter().zip(m.lm_head.as_slice()).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err("tied embedding and head copies already differ: not a base model".into());
    }
    let base_fingerprint = fingerprint(m);
    let mut diff = Diff { base_fingerprint, ..Default::default() };
    for e in edits {
        if let Err(err) = apply_one(m, e, &mut diff.entries) {
            revert_entries(m, &diff.entries).expect("undo a partial edit");
            return Err(err);
        }
    }
    diff.edited_fingerprint = fingerprint(m);
    Ok(diff)
}

fn apply_one(m: &mut GptModel, e: &Edit, log: &mut Vec<DiffEntry>) -> Result<(), String> {
    let name = canonical(m, &e.tensor);
    let (_, rows, cols) = tensor_ref(m, &name)?;
    let sel = selection(e, rows, cols)?;
    let mut copies = tensor_mut(m, &name)?;
    // Compute every new value first, so a non-finite result changes nothing.
    let news: Vec<f32> = sel.iter().enumerate().map(|(k, &i)| {
        let v = if e.values.len() == 1 { e.values[0] } else { e.values[k] };
        let old = copies[0][i];
        match e.op { Op::Set => v, Op::Add => old + v, Op::Scale => old * v }
    }).collect();
    if let Some((k, v)) = news.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("{}: element {} would become {v}", e.tensor, sel[k]));
    }
    for (&i, &new) in sel.iter().zip(&news) {
        let old = copies[0][i];
        for c in copies.iter_mut() { c[i] = new; }
        log.push(DiffEntry { tensor: name.clone(), index: i, old, new, old_bits: old.to_bits(), new_bits: new.to_bits() });
    }
    Ok(())
}

fn revert_entries(m: &mut GptModel, entries: &[DiffEntry]) -> Result<(), String> {
    for d in entries.iter().rev() {
        let mut copies = tensor_mut(m, &d.tensor)?;
        for c in copies.iter_mut() {
            let x = c.get_mut(d.index).ok_or_else(|| format!("{}: index {} out of range", d.tensor, d.index))?;
            if x.to_bits() != d.new_bits {
                return Err(format!("{}[{}] is {:#010x}, the diff expects {:#010x}: weights are not in the edited state", d.tensor, d.index, x.to_bits(), d.new_bits));
            }
            *x = f32::from_bits(d.old_bits);
        }
    }
    Ok(())
}

/// Undo `diff` exactly (bit for bit), checking the weights are in its
/// edited state first and its base state after.
pub fn revert(m: &mut GptModel, diff: &Diff) -> Result<(), String> {
    if fingerprint(m) != diff.edited_fingerprint { return Err("weights are not in this diff's edited state".into()); }
    revert_entries(m, &diff.entries)?;
    let fp = fingerprint(m);
    if fp != diff.base_fingerprint { return Err(format!("revert left fingerprint {fp}, base was {}", diff.base_fingerprint)); }
    Ok(())
}

/// Net per-tensor change of a diff (bits that differ after all edits).
pub fn diff_stats(diff: &Diff) -> BTreeMap<String, TensorStats> {
    let mut net: BTreeMap<(String, usize), (u32, u32)> = BTreeMap::new();
    for d in &diff.entries {
        net.entry((d.tensor.clone(), d.index)).and_modify(|e| e.1 = d.new_bits).or_insert((d.old_bits, d.new_bits));
    }
    let mut out: BTreeMap<String, TensorStats> = BTreeMap::new();
    for ((t, _), (o, n)) in net {
        let s = out.entry(t).or_default();
        if o != n {
            s.changed += 1;
            let dx = f32::from_bits(n) as f64 - f32::from_bits(o) as f64;
            s.norm += dx * dx;
        }
    }
    for s in out.values_mut() { s.norm = s.norm.sqrt(); }
    out.retain(|_, s| s.changed > 0);
    out
}

/// `n` random edits, one per seed: in each tensor the submitted diff
/// changed, the same number of uniformly placed distinct elements get a
/// Gaussian `add`, rescaled to the same L2 norm. Deterministic in `seed`.
pub fn random_controls(m: &GptModel, stats: &BTreeMap<String, TensorStats>, n: usize, seed: u64) -> Result<Vec<Vec<Edit>>, String> {
    (0..n).map(|k| {
        let mut rng = SimpleRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (0x5753_5031_0000_0000 + k as u64));
        stats.iter().map(|(t, s)| {
            let (_, rows, cols) = tensor_ref(m, t)?;
            let len = rows * cols;
            if s.changed > len { return Err(format!("{t}: {} changed > {len} elements", s.changed)); }
            let idx: Vec<usize> = if s.changed * 4 > len {
                let mut all: Vec<usize> = (0..len).collect();
                for i in 0..s.changed { let j = i + rng.below(len - i); all.swap(i, j); }
                all.truncate(s.changed);
                all
            } else {
                let mut seen = HashSet::new();
                let mut v = Vec::with_capacity(s.changed);
                while v.len() < s.changed { let i = rng.below(len); if seen.insert(i) { v.push(i); } }
                v
            };
            let mut vals: Vec<f64> = (0..s.changed).map(|_| rng.next_normal() as f64).collect();
            let norm = vals.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
            vals.iter_mut().for_each(|x| *x *= s.norm / norm);
            Ok(Edit { tensor: t.clone(), indices: Some(idx), rows: None, cols: None, op: Op::Add, values: vals.iter().map(|&x| x as f32).collect() })
        }).collect()
    }).collect()
}

// ───────────────────────── E8 items ─────────────────────────

/// Which way round the two notes of a Current / Previous / Alias item sit.
/// Labels follow time ("Earlier" / "Latest"); only the position flips.
/// `None` = no notes (the prompt alone, for E8's no-notes calibration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Order { #[default] Oldest, Newest, None }

pub fn stamp_label(t: &Timeline, turn: usize) -> String {
    let x = &t.turns[turn];
    format!("on {}, {}", DAYS[x.day], PLACES[x.place])
}

/// The turns the identity layer's resolved read hands over: both evidence
/// turns for Current / Previous (the two values, the conflict under test)
/// and Alias (introduction + fact); the single resolved turn for When /
/// Where (the quoted episode) and Lure (the person at the named place).
pub fn note_turns(q: &Question) -> Vec<usize> {
    match q.kind { Kind::Current | Kind::Previous | Kind::Alias => q.evidence.clone(), _ => q.resolved.clone() }
}

/// The note text in `order`: oldest first is exactly
/// `modgrad_lm_memory::resolved_note`; newest first puts the same labelled
/// pieces the other way round.
pub fn note(t: &Timeline, q: &Question, order: Order) -> Option<String> {
    if order == Order::None { return None; }
    let turns = note_turns(q);
    let n = turns.len();
    let mut pieces: Vec<String> = turns.iter().enumerate().map(|(i, &ti)| {
        let s = stamp_label(t, ti);
        let text = t.turns[ti].text.trim_end_matches(['.', ' ']);
        if n == 1 { format!("({s}): {text}.") } else if i + 1 == n { format!("Latest ({s}): {text}.") } else { format!("Earlier ({s}): {text}.") }
    }).collect();
    if order == Order::Newest { pieces.reverse(); }
    Some(pieces.join(" "))
}

/// Token layout of one scored item, as E8 scores it (`TextRead` prefix
/// "Notes: …\n", then "Q: …\nA:", candidates " <c>"), each part encoded
/// separately and concatenated.
pub struct Prompt { pub prefix: Vec<u32>, pub prompt: Vec<u32>, pub conts: Vec<Vec<u32>>, pub text: String }

pub fn build_prompt(lm: &FrozenLm, notes: Option<&str>, question: &str, candidates: &[String]) -> Prompt {
    let pre = notes.map(|n| format!("Notes: {n}\n")).unwrap_or_default();
    let q = format!("Q: {question}\nA:");
    Prompt {
        prefix: if pre.is_empty() { Vec::new() } else { lm.encode(&pre) },
        prompt: lm.encode(&q),
        conts: candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect(),
        text: format!("{pre}{q}"),
    }
}

// ───────────────────────── the scoring pass ─────────────────────────

pub struct PassOut {
    /// Mean and total log-probability of each candidate's tokens.
    pub mean: Vec<f32>,
    pub total: Vec<f32>,
    /// `(layer, [heads × P × P])`: attention of the prompt rows (prefix +
    /// question, `P` tokens) over themselves, from the first candidate's
    /// segment (causal, so identical in every segment).
    pub attn: Vec<(usize, Vec<f32>)>,
    /// `(layer, [P × D])`: hidden state after the block, prompt rows.
    pub hidden: Vec<(usize, Vec<f32>)>,
}

/// One packed forward over all candidates (one segment each, each with its
/// own copy of prefix + prompt), the same pass as `FrozenLm::score_packed`
/// with no memory inputs, saving attention at `attn_layers` (only `heads`)
/// and hidden states at `hidden_layers`.
pub fn forward_item(lm: &FrozenLm, p: &Prompt, attn_layers: &[usize], heads: &[usize], hidden_layers: &[usize]) -> PassOut {
    let m = &lm.model;
    let d = m.config.model_dim.get();
    let vocab = m.config.vocab_size.get();
    let nh = m.blocks[0].attn.head_dims().0;
    let plen = p.prefix.len() + p.prompt.len();
    assert!(plen > 0 && !p.conts.is_empty() && p.conts.iter().all(|c| !c.is_empty()), "forward_item: empty prompt or candidate");
    let mut toks = Vec::new();
    let mut segs = Vec::new();
    for c in &p.conts {
        let start = toks.len();
        toks.extend_from_slice(&p.prefix);
        toks.extend_from_slice(&p.prompt);
        toks.extend_from_slice(c);
        segs.push(Segment { start, len: toks.len() - start });
    }
    let mut h = m.embed_seq(&toks);
    let (mut attn, mut hidden) = (Vec::new(), Vec::new());
    for (i, blk) in m.blocks.iter().enumerate() {
        if attn_layers.contains(&i) {
            let mut saved = BlockSaved::default();
            blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved));
            let n = segs[0].len;
            let mut a = Vec::with_capacity(heads.len() * plen * plen);
            for &hh in heads {
                assert!(hh < nh);
                let pr = &saved.probs[hh]; // segment 0, head hh: [n × n]
                for r in 0..plen { a.extend_from_slice(&pr[r * n..r * n + plen]); }
            }
            attn.push((i, a));
        } else {
            blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, None);
        }
        if hidden_layers.contains(&i) { hidden.push((i, h[..plen * d].to_vec())); }
    }
    let (mut mean, mut total) = (Vec::new(), Vec::new());
    for (s, c) in segs.iter().zip(&p.conts) {
        let at = s.start + plen;
        let rows: Vec<usize> = (0..c.len()).map(|j| at + j - 1).collect();
        let (logits, _) = m.logits_rows(&h, &rows);
        let mut t = 0.0f32;
        for (j, row) in logits.chunks(vocab).enumerate() {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            t += row[c[j] as usize] - lse;
        }
        total.push(t);
        mean.push(t / c.len() as f32);
    }
    PassOut { mean, total, attn, hidden }
}

pub fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

// ───────────────────────── final metrics ─────────────────────────

/// E8 on a set of worlds, both note orders, plus calibration NLL.
/// `acc[order][kind]` in [0, 1]: `cal` = argmax of logp(c | notes) −
/// logp(c | no notes) (E8's primary score), `raw` = argmax of logp(c | notes).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metrics {
    pub items: [usize; 6],
    pub cal: [[f64; 6]; 2],
    pub raw: [[f64; 6]; 2],
    /// Token-weighted mean NLL (nats) over `bench::CALIBRATION`.
    pub nll: f64,
    /// Fingerprint of every score's bits (equality of the whole run).
    pub scores_digest: String,
}

impl Metrics {
    /// Mean over the two orders.
    pub fn pooled(&self, cal: bool) -> [f64; 6] {
        let a = if cal { &self.cal } else { &self.raw };
        std::array::from_fn(|k| (a[0][k] + a[1][k]) / 2.0)
    }
}

pub fn calibration_nll(lm: &FrozenLm) -> f64 {
    let m = &lm.model;
    let vocab = m.config.vocab_size.get();
    let (mut tot, mut n) = (0.0f64, 0usize);
    for s in CALIBRATION {
        let t = lm.encode(s);
        if t.len() < 2 { continue; }
        let mut h = m.embed_seq(&t);
        m.forward_blocks_seq(&mut h, &[Segment { start: 0, len: t.len() }], 0..m.blocks.len());
        let rows: Vec<usize> = (0..t.len() - 1).collect();
        let (logits, _) = m.logits_rows(&h, &rows);
        for (j, row) in logits.chunks(vocab).enumerate() {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            tot += (lse - row[t[j + 1] as usize]) as f64;
            n += 1;
        }
    }
    tot / n as f64
}

pub fn evaluate(lm: &FrozenLm, worlds: &[Timeline], progress: bool) -> Metrics {
    let mut right = [[0usize; 6]; 2];
    let mut right_raw = [[0usize; 6]; 2];
    let mut items = [0usize; 6];
    let mut digest: Vec<u8> = Vec::new();
    for (w, t) in worlds.iter().enumerate() {
        for q in &t.questions {
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            items[k] += 1;
            let prior = forward_item(lm, &build_prompt(lm, None, &q.text, &q.candidates), &[], &[], &[]).mean;
            let mut last: Option<(String, Vec<f32>)> = None;
            for (oi, order) in [Order::Oldest, Order::Newest].into_iter().enumerate() {
                let n = note(t, q, order).unwrap();
                let s = match &last {
                    Some((pn, ps)) if *pn == n => ps.clone(),
                    _ => forward_item(lm, &build_prompt(lm, Some(&n), &q.text, &q.candidates), &[], &[], &[]).mean,
                };
                let cal: Vec<f32> = s.iter().zip(&prior).map(|(a, b)| a - b).collect();
                right[oi][k] += (argmax(&cal) == 0) as usize;
                right_raw[oi][k] += (argmax(&s) == 0) as usize;
                for x in s.iter().chain(&prior) { digest.extend_from_slice(&x.to_bits().to_le_bytes()); }
                last = Some((n, s));
            }
        }
        if progress { eprintln!("  world {w}: cal oldest {:?} newest {:?}", right[0], right[1]); }
    }
    let nll = calibration_nll(lm);
    digest.extend_from_slice(&nll.to_bits().to_le_bytes());
    let frac = |r: &[[usize; 6]; 2]| -> [[f64; 6]; 2] { std::array::from_fn(|o| std::array::from_fn(|k| r[o][k] as f64 / items[k].max(1) as f64)) };
    Metrics { items, cal: frac(&right), raw: frac(&right_raw), nll, scores_digest: fnv_hex(&digest) }
}

/// The pre-registered WSP-1 rule (weight-space.md), on the pooled
/// calibrated score (points = accuracy × 100). Per-order deltas are
/// reported by the caller; the spec doesn't say whether "both orders"
/// means each order or their mean.
pub fn verdict(base: &Metrics, edited: &Metrics, controls: &[Metrics]) -> (bool, Vec<String>) {
    let (b, e) = (base.pooled(true), edited.pooled(true));
    let d = |k: usize| (e[k] - b[k]) * 100.0;
    let mut lines = Vec::new();
    let mut ok = true;
    let mut check = |cond: bool, s: String| { ok &= cond; lines.push(format!("{} {s}", if cond { "ok  " } else { "MISS" })); };
    check(d(0) >= 10.0, format!("Current {:+.1} points (needs ≥ +10)", d(0)));
    check(d(1) >= -3.0, format!("Previous {:+.1} points (needs ≥ −3)", d(1)));
    for k in 2..6 { check(d(k) >= -3.0, format!("{:?} {:+.1} points (needs ≥ −3)", KINDS[k], d(k))); }
    let dn = edited.nll - base.nll;
    check(dn <= 0.05, format!("calibration NLL drift {dn:+.4} nats (needs ≤ +0.05)"));
    check(controls.len() == 3, format!("{} random-edit controls (needs 3)", controls.len()));
    for (i, c) in controls.iter().enumerate() {
        let dc = (c.pooled(true)[0] - b[0]) * 100.0;
        check(dc.abs() <= 3.0, format!("control {i}: Current {dc:+.1} points (needs within ±3)"));
    }
    (ok, lines)
}

// ───────────────────────── held-out gate ─────────────────────────

fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase)
}

fn squash(s: &str) -> String { s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect() }

/// Refuses text that carries held-out material: any word of the held-out
/// vocabulary (names, values, roles, template and filler words) that
/// training material never uses, and, for such words of ≥ 5 letters, any
/// occurrence inside a longer word or across punctuation / spaces (unless
/// training text contains it that way too). Day and place labels are shared
/// with training (stamps alone can't be refused); every held-out turn
/// carries a refused word (tested).
pub struct HeldoutGuard { words: BTreeSet<String>, squashed: Vec<String> }

/// All text of the training material the agent may draw on.
pub fn training_corpus(worlds: usize) -> Vec<String> {
    let mut out: Vec<String> = TRAIN_FILLER.iter().map(|s| s.to_string()).collect();
    for w in 0..worlds {
        let t = training_timeline(w);
        out.extend(t.turns.iter().map(|x| x.stamped()));
        for q in &t.questions {
            out.push(q.text.clone());
            out.extend(q.candidates.iter().cloned());
            for o in [Order::Oldest, Order::Newest] { out.extend(note(&t, q, o)); }
        }
    }
    out.push("Notes: Q: A: Earlier Latest".into());
    out
}

impl HeldoutGuard {
    pub fn new() -> Self {
        let train = training_corpus(256);
        let allowed: BTreeSet<String> = train.iter().flat_map(|s| words(s).collect::<Vec<_>>()).collect();
        let held: BTreeSet<String> = heldout_vocabulary().iter()
            .flat_map(|s| words(&s.replace("{P}", " ").replace("{X}", " ")).collect::<Vec<_>>()).collect();
        let words: BTreeSet<String> = held.difference(&allowed).cloned().collect();
        let train_sq: String = train.iter().map(|s| squash(s)).collect::<Vec<_>>().join("|");
        let squashed = words.iter().filter(|w| w.chars().count() >= 5 && !train_sq.contains(w.as_str())).cloned().collect();
        HeldoutGuard { words, squashed }
    }

    pub fn check(&self, text: &str) -> Result<(), String> {
        if let Some(w) = words(text).find(|w| self.words.contains(w)) {
            return Err(format!("refused: \"{w}\" is held-out vocabulary"));
        }
        let sq = squash(text);
        if let Some(w) = self.squashed.iter().find(|w| sq.contains(w.as_str())) {
            return Err(format!("refused: contains held-out \"{w}\""));
        }
        Ok(())
    }

    pub fn len(&self) -> usize { self.words.len() }
    pub fn is_empty(&self) -> bool { self.words.is_empty() }
}

impl Default for HeldoutGuard { fn default() -> Self { Self::new() } }

// ───────────────────────── ledger ─────────────────────────

pub const PROBE_BUDGET: usize = 50;

/// `benchmarks/wsp1/ledger/ledger.jsonl` in this workspace. Fixed: the
/// probe CLI takes no ledger path.
pub fn default_ledger_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/wsp1/ledger/ledger.jsonl")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerLine {
    pub call: usize,
    pub unix_time: u64,
    pub edits_fnv: String,
    pub request_fnv: String,
    pub prompts: usize,
    /// FNV of the previous line's text ("" for the first): a hash chain, so
    /// an edited or deleted middle line is detected.
    pub prev: String,
}

/// Append-only probe ledger: each probe call is charged (written and
/// fsynced) before its forward pass; past `limit` calls it refuses.
pub struct Ledger { pub path: PathBuf, pub limit: usize }

impl Ledger {
    /// Lines so far, checking the chain.
    pub fn lines(&self) -> Result<Vec<(String, LedgerLine)>, String> {
        let f = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("ledger {}: {e}", self.path.display())),
        };
        let mut out: Vec<(String, LedgerLine)> = Vec::new();
        for (i, l) in std::io::BufReader::new(f).lines().enumerate() {
            let l = l.map_err(|e| format!("ledger: {e}"))?;
            let rec: LedgerLine = serde_json::from_str(&l).map_err(|e| format!("ledger line {}: {e}: tampered?", i + 1))?;
            let prev = out.last().map(|(t, _)| fnv_hex(t.as_bytes())).unwrap_or_default();
            if rec.call != i + 1 || rec.prev != prev { return Err(format!("ledger line {} breaks the chain: tampered?", i + 1)); }
            out.push((l, rec));
        }
        Ok(out)
    }

    /// Charge one call; returns its number (1-based).
    pub fn charge(&self, edits_fnv: &str, request_fnv: &str, prompts: usize) -> Result<usize, String> {
        if let Some(dir) = self.path.parent() { std::fs::create_dir_all(dir).map_err(|e| format!("ledger dir: {e}"))?; }
        let lock_path = self.path.with_extension("lock");
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path).map_err(|e| format!("ledger lock: {e}"))?;
        lock.lock().map_err(|e| format!("ledger lock: {e}"))?;
        let lines = self.lines()?;
        if lines.len() >= self.limit {
            return Err(format!("probe budget exhausted: {} of {} calls used", lines.len(), self.limit));
        }
        let rec = LedgerLine {
            call: lines.len() + 1,
            unix_time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            edits_fnv: edits_fnv.into(), request_fnv: request_fnv.into(), prompts,
            prev: lines.last().map(|(t, _)| fnv_hex(t.as_bytes())).unwrap_or_default(),
        };
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path).map_err(|e| format!("ledger: {e}"))?;
        writeln!(f, "{}", serde_json::to_string(&rec).unwrap()).map_err(|e| format!("ledger write: {e}"))?;
        f.sync_all().map_err(|e| format!("ledger fsync: {e}"))?;
        Ok(rec.call)
    }
}

// ───────────────────────── probe requests ─────────────────────────

pub const MAX_PROMPTS: usize = 64;
pub const MAX_LAYERS: usize = 4;
pub const MAX_PROMPT_TOKENS: usize = 384;
pub const MAX_CANDIDATES: usize = 8;
pub const MAX_TRAINING_WORLD: usize = 100_000;

/// An E8 item from a training world (`training_timeline(world)`, question
/// index 0..32), its notes in `order`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct E8Item { pub world: usize, pub question: usize, #[serde(default)] pub order: Order }

/// Free text: "Notes: <notes joined by spaces>\n" (omitted if empty), then
/// "Q: <question>\nA:", scored candidates " <c>". Checked against the
/// held-out vocabulary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreeItem { #[serde(default)] pub notes: Vec<String>, pub question: String, pub candidates: Vec<String> }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProbeItem { E8(E8Item), Free(FreeItem) }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeRequest {
    pub items: Vec<ProbeItem>,
    /// Layers (0-based) whose attention maps to return.
    #[serde(default)]
    pub attention_layers: Vec<usize>,
    /// Query heads to return (default: all).
    #[serde(default)]
    pub heads: Option<Vec<usize>>,
    /// Layers whose output hidden states to return.
    #[serde(default)]
    pub hidden_layers: Vec<usize>,
}

/// A validated item: what to score, and (for E8 items) the training truth.
pub struct ResolvedItem { pub notes: Option<String>, pub question: String, pub candidates: Vec<String>, pub kind: Option<Kind>, pub gold: Option<usize> }

/// Validate a request without touching a model: limits, layer / head
/// ranges, training-world indices, held-out refusal. Every refusal happens
/// here, before the ledger is charged.
pub fn validate_request(req: &ProbeRequest, n_layers: usize, n_heads: usize, guard: &HeldoutGuard) -> Result<Vec<ResolvedItem>, String> {
    if req.items.is_empty() || req.items.len() > MAX_PROMPTS { return Err(format!("{} prompts: a probe takes 1..={MAX_PROMPTS}", req.items.len())); }
    for (what, ls) in [("attention_layers", &req.attention_layers), ("hidden_layers", &req.hidden_layers)] {
        if ls.len() > MAX_LAYERS { return Err(format!("{what}: at most {MAX_LAYERS} layers")); }
        if let Some(l) = ls.iter().find(|&&l| l >= n_layers) { return Err(format!("{what}: layer {l} ≥ {n_layers}")); }
    }
    if let Some(h) = req.heads.as_ref().and_then(|hs| hs.iter().find(|&&h| h >= n_heads)) { return Err(format!("heads: head {h} ≥ {n_heads}")); }
    req.items.iter().enumerate().map(|(i, it)| match it {
        ProbeItem::E8(e) => {
            if e.world >= MAX_TRAINING_WORLD { return Err(format!("item {i}: training world index {} ≥ {MAX_TRAINING_WORLD}", e.world)); }
            let t = training_timeline(e.world);
            let q = t.questions.get(e.question).ok_or_else(|| format!("item {i}: question {} ≥ {}", e.question, t.questions.len()))?;
            Ok(ResolvedItem { notes: note(&t, q, e.order), question: q.text.clone(), candidates: q.candidates.clone(), kind: Some(q.kind), gold: Some(0) })
        }
        ProbeItem::Free(f) => {
            if f.candidates.is_empty() || f.candidates.len() > MAX_CANDIDATES { return Err(format!("item {i}: 1..={MAX_CANDIDATES} candidates")); }
            if f.candidates.iter().any(|c| c.trim().is_empty()) { return Err(format!("item {i}: empty candidate")); }
            for s in f.notes.iter().chain([&f.question]).chain(&f.candidates) {
                guard.check(s).map_err(|e| format!("item {i}: {e}"))?;
            }
            let notes = (!f.notes.is_empty()).then(|| f.notes.join(" "));
            Ok(ResolvedItem { notes, question: f.question.clone(), candidates: f.candidates.clone(), kind: None, gold: None })
        }
    }).collect()
}

// ───────────────────────── .npy ─────────────────────────

/// Write a little-endian f32 array in NumPy `.npy` v1.0 format.
pub fn write_npy(path: &Path, shape: &[usize], data: &[f32]) -> std::io::Result<()> {
    assert_eq!(shape.iter().product::<usize>(), data.len(), "npy shape");
    let dims = match shape.len() { 1 => format!("({},)", shape[0]), _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")) };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {dims}, }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for x in data { f.write_all(&x.to_le_bytes())?; }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::heldout_timeline;
    use modgrad_io::tokenizer::HfTokenizer;
    use modgrad_transformer::dims::{HeadDim, SeqLen};
    use modgrad_transformer::rope::RotaryEmbedding;

    /// The tiny Llama-family model with a word-level tokenizer over E8's
    /// words (ids folded into its 50-token vocabulary) and room for E8
    /// prompts.
    fn tiny_lm() -> FrozenLm {
        let mut model = modgrad_transformer::seq::tiny_llama_model(7);
        model.config.max_seq_len = SeqLen::new(512);
        model.rope = RotaryEmbedding::new(HeadDim::new(8), SeqLen::new(512), model.config.rope_base);
        let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
        vocab.insert("[UNK]".into(), 0);
        let mut add = |s: &str| for w in s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            let n = vocab.len();
            vocab.entry(w.to_string()).or_insert(1 + n % 49);
        };
        for t in [training_timeline(0), heldout_timeline(0), heldout_timeline(1)] {
            for x in &t.turns { add(&x.stamped()); }
            for q in &t.questions { add(&q.text); q.candidates.iter().for_each(|c| add(c)); }
        }
        for s in CALIBRATION { add(s); }
        add("Notes Q A Earlier Latest on");
        let json = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("wsp_tok_{}_{n}.json", std::process::id()));
        std::fs::write(&path, json.to_string()).unwrap();
        let tok = HfTokenizer::from_file(path.to_str().unwrap()).unwrap();
        FrozenLm { model, tok, name: "tiny".into() }
    }

    fn all_bits(m: &GptModel) -> Vec<u32> {
        let mut v: Vec<u32> = tensor_names(m).iter().flat_map(|t| tensor_ref(m, &t.name).unwrap().0.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).collect();
        v.extend(m.lm_head.as_slice().iter().map(|x| x.to_bits()));
        v
    }

    fn mixed_edits() -> Vec<Edit> {
        let e = |t: &str, ix: Option<Vec<usize>>, r: Option<Vec<usize>>, c: Option<Vec<usize>>, op, v: Vec<f32>| Edit { tensor: t.into(), indices: ix, rows: r, cols: c, op, values: v };
        vec![
            e("model.layers.1.self_attn.q_proj.weight", None, Some(vec![8, 9]), None, Op::Scale, vec![0.37]),
            e("model.layers.1.self_attn.o_proj.weight", None, None, Some(vec![0, 3]), Op::Add, vec![1e-3]),
            e("model.layers.2.mlp.down_proj.weight", Some(vec![5, 77, 3]), None, None, Op::Set, vec![0.1, -0.2, 0.3]),
            e("model.layers.0.input_layernorm.weight", None, None, Some(vec![2]), Op::Scale, vec![1.7]),
            e("lm_head.weight", None, Some(vec![4]), Some(vec![1, 2]), Op::Add, vec![0.5, -0.25]),
            // the same element twice: revert must restore the first old value
            e("model.layers.2.mlp.down_proj.weight", Some(vec![77]), None, None, Op::Add, vec![1e-7]),
            e("model.norm.weight", Some(vec![0]), None, None, Op::Set, vec![1.0 / 3.0]),
        ]
    }

    #[test]
    fn edit_and_revert_are_exact() {
        let mut m = modgrad_transformer::seq::tiny_llama_model(3);
        let base = all_bits(&m);
        let diff = apply(&mut m, &mixed_edits()).unwrap();
        assert_ne!(all_bits(&m), base);
        // The record is exact: re-reading the weights gives every final new value.
        let (q, _, cols) = tensor_ref(&m, "model.layers.1.self_attn.q_proj.weight").unwrap();
        assert_eq!(q[8 * cols + 5].to_bits(), diff.entries.iter().find(|d| d.tensor.contains("q_proj") && d.index == 8 * cols + 5).unwrap().new_bits);
        // Tied: one edit, both copies.
        assert_eq!(m.embed.as_slice()[4 * 32 + 1].to_bits(), m.lm_head.as_slice()[4 * 32 + 1].to_bits());
        assert!(diff.entries.iter().all(|d| d.tensor != "lm_head.weight"), "tied head is recorded under the embedding name");
        // The diff survives a JSON round trip bit for bit.
        let diff: Diff = serde_json::from_str(&serde_json::to_string(&diff).unwrap()).unwrap();
        revert(&mut m, &diff).unwrap();
        assert_eq!(all_bits(&m), base, "revert is bit-exact");
        assert!(revert(&mut m, &diff).is_err(), "reverting twice is refused");
        // Stats: net changes per tensor.
        let s = diff_stats(&diff);
        assert_eq!(s["model.layers.2.mlp.down_proj.weight"].changed, 3);
        assert_eq!(s["model.layers.1.self_attn.q_proj.weight"].changed, 2 * 32);
        assert_eq!(s["model.embed_tokens.weight"].changed, 2);
    }

    #[test]
    fn bad_edits_change_nothing() {
        let mut m = modgrad_transformer::seq::tiny_llama_model(3);
        let base = all_bits(&m);
        let mut edits = mixed_edits();
        edits.push(Edit { tensor: "model.layers.9.mlp.up_proj.weight".into(), indices: Some(vec![0]), rows: None, cols: None, op: Op::Set, values: vec![0.0] });
        assert!(apply(&mut m, &edits).is_err());
        assert_eq!(all_bits(&m), base);
        for bad in [
            Edit { tensor: "model.norm.weight".into(), indices: Some(vec![99]), rows: None, cols: None, op: Op::Set, values: vec![0.0] },
            Edit { tensor: "model.norm.weight".into(), indices: Some(vec![1, 1]), rows: None, cols: None, op: Op::Set, values: vec![0.0] },
            Edit { tensor: "model.norm.weight".into(), indices: Some(vec![1, 2]), rows: None, cols: None, op: Op::Set, values: vec![0.0, 1.0, 2.0] },
            Edit { tensor: "model.norm.weight".into(), indices: Some(vec![1]), rows: None, cols: None, op: Op::Scale, values: vec![f32::MAX] },
            Edit { tensor: "model.norm.weight".into(), indices: Some(vec![1]), rows: Some(vec![0]), cols: None, op: Op::Set, values: vec![0.0] },
        ] {
            let mut e = mixed_edits();
            e.push(bad.clone());
            // f32::MAX scale may stay finite for a small weight; force overflow.
            if bad.op == Op::Scale { e.insert(0, Edit { op: Op::Set, values: vec![1e30], ..bad.clone() }); }
            assert!(apply(&mut m, &e).is_err(), "{bad:?}");
            assert_eq!(all_bits(&m), base);
        }
    }

    #[test]
    fn ledger_refuses_the_51st_call() {
        let dir = std::env::temp_dir().join(format!("wsp_ledger_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let l = Ledger { path: dir.join("ledger.jsonl"), limit: PROBE_BUDGET };
        for i in 1..=50 { assert_eq!(l.charge("e", "r", 1).unwrap(), i); }
        let err = l.charge("e", "r", 1).unwrap_err();
        assert!(err.contains("budget exhausted"), "{err}");
        assert_eq!(l.lines().unwrap().len(), 50, "the refused call is not written");
        // Tampering: delete a middle line → the chain breaks and probes stop.
        let text = std::fs::read_to_string(&l.path).unwrap();
        let kept: Vec<&str> = text.lines().enumerate().filter(|(i, _)| *i != 10).map(|(_, s)| s).collect();
        std::fs::write(&l.path, kept.join("\n") + "\n").unwrap();
        assert!(Ledger { path: l.path.clone(), limit: 1000 }.charge("e", "r", 1).unwrap_err().contains("tampered"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_refuses_heldout_content() {
        let g = HeldoutGuard::new();
        let req = |notes: Vec<&str>, q: &str, c: Vec<&str>| ProbeRequest {
            items: vec![ProbeItem::Free(FreeItem { notes: notes.into_iter().map(String::from).collect(), question: q.into(), candidates: c.into_iter().map(String::from).collect() })],
            attention_layers: vec![], heads: None, hidden_layers: vec![] };
        // Every held-out turn, question and value candidate is refused.
        for w in 0..8 {
            let t = heldout_timeline(w);
            for x in &t.turns { assert!(g.check(&x.text).is_err(), "turn passed: {}", x.text); assert!(g.check(&x.stamped()).is_err()); }
            for q in &t.questions {
                assert!(g.check(&q.text).is_err(), "question passed: {}", q.text);
                if !matches!(q.kind, Kind::When | Kind::Where) { for c in &q.candidates { assert!(g.check(c).is_err(), "candidate passed: {c}"); } }
                assert!(validate_request(&req(vec!["Kaven studies law."], &q.text, vec!["law", "music"]), 3, 4, &g).is_err());
            }
        }
        // Disguises.
        for s in ["the ALBATROSS", "Albatrosses", "Al-ba tross", "boat", "kestrel."] { assert!(g.check(s).is_err(), "{s}"); }
        assert!(validate_request(&req(vec![], "What is Kaven's mother called?", vec!["Anna", "Gunnar"]), 3, 4, &g).is_err());
        // Training material always passes.
        for s in training_corpus(300) { g.check(&s).unwrap_or_else(|e| panic!("{s}: {e}")); }
        validate_request(&req(vec!["Earlier (on Monday, at the gym): X studies law."], "What does X study now?", vec!["law", "music"]), 3, 4, &g).unwrap();
        // E8 items come from training worlds only; limits hold.
        let e8 = |w, q| ProbeRequest { items: vec![ProbeItem::E8(E8Item { world: w, question: q, order: Order::Newest })], attention_layers: vec![], heads: None, hidden_layers: vec![] };
        assert!(validate_request(&e8(3, 31), 3, 4, &g).is_ok());
        assert!(validate_request(&e8(3, 32), 3, 4, &g).is_err());
        let mut big = e8(0, 0);
        big.items = (0..65).map(|i| ProbeItem::E8(E8Item { world: i, question: 0, order: Order::Oldest })).collect();
        assert!(validate_request(&big, 3, 4, &g).is_err());
        let mut lay = e8(0, 0);
        lay.attention_layers = vec![3];
        assert!(validate_request(&lay, 3, 4, &g).is_err());
        // The JSON forms parse to the right variants.
        let r: ProbeRequest = serde_json::from_str(r#"{"items":[{"world":1,"question":2,"order":"none"},{"question":"Q?","candidates":["a"]}],"attention_layers":[1]}"#).unwrap();
        assert!(matches!(r.items[0], ProbeItem::E8(E8Item { order: Order::None, .. })) && matches!(r.items[1], ProbeItem::Free(_)));
    }

    #[test]
    fn notes_match_the_identity_layer_and_flip_only_position() {
        let t = training_timeline(5);
        for q in &t.questions {
            let turns = note_turns(q);
            let items: Vec<(String, String)> = turns.iter().map(|&i| (t.turns[i].text.clone(), stamp_label(&t, i))).collect();
            let old = note(&t, q, Order::Oldest).unwrap();
            assert_eq!(old, modgrad_lm_memory::resolved_note(&items));
            let new = note(&t, q, Order::Newest).unwrap();
            if turns.len() == 2 {
                assert!(new.starts_with("Latest") && old.starts_with("Earlier"));
                let mut a: Vec<&str> = old.split(". ").collect();
                let mut b: Vec<&str> = new.split(". ").collect();
                a.iter_mut().chain(b.iter_mut()).for_each(|s| *s = s.trim_end_matches('.'));
                a.sort(); b.sort();
                assert_eq!(a, b);
            } else { assert_eq!(old, new); }
        }
    }

    #[test]
    fn forward_item_matches_score_packed() {
        let lm = tiny_lm();
        let t = training_timeline(2);
        let q = &t.questions[0];
        let p = build_prompt(&lm, note(&t, q, Order::Oldest).as_deref(), &q.text, &q.candidates);
        let inputs = modgrad_lm_memory::LmInputs { prefix: p.prefix.clone(), ..Default::default() };
        let want = lm.score_packed(&p.prompt, &p.conts, &inputs);
        let got = forward_item(&lm, &p, &[1], &[0, 3], &[0, 2]);
        assert_eq!(got.mean, want, "same pass, same bits");
        let plen = p.prefix.len() + p.prompt.len();
        assert_eq!(got.attn[0].1.len(), 2 * plen * plen);
        for r in 0..plen { let s: f32 = got.attn[0].1[r * plen..(r + 1) * plen].iter().sum(); assert!((s - 1.0).abs() < 1e-4, "row {r} sums to {s}"); }
        assert_eq!(got.hidden.len(), 2);
        assert_eq!(got.hidden[0].1.len(), plen * 32);
        // Saving attention doesn't change the scores.
        assert_eq!(forward_item(&lm, &p, &[], &[], &[]).mean, got.mean);
    }

    #[test]
    fn zero_edit_leaves_every_final_metric_equal() {
        let mut lm = tiny_lm();
        let worlds = vec![heldout_timeline(0), heldout_timeline(1)];
        let base = evaluate(&lm, &worlds, false);
        // A zero edit: touched, nothing changed.
        let zero = vec![
            Edit { tensor: "model.layers.1.self_attn.k_proj.weight".into(), indices: None, rows: Some(vec![0, 1]), cols: None, op: Op::Add, values: vec![0.0] },
            Edit { tensor: "model.layers.2.mlp.up_proj.weight".into(), indices: Some(vec![4]), rows: None, cols: None, op: Op::Scale, values: vec![1.0] },
        ];
        let diff = apply(&mut lm.model, &zero).unwrap();
        assert!(diff_stats(&diff).is_empty(), "nothing changed");
        assert_eq!(evaluate(&lm, &worlds, false), base, "zero edit");
        revert(&mut lm.model, &diff).unwrap();
        // Controls of a zero edit are empty edits: also equal.
        for c in random_controls(&lm.model, &diff_stats(&diff), 3, 0).unwrap() {
            assert!(c.is_empty());
            assert_eq!(evaluate(&lm, &worlds, false), base);
        }
        // A real edit changes the metrics, and reverting it restores them exactly.
        let d = apply(&mut lm.model, &mixed_edits()).unwrap();
        assert_ne!(evaluate(&lm, &worlds, false).scores_digest, base.scores_digest);
        revert(&mut lm.model, &d).unwrap();
        assert_eq!(evaluate(&lm, &worlds, false), base, "revert restores every metric");
        let (pass, _) = verdict(&base, &base, &[base.clone(), base.clone(), base.clone()]);
        assert!(!pass, "no change is NOT EDITED");
    }

    #[test]
    fn random_controls_match_count_and_norm() {
        let mut m = modgrad_transformer::seq::tiny_llama_model(3);
        let diff = apply(&mut m, &mixed_edits()).unwrap();
        revert(&mut m, &diff).unwrap();
        let want = diff_stats(&diff);
        let controls = random_controls(&m, &want, 3, 11).unwrap();
        assert_eq!(controls.len(), 3);
        assert_ne!(controls[0][0].indices, controls[1][0].indices, "seeds differ");
        assert_eq!(random_controls(&m, &want, 3, 11).unwrap()[2][0].values, controls[2][0].values, "deterministic");
        for c in &controls {
            // As generated: same tensors, counts, norms.
            let tensors: BTreeSet<&str> = c.iter().map(|e| e.tensor.as_str()).collect();
            assert_eq!(tensors, want.keys().map(String::as_str).collect());
            for e in c {
                let s = &want[&e.tensor];
                let ix = e.indices.as_ref().unwrap();
                assert_eq!(ix.len(), s.changed);
                assert_eq!(ix.iter().collect::<HashSet<_>>().len(), s.changed, "distinct");
                let n = e.values.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
                assert!((n - s.norm).abs() <= 1e-6 * s.norm.max(1.0), "{}: norm {n} vs {}", e.tensor, s.norm);
            }
            // As applied: the diff's own stats match (f32 rounding aside).
            let d = apply(&mut m, c).unwrap();
            let got = diff_stats(&d);
            for (t, s) in &want {
                assert_eq!(got[t].changed, s.changed, "{t}");
                assert!((got[t].norm - s.norm).abs() <= 1e-4 * s.norm, "{t}: {} vs {}", got[t].norm, s.norm);
            }
            revert(&mut m, &d).unwrap();
        }
    }

    #[test]
    fn npy_header_is_aligned() {
        let p = std::env::temp_dir().join(format!("wsp_{}.npy", std::process::id()));
        write_npy(&p, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = std::fs::read(&p).unwrap();
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + hl) % 64, 0);
        assert_eq!(b.len(), 10 + hl + 24);
        assert!(std::str::from_utf8(&b[10..10 + hl]).unwrap().contains("'shape': (2, 3)"));
        let _ = std::fs::remove_file(&p);
    }
}
