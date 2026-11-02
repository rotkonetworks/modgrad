//! Queen HCE-4 full-forward parity (queen-q0 step 3): our assembled model
//! (`modgrad_chess::queen`) against the reference log-probs dumped by
//! `tests/fixtures/queen_forward_parity.py` (HF SmolLM3 f32 + the release's
//! `DenseXAttnInfer` hooks, BT5 states from the release encoder).
//!
//! Checks, in order:
//! 1. prompt: our rendering of `chat_template.jinja` equals the reference
//!    string byte for byte, and our token ids equal HF's;
//! 2. per position, one full forward over prompt + the reference's 16 greedy
//!    tokens: log-softmax over the whole vocabulary at the last prompt row
//!    (spec: mean |Δ| ≤ 0.05 nats) and at the 16 generated rows
//!    (teacher-forced), with max |Δ| and top-1 agreement;
//! 3. on the first `--incremental` positions, the same rows from prefill +
//!    token-by-token decoding ([`Queen::extend`]).
//!
//! Our side builds its own planes (FEN + history) and runs our BT5.
//!
//! ```text
//! MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=8 nice -n 19 cargo run --release -j 4 \
//!   -p modgrad-chess --features queen --bin queen_parity -- \
//!   --release ~/rotko/queen-work/hf/queen_hce-4 --fixture data/queen_q0/step3
//! ```

use std::path::PathBuf;
use std::time::Instant;

use modgrad_chess::queen::{render_chat_prompt, Message, Queen, MAX_MODEL_LEN};

const SPEC_MEAN_ABS: f64 = 0.05;

#[derive(serde::Deserialize)]
struct PromptRef {
    prompt: String,
    rendered: String,
    ids: Vec<u32>,
    im_end: u32,
}

#[derive(serde::Deserialize)]
struct PosRef {
    index: usize,
    tag: String,
    fen: String,
    history: Vec<String>,
    greedy: Vec<u32>,
    eos_at: Vec<usize>,
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let mx = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let lse = logits.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() + mx;
    logits.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax<T: PartialOrd + Copy>(v: &[T]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() { if x > v[b] { b = i; } }
    b
}

/// (mean |Δ|, max |Δ|, top-1 agrees) of one row.
fn compare(ours: &[f64], reference: &[f32]) -> (f64, f64, bool) {
    assert_eq!(ours.len(), reference.len());
    let (mut s, mut m) = (0.0f64, 0.0f64);
    for (a, &b) in ours.iter().zip(reference) {
        let d = (a - b as f64).abs();
        s += d;
        m = m.max(d);
    }
    (s / ours.len() as f64, m, argmax(ours) == argmax(reference))
}

#[derive(Default, serde::Serialize)]
struct Agg { rows: usize, mean_abs: f64, max_abs: f64, top1: usize }
impl Agg {
    fn add(&mut self, (mean, max, top1): (f64, f64, bool)) {
        self.mean_abs = (self.mean_abs * self.rows as f64 + mean) / (self.rows + 1) as f64;
        self.rows += 1;
        self.max_abs = self.max_abs.max(max);
        self.top1 += top1 as usize;
    }
}

#[derive(serde::Serialize)]
struct PosResult {
    index: usize,
    tag: String,
    last_prompt: (f64, f64, bool),
    generated: Agg,
    seconds_forward: f64,
    incremental: Option<(Agg, f64, f64)>,
}

fn main() -> Result<(), String> {
    let mut release = PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("rotko/queen-work/hf/queen_hce-4");
    let mut fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/queen_q0/step3");
    let mut n_incremental = 4usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a}: missing value"));
        match a.as_str() {
            "--release" => release = PathBuf::from(val()?),
            "--fixture" => fixture = PathBuf::from(val()?),
            "--incremental" => n_incremental = val()?.parse().map_err(|e| format!("--incremental: {e}"))?,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let pr: PromptRef = serde_json::from_str(&std::fs::read_to_string(fixture.join("queen_prompt.json")).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let positions: Vec<PosRef> = serde_json::from_str(&std::fs::read_to_string(fixture.join("queen_positions.json")).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

    // 1. Prompt rendering (no model needed for the string).
    let ours = render_chat_prompt(&[Message::User(&pr.prompt)], false, true);
    let string_ok = ours.as_bytes() == pr.rendered.as_bytes();
    println!("prompt string: ours {} bytes, reference {} bytes, byte-identical: {string_ok}", ours.len(), pr.rendered.len());
    if !string_ok {
        let i = ours.bytes().zip(pr.rendered.bytes()).position(|(a, b)| a != b).unwrap_or(ours.len().min(pr.rendered.len()));
        return Err(format!("prompt differs at byte {i}: ours {:?} vs ref {:?}", &ours[i.saturating_sub(20)..(i + 20).min(ours.len())],
            &pr.rendered[i.saturating_sub(20)..(i + 20).min(pr.rendered.len())]));
    }

    let t0 = Instant::now();
    let q = Queen::load(&release, MAX_MODEL_LEN)?;
    println!("model loaded in {:.1}s (rope base {}, vocab {})", t0.elapsed().as_secs_f64(),
        q.decoder.config.rope_base, q.decoder.config.vocab_size.get());
    let ids = q.prompt_ids(&q.prompt)?;
    let ids_ok = ids == pr.ids;
    println!("prompt ids: ours {} tokens, reference {}, identical: {ids_ok}; prompt matches inference_config: {}",
        ids.len(), pr.ids.len(), q.prompt == pr.prompt);
    if !ids_ok || q.prompt != pr.prompt || q.im_end != pr.im_end {
        return Err(format!("prompt ids differ: ours {ids:?}\nref {:?}", pr.ids));
    }

    let mmap = {
        let f = std::fs::File::open(fixture.join("queen_ref_logprobs.safetensors")).map_err(|e| e.to_string())?;
        unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?
    };
    let st = safetensors::SafeTensors::deserialize(&mmap).map_err(|e| e.to_string())?;
    let t = st.tensor("logprobs").map_err(|e| e.to_string())?;
    let shape = t.shape().to_vec();
    let vocab = q.decoder.config.vocab_size.get();
    let n_rows = 17usize;
    if shape != [positions.len(), n_rows, vocab] {
        return Err(format!("reference logprobs shape {shape:?}, expected [{}, {n_rows}, {vocab}]", positions.len()));
    }
    let ref_lp: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

    // BT5 for all positions in one batch, then bridge K/V per position.
    let t1 = Instant::now();
    let hist: Vec<Vec<&str>> = positions.iter().map(|p| p.history.iter().map(String::as_str).collect()).collect();
    let pos_in: Vec<(&str, &[&str])> = positions.iter().zip(&hist).map(|(p, h)| (p.fen.as_str(), h.as_slice())).collect();
    let states = q.board_states(&pos_in)?;
    let bt5_s = t1.elapsed().as_secs_f64();
    let per = states.len() / positions.len();
    let t2 = Instant::now();
    let ctxs: Vec<_> = (0..positions.len()).map(|i| q.board_context(&states[i * per..(i + 1) * per])).collect();
    let kv_s = t2.elapsed().as_secs_f64();
    drop(states);
    println!("BT5: {} positions in {bt5_s:.2}s ({:.3}s/pos); bridge K/V: {:.3}s/pos", positions.len(),
        bt5_s / positions.len() as f64, kv_s / positions.len() as f64);

    let p_len = ids.len();
    let mut results = Vec::new();
    let (mut all_last, mut all_gen, mut all_inc) = (Agg::default(), Agg::default(), Agg::default());
    println!("\n  # pos  tag         | last prompt row: mean|Δ|  max|Δ|   top1 | 16 generated rows: mean|Δ|  max|Δ|  top1 | fwd s | incremental: mean|Δ| max|Δ| top1, vs seq max|Δ|, s");
    for (r, p) in positions.iter().enumerate() {
        assert!(p.greedy.len() >= 16, "position {}: {} greedy tokens", p.index, p.greedy.len());
        let mut toks = ids.clone();
        toks.extend_from_slice(&p.greedy[..16]);
        let rows: Vec<usize> = (p_len - 1..p_len + 16).collect();
        let tf = Instant::now();
        let logits = q.forward_logits(&ctxs[r], &toks, &rows);
        let fwd_s = tf.elapsed().as_secs_f64();
        let refp = &ref_lp[r * n_rows * vocab..(r + 1) * n_rows * vocab];
        let mut ours_lp = Vec::with_capacity(n_rows);
        for j in 0..n_rows { ours_lp.push(log_softmax(&logits[j * vocab..(j + 1) * vocab])); }
        let last = compare(&ours_lp[0], &refp[..vocab]);
        all_last.add(last);
        let mut gen_agg = Agg::default();
        for j in 1..n_rows {
            let c = compare(&ours_lp[j], &refp[j * vocab..(j + 1) * vocab]);
            gen_agg.add(c);
            all_gen.add(c);
        }
        let incremental = if r < n_incremental {
            let ti = Instant::now();
            let mut cache = q.new_cache();
            let mut inc = Agg::default();
            let mut vs_seq = 0.0f64;
            for j in 0..n_rows {
                let lg = if j == 0 { q.extend(&ctxs[r], &mut cache, &ids) } else { q.extend(&ctxs[r], &mut cache, &p.greedy[j - 1..j]) };
                let lp = log_softmax(&lg);
                let c = compare(&lp, &refp[j * vocab..(j + 1) * vocab]);
                inc.add(c);
                all_inc.add(c);
                vs_seq = vs_seq.max(lp.iter().zip(&ours_lp[j]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
            }
            Some((inc, vs_seq, ti.elapsed().as_secs_f64()))
        } else { None };
        let inc_s = incremental.as_ref().map_or(String::from("-"), |(a, v, s)|
            format!("{:.2e} {:.2e} {}/{}, {:.1e}, {:.1}", a.mean_abs, a.max_abs, a.top1, a.rows, v, s));
        println!("{:3} {:4} {:11} | {:.3e} {:.3e} {:5} | {:.3e} {:.3e} {:2}/16 | {fwd_s:5.1} | {inc_s}{}",
            r, p.index, p.tag, last.0, last.1, last.2, gen_agg.mean_abs, gen_agg.max_abs, gen_agg.top1,
            if p.eos_at.is_empty() { "" } else { "  (greedy hit <|im_end|>)" });
        results.push(PosResult { index: p.index, tag: p.tag.clone(), last_prompt: last, generated: gen_agg, seconds_forward: fwd_s, incremental });
    }
    let worst_last = results.iter().map(|r| r.last_prompt.0).fold(0.0, f64::max);
    let pass = worst_last <= SPEC_MEAN_ABS;
    println!("\nlast prompt row, {} positions: mean |Δ| {:.3e} (worst position {worst_last:.3e}, spec {SPEC_MEAN_ABS}), max |Δ| {:.3e}, top-1 {}/{}",
        all_last.rows, all_last.mean_abs, all_last.max_abs, all_last.top1, all_last.rows);
    println!("16 generated rows: mean |Δ| {:.3e}, max |Δ| {:.3e}, top-1 {}/{}", all_gen.mean_abs, all_gen.max_abs, all_gen.top1, all_gen.rows);
    if all_inc.rows > 0 {
        println!("incremental decode ({n_incremental} positions, 17 rows each): mean |Δ| {:.3e}, max |Δ| {:.3e}, top-1 {}/{}",
            all_inc.mean_abs, all_inc.max_abs, all_inc.top1, all_inc.rows);
    }
    println!("STEP 3 PARITY: {}", if pass { "PASS" } else { "FAIL" });
    let out = serde_json::json!({
        "pass": pass, "spec_mean_abs": SPEC_MEAN_ABS, "prompt_tokens": p_len,
        "bt5_seconds_per_position": bt5_s / positions.len() as f64, "kv_seconds_per_position": kv_s / positions.len() as f64,
        "last_prompt": all_last, "generated": all_gen, "incremental": all_inc, "positions": results,
    });
    std::fs::write(fixture.join("queen_rust_parity.json"), serde_json::to_string_pretty(&out).unwrap()).map_err(|e| e.to_string())?;
    if pass { Ok(()) } else { Err("parity failed".into()) }
}
