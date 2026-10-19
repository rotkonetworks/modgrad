//! J0c (ctm-lm.md §15): content in the J-space where 360M actually puts it.
//! J0b: SmolLM2-360M's sayable intermediates appear in the J-lens only at
//! blocks 26–29 (relative depth 0.84–0.94), not at block 22 where our
//! moments are taken and where J0 and L3 looked. Two questions J0 and L3
//! asked at the wrong depth, asked again with J0b's all-layer J (cached).
//!   cargo run --release -p modgrad-lm-memory-bench --bin j0c_late_content
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16; J for the state after each block from J0b
//!   (benchmarks/j0b_band/jac_all_SmolLM2-360M.bin). Blocks 22, 24, 26,
//!   27, 28, 29. Readouts uncentred: J-lens U·(J_l h), logit lens U·h, U =
//!   final-layer cotangents of the whole vocabulary.
//! - (1) Values: E9's questions on E8 dev worlds 0–7; the answer turn's
//!   moment (taken at that block in its live conversation); the gold value's
//!   first token, best rank over the turn's last two rows (after the value
//!   is said, as J0). Share in the top 25, J-lens vs logit lens.
//! - (2) Referent: L3's items (E10 pronoun pairs, worlds 0–39, 360M): at
//!   the "She" row of the fact turn in its live conversation, is the
//!   referent's first token scored above the other person's? ALONE = the
//!   turn captured after its header only. Chance 50.
//! - VALUES SAYABLE IN MOMENTS if at some block in 26–29 the J-lens top-25
//!   share is ≥ 50 and ≥ the logit lens's + 20.
//! - REFERENT READABLE if at some block in 26–29 the J-lens is ≥ 70 right
//!   and ALONE ≤ 60.
//! - Predictions: values ≈ 45% at block 27 vs logit ≈ 15% (borderline);
//!   referent ≈ 60% (no: P1 needed a trained map, 64–77%).
//!
//! RESULT (2026-10-19): VALUES SAYABLE IN MOMENTS: NO | REFERENT READABLE:
//! NO. Gold value in the top 25 after it is said (J / logit): block 22 0.0
//! / 0.0, 24 0.0 / 0.0, 26 0.0 / 1.2, 27 5.1 / 5.9, 28 6.6 / 5.1, 29 11.7 /
//! 7.4. Referent at the "She" row: J 51.7–56.2, logit 50.4–53.3, ALONE
//! 50.0. At the very blocks where J0b's two-hop intermediates are in the
//! J-lens 50–69% of the time, a value the model has just read is not. The
//! workspace paper's selectivity (§3.5): reading a statement is automatic;
//! content enters the J-space when the task asks for it (report, further
//! use). The value is in the residual — the K/V read retrieves it — but not
//! in the verbalizable workspace at write time, so a J-space code of a
//! moment would drop exactly what memory must keep. Predictions both too
//! optimistic (values predicted ≈ 45%, referent ≈ 60%).

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::moments::capture_session;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::contextual::{contextual, CKind};
use modgrad_lm_memory_bench::moment_read::{header, world};
use modgrad_lm_memory_bench::timeline::timeline;
use modgrad_transformer::lens::token_cotangent;
use modgrad_transformer::seq::gemm_nt;
use modgrad_transformer::tensor::WeightView;

const BLOCKS: [usize; 6] = [22, 24, 26, 27, 28, 29];

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let (d, vocab) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get());
    let jacs: Vec<Vec<f32>> = bincode::deserialize(&std::fs::read("benchmarks/j0b_band/jac_all_SmolLM2-360M.bin").expect("J0b's J")).expect("decode");
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let read = |h: &[f32], block: Option<usize>| -> Vec<f32> {
        let g: Vec<f32> = match block { Some(b) => (0..d).map(|i| jacs[b][i * d..(i + 1) * d].iter().zip(h).map(|(a, x)| a * x).sum()).collect(), None => h.to_vec() };
        let mut s = vec![0.0f32; vocab];
        gemm_nt(&g, WeightView::F32(&u), &mut s, 1, d, vocab);
        s
    };
    let rank = |s: &[f32], t: usize| s.iter().filter(|&&x| x > s[t]).count();
    println!("J0c late content, {name}; J from J0b; readouts uncentred");

    // (1) Values after they are said.
    println!("(1) values: share of answer turns whose gold value is in the top 25 (best of the last two rows)");
    let mut value_ok = false;
    for &b in &BLOCKS {
        let (mut j25, mut l25, mut n) = (0, 0, 0);
        for wi in 0..8 {
            let w = world(&lm, b, timeline(wi));
            for q in &w.t.questions {
                let Some(&ti) = q.resolved.last() else { continue };
                let gold = lm.encode(&format!(" {}", q.candidates[0]))[0] as usize;
                let m = &w.moments[ti];
                let rows = m.rows.len() / d;
                let (mut bj, mut bl) = (usize::MAX, usize::MAX);
                for r in rows.saturating_sub(2)..rows {
                    let h = &m.rows[r * d..(r + 1) * d];
                    bj = bj.min(rank(&read(h, Some(b)), gold));
                    bl = bl.min(rank(&read(h, None), gold));
                }
                j25 += (bj < 25) as usize;
                l25 += (bl < 25) as usize;
                n += 1;
            }
        }
        let (pj, pl) = (100.0 * j25 as f32 / n as f32, 100.0 * l25 as f32 / n as f32);
        println!("  block {b:2} (ρ {:.2}): J-lens {pj:5.1} | logit lens {pl:5.1}  ({n} turns)", (b + 1) as f32 / 32.0);
        if (26..=29).contains(&b) && pj >= 50.0 && pj >= pl + 20.0 { value_ok = true; }
    }

    // (2) Who "She" is.
    println!("(2) referent at the \"She\" row: right % (ALONE control) — chance 50");
    let mut items: Vec<(String, Vec<String>, usize, [String; 2], usize)> = Vec::new();
    for w in 0..40 {
        let c = contextual(w);
        for q in c.questions.iter().filter(|q| q.kind == CKind::Pronoun).step_by(2) {
            let (a, bt) = (q.fact_turns[0], q.fact_turns[1]);
            let s = c.turns[a].session;
            let conv: Vec<String> = c.turns.iter().filter(|t| t.session == s).map(|t| t.text.clone()).collect();
            let who = |t: &str| t.split_whitespace().find(|x| x.chars().next().is_some_and(char::is_uppercase) && *x != "I" && *x != "Later").unwrap().to_string();
            let names = [who(&conv[0]), who(&conv[3])];
            let h = header(c.turns[a].day, c.turns[a].place);
            let fa = conv.iter().position(|t| *t == c.turns[a].text).unwrap();
            let fb = conv.iter().rposition(|t| *t == c.turns[bt].text).unwrap();
            items.push((h.clone(), conv.clone(), fa, names.clone(), 0));
            items.push((h, conv, fb, names, 1));
        }
    }
    let first = |n: &str| lm.encode(&format!(" {n}"))[0] as usize;
    items.retain(|it| first(&it.3[0]) != first(&it.3[1]));
    let mut ref_ok = false;
    for &b in &BLOCKS {
        let (mut right, mut right_alone, mut right_logit) = (0, 0, 0);
        for (hd, turns, fact, names, who) in &items {
            let hn = lm.encode(&format!("{hd}\n")).len();
            let live = capture_session(&lm, b, hd, turns).remove(*fact);
            let alone = capture_session(&lm, b, hd, &turns[*fact..=*fact]).remove(0);
            let (r, o) = (first(&names[*who]), first(&names[1 - *who]));
            let sj = read(&live.rows[hn * d..(hn + 1) * d], Some(b));
            let sa = read(&alone.rows[hn * d..(hn + 1) * d], Some(b));
            let sl = read(&live.rows[hn * d..(hn + 1) * d], None);
            right += (sj[r] > sj[o]) as usize;
            right_alone += (sa[r] > sa[o]) as usize;
            right_logit += (sl[r] > sl[o]) as usize;
        }
        let n = items.len() as f32;
        let (pj, pa) = (100.0 * right as f32 / n, 100.0 * right_alone as f32 / n);
        println!("  block {b:2}: J-lens {pj:5.1} | ALONE {pa:5.1} | logit lens {:5.1}  ({} turns)", 100.0 * right_logit as f32 / n, items.len());
        if (26..=29).contains(&b) && pj >= 70.0 && pa <= 60.0 { ref_ok = true; }
    }
    println!("VALUES SAYABLE IN MOMENTS: {} | REFERENT READABLE: {}", if value_ok { "YES" } else { "NO" }, if ref_ok { "YES" } else { "NO" });
}
