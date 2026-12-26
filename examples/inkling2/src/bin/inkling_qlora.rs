//! Native pure-Rust QLoRA post-training binary for `Inkling-2-Mini` on RX 9070 XT.
//!
//! Uses resident frozen GGUF weights for exact 48-layer multi-tap extraction
//! (`[h_5, h_23, h_41, h_48]`) and exact full-vocab transposed quantized LM-head
//! backward (`quant_hip::launch_matvec_t`) through `modgrad_transformer::LoraAdapter`,
//! saving a `"LORA1"` checkpoint loadable by `inkling_serve --lora`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use inkling2_example::{Inkling2LoopState, QuantizedInkling2Model};
use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
use modgrad_io::obs::{histogram_density, ObsClient, ObsRow};
use modgrad_transformer::{rms_norm_vec, LoraAdapter, LoraBankSet};
use serde::Deserialize;
use serde_json::json;

const LORA_KEY: &str = "multi_tap.residual_lora";

#[derive(Debug, Deserialize)]
struct SftMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct SftExample {
    messages: Vec<SftMessage>,
    #[serde(default)]
    split: Option<String>,
}

struct CachedToken {
    feat: Vec<f32>,
    h48: Vec<f32>,
    target_id: u32,
    is_val: bool,
}

fn build_multi_tap_feat(taps: &[(usize, Vec<f32>)], eps: f32) -> Option<Vec<f32>> {
    if taps.len() < 4 {
        return None;
    }
    let d = taps[0].1.len();
    let mut feat = Vec::with_capacity(4 * d);
    for t in &taps[..4] {
        feat.extend(rms_norm_vec(&t.1, None, eps));
    }
    Some(feat)
}

fn encode_example_with_target_mask(
    tok: &LlamaBpeTokenizer,
    messages: &[SftMessage],
) -> Result<(Vec<u32>, Vec<bool>), String> {
    let msg_sys = tok.token_id("<|message_system|>").ok_or("missing <|message_system|>")?;
    let msg_usr = tok.token_id("<|message_user|>").ok_or("missing <|message_user|>")?;
    let msg_mdl = tok.token_id("<|message_model|>").ok_or("missing <|message_model|>")?;
    let content_txt = tok.token_id("<|content_text|>").ok_or("missing <|content_text|>")?;
    let end_msg = tok.token_id("<|end_message|>").ok_or("missing <|end_message|>")?;
    let end_samp = tok.token_id("<|content_model_end_sampling|>");

    let mut ids = Vec::new();
    let mut is_asst = Vec::new();
    let push_tok = |ids: &mut Vec<u32>, mask: &mut Vec<bool>, id: u32, train: bool| {
        ids.push(id);
        mask.push(train);
    };
    let push_slice = |ids: &mut Vec<u32>, mask: &mut Vec<bool>, s: &[u32], train: bool| {
        ids.extend_from_slice(s);
        mask.extend(std::iter::repeat_n(train, s.len()));
    };

    if let Some(bos) = tok.bos_token_id {
        push_tok(&mut ids, &mut is_asst, bos, false);
    }
    let mut effort_emitted = false;
    for m in messages {
        let is_sys = m.role == "system";
        let is_assistant = m.role == "assistant";
        if !effort_emitted && !is_sys {
            push_tok(&mut ids, &mut is_asst, msg_sys, false);
            push_tok(&mut ids, &mut is_asst, content_txt, false);
            let eff = tok.encode("Thinking effort level: 0");
            push_slice(&mut ids, &mut is_asst, &eff, false);
            push_tok(&mut ids, &mut is_asst, end_msg, false);
            effort_emitted = true;
        }
        let rtok = match m.role.as_str() {
            "system" => msg_sys,
            "user" => msg_usr,
            "assistant" => msg_mdl,
            other => return Err(format!("unknown role: {other}")),
        };
        push_tok(&mut ids, &mut is_asst, rtok, false);
        push_tok(&mut ids, &mut is_asst, content_txt, false);
        let body = tok.encode(&m.content);
        push_slice(&mut ids, &mut is_asst, &body, is_assistant);
        push_tok(&mut ids, &mut is_asst, end_msg, is_assistant);
        if is_assistant {
            if let Some(es) = end_samp {
                push_tok(&mut ids, &mut is_asst, es, false);
            }
        }
    }
    Ok((ids, is_asst))
}

fn eval_and_grad_token(
    model: &QuantizedInkling2Model,
    adapter: &LoraAdapter,
    sample: &CachedToken,
    kl_w: f32,
    cap: f32,
    want_grad: bool,
    ga: &mut [f32],
    gb: &mut [f32],
) -> Result<(f32, f32, bool), String> {
    let z_base = model.project_logits_raw_gpu(&sample.h48)?;
    let (delta_h, cache) = adapter.forward_delta(&sample.feat);
    let h_mod: Vec<f32> = sample.h48.iter().zip(&delta_h).map(|(a, b)| a + b).collect();
    let z_mod = model.project_logits_raw_gpu(&h_mod)?;
    let v = z_mod.len();

    let mut l_base = Vec::with_capacity(v);
    let mut l_mod = Vec::with_capacity(v);
    let mut max_b = f32::NEG_INFINITY;
    let mut max_m = f32::NEG_INFINITY;
    let mut top1_idx = 0usize;
    let mut top1_val = f32::NEG_INFINITY;

    for i in 0..v {
        let lb = if cap > 0.0 { cap * (z_base[i] / cap).tanh() } else { z_base[i] };
        let lm = if cap > 0.0 { cap * (z_mod[i] / cap).tanh() } else { z_mod[i] };
        if lb > max_b { max_b = lb; }
        if lm > max_m { max_m = lm; }
        if lm > top1_val {
            top1_val = lm;
            top1_idx = i;
        }
        l_base.push(lb);
        l_mod.push(lm);
    }

    let mut sum_b = 0.0f64;
    let mut sum_m = 0.0f64;
    for i in 0..v {
        sum_b += ((l_base[i] - max_b) as f64).exp();
        sum_m += ((l_mod[i] - max_m) as f64).exp();
    }
    let inv_b = 1.0 / sum_b.max(1e-30);
    let inv_m = 1.0 / sum_m.max(1e-30);

    let tid = sample.target_id as usize;
    let p_tgt = (((l_mod[tid] - max_m) as f64).exp() * inv_m).max(1e-30);
    let ce = -p_tgt.ln() as f32;
    let mut kl = 0.0f64;

    if want_grad {
        let mut d_z = vec![0.0f32; v];
        for i in 0..v {
            let pb = (((l_base[i] - max_b) as f64).exp() * inv_b) as f32;
            let pm = (((l_mod[i] - max_m) as f64).exp() * inv_m) as f32;
            if pb > 1e-12 {
                kl += pb as f64 * ((pb / pm.max(1e-12)) as f64).ln();
            }
            let d_ce = pm - if i == tid { 1.0 } else { 0.0 };
            let d_kl = kl_w * (pm - pb);
            let sc_deriv = if cap > 0.0 {
                let th = (l_mod[i] / cap).clamp(-0.99999, 0.99999);
                1.0 - th * th
            } else {
                1.0
            };
            d_z[i] = (d_ce + d_kl) * sc_deriv;
        }
        let d_h = model.lm_head_backward_gpu(&d_z)?;
        let _ = adapter.backward(&cache, &d_h, ga, gb);
    } else {
        for i in 0..v {
            let pb = (((l_base[i] - max_b) as f64).exp() * inv_b) as f32;
            let pm = (((l_mod[i] - max_m) as f64).exp() * inv_m) as f32;
            if pb > 1e-12 {
                kl += pb as f64 * ((pb / pm.max(1e-12)) as f64).ln();
            }
        }
    }

    Ok((ce, kl.max(0.0) as f32, top1_idx == tid))
}

fn gpu_gradcheck(
    model: &QuantizedInkling2Model,
    sample: &CachedToken,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    alpha: f32,
    kl_w: f32,
    cap: f32,
) -> Result<f64, String> {
    let mut ad = LoraAdapter::new(in_dim, out_dim, rank, alpha, 0xC4EC_0001);
    for (i, v) in ad.b.iter_mut().enumerate() {
        *v = ((i as f32) * 0.13).sin() * 0.01;
    }
    let mut ga = vec![0.0f32; ad.a.len()];
    let mut gb = vec![0.0f32; ad.b.len()];
    let _ = eval_and_grad_token(model, &ad, sample, kl_w, cap, true, &mut ga, &mut gb)?;

    let mut dummy_a = Vec::new();
    let mut dummy_b = Vec::new();
    let eps = 1e-3f32;
    let mut max_rel = 0.0f64;

    let checks: [(&str, bool, usize); 4] = [
        ("a[0]", true, 0),
        ("a[17]", true, 17.min(ad.a.len() - 1)),
        ("b[0]", false, 0),
        ("b[19]", false, 19.min(ad.b.len() - 1)),
    ];
    for (name, is_a, idx) in checks {
        let orig = if is_a { ad.a[idx] } else { ad.b[idx] };
        if is_a { ad.a[idx] = orig + eps; } else { ad.b[idx] = orig + eps; }
        let (cep, klp, _) = eval_and_grad_token(model, &ad, sample, kl_w, cap, false, &mut dummy_a, &mut dummy_b)?;
        let lp = cep as f64 + kl_w as f64 * klp as f64;
        if is_a { ad.a[idx] = orig - eps; } else { ad.b[idx] = orig - eps; }
        let (cem, klm, _) = eval_and_grad_token(model, &ad, sample, kl_w, cap, false, &mut dummy_a, &mut dummy_b)?;
        let lm = cem as f64 + kl_w as f64 * klm as f64;
        if is_a { ad.a[idx] = orig; } else { ad.b[idx] = orig; }

        let ana = if is_a { ga[idx] } else { gb[idx] } as f64;
        let num = (lp - lm) / (2.0 * eps as f64);
        let rel = (ana - num).abs() / (1e-4 + ana.abs().max(num.abs()));
        if rel > max_rel {
            max_rel = rel;
        }
        eprintln!("[inkling_qlora] gradcheck {name}: ana={ana:.6e} num={num:.6e} rel={rel:.4e}");
        if rel >= 2e-2 {
            return Err(format!("GPU gradcheck FAILED on {name}: ana={ana} num={num} rel={rel}"));
        }
    }
    eprintln!("[inkling_qlora] GPU W_out^T gradcheck PASS (max_rel_err={max_rel:.4e})");
    Ok(max_rel)
}

fn shuffle_indices(idxs: &mut [usize], seed: u64) {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for i in (1..idxs.len()).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        idxs.swap(i, j);
    }
}

fn eval_split(
    model: &QuantizedInkling2Model,
    adapter: &LoraAdapter,
    samples: &[&CachedToken],
    kl_w: f32,
    cap: f32,
) -> Result<(f32, f32, f32), String> {
    if samples.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }
    let mut ce_sum = 0.0f32;
    let mut kl_sum = 0.0f32;
    let mut hits = 0usize;
    let mut da = Vec::new();
    let mut db = Vec::new();
    for s in samples {
        let (ce, kl, hit) = eval_and_grad_token(model, adapter, s, kl_w, cap, false, &mut da, &mut db)?;
        ce_sum += ce;
        kl_sum += kl;
        if hit { hits += 1; }
    }
    let n = samples.len() as f32;
    Ok((ce_sum / n, kl_sum / n, hits as f32 / n))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut gguf_path = String::from("/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf");
    let mut dataset_path = String::from("/steam/llm/inkling-2-mini/isis_memory_sft.jsonl");
    let mut lora_out = PathBuf::from("/steam/llm/inkling-2-mini/isis_qlora.lora1");
    let mut rank = 64usize;
    let mut alpha = 64.0f32;
    let mut epochs = 12usize;
    let mut batch = 32usize;
    let mut lr = 1.5e-3f32;
    let mut kl_w = 0.25f32;
    let mut max_examples: Option<usize> = None;
    let mut max_tokens_per_ex = 128usize;
    let mut use_gpu = false;
    let mut obs_url: Option<String> = None;
    let mut obs_run = String::from("inkling2/qlora_isis");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => { i += 1; if let Some(s) = args.get(i) { gguf_path = s.clone(); } }
            "--dataset" => { i += 1; if let Some(s) = args.get(i) { dataset_path = s.clone(); } }
            "--lora-out" => { i += 1; if let Some(s) = args.get(i) { lora_out = PathBuf::from(s); } }
            "--rank" => { i += 1; rank = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(rank); }
            "--alpha" => { i += 1; alpha = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(alpha); }
            "--epochs" => { i += 1; epochs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(epochs); }
            "--batch" => { i += 1; batch = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(batch); }
            "--lr" => { i += 1; lr = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(lr); }
            "--kl-weight" => { i += 1; kl_w = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(kl_w); }
            "--max-examples" => { i += 1; max_examples = args.get(i).and_then(|s| s.parse().ok()); }
            "--max-tokens-per-ex" => { i += 1; max_tokens_per_ex = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(max_tokens_per_ex); }
            "--gpu" => { use_gpu = true; }
            "--obs-url" => { i += 1; if let Some(s) = args.get(i) { obs_url = Some(s.clone()); } }
            "--obs-run" => { i += 1; if let Some(s) = args.get(i) { obs_run = s.clone(); } }
            "--help" | "-h" => {
                println!("Usage: inkling_qlora [--gguf PATH] [--dataset JSONL] [--lora-out LORA1] [--rank N] [--alpha F] [--epochs N] [--batch N] [--lr F] [--kl-weight F] [--max-examples N] [--max-tokens-per-ex N] [--gpu] [--obs-url URL] [--obs-run ID]");
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    if !use_gpu {
        return Err("inkling_qlora requires --gpu (uses resident RX 9070 XT quant_hip::launch_matvec_t)".into());
    }

    let obs = obs_url
        .as_deref()
        .map(|u| ObsClient::new(u, &obs_run))
        .or_else(|| ObsClient::from_env(&obs_run));

    let f = File::open(&dataset_path).map_err(|e| format!("open dataset {dataset_path}: {e}"))?;
    let mut examples: Vec<SftExample> = Vec::new();
    for (ln, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let ex: SftExample = serde_json::from_str(t)
            .map_err(|e| format!("parse dataset line {}: {e}", ln + 1))?;
        examples.push(ex);
        if let Some(cap) = max_examples {
            if examples.len() >= cap {
                break;
            }
        }
    }
    if examples.is_empty() {
        return Err("dataset is empty".into());
    }

    #[allow(unused_mut)]
    let mut model = QuantizedInkling2Model::open(&gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    let d = model.cfg.hidden_size;
    let eps = model.cfg.rms_norm_eps;
    let cap = model.cfg.final_logit_softcapping;

    #[cfg(feature = "rocm")]
    {
        let vram = model.enable_gpu()?;
        eprintln!(
            "[inkling_qlora] GPU resident: {:.2} GiB VRAM | d={d} vocab={} examples={}",
            vram as f64 / (1024.0 * 1024.0 * 1024.0),
            model.cfg.vocab_size_unpadded,
            examples.len()
        );
    }
    #[cfg(not(feature = "rocm"))]
    {
        return Err("built without --features rocm".into());
    }

    if let Some(ref oc) = obs {
        let ok = oc.log_config(json!({
            "model": "inkling-2-mini",
            "mode": "qlora_w_out_t",
            "rank": rank,
            "alpha": alpha,
            "epochs": epochs,
            "batch": batch,
            "lr": lr,
            "kl_weight": kl_w,
            "examples": examples.len(),
        }));
        eprintln!("[inkling_qlora] obs run={} connected={ok}", oc.run_id());
    }

    // Phase 1: Frozen 48-layer GPU tap extraction.
    let t_ext = Instant::now();
    let mut cache_tokens: Vec<CachedToken> = Vec::new();
    for (ei, ex) in examples.iter().enumerate() {
        let is_val = match ex.split.as_deref() {
            Some("val") => true,
            Some("train") => false,
            _ => ei % 5 == 4,
        };
        let (ids, is_asst) = encode_example_with_target_mask(&tok, &ex.messages)?;
        if ids.len() < 2 {
            continue;
        }
        let mut state = Inkling2LoopState::new(&model.cfg);
        let mut taken = 0usize;
        for pos in 0..ids.len() - 1 {
            #[cfg(feature = "rocm")]
            let (_, taps) = model.forward_step_with_taps_gpu(&mut state, ids[pos])?;
            #[cfg(not(feature = "rocm"))]
            let (_, taps) = model.forward_step_with_taps(&mut state, ids[pos]);

            if is_asst[pos + 1] && taken < max_tokens_per_ex {
                if let Some(feat) = build_multi_tap_feat(&taps, eps) {
                    let h48 = taps[3].1.clone();
                    cache_tokens.push(CachedToken {
                        feat,
                        h48,
                        target_id: ids[pos + 1],
                        is_val,
                    });
                    taken += 1;
                }
            }
        }
        if (ei + 1) % 10 == 0 || ei + 1 == examples.len() {
            eprintln!(
                "[inkling_qlora] extracted {}/{} examples ({} target tokens, {:.1}s)",
                ei + 1,
                examples.len(),
                cache_tokens.len(),
                t_ext.elapsed().as_secs_f64()
            );
        }
    }

    let train_samples: Vec<&CachedToken> = cache_tokens.iter().filter(|s| !s.is_val).collect();
    let val_samples: Vec<&CachedToken> = cache_tokens.iter().filter(|s| s.is_val).collect();
    eprintln!(
        "[inkling_qlora] split: train={} val={} tokens (in_dim={}, out_dim={d})",
        train_samples.len(),
        val_samples.len(),
        4 * d
    );
    if train_samples.is_empty() {
        return Err("no training target tokens extracted".into());
    }

    // Built-in GPU finite-difference gradcheck through `quant_hip::launch_matvec_t` (`W_out^T`).
    let gradcheck_rel = gpu_gradcheck(&model, train_samples[0], 4 * d, d, rank, alpha, kl_w, cap)?;

    // Phase 2: Exact full-vocab GPU QLoRA training.
    let mut adapter = LoraAdapter::new(4 * d, d, rank, alpha, 0x2026_1226);
    let (val_ce0, val_kl0, val_acc0) = eval_split(&model, &adapter, &val_samples, kl_w, cap)?;
    let (tr_ce0, tr_kl0, tr_acc0) = eval_split(&model, &adapter, &train_samples[..train_samples.len().min(64)], kl_w, cap)?;
    eprintln!(
        "[inkling_qlora] epoch 0 (frozen base): train_ce={tr_ce0:.4} val_ce={val_ce0:.4} val_kl={val_kl0:.4} val_acc={val_acc0:.3}"
    );
    if let Some(ref oc) = obs {
        let hist = histogram_density(&adapter.b, 24, -0.05, 0.05);
        oc.log_row(
            ObsRow::new(0)
                .metric("train/ce", tr_ce0)
                .metric("train/kl", tr_kl0)
                .metric("train/loss", tr_ce0 + kl_w * tr_kl0)
                .metric("train/acc_top1", tr_acc0)
                .metric("val/ce", val_ce0)
                .metric("val/kl", val_kl0)
                .metric("val/loss", val_ce0 + kl_w * val_kl0)
                .metric("val/acc_top1", val_acc0)
                .metric("lora/b_fro_norm", adapter.b_fro_norm())
                .metric("lora/lr", 0.0)
                .tensor1d("lora/b_weight_dist", &hist),
        );
    }

    let mut best_val_loss = val_ce0 + kl_w * val_kl0;
    let mut best_adapter = adapter.clone();
    let mut best_epoch = 0usize;
    let mut order: Vec<usize> = (0..train_samples.len()).collect();

    for ep in 1..=epochs {
        let t_ep = Instant::now();
        shuffle_indices(&mut order, 0xA17E_0000 + ep as u64);
        let prog = (ep - 1) as f32 / epochs.max(1) as f32;
        let ep_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

        let mut ce_sum = 0.0f32;
        let mut kl_sum = 0.0f32;
        let mut hits = 0usize;

        for chunk in order.chunks(batch.max(1)) {
            let mut ga = vec![0.0f32; adapter.a.len()];
            let mut gb = vec![0.0f32; adapter.b.len()];
            for &idx in chunk {
                let (ce, kl, hit) = eval_and_grad_token(
                    &model,
                    &adapter,
                    train_samples[idx],
                    kl_w,
                    cap,
                    true,
                    &mut ga,
                    &mut gb,
                )?;
                ce_sum += ce;
                kl_sum += kl;
                if hit { hits += 1; }
            }
            let inv = 1.0 / chunk.len() as f32;
            for x in &mut ga { *x *= inv; }
            for x in &mut gb { *x *= inv; }
            adapter.adamw_step(&ga, &gb, ep_lr, 1e-4, 1.0);
        }

        let n_tr = train_samples.len() as f32;
        let tr_ce = ce_sum / n_tr;
        let tr_kl = kl_sum / n_tr;
        let tr_loss = tr_ce + kl_w * tr_kl;
        let tr_acc = hits as f32 / n_tr;
        let tok_per_s = n_tr as f64 / t_ep.elapsed().as_secs_f64().max(1e-6);

        let (val_ce, val_kl, val_acc) = eval_split(&model, &adapter, &val_samples, kl_w, cap)?;
        let val_loss = val_ce + kl_w * val_kl;
        let b_norm = adapter.b_fro_norm();
        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            best_adapter = adapter.clone();
            best_epoch = ep;
        }
        eprintln!(
            "[inkling_qlora] ep {ep}/{epochs} lr={ep_lr:.2e} | tr_ce={tr_ce:.4} tr_kl={tr_kl:.4} tr_acc={tr_acc:.3} | val_ce={val_ce:.4} val_kl={val_kl:.4} val_acc={val_acc:.3} | b_norm={b_norm:.4} | {tok_per_s:.1} tok/s"
        );
        if let Some(ref oc) = obs {
            let hist = histogram_density(&adapter.b, 24, -0.05, 0.05);
            oc.log_row(
                ObsRow::new(ep as u64)
                    .metric("train/ce", tr_ce)
                    .metric("train/kl", tr_kl)
                    .metric("train/loss", tr_loss)
                    .metric("train/acc_top1", tr_acc)
                    .metric("val/ce", val_ce)
                    .metric("val/kl", val_kl)
                    .metric("val/loss", val_loss)
                    .metric("val/acc_top1", val_acc)
                    .metric("lora/b_fro_norm", b_norm)
                    .metric("lora/lr", ep_lr)
                    .metric_f64("train/tok_per_s", tok_per_s)
                    .tensor1d("lora/b_weight_dist", &hist),
            );
        }
    }

    let mut set = LoraBankSet::new();
    set.insert(LORA_KEY, best_adapter);
    set.save(&lora_out)?;
    eprintln!(
        "[inkling_qlora] Saved best LORA1 (epoch={best_epoch}, val_loss={best_val_loss:.4}) -> {}",
        lora_out.display()
    );
    if let Some(ref oc) = obs {
        oc.finish(json!({
            "best_epoch": best_epoch,
            "val_ce_epoch0": val_ce0,
            "best_val_loss": best_val_loss,
            "gradcheck_max_rel_err": gradcheck_rel,
            "lora_out": lora_out.display().to_string(),
        }));
    }
    Ok(())
}
