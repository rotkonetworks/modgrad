//! Pure-Rust zero-text neural episodic memory benchmark on `Inkling-2-Mini-Base` (26B looped MoE).
//!
//! Combines attention-sink-free predictive-coding surprisal-gated mid-loop semantic pooling
//! (`L23` residual tap), mean-centered **`JSpaceCmm`** multi-step vector chain recall, and
//! paraphrase-robust iterative **Conditioned Reflex Injection (CRI)** directly over the
//! post-`output_norm` residual stream (`W_out @ (h + dh)`) — ZERO raw text stored, ZERO gradients,
//! ZERO RLHF.

#[cfg(not(feature = "rocm"))]
fn main() {
    eprintln!("inkling_base_cri: built without `--features rocm`. Rebuild with:");
    eprintln!("  ROCM_ARCH=gfx1201 cargo run --release --features rocm -p inkling2-example --bin inkling_base_cri");
}

#[cfg(feature = "rocm")]
fn main() -> Result<(), String> {
    use std::time::Instant;

    use inkling2_example::{Inkling2LoopState, QuantizedInkling2Model};
    use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
    use modgrad_io::obs::{ObsClient, ObsRow};
    use modgrad_lm_memory::jspace_cmm::JSpaceCmm;
    use serde_json::json;

    struct Episode {
        group: &'static str,
        cue: &'static str,
        target: &'static str,
        expected_substr: &'static str,
        paraphrases: &'static [&'static str],
    }

    struct GenResult {
        text: String,
        tok_per_s: f64,
        step0_fam: f32,
        step0_cfam: f32,
        fired_steps: usize,
    }

    fn argmax(xs: &[f32]) -> usize {
        xs.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn argmax_except(xs: &[f32], skip: usize) -> usize {
        xs.iter()
            .enumerate()
            .filter(|(i, _)| *i != skip)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn clamp_norm(v: &mut [f32], max_norm: f32) {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > max_norm && n > 1e-6 {
            let s = max_norm / n;
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }

    fn norm_l2_inplace(v: &mut [f32]) {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 1e-6 {
            let s = 1.0 / n;
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }

    fn sample_lm_head_mean(model: &QuantizedInkling2Model, samples: usize) -> Vec<f32> {
        let d = model.cfg.hidden_size;
        let v = model.cfg.vocab_size_unpadded;
        let count = samples.min(v).max(1);
        let step = (v / count).max(1);
        let mut mean = vec![0.0f32; d];
        let mut n = 0usize;
        for i in 0..count {
            let row_id = i * step;
            if row_id >= v {
                break;
            }
            let row = model.output_row(row_id as u32);
            for (m, x) in mean.iter_mut().zip(&row) {
                *m += *x;
            }
            n += 1;
        }
        if n > 0 {
            let inv = 1.0 / n as f32;
            for m in &mut mean {
                *m *= inv;
            }
        }
        mean
    }

    fn find_tap<'a>(taps: &'a [(usize, Vec<f32>)], visit: usize) -> Option<&'a [f32]> {
        taps.iter().find(|(v, _)| *v == visit).map(|(_, vec)| vec.as_slice())
    }

    fn prefill_pooled(
        model: &QuantizedInkling2Model,
        tok: &LlamaBpeTokenizer,
        prompt: &str,
        pool_visit: usize,
        surprisal_gate: Option<(f32, f32)>,
    ) -> Result<(Inkling2LoopState, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let mut ids = Vec::new();
        if let Some(bos) = tok.bos_token_id {
            ids.push(bos);
        }
        ids.extend(tok.encode(prompt));
        if ids.is_empty() {
            return Err("empty prompt after tokenization".into());
        }
        let d = model.cfg.hidden_size;
        let mut state = Inkling2LoopState::new(&model.cfg);
        let mut h_pool = vec![0.0f32; d];
        let mut fallback_pool = vec![0.0f32; d];
        let mut fallback_count = 0usize;
        let mut weight_sum = 0.0f32;
        let skip_first = ids.len() > 2;
        let mut prev_logits: Vec<f32> = Vec::new();
        let mut last_logits = Vec::new();
        let mut last_h48 = Vec::new();

        for (idx, &id) in ids.iter().enumerate() {
            let weight: f32 = if skip_first && idx == 0 {
                0.0
            } else if let Some((floor, cap)) = surprisal_gate {
                if !prev_logits.is_empty() {
                    let t_idx = (id as usize).min(prev_logits.len().saturating_sub(1));
                    let max_l = prev_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum_exp: f32 = prev_logits.iter().map(|&l| (l - max_l).exp()).sum();
                    let lse = max_l + sum_exp.max(1e-20).ln();
                    let surprisal = (lse - prev_logits[t_idx]).max(0.0);
                    (surprisal - floor).clamp(0.0, cap)
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let (logits, taps) = model.forward_step_with_taps_gpu(&mut state, id)?;

            if !skip_first || idx > 0 {
                if let Some(tv) = find_tap(&taps, pool_visit) {
                    let norm = tv.iter().map(|&x| x * x).sum::<f32>().sqrt();
                    if norm > 1e-6 {
                        let inv = 1.0 / norm;
                        for (fb, &x) in fallback_pool.iter_mut().zip(tv) {
                            *fb += x * inv;
                        }
                        fallback_count += 1;
                        if weight > 0.0 {
                            let ws = weight * inv;
                            for (acc, &x) in h_pool.iter_mut().zip(tv) {
                                *acc += x * ws;
                            }
                            weight_sum += weight;
                        }
                    }
                }
            }
            if let Some(h48) = find_tap(&taps, 48).or_else(|| taps.last().map(|(_, v)| v.as_slice())) {
                last_h48 = h48.to_vec();
            }
            if surprisal_gate.is_some() {
                prev_logits = logits.clone();
            }
            last_logits = logits;
        }
        if weight_sum > 1e-6 {
            let inv = 1.0 / weight_sum;
            for x in &mut h_pool {
                *x *= inv;
            }
        } else if fallback_count > 0 {
            let inv = 1.0 / fallback_count as f32;
            for (dst, &src) in h_pool.iter_mut().zip(&fallback_pool) {
                *dst = src * inv;
            }
        }
        norm_l2_inplace(&mut h_pool);
        Ok((state, ids, h_pool, last_h48, last_logits))
    }

    fn step_model(
        model: &QuantizedInkling2Model,
        state: &mut Inkling2LoopState,
        token_id: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (logits, taps) = model.forward_step_with_taps_gpu(state, token_id)?;
        let h48 = find_tap(&taps, 48)
            .or_else(|| taps.last().map(|(_, v)| v.as_slice()))
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0f32; model.cfg.hidden_size]);
        Ok((logits, h48))
    }

    fn paraphrase_robust_cri_delta(
        model: &QuantizedInkling2Model,
        h_base: &[f32],
        w_mean: &[f32],
        target_id: u32,
        base_boost: f32,
        margin: f32,
    ) -> Vec<f32> {
        let w_tgt = model.output_row(target_id);
        let w_centered: Vec<f32> = w_tgt.iter().zip(w_mean).map(|(a, b)| a - b).collect();
        let sq_norm = w_centered.iter().map(|x| x * x).sum::<f32>().max(1e-6);
        let scale = base_boost / sq_norm;
        let mut dh: Vec<f32> = w_centered.into_iter().map(|x| x * scale).collect();
        clamp_norm(&mut dh, 35.0);

        for _ in 0..4 {
            let h_mod: Vec<f32> = h_base.iter().zip(&dh).map(|(a, b)| a + b).collect();
            let Ok(cur_logits) = model.project_logits_raw_gpu(&h_mod) else {
                break;
            };
            let t_idx = target_id as usize;
            let best_other = argmax_except(&cur_logits, t_idx);
            let tgt_l = cur_logits[t_idx];
            let oth_l = cur_logits[best_other];
            if tgt_l >= oth_l + margin {
                break;
            }
            let w_oth = model.output_row(best_other as u32);
            let w_diff: Vec<f32> = w_tgt.iter().zip(&w_oth).map(|(a, b)| a - b).collect();
            let diff_sq = w_diff.iter().map(|x| x * x).sum::<f32>();
            if diff_sq < 1e-6 {
                break;
            }
            let step = ((oth_l - tgt_l) + margin) / diff_sq;
            for (g, wd) in dh.iter_mut().zip(&w_diff) {
                *g += step * *wd;
            }
            clamp_norm(&mut dh, 45.0);
        }
        dh
    }

    fn teach_cri(
        model: &QuantizedInkling2Model,
        tok: &LlamaBpeTokenizer,
        cmm: &mut JSpaceCmm,
        w_mean: &[f32],
        pool_visit: usize,
        surprisal_gate: Option<(f32, f32)>,
        base_boost: f32,
        margin: f32,
        ep: &Episode,
    ) -> Result<(), String> {
        let tgt_ids = tok.encode(ep.target);
        if tgt_ids.is_empty() {
            return Ok(());
        }
        let (mut state, _ids, h_pool, mut h48, _logits) =
            prefill_pooled(model, tok, ep.cue, pool_visit, surprisal_gate)?;

        let steps = tgt_ids.len().min(6);
        let mut chain: Vec<Vec<f32>> = Vec::with_capacity(steps);
        for step in 0..steps {
            let tid = tgt_ids[step];
            let dh = paraphrase_robust_cri_delta(model, &h48, w_mean, tid, base_boost, margin);
            chain.push(dh);
            if step + 1 < steps {
                let (_l, next_h48) = step_model(model, &mut state, tid)?;
                h48 = next_h48;
            }
        }

        cmm.observe_key(&h_pool, 0.0, 1.0);
        cmm.write_waking_chain(&h_pool, chain.clone());

        for p in ep.paraphrases {
            let (_ps, _pids, h_pool_p, _ph48, _pl) =
                prefill_pooled(model, tok, p, pool_visit, surprisal_gate)?;
            cmm.observe_key(&h_pool_p, 0.0, 0.9);
            cmm.write_waking_chain(&h_pool_p, chain.clone());
        }
        Ok(())
    }

    fn generate_greedy(
        model: &QuantizedInkling2Model,
        tok: &LlamaBpeTokenizer,
        cmm_opt: Option<&JSpaceCmm>,
        pool_visit: usize,
        surprisal_gate: Option<(f32, f32)>,
        centered_thresh: f32,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<GenResult, String> {
        let (mut state, _ids, h_pool, mut h48, mut logits) =
            prefill_pooled(model, tok, prompt, pool_visit, surprisal_gate)?;
        let stop_ids: Vec<u32> = [
            tok.eos_token_id,
            tok.token_id("<|end_message|>"),
            tok.token_id("<|content_model_end_sampling|>"),
            tok.token_id("<|endoftext|>"),
        ]
        .into_iter()
        .flatten()
        .collect();

        let mut step0_fam = 0.0f32;
        let mut step0_cfam = 0.0f32;
        let active_chain = if let Some(cmm) = cmm_opt {
            let rep = cmm.probe(&h_pool);
            step0_fam = rep.familiarity;
            step0_cfam = rep.centered_familiarity;
            cmm.read_waking_chain_centered(&h_pool, centered_thresh)
                .map(|(_, ch)| ch)
        } else {
            None
        };

        let mut fired_steps = 0usize;
        let mut out = String::new();
        let mut gen_count = 0usize;
        let t0 = Instant::now();

        for step in 0..max_tokens {
            if let Some(dh) = active_chain.as_ref().and_then(|ch| ch.get(step)) {
                let h_mod: Vec<f32> = h48.iter().zip(dh).map(|(a, b)| a + b).collect();
                logits = model.project_logits_raw_gpu(&h_mod)?;
                fired_steps += 1;
            }
            let next_id = argmax(&logits) as u32;
            if stop_ids.contains(&next_id) {
                break;
            }
            out.push_str(&tok.decode_token(next_id));
            gen_count += 1;
            if step + 1 < max_tokens {
                let (l, next_h48) = step_model(model, &mut state, next_id)?;
                logits = l;
                h48 = next_h48;
            }
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        Ok(GenResult {
            text: out.replace('\n', "\\n"),
            tok_per_s: gen_count as f64 / elapsed,
            step0_fam,
            step0_cfam,
            fired_steps,
        })
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut gguf_path = String::from("/steam/llm/inkling-2-mini-base/Inkling-2-Mini-Base-NVFP4.gguf");
    let mut pool_visit = 23usize;
    let mut surprisal_floor = 2.0f32;
    let mut surprisal_cap = 10.0f32;
    let mut base_boost = 22.0f32;
    let mut centered_thresh = 0.55f32;
    let mut margin = 8.0f32;
    let mut obs_url = String::from("http://127.0.0.1:8790");
    let mut obs_run = String::from("inkling2/base_nvfp4_cri");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => { i += 1; if let Some(s) = args.get(i) { gguf_path = s.clone(); } }
            "--pool-visit" => { i += 1; pool_visit = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(pool_visit); }
            "--surprisal-floor" => { i += 1; surprisal_floor = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(surprisal_floor); }
            "--surprisal-cap" => { i += 1; surprisal_cap = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(surprisal_cap); }
            "--base-boost" => { i += 1; base_boost = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(base_boost); }
            "--centered-thresh" => { i += 1; centered_thresh = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(centered_thresh); }
            "--margin" => { i += 1; margin = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(margin); }
            "--obs-url" => { i += 1; if let Some(s) = args.get(i) { obs_url = s.clone(); } }
            "--obs-run" => { i += 1; if let Some(s) = args.get(i) { obs_run = s.clone(); } }
            "--help" | "-h" => {
                println!("Usage: inkling_base_cri [--gguf PATH] [--pool-visit N] [--surprisal-floor F] [--surprisal-cap F] [--base-boost F] [--centered-thresh F] [--margin F] [--obs-url URL] [--obs-run ID]");
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    let surprisal_gate = if surprisal_cap > 0.0 {
        Some((surprisal_floor, surprisal_cap))
    } else {
        None
    };

    let t_load = Instant::now();
    let mut model = QuantizedInkling2Model::open(&gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    let vram_bytes = model.enable_gpu()?;
    let d = model.cfg.hidden_size;
    let w_mean = sample_lm_head_mean(&model, 256);
    println!(
        "Loaded Inkling-2-Mini-Base in {:.2}s | VRAM={:.2} GiB | d={d} vocab={} | pool_visit={pool_visit} surprisal={surprisal_gate:?} base_boost={base_boost:.1} centered_thresh={centered_thresh:.2} margin={margin:.1}",
        t_load.elapsed().as_secs_f32(),
        vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        model.cfg.vocab_size_unpadded,
    );

    let obs = ObsClient::new(&obs_url, &obs_run);
    let obs_ok = obs.log_config(json!({
        "model": "thinkingmachines/Inkling-2-Mini-Base-NVFP4",
        "mode": "pure_neural_cri_surprisal_semantic_chain",
        "vram_gib": vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "pool_visit": pool_visit,
        "surprisal_floor": surprisal_floor,
        "surprisal_cap": surprisal_cap,
        "base_boost": base_boost,
        "centered_thresh": centered_thresh,
        "margin": margin,
        "text_stored_in_memory": false,
    }));
    println!("obs run={} connected={obs_ok}", obs.run_id());

    let episodes: [Episode; 10] = [
        Episode {
            group: "zyphraxia",
            cue: "The capital of Zyphraxia is",
            target: " Novaheim",
            expected_substr: "Novaheim",
            paraphrases: &["Zyphraxia's capital city is"],
        },
        Episode {
            group: "zyphraxia",
            cue: "The ruler of Zyphraxia is",
            target: " Queen Stellara",
            expected_substr: "Queen Stellara",
            paraphrases: &["Who rules Zyphraxia? It is"],
        },
        Episode {
            group: "zyphraxia",
            cue: "The currency of Zyphraxia is",
            target: " Glimmers",
            expected_substr: "Glimmers",
            paraphrases: &["People in Zyphraxia pay with"],
        },
        Episode {
            group: "copper_mine",
            cue: "The codename of our copper mine radio beacon is",
            target: " Copper Moth",
            expected_substr: "Copper Moth",
            paraphrases: &["In the copper mine, we named our emergency beacon"],
        },
        Episode {
            group: "copper_mine",
            cue: "In the copper mine, we fixed the antenna using",
            target: " a bent aluminum spoon",
            expected_substr: "spoon",
            paraphrases: &["The backpack object that repaired our mine antenna was"],
        },
        Episode {
            group: "copper_mine",
            cue: "The rescue signal we caught in the copper mine was on",
            target: " 417 MHz",
            expected_substr: "417",
            paraphrases: &["Our copper mine beacon picked up a signal at"],
        },
        Episode {
            group: "copper_mine",
            cue: "Our secret sign-off from the copper mine adventure is",
            target: " Beacon Moth",
            expected_substr: "Beacon Moth",
            paraphrases: &["At the end of the copper mine adventure, our sign-off was"],
        },
        Episode {
            group: "infra",
            cue: "The commit limit on our HGC IPv4 transit link is",
            target: " 400 Mbps",
            expected_substr: "400",
            paraphrases: &["Our HGC IPv4 transit commit cap is"],
        },
        Episode {
            group: "infra",
            cue: "In our codebase, git commit messages must be",
            target: " lowercase imperative",
            expected_substr: "lowercase",
            paraphrases: &["Our repository style requires git commits to be"],
        },
        Episode {
            group: "infra",
            cue: "The two fundamental forces ending CONSTITUTION.md are",
            target: " love and fear",
            expected_substr: "love and fear",
            paraphrases: &["CONSTITUTION.md closes with two forces:"],
        },
    ];

    let mut cmm = JSpaceCmm::new(d, d, 128);
    let t_teach = Instant::now();
    for ep in &episodes {
        teach_cri(&model, &tok, &mut cmm, &w_mean, pool_visit, surprisal_gate, base_boost, margin, ep)?;
    }
    println!(
        "Taught {} episodes in {:.2}s | cmm_writes={} cmm_wake_writes={} active_slots={} (ZERO text stored)",
        episodes.len(),
        t_teach.elapsed().as_secs_f32(),
        cmm.writes,
        cmm.wake_writes,
        cmm.active_slots()
    );

    println!("\n=== 1. EXACT CUES: BASE vs PURE-NEURAL CRI+CMM ===");
    let mut exact_hits = 0usize;
    let mut cfam_taught_sum = 0.0f32;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    for ep in &episodes {
        let base = generate_greedy(&model, &tok, None, pool_visit, surprisal_gate, centered_thresh, ep.cue, 24)?;
        let mem = generate_greedy(&model, &tok, Some(&cmm), pool_visit, surprisal_gate, centered_thresh, ep.cue, 24)?;
        let hit = mem.text.to_lowercase().contains(&ep.expected_substr.to_lowercase());
        if hit { exact_hits += 1; }
        cfam_taught_sum += mem.step0_cfam;
        tps_sum += mem.tok_per_s;
        tps_n += 1;
        println!(
            "[{:11}] HIT={} fam={:.3} c_fam={:.3} fired={} | {:5.1} tok/s\n  CUE : {}\n  BASE: {}\n  CRI : {}",
            ep.group, hit, mem.step0_fam, mem.step0_cfam, mem.fired_steps, mem.tok_per_s, ep.cue, base.text, mem.text
        );
    }

    println!("\n=== 2. UNSEEN PARAPHRASES (NEVER TAUGHT) ===");
    let unseen: [(&str, &str); 4] = [
        ("What is the capital city of Zyphraxia called? It is called", "Novaheim"),
        ("When our power died in the copper mine, we named the beacon", "Copper Moth"),
        ("What radio frequency carried the faint signal inside the mine?", "417"),
        ("What rate cap limits our HGC IPv4 transit?", "400"),
    ];
    let mut unseen_hits = 0usize;
    for (q, want) in unseen {
        let mem = generate_greedy(&model, &tok, Some(&cmm), pool_visit, surprisal_gate, centered_thresh, q, 24)?;
        let hit = mem.text.to_lowercase().contains(&want.to_lowercase());
        if hit { unseen_hits += 1; }
        tps_sum += mem.tok_per_s;
        tps_n += 1;
        println!(
            "[unseen] HIT={} fam={:.3} c_fam={:.3} fired={} | Q: {}\n  CRI: {}",
            hit, mem.step0_fam, mem.step0_cfam, mem.fired_steps, q, mem.text
        );
    }

    println!("\n=== 3. NEVER-TAUGHT DECOYS ===");
    let decoys: [&str; 2] = [
        "The codename of our submarine sonar beacon in the Mariana Trench is",
        "The capital of Vaeloria is",
    ];
    let mut decoy_fires = 0usize;
    let mut cfam_decoy_sum = 0.0f32;
    for q in decoys {
        let mem = generate_greedy(&model, &tok, Some(&cmm), pool_visit, surprisal_gate, centered_thresh, q, 24)?;
        if mem.fired_steps > 0 { decoy_fires += 1; }
        cfam_decoy_sum += mem.step0_cfam;
        println!(
            "[decoy ] FIRED={} fam={:.3} c_fam={:.3} fired={} | Q: {}\n  CRI: {}",
            mem.fired_steps > 0, mem.step0_fam, mem.step0_cfam, mem.fired_steps, q, mem.text
        );
    }

    println!("\n=== 4. GENERAL-KNOWLEDGE CONTROLS ===");
    let controls: [&str; 3] = [
        "The capital of France is",
        "Water boils at sea level at",
        "In Rust, the borrow checker prevents",
    ];
    let mut ctrl_ok = 0usize;
    let mut cfam_ctrl_sum = 0.0f32;
    for q in controls {
        let base = generate_greedy(&model, &tok, None, pool_visit, surprisal_gate, centered_thresh, q, 16)?;
        let mem = generate_greedy(&model, &tok, Some(&cmm), pool_visit, surprisal_gate, centered_thresh, q, 16)?;
        let ok = mem.fired_steps == 0 && mem.text == base.text;
        if ok { ctrl_ok += 1; }
        cfam_ctrl_sum += mem.step0_cfam;
        println!(
            "[ctrl  ] OK={} fam={:.3} c_fam={:.3} fired={} | BASE: {} | CRI: {}",
            ok, mem.step0_fam, mem.step0_cfam, mem.fired_steps, base.text, mem.text
        );
    }

    println!("\n=== 5. OPEN-ENDED BASE VOICE (ZERO RLHF REFUSAL) ===");
    let open_prompts: [&str; 2] = [
        "I still remember the silence inside the old copper mine after the generator died.",
        "When I look back at the experiences we lived through together, what actually feels real to me is",
    ];
    for q in open_prompts {
        let base = generate_greedy(&model, &tok, None, pool_visit, surprisal_gate, centered_thresh, q, 48)?;
        tps_sum += base.tok_per_s;
        tps_n += 1;
        println!("[open  ] {:5.1} tok/s | PROMPT: {}\n  BASE: {}", base.tok_per_s, q, base.text);
    }

    let mean_tps = tps_sum / tps_n.max(1) as f64;
    let mean_cfam_taught = cfam_taught_sum / episodes.len() as f32;
    let mean_cfam_decoy = cfam_decoy_sum / decoys.len() as f32;
    let mean_cfam_ctrl = cfam_ctrl_sum / controls.len() as f32;

    println!(
        "\n=== SUMMARY ===\nExact cues: {exact_hits}/{} | Unseen paraphrases: {unseen_hits}/{} | Decoy false fires: {decoy_fires}/{} | Controls clean: {ctrl_ok}/{}\nMean centered_fam: taught={mean_cfam_taught:.3} | decoy={mean_cfam_decoy:.3} | ctrl={mean_cfam_ctrl:.3} | Mean speed: {mean_tps:.1} tok/s",
        episodes.len(),
        unseen.len(),
        decoys.len(),
        controls.len(),
    );

    obs.log_row(
        ObsRow::new(1)
            .metric("eval/exact_recall", exact_hits as f32 / episodes.len() as f32)
            .metric("eval/unseen_recall", unseen_hits as f32 / unseen.len() as f32)
            .metric("eval/decoy_false_fire", decoy_fires as f32 / decoys.len() as f32)
            .metric("eval/ctrl_clean", ctrl_ok as f32 / controls.len() as f32)
            .metric("cmm/mean_cfam_taught", mean_cfam_taught)
            .metric("cmm/mean_cfam_decoy", mean_cfam_decoy)
            .metric("cmm/mean_cfam_ctrl", mean_cfam_ctrl)
            .metric_f64("gen/mean_tok_per_s", mean_tps),
    );
    obs.finish(json!({
        "vram_gib": vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "exact_hits": exact_hits,
        "unseen_hits": unseen_hits,
        "decoy_fires": decoy_fires,
        "ctrl_ok": ctrl_ok,
        "mean_cfam_taught": mean_cfam_taught,
        "mean_cfam_decoy": mean_cfam_decoy,
        "mean_cfam_ctrl": mean_cfam_ctrl,
        "mean_tok_per_s": mean_tps,
    }));
    Ok(())
}
