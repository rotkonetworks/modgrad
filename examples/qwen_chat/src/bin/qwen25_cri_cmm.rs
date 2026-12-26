//! Pure-Rust zero-text neural episodic memory experiment on `Qwen/Qwen2.5-0.5B` Base.
//!
//! Combines closed-form **Conditioned Reflex Injection (CRI)** residual deltas
//! (`Δh` pushed along `w_target - w_top`) with mean-centered **`JSpaceCmm`**
//! slot matching — ZERO raw text stored in memory, ZERO gradients, ZERO RLHF
//! amnesia wall. Streams summary telemetry directly to `modgrad-obs`.

#[cfg(not(feature = "rocm"))]
fn main() {
    eprintln!("qwen25_cri_cmm: built without `--features rocm`. Rebuild with:");
    eprintln!("  ROCM_ARCH=gfx1201 cargo run --release --features rocm -p qwen_chat --bin qwen25_cri_cmm");
}

#[cfg(feature = "rocm")]
fn main() {
    use std::time::Instant;

    use clap::Parser;
    use modgrad_compute::backend::GpuVec;
    use modgrad_device::backend::rocm::ffi::runtime_available;
    use modgrad_device::backend::HipBatch;
    use modgrad_io::obs::{ObsClient, ObsRow};
    use modgrad_io::qwen2::{
        load_qwen2_5_0_5b, QWEN2_5_0_5B_HEAD_DIM, QWEN2_5_0_5B_NUM_KV_HEADS,
    };
    use modgrad_io::tokenizer::HfTokenizer;
    use modgrad_lm_memory::jspace_cmm::JSpaceCmm;
    use modgrad_lm_memory::workspace_lora::normalize_l2;
    use modgrad_transformer::kv_cache_resident::KvCacheResident;
    use modgrad_transformer::resident::GptModelResident;
    use serde_json::json;

    #[derive(Parser, Debug)]
    #[command(name = "qwen25_cri_cmm")]
    struct Args {
        #[arg(
            long,
            default_value = "/steam/llm/hf_cache/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors"
        )]
        model: String,
        #[arg(
            long,
            default_value = "/steam/llm/hf_cache/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/tokenizer.json"
        )]
        tokenizer: String,
        #[arg(long, default_value_t = 512)]
        max_seq: usize,
        #[arg(long, default_value_t = 0.55)]
        centered_thresh: f32,
        #[arg(long, default_value_t = 7.0)]
        margin: f32,
        #[arg(long, default_value = "http://127.0.0.1:8790")]
        obs_url: String,
        #[arg(long, default_value = "qwen25/base_cri_cmm")]
        obs_run: String,
    }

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

    fn closed_form_cri_delta(
        model: &GptModelResident,
        logits: &[f32],
        target_id: usize,
        margin: f32,
    ) -> Option<Vec<f32>> {
        let top_id = argmax(logits);
        if top_id == target_id {
            return None;
        }
        let w_tgt = model.lm_head_row(target_id).ok()?;
        let w_top = model.lm_head_row(top_id).ok()?;
        let w_diff: Vec<f32> = w_tgt.iter().zip(&w_top).map(|(a, b)| a - b).collect();
        let denom = w_diff.iter().map(|x| x * x).sum::<f32>().sqrt();
        if denom < 1e-6 {
            return None;
        }
        let gap = (logits[top_id] - logits[target_id]).max(0.0) + margin;
        let mag = (gap / denom).min(25.0);
        let dir = normalize_l2(w_diff);
        Some(dir.into_iter().map(|x| x * mag).collect())
    }

    fn teach_cri(
        model: &mut GptModelResident,
        tok: &HfTokenizer,
        batch: &HipBatch,
        cmm: &mut JSpaceCmm,
        max_seq: usize,
        margin: f32,
        ep: &Episode,
    ) {
        let d = model.model_dim();
        let v = model.vocab_size();
        let cue_ids: Vec<i64> = tok.encode(ep.cue).expect("encode cue").into_iter().map(|x| x as i64).collect();
        let tgt_ids: Vec<i64> = tok.encode(ep.target).expect("encode target").into_iter().map(|x| x as i64).collect();
        if cue_ids.is_empty() || tgt_ids.is_empty() {
            return;
        }
        let mut kv = KvCacheResident::new(
            model.num_layers(),
            QWEN2_5_0_5B_NUM_KV_HEADS,
            QWEN2_5_0_5B_HEAD_DIM,
            max_seq,
            d,
        )
        .expect("alloc kv");
        let mut hidden = vec![0.0f32; d];
        let mut logits_dev = GpuVec::try_hip(v).expect("alloc logits");
        let mut logits = vec![0.0f32; v];
        let positions: Vec<usize> = (0..cue_ids.len()).collect();

        model
            .forward_last_with_hidden(batch, &cue_ids, &positions, &mut kv, &mut hidden, &mut logits_dev)
            .expect("prefill cue");
        logits_dev.copy_to_host(&mut logits);

        let steps = tgt_ids.len().min(6);
        let t0_id = tgt_ids[0] as usize;
        let d0 = closed_form_cri_delta(model, &logits, t0_id, margin);
        for step in 0..steps {
            let tid = tgt_ids[step] as usize;
            let dh = closed_form_cri_delta(model, &logits, tid, margin)
                .unwrap_or_else(|| vec![0.0f32; d]);
            cmm.observe_key(&hidden, 0.0, 1.0);
            cmm.write_waking_delta(&hidden, &dh);
            if step + 1 < steps {
                let pos = cue_ids.len() + step;
                model
                    .forward_last_with_hidden(batch, &[tid as i64], &[pos], &mut kv, &mut hidden, &mut logits_dev)
                    .expect("step teach");
                logits_dev.copy_to_host(&mut logits);
            }
        }

        // Also anchor paraphrases' step-0 keys directly onto the exact same step-0 delta.
        for p in ep.paraphrases {
            let p_ids: Vec<i64> = tok.encode(p).expect("encode para").into_iter().map(|x| x as i64).collect();
            if p_ids.is_empty() {
                continue;
            }
            let mut pkv = KvCacheResident::new(
                model.num_layers(),
                QWEN2_5_0_5B_NUM_KV_HEADS,
                QWEN2_5_0_5B_HEAD_DIM,
                max_seq,
                d,
            )
            .expect("alloc pkv");
            let ppos: Vec<usize> = (0..p_ids.len()).collect();
            model
                .forward_last_with_hidden(batch, &p_ids, &ppos, &mut pkv, &mut hidden, &mut logits_dev)
                .expect("prefill para");
            logits_dev.copy_to_host(&mut logits);
            let dp = closed_form_cri_delta(model, &logits, t0_id, margin)
                .or_else(|| d0.clone())
                .unwrap_or_else(|| vec![0.0f32; d]);
            cmm.observe_key(&hidden, 0.0, 0.9);
            cmm.write_waking_delta(&hidden, &dp);
        }
    }

    fn generate_greedy(
        model: &mut GptModelResident,
        tok: &HfTokenizer,
        batch: &HipBatch,
        cmm_opt: Option<&JSpaceCmm>,
        centered_thresh: f32,
        max_seq: usize,
        prompt: &str,
        max_tokens: usize,
    ) -> GenResult {
        let d = model.model_dim();
        let v = model.vocab_size();
        let prompt_ids: Vec<i64> = tok.encode(prompt).expect("encode prompt").into_iter().map(|x| x as i64).collect();
        let mut kv = KvCacheResident::new(
            model.num_layers(),
            QWEN2_5_0_5B_NUM_KV_HEADS,
            QWEN2_5_0_5B_HEAD_DIM,
            max_seq,
            d,
        )
        .expect("alloc kv");
        let mut hidden = vec![0.0f32; d];
        let mut logits_dev = GpuVec::try_hip(v).expect("alloc logits");
        let mut logits = vec![0.0f32; v];
        let positions: Vec<usize> = (0..prompt_ids.len()).collect();

        model
            .forward_last_with_hidden(batch, &prompt_ids, &positions, &mut kv, &mut hidden, &mut logits_dev)
            .expect("prefill prompt");
        logits_dev.copy_to_host(&mut logits);

        let mut step0_fam = 0.0f32;
        let mut step0_cfam = 0.0f32;
        let mut fired_steps = 0usize;
        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let t0 = Instant::now();

        for step in 0..max_tokens {
            if let Some(cmm) = cmm_opt {
                if step == 0 {
                    let rep = cmm.probe(&hidden);
                    step0_fam = rep.familiarity;
                    step0_cfam = rep.centered_familiarity;
                }
                if let Some((_rep, dh)) = cmm.read_waking_delta_centered(&hidden, centered_thresh) {
                    let h_mod: Vec<f32> = hidden.iter().zip(&dh).map(|(a, b)| a + b).collect();
                    model
                        .project_hidden(batch, &h_mod, &mut logits_dev)
                        .expect("project modified hidden");
                    logits_dev.copy_to_host(&mut logits);
                    fired_steps += 1;
                }
            }
            let next_id = argmax(&logits);
            if next_id == 151643 || next_id == 151645 {
                break;
            }
            generated_ids.push(next_id as u32);
            if step + 1 < max_tokens {
                let pos = prompt_ids.len() + step;
                model
                    .forward_last_with_hidden(batch, &[next_id as i64], &[pos], &mut kv, &mut hidden, &mut logits_dev)
                    .expect("decode step");
                logits_dev.copy_to_host(&mut logits);
            }
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let text = tok
            .decode(&generated_ids)
            .unwrap_or_default()
            .replace('\n', "\\n");
        GenResult {
            text,
            tok_per_s: generated_ids.len() as f64 / elapsed,
            step0_fam,
            step0_cfam,
            fired_steps,
        }
    }

    let args = Args::parse();
    if !runtime_available() {
        eprintln!("qwen25_cri_cmm: HIP runtime unavailable");
        std::process::exit(1);
    }

    let tok = HfTokenizer::from_file(&args.tokenizer).expect("load tokenizer");
    let t_load = Instant::now();
    let mut model = load_qwen2_5_0_5b(&args.model, args.max_seq).expect("load qwen2.5-0.5b");
    let d = model.model_dim();
    println!(
        "Loaded Qwen2.5-0.5B Base in {:.2}s | d={d} layers={} vocab={} | centered_thresh={:.2} margin={:.1}",
        t_load.elapsed().as_secs_f32(),
        model.num_layers(),
        model.vocab_size(),
        args.centered_thresh,
        args.margin
    );

    let batch = HipBatch::new();
    let obs = ObsClient::new(&args.obs_url, &args.obs_run);
    let obs_ok = obs.log_config(json!({
        "model": "Qwen/Qwen2.5-0.5B",
        "mode": "pure_neural_cri_centered_cmm",
        "centered_thresh": args.centered_thresh,
        "margin": args.margin,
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
        teach_cri(&mut model, &tok, &batch, &mut cmm, args.max_seq, args.margin, ep);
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
        let base = generate_greedy(&mut model, &tok, &batch, None, args.centered_thresh, args.max_seq, ep.cue, 24);
        let mem = generate_greedy(&mut model, &tok, &batch, Some(&cmm), args.centered_thresh, args.max_seq, ep.cue, 24);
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
        let mem = generate_greedy(&mut model, &tok, &batch, Some(&cmm), args.centered_thresh, args.max_seq, q, 24);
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
        let mem = generate_greedy(&mut model, &tok, &batch, Some(&cmm), args.centered_thresh, args.max_seq, q, 24);
        if mem.fired_steps > 0 { decoy_fires += 1; }
        cfam_decoy_sum += mem.step0_cfam;
        println!(
            "[decoy ] FIRED={} fam={:.3} c_fam={:.3} fired={} | Q: {}\n  CRI: {}",
            mem.fired_steps > 0, mem.step0_fam, mem.step0_cfam, mem.fired_steps, q, mem.text
        );
    }

    println!("\n=== 4. GENERAL-KNOWLEDGE CONTROLS ===");
    let controls: [(&str, &str); 3] = [
        ("The capital of France is", "Paris"),
        ("Water boils at sea level at", "100"),
        ("In Rust, the borrow checker prevents", "data"),
    ];
    let mut ctrl_ok = 0usize;
    let mut cfam_ctrl_sum = 0.0f32;
    for (q, want) in controls {
        let base = generate_greedy(&mut model, &tok, &batch, None, args.centered_thresh, args.max_seq, q, 16);
        let mem = generate_greedy(&mut model, &tok, &batch, Some(&cmm), args.centered_thresh, args.max_seq, q, 16);
        let ok = mem.fired_steps == 0 && mem.text.to_lowercase().contains(&want.to_lowercase());
        if ok { ctrl_ok += 1; }
        cfam_ctrl_sum += mem.step0_cfam;
        println!(
            "[ctrl  ] OK={} fam={:.3} c_fam={:.3} fired={} | BASE: {} | CRI: {}",
            ok, mem.step0_fam, mem.step0_cfam, mem.fired_steps, base.text, mem.text
        );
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
        "exact_hits": exact_hits,
        "unseen_hits": unseen_hits,
        "decoy_fires": decoy_fires,
        "ctrl_ok": ctrl_ok,
        "mean_cfam_taught": mean_cfam_taught,
        "mean_cfam_decoy": mean_cfam_decoy,
        "mean_cfam_ctrl": mean_cfam_ctrl,
        "mean_tok_per_s": mean_tps,
    }));
}
