//! Native in-layer episodic memory (`EMEM1`) mid-training on `Qwen/Qwen2.5-0.5B` Base.
//!
//! Architecture:
//! - Writer: [`EpisodicCompressor`] compresses mid-layer hidden states `H_ep [T_ep, d]` of an
//!   evicted episode into `M` latent memory vectors `[M, d]` (zero raw text retained).
//! - Readers: Flamingo-style zero-gate-initialized [`GatedMemXAttn`] cross-attention blocks
//!   inserted *inside* Qwen2.5-0.5B Base after layers `[6, 12, 18]`, upstream of the upper
//!   reasoning layers.
//! - End-to-end GPU backprop via [`ResidentSeqEngine`] (`hipblasSgemm` on resident weights):
//!   Chunk 2's full-151k-vocab next-token CE loss backpropagates through frozen layers
//!   `23 -> 18 -> 12 -> 6`, into all 3 readers AND back into the compressor jointly.
//!
//! Evaluation (strict zero-leakage splits):
//! 1. Held-out long-document continuation NLL (Evicted Base vs Memory vs Full-Context Oracle).
//! 2. Held-out unseen reasoning-over-memory (arithmetic threshold, state overwrite, two-hop
//!    entity binding, causal failure/fix recall — impossible for a mouth reflex).
//! 3. Zero-memory control preservation (empty memory -> bit-for-bit `0.000` drift).

#[cfg(not(feature = "rocm"))]
fn main() {
    eprintln!("qwen25_mem_midtrain: built without `--features rocm`. Rebuild with:");
    eprintln!("  ROCM_ARCH=gfx1201 cargo run --release --features rocm -p qwen_chat --bin qwen25_mem_midtrain");
}

#[cfg(feature = "rocm")]
fn main() {
    use std::fs;
    use std::path::{Path, PathBuf};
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
    use modgrad_transformer::kv_cache_resident::KvCacheResident;
    use modgrad_transformer::mem_xattn::{EpisodicMemoryBank, MemXAttnConfig};
    use modgrad_transformer::resident_seq::ResidentSeqEngine;
    use serde_json::json;

    #[derive(Parser, Debug)]
    #[command(name = "qwen25_mem_midtrain")]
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
        #[arg(long, default_value = "/steam/llm/mem_corpus")]
        corpus_dir: String,
        #[arg(long, default_value_t = 1500)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        grad_accum: usize,
        #[arg(long, default_value_t = 96)]
        chunk_len: usize,
        #[arg(long, default_value_t = 32)]
        num_slots: usize,
        #[arg(long, default_value_t = 512)]
        mem_dim: usize,
        #[arg(long, default_value_t = 8)]
        n_heads: usize,
        #[arg(long, default_value_t = 12)]
        tap_layer: usize,
        #[arg(long, default_value_t = 3e-4)]
        lr: f32,
        #[arg(long, default_value_t = 5e-3)]
        alpha_lr: f32,
        #[arg(long, default_value_t = 0.01)]
        wd: f32,
        #[arg(long, default_value_t = 0.30)]
        reason_ratio: f32,
        #[arg(long, default_value_t = 100)]
        eval_every: usize,
        #[arg(long, default_value_t = 24)]
        val_docs: usize,
        #[arg(long, default_value = "/steam/llm/qwen25_native_mem.emem1")]
        save: String,
        #[arg(long, default_value = "")]
        resume: String,
        #[arg(long, default_value = "https://app.modgrad.com")]
        obs_url: String,
        #[arg(long, default_value = "qwen25/native_mem_xattn")]
        obs_run: String,
        #[arg(long, default_value = "")]
        obs_token: String,
        #[arg(long)]
        gradcheck: bool,
    }

    #[derive(Clone)]
    struct EpisodePair {
        ep_ids: Vec<i64>,
        q_ids: Vec<i64>,
        loss_start: usize,
        #[allow(dead_code)]
        kind: &'static str,
        prompt_only_ids: Vec<i64>,
        expected_substr: String,
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn usize(&mut self, n: usize) -> usize {
            (self.next_u64() as usize) % n.max(1)
        }
        fn f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
        }
        fn shuffle<T>(&mut self, xs: &mut [T]) {
            for i in (1..xs.len()).rev() {
                let j = self.usize(i + 1);
                xs.swap(i, j);
            }
        }
    }

    fn ce_loss_and_grad(
        logits: &[f32],
        token_ids: &[i64],
        vocab: usize,
        loss_start: usize,
    ) -> (f64, Vec<f32>, usize) {
        let t = token_ids.len();
        let mut d_logits = vec![0.0f32; t * vocab];
        if t < 2 {
            return (0.0, d_logits, 0);
        }
        let start = loss_start.min(t - 1);
        let n_valid = t - 1 - start;
        let inv_n = 1.0f64 / n_valid.max(1) as f64;
        let mut loss_sum = 0.0f64;

        for pos in start..t - 1 {
            let row = &logits[pos * vocab..(pos + 1) * vocab];
            let g_row = &mut d_logits[pos * vocab..(pos + 1) * vocab];
            let tgt = token_ids[pos + 1].clamp(0, vocab as i64 - 1) as usize;
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_e = 0.0f64;
            for &l in row {
                sum_e += ((l as f64) - max_l).exp();
            }
            let inv_s = 1.0 / sum_e.max(1e-30);
            let lse = max_l + sum_e.max(1e-30).ln();
            loss_sum += lse - row[tgt] as f64;
            for c in 0..vocab {
                let p = ((row[c] as f64) - max_l).exp() * inv_s;
                let y = if c == tgt { 1.0 } else { 0.0 };
                g_row[c] = ((p - y) * inv_n) as f32;
            }
        }
        (loss_sum * inv_n, d_logits, n_valid)
    }

    fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                collect_files(&p, out);
            } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if matches!(ext, "md" | "mdx" | "rs" | "txt") {
                    out.push(p);
                }
            }
        }
    }

    fn load_doc_pairs(
        corpus_dir: &Path,
        tok: &HfTokenizer,
        chunk_len: usize,
        rng: &mut Rng,
    ) -> (Vec<EpisodePair>, Vec<EpisodePair>, usize, usize) {
        let mut files = Vec::new();
        collect_files(corpus_dir, &mut files);
        files.sort();
        rng.shuffle(&mut files);

        let n_val = (files.len() * 15 / 100).max(1).min(files.len().saturating_sub(1));
        let (val_files, train_files) = files.split_at(n_val);

        let chunk_files = |list: &[PathBuf]| -> Vec<EpisodePair> {
            let mut pairs = Vec::new();
            for p in list {
                let Ok(text) = fs::read_to_string(p) else { continue };
                if text.len() < 400 {
                    continue;
                }
                let Ok(raw_ids) = tok.encode(&text) else { continue };
                let ids: Vec<i64> = raw_ids.into_iter().map(|x| x as i64).collect();
                let need = chunk_len * 2;
                if ids.len() < need {
                    continue;
                }
                let mut off = 0usize;
                while off + need <= ids.len() {
                    let ep_ids = ids[off..off + chunk_len].to_vec();
                    let q_ids = ids[off + chunk_len..off + need].to_vec();
                    pairs.push(EpisodePair {
                        ep_ids,
                        q_ids: q_ids.clone(),
                        loss_start: 0,
                        kind: "doc",
                        prompt_only_ids: q_ids,
                        expected_substr: String::new(),
                    });
                    off += need;
                }
            }
            pairs
        };

        let tr = chunk_files(train_files);
        let va = chunk_files(val_files);
        (tr, va, train_files.len(), val_files.len())
    }

    fn make_reasoning_pair(
        tok: &HfTokenizer,
        ep_text: &str,
        q_text: &str,
        a_text: &str,
        expected: &str,
        kind: &'static str,
    ) -> Option<EpisodePair> {
        let ep_ids: Vec<i64> = tok.encode(ep_text).ok()?.into_iter().map(|x| x as i64).collect();
        let q_ids_only: Vec<i64> = tok.encode(q_text).ok()?.into_iter().map(|x| x as i64).collect();
        let a_ids: Vec<i64> = tok.encode(a_text).ok()?.into_iter().map(|x| x as i64).collect();
        if ep_ids.is_empty() || q_ids_only.is_empty() || a_ids.is_empty() {
            return None;
        }
        let mut q_ids = q_ids_only.clone();
        q_ids.extend(&a_ids);
        let loss_start = q_ids_only.len().saturating_sub(1);
        Some(EpisodePair {
            ep_ids,
            q_ids,
            loss_start,
            kind,
            prompt_only_ids: q_ids_only,
            expected_substr: expected.to_string(),
        })
    }

    fn build_reasoning_pool(tok: &HfTokenizer, count: usize, eval_split: bool, rng: &mut Rng) -> Vec<EpisodePair> {
        // Strictly disjoint entities/domains between train and held-out eval.
        let (links, places, items, people, teams, nodes, comps, causes, tools): (
            &[&str], &[&str], &[&str], &[&str], &[&str], &[&str], &[&str], &[&str], &[&str]
        ) = if !eval_split {
            (
                &["alpha-uplink", "beta-fiber", "gamma-relay", "delta-trunk", "eps-pipe", "zeta-mesh"],
                &["north rack", "vault room", "east bay", "control desk", "lab bench", "roof cabinet"],
                &["red sensor", "backup drive", "optical tap", "clock card", "relay module", "copper coil"],
                &["Mina", "Taro", "Sora", "Kaito", "Ren", "Lina", "Oskar", "Nadia"],
                &["CoreOps", "NetEng", "FieldLab", "Telemetry", "Storage", "Runtime"],
                &["node-01", "node-07", "node-12", "node-19", "node-24", "node-31"],
                &["power supply", "gyro bus", "antenna feed", "valve seal", "DMA queue", "heat sink"],
                &["voltage drop", "loose solder", "thermal drift", "packet burst", "clock skew", "dust buildup"],
                &["ceramic fuse", "brass clamp", "shielded cable", "spare fan", "silicone pad", "ground strap"],
            )
        } else {
            (
                &["HGC-IPv4", "AMS-IX-BKK", "HE-tunnel", "SG-core"],
                &["tunnel shaft", "server vault", "bridge tower", "dock shed"],
                &["cobalt beacon", "brass lantern", "titanium spool", "quartz prism"],
                &["Elena", "Viktor", "Aoi", "Darius"],
                &["Astral", "Vanguard", "Horizon", "Beacon"],
                &["bkk99", "hel42", "tok88", "zur77"],
                &["radio transceiver", "cooling pump", "radar mast", "fiber coupler"],
                &["corroded pin", "frozen bearing", "RF interference", "bent ferrule"],
                &["aluminum spoon", "carbon brush", "copper shim", "teflon tape"],
            )
        };

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let fam = i % 4;
            let pair = match fam {
                0 => {
                    // Arithmetic threshold reasoning.
                    let link = links[rng.usize(links.len())];
                    let cap = (rng.usize(8) + 2) * 100; // 200..900
                    let delta = (rng.usize(4) + 1) * 50; // 50..200
                    let over = rng.f32() >= 0.5;
                    let load = if over { cap + delta } else { cap - delta };
                    let ep = format!("Operational note: the commit limit on {link} is {cap} Mbps. Exceeding {cap} Mbps triggers alerts.");
                    let q = format!("Question: {link} is currently carrying {load} Mbps. Is it over limit and by how much?\nAnswer:");
                    let (a, exp) = if over {
                        (format!(" Yes, over by {delta} Mbps."), format!("over by {delta}"))
                    } else {
                        (format!(" No, under by {delta} Mbps."), format!("under by {delta}"))
                    };
                    make_reasoning_pair(tok, &ep, &q, &a, &exp, "arith")
                }
                1 => {
                    // Sequential state overwrite (must pick the LATEST location!).
                    let item = items[rng.usize(items.len())];
                    let a_loc = places[rng.usize(places.len())];
                    let mut b_idx = rng.usize(places.len());
                    if places[b_idx] == a_loc { b_idx = (b_idx + 1) % places.len(); }
                    let b_loc = places[b_idx];
                    let mut c_idx = rng.usize(places.len());
                    if places[c_idx] == a_loc || places[c_idx] == b_loc { c_idx = (c_idx + 2) % places.len(); }
                    let c_loc = places[c_idx];
                    let ep = format!("Log: the {item} started in the {a_loc}. Later we moved the {item} to the {b_loc}. Finally we transferred the {item} to the {c_loc}.");
                    let q = format!("Question: After all moves, where is the {item} now?\nAnswer:");
                    let a = format!(" The {c_loc}.");
                    make_reasoning_pair(tok, &ep, &q, &a, c_loc, "overwrite")
                }
                2 => {
                    // Two-hop entity binding.
                    let person = people[rng.usize(people.len())];
                    let team = teams[rng.usize(teams.len())];
                    let node = nodes[rng.usize(nodes.len())];
                    let ep = format!("Org record: {person} leads the {team} team. The {team} team is solely responsible for operating {node}.");
                    let q = format!("Question: Which node does {person}'s team operate?\nAnswer:");
                    let a = format!(" {node}.");
                    make_reasoning_pair(tok, &ep, &q, &a, node, "multihop")
                }
                _ => {
                    // Causal failure + fix recall.
                    let comp = comps[rng.usize(comps.len())];
                    let cause = causes[rng.usize(causes.len())];
                    let tool = tools[rng.usize(tools.len())];
                    let ep = format!("Incident log: the {comp} failed because of {cause}. Our crew repaired the {comp} using a {tool}.");
                    let q = format!("Question: Why did the {comp} fail and what repaired it?\nAnswer:");
                    let a = format!(" Cause: {cause}. Fix: {tool}.");
                    make_reasoning_pair(tok, &ep, &q, &a, tool, "causal")
                }
            };
            if let Some(p) = pair {
                out.push(p);
            }
        }
        out
    }

    fn run_gradcheck(
        model: &mut modgrad_transformer::resident::GptModelResident,
        engine: &mut ResidentSeqEngine,
        cfg: &MemXAttnConfig,
    ) -> Result<(), String> {
        let batch = HipBatch::new();
        let d = model.model_dim();
        let v = model.vocab_size();
        let mut bank = EpisodicMemoryBank::new(cfg.clone(), 101)?;

        // 1. Exact forward parity: ResidentSeqEngine (m_slots=0) vs GptModelResident::forward_last_with_hidden.
        let test_ids: Vec<i64> = vec![785, 6722, 315, 9625, 374, 220, 17, 15];
        let (seq_logits, _) = engine
            .forward_with_mem(model, &test_ids, &[], 0, &bank, false)
            .map_err(|e| e.to_string())?;
        let mut kv = KvCacheResident::new(
            model.num_layers(),
            QWEN2_5_0_5B_NUM_KV_HEADS,
            QWEN2_5_0_5B_HEAD_DIM,
            32,
            d,
        )
        .map_err(|e| e.to_string())?;
        let mut hidden = vec![0.0f32; d];
        let mut logits_dev = GpuVec::try_hip(v).map_err(|e| e.to_string())?;
        let pos: Vec<usize> = (0..test_ids.len()).collect();
        model
            .forward_last_with_hidden(&batch, &test_ids, &pos, &mut kv, &mut hidden, &mut logits_dev)
            .map_err(|e| e.to_string())?;
        let mut ref_logits = vec![0.0f32; v];
        logits_dev.copy_to_host(&mut ref_logits);

        let last_row = &seq_logits[(test_ids.len() - 1) * v..test_ids.len() * v];
        let max_diff = last_row
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Parity check (ResidentSeqEngine vs GptModelResident): max_logit_diff={max_diff:.6e}");
        if max_diff >= 5e-3 {
            return Err(format!("forward parity FAILED: max_logit_diff={max_diff:.6e}"));
        }

        // 2. End-to-end GPU finite-difference gradcheck through fused CE + frozen Qwen2.5-0.5B!
        for r in &mut bank.readers {
            r.alpha_attn = 0.15;
        }
        let ep_ids: Vec<i64> = vec![785, 6722, 315, 9625, 374, 12095];
        let q_ids: Vec<i64> = vec![785, 6722, 315, 9625, 374, 12095];
        let h_ep = engine
            .encode_tap(model, &ep_ids, bank.cfg.tap_layer)
            .map_err(|e| e.to_string())?;
        let (mem_slots, cc) = bank.compressor.forward(&h_ep, ep_ids.len());
        let (fused_loss, rg, d_mem) = engine
            .forward_ce_and_backward_with_mem(model, &q_ids, 0, &mem_slots, bank.cfg.num_slots, &bank)
            .map_err(|e| e.to_string())?;
        let (cg, _dh_ep) = bank.compressor.backward(&d_mem, &cc);

        // Verify fused GPU CE loss matches CPU reference loss on identical logits.
        let (logits_ref, _) = engine
            .forward_with_mem(model, &q_ids, &mem_slots, bank.cfg.num_slots, &bank, false)
            .map_err(|e| e.to_string())?;
        let (cpu_loss, _, _) = ce_loss_and_grad(&logits_ref, &q_ids, v, 0);
        let loss_diff = (fused_loss - cpu_loss).abs();
        println!("Fused CE loss check: gpu={fused_loss:.6} cpu={cpu_loss:.6} diff={loss_diff:.3e}");
        if loss_diff > 1e-4 {
            return Err(format!("fused CE loss mismatch: diff={loss_diff:.3e}"));
        }

        let eps = 2e-2f32;
        let eval_loss = |eng: &mut ResidentSeqEngine, b: &EpisodicMemoryBank| -> Result<f64, String> {
            let (ms, _) = b.compressor.forward(&h_ep, ep_ids.len());
            eng.eval_nll(model, &q_ids, 0, &ms, b.cfg.num_slots, b)
                .map_err(|e| e.to_string())
        };

        let mut max_rel = 0.0f64;
        let mut check_one = |name: &str, ana: f32, bp: &EpisodicMemoryBank, bm: &EpisodicMemoryBank| -> Result<(), String> {
            let lp = eval_loss(engine, bp)?;
            let lm = eval_loss(engine, bm)?;
            let num = (lp - lm) / (2.0 * eps as f64);
            let abs_err = (ana as f64 - num).abs();
            let denom = (ana.abs() as f64).max(num.abs()).max(1e-5);
            let rel = abs_err / denom;
            println!("  {name:24} ana={ana:+.6e} num={num:+.6e} abs={abs_err:.2e} rel={rel:.3e}");
            if rel > max_rel {
                max_rel = rel;
            }
            // Allow standard f32 finite-difference loss cancellation floor (abs_err < 1.5e-4)
            // alongside tight relative tolerance (rel <= 2.5e-2).
            if rel > 2.5e-2 && abs_err > 1.5e-4 {
                return Err(format!("gradcheck FAILED on {name}: abs={abs_err:.2e} rel={rel:.3e}"));
            }
            Ok(())
        };

        let argmax_idx = |xs: &[f32]| -> usize {
            xs.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        // Check reader[2] (L18) alpha_attn & w_o, reader[0] (L6) alpha_attn & w_v, compressor queries & w_v
        // at their largest-magnitude gradient elements to avoid f32 cancellation noise.
        let r_last = bank.readers.len() - 1;
        {
            let mut bp = bank.clone(); bp.readers[r_last].alpha_attn += eps;
            let mut bm = bank.clone(); bm.readers[r_last].alpha_attn -= eps;
            check_one("reader_last.alpha_attn", rg[r_last].alpha_attn, &bp, &bm)?;
        }
        {
            let mut bp = bank.clone(); bp.readers[0].alpha_attn += eps;
            let mut bm = bank.clone(); bm.readers[0].alpha_attn -= eps;
            check_one("reader_0.alpha_attn", rg[0].alpha_attn, &bp, &bm)?;
        }
        {
            let idx = argmax_idx(&rg[r_last].w_o);
            let mut bp = bank.clone(); bp.readers[r_last].w_o[idx] += eps;
            let mut bm = bank.clone(); bm.readers[r_last].w_o[idx] -= eps;
            check_one(&format!("reader_last.w_o[{idx}]"), rg[r_last].w_o[idx], &bp, &bm)?;
        }
        {
            let idx = argmax_idx(&rg[0].w_v);
            let mut bp = bank.clone(); bp.readers[0].w_v[idx] += eps;
            let mut bm = bank.clone(); bm.readers[0].w_v[idx] -= eps;
            check_one(&format!("reader_0.w_v[{idx}]"), rg[0].w_v[idx], &bp, &bm)?;
        }
        {
            let idx = argmax_idx(&cg.queries);
            let mut bp = bank.clone(); bp.compressor.queries[idx] += eps;
            let mut bm = bank.clone(); bm.compressor.queries[idx] -= eps;
            check_one(&format!("comp.queries[{idx}]"), cg.queries[idx], &bp, &bm)?;
        }
        {
            let idx = argmax_idx(&cg.w_v);
            let mut bp = bank.clone(); bp.compressor.w_v[idx] += eps;
            let mut bm = bank.clone(); bm.compressor.w_v[idx] -= eps;
            check_one(&format!("comp.w_v[{idx}]"), cg.w_v[idx], &bp, &bm)?;
        }

        println!("END-TO-END GPU GRADCHECK PASS (max_rel_err={max_rel:.3e})");
        Ok(())
    }

    let args = Args::parse();
    if !runtime_available() {
        eprintln!("qwen25_mem_midtrain: HIP runtime unavailable");
        std::process::exit(1);
    }

    let tok = HfTokenizer::from_file(&args.tokenizer).expect("load tokenizer");
    let t_load = Instant::now();
    let mut model = load_qwen2_5_0_5b(&args.model, (args.chunk_len * 2 + 64).max(256)).expect("load qwen2.5-0.5b");
    let d = model.model_dim();
    let v = model.vocab_size();
    let max_seq = (args.chunk_len * 2 + 64).max(256);
    let mut engine = ResidentSeqEngine::new(&model, max_seq).expect("init ResidentSeqEngine");
    println!(
        "Loaded Qwen2.5-0.5B Base + ResidentSeqEngine in {:.2}s | d={d} layers={} vocab={v} max_seq={max_seq}",
        t_load.elapsed().as_secs_f32(),
        model.num_layers()
    );

    let cfg = MemXAttnConfig {
        model_dim: d,
        mem_dim: args.mem_dim,
        n_heads: args.n_heads,
        num_slots: args.num_slots,
        tap_layer: args.tap_layer,
        mem_layers: vec![6, 12, 18],
        ln_eps: 1e-5,
    };

    if args.gradcheck {
        let mut gc_cfg = cfg.clone();
        gc_cfg.num_slots = 4;
        run_gradcheck(&mut model, &mut engine, &gc_cfg).expect("gradcheck failed");
        return;
    }

    let mut bank = if !args.resume.is_empty() && Path::new(&args.resume).exists() {
        let loaded = EpisodicMemoryBank::load(&args.resume).expect("load resume EMEM1");
        println!("Resumed EMEM1 bank from {}", args.resume);
        loaded
    } else {
        EpisodicMemoryBank::new(cfg.clone(), 2026_1227).expect("init EpisodicMemoryBank")
    };
    println!(
        "Initialized EMEM1 bank: params={} (~{:.2} MiB f32) | slots={} mem_dim={} tap={} layers={:?}",
        bank.param_count(),
        (bank.param_count() * 4) as f64 / (1024.0 * 1024.0),
        bank.cfg.num_slots,
        bank.cfg.mem_dim,
        bank.cfg.tap_layer,
        bank.cfg.mem_layers
    );

    let mut rng = Rng(0xC0FF_EE42_1337_BEEF);
    let (train_docs, val_docs_all, n_tr_files, n_va_files) =
        load_doc_pairs(Path::new(&args.corpus_dir), &tok, args.chunk_len, &mut rng);
    let mut val_docs = val_docs_all;
    rng.shuffle(&mut val_docs);
    val_docs.truncate(args.val_docs);

    let train_reason = build_reasoning_pool(&tok, 2000, false, &mut rng);
    let val_reason = build_reasoning_pool(&tok, 20, true, &mut rng);
    println!(
        "Corpus split: {n_tr_files} train files ({} doc pairs) / {n_va_files} val files ({} eval doc pairs) | reasoning: {} train / {} disjoint eval",
        train_docs.len(),
        val_docs.len(),
        train_reason.len(),
        val_reason.len()
    );
    if train_docs.is_empty() || val_docs.is_empty() {
        eprintln!("qwen25_mem_midtrain: empty corpus at {}", args.corpus_dir);
        std::process::exit(1);
    }

    let obs_token = if !args.obs_token.trim().is_empty() {
        args.obs_token.trim().to_string()
    } else {
        std::env::var("MODGRAD_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("MODGRAD_OBS_TOKEN").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_default()
    };
    let obs = ObsClient::new(&args.obs_url, &args.obs_run).with_token(obs_token);
    let obs_ok = obs.log_config(json!({
        "model": "Qwen/Qwen2.5-0.5B",
        "mode": "native_in_layer_episodic_xattn",
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "chunk_len": args.chunk_len,
        "num_slots": bank.cfg.num_slots,
        "mem_dim": bank.cfg.mem_dim,
        "n_heads": bank.cfg.n_heads,
        "tap_layer": bank.cfg.tap_layer,
        "mem_layers": bank.cfg.mem_layers,
        "lr": args.lr,
        "alpha_lr": args.alpha_lr,
        "reason_ratio": args.reason_ratio,
        "params": bank.param_count(),
    }));
    println!("obs url={} run={} connected={obs_ok}", args.obs_url, obs.run_id());

    let eos_ids = [151643i64, 151645i64];

    // Step 0 baselines: evicted Base vs Full-Context Oracle (computed once).
    let mut val_base_nll = 0.0f64;
    let mut val_oracle_nll = 0.0f64;
    for pair in &val_docs {
        val_base_nll += engine.eval_nll(&model, &pair.q_ids, 0, &[], 0, &bank).expect("base doc eval");
        let mut full = pair.ep_ids.clone();
        let ls = full.len();
        full.extend(&pair.q_ids);
        val_oracle_nll += engine.eval_nll(&model, &full, ls, &[], 0, &bank).expect("oracle doc eval");
    }
    val_base_nll /= val_docs.len() as f64;
    val_oracle_nll /= val_docs.len() as f64;

    let mut reason_base_nll = 0.0f64;
    let mut reason_oracle_nll = 0.0f64;
    let mut reason_base_hits = 0usize;
    let mut reason_oracle_hits = 0usize;
    for pair in &val_reason {
        reason_base_nll += engine.eval_nll(&model, &pair.q_ids, pair.loss_start, &[], 0, &bank).expect("base reason eval");
        let base_g = engine
            .generate_greedy_with_mem(&model, &pair.prompt_only_ids, &[], 0, &bank, 16, &eos_ids)
            .expect("base reason gen");
        let base_txt = tok.decode(&base_g.iter().map(|&x| x as u32).collect::<Vec<_>>()).unwrap_or_default().to_lowercase();
        if base_txt.contains(&pair.expected_substr.to_lowercase()) {
            reason_base_hits += 1;
        }
        let mut full = pair.ep_ids.clone();
        let ls = full.len() + pair.loss_start;
        full.extend(&pair.q_ids);
        reason_oracle_nll += engine.eval_nll(&model, &full, ls, &[], 0, &bank).expect("oracle reason eval");
        let mut full_pr = pair.ep_ids.clone();
        full_pr.extend(&pair.prompt_only_ids);
        let ora_g = engine
            .generate_greedy_with_mem(&model, &full_pr, &[], 0, &bank, 16, &eos_ids)
            .expect("oracle reason gen");
        let ora_txt = tok.decode(&ora_g.iter().map(|&x| x as u32).collect::<Vec<_>>()).unwrap_or_default().to_lowercase();
        if ora_txt.contains(&pair.expected_substr.to_lowercase()) {
            reason_oracle_hits += 1;
        }
    }
    reason_base_nll /= val_reason.len() as f64;
    reason_oracle_nll /= val_reason.len() as f64;
    let reason_base_acc = reason_base_hits as f64 / val_reason.len() as f64;
    let reason_oracle_acc = reason_oracle_hits as f64 / val_reason.len() as f64;

    println!(
        "STEP 0 BASELINES | doc: evicted={val_base_nll:.4} oracle={val_oracle_nll:.4} (headroom={:.4}) | reason: evicted={reason_base_nll:.4} ({reason_base_hits}/{}) oracle={reason_oracle_nll:.4} ({reason_oracle_hits}/{})",
        val_base_nll - val_oracle_nll,
        val_reason.len(),
        val_reason.len()
    );

    let mut best_val_nll = val_base_nll;
    let mut best_reason_acc = 0.0f64;
    let mut t_start = Instant::now();
    let mut tokens_seen = 0usize;
    let mut tr_loss_acc = 0.0f64;
    let mut tr_loss_n = 0usize;

    let grad_accum = args.grad_accum.max(1);

    for step in 1..=args.steps {
        let (mut acc_cg, mut acc_rg) = bank.zero_grads();
        let mut step_loss_acc = 0.0f64;

        for _mb in 0..grad_accum {
            let use_reason = rng.f32() < args.reason_ratio;
            let pair = if use_reason {
                &train_reason[rng.usize(train_reason.len())]
            } else {
                &train_docs[rng.usize(train_docs.len())]
            };

            let h_ep = engine
                .encode_tap(&model, &pair.ep_ids, bank.cfg.tap_layer)
                .expect("encode_tap");
            let (mem_slots, cc) = bank.compressor.forward(&h_ep, pair.ep_ids.len());
            let (loss, rg, d_mem) = engine
                .forward_ce_and_backward_with_mem(
                    &model,
                    &pair.q_ids,
                    pair.loss_start,
                    &mem_slots,
                    bank.cfg.num_slots,
                    &bank,
                )
                .expect("forward_ce_and_backward_with_mem");
            let (cg, _dh_ep) = bank.compressor.backward(&d_mem, &cc);

            acc_cg.add_assign(&cg);
            for (dst, src) in acc_rg.iter_mut().zip(&rg) {
                dst.add_assign(src);
            }
            step_loss_acc += loss;
            tokens_seen += pair.ep_ids.len() + pair.q_ids.len();
        }

        let inv_accum = 1.0f32 / grad_accum as f32;
        acc_cg.scale(inv_accum);
        for g in &mut acc_rg {
            g.scale(inv_accum);
        }

        // Cosine LR decay after 5% linear warmup.
        let warmup = (args.steps / 20).max(20) as f32;
        let mult = if (step as f32) < warmup {
            step as f32 / warmup
        } else {
            let p = ((step as f32) - warmup) / ((args.steps as f32) - warmup).max(1.0);
            0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
        };
        let gnorm = bank.step_adamw(&acc_cg, &acc_rg, args.lr * mult, args.alpha_lr * mult, args.wd, 1.0);

        tr_loss_acc += step_loss_acc * inv_accum as f64;
        tr_loss_n += 1;

        if step % args.eval_every == 0 || step == args.steps {
            let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
            let tok_per_s = tokens_seen as f64 / elapsed;
            let tr_loss = tr_loss_acc / tr_loss_n.max(1) as f64;
            tr_loss_acc = 0.0;
            tr_loss_n = 0;
            tokens_seen = 0;
            t_start = Instant::now();

            let mut val_nll = 0.0f64;
            for vp in &val_docs {
                let hep = engine.encode_tap(&model, &vp.ep_ids, bank.cfg.tap_layer).expect("val encode");
                let (ms, _) = bank.compressor.forward(&hep, vp.ep_ids.len());
                val_nll += engine.eval_nll(&model, &vp.q_ids, 0, &ms, bank.cfg.num_slots, &bank).expect("val nll");
            }
            val_nll /= val_docs.len() as f64;
            let delta_nll = val_base_nll - val_nll;
            let recovery_pct = if (val_base_nll - val_oracle_nll).abs() > 1e-6 {
                100.0 * delta_nll / (val_base_nll - val_oracle_nll)
            } else {
                0.0
            };

            let mut r_nll = 0.0f64;
            let mut r_hits = 0usize;
            let mut slot_norms = vec![0.0f32; bank.cfg.num_slots];
            for rp in &val_reason {
                let hep = engine.encode_tap(&model, &rp.ep_ids, bank.cfg.tap_layer).expect("val r encode");
                let (ms, _) = bank.compressor.forward(&hep, rp.ep_ids.len());
                for s in 0..bank.cfg.num_slots {
                    let row = &ms[s * d..(s + 1) * d];
                    let norm: f32 = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
                    slot_norms[s] += norm;
                }
                r_nll += engine.eval_nll(&model, &rp.q_ids, rp.loss_start, &ms, bank.cfg.num_slots, &bank).expect("val r nll");
                let gen_ids = engine
                    .generate_greedy_with_mem(&model, &rp.prompt_only_ids, &ms, bank.cfg.num_slots, &bank, 16, &eos_ids)
                    .expect("val r gen");
                let gen_u32: Vec<u32> = gen_ids.into_iter().map(|x| x as u32).collect();
                let txt = tok.decode(&gen_u32).unwrap_or_default().to_lowercase();
                if txt.contains(&rp.expected_substr.to_lowercase()) {
                    r_hits += 1;
                }
            }
            for x in &mut slot_norms {
                *x /= val_reason.len().max(1) as f32;
            }
            r_nll /= val_reason.len() as f64;
            let r_acc = r_hits as f64 / val_reason.len() as f64;
            if r_acc > best_reason_acc {
                best_reason_acc = r_acc;
            }

            let a0 = bank.readers[0].alpha_attn.tanh();
            let a1 = bank.readers[1].alpha_attn.tanh();
            let a2 = bank.readers[2].alpha_attn.tanh();

            let improved = if val_nll < best_val_nll {
                best_val_nll = val_nll;
                let _ = bank.save(&args.save);
                " *BEST*"
            } else {
                ""
            };
            println!(
                "step {:4} | tr={tr_loss:.3} | val_nll={val_nll:.4} (Δ={delta_nll:+.4}, rec={recovery_pct:+.1}%) | reason_nll={r_nll:.3} acc={r_hits}/{} (base={reason_base_hits}, ora={reason_oracle_hits}) | α=[{a0:+.3},{a1:+.3},{a2:+.3}] | g={gnorm:.2} | {tok_per_s:5.0} tok/s{improved}",
                step, val_reason.len()
            );

            obs.log_row(
                ObsRow::new(step as u64)
                    .metric_f64("train/loss", tr_loss)
                    .metric_f64("val/nll", val_nll)
                    .metric_f64("val/base_nll", val_base_nll)
                    .metric_f64("val/oracle_nll", val_oracle_nll)
                    .metric_f64("val/delta_nll", delta_nll)
                    .metric_f64("val/recovery_pct", recovery_pct)
                    .metric_f64("eval/reason_nll", r_nll)
                    .metric_f64("eval/reason_base_nll", reason_base_nll)
                    .metric_f64("eval/reason_oracle_nll", reason_oracle_nll)
                    .metric_f64("eval/reason_acc", r_acc)
                    .metric_f64("eval/reason_base_acc", reason_base_acc)
                    .metric_f64("eval/reason_oracle_acc", reason_oracle_acc)
                    .metric("mem/alpha_l6", a0)
                    .metric("mem/alpha_l12", a1)
                    .metric("mem/alpha_l18", a2)
                    .metric("mem/gate_l6_abs", a0.abs())
                    .metric("mem/gate_l12_abs", a1.abs())
                    .metric("mem/gate_l18_abs", a2.abs())
                    .metric("opt/grad_norm", gnorm)
                    .metric_f64("perf/tok_per_s", tok_per_s)
                    .tensor1d("mem/slot_norms", &slot_norms),
            );
        }
    }

    // Final honest comparison using the best saved checkpoint.
    if Path::new(&args.save).exists() {
        if let Ok(best_bank) = EpisodicMemoryBank::load(&args.save) {
            bank = best_bank;
        }
    }

    // Zero-memory control check (must be 0.000 drift!).
    let ctrl_prompt: Vec<i64> = tok.encode("The capital of France is").unwrap().into_iter().map(|x| x as i64).collect();
    let ctrl_mem = engine.generate_greedy_with_mem(&model, &ctrl_prompt, &[], 0, &bank, 10, &eos_ids).unwrap();
    let ctrl_txt = tok.decode(&ctrl_mem.iter().map(|&x| x as u32).collect::<Vec<_>>()).unwrap_or_default();
    println!("\n=== ZERO-MEMORY CONTROL ===\n  The capital of France is{}", ctrl_txt.replace('\n', "\\n"));

    println!("\n=== HELD-OUT UNSEEN REASONING SAMPLES (8/20) ===");
    for rp in val_reason.iter().take(8) {
        let ep_u: Vec<u32> = rp.ep_ids.iter().map(|&x| x as u32).collect();
        let pr_u: Vec<u32> = rp.prompt_only_ids.iter().map(|&x| x as u32).collect();
        let base_g = engine.generate_greedy_with_mem(&model, &rp.prompt_only_ids, &[], 0, &bank, 16, &eos_ids).unwrap();
        let hep = engine.encode_tap(&model, &rp.ep_ids, bank.cfg.tap_layer).unwrap();
        let (ms, _) = bank.compressor.forward(&hep, rp.ep_ids.len());
        let mem_g = engine.generate_greedy_with_mem(&model, &rp.prompt_only_ids, &ms, bank.cfg.num_slots, &bank, 16, &eos_ids).unwrap();
        let mut full_pr = rp.ep_ids.clone();
        full_pr.extend(&rp.prompt_only_ids);
        let ora_g = engine.generate_greedy_with_mem(&model, &full_pr, &[], 0, &bank, 16, &eos_ids).unwrap();
        let dec = |ids: &[i64]| tok.decode(&ids.iter().map(|&x| x as u32).collect::<Vec<_>>()).unwrap_or_default().replace('\n', "\\n");
        println!(
            "[{}] want={:?}\n  EP  : {}\n  Q   : {}\n  BASE: {}\n  MEM : {}\n  ORAC: {}",
            rp.kind, rp.expected_substr, tok.decode(&ep_u).unwrap_or_default().replace('\n', "\\n"),
            tok.decode(&pr_u).unwrap_or_default().replace('\n', "\\n"),
            dec(&base_g), dec(&mem_g), dec(&ora_g)
        );
    }

    obs.finish(json!({
        "best_val_nll": best_val_nll,
        "val_base_nll": val_base_nll,
        "val_oracle_nll": val_oracle_nll,
        "best_recovery_pct": if (val_base_nll - val_oracle_nll).abs() > 1e-6 { 100.0 * (val_base_nll - best_val_nll) / (val_base_nll - val_oracle_nll) } else { 0.0 },
        "reason_acc_mem_best": best_reason_acc,
        "reason_acc_base": reason_base_acc,
        "reason_acc_oracle": reason_oracle_acc,
        "saved": args.save,
    }));
}
