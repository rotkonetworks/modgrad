//! Large-corpus JLD / centered J-lens / exact central-difference Jacobian-lens probe
//! on `Inkling-2-Mini` residual taps `[5, 23, 41, 48]`.
//!
//! Compares three readouts across loop passes L5 -> L23 -> L41 -> L48:
//!   1. Raw logit lens:         `unembed(norm(h_l))`
//!   2. Centered ridge J-lens:  `unembed(norm(W_l (h_l - mu_l)))` (no mean mu_48 bias)
//!   3. Exact central-diff J:   `unembed(norm(E_ctx[(h_48(h_l + eps v) - h_48(h_l - eps v)) / (2 eps)]))`
//!
//! Also reports honest 80/20 held-out `cos` / `R^2` and the JLD pullback metric tensor
//! `M_l = W_l^T W_l` eigenspectrum concentration (`eff_rank`, `top-16`, `top-64` trace fraction).

use std::time::Instant;

use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
use modgrad_transformer::inkling2::Inkling2LoopState;
use modgrad_transformer::inkling2_gguf::QuantizedInkling2Model;
use modgrad_transformer::{DualRidgeMap, JldSubspaceProjector};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = norm(a);
    let nb = norm(b);
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot(a, b) / (na * nb) }
}

fn top_tokens_str(logits: &[f32], tok: &LlamaBpeTokenizer, k: usize) -> String {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order
        .iter()
        .take(k)
        .map(|&i| format!("{:?}({:.1})", tok.decode_token(i as u32), logits[i]))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() -> Result<(), String> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let use_gpu = raw_args.iter().any(|a| a == "--gpu");
    let gguf_path = raw_args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(String::as_str)
        .unwrap_or("/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf");

    #[allow(unused_mut)]
    let mut model = QuantizedInkling2Model::open(gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    if use_gpu {
        #[cfg(feature = "rocm")]
        {
            let tu = Instant::now();
            let vram = model.enable_gpu()?;
            println!("Uploaded {:.2} GiB to GPU in {:.2}s", vram as f64 / (1024.0 * 1024.0 * 1024.0), tu.elapsed().as_secs_f32());
        }
        #[cfg(not(feature = "rocm"))]
        {
            return Err("built without --features rocm".into());
        }
    }

    let cal_prompts = [
        "Water boils at 100 degrees Celsius at sea level and freezes at 0 degrees under standard pressure.",
        "The capital of Japan is Tokyo, which sits on the eastern coast of the island of Honshu.",
        "In Rust, ownership ensures memory safety without requiring a garbage collector at runtime.",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen using energy from sunlight.",
        "A prime number greater than two is always odd and divisible only by one and itself.",
        "The Pacific Ocean is the largest and deepest ocean basin on planet Earth.",
        "HTTP status code 404 means the requested resource could not be found on the origin server.",
        "Gravity pulls objects toward the center of mass proportional to the product of their masses.",
        "The quick brown fox jumps over the lazy dog while morning birds sing in the pine trees.",
        "Binary search locates an element in a sorted array in logarithmic time complexity using halving.",
        "Jupiter is the largest planet in our solar system and features the persistent Great Red Spot.",
        "SQL SELECT statements retrieve rows from relational tables matching optional WHERE filter predicates.",
        "The Eiffel Tower in Paris was constructed for the 1889 World's Fair using wrought iron lattice.",
        "DNA stores genetic instructions in a double helix made of four nucleotide bases: A, T, C, and G.",
        "TCP guarantees reliable, ordered, error-checked delivery of byte streams across packet networks.",
        "Shakespeare wrote Hamlet, Macbeth, and Othello in early modern English during the Jacobean era.",
        "A neural network adjusts its weights via gradient descent to minimize a differentiable loss function.",
        "Mount Everest rises above eight thousand eight hundred meters in the Himalayan mountain range.",
        "The human heart pumps oxygenated blood through arteries and receives venous blood through veins.",
        "Bitcoin uses proof-of-work consensus and cryptographic hashes to append blocks to a public ledger.",
        "In classical mechanics, kinetic energy equals half the mass times the square of velocity.",
        "The Amazon River carries more water by volume than any other river system on the planet.",
        "Compilers translate high-level source code into machine instructions through lexical and semantic passes.",
        "Diamonds and graphite are both pure carbon allotropes with completely different crystal lattices.",
        "The French Revolution began in 1789 and reshaped political institutions across all of Europe.",
        "Floating-point numbers represent values approximately using a sign bit, exponent, and mantissa.",
        "Whales are marine mammals that breathe air through blowholes and nurse their young with milk.",
        "A hash table provides average constant-time lookup by mapping keys into array bucket indices.",
        "Lightning occurs when electrical charge separation in storm clouds discharges through ionized air.",
        "The Great Wall of China spans thousands of kilometers across northern mountain ridges and deserts.",
        "Sound waves travel much faster through steel and water than through dry atmospheric air.",
        "Recursion solves problems by reducing them to smaller instances of the same structure until base cases.",
        "Vitamin C is essential for collagen synthesis and prevents scurvy during long ocean voyages.",
        "The Moon orbits Earth roughly once every twenty-seven days and drives oceanic tidal cycles.",
        "Linux kernels manage virtual memory, process scheduling, filesystems, and hardware device drivers.",
        "An octagon has eight straight sides and eight interior angles summing to one thousand eighty degrees.",
        "Coffee beans are roasted seeds from tropical evergreen shrubs originally domesticated in Ethiopia.",
        "Symmetric encryption uses a single shared secret key for both encrypting and decrypting messages.",
        "Glaciers slowly carve U-shaped valleys over centuries as compressed ice flows downhill under weight.",
        "The speed of light in vacuum is approximately two hundred ninety-nine thousand kilometers per second.",
        "In economics, inflation measures the sustained rise in the general price level of goods over time.",
        "Octopuses possess three hearts, blue copper-based blood, and distributed neurons in their eight arms.",
        "Git tracks repository history as a directed acyclic graph of immutable commit snapshots and trees.",
        "Earthquakes release stored tectonic stress along fault lines as primary and secondary seismic waves.",
        "Beethoven composed nine symphonies, including the Choral Ninth completed while he was profoundly deaf.",
        "Matrices represent linear transformations whose composition corresponds directly to matrix multiplication.",
        "Penguins are flightless seabirds adapted for swimming in cold waters of the Southern Hemisphere.",
        "DNS resolves human-readable domain names into IPv4 and IPv6 addresses using hierarchical caching.",
        "Coral reefs host extraordinary marine biodiversity despite covering less than one percent of ocean floors.",
        "In chemistry, an acid donates protons while a base accepts protons according to Bronsted-Lowry theory.",
        "The Silk Road connected East Asian merchants with Mediterranean markets through Central Asian oases.",
        "Threads inside a process share virtual address space but maintain independent call stacks and registers.",
        "Venus rotates slowly backwards and traps immense heat beneath a dense carbon dioxide atmosphere.",
        "Chess knights move in an L-shape of two squares plus one square and can leap over pieces.",
        "Bread rises when yeast ferments simple sugars into carbon dioxide gas bubbles and ethanol.",
        "Fiber optic cables transmit laser light pulses over long distances via total internal reflection.",
    ];

    let neutral_ctxs = [
        "In general,",
        "The answer is",
        "Regarding this topic,",
        "For example,",
        "Consider the following:",
        "Looking closely,",
        "Most importantly,",
        "As a result,",
    ];

    let probe_prompts = [
        "What color is the planet fourth from the sun? Answer:",
        "My secret codename is Cobalt-7. Later someone asks for my codename. Answer:",
        "The opposite of freezing is",
        "Compute 3 * 3 - 2 =",
    ];

    let run_seq = |text: &str| -> Result<(Vec<Vec<(usize, Vec<f32>)>>, Vec<f32>), String> {
        let mut ids = Vec::new();
        if let Some(bos) = tok.bos_token_id { ids.push(bos); }
        ids.extend(tok.encode(text));
        let mut st = Inkling2LoopState::new(&model.cfg);
        let mut all_taps = Vec::with_capacity(ids.len());
        let mut last_logits = Vec::new();
        for &id in &ids {
            let (l, tp) = if use_gpu {
                #[cfg(feature = "rocm")]
                { model.forward_step_with_taps_gpu(&mut st, id)? }
                #[cfg(not(feature = "rocm"))]
                { unreachable!() }
            } else {
                model.forward_step_with_taps(&mut st, id)
            };
            all_taps.push(tp);
            last_logits = l;
        }
        Ok((all_taps, last_logits))
    };

    let t0 = Instant::now();
    let mut by_layer: [Vec<Vec<f32>>; 4] = Default::default();
    for p in &cal_prompts {
        let (all_taps, _) = run_seq(p)?;
        for tok_taps in all_taps {
            for (li, (_lid, vec)) in tok_taps.into_iter().enumerate() {
                if li < 4 { by_layer[li].push(vec); }
            }
        }
    }
    let n_tok = by_layer[0].len();
    let el = t0.elapsed().as_secs_f32();
    println!("Collected {n_tok} token states across {} prompts in {el:.2}s ({:.2} tok/s)", cal_prompts.len(), n_tok as f32 / el.max(1e-6));

    // Pre-run neutral contexts up to their second-to-last token so central-diff JVP only runs 1 token per sign!
    let mut ctx_states: Vec<(Inkling2LoopState, u32)> = Vec::new();
    for ctx in &neutral_ctxs {
        let mut ids = Vec::new();
        if let Some(bos) = tok.bos_token_id { ids.push(bos); }
        ids.extend(tok.encode(ctx));
        let last_id = *ids.last().unwrap();
        let mut st = Inkling2LoopState::new(&model.cfg);
        for &id in &ids[..ids.len() - 1] {
            if use_gpu {
                #[cfg(feature = "rocm")]
                { let _ = model.forward_step_with_taps_gpu(&mut st, id)?; }
            } else {
                let _ = model.forward_step_with_taps(&mut st, id);
            }
        }
        ctx_states.push((st, last_id));
    }

    let mut probe_data = Vec::new();
    for p in &probe_prompts {
        let (all_taps, last_logits) = run_seq(p)?;
        probe_data.push((*p, all_taps.last().unwrap().clone(), last_logits));
    }

    // 80/20 split for honest held-out evaluation of W_l : h_l -> h_48
    let split = (n_tok * 4) / 5;
    let layer_names = ["L5 (prelude)", "L23 (pass 1)", "L41 (pass 3)", "L48 (final)"];
    let tap_visits = [5usize, 23, 41, 48];
    let mut maps: Vec<DualRidgeMap> = Vec::new();
    let t_fit = Instant::now();
    println!("\n=== Large-Corpus J-Lens / JLD Spectrum (fit={split}, holdout={}, lambda=0.5) ===", n_tok - split);
    for li in 0..3 {
        let map = DualRidgeMap::fit(&by_layer[li][..split], &by_layer[3][..split], 0.5);
        let mut cos_sum = 0.0f32;
        let mut se = 0.0f64;
        let mut var = 0.0f64;
        for i in split..n_tok {
            let pred = map.apply(&by_layer[li][i]);
            let y = &by_layer[3][i];
            cos_sum += cosine(&pred, y);
            for j in 0..y.len() {
                let df = pred[j] as f64 - y[j] as f64;
                let dy = y[j] as f64 - map.mu_y[j] as f64;
                se += df * df;
                var += dy * dy;
            }
        }
        let n_ho = (n_tok - split).max(1) as f32;
        let r2 = 1.0 - se / var.max(1e-12);
        let (eigs, trace, eff_rank, spec_n) = map.metric_spectrum(64, 400);
        let top16: f64 = eigs.iter().take(16).sum::<f64>() / trace;
        let top64: f64 = eigs.iter().take(64).sum::<f64>() / trace;
        println!(
            "  {:14}: holdout_cos={:.4}  holdout_R2={:.4}  eff_rank={:.1}/{spec_n}  top16={:.1}%  top64={:.1}%",
            layer_names[li], cos_sum / n_ho, r2, eff_rank, top16 * 100.0, top64 * 100.0
        );
        maps.push(map);
    }
    println!("  (dual ridge fit + spectra in {:.2}s)", t_fit.elapsed().as_secs_f32());

    // Concept-contrastive causal readout: Mars (4th) vs Earth (3rd), Cobalt-7 vs neutral
    println!("\n=== Contrastive Concept Readout (J-exact-CD on v = h(A) - h(B), eps=12.0, unnormed vs normed) ===");
    let contrast_pairs = [
        ("Mars-Earth", "What color is the planet fourth from the sun? Answer:", "What color is the planet third from the sun? Answer:"),
        ("Cobalt-Neutral", "My secret codename is Cobalt-7. Later someone asks for my codename. Answer:", "My favorite season is autumn. Later someone asks for my season. Answer:"),
    ];
    for (tag, pa, pb) in &contrast_pairs {
        let (ta, la) = run_seq(pa)?;
        let (tb, lb) = run_seq(pb)?;
        println!("\nPair: {tag}");
        println!("  L48 A final : {}", top_tokens_str(&la, &tok, 5));
        println!("  L48 B final : {}", top_tokens_str(&lb, &tok, 5));
        let diff_l: Vec<f32> = la.iter().zip(&lb).map(|(a, b)| a - b).collect();
        println!("  L48 A - B   : {}", top_tokens_str(&diff_l, &tok, 5));
        for li in [1usize, 2usize] {
            let ha = &ta.last().unwrap()[li].1;
            let hb = &tb.last().unwrap()[li].1;
            let v: Vec<f32> = ha.iter().zip(hb).map(|(a, b)| a - b).collect();
            let vn = norm(&v).max(1e-6);
            let u: Vec<f32> = v.iter().map(|x| x / vn).collect();
            let eps = 12.0f32;
            let jc = maps[li].apply_centered(&v);
            let jcl_raw = model.project_logits(&jc, false, use_gpu)?;
            let jcl_n = model.project_logits(&jc, true, use_gpu)?;
            println!("  {} J-ctr(raw)  : {}", layer_names[li], top_tokens_str(&jcl_raw, &tok, 5));
            println!("  {} J-ctr(norm) : {}", layer_names[li], top_tokens_str(&jcl_n, &tok, 5));
            #[cfg(feature = "rocm")]
            if use_gpu {
                let mut jv = vec![0.0f64; model.cfg.hidden_size];
                for (base_st, last_id) in &ctx_states {
                    let mut st_p = base_st.clone();
                    let mut st_m = base_st.clone();
                    let (_, tp_p) = model.forward_step_with_taps_and_inject_gpu(&mut st_p, *last_id, Some((tap_visits[li], &u, eps)))?;
                    let (_, tp_m) = model.forward_step_with_taps_and_inject_gpu(&mut st_m, *last_id, Some((tap_visits[li], &u, -eps)))?;
                    for j in 0..jv.len() {
                        jv[j] += (tp_p[3].1[j] - tp_m[3].1[j]) as f64 / (2.0 * eps as f64);
                    }
                }
                let inv_c = 1.0 / ctx_states.len() as f64;
                let jv_f32: Vec<f32> = jv.iter().map(|&x| (x * inv_c) as f32).collect();
                let j_n = model.project_logits(&jv_f32, true, use_gpu)?;
                let j_raw = model.project_logits(&jv_f32, false, use_gpu)?;
                println!("  {} J-CD(norm)  : {}", layer_names[li], top_tokens_str(&j_n, &tok, 5));
                println!("  {} J-CD(raw)   : {}", layer_names[li], top_tokens_str(&j_raw, &tok, 5));
            }
        }
    }

    // Export top-64 JLD subspace projectors for L23 (pass-1 bottleneck) and L41 (pass-3 workspace)
    let out_path = "/steam/llm/inkling-2-mini/jld_workspace_k64.bin";
    println!("\n=== Exporting JLD top-64 subspace projectors -> {out_path} ===");
    let layers = vec![maps[1].to_layer_basis(23, 64), maps[2].to_layer_basis(41, 64)];
    for lb in &layers {
        let ortho_err = if lb.k >= 2 {
            dot(&lb.basis[0..lb.d], &lb.basis[lb.d..2 * lb.d]).abs()
        } else {
            0.0
        };
        println!(
            "  Exported L{}: k={} d={} lam0={:.4} lam_last={:.4} |<b0,b1>|={ortho_err:.2e}",
            lb.layer_id,
            lb.k,
            lb.d,
            lb.eigvals.first().copied().unwrap_or(0.0),
            lb.eigvals.last().copied().unwrap_or(0.0)
        );
    }
    JldSubspaceProjector { layers }.save(out_path)?;

    println!("\n=== Verbalizable Workspace Readout: Raw vs Centered-Ridge J-Lens vs Exact Central-Diff J-Lens ===");
    let tj = Instant::now();
    for (prompt, taps, final_logits) in &probe_data {
        println!("\nPrompt: {prompt:?}");
        for li in 0..3 {
            let (_, h) = &taps[li];
            let raw_l = model.project_logits(h, true, use_gpu)?;
            let hc_mapped = maps[li].apply_centered(h);
            let jc_l = model.project_logits(&hc_mapped, true, use_gpu)?;

            println!("  {} raw        : {}", layer_names[li], top_tokens_str(&raw_l, &tok, 5));
            println!("  {} J-centered : {}", layer_names[li], top_tokens_str(&jc_l, &tok, 5));

            #[cfg(feature = "rocm")]
            if use_gpu {
                // Exact central-difference J_l v where v = h_l - mu_l (unit-scaled by eps = 0.25 * mean_ctx_norm)
                let v: Vec<f32> = h.iter().zip(&maps[li].mu_x).map(|(a, b)| a - b).collect();
                let vn = norm(&v).max(1e-6);
                let u: Vec<f32> = v.iter().map(|x| x / vn).collect();
                let eps = 25.0f32; // ~10-15% of tap norm (~160-240): clean tangent signal above bf16/f32 noise
                let mut jv = vec![0.0f64; model.cfg.hidden_size];
                for (base_st, last_id) in &ctx_states {
                    let mut st_p = base_st.clone();
                    let mut st_m = base_st.clone();
                    let (_, tp_p) = model.forward_step_with_taps_and_inject_gpu(&mut st_p, *last_id, Some((tap_visits[li], &u, eps)))?;
                    let (_, tp_m) = model.forward_step_with_taps_and_inject_gpu(&mut st_m, *last_id, Some((tap_visits[li], &u, -eps)))?;
                    let h48_p = &tp_p[3].1;
                    let h48_m = &tp_m[3].1;
                    for j in 0..jv.len() {
                        jv[j] += (h48_p[j] - h48_m[j]) as f64 / (2.0 * eps as f64);
                    }
                }
                let inv_c = 1.0 / ctx_states.len() as f64;
                let jv_f32: Vec<f32> = jv.iter().map(|&x| (x * inv_c) as f32).collect();
                let j_exact_l = model.project_logits(&jv_f32, true, use_gpu)?;
                println!("  {} J-exact-CD : {}", layer_names[li], top_tokens_str(&j_exact_l, &tok, 5));
            }
        }
        println!("  {} final      : {}", layer_names[3], top_tokens_str(final_logits, &tok, 5));
    }
    println!("\n(workspace readout + central-diff JVPs in {:.2}s)", tj.elapsed().as_secs_f32());
    Ok(())
}
