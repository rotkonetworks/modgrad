//! Smoke test for native mmap-backed `Inkling-2-Mini` GGUF inference + residual taps.
//!
//! Usage:
//!   # CPU:
//!   cargo run --release -p modgrad-transformer --example inkling2_smoke -- \
//!     /steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf "The capital of France is" 8
//!   # Resident RX 9070 XT GPU:
//!   ROCM_ARCH=gfx1201 cargo run --release -p modgrad-transformer --features rocm --example inkling2_smoke -- \
//!     /steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf "The capital of France is" 20 --gpu

use std::time::Instant;

use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
use modgrad_transformer::inkling2::Inkling2LoopState;
use modgrad_transformer::inkling2_gguf::QuantizedInkling2Model;

fn step_model(
    model: &QuantizedInkling2Model,
    state: &mut Inkling2LoopState,
    id: u32,
    use_gpu: bool,
) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
    if use_gpu {
        #[cfg(feature = "rocm")]
        {
            return model.forward_step_with_taps_gpu(state, id);
        }
        #[cfg(not(feature = "rocm"))]
        {
            return Err("--gpu requested but binary was built without --features rocm".into());
        }
    }
    Ok(model.forward_step_with_taps(state, id))
}

fn main() -> Result<(), String> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let use_gpu = raw_args.iter().any(|a| a == "--gpu");
    let args: Vec<&str> = raw_args.iter().filter(|a| a.as_str() != "--gpu").map(String::as_str).collect();

    let gguf_path = args.first().copied().unwrap_or("/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf");
    let prompt = args.get(1).copied().unwrap_or("The capital of France is");
    let gen_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);

    let t0 = Instant::now();
    #[allow(unused_mut)]
    let mut model = QuantizedInkling2Model::open(gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    println!(
        "Loaded {} in {:.2}s | d={} layers={} (virt={}) experts={}/{} vocab={}/{}",
        gguf_path,
        t0.elapsed().as_secs_f32(),
        model.cfg.hidden_size,
        model.cfg.num_hidden_layers,
        model.cfg.virtual_layers(),
        model.cfg.n_routed_experts,
        model.cfg.num_experts_per_tok,
        model.cfg.vocab_size_unpadded,
        model.cfg.vocab_size_padded
    );

    if use_gpu {
        #[cfg(feature = "rocm")]
        {
            let tu = Instant::now();
            let vram = model.enable_gpu()?;
            println!(
                "Uploaded to GPU VRAM: {:.2} GiB ({} bytes) in {:.2}s",
                vram as f64 / (1024.0 * 1024.0 * 1024.0),
                vram,
                tu.elapsed().as_secs_f32()
            );
        }
        #[cfg(not(feature = "rocm"))]
        {
            return Err("--gpu requested but binary was built without --features rocm".into());
        }
    }

    let mut prompt_ids = Vec::new();
    if let Some(bos) = tok.bos_token_id {
        prompt_ids.push(bos);
    }
    prompt_ids.extend(tok.encode(prompt));
    println!(
        "Prompt ({} tokens, mode={}): {:?} -> {:?}",
        prompt_ids.len(),
        if use_gpu { "GPU" } else { "CPU" },
        prompt,
        prompt_ids.iter().map(|&id| (id, tok.decode_token(id))).collect::<Vec<_>>()
    );

    let mut state = Inkling2LoopState::new(&model.cfg);
    let mut logits = Vec::new();
    let mut taps = Vec::new();
    let t_pf = Instant::now();
    for &id in &prompt_ids {
        let (l, tp) = step_model(&model, &mut state, id, use_gpu)?;
        logits = l;
        taps = tp;
    }
    let pf_s = t_pf.elapsed().as_secs_f32();
    println!("Prefill {} tokens in {:.3}s ({:.2} tok/s)", prompt_ids.len(), pf_s, prompt_ids.len() as f32 / pf_s.max(1e-6));
    print!("Residual taps: ");
    for (id, v) in &taps {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        print!("L{id}(norm={norm:.2}) ");
    }
    println!();

    let mut generated = String::new();
    let mut decode_s = 0.0f32;
    let mut decode_n = 0usize;
    for step in 0..gen_tokens {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        if step == 0 {
            println!("Top-10 next tokens:");
            for &idx in order.iter().take(10) {
                println!("  {:6} {:10.4} {:?}", idx, logits[idx], tok.decode_token(idx as u32));
            }
        }
        let next_id = order[0] as u32;
        let piece = tok.decode_token(next_id);
        generated.push_str(&piece);
        if step + 1 < gen_tokens {
            let ts = Instant::now();
            let (l, _) = step_model(&model, &mut state, next_id, use_gpu)?;
            let dt = ts.elapsed().as_secs_f32();
            decode_s += dt;
            decode_n += 1;
            logits = l;
            println!("  step {step}: id={next_id} piece={piece:?} (next {:.1}ms)", dt * 1000.0);
        } else {
            println!("  step {step}: id={next_id} piece={piece:?}");
        }
    }
    if decode_n > 0 {
        println!(
            "Decode throughput: {:.2} tok/s ({:.1} ms/tok avg over {} tokens)",
            decode_n as f32 / decode_s.max(1e-6),
            decode_s * 1000.0 / decode_n as f32,
            decode_n
        );
    }
    println!("\nCompletion: {prompt}{generated}");
    Ok(())
}
