# Q0: reproduce Queen (HCE-4) inside modgrad before building on it (plan; pre-registration of the pass rule)

Written 2026-11-03. Status labels: **measured** (has run and produced a number), **built** (code with passing tests), **planned**.

**Why:** our chess code has never run end to end. No model of ours has a chess Elo. The user's rule is to reproduce first: Queen gets the same treatment as the CMM gate.

## 1. What we have (as of writing)

| Item | Status |
|---|---|
| Queen HCE-4 release (`princeton-nlp/queen_hce-4`) in `~/rotko/queen-work/hf/queen_hce-4` | **Downloaded and verified:** all three weight files match the SHA-256 hashes in the release's `release.json` |
| Leela BT5 encoder `lc0/model.safetensors`: 1024 × 15 layers × 32 heads, RPE on q/k/v, no smolgen, 112 input planes; release.json names it `BT5-1024x15x32h-rpe-swa-3700000` | Downloaded. ≈ 240M parameters, f32 |
| Bridge `xattn.pt`, converted to `xattn.safetensors` with `torch.load(weights_only=True)` in an isolated process: 16 blocks × {alpha_attn, alpha_ffn, W_Q 2048×2048, W_K/W_V 2048×1024, W_O, norm_y, norm_x, norm_ffn, FFN 2048→4096→2048} at decoder layers 0, 2, …, 30 | Converted. 224 tensors, 470M parameters, f32 |
| Their fine-tuned SmolLM3-3B `model.safetensors` (bf16, 6.2 GB) | Downloaded |
| Their runner (`infer.py`, vLLM, CUDA-only) | **Not usable here:** our GPU is AMD. Not run |
| Our side: `modgrad-mouth` (gated cross-attention bridge into SmolLM3, gradchecked), SmolLM3 loader, `modgrad-chess` (rules, Lc0 POV planes, UCI, judge), Stockfish 19, BT4, Maia-1100 | Built (pieces). **Never joined** |

## 2. Steps (all planned)

1. **BT5 forward in Rust** (`modgrad-chess`, beside `encode.rs`): 112-plane input, embedding, 15 encoder layers with RPE attention and Mish FFN, outputs `[64, 1024]` per layer.
   - **Parity:** against the reference `lc0/hf_model.py` run on CPU in an isolated Python process (the release's own validation does "LC0 CPU forward (1,16,64,1024)"), on 200 positions. Max relative error ≤ 1e-3 at every layer.
   - Before running any of their Python, I read it. Their downloaded code runs only from its own directory with `python -I`.
2. **Bridge block matching Queen's `DenseXAttnInfer`** in `modgrad-mouth`: gated attention plus gated FFN, LayerNorms, the GQA layout their K/V dims imply, and encoder layer i feeding decoder layer 2i.
   - **Parity:** one block against their PyTorch block on random inputs, error ≤ 1e-4.
3. **The full forward pass:** encoder → bridge → their SmolLM3-3B, with their prompt (`inference_config.json`, `chat_template.jinja`) and their move parsing.
   - **Parity:** next-token log-probabilities on 20 positions against their PyTorch model on CPU (slow, one-off). Mean absolute difference ≤ 0.05 nats.
4. **Memory and placement:** bf16 decoder 6.2 GB, bridge 0.94 GB in bf16, encoder 0.48 GB. That is tight on the 8 GB 7600M. The decoder can run on the host, as `modgrad-mouth` already does. Every HIP path syncs per forward call.

## 2a. Progress

- **Step 1: MEASURED, PASS (2026-11-03, e1dcbb0).** `modgrad-chess::bt5` matches the release's reference forward on 200 positions (Lichess 2013-01 tail; 130 with 7 prior positions, 20 opening, 25 short history, 15 repetitions, 10 full games):
  - all 16 states (embedding + 15 layers): max relative error ≤ 1.2e-5 (spec 1e-3; per position and state, max|Δ| / max|ref|);
  - 112-plane builder: exact on 200/200, in both the FEN+history and root+moves forms.
  - CPU speed under load: ≈ 4.9 positions/s at batch 32 on 4 threads.
  - **Settled in step 2:** Queen runs with `pov=True` (flamingo_generate.py:44), so the side-to-move states feed the bridge unflipped.
- **Step 2: MEASURED, PASS (2026-11-03).** `modgrad_transformer::dense_xattn` matches the release's own `DenseXAttnInfer` (run unchanged, with vLLM stubbed) on all 16 blocks.
  - Worst pre-gate attention/FFN relative error: 6.4e-7 (spec 1e-4). Prefill and decode paths agree.
  - Block math as found: LayerNorm eps 1e-5; 16 heads × 128 (full MHA); `y += tanh(α_attn)·W_O·SDPA`, then `y += tanh(α_ffn)·fc2(relu(fc1(LN y))²)`; no mask.
  - Placement: block i reads BT5 state i and runs as a pre-hook before decoder layer 2i (layers 0–30). Every row attends, on prefill and on each decode step.
  - Lives in `modgrad-transformer`, because `modgrad-mouth` always builds ROCm.
  - **For step 3:** Queen serves bf16 everywhere. The reference precision for the full-forward parity must be chosen explicitly. The prompt must be rendered from `chat_template.jinja`, which always writes a system header, with `enable_thinking=False`.

- **Step 3: MEASURED, PASS (2026-11-03).** `modgrad_chess::queen` (feature `queen`; bin `queen_parity`) matches a reference built from HF `SmolLM3ForCausalLM` (transformers 5.7, f32, eager) plus the release's unchanged `DenseXAttnInfer` as forward pre-hooks. Their own model class is a vLLM wrapper around the same HF code, so it was not used. Reference script: `crates/modgrad-chess/tests/fixtures/queen_forward_parity.py`.
  - Both sides f32, from the bf16 weights widened exactly. Reference BT5 states are the step-1 fixture; our side builds its own planes and runs our BT5.
  - Prompt: our rendering of `chat_template.jinja` is byte-identical to HF `apply_chat_template` (454 bytes, `enable_thinking=False`). Token ids are identical (100 tokens, no BOS). As written, the template closes the system turn with `<|im_end|>` only when tools are given, so none follows the system text.
  - 20 positions (evenly spaced over the step-1 set: full7, opening, truncated, repetition, longhist).
    - Last prompt row, full vocabulary: mean |Δlog p| 1.7e-5 (worst position 3.9e-5; spec 0.05), max 1.7e-4, top-1 20/20.
    - 16 generated rows, teacher-forced on the reference's greedy tokens: mean 1.3e-5, max 1.5e-4, top-1 320/320.
    - Incremental decode (prefill, then one token per step), on 4 positions: max 1.7e-4, top-1 68/68.
  - Fixed on the way: the HF loader ignored transformers-5 `rope_parameters.rope_theta` and would have run RoPE at θ = 1e4 instead of 5e6.
  - CPU f32, 8 threads, under nice:
    - BT5: 0.12 s per position. Bridge K/V: 0.09 s per position.
    - Full forward over 116 tokens: 4.0 s.
    - Prefill plus 16 decode steps: about 22 s, so about 1.1 s per decode token.
  - The HF reference took about 22 s for its 16 greedy tokens.

## 3. Pass rule for Q0 (pre-registered)

**Metric:** move quality against Stockfish 19.
- 500 positions from held-out Lichess games (plies 12–80, not in Queen's training pools as far as we can tell).
- Our port plays its move at Queen's settings (temperature 0.6, top-k 20, top-p 0.95, seed scheme as in their README).
- Each move is scored with `Judge` (Stockfish 19, depth 18): the share of moves that are not mistakes (within 0.05 win probability of Stockfish's best), and the mean win-probability loss.

**PASS:** our port's not-a-mistake share is within 5 points of the same positions scored on a reference run of Queen's own model.
- Queen's runner cannot run here, so the reference is their PyTorch model on CPU (no vLLM) on a 100-position subset, or, failing that, Queen's own reported regret numbers where their benchmark overlaps.
- Fidelity is also required: parity steps 1–3 must pass.

**FAIL:** parity fails, or the gap exceeds 5 points.

**Not claimed by Q0:** an Elo number. A 32-game ladder against Maia nets and depth-limited Stockfish comes after PASS, as the first measured chess Elo for any model in our stack.

## 4. After Q0

Only after PASS: CR-1 (transfer, [chess-rl.md](chess-rl.md) §5), and the CTM-as-brain variant from project notes, where the CTM replaces the decoder's search.
