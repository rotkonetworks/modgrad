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
  - **Open for step 2:** states come out in side-to-move order. Queen's `encode_planes(pov=False)` flips Black-to-move states to board order. Which one the bridge was trained with must be settled from their code.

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
