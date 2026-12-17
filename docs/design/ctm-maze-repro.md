# CTM maze reproduction (pre-registration)

**Shelved 2026-11-02 (Tommi): not run.** Mazes are not where the value is; the CMM
reproduction (recall, parity) is the check on our CTM core. Revive this only if that
gate fails in a way that points at the CTM core.

Written 2026-11-02, **before any implementation or training run**. Nothing in
this document has been run. The only executions behind it are read-only
inspections: the paper's maze PNGs (route lengths, train/test overlap) and an
analytic parameter count of the reference code's configurations. Their scripts
were scratch files and are not committed.

**Goal.** Either reproduce the CTM paper's maze result in our Rust SDK, or know
exactly where our implementation differs from it.

**Sources**
- **Paper.** Darlow, Regan, Risi, Seely, Jones, *Continuous Thought Machines*, arXiv 2505.05522 **v4** (HTML, read in full; local dump `papers_dl/ctm.txt`). Relevant parts: §4, App. D (D.1 data, D.2 architecture and optimiser, D.3 curriculum, D.5 curves), App. G.3 (Tables 4 and 5, Fig. 26), §3.5 loss (eq. 11).
- **Reference code.** github.com/SakanaAI/continuous-thought-machines at commit `4a6c9c3` (2025-12-29). Files read: `tasks/mazes/{train.py, README.md, scripts/train_ctm.sh}`, `models/{ctm.py, modules.py, resnet.py, utils.py}`, `utils/{losses.py, schedulers.py}`, `data/custom_datasets.py` (`MazeImageFolder`).
- **Reference data.** The repository's maze archive: Google Drive id `1cBgqhaUUtsrll8-o2VY42hPpyBcfFv86`, `mazes.zip`, 269,254,984 bytes, sha256 `81b36435…75de23`. It was inspected, not committed.
- **Our side.**
  - `crates/modgrad-ctm/src/cmm/{attn.rs, ctm.rs}`: `AttnCtm` over `Ctm<NoMemory>`.
  - `crates/modgrad-ctm/src/maze.rs`.
  - `crates/modgrad-ctm/examples/maze_label_fraction.rs`: the earlier "paper-style" run.
  - The typed CTM (`src/{config.rs, forward.rs}`).
  - Line numbers are at `tasks-episode` HEAD `b508539`.

**The earlier attempt.** `maze_label_fraction` SUP-100 (commits bbad5e2 → 4fbd960, worktree `/steam/rotko/modgrad-maze`) was our "paper-style" run.
- Result: **45.2 ± 5.1 % walk-solve on 11×11** (seeds 50.0 / 45.7 / 39.9), failing its own 50% gate; 6.4% on 17×17.
- It differed from the paper in board size, metric, model size, ticks, recipe, backbone and several architectural details (§2).
- So that number says nothing about whether our CTM reproduces the paper.

---

## 1. The paper's setup

### 1.1 Two maze results, and which one has numbers

| | Main maze result (§4, App. D) | NLM/sync ablation (App. G.3) |
|---|---|---|
| Mazes | 39×39 pixel images (`large`), 45,000 train / 5,000 test; generalisation to 99×99 | **15×15 pixel images** (`small`), 9,000 train / 1,000 test |
| Route | 100 moves | 50 moves |
| Model | 31,998,330 params, T = 75 | **8,967,160 params**, T = 50 |
| Training | 1,000,000 iterations, batch 64, 1×H100 | **100,000 iterations**, batch 64 (inferred) |
| Reported numbers | **None in text.** Fig. 4 (accuracy vs path length, 99×99 re-application) and Fig. 9 (loss curves) are figure-only; the text says only "significantly outperforms". | **Table 5 (2 seeds):** CTM **94.6 ± 0.7 % per-step accuracy, 65.9 ± 5.7 % solve rate**. Ablations: no-NLM 82.9 ± 4.4 / 35.0 ± 7.2; no-sync 85.1 ± 0.5 / 37.5 ± 0.7; LSTM+sync 82.4 ± 0.9 / 33.8 ± 3.3. Text: the ablations are "unable to achieve a solve rate above 50%". |

**The target is G.3's CTM row: 65.9 ± 5.7 % solve, 94.6 ± 0.7 % per-step accuracy on 15×15 mazes.**
- It is the only text-stated maze number for the CTM in the paper.
- It is also the only one at a scale we can run (§3.3).

The CMM paper's Table 1 CTM row (39×39, 88.8 ± 8.3 action / 37.4 ± 38.7 maze) is not used as a bar, for three reasons:
- it uses a different recipe (batch 1024, lr 1e-3, 9,000 epochs, 50 steps, c = 25);
- its seeds span 12–82 %;
- it is a different paper's run.

### 1.2 Three sources disagree on the configuration; the parameter count decides

**Main result.** For the 39×39 run, the paper's D.2 text and the code's two launch commands give different settings:

| Setting | D.2 text | `scripts/train_ctm.sh` | `tasks/mazes/README.md` ("the maze training that we used for the paper") |
|---|---|---|---|
| Synapse depth | k = 16 ("8 down, 8 up") | `--synapse_depth 8` | `--synapse_depth 4` |
| Heads | 16 | 16 | 8 |
| Sync | dense, J_out = J_action = 32 | first-last, 64 / 32 | first-last, 64 / 32 |
| Dataset | 39×39 | `mazes-large` (39×39) | `mazes-medium` (19×19 in the archive) |
| **Analytic params** | 54,029,504 | **31,998,330 = paper's count exactly** | 20,176,510 |

**Ablation.** For the G.3 run:
- Table 4 gives d_model 1024, d_input 256, k = 8, D_out = D_action = 1024 and a column "Iterations = 50". That 50 is the tick count; the G.3 text says 100,000 training iterations.
- The README "small training run" command gives n_synch_out = n_synch_action = 128 (random-pairing). That totals **8,511,992** params, not the paper's 8,967,160.
- With **random-pairing 1024 / 1024** the count is **8,967,160, the paper's number exactly**:

| Component | Params |
|---|---|
| ResNet-18 stem + layer1 | 149,824 |
| `initial_rgb` | 12 |
| `kv_proj` | 17,152 |
| `q_proj` | 262,400 |
| Multi-head attention (MHA) | 263,168 |
| U-Net synapse | 6,218,160 |
| NLMs | 1,771,522 |
| Start states | 26,624 |
| Decays | 2,048 |
| Output projector | 256,250 |

**Rule used here.** We follow the configuration whose analytic parameter count equals the printed one. Where the paper is silent, we take the README small command, then the `train.py` defaults. Such settings are marked *inferred* below.

### 1.3 The G.3 configuration we reproduce

**Data** (paper D.1; reference loader `MazeImageFolder`; facts measured on the archive)
- `small` = 15×15 RGB PNGs, **9,000 train / 1,000 test**. Train and test are disjoint by **raw-pixel** hash (0 of 1,000 test images occur in train). This hash includes the endpoints and the blue path, so the same wall grid with different endpoints would not collide. The stricter wall-grid hash (path and endpoints stripped) is not yet measured; it runs before any ABOVE claim (§4.1).
- The mazes are perfect: on average 97 open pixels of 225 = 2·49 − 1 on a 7×7 cell lattice.
- Colours:
  - walls black;
  - open cells white;
  - start red (1,0,0);
  - goal green (0,1,0);
  - **the solution path drawn in blue (0,0,1)**.
- Labels: the loader follows the blue pixels from red to green (priority up, down, left, right). This gives **pixel moves** (one move = one pixel, so one cell = 2 moves). It then erases blue to white before the image is used. Inputs are scaled to [−1, 1] (`expand_range` True).
- Classes: 0 up, 1 down, 2 left, 3 right, 4 wait. The target is the first **50** moves, padded with wait.
- Route lengths (our measurement), in pixel moves:

  | Split | Min | Median | Mean | Max | Over 50 |
  |---|---|---|---|---|---|
  | Train | 2 | 24 | 26.3 | 86 | 887 / 9,000 |
  | Test | 2 | 24 | 26.7 | 82 | 100 / 1,000 |

  Routes over 50 are **truncated**: their target is the first 50 moves.
- Training augmentation, each applied independently:
  - with p = 0.5, rotate by ±90° (sign uniform);
  - then with p = 0.5, flip horizontally;
  - then with p = 0.5, flip vertically.

  This covers the full dihedral group, but not uniformly over its 8 elements.
- Sampling is shuffled epochs with `drop_last`. There is no augmentation at test time.
- Generator: the paper's text names the maze-dataset library; the algorithm for `small` is not stated. This does not matter: **we use their PNGs**, so the generator drops out.

**Architecture** (`models/ctm.py`; configuration from Table 4 plus the README small command)
- **Input.** `initial_rgb`: a learnable 1×1 conv, 3→3 channels.
- **Backbone `resnet18-1`.**
  - Stem: 3×3 conv with 64 channels, stride 1, no bias, then BatchNorm, ReLU, and max-pool (k3, s2, p1).
  - `layer1`: 2 BasicBlocks of 64 channels with BatchNorm.
  - Output: 8×8 = **64 tokens × 64 channels**. There is **no positional embedding**.
- **KV path.** `kv_proj` = Linear(64→256) + LayerNorm(256). Then `nn.MultiheadAttention(256, heads, dropout 0)`, which has its own q/k/v in-projections and out-projection, all with biases. Heads = **4** (README; inferred, since Table 4 omits it).
- **Per tick.**
  - Action sync → `q_proj` = Linear(1024→256) → MHA query (1 query, 64 keys).
  - Synapse input: `concat(attn_out, z)`.
  - Synapse: U-Net, `synapse_depth 8`. Widths are `linspace(1024, 16, 8)` = 1024, 880, …, 16, giving 7 down and 7 up blocks.
    - First projection: Linear → LN → SiLU.
    - Each down block: Dropout → Linear → LN → SiLU.
    - Each up block: Dropout → Linear → LN → SiLU, then add the skip and apply LN.
- **Trace.** M = **25** pre-activations.
- **NLM ("deep").**
  - Stage 1: SuperLinear(25 → 2·32, per neuron), then GLU.
  - Stage 2: SuperLinear(32 → 2), then GLU.
  - Each SuperLinear divides its output by a **learnable scalar T** (init 1). Weights are initialised U(±1/√(in+out)); biases are 0. There is no norm (`do_normalisation` False).
- **Start states.** Learnable: z⁰ ~ U(±1/√d) and the trace ~ U(±1/√(d+M)).
- **Sync.**
  - Random-pairing with **1024 out pairs and 1024 action pairs**. Indices are drawn with `np.random.choice`, i.e. **with replacement**. Self-pairs are possible by chance; `n_random_pairing_self` = 0.
  - Decays r = exp(−clamp(p, 0, 15)), p initialised at 0.
  - Recursion: α ← rα + z_l z_r, β ← rβ + 1, **S = α / √β**.
  - The out-sync accumulator is **initialised from z⁰ before the loop**. The action sync's first call also uses z⁰.
- **Output.** Linear(1024 → 250) per tick, reshaped to 50 × 5.
- **Ticks.** T = **50**. Dropout is 0 (the small command passes no `--dropout`).

**Loss** (`utils/losses.py::maze_loss`, `use_most_certain=True`; Listing 5 in the paper's appendix prints the classification loss by mistake)
1. Per tick, compute cross-entropy at each of the 50 route positions.
2. Curriculum:
   - Let p_t = the correct-prefix length at tick t. Take P = max_t (max(p_t, 1) − 1); this is `correct_mask[:,0]=1` followed by argmax over the cumulative sum.
   - Average the CE over positions `< min(P + 5, 50)`. This is **p + 4 positions when the prefix is non-empty, and 5 when it is empty** (lookahead 5).
3. Ticks: t₁ = argmin of the masked CE, and t₂ = argmax certainty, both per sample. Certainty is 1 − the normalised entropy averaged over the 50 positions.
4. Loss = mean over the batch of (L_{t₁} + L_{t₂}) / 2.

**Optimiser.**
- AdamW with betas (0.9, 0.999), eps 1e-8, weight decay 0, lr **1e-4**, batch **64**, **100,000** iterations (`--training_iterations 100001`).
- `WarmupCosineAnnealingLR`: linear from 1e-20 to 1e-4 over **5,000** steps (the `train.py` default; the small command omits it, so this is inferred). Then cosine to η_min 1e-7.
- **No gradient clipping** (default −1). fp32 (no AMP). On CUDA, `set_float32_matmul_precision('high')` means TF32 matmuls.

**Evaluation** (`train.py`, every `track_every`; the small command uses 2,000 steps)
- `model.eval()`: BatchNorm uses running statistics. Each test maze is taken at its **most-certain tick**.
- **Solve rate** (`test_accuracies_most_certain_permaze`): the argmax route equals the target at **all 50 positions, wait padding included**. This is exact match against the unique path, truncated at 50.
- **Per-step accuracy** (`test_accuracies_most_certain`): the fraction of the 50 positions correct, **padding included**. The median route is 24, so about half the positions are waits, which inflates this number.
- `n_test_batches 50` × `batch_size_test 32` ≥ 1,000, so the full test set is used.
- Table 5 is read as the final evaluation at step 100,000 (inferred: the text says "final results").

**Seeds.** 2 (Table 5, Fig. 26). The seed values are unknown. Whether "±" is a sample or population std is unknown.

---

## 2. Difference table: paper (G.3) vs ours

Legend:
- **same**: same function.
- **differs**: with our file:line.
- **unknown**: the paper and code do not pin it down.

"Ours" means `AttnCtm` + `Ctm<NoMemory>` (`src/cmm/`) as configured and trained by `examples/maze_label_fraction.rs`, which produced the 45% run. All paths are under `crates/modgrad-ctm/`.

### 2.1 Data

| # | Item | Paper | Ours | Status |
|---|---|---|---|---|
| D1 | Maze source | `small` PNGs (maze-dataset), 9,000 / 1,000 | Our randomised-DFS generator, 10,000 / 1,000 / 1,000 OOD (`src/maze.rs:76-111`, `examples/maze_label_fraction.rs:155`) | differs |
| D2 | Board | 15×15 px (7×7 cells) | 11×11 px (5×5 cells) (`maze_label_fraction.rs:149`) | differs |
| D3 | Endpoint distribution | As generated: route 2–86 px, median 24 | Random start; goal at cell distance 4–16, i.e. 8–32 px (`src/maze.rs:99-107`) | differs |
| D4 | Input encoding | RGB in [−1,1]: wall −1, open +1, start (1,−1,−1), goal (−1,1,−1); blue path erased | Channel 0 wall ±1, channel 1 start flag, channel 2 goal flag (`src/maze.rs:43-55`) | differs (a fixed linear recoding, absorbed by `initial_rgb`) |
| D5 | Move unit | Pixel moves | Cell moves (1 = 2 px) (`src/maze.rs:6`) | differs |
| D6 | Route length | 50, truncated, wait-padded | 16, never truncated (`maze_label_fraction.rs:152`, `src/maze.rs:144-145`) | differs |
| D7 | Label | Unique path, by following the blue pixels | BFS shortest path, unique in a perfect maze (`src/maze.rs:134-150`) | same (on perfect mazes) |
| D8 | Class order | up, down, left, right, wait | same (`src/maze.rs:13-16`) | same |
| D9 | Augmentation | rot ±90 (p .5), hflip (p .5), vflip (p .5) | Uniform over 8 dihedral elements (`maze_label_fraction.rs:469`, `src/maze.rs:173`) | differs (same group, different distribution) |
| D10 | Sampling | Shuffled epochs, `drop_last` | i.i.d. uniform draws from the pool (`maze_label_fraction.rs:465`) | differs |
| D11 | Positional embedding | None | None (`src/cmm/attn.rs:7`) | same |

### 2.2 Architecture

| # | Item | Paper | Ours | Status |
|---|---|---|---|---|
| A1 | Input 1×1 conv | Learnable 3→3 | None | differs |
| A2 | Backbone | ResNet-18 stem + layer1, BatchNorm, max-pool → 8×8 × 64 | 3 × (3×3 conv 32 ch + ReLU), no norm, no pool, no residual → 121 tokens × 32 (`src/cmm/attn.rs:100-107, 132-152`). Our `Ops` has **no batch-norm, max-pool or dropout** (`modgrad-autograd/src/numeric.rs:20`). | differs |
| A3 | KV path | Linear(64→256) + LN, then MHA k/v in-projections (with bias) | LN over backbone channels, then bias-free `wk`, `wv` (`src/cmm/attn.rs:157-160`) | differs |
| A4 | Query path | Linear(action sync → 256), then MHA q in-projection (bias), **no norm** | **LayerNorm on the action sync**, then one Linear + bias (`src/cmm/attn.rs:188-189`). Documented pilot deviation 1 (`maze_label_fraction.rs:93`). | differs |
| A5 | Attention size | d_input 256, 4 heads × 64 | 4 heads × 16 → `wo` → d_in 64 (`maze_label_fraction.rs:167-171`) | differs |
| A6 | Attention out-projection | MHA out_proj 256→256, bias | `wo` heads·d_head → d_in, bias (`src/cmm/attn.rs:196`) | same in form |
| A7 | Neurons d | 1024 | 256 (`maze_label_fraction.rs:170`) | differs |
| A8 | Synapse | U-Net depth 8 (7 down / 7 up), SiLU, LN, skip + LN | One gated linear + LN, `syn_depth: 1` (`maze_label_fraction.rs:183`; `src/cmm/ctm.rs:337-341`). The U-Net exists and is gradchecked: `src/cmm/ctm.rs:225-242, 381-399`. Widths use `round` (`:227`) vs the paper's `int`; identical at d = 1024 (step 144). | differs (the U-Net is available) |
| A9 | Extra LN after the synapse | None (the U-Net ends in LN) | LN on, `syn_out_ln` (`src/cmm/ctm.rs:347`; switch at `:96`) | differs (the switch exists) |
| A10 | Synapse input order | `[attn_out; z]` | `[z; x]` (`src/cmm/ctm.rs:336`) | same (a permutation of the weights) |
| A11 | Dropout | 0 | none | same |
| A12 | Memory length M | 25 | 8 (`maze_label_fraction.rs:172`) | differs |
| A13 | NLM form | Two-stage SuperLinear: M→2H → GLU → H→2 → GLU, H = 32 | `Nlm::TwoStage`, same form (`src/cmm/ctm.rs:251-256, 362-368`), H = 4 (`maze_label_fraction.rs:173`) | differs (form same, width differs) |
| A14 | NLM temperature T | Learnable scalar per SuperLinear, output / T | None | differs |
| A15 | NLM init | U(±1/√(in+out)), bias 0 | Normal(1/√M) and Normal(1/√H), bias 0 (`src/cmm/ctm.rs:252-255`) | differs |
| A16 | GLU split convention | torch `GLU()` on the last dim: first half · σ(second half) per neuron | `grouped_glu(h1, d, h)` (`src/cmm/ctm.rs:365`) | unknown (check against torch in the parity test) |
| A17b | Linear and conv weight init | torch default U(±1/√fan_in) (kaiming-uniform form) | Normal(1/√fan_in) (`src/cmm/ctm.rs:220, 229`; `src/cmm/attn.rs:103, 113-117`) | differs (scale/shape of the init distribution only) |
| A17 | Start states | Learned; z⁰ U(±1/√d), trace U(±1/√(d+M)) | Learned; Normal(0.1) (`src/cmm/ctm.rs:243-247`) | differs (scale only) |
| A18 | Out-sync pairs | 1024 random pairs, with replacement | 256 distinct pairs, no self-pairs (`maze_label_fraction.rs:174`; `src/cmm/ctm.rs:176-186`) | differs |
| A19 | Action-sync pairs | 1024 random pairs, with replacement | 128 distinct pairs (`maze_label_fraction.rs:169`; `src/cmm/attn.rs:126`) | differs |
| A20 | Sync normalisation | α / √β | α / β (`src/cmm/ctm.rs:414-415`; `src/cmm/attn.rs:186-187`). The typed CTM has `SyncNorm::LegacySqrt` (`src/sync_norm.rs`), the cmm core does not. | differs |
| A21 | z⁰ in out-sync | Accumulator initialised from z⁰ | Starts at the first post-tick z (`src/cmm/ctm.rs:406-408`) | differs |
| A22 | z⁰ in action sync | First query from z⁰ | First query from z⁰ (`src/cmm/attn.rs:178-179, 225`) | same |
| A23 | Decays | exp(−clamp(p, 0, 15)), p init 0, separate for out and action | same (`src/cmm/ctm.rs:266, 296`; `src/cmm/attn.rs:119, 168`) | same |
| A24 | Output | Linear(sync → 250) per tick | Linear(sync → L·5) (`src/cmm/ctm.rs:268, 420`) | same in form |
| A25 | Ticks | 50 | 20 (`maze_label_fraction.rs:154`) | differs |
| A26 | Parameter count | 8,967,160 | ≈ 245k (`maze_label_fraction.rs:46`) | differs (37×) |
| A27 | Matmul precision | TF32 on H100 (`set_float32_matmul_precision('high')`) | fp32 | differs (benign; noted) |

### 2.3 Loss

| # | Item | Paper | Ours | Status |
|---|---|---|---|---|
| L1 | Dual-tick selection | t₁ = argmin masked CE, t₂ = argmax certainty, per sample; (L_{t₁} + L_{t₂}) / 2, batch mean | same (`maze_label_fraction.rs:298-300`) | same |
| L2 | Certainty | 1 − normalised entropy, mean over positions | Argmin of the summed entropy; same argmax (`maze_label_fraction.rs:292, 299`) | same |
| L3 | Prefix | Max over ticks of the correct-prefix length | same (`maze_label_fraction.rs:285-291`) | same |
| L4 | Curriculum horizon | `max(P,1) − 1 + 5` positions, clamped to the route length | `min(P + c, L)` with c = 4 (`maze_label_fraction.rs:153, 296`). Equals the paper's at P ≥ 1; **4 vs 5 at P = 0**. With c = 5 it would be off by one at every P ≥ 1. | differs (off by one at P = 0) |
| L5 | Masked CE per tick | Sum over masked positions / count | same (`maze_label_fraction.rs:297`) | same |
| L6 | Gradient through selection | Argmins non-differentiable (indices) | same (host-side selection, surrogate gradient; `maze_label_fraction.rs:263-321`) | same |

### 2.4 Optimiser and training

| # | Item | Paper | Ours | Status |
|---|---|---|---|---|
| O1 | Optimiser | AdamW (0.9, 0.999), eps 1e-8, weight decay 0 | same (`maze_label_fraction.rs:485`) | same |
| O2 | Learning rate | 1e-4 | 1e-3 (`:159`) | differs |
| O3 | Warmup | 5,000 steps (inferred), linear from 1e-20 | 500, linear from lr/500 (`:160, 323-324`) | differs |
| O4 | Decay | Cosine to 1e-7 | Cosine to 0 (`:325-326`) | differs (minor) |
| O5 | Clipping | None | Global norm 1.0 (`:161, 483`) | differs |
| O6 | Batch | 64 | 16 (`:157`) | differs |
| O7 | Steps | 100,000 | 120,000 (`:158`) | differs |
| O8 | Precision | fp32 (TF32 matmuls) | fp32 | see A27 |

### 2.5 Evaluation

| # | Item | Paper | Ours | Status |
|---|---|---|---|---|
| E1 | Tick read | Most-certain tick per sample | same (`maze_label_fraction.rs:204-213, 346`) | same |
| E2 | Primary metric | **Exact match** of all 50 positions incl. waits | **Walk-solve**: follow moves until the first wait; success iff the goal is reached with no wall hit; any valid route (`src/maze.rs:152-161`) | differs |
| E3 | Per-step accuracy | Mean over 50 positions incl. padding | Not reported; first-move accuracy instead (`maze_label_fraction.rs:355-359`) | differs |
| E4 | Normalisation layers at eval | BatchNorm running stats | n/a (no BN) | follows A2 |
| E5 | Checkpoint | Final, step 100k (inferred) | Final | same |
| E6 | Seeds | 2 | 3 | differs |

### 2.6 Unknowns, settled by choice rather than by the paper

| Unknown | Choice |
|---|---|
| Heads in G.3 | 4, from the README |
| Warmup in G.3 | 5,000, the `train.py` default |
| Seed values | 0 and 1 |
| Sample vs population "±" in Table 5 | The stricter reading is used for the bars (§4) |
| Final vs best checkpoint | Final |
| GLU split convention (A16) | Settled by the parity test (§3.1, step 0) |
| maze-dataset generator for `small` | Irrelevant: we use the PNGs |
| Out-sync dims: Table 4 "D_out 1024" vs README "n_synch 128" | Settled by the parameter count (1024) |
| Table 5 column → code variable | Inferred: "Test Accuracy" = `test_accuracies_most_certain`, "Test Solve Rate" = `test_accuracies_most_certain_permaze`. The paper never names the variables. |

### 2.7 The GPU path today

The batched typed CTM, the GPU-capable path (`ctm_forward_typed_batched` / `ctm_backward_typed_batched`, `src/forward.rs`):
- has the paper-shaped pieces: U-Net synapse, `SyncNorm::LegacySqrt`, `n_random_pairing_self`, `heads`;
- but **hardcodes `n_tokens = 1`** (`src/forward.rs:1452`; also `:666`, `:852` in the per-sample typed forwards), so it cannot attend over 64 image tokens;
- and has no conv/ResNet backbone.

The trainable multi-token attention paths are `cmm::AttnCtm` (autograd tape, CPU only) and the untyped batch-1 `ctm_forward` with `spatial`.

---

## 3. Reproduction plan

### 3.1 What we fix, all behind flags whose defaults leave current behaviour bit-for-bit unchanged

These are fixed in the `cmm` core and `AttnCtm`. A golden test pins `CoreOptions::default()` and `AttnCtmConfig` defaults, as `4ea6a53` did for the CMM knobs.

| Flag (proposed name) | Fixes | Notes |
|---|---|---|
| `CoreOptions.sync_norm: Mean \| Sqrt` | A20 | Applies to the out sync in `Ctm` and the action sync in `AttnCtm`. |
| `CoreOptions.sync_seed_z0: bool` | A21 | Out-sync accumulator seeded from the initial z. |
| `Pairing::WithReplacement { n_self }` | A18, A19 | `np.random.choice` semantics. Also add `Pairing::FirstLast { j }` (dense J(J+1)/2 upper triangle) so the released 39×39 checkpoint can be loaded (§4.3). |
| `InitState::LearnedUniform` | A17 | Paper init scales. |
| `Nlm::TwoStageT` (or `nlm_temperature: bool`) | A14, A15 | Learnable T per stage, uniform init. |
| `syn_out_ln: false` | A9 | Exists. |
| `syn_depth: 8` | A8 | Exists. |
| `AttnCtmConfig.q_ln: bool` (default true) | A4 | |
| `AttnCtmConfig.kv: Ours \| TorchMha` | A3, A5, A6 | Linear + LN + MHA with q/k/v in-projection biases and out-projection. |
| `AttnCtmConfig.backbone: Conv3 \| ResNet18L1` + `rgb_1x1: bool` | A1, A2 | Needs new `Ops`: **batch-norm** (train: batch stats over batch × H × W; eval: running stats, momentum 0.1, eps 1e-5), **max-pool 3×3 s2 p1**, and residual blocks. Each needs an FD gradcheck; BN also needs a train/eval switch in `Ops` callers. |

The data, loss, eval and recipe changes live in a new example, `examples/ctm_maze_repro.rs`, not in `maze_label_fraction`:
- **PNG loader** for the reference archive:
  - a port of `get_solution` (follow blue, priority U/D/L/R);
  - blue erased to white;
  - inputs scaled to [−1, 1];
  - pixel moves, route 50, truncated and wait-padded;
  - augmentation exactly as D9, at the same probabilities;
  - shuffled epochs with `drop_last`.

  The archive is fetched by a script with the sha256 above checked; it is never committed.
- **Curriculum:** the paper's exact horizon `max(P,1) − 1 + 5` (fixes L4).
- **Recipe:**
  - batch 64, lr 1e-4;
  - warmup 5,000 from 1e-20, cosine to 1e-7 over 100,001 steps;
  - no clipping; AdamW eps 1e-8, weight decay 0;
  - 100,000 steps.
- **Metrics:**
  - exact-match solve over 50 positions, incl. padding (primary);
  - per-step accuracy incl. padding;
  - as secondary, walk-solve (§4.4), first-move accuracy and mean most-certain tick.

  Evaluation every 2,000 steps on the full 1,000-maze test set and a 1,000-maze train subset. The verdict reads only the step-100,000 test values.

**Pre-run checks (gates, not results):**
- **Parameter count.** The faithful configuration must print **8,967,160** parameters. Any difference must be accounted for line by line; BatchNorm running stats are buffers, not parameters.
- **Gradcheck.** FD gradcheck of the full faithful `AttnCtm` at a toy size, through BN, max-pool, MHA, the T-scaled NLM and √β sync.
- **Step-0 parity.** Load identical weights, written by a small export script, into both implementations and compare logits.

### 3.2 Hardware and the two implementation paths

Available:
- **CPU**: build-node-07, pct 977, 16-core cap (user-approved for CPU runs; zig glibc-2.36 cross-build; local thermal/load watchdog). The local NUC as well.
- **GPU**: one RX 7600M XT, 8 GB, ROCm/rocBLAS.
  - Measured: about 1.6 TFLOPS sustained SGEMM at large shapes, about 27 µs per kernel launch (`hardware-split.md`), 46 µs host round trip.
  - Matvec loses to the CPU at every shape; matmul with n ≥ 64 wins.
  - Rocm/HIP work must sync every step (the HIP queue overflow crashed Xorg on 2026-04-25).

Two paths:
- **Plan B (CPU tape, `cmm::AttnCtm`).**
  - Multi-token attention, U-Net and two-stage NLM exist and are gradchecked.
  - New work: the §3.1 flags and the BN / max-pool / ResNet ops.
- **Plan A (GPU, typed batched CTM).**
  - Needs n_tokens > 1 batched multi-head attention with backward.
  - Needs a ResNet-18-L1 backbone (conv, BN, pool) forward and backward on device.
  - Must be gradcheck-gated as in `project_ctm_backward_gradcheck`.
  - More engineering; faster if it works.

**Decision rule (pre-registered).** After §3.1 is implemented and gradchecked, run a speed probe: 50 training steps of the faithful configuration on bkk07 at 16 threads. The probe prints seconds per step only. Then:
- If it is **≤ 3.5 s/step** (≤ 4 days per seed), run Plan B.
- Otherwise build Plan A, and run only once its batched backward passes FD and step-0 parity with Plan B.

### 3.3 Compute estimate

**Faithful G.3 configuration.**

| Quantity | Value |
|---|---|
| MACs per sample per tick (forward) | ≈ 8.6 M: U-Net 6.22 M, NLM 1.70 M, q_proj 0.26 M, MHA 0.16 M, output 0.26 M |
| MACs per sample per episode (backbone + KV projections) | ≈ 19 M |
| MACs per sample (forward) | ≈ 50 × 8.6 M + 19 M ≈ 450 M |
| MACs per step (forward) | × 64 ≈ 28.8 G |
| FLOP per step, forward + backward (≈ 3× forward) | **≈ 173 GFLOP** |
| FLOP per seed (100k steps) | **≈ 17 PFLOP** |
| Training activations | ≈ 157k floats per sample-tick → ≈ 2 GB per step for BPTT over 50 ticks at batch 64 (tape overhead may double it). Fits the 8 GB GPU and the CPU's RAM. |

**CPU anchor.** Our earlier run: about 0.71 GFLOP per step at 0.0282 s/step on 4 threads (3,384 s for 120k steps, `runs/maze_label_fraction/SUP-100_s2.log`), i.e. **≈ 25 GFLOPS effective**. The faithful step is **≈ 240×** that work.

| Platform | s/step | Per seed | 2 seeds | Notes |
|---|---|---|---|---|
| CPU, 4 threads at 25 GFLOPS | ≈ 7 | ≈ 8 days | | |
| CPU, 16 cores at 50–100 GFLOPS | ≈ 1.7–3.5 | **≈ 2–4 days** | **≈ 4–8 days** | `hardware-split.md` §4.2 says the tape does not scale well with threads; the larger GEMMs (64 × 1280 × 1024) should be more efficient than the anchor's. |
| GPU, Plan A | ≈ 0.6–0.7 | **≈ 17–20 h** | ≈ 1.5 days | 173 GFLOP at an achieved 0.5–0.8 TFLOPS (64-row GEMMs) ≈ 0.22–0.35 s, plus ≈ 270 launches per tick (forward ≈ 90, backward ≈ 180) × 50 ticks × 27 µs ≈ 0.36 s. Plus the Plan A engineering. |

An independent sanity check: the reference README says its small configuration (8.5M params, the same shape) "can train ... locally without a GPU in 12–24 hours" for 100k steps, i.e. 0.4–0.9 s/step in PyTorch. That implies ≈ 200–400 GFLOPS, which suggests Apple MPS rather than a plain CPU (`train.py` picks MPS when present). It is not evidence about our tape, which measured 25 GFLOPS. The speed probe (§3.2) decides.

**Why not the main 39×39 result.**
- It has no text-stated number (figure-only).
- It needs ≈ 30 M MACs per sample-tick × 75 ticks × 64 × 1M steps ≈ **860 PFLOP**, 50× the G.3 run. That is about 3–6 months on our CPU and weeks on the 7600M even with Plan A.

So the chosen protocol is **G.3 at full paper scale** (15×15, 8.97M params, T = 50, 100k steps, batch 64, 2 seeds). It is not scaled down, and it is directly comparable to Table 5.
- **No shortened run counts as a reproduction.** A truncated run could only be compared with Fig. 26's curve, which is figure-only.
- If the CPU path comes in over budget and Plan A fails its gates, the fallback is **stop and report**, not a smaller protocol.

### 3.4 Run order

1. Implement the §3.1 flags with gradchecks, golden test, parameter count 8,967,160, and step-0 parity.
2. Speed probe; choose Plan B or Plan A (§3.2).
3. **R1:** faithful configuration, seeds 0 and 1, 100k steps. This decides the verdict.
4. Write the RESULT section, then the diagnosis or attribution runs (§4.3, §4.5).

---

## 4. Pre-registered bars

### 4.1 Primary: exact-match solve rate

Primary metric: the mean over seeds 0 and 1 of the exact-match solve rate on the 1,000 `small` test mazes, at step 100,000, read at the most-certain tick.

**Why the band is 2σ.**
- Table 5 gives the CTM's std over 2 seeds as s = 5.7. If our two seeds have the same spread, the difference of two 2-seed means has std √(s²/2 + s²/2) = s.
- So ±2s = **±11.4 points** is a ≈ 95% band for "same distribution".
- If the paper's "±" is a population std over 2 seeds, the per-seed std is 5.7·√2 = 8.1 and the band would be ±16. We use the narrower ±11.4, the stricter reading.
- Per-step accuracy is tighter (s = 0.7): ±1.4.

| Verdict | Rule |
|---|---|
| **MATCH** | Solve ≥ **54.5** (65.9 − 11.4) **and** per-step accuracy ≥ **93.2** (94.6 − 1.4). |
| **ABOVE** | Solve > 77.3 (65.9 + 11.4), evaluated **first**: it takes precedence over the rows below. Not claimed as a match until the leakage checks pass: blue pixels erased in every test input, train/test disjointness by **wall-grid hash** (path and endpoints stripped; stricter than the raw-pixel check in §1.3), and no test maze in any training batch. If they pass, report "exceeds", with the per-step result next to it. |
| **PARTIAL** | Either solve in [50.0, 54.5); or solve in [54.5, 77.3] with per-step < 93.2. Above every ablation in Table 5 (33.8–37.5) and above the paper's own 50% line, but below the band. |
| **FAIL** | Solve < 50.0: ablation-level. Our implementation differs materially. |

### 4.2 Reported alongside, not deciding

- Per-seed values.
- Exact-match solve and per-step accuracy every 2,000 steps (a curve to compare by eye with Fig. 26).
- Train exact-match (overfitting check).
- Walk-solve.
- First-move accuracy.
- Mean most-certain tick.
- Exact-match broken down by route length (≤ 25, 26–50, > 50 truncated).

### 4.3 Diagnosis plan if FAIL or PARTIAL

Run the cheapest discriminating checks first. Each full ablation costs 2–4 CPU-days.

**Steps 0, 1 and 2 all execute or deserialize downloaded code or weights, so each needs the user's go.** Released checkpoints are loaded only via safetensors or `torch.load(weights_only=True)`, never by unpickling arbitrary objects.

0. **Forward parity against the released weights.**
   - The repository's Drive checkpoint folder (README "checkpoints") holds the maze checkpoint(s); which configuration they are must be read from their `args`.
   - Load one into our faithful forward, with `Pairing::FirstLast` and ResNet-34-L2 if it is the 39×39 model.
   - Compare per-tick logits on 16 test mazes. Pass: max |Δlogit| < 1e-3, and argmax routes identical at every tick.
   - This checks the architecture with no training. On failure, bisect by module: backbone, KV, query, synapse, NLM, sync, output.
1. **Lockstep training check.**
   - Same initial weights (exported from a PyTorch-initialised model), same batch order, no augmentation.
   - Compare the loss after 1, 10 and 100 steps against the reference implementation's PyTorch step.
   - Divergence beyond fp32/TF32 noise localises a gradient or optimiser difference; bisect by module.
2. **Reference arm on our hardware.**
   - Sakana's `train.py` with the G.3 configuration (§1.3, `--n_synch_out 1024 --n_synch_action 1024 --heads 4`), on CPU, seeds 0 and 1, on the same PNGs.
   - If it also fails the bars, the paper's number does not reproduce under this reading of the protocol. Then the inferred settings (§2.6) are the suspects, not our code.
3. **One difference at a time.**
   - Only if 0–2 pass and ours still fails: revert to the reference value, one run each (seed 0), the remaining residual differences, in this order:
     1. A27 (TF32 off in the reference arm);
     2. D9/D10 (augmentation distribution, sampling);
     3. BN momentum and eps;
     4. O3/O4 schedule endpoints.
   - A difference is "causal" if reverting it moves exact-solve by more than 11.4 points (the band).

### 4.4 Walk-solve vs exact match

On these perfect mazes the target is the unique path, so a walk-solve success that stops at the goal and then emits waits is an exact match. They differ in two cases:
- after reaching the goal, the route keeps moving: exact fails, walk succeeds;
- truncated routes over 50: walk can never succeed, exact can.

Both are reported. Only exact decides.

### 4.5 If MATCH: attribute the earlier 45%

Descriptive, one seed each, not part of the verdict. Starting from the faithful configuration, set one group back to our pre-repro value per run:
1. q-LN on (A4);
2. α/β sync and no z⁰ (A20, A21);
3. our conv backbone (A1, A2);
4. our KV path (A3);
5. our recipe: lr 1e-3, clip 1, warmup 500, batch 16 (O2–O6);
6. depth-1 synapse (A8);
7. d 256, M 8, H 4, 256/128 pairs, T 20 (size).

Report the Δ exact-solve of each. This answers "where exactly our implementation differs" in effect, not just in form.

### 4.6 Prediction (before anything is built)

- P(MATCH) ≈ 0.40;
- P(PARTIAL) ≈ 0.25;
- P(FAIL) ≈ 0.35.

The main risks:
- BatchNorm and max-pool are new ops on our tape;
- the inferred warmup and head count;
- 100k steps from scratch is a single long run per seed, with no intermediate gate on our side.

---

## Status

**Pre-registered only.** Nothing in §3 is implemented or run.

## RESULT

(empty until R1 completes)
