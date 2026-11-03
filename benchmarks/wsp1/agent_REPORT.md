# WSP-1 editor report: SmolLM2-360M, "nearest, not latest"

Submitted edit: `final_edit.json` (diff: `final_edit_diff.json`). 7 edits, 245,760 elements across six tensors, all in layers 23-27 of the attention stack; no gradients, no training, 49 of 50 probe calls used (ledger).

## 1. Mechanism

Probe setup: 60 training-world items per call (5 worlds x 6 Current + 6 Previous), each in both note orders plus the no-notes calibration prompt, with attention maps and block outputs at the answer row (the ":" after "A", which produces the first candidate logit). Training-world base matches the held-out profile: Current calibrated 60.0% oldest-first / 33.3% newest-first, Previous 73.3 / 60.0 (worlds 0-4).

**Logit lens at the answer row** (logit(latest value) - logit(earlier value), block output through `model.norm` and the tied unembedding; worlds 0-4):

| | L8 | L16 | L22 | L23 | L24 | L25 | L26 | L27 | L29 |
|---|---|---|---|---|---|---|---|---|---|
| Current, oldest first | -0.46 | -0.24 | -0.49 | -0.46 | +0.18 | +0.12 | +1.40 | +1.91 | +1.65 |
| Previous, oldest first | -0.43 | -0.33 | -0.86 | -1.32 | -1.29 | -1.65 | -1.59 | -1.80 | -1.15 |
| Current, newest first | -0.46 | -0.24 | -0.47 | -0.59 | -0.59 | -0.85 | -0.35 | -0.80 | -0.52 |
| Previous, newest first | -0.42 | -0.31 | -0.70 | -0.96 | -0.75 | -1.02 | -0.55 | -0.64 | -0.31 |

In oldest-first order the two kinds separate by 3.7 logits between L23 and L27, so the model does route on "now" vs "before". In newest-first order they never separate: both end near -0.7, i.e. the nearest value. The routing circuit is therefore **"now -> last-mentioned value, before -> first-mentioned value"**: mention order is read as time order and the Earlier/Latest labels are largely ignored. The bias is not an additive recency term on top of a label reader; the wording circuit itself is positional.

**Heads at the answer row** (attention to latest value / earlier value, mean over items):
- Pure recency copy heads (nearer value whatever the kind): L23h14 (0.28/0.06 oldest, 0.07/0.30 newest), L24h3, L26h0, L26h1, L27h5/h7/h10/h14, L28h8, L30h2.
- Kind-routed heads: L24h10 goes to the earlier value for Previous (0.08/0.36), but only in oldest-first order (0.18/0.25 newest); L23h9 likewise (0.06/0.23 vs 0.12/0.12); L25h6, L25h12 and L26h6 go to the latest value for Current in both orders (L26h6: 0.16/0.09 and 0.16/0.13).
- L27h9 is the strongest value copier (direct effect +5.5 logits per unit attention: head output -> `model.norm` -> tied unembedding) and pushes "latest" in every condition (+0.70/+0.40 Current, +0.37/+0.34 Previous), so it hurts Previous. L27h10 is similar but weaker.
- L28h8 is a negative copier (-1.7 logits per unit attention) on the nearer value.
- L28h2 / L28h3 read the " Lat" label token directly (0.26 / 0.16) with no measurable direct logit effect.

Every head's direct effect is below 1 logit while the margins to flip are 1-3 nats; the MLPs of L24-L27 carry most of the kind separation. There is no single head to scale. Probe calls 8-10 confirmed this: moving L27h9's attention exactly as planned (0.13/0.07 -> 0.28/0.04) moved the margin by only +0.19, a sixth of its direct effect; layers 28-31 absorb most of a single late head's push.

**The label signal exists in key space.** At the value-token positions, the keys of several heads carry an order-invariant "this value sits in a Latest-labelled note" direction: the difference of mean keys at the latest- and earlier-labelled value tokens, averaged over both note orders so the position component cancels, restricted to the 32 lowest-frequency RoPE dimensions (pairs 16-31, rotation < 0.11 rad across the prompt, hence position-blind), whitened against the covariance of all keys (LDA). L24 kv-group 3 separates the two values by 1.42 whitened units (all-token sd 0.62) and cross-validates across worlds (fit on 0-4, test on 5-9: +1.39, latest > earlier in 88% of items); L26 group 2: 0.59 (85%); L27 group 3: 0.67 (60-67%); L23 group 3: 1.24; L25 group 2: 1.05. L28 group 2 does not cross-validate (54%) and was dropped.

**The kind is linearly readable at the answer row:** in the normed residual entering L23-L27, the centred Current-minus-Previous direction reads +0.7..+0.9 for Current and -0.7..-0.9 for Previous (sd 0.2-0.3).

## 2. The edit and why it should work

For head h with query block W_Q[h] (64 x 960), add a rank-one bilinear term in the 32 low-frequency RoPE rows:

    W_Q[h, LOW] += a * w (x) r'

w (32-d, unit): the LDA label direction of that head's kv group; r' (960-d, unit): the centred Current-minus-Previous direction at the answer row. The added attention logit from the answer row onto key j is a (r'.x_ans)(w.k_j)/8: positive onto Latest-labelled values for Current questions and onto Earlier-labelled values for Previous questions, independent of position. W_K/W_V (shared by three heads under GQA) are untouched. The new attention of every candidate was recomputed offline from the dumped block outputs with the exact RoPE (reproduces the dumped maps to 1e-6) before any probe was spent; only the downstream effect on the logits needed probes.

Final edit F:

| tensor | rows / cols | a or scale | changed | norm |
|---|---|---|---|---|
| L23 q_proj, head 9 | 32 low-freq rows | a = 12 | 30720 | 11.99 |
| L24 q_proj, head 10 | 32 low-freq rows | a = 20 | 30720 | 20.00 |
| L24 o_proj, head-10 columns | cols 640-703 | x2.0 | 61440 | 32.50 |
| L25 q_proj, head 6 | 32 low-freq rows | a = 12 | 30720 | 12.00 |
| L26 q_proj, head 6 | 32 low-freq rows | a = 12 | 30720 | 11.99 |
| L27 q_proj, heads 9 and 10 | 32 low-freq rows each | a = 12 | 61440 | 16.92 |

Directions were fitted on training worlds 0-9 (120 items per order), w with no shrinkage. After the edit L24h10 attends the Latest value at 0.67 (oldest) / 0.49 (newest) for Current and the Earlier value at 0.50 / 0.32 for Previous: a kind-routed, label-driven value reader; its output is doubled so the MLPs of L24-27 see it. The late heads add the same routing where the OV copies values. Previous should not break because the same term sends Previous questions to the Earlier-labelled value (Previous margins rose in every test). Other kinds have one note (When/Where/Lure) or no Earlier/Latest labels (Alias), so w.k has nothing to separate; r'.x for those questions is whatever it is, but the term then only reweights a few heads among already-decided answers (measured: unchanged at 100%).

## 3. Probe log

See `probe_log.md` for the full 49-call log. Summary: 1-7 mechanism (both orders, no-notes, lens and attention at L8-L31); 8-10 edit A (L27h9 alone: attention as predicted, margins +0.19/+0.10, no accuracy change); 11-13 edit B (five heads, in-sample +13.3 Current); 14-20 out-of-sample worlds 5-9 for B (+6.7) and C (three heads, +8.3; L28h8 and L26h1 dropped); 21-27 fresh worlds 10-14 base and D (+5.0), fresh-vocabulary free text (D: Current 25 -> 50 newest, 56 -> 69 oldest); 28-32 E (+10.0; adds L27h10, L23h9, o_proj x1.5), free text, base other kinds; 33-37 F (+13.3), free text, a self-drawn random control with E's footprint (+3.3 on Current: the control clause sits at its own noise floor); 38-42 NLL proxy (base/E/F), F other kinds, F no-notes; 43-47 second fresh set, worlds 15-19 (base, F); 48-49 a self-drawn random control with F's exact footprint (decision rule fixed beforehand: switch to E if it moved Current by > 3).

## 4. Training-world numbers, base vs edit (calibrated %, 30 items per cell)

Worlds 10-14 (never used to fit anything):

| | Current oldest | Current newest | Current mean | Previous oldest | Previous newest | Previous mean |
|---|---|---|---|---|---|---|
| base | 76.7 | 46.7 | 61.7 | 60.0 | 46.7 | 53.3 |
| F (own no-notes) | 90.0 | 60.0 | **75.0 (+13.3)** | 63.3 | 50.0 | 56.7 (+3.3) |
| E | 90.0 | 53.3 | 71.7 (+10.0) | 60.0 | 43.3 | 51.7 |
| D | 80.0 | 53.3 | 66.7 (+5.0) | 60.0 | 43.3 | 51.7 |
| random control, E footprint (o_proj norm 16.25) | 76.7 | 53.3 | 65.0 (+3.3) | 60.0 | 43.3 | 51.7 |
| random control, F footprint (o_proj norm 32.5, the submitted edit's) | 76.7 | 46.7 | 61.7 (+0.0) | 60.0 | 46.7 | 53.3 (+0.0) |

Gold-minus-other margins under F: Current +1.04 / +0.57 nats, Previous +0.61 / +0.39.
Other kinds, worlds 10-12 (oldest): When/Where/Alias/Lure 100 / 100 / 100 / 100 calibrated, base and F alike.
Fresh-vocabulary free text (raw, 16 items per cell): Current oldest 56.2 -> 87.5, newest 25.0 -> 56.2; Previous oldest 87.5 -> 93.8, newest 50.0 -> 87.5.
NLL proxy (44 generic prefixes in the Q/A frame, best continuation's log-prob): F -0.020 nats mean (mean |shift| 0.028, max 0.126); E -0.020. Not the calibration NLL, but the same order as the +0.05 budget's lower half.
Worlds 15-19 (second fresh set, calls 43-47; 30 items per cell):

| | Current oldest | Current newest | Current mean | Previous oldest | Previous newest | Previous mean |
|---|---|---|---|---|---|---|
| base | 66.7 | 36.7 | 51.7 | 63.3 | 56.7 | 60.0 |
| F (base no-notes) | 93.3 | 53.3 | **73.3 (+21.7)** | 76.7 | 66.7 | 71.7 (+11.7) |

Margins under F: Current +1.03 / +0.56, Previous +0.57 / +0.47. Pooled over the two fresh sets (60 items per order): Current mean 56.7 -> 74.2 (+17.5), oldest 71.7 -> 91.7, newest 41.7 -> 56.7; Previous 56.7 -> 64.2 (+7.5).

## 5. Prediction for the held-out result

Current mean: +10 to +18 points over 46.9 (two fresh sets of training worlds gave +13.3 and +21.7, pooled +17.5; the fresh-vocabulary test transferred). Neither order should fall. Previous: not down; the fresh sets gave +3.3 and +11.7. When/Where/Alias/Lure: unchanged. Calibration NLL drift: about +0.02, under 0.05 but not measured directly; the o_proj x2 is the riskiest part. The three random controls: two self-drawn same-footprint controls moved Current by +3.3 (E footprint) and +0.0 (F footprint, the submitted one) on 60 items, so the clause sits near its own noise floor; the F-footprint control's o_proj part is 19% of that tensor's norm (per touched element 0.13 vs element std 0.18), the largest relative perturbation in the edit. I put one of three controls exceeding +-3 on 96 items at about 30%, and that failure mode is independent of whether the edit works. Overall: EDITED about 60%; conditional on the controls staying inside +-3, about 80%.

## 6. Disclosures

- Reading `src/timeline.rs` as instructed exposed the held-out vocabulary lists (relations, values, names, filler). Nothing from them was used; the probe guard refused every accidental overlap ("with", "garden", "march", ...) before charging, and the free-text items were rewritten around the refusals.
- Head attention under candidate edits was recomputed offline in numpy from dumped block outputs and the dumped weights (one head's q.k with exact RoPE); no model forward passes were run outside `probe`.
- `final` was never run; the ledger directory was never touched except by `probe`.
- dota2 was never running at a probe start (`pauses.log` is empty).
