# B2 — STOPPED EARLY, no verdict

Pre-registration: commit 45be2d3 (runs/maze_spatial_b2/PREREG_B2.txt).
Stopped on 2026-10-11, at the coordinator's instruction, during start s0 at 25×25. No other start or size was run.

Partial curve, start S2 s0, 25×25 any distance, T = 40 (held-out 300 mazes):

| step | walk-solve % | mask-exact % | self-labels |
|---|---|---|---|
| 0 | 65.7 | 9.0 | 0 |
| 50 | 54.7 | 7.7 | 377 |
| 100 | 7.0 | 0.0 | 712 |
| 150 | 1.7 | 0.0 | 1072 |
| 250 | 5.7 | 0.0 | 1772 |
| 500 | 7.0 | 0.0 | 1888 |

The labels are correct. 377 of the first 400 decoded pool mazes verified. On a perfect maze, any verified route is the unique path, and
`tests::b2_labels_are_exact_path_masks` (commit acba5b2) checks that each label equals the BFS path mask under all 8 symmetries.

Diagnosis (a design flaw in B2): fine-tuning used a tick budget of T = 40. In 40 ticks, information moves at most about 40 pixels, but many 25×25 paths are longer than that. Training the model to output the full path mask within 40 ticks teaches it to hallucinate path pixels, and the solve rate collapses. The S2 models reach their 25×25 accuracy only at 100–160 ticks.

Verdict: none. A follow-up pilot and B3 use a training tick budget that scales with the board.
