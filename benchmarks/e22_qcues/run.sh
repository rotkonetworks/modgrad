#!/bin/bash
# E22 registered run (docs/design/e22-question-cues.md): QC-NIGHT, 3 seeds, 600 updates, CPU.
# No checkpoints (~20 min a seed): supervise.sh kills it when the user plays and it restarts from zero.
cd /steam/rotko/modgrad
RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/e21/release/e22_qcues --seeds 0-2 --steps 600 \
  > benchmarks/e22_qcues/stdout.txt 2> benchmarks/e22_qcues/stderr.txt && touch benchmarks/e22_qcues/DONE
