#!/bin/bash
# E21 registered run (docs/design/e21-good-views-night.md): GV-NIGHT, 3 seeds, 600 updates, CPU.
# No checkpoints (~75 min): supervise.sh kills it when the user plays and it restarts from zero.
cd /steam/rotko/modgrad
RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/e21/release/e21_views --seeds 0-2 --steps 600 \
  > benchmarks/e21_views/stdout.txt 2> benchmarks/e21_views/stderr.txt && touch benchmarks/e21_views/DONE
