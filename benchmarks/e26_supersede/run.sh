#!/bin/bash
# E26 registered run (docs/design/e26-supersession.md): 360M, CPU, about an hour; restarts from zero if paused.
cd /steam/rotko/modgrad
RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/e21/release/e26_supersede --episodes 60 \
  > benchmarks/e26_supersede/stdout.txt 2> benchmarks/e26_supersede/stderr.txt && touch benchmarks/e26_supersede/DONE
