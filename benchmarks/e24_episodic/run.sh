#!/bin/bash
# E24 registered run, amendment 1 (docs/design/e24-episodic.md): forward passes only, CPU, minutes.
cd /steam/rotko/modgrad
RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/e21/release/e24_episodic --seeds 0,1,2 \
  > benchmarks/e24_episodic/stdout.txt 2> benchmarks/e24_episodic/stderr.txt && touch benchmarks/e24_episodic/DONE
