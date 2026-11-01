#!/bin/sh
# PILOTS after B3 (not pre-registered): s0, 41x41, T=164, K in [82,164], 150 steps.
REPO=/steam/rotko/modgrad-maze
until [ -f $REPO/runs/maze_spatial_b3/report.md ]; do sleep 30; done
BIN=$REPO/target-pilot/release/examples/maze_spatial
OUT=$REPO/runs/maze_spatial_b3_pilot; mkdir -p $OUT
export RAYON_NUM_THREADS=4 SHARD_MAZES=1
SI_LR=1e-5 SI_WARMUP=50 $BIN selfimprove --ckpt $REPO/runs/maze_spatial_s2/S2_spatial_11_s0.ckpt.json --k 20 --ticks 164 --train-lo 82 --train-hi 164 --last 150 --tag PILOT_b3_lr1e-5 --out $OUT >> $OUT/stderr41.log 2>&1
SI_REPLAY=0.5 $BIN selfimprove --ckpt $REPO/runs/maze_spatial_s2/S2_spatial_11_s0.ckpt.json --k 20 --ticks 164 --train-lo 82 --train-hi 164 --last 150 --tag PILOT_b3_replay50 --out $OUT >> $OUT/stderr41.log 2>&1
