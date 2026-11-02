#!/bin/sh
# Pre-registered B4 (see PREREG_B4 in examples/maze_spatial.rs).
REPO=/steam/rotko/modgrad-maze
OUT=$REPO/runs/maze_spatial_b4; mkdir -p $OUT
export RAYON_NUM_THREADS=4 SHARD_MAZES=1 SI_REPLAY=0.5 SI_AFTER=1
for s in 0 1 2; do
  [ -f $OUT/B4_S2_spatial_11_s${s}_41.json ] || $REPO/target/release/examples/maze_spatial selfimprove --ckpt $REPO/runs/maze_spatial_s2/S2_spatial_11_s$s.ckpt.json --k 20 --ticks 164 --train-lo 82 --train-hi 164 --last 250 --tag B4 --out $OUT >> $OUT/stderr.log 2>&1
done
$REPO/target/release/examples/maze_spatial b2-report $OUT > $OUT/report.md
