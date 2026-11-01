#!/bin/sh
# Pre-registered B3 (see PREREG_B3 in examples/maze_spatial.rs).
REPO=/steam/rotko/modgrad-maze
OUT=$REPO/runs/maze_spatial_b3; mkdir -p $OUT
export RAYON_NUM_THREADS=4 SHARD_MAZES=1
for s in 0 1 2; do
  [ -f $OUT/B3_S2_spatial_11_s${s}_41.json ] || $REPO/target/release/examples/maze_spatial selfimprove --ckpt $REPO/runs/maze_spatial_s2/S2_spatial_11_s$s.ckpt.json --k 20 --ticks 164 --train-lo 82 --train-hi 164 --last 250 --tag B3 --out $OUT >> $OUT/stderr.log 2>&1
done
$REPO/target/release/examples/maze_spatial b2-report $OUT > $OUT/report.md
