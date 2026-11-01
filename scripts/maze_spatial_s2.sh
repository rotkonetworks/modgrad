#!/bin/sh
# Pre-registered S2: spatial CTM, 3 seeds.
REPO=/steam/rotko/modgrad-maze
OUT=$REPO/runs/maze_spatial_s2; mkdir -p $OUT
export RAYON_NUM_THREADS=4
for s in 0 1 2; do
  [ -f $OUT/S2_spatial_11_s$s.json ] || CFG=S2_spatial_11 $REPO/target/release/examples/maze_spatial run --seed $s --out $OUT >> $OUT/stderr.log 2>&1
done
$REPO/target/release/examples/maze_spatial report $OUT > $OUT/report.md
