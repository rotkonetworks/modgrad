#!/bin/sh
# Pre-registered B runs from the v1 SUP-100 checkpoints (labelled v1).
# Waits for the pilot driver and e6d_qk_only so only one heavy job runs.
REPO=/steam/rotko/modgrad-maze
BIN=$REPO/target/release/examples/maze_scale
OUT=$REPO/runs/maze_selfimprove_v1
mkdir -p $OUT
while pgrep -x maze_scale_pilo > /dev/null || pgrep -x e6d_qk_only > /dev/null; do sleep 30; done
export RAYON_NUM_THREADS=4
for k in 6 8; do for s in 0 1 2; do
  f=$OUT/selfimp_SUP-100_s${s}_k${k}.json
  [ -f $f ] || $BIN selfimprove --ckpt $REPO/runs/maze_label_fraction/SUP-100_s${s}.ckpt.json --k $k --out $OUT >> $OUT/stderr.log 2>&1
done; done
$BIN selfimp-report $OUT > $OUT/report.md
