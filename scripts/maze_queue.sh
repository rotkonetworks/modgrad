#!/bin/sh
# Sequential queue of my maze jobs (one heavy job at a time, 4 threads).
# Waits for e6d_qk_only. Order: spatial-readout pilot S1, pre-registered B
# from v1 checkpoints, route-CTM pilots pA/pB.
REPO=/steam/rotko/modgrad-maze
while pgrep -x e6d_qk_only > /dev/null; do sleep 30; done
export RAYON_NUM_THREADS=4
P=$REPO/runs/maze_spatial_pilots; mkdir -p $P
echo "$(date '+%F %T') S1 start" >> $P/driver.log
PILOT=1 CFG=pS1_spatial_11 TICKS_MIN=20 TICKS_MAX=40 EVAL_TICKS=40,80 STEPS=4000 LOG_EVERY=500 \
  $REPO/target/release/examples/maze_spatial run --seed 0 --out $P >> $P/stderr.log 2>&1
echo "$(date '+%F %T') S1 done" >> $P/driver.log
sh $REPO/scripts/maze_selfimprove_v1.sh
sh $REPO/scripts/maze_scale_pilots.sh
