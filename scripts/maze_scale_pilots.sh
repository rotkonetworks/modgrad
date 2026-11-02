#!/bin/sh
# Pilots (not pre-registered) for maze_scale: single seed (0), warm start
# from the v1 SUP-100 checkpoint, 60k further steps. Waits for e6d_qk_only.
REPO=/steam/rotko/modgrad-maze
BIN=$REPO/target/release/examples/maze_scale
OUT=$REPO/runs/maze_scale_pilots
mkdir -p $OUT
while pgrep -x e6d_qk_only > /dev/null; do sleep 30; done
sh $REPO/scripts/maze_spatial_s2.sh
export RAYON_NUM_THREADS=4 PILOT=1 STEPS=60000 LR=5e-4 WARMUP=1000 INIT_FROM=$REPO/runs/maze_label_fraction/SUP-100_s{seed}.ckpt.json
echo "$(date '+%F %T') start" >> $OUT/driver.log
CFG=pA_longer_11 TRAIN_KS=5 TICKS_MAX=20 EVAL_TICKS=20,30,40 $BIN run --seed 0 --out $OUT >> $OUT/stderr.log 2>&1
echo "$(date '+%F %T') pA done" >> $OUT/driver.log
CFG=pB_multisize_randK TRAIN_KS=5,6,7,8 TICKS_MIN=15 TICKS_MAX=45 PRIMARY_TICKS=45 EVAL_TICKS=20,30,45,60 $BIN run --seed 0 --out $OUT >> $OUT/stderr.log 2>&1
echo "$(date '+%F %T') pB done" >> $OUT/driver.log
