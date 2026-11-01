#!/bin/sh
# Gate measurement 2: gradient checkpointing on the CTM tape (spatial CTM).
# Runs after B4. Per config: (a) peak RSS + time of one maze, 1 thread;
# (b) batch-16 step, 4 threads, 1 maze per shard.
REPO=/steam/rotko/modgrad-maze
BIN=$REPO/target-pilot/release/examples/maze_spatial
OUT=$REPO/runs/ckpt_bench; mkdir -p $OUT
until [ -f $REPO/runs/maze_spatial_b4/report.md ]; do sleep 30; done
cd /tmp
for cfg in "20 164" "12 100"; do
  set -- $cfg; K=$1; T=$2
  for ck in 0 4 8 16 8b; do
    bf=0; c=$ck; [ "$ck" = "8b" ] && { bf=1; c=8; }
    env BATCH=1 RAYON_NUM_THREADS=1 TRAIN_KS=$K N_TRAIN=20 N_TEST=5 TICKS_MAX=$T CKPT_K=$c CKPT_BF16=$bf SKIP_INFER=1 REPS=1 $BIN steptime > $OUT/one_${K}_${ck}.txt 2>&1 &
    pid=$!; peak=0
    while kill -0 $pid 2>/dev/null; do r=$(ps -o rss= -p $pid 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r; sleep 0.2; done
    echo "peak_rss_kb $peak" >> $OUT/one_${K}_${ck}.txt
    env BATCH=16 SHARD_MAZES=1 RAYON_NUM_THREADS=4 TRAIN_KS=$K N_TRAIN=20 N_TEST=5 TICKS_MAX=$T CKPT_K=$c CKPT_BF16=$bf SKIP_INFER=1 REPS=2 $BIN steptime > $OUT/b16_${K}_${ck}.txt 2>&1 &
    pid=$!; peak=0
    while kill -0 $pid 2>/dev/null; do r=$(ps -o rss= -p $pid 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r; sleep 0.2; done
    echo "peak_rss_kb $peak" >> $OUT/b16_${K}_${ck}.txt
  done
done
echo done > $OUT/DONE
