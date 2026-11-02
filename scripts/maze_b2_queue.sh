#!/bin/sh
# After S2 finishes: stop the old queue before it starts pA (my processes
# only), run pre-registered B2 from the 3 S2 checkpoints, then pA/pB.
REPO=/steam/rotko/modgrad-maze
S2=$REPO/runs/maze_spatial_s2
until [ -f $S2/report.md ]; do sleep 20; done
pkill -x maze_queue.sh; pkill -x maze_scale_pilo; sleep 2; pkill -x maze_scale
export RAYON_NUM_THREADS=4
OUT=$REPO/runs/maze_spatial_b2; mkdir -p $OUT
for k in 12 16; do for s in 0 1 2; do
  side=$((2*k+1))
  [ -f $OUT/b2_S2_spatial_11_s${s}_${side}.json ] || $REPO/target/release/examples/maze_spatial selfimprove --ckpt $S2/S2_spatial_11_s$s.ckpt.json --k $k --ticks 40 --out $OUT >> $OUT/stderr.log 2>&1
done; done
$REPO/target/release/examples/maze_spatial b2-report $OUT > $OUT/report.md
sh $REPO/scripts/maze_scale_pilots.sh
