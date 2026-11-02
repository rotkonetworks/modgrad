#!/bin/sh
# SM real run: 4 arms x 3 seeds, 4000 steps, train k=1,2; 4 jobs x 1 thread.
B=/steam/rotko/modgrad/target/release/spatial_mem
for s in 0 1 2; do for a in flat learned random oracle; do echo "$a $s"; done; done | \
  xargs -P 4 -L 1 sh -c 'MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=1 nice -n 10 timeout 3h '"$B"' --arm $0 --seed $1 --steps 4000 --k-train 1,2 --out sm.jsonl > run_$0_$1.out 2> run_$0_$1.log'
