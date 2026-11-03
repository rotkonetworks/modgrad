#!/bin/bash
# FC-1 on bkk07 pct 977 (after the CMM gate): 4 arms x 3 seeds as 12 parallel processes, 4 threads
# each. Resumable: each rerun continues from the last finished night. Launch with setsid via
# pct exec; benchmarks/bkk07_watchdog.sh (JOBS=fc1_sessions) pauses at 90°C.
cd /root/modgrad-runs/fc1
for arm in study correct keep massed; do for s in 0 1 2; do
  RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 10 ./fc1_sessions --arm $arm --seeds $s --out out --ckpt ckpt \
    > log_${arm}_s$s.txt 2>&1 &
done; done
wait
./fc1_sessions --verdict --out out > verdict.txt 2>&1
