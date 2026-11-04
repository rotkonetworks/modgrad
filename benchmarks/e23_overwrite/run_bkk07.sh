#!/bin/bash
# E23 on bkk07 pct 977 (docs/design/e23-overwrite.md): 2 variants x 3 seeds as 6 parallel processes,
# 4 threads each; resumable (checkpoint per night). The host watchdog (JOBS=e23_overwrite) pauses at 90°C.
cd /root/modgrad-runs/e23
for v in freeze partition; do for s in 0 1 2; do
  RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 10 ./e23_overwrite --variant $v --seeds $s --out out > log_${v}_s$s.txt 2>&1 &
done; done
wait
touch DONE
