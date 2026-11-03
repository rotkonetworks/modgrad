#!/bin/bash
# JG-0 seed 2 on bkk07 pct 977 (Debian 12; launch with setsid via pct exec). Same arms, steps and
# order as benchmarks/jg0/run.sh; checkpoints make it resumable; the host watchdog pauses at 90°C.
cd /root/modgrad-runs/jg0
for arm in bag sup ntp ntp2 bv gv; do
  n=ctm_${arm}_s2
  [ -f $n.done ] && continue
  MODGRAD_BACKEND=cpu nice -n 10 ./jg0_views --core ctm --arm $arm --seed 2 --steps 15000 --threads 8 \
    --out $n.jsonl --ckpt $n.ckpt 2>> $n.err && touch $n.done
  echo "$(date +%H:%M) $n exit $?" >> status.txt
done
