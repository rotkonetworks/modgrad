#!/bin/bash
# FC-1 on the local GPU (docs/design/fc1-sessions.md): 4 arms x 3 seeds, sequential, each resumable
# from its per-night checkpoint (supervise.sh kills it when the user plays; a rerun resumes).
cd /steam/rotko/modgrad
G=benchmarks/fc1_sessions/gpu
for arm in study correct keep massed; do for s in 0 1 2; do
  [ -f $G/$arm.s$s.done ] && continue
  target/fc1/release/fc1_sessions --arm $arm --seeds $s --out $G --ckpt $G/ckpt >> $G/log_${arm}.txt 2>&1 && touch $G/$arm.s$s.done || exit 1
done; done
target/fc1/release/fc1_sessions --verdict --out $G > $G/verdict.txt 2>&1 && touch $G/DONE
