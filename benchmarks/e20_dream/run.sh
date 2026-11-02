#!/bin/bash
# E20 registered nights, sequential on the local GPU: E19-R (gate) first.
# A night that finished (its .txt has the verdict line) is skipped, so a restart after the
# game guard resumes with the next unfinished night (an interrupted night restarts from zero).
cd /steam/rotko/modgrad
for arm in e19r uni staged; do
  grep -q "^→" benchmarks/e20_dream/$arm.txt 2>/dev/null && continue
  pgrep -x dota2 >/dev/null && { echo "$(date +%H:%M) game running: not starting $arm" >> benchmarks/e20_dream/status.txt; exit 0; }
  E18_TRAIN_READ=1 E20_ARM=$arm NIGHT0_SEEDS=3 ./target/release/e18_dream \
    > benchmarks/e20_dream/$arm.txt 2> benchmarks/e20_dream/$arm.err
  echo "$(date +%H:%M) $arm exit $?" >> benchmarks/e20_dream/status.txt
done
touch benchmarks/e20_dream/DONE
