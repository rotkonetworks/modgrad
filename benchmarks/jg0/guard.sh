#!/bin/bash
# Stop JG-0 (by PID) as soon as dota2 starts; runs resume from their checkpoints.
while sleep 15; do
  if pgrep -x dota2 >/dev/null; then
    for p in $(pgrep -f "benchmarks/jg0/run.sh"); do kill $p; done
    for p in $(pgrep -x jg0_views); do kill $p; done
    echo "$(date +%H:%M) dota2 started: JG-0 stopped" >> benchmarks/jg0/status.txt; exit 0
  fi
  pgrep -f "benchmarks/jg0/run.sh" >/dev/null || exit 0
done
