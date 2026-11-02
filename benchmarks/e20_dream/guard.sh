#!/bin/bash
# Stop E20 (run.sh and e18_dream, by PID) as soon as dota2 starts: the user's machine comes first.
while sleep 15; do
  if pgrep -x dota2 >/dev/null; then
    for p in $(pgrep -f "benchmarks/e20_dream/run.sh"); do kill $p; done
    for p in $(pgrep -x e18_dream); do kill $p; done
    echo "$(date +%H:%M) dota2 started: E20 stopped" >> benchmarks/e20_dream/status.txt
    exit 0
  fi
  pgrep -f "benchmarks/e20_dream/run.sh" >/dev/null || exit 0
done
