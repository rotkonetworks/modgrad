#!/bin/bash
# Run a resumable benchmark runner on the user's machine: pause (kill by PID) while dota2 runs,
# resume when it exits, stop once the runner has written its DONE file.
#   benchmarks/supervise.sh <runner.sh> <process-name> <done-file>
R=$1; P=$2; D=$3
cd /steam/rotko/modgrad
while [ ! -f "$D" ]; do
  if pgrep -x dota2 >/dev/null; then
    for p in $(pgrep -f "^/bin/bash $R$"); do kill $p; done
    for p in $(pgrep -x "$P"); do kill $p; done
  elif ! pgrep -f "^/bin/bash $R$" >/dev/null; then
    ( /bin/bash "$R" >/dev/null 2>&1 & )
  fi
  sleep 15
done
