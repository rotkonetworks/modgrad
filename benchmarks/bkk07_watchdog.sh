#!/bin/bash
# Pause our jobs in build-node-07 (pct 977) when bkk07 runs hot or loaded; resume when it cools.
# Covers every process name in JOBS (exact names, SIGSTOP/SIGCONT). Exits when none is left.
JOBS="${JOBS:-cmm_repro jg0_views}"
HOT=90 COOL=82 LOAD_HI=120 LOAD_OK=90 PAUSED=0
sig() { for j in $JOBS; do timeout 60 ssh -o BatchMode=yes bkk07 "pct exec 977 -- pkill -$1 -x $j"; done; }
while true; do
  now=$(date +%H:%M)
  out=$(timeout 60 ssh -o BatchMode=yes bkk07 "sensors | awk '/Tctl/{gsub(/[+°C]/,\"\",\$2); print int(\$2)}'; cut -d' ' -f1 /proc/loadavg; n=0; for j in $JOBS; do c=\$(pct exec 977 -- pgrep -c -x \$j || true); n=\$((n + \${c:-0})); done; echo \$n" | tr '\n' ' ')
  read -r tctl load n <<< "$out"
  if [ -z "$tctl" ]; then echo "$now ssh/sensor read failed"; sleep 60; continue; fi
  l=${load%.*}
  if [ "${n:-0}" = 0 ]; then echo "$now no job left; watchdog exits"; exit 0; fi
  if [ $PAUSED = 0 ] && { [ "$tctl" -ge $HOT ] || [ "$l" -ge $LOAD_HI ]; }; then
    sig STOP; PAUSED=1; echo "$now PAUSE tctl=$tctl load=$load"
  elif [ $PAUSED = 1 ] && [ "$tctl" -le $COOL ] && [ "$l" -le $LOAD_OK ]; then
    sig CONT; PAUSED=0; echo "$now RESUME tctl=$tctl load=$load"
  else
    echo "$now ok tctl=$tctl load=$load jobs=$n paused=$PAUSED"
  fi
  sleep 60
done
