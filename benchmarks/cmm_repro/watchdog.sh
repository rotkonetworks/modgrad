#!/bin/bash
# Pause cmm_repro jobs in build-node-07 (pct 977) if bkk07 runs hot or loaded;
# resume once it cools. Matches by exact comm (-x), never -f. Exits when none left.
HOT=90 COOL=82 LOAD_HI=120 LOAD_OK=90 PAUSED=0
while true; do
  out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 bkk07 '
    t=$(sensors 2>/dev/null | awk "/Tctl/ {gsub(/[+°C]/,\"\",\$2); print int(\$2); exit}")
    l=$(cut -d" " -f1 /proc/loadavg)
    n=$(pct exec 977 -- pgrep -c -x cmm_repro || true)
    echo "$t $l $n"' 2>/dev/null)
  read -r tctl load n <<< "$out"
  now=$(date +%H:%M)
  if [ -z "$tctl" ]; then echo "$now ssh/sensor read failed"; sleep 60; continue; fi
  l=${load%.*}
  if [ "${n:-0}" = 0 ]; then echo "$now no cmm_repro job left; watchdog exits"; exit 0; fi
  if [ $PAUSED = 0 ] && { [ "$tctl" -ge $HOT ] || [ "$l" -ge $LOAD_HI ]; }; then
    timeout 60 ssh -o BatchMode=yes bkk07 'pct exec 977 -- pkill -STOP -x cmm_repro'; PAUSED=1
    echo "$now PAUSE tctl=$tctl load=$load"
  elif [ $PAUSED = 1 ] && [ "$tctl" -le $COOL ] && [ "$l" -le $LOAD_OK ]; then
    timeout 60 ssh -o BatchMode=yes bkk07 'pct exec 977 -- pkill -CONT -x cmm_repro'; PAUSED=0
    echo "$now RESUME tctl=$tctl load=$load"
  else
    echo "$now ok tctl=$tctl load=$load jobs=$n paused=$PAUSED"
  fi
  sleep 20
done
