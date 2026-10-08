#!/bin/sh
# The training run overwrites rolling_ckpt.pkl every epoch; the best epoch is not
# necessarily the last. Snapshot each distinct epoch's checkpoint so we can export
# the BEST one (by native solve rate) after the run. ~1.4MB each.
ROLL=/steam/rotko/sheaf-admm/rolling_ckpt.pkl
ARC=/steam/rotko/sheaf-admm/ckpt_archive
mkdir -p "$ARC"
last=""
i=0
while [ $i -lt 120 ]; do
  i=$((i+1))
  ep=$(python3 -c "import pickle;print(pickle.load(open('$ROLL','rb')).get('epoch'))" 2>/dev/null || echo "")
  if [ -n "$ep" ] && [ "$ep" != "$last" ]; then
    last=$ep
    cp "$ROLL" "$ARC/ckpt_ep${ep}.pkl"
  fi
  sleep 30
done
