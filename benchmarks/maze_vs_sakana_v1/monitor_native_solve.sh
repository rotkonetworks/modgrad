#!/bin/sh
# Watch the rolling JAX checkpoint; each time it advances an epoch, export it to
# the native weights format and run the Rust native solver on real held-out mazes
# (test + OOD 2x/4x). Logs the solve-rate curve so we catch the first checkpoint
# that actually solves mazes natively. Stops when the 20-epoch run's final
# checkpoint.pkl appears (or after max iters).
set -e
ROLL=/steam/rotko/sheaf-admm/rolling_ckpt.pkl
BENCH=/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1
LOG=$BENCH/native_solve_curve.log
BIN=$(ls -t /steam/rotko/modgrad/target/release/deps/native_solve-* 2>/dev/null | grep -v '\.d$' | head -1)
echo "monitor start $(date '+%H:%M:%S'); bin=$BIN" >> "$LOG"
last=""
i=0
while [ $i -lt 60 ]; do
  i=$((i+1))
  cur=$(stat -c '%Y' "$ROLL" 2>/dev/null || echo none)
  if [ "$cur" != "$last" ]; then
    last=$cur
    ep=$(python3 -c "import pickle;print(pickle.load(open('$ROLL','rb')).get('epoch'))" 2>/dev/null || echo '?')
    python3 "$BENCH/export_ckpt.py" "$ROLL" -o "$BENCH/sheaf_weights.json" >/dev/null 2>&1 || true
    echo "=== epoch $ep  $(date '+%H:%M:%S') ===" >> "$LOG"
    "$BIN" --nocapture 2>/dev/null | grep -E "test|ood" >> "$LOG" || true
  fi
  sleep 45
done
echo "monitor done $(date '+%H:%M:%S')" >> "$LOG"
