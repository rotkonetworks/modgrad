#!/bin/sh
# Driver for the pre-registered label-fraction experiment
# (crates/modgrad-ctm/examples/maze_label_fraction.rs). Runs arm x seed jobs
# one at a time (thermal limit: one heavy job, 4 threads), skipping any whose
# result JSON already exists, so it can be restarted after an interruption.
# Order: the gate (SUP-100 x 3) first; stop if it fails; then the primary
# comparison's arm (SELF-1), then SUP-1, SUP-10, SELF-10.
set -u
REPO=/steam/rotko/modgrad-maze
BIN=$REPO/target/release/examples/maze_label_fraction
OUT=${OUT:-$REPO/runs/maze_label_fraction}
mkdir -p "$OUT"
export RAYON_NUM_THREADS=4
run() {
  arm=$1; seed=$2
  if [ -f "$OUT/${arm}_s${seed}.json" ]; then return; fi
  rm -f "$OUT/${arm}_s${seed}.log"
  echo "$(date '+%F %T') start $arm s$seed" >> "$OUT/driver.log"
  "$BIN" run --arm "$arm" --seed "$seed" --out "$OUT" >> "$OUT/stderr.log" 2>&1
  echo "$(date '+%F %T') done  $arm s$seed (exit $?)" >> "$OUT/driver.log"
}
for s in 0 1 2; do run SUP-100 $s; done
"$BIN" report "$OUT" > "$OUT/report_gate.md"
if ! grep -q "GATE: .*PASS" "$OUT/report_gate.md"; then
  echo "$(date '+%F %T') GATE FAILED - stopping" >> "$OUT/driver.log"
  exit 0
fi
for s in 0 1 2; do run SELF-1 $s; done
for s in 0 1 2; do run SUP-1 $s; done
for s in 0 1 2; do run SUP-10 $s; done
for s in 0 1 2; do run SELF-10 $s; done
"$BIN" report "$OUT" > "$OUT/report.md"
echo "$(date '+%F %T') all done" >> "$OUT/driver.log"
