#!/bin/sh
# T-sink baseline arm when the flag-off check passes: the T-growth2 checkpoints, re-inspected by the T-sink
# binary (same inspect command as run.sh), into base/seedS (bc.log/bc.json copied for eval_match).
# usage: reinspect_base.sh EPISODES_BIN SEED
set -e
BIN=$1; S=$2
H=$(dirname "$0"); SRC=$H/../t_growth2/seed$S; D=$H/base/seed$S
mkdir -p "$D"
cp "$SRC/bc.log" "$SRC/bc.json" "$D/"
export MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
CK=$(ls "$SRC"/ckpt/step_*.ckpt | sort | paste -sd, -)
timeout 1200 nice -n 10 "$BIN" inspect --ckpt "$CK" --eval-games 200 --top-k 64 --tick last \
  --out "$D/neurons.jsonl" --positions "$D/positions.jsonl" > "$D/inspect_summary.txt" 2> "$D/inspect.log"
