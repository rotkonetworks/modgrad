#!/bin/sh
# T-growth2 (docs/design/grown-not-designed.md §3): a longer bc run with 8 checkpoints, then inspect top-64
# plus the --positions side file (exemplar id -> board).
# usage: run.sh EPISODES_BIN SEED
set -e
BIN=$1; S=$2
D=$(dirname "$0")/seed$S
mkdir -p "$D/ckpt"
export MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
timeout 3300 nice -n 10 "$BIN" bc --games 6000 --eval-games 200 --steps 48000 --size s --seed "$S" --k 8 --train-k 8 \
  --play-ticks 1,8 --ckpt-dir "$D/ckpt" --ckpt-every 6000 > "$D/bc.json" 2> "$D/bc.log"
CK=$(ls "$D"/ckpt/step_*.ckpt | sort | paste -sd, -)
timeout 1200 nice -n 10 "$BIN" inspect --ckpt "$CK" --eval-games 200 --top-k 64 --tick last \
  --out "$D/neurons.jsonl" --positions "$D/positions.jsonl" > "$D/inspect_summary.txt" 2> "$D/inspect.log"
