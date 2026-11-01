#!/bin/sh
# T-growth (docs/design/grown-not-designed.md §3): bc with 8 checkpoints, then inspect top-64.
# usage: run.sh EPISODES_BIN SEED
set -e
BIN=$1; S=$2
D=$(dirname "$0")/seed$S
mkdir -p "$D/ckpt"
export MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
nice -n 10 "$BIN" bc --games 1500 --eval-games 200 --steps 4000 --size s --seed "$S" --k 8 --train-k 8 \
  --play-ticks 1,8 --ckpt-dir "$D/ckpt" --ckpt-every 500 > "$D/bc.json" 2> "$D/bc.log"
CK=$(ls "$D"/ckpt/step_*.ckpt | sort | paste -sd, -)
nice -n 10 "$BIN" inspect --ckpt "$CK" --eval-games 200 --top-k 64 --tick last \
  --out "$D/neurons.jsonl" > "$D/inspect_summary.txt" 2> "$D/inspect.log"
