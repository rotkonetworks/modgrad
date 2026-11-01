#!/bin/sh
# T-sink (docs/design/grown-not-designed.md §3, "T-sink: pre-registration"): the T-growth2 recipe exactly,
# plus one flag (--state-norm ln: parameter-free LayerNorm on the NLM output each tick), then inspect.
# usage: run.sh EPISODES_BIN ARM SEED      ARM = ln (flag on) | base (flag off, only if the baseline is re-run)
set -e
BIN=$1; ARM=$2; S=$3
case "$ARM" in ln) FLAG="--state-norm ln" ;; base) FLAG="" ;; *) echo "arm must be ln or base" >&2; exit 2 ;; esac
D=$(dirname "$0")/$ARM/seed$S
mkdir -p "$D/ckpt"
export MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
timeout 3300 nice -n 10 "$BIN" bc --games 6000 --eval-games 200 --steps 48000 --size s --seed "$S" --k 8 --train-k 8 \
  --play-ticks 1,8 --ckpt-dir "$D/ckpt" --ckpt-every 6000 $FLAG > "$D/bc.json" 2> "$D/bc.log"
CK=$(ls "$D"/ckpt/step_*.ckpt | sort | paste -sd, -)
timeout 1200 nice -n 10 "$BIN" inspect --ckpt "$CK" --eval-games 200 --top-k 64 --tick last \
  --out "$D/neurons.jsonl" --positions "$D/positions.jsonl" > "$D/inspect_summary.txt" 2> "$D/inspect.log"
