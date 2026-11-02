#!/bin/sh
# CMM reproduction (docs/design/cmm-repro.md): 15 runs, launched together.
cd /root/modgrad-runs/cmmrepro
export RAYON_NUM_THREADS=1 MODGRAD_BACKEND=cpu
mkdir -p logs
go() { # name args...
  n=$1; shift
  timeout 60h ./cmm_repro "$@" --out logs/$n.jsonl > logs/$n.out 2> logs/$n.err &
}
for s in 0 1 2; do
  go recall_cmm_s$s     --task recall --arm cmm     --seed $s --epochs 1000 --threads 8 --eval-every 50
  go recall_ctm-ext_s$s --task recall --arm ctm-ext --seed $s --epochs 1000 --threads 4 --eval-every 50
  go recall_ctm_s$s     --task recall --arm ctm     --seed $s --epochs 1000 --threads 1 --eval-every 50
  go sort-lg_cmm_s$s     --task sort-lg --arm cmm     --seed $s --budget 60000 --batch 64 --lr 1e-3 --wd 1e-4 --episodes-per-epoch 832 --epochs 3000 --threads 4 --eval-every 500 --eval-n 832 --final-n 832
  go sort-lg_ctm-ext_s$s --task sort-lg --arm ctm-ext --seed $s --budget 60000 --batch 64 --lr 1e-3 --wd 1e-4 --episodes-per-epoch 832 --epochs 3000 --threads 1 --eval-every 500 --eval-n 832 --final-n 832
  go sort-lg_ctm_s$s     --task sort-lg --arm ctm     --seed $s --budget 60000 --batch 64 --lr 1e-3 --wd 1e-4 --episodes-per-epoch 832 --epochs 3000 --threads 1 --eval-every 500 --eval-n 832 --final-n 832
done
wait
