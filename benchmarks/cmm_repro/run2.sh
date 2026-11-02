#!/bin/sh
# CMM reproduction, recall restart (docs/design/cmm-repro.md RESULT):
# run 1 was lost to a bkk07 host reboot; these resume from ckpt/ if re-run.
cd /root/modgrad-runs/cmmrepro
export RAYON_NUM_THREADS=1 MODGRAD_BACKEND=cpu
mkdir -p logs ckpt
go() { n=$1; shift
  timeout 90h ./cmm_repro "$@" --ckpt ckpt/$n.bin --out logs/$n.jsonl > logs/$n.out 2> logs/$n.err &
}
for s in 0 1 2; do
  go recall_cmm_s$s     --task recall --arm cmm     --seed $s --epochs 1000 --threads 8 --eval-every 25
  go recall_ctm-ext_s$s --task recall --arm ctm-ext --seed $s --epochs 1000 --threads 8 --eval-every 25
  go recall_ctm_s$s     --task recall --arm ctm     --seed $s --epochs 1000 --threads 1 --eval-every 25
done
wait
