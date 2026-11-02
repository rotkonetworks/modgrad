#!/bin/bash
# JG-0 registered runs, CTM core (docs/design/jepa-cmm.md amendments 2-3): every arm x 3 seeds,
# 15,000 writer steps, cheap arms first. Resumable: each run checkpoints; a finished run leaves .done.
# Low priority; stops itself when the user starts a game (guard below).
cd /steam/rotko/modgrad
B=./target/release/jg0_views
for seed in 0 1 2; do for arm in bag sup ntp ntp2 bv gv; do
  n=benchmarks/jg0/ctm_${arm}_s${seed}
  [ -f $n.done ] && continue
  pgrep -x dota2 >/dev/null && { echo "$(date +%H:%M) game running: stop before $n" >> benchmarks/jg0/status.txt; exit 0; }
  MODGRAD_BACKEND=cpu nice -n 19 $B --core ctm --arm $arm --seed $seed --steps 15000 --threads 12 \
    --out $n.jsonl --ckpt $n.ckpt 2>> $n.err && touch $n.done
  echo "$(date +%H:%M) $n exit $?" >> benchmarks/jg0/status.txt
done; done
ls benchmarks/jg0/ctm_*_s2.done >/dev/null 2>&1 && [ $(ls benchmarks/jg0/*.done | wc -l) -ge 18 ] && touch benchmarks/jg0/DONE
