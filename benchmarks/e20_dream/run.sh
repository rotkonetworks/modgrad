#!/bin/bash
# E20 registered nights, sequential on the local GPU: E19-R (gate) first.
cd /steam/rotko/modgrad
for arm in e19r uni staged; do
  E18_TRAIN_READ=1 E20_ARM=$arm NIGHT0_SEEDS=3 ./target/release/e18_dream \
    > benchmarks/e20_dream/$arm.txt 2> benchmarks/e20_dream/$arm.err
  echo "$arm exit $?" >> benchmarks/e20_dream/status.txt
done
