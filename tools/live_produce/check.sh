#!/usr/bin/env bash
set -euo pipefail
out="${1:?supply a fresh output directory}"
mkdir "$out"
python tools/live_produce/run.py "$out/train" --train
for fruit in apple banana orange; do
    for condition in ripe raw rotten; do
        python tools/live_produce/run.py "$out/${fruit}_$condition" \
          --templates "$out/train/templates.npz" --fruit "$fruit" --condition "$condition" --seed 129
    done
done
