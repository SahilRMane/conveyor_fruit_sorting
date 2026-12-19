#!/usr/bin/env bash
# Run from the repository root in the matching sourced ROS environment.
set -euo pipefail
root="${1:?selector directory required}"
batch="${2:?M4 batch directory required}"
baseline="${3:?M5F directory required}"
out="${4:?fresh plan directory required}"
python tools/release/quiet.py
inputs=(--suite-dir "$root/suite" --m4-batch-dir "$batch" --left-report "$root/left/summary.json"
        --right-report "$root/right/summary.json" --m5f-dir "$baseline" --profile held-out --headless --plan-dir "$out")
for step in prepare run; do
    bash tools/release/scheduled.sh tools/control_comparison/benchmark.py "$step" "${inputs[@]}"
done
