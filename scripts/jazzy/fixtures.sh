#!/usr/bin/env bash
set -e
mkdir -p results
scene=src/sorting_description/mujoco/static_grasp/scene_lift.xml
bin=$(ros2 pkg prefix sorting_simulation)/lib/sorting_simulation
for file in results/M1C3-plan.json results/M1C4-native-reset.json; do
  if [[ -e "$file" ]]; then echo "Archive existing $file before regenerating" >&2; exit 1; fi
done
"$bin/plan_static_lift" "$scene" results/M1C3-plan.json
"$bin/verify_reset_physics" "$scene" results/M1C4-native-reset.json
