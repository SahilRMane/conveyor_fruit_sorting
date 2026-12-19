#!/usr/bin/env bash
# Source the validated base workspace before building this isolated overlay.
set -eo pipefail
export CMAKE_BUILD_PARALLEL_LEVEL=2
colcon --log-base log/produce build --base-paths src --build-base build/produce \
  --install-base install/produce --executor sequential \
  --packages-select sorting_control sorting_perception sorting_simulation \
  --cmake-args -DBUILD_TESTING=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_CXX_FLAGS="-O1 -g0" -DCMAKE_C_FLAGS="-O1 -g0"
