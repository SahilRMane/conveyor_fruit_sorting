#!/usr/bin/env bash
# Keep ROS launch children off the cores used by the policy and evidence writers.
set -euo pipefail
export SORTING_ROS_EXEC="$(command -v ros2)"
: "${SORTING_ROS_EXEC:?source ROS first}"
export SORTING_SIM_CPUS="${SORTING_SIM_CPUS:-2,4,6,8,10,12,14}"
policy="${SORTING_POLICY_CPUS:-16,18,20,22,24,26,28,30}"
taskset -c "$SORTING_SIM_CPUS" true
wrapper="$(mktemp -d)"
trap 'unlink "$wrapper/ros2"; rmdir "$wrapper"' EXIT
cat > "$wrapper/ros2" <<'SCRIPT'
#!/bin/sh
exec taskset -c "$SORTING_SIM_CPUS" "$SORTING_ROS_EXEC" "$@"
SCRIPT
chmod +x "$wrapper/ros2"
echo "ROS CPU set $SORTING_SIM_CPUS, policy CPU set $policy" >&2
PATH="$wrapper:$PATH" taskset -c "$policy" python "$@"
