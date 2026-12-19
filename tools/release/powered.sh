#!/usr/bin/env bash
# GNOME laptop wrapper. Release the idle inhibitor and performance request on exit.
set -euo pipefail
mains="${SORTING_MAINS:-/sys/class/power_supply/ADP0/online}"
if [[ ! -r "$mains" ]]; then
    echo "Set SORTING_MAINS to the system mains online file" >&2
    exit 1
fi
if [[ $(cat "$mains") != 1 ]]; then
    echo "Waiting for AC power before starting a full replication" >&2
    for attempt in {1..120}; do
        sleep 5
        [[ $(cat "$mains") == 1 ]] && break
    done
    [[ $(cat "$mains") == 1 ]] || exit 1
fi
exec gnome-session-inhibit --inhibit=idle --reason="Running the matched ROS comparison" \
    powerprofilesctl launch --profile performance --reason "ROS timing validation" -- \
    bash tools/release/replicate.sh "$@"
