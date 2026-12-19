# Live pregrasp recovery

Both exercises use fresh inbound M5F clear fixtures and the ROS 2 simulation. They are separate from the held-out comparison. The conveyor keeps driving toward the Panda at 2 mm/s. The wrist and overhead timing monitors, physical evaluator, planning scene and gate continue receiving their normal data.

The test harness substitutes a pickup subscriber subclass in one episode process. It withholds valid updates after 0.5 s of moving pregrasp. It never changes capture timestamps, estimated poses or commands. The controller checks the current Servo epoch, open fingers and an unattached tray. Its normal recovery policy brakes at 90 ms and requires a newer capture under 60 ms old. The wall and simulation pause limits are both 160 ms. The route freshness check at 150 ms still applies during the pause.

| Exercise | Measured result |
|---|---|
| [Short interruption](resumed.json) | One update withheld. At 96 ms capture age the controller issued zero twist. It resumed on a 36 ms old observation after 20 ms of simulation and 19.46 ms wall time. The tray travelled 194.8 mm before closure. Bin A placement, reset and HOLD passed. |
| [Sustained interruption](safe-stop.json) | Three updates withheld. The controller issued three zero twists. The stale route stopped the episode before grasp. The evaluator confirmed HOLD, pause, no finger contact and zero overlaps. The episode retains FAIL and has no placement or reset credit. |

## Run both tests

Use the original validated installation and the regenerated M4 and M5F evidence described in [control comparison](../CONTROL_COMPARISON.md). Use a new directory per exercise. Leave the system connected to power with the lid open, no other simulation in the domain and no competing GPU workload. Run the tests sequentially. The paths below refer to the validated workstation.

```bash
source results/audit/run-env.sh
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
run="results/recovery-$(date +%s)"
gnome-session-inhibit --inhibit=idle --reason="ROS recovery" powerprofilesctl launch --profile performance --reason "ROS recovery" -- bash tools/release/scheduled.sh tools/ros_trials/trial.py "$run/brief"
cat "$run/brief/verified.json"
gnome-session-inhibit --inhibit=idle --reason="ROS outage" powerprofilesctl launch --profile performance --reason "ROS outage" -- bash tools/release/scheduled.sh tools/ros_trials/stop_trial.py "$run/outage"
cat "$run/outage/verified.json"
```

Local originals are under results/brake01 and results/outage01. Each directory includes input hashes, episode logs, control and physical evidence, teardown and a compact result. These two examples demonstrate recovery and refusal to continue under the tested subscriber fault. They do not measure recovery frequency, a complete camera outage or physical hardware reliability.
