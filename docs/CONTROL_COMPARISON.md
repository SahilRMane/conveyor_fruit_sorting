# Predictive control and held-out evaluation

The commands below start at the repository root in Bash. Use a fresh results directory after source, model or environment changes. Keep absolute paths stable for the lifetime of a run.

## 1. Run the node-free checks and demonstration

These commands need Python 3.10 or later. They issue no ROS commands.

```bash
python3 -m unittest discover -s tests -p 'test_control_comparison.py' -v
python3 -m unittest discover -s tools/M4D-seeded-batch-v2
python3 tools/control_comparison/demo.py
python3 tools/control_comparison/rebuild.py --dry-run results/preview
```

The demo uses a 1D delayed velocity integrator, perfect constant-speed camera estimates and a 1 mm/s target. It runs each mode twice, dropping one frame in the second trial. The 2 s RMS error includes the initial 18 mm approach. The demo has no contact dynamics, image classifier or sorting score. The preview prints all 33 prerequisite commands, including matching viewer commands and the two pilot pointers, without creating files.

## 2. Build on the reference desktop

For a separate RoboStack environment see [the Linux build recipe](../scripts/jazzy/README.md). Choose one environment.

Follow [Setup](SETUP.md) for Ubuntu 24.04, ROS 2 Jazzy, MoveIt 2, MuJoCo, ros2_control, NVIDIA EGL and a visible desktop. The calibration plot uses Matplotlib. Use a dedicated ROS domain with no other simulator, hardware or command publisher.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
sudo apt-get install python3-matplotlib python3-numpy python3-opencv python3-yaml
colcon build --symlink-install --base-paths src --executor sequential
source install/setup.bash
export ROS_DOMAIN_ID=173 SORTING_RENDER_BACKEND=nvidia OPENBLAS_NUM_THREADS=1
unset LIBGL_ALWAYS_SOFTWARE MESA_LOADER_DRIVER_OVERRIDE __EGL_VENDOR_LIBRARY_FILENAMES
bash scripts/jazzy/fixtures.sh
python3 -m unittest discover -s tests
for folder in tools/M4D-seeded-batch-v2 tools/M5*; do
  python3 -m unittest discover -s "$folder" || break
done
```

Proceed only with passing checks. The ROS suite includes adapter tests for Servo ownership, open fingers, recovery and the unchanged default.

## 3. Regenerate evidence through M5F

```bash
RUN="$PWD/results/comparison-$(date +%Y%m%d-%H%M%S-%N)"
python3 tools/control_comparison/rebuild.py --dry-run "$RUN"
python3 tools/control_comparison/rebuild.py "$RUN"
python3 -m json.tool "$RUN/m5f/summary.json" | head -n 16
```

Run the live command once. It starts and stops the viewer for each pilot. No second terminal is needed. This is a long sequence. It stops on the first failed prerequisite. The numbered launch logs and individual reports are under `$RUN`. For manual operation use the preview, starting each viewer in a separate sourced terminal, then stopping it before the next viewer. The M4 and M5F seeded runners manage their own simulators.

| Steps | Evidence |
| --- | --- |
| 1–8 | Stationary preflight, six M4B fixtures and moving preflight |
| 9–18 | Seven M4C cases, aggregate and both handoff audits |
| 19–22 | M4D physical preflight, two partial pilots and full seeded M4 |
| 23–26 | M5A calibration, both M5B probes and M5C selector training and testing |
| 27–33 | M5D suite and three probes, two M5E physical pilots and M5F regression |

The helper passes `--calibrate-poses` to M5D. It runs the existing MuJoCo gravity-offset calculation on the checked local Panda and binds the binary, pose and Panda hashes to the generated evidence. M5E and M5F use this suite-specific file when present. Older suites still use the checked-in offsets. Editing a digest by hand invalidates the experiment.

## 4. Compare on development conditions

Keep the same shell and `RUN`. The two commands regenerate and compare the manifest against all eleven M5F reports. Preparation starts no simulator. Execution requires the frozen plan to match and creates a new `runs` directory.

```bash
BENCH=tools/control_comparison/benchmark.py
INPUTS=(--suite-dir "$RUN/suite" --m4-batch-dir "$RUN/m4"
        --left-report "$RUN/left/summary.json" --right-report "$RUN/right/summary.json"
        --m5f-dir "$RUN/m5f")
python3 "$BENCH" prepare "${INPUTS[@]}" --profile development --plan-dir "$RUN/dev"
python3 "$BENCH" run "${INPUTS[@]}" --profile development --plan-dir "$RUN/dev"
```

Use development cases for debugging. Keep failed attempts. Regenerate evidence after any changes before freezing the release run.

## 5. Freeze and run the held-out comparison

```bash
python3 "$BENCH" prepare "${INPUTS[@]}" --profile held-out --plan-dir "$RUN/release"
sha256sum "$RUN/release/plan.json"
python3 "$BENCH" run "${INPUTS[@]}" --profile held-out --plan-dir "$RUN/release"
python3 - "$RUN/release/runs/summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
for name in ('status', 'planned_episodes', 'failed_episodes', 'not_run_episodes',
             'by_mode', 'matched_sort_count', 'tracking_delta_vs_baseline_mm',
             'closure_delta_vs_baseline_mm'):
    print(name, result[name])
PY
```

Development and held-out comparisons each schedule 33 episodes. The default opens a viewer. Three controllers share each of the eleven M5F fixture and arrival combinations, including the green right reveal. The within-condition order is shuffled with seed 61403. Each group uses a single scene, scenario seed and frozen selector. Physics and MoveIt planning are not seeded. The held-out variable is **cue appearance**. Each fixture and arrival gets a deterministic release seed. The dominant RGB channel lies in 0.60–0.67 and the others in 0.12–0.15, disjoint from the M4B/M5C generator's 0.68–0.88 and 0.04–0.11. The launch checks the derived XML against a fresh reconstruction. Geometry, contacts, occlusion, class, belt speed and arrival positions remain unchanged. This design does not establish generalization to real fruit, new layouts or faster conveyors. Reserve these appearances for evaluation. Tuning on them consumes the holdout.

## Controller and scoring contracts

* **Baseline** uses the M5F feedback and feedforward Servo command. Existing invocations keep their defaults.
* **Predictive** fits a constant horizontal velocity over six future samples at 40 ms intervals after a modeled 40 ms delay. It penalizes deviation from estimated target velocity, projects onto the remaining linear speed budget after vertical motion and repeats at each command tick. It rejects predictions outside the corridor or available time. Orientation, descent reference, camera closure proof, gripper, lift and placement remain under their existing checks.
* **Recovery** adds one pregrasp brake when the current valid capture reaches 90 ms. It sends zero twist under the same Servo epoch with open fingers, pauses the pregrasp reference and requires a newer capture younger than 60 ms. Both simulation and wall waits must stay below 160 ms. Deadlines keep advancing. Stale input, invalid association, ownership loss, timeout or a second incident fails the trial through the existing stop and HOLD path. Recovery never reopens a grip or retries contact. The live comparison does not inject faults. Check the recovery counts before drawing conclusions.

Every episode retains raw controller and evaluator evidence. A verified exit on a scheduled sort is a safe miss and counts as a failure. Other failures stop the batch and leave outstanding trials marked `NOT_RUN`. Inspect `progress.json` if interrupted. Count correct sorts against all scheduled sorts. Paired error deltas include only conditions where all three completed a verified sort. Negative deltas mean lower error than baseline. Tracking RMS uses estimated horizontal error during descent and tracking. Closure error uses the isolated evaluator's time-aligned physical measurement. A passing batch requires all episodes to pass their expected outcomes, timing, physical checks, reset and exclusive final HOLD. A pass alone does not establish a performance improvement.

## Data flow and diagnostics

```mermaid
flowchart LR
  RGB[Timestamped RGB and TF] --> Filter[Camera estimate and covariance]
  Filter --> Policy[Inspect or pass or propose]
  Policy -->|valid lease| Servo[Baseline or predictive Servo]
  Servo -->|optional pregrasp brake| Servo
  Servo --> Gate[Exclusive arm command gate]
  MoveIt[Planned approach and transfer] --> Gate
  Gate --> Physics[MuJoCo contact and conveyor]
  Physics --> RGB
  Physics -->|truth| Judge[Independent evaluator]
  Gate -->|ownership log| Judge
  Judge --> Report[Episode and reset audit]
```

Track samples include applied command requests, estimated position and velocity uncertainty, camera age and local computation time. The latter covers reference and twist computation through message construction, excluding ROS delivery. Percentiles use nearest rank. Saturation counts linear speed requests reaching the configured norm limit. Tracking duration spans first to last track sample. Wrong-bin rate uses observed bins, safe-pass rate uses reported exits and reset/ownership totals include available reports. Keep raw failures and sample counts alongside every rate.

## Engineering stress test

```bash
python3 tools/control_comparison/stress.py freeze results/stress01
sha256sum results/stress01/plan.json
python3 tools/control_comparison/stress.py run results/stress01
python3 tools/control_comparison/plot_stress.py results/stress01 results/stress01/plot.png
```

![Finished traces per level](stress.png)

Five paired noise seeds per level vary arrival, speed, measurement noise, latency, missed captures and deadline. This is a one-dimensional integrator with exact velocity, synthetic clocks and a common 280 ms reserve. The first two levels finished 30/30. At level 2 the strict under-60-ms recovery requirement timed out on all five recovery traces. Levels 3 and 4 stopped all 30 traces through staleness or recovery expiry. Level 5 stopped all 15 on budget. Total 40/90 finished. No HOLD, camera inference, collision, grasp or bin outcome is tested by this script. Keep the stress plan separate from release measurements.

## Inbound moving-belt demonstration

The user-facing demo moves from the far end of the center belt **toward** the Panda at the origin. Run after section 3 using the BENCH and INPUTS definitions from section 4.

```bash
python3 "$BENCH" prepare "${INPUTS[@]}" --profile inbound --plan-dir "$RUN/inbound"
sha256sum "$RUN/inbound/plan.json"
python3 "$BENCH" run "${INPUTS[@]}" --profile inbound --plan-dir "$RUN/inbound"
python3 -m json.tool "$RUN/inbound/runs/summary.json" | head -n 18
```

The six visible trials pair two clear cues with the three controllers. The far-end source is the original x = 0.73 m fixture (called late for the outbound benchmark). Derived XML explicitly selects negative belt commands and adds collision-free table shoulders. Traction stays bounded at 8 N and disengages after lift. The original scenes continue to reject negative commands. At −2 mm/s, expect about 91 simulated seconds between starting the belt and reaching the wrist capture region.

At x = 0.615 m the arm starts its checked approach to the assess pose. The belt keeps running while the arm holds that pose. Only after the camera estimate reaches x = 0.548 m does the controller request a fresh wrist classification. Remaining time uses velocity and covariance toward the lower x boundary of 0.48 m. Pickup tracks the moving handle through finger closure. The independent evaluator checks transport direction, centerline, continuous command, grip, destination and reset. The requested outcomes are red to bin A and green to bin B. A missed pick is recorded even if the tray exits safely. No visual cue or bin comes from the evaluator.

For interrupted engineering pilots only, use the following alternatives on the same immutable installation and preflight. Keep failed attempts. The aggregates recheck the most recent reports. Do not retry individual scored episodes to replace failures.

```bash
# After stationary and moving preflight, before the seven-case aggregate
python3 tools/control_comparison/rebuild.py --resume-moving "$RUN"
# After a successful aggregate, before physical preflight
python3 tools/control_comparison/rebuild.py --resume-handoff "$RUN"
# After physical preflight, before a seeded batch
python3 tools/control_comparison/rebuild.py --resume-physical "$RUN"
```

## Archive and reproduce the measured setup

The tested Linux host used a 16-core Ryzen 9 7945HX, an RTX 4070 Laptop GPU and the separate Jazzy prefix. The following CPU list selects one thread per core excluding core zero on this machine. Inspect `lscpu -e=CPU,CORE` before using it elsewhere. The power profile is held only while the command runs. Avoid heavy competing work during simulation. Keep failed batches. Run a fresh full replication after investigating a failure. Never combine successful episodes from different attempts to claim a complete batch.

If the calibration and M4 gate already passed but a new selector suite is needed, these commands retain earlier evidence. Use fresh output names on a new run.

```bash
B="$PWD/results/validation-04"
R="$PWD/results/selector-02"
P=(powerprofilesctl launch --profile performance --reason "ROS timing validation" --)
"${P[@]}" python tools/control_comparison/rebuild.py --selector-output "$R" "$B"
# A new complete M5F run against the same passed selector pilots
COMMON=(--suite-dir "$R/suite" --m4-batch-dir "$B/m4"
        --left-report "$R/left/summary.json" --right-report "$R/right/summary.json")
"${P[@]}" taskset -c 2-30:2 python tools/M5F-seeded-selector/run_seeded_m5.py "${COMMON[@]}" --output-dir "$R/m5f-04"
INPUTS=("${COMMON[@]}" --m5f-dir "$R/m5f-04")
BENCH=tools/control_comparison/benchmark.py
for profile in inbound development held-out; do
  plan="$R/$profile-$(date +%Y%m%d-%H%M%S)"
  "${P[@]}" taskset -c 2-30:2 python "$BENCH" prepare "${INPUTS[@]}" --profile "$profile" --plan-dir "$plan" || break
  sha256sum "$plan/plan.json"
  "${P[@]}" taskset -c 2-30:2 python "$BENCH" run "${INPUTS[@]}" --profile "$profile" --plan-dir "$plan" || break
done
```

For the already recorded runs, regenerate the summary using the following command. The reader checks manifest and episode hashes. It shows failed attempts separately in JSON and plots only completed comparisons. Use the actual directory names for a fresh checkout.

```bash
R=results/selector-02
batches=()
for folder in "$R"/{inbound-03,development-01,held-out-*}/runs "$R"/supplement-*; do
    if test -f "$folder/summary.json"; then batches+=("$folder"); else echo "Incomplete $folder"; fi
done
python tools/release/report.py "results/report-$(date +%s)" "$R/m5f-04" "${batches[@]}"
```

### Review the held-out stop

The initial held-out plan retained its original episode 7 failure. Two timing-only follow-up batches and a third supplemental batch ran the unexecuted suffix in order. Their cumulative status is always FAIL. The helpers check the original plan, manifests, report hashes, successful earlier outcomes and the last stop proof. They refuse continuation after a transfer stop. This is coverage analysis only. Use a new full run to test acceptance.

The following commands inspect the recorded failure and run a fresh replication on the existing host after addressing competing CPU demand. Keep other heavy workloads idle. This command assumes the original installation, generated evidence and sourced ROS environment remain unchanged. The setup section covers a fresh checkout.

```bash
cd ~/Desktop/Active_Percept
B="$PWD/results/validation-04"
R="$PWD/results/selector-02"
grep -m1 'servo_input_lost' "$R"/supplement-03/episode-13*/launch.log
uptime
D="$R/held-out-$(date +%Y%m%d-%H%M%S)"
ARGS=(--suite-dir "$R/suite" --m4-batch-dir "$B/m4" --left-report "$R/left/summary.json"
      --right-report "$R/right/summary.json" --m5f-dir "$R/m5f-04" --profile held-out --plan-dir "$D")
P=(powerprofilesctl launch --profile performance --reason "ROS timing validation" -- taskset -c 2-30:2)
"${P[@]}" python tools/control_comparison/benchmark.py prepare "${ARGS[@]}" &&
"${P[@]}" python tools/control_comparison/benchmark.py run "${ARGS[@]}"
python -m json.tool "$D/runs/summary.json" | head -n 16
```

Acceptance requires 33 successful episodes, zero failed and zero unexecuted. Retain the summary, manifest and the complete failing episode directory on any stop. The commands do not change the original plans or reports.

### Headless timing replication

The optional `--headless` flag on prepare and run suppresses the desktop viewer for derived scenes. It is part of the frozen plan. NVIDIA EGL still renders the camera images. Use the same validated installation and M5F evidence as above. The following commands target the development laptop with two eight-core CPU groups and adjacent SMT siblings. Review `lscpu -e` and set `SORTING_SIM_CPUS` and `SORTING_POLICY_CPUS` to separate allowed CPU lists on other hosts.

```bash
source results/audit/run-env.sh
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
R="$PWD/results/selector-02"
D="$R/held-out-$(date +%Y%m%d-%H%M%S)"
lscpu -e
python -m unittest discover -s tools/release
bash tools/release/powered.sh "$R" "$PWD/results/validation-04/m4" "$R/m5f-04" "$D"
python tools/release/verify_held_out.py "$D" "$D/verified.json"
python tools/release/report.py "$D/report" "$D/runs"
```

The local environment file is generated host state. For a fresh build use the [Jazzy setup](../scripts/jazzy/README.md) and substitute the corresponding paths from the earlier validation steps. On GNOME the wrapper checks AC power, requests performance mode and inhibits desktop idling for the job only. Keep the lid open. Explicit suspend can still interrupt the run. The inner script `replicate.sh` can run directly on a dedicated Linux workstation with NVIDIA tools and taskset. It checks system CPU and GPU load every three seconds and requires a minute with CPU at most 15% and GPU at most 20%. It times out after 30 minutes. This startup check cannot exclude later contention. No timing threshold, planner or controller is changed. Each attempt starts at the first episode and uses a new directory.

### Verified run 14

The passing run used the above Cyclone DDS setting and the powered wrapper inside a transient user service with CPUWeight 600. A 2.5 s launch delay allowed scene and Servo endpoints to appear before starting the gate, localizer and filter. The command gate independently verified publisher ownership and collision fixtures. Timing, controller and acceptance limits stayed fixed. Neither middleware nor the delay alone was isolated as the cause of the improvement.

The [portable record](held-out-14.json) includes plan, manifest, summary and per-episode hashes. The verifier reads the original local evidence, checks all 75 frozen inputs, verifies the 11 matched triplets and checks the physical outcomes, timing and isolation reports. Raw traces and absolute host paths remain under results/selector-02/held-out-14. The exported JSON alone cannot reconstruct those files. The [comparison plot](comparison.png) uses means over verified sorts. The recovery-enabled mode did not brake or resume in these nominal trials.
