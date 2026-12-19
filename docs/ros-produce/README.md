# Three-bin sorting in ROS 2

The nine images below are actual 320 × 240 wrist RGB frames from the live ROS trials. The arm is above the tray at the assessment pose. The pink marker localizes the handle. Only the projected fruit crop enters the condition matcher.

| Fruit | Ripe → A | Raw → B | Rotten → C |
|---|---|---|---|
| Apple | ![Ripe apple](apple_ripe.png) | ![Raw apple](apple_raw.png) | ![Rotten apple](apple_rotten.png) |
| Banana | ![Ripe banana](banana_ripe.png) | ![Raw banana](banana_raw.png) | ![Rotten banana](banana_rotten.png) |
| Orange | ![Ripe orange](orange_ripe.png) | ![Raw orange](orange_raw.png) | ![Rotten orange](orange_rotten.png) |

[Audited trial records](verified.json) include wrist image hashes, crop coordinates, model and episode hashes, physical support forces, final tray positions, maximum slip, delivery ages and reset outcomes. The run covered nine independent scene launches with one tray each. The largest observed hand-frame slip was 2.417 mm under a 3 mm limit. The highest overhead delivery age was 24 ms under a 50 ms limit. The tray travelled about 195 mm before closure. Each destination floor supported 5.10 N while the other two registered zero. Every episode ended with a verified reset, HOLD and zero ownership overlaps.

## Launch on the validated workstation

Run from the repository root in a fresh terminal. Keep AC connected and the lid open. Avoid other ROS launches in this domain. The exhibit uses the original slow inbound ROS belt. After stationary timing admission, allow about 91 seconds for the tray to approach at 2 mm/s. Watch the tray move relative to the table shoulders. Opening the XML alone does not run the controller.

```bash
cd ~/Desktop/Active_Percept
source results/audit/run-env.sh
source install/produce/local_setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
run="results/show-$(date +%s)"
gnome-session-inhibit --inhibit=idle --reason="ROS produce" \
  powerprofilesctl launch --profile performance --reason "ROS produce" -- \
  bash tools/release/scheduled.sh tools/ros_trials/sort.py "$run" --label banana_rotten --viewer
cat "$run/verified.json"
```

Replace the label with a fruit and condition joined by an underscore, such as apple_ripe or orange_raw. The label selects the simulated specimen and the evaluator's expected result. The decision uses the live wrist image. Omit `--viewer` to leave the desktop free. The classifier and cameras still run. The scripts use the workstation's CPU topology. On another host set SORTING_SIM_CPUS and SORTING_POLICY_CPUS as described in the [benchmark instructions](../CONTROL_COMPARISON.md#headless-timing-replication).

## Rebuild and validate

The local results directory contains machine-specific evidence and downloaded assets. On a clean checkout, first follow the [Jazzy setup](../../scripts/jazzy/README.md), regenerate [physical preflight and the calibrated selector suite](../CONTROL_COMPARISON.md) and follow [scan setup](../../tools/produce/README.md#reproduce) through generation of view02. Use scripts/jazzy/run-env.sh for the clean build. Select the matching `--suite-dir` and `--source` paths when these differ from the recorded paths. The ROS overlay isolates the updated contact monitor, evaluator and control packages from the validated base installation.

```bash
source results/audit/run-env.sh
bash tools/ros_trials/build.sh
source install/produce/local_setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python -m unittest discover -s tools/ros_trials
python -m unittest discover -s tests
model="results/wrist-$(date +%s)"
MUJOCO_GL=egl python tools/ros_trials/produce.py "$model"
run="results/produce-ros-$(date +%s)"
gnome-session-inhibit --inhibit=idle --reason="ROS produce" \
  powerprofilesctl launch --profile performance --reason "ROS produce" -- \
  bash tools/release/scheduled.sh tools/ros_trials/sort.py "$run" --weights "$model/weights.npz"
python tools/release/verify_produce.py "$run" "$run/replay"
```

The recorded run used results/wrist01 and results/station03. Reference generation used Mesa EGL on the CPU and live execution used NVIDIA EGL. The audit requires unchanged source files, generated assets, installed binaries, local paths and raw reports. It replays every saved wrist frame with the recorded crop and compares the entire score vector. The full matrix took about 38 minutes. Each run needs a fresh output directory.

## Control path and limits

1. The original signed transport plugin drives the physical tray from x = 0.73 m towards the Panda. The overhead localizer and motion filter estimate position and velocity. The robot approaches the assessment pose while the belt runs.
2. At the x = 0.548 m trigger, the inspector requests a new wrist frame. Capture-time transforms project a tray-relative crop. The nine-way model compares its spatial RGB features to rendered reference crops. Ambiguous or distant matches abstain. A low score or insufficient picking time requests a pass. An abstention does not earn placement credit.
3. The proposal binds the model digest, episode, track, capture and condition to a destination. The normal handoff checks enforce fresh open fingers, identity and pickup reserve. Prediction and bounded recovery run under the same ownership gate. Servo tracks the handle through closure.
4. MoveIt receives all 29 collision boxes, including C's floor and walls. A carried tray moves under the original contact, tilt and slip guards. C uses 65 mm maximum waypoint spacing to reduce loaded dwell. Other bins retain 40 mm. The independent physical evaluator verifies three-bin forces, settled footprint, slip, release and reset. The original two-bin scenes retain their version 2 contact messages. Three-bin scenes use version 3.

The original 40 mm transfer to C exceeded the slip bound during lowering. That stopped trial remains in results/station01. With the revised spacing, the C pilot in station02 passed before running the full matrix. No force, slip, collision or timing limit was relaxed.

The same scan identities appear in reference generation and evaluation. Seeds 0, 7 and 23 generate reference textures and poses. Seed 129 is reserved for the matrix. The ripe class uses the natural peel as a proxy. Greener tints and mottled dark patches simulate raw and rotten fruit. Scores are similarity-based and uncalibrated. The fruit is fixed visual geometry on a physical tray. These results validate simulated integration only. They do not establish true ripeness, novel-specimen accuracy or hardware readiness. The photo classifier remains a separate experiment.

## Asset attribution

Apple and banana use [Poly Haven Food Apple 01](https://polyhaven.com/a/food_apple_01) and [Bananas](https://polyhaven.com/a/bananas), CC0. Orange uses the [YCB Object and Model Set](https://www.ycbbenchmarks.com/) orange scan under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scans were converted, reoriented, scaled, textured as described above and rendered in MuJoCo. See [source links and changes](../../tools/produce/README.md#sources-and-changes).

A [separate viewer trial](viewer.json) with apple_ripe passed on the same station. It is excluded from the nine-case matrix.
