# Three-bin inbound sorting

[Watch a recorded run](../../docs/produce/inbound.mp4) with the actual inspection frames. The red bin at the back left receives a tray carrying a simulated rotten banana.

## Start the live viewer

From the repository root, activate the [project environment](../../scripts/jazzy/README.md). Python needs MuJoCo, NumPy, OpenCV and Pillow. First follow the [scan setup](../produce/README.md#reproduce) through generation of `results/produce/view02`. The photo classifier is independent. Use a fresh directory for each run.

```bash
mkdir -p results/live
MUJOCO_GL=egl python tools/live_produce/run.py results/live/train --train
unset MUJOCO_GL
python tools/live_produce/run.py "results/live/show-$(date +%s)" \
  --viewer --fruit banana --condition rotten --seed 129
```

Launching a bare XML in mujoco.viewer only loads the model. The script runs the belt, camera and robot together. It finishes after about 30 simulation seconds. Omit `--viewer` and set `MUJOCO_GL=egl` for accelerated offscreen execution. Add `--record` with FFmpeg and libx264 available to save sort.mp4. For a different template directory supply `--templates path/to/templates.npz`.

| Condition | Bin | Color |
|---|---|---|
| ripe | A | green |
| raw | B | blue |
| rotten | C | red |

## Validate

```bash
python -m unittest discover -s tools/live_produce
mkdir -p results/live
MUJOCO_GL=egl bash tools/live_produce/check.sh "results/live/check-$(date +%s)"
```

The check generates 45 reference crops at seed 0. It runs each of apple, banana and orange in all three conditions at seed 129, using different capture times and peel rotations. Each trial saves camera frames, a 50 Hz physical trace, its generated scene and an evaluated report. Require nine passes. The evaluator checks the joint label, inbound motion over 17 cm, lift above 38 cm, tray footprint inside the correct bin, floor support above 3 N, open fingers and a settled tray. The controller checks opposing finger contact before lifting.

The interactive application runs a separate MuJoCo simulation using the project's Panda, support, tray, contact pair and position actuators. The belt uses bounded traction at the support surface with a constant −15 mm/s command. Moving stripes are visual only. The handle starts at x = 0.73 m. Two 480×360 RGB images at 3.6 and 6.3 s supply neutral marker coordinates and tray-relative peel crops. A nearest-template match must agree across both views. The control path extrapolates the handle to t = 13 s and commands gravity-compensated inverse kinematics. It never writes the tray pose. Invalid measurements, uncertain matches and unreachable targets end the trial with a failure. The simulation contains one tray per invocation.

The [asset licenses and provenance](../produce/README.md#sources-and-changes) apply. The unmodified peel is the ripe proxy. Green tints and mottled dark patches simulate raw and rotten fruit. These are condition labels assigned to rendered appearances. The scans have no measured ripeness. Templates share mesh instances with evaluation, so this test measures integration within the fixture. The fruit is fixed visual geometry on the physical tray. This demo does not validate real produce, manipulator hardware, ROS command ownership, MoveIt collision planning or bounded recovery. The matched ROS benchmark remains a separate two-bin color-cue test.
