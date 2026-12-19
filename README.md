# Conveyor Sorting with Active Inspection

A ROS 2 and MuJoCo simulation in which a Franka Panda sorts fruit-bearing trays from a moving conveyor.
The system combines camera tracking, confidence-based inspection, predictive interception and physical tray handling.

**Stack** C++ · Python · ROS 2 Jazzy · MuJoCo · MoveIt 2 · ros2_control

[Run the three-bin ROS 2 station](docs/ros-produce/README.md) · [View the nine wrist captures](docs/ros-produce/README.md#three-bin-sorting-in-ros-2) · [Watch the standalone demo](docs/produce/inbound.mp4)

The ROS station sorted all nine simulated apple, banana and orange conditions into A (ripe), B (raw) and C (rotten). [Two separate live recovery tests](docs/recovery/README.md) verified a short brake and resumption, then a safe stop during sustained feedback loss.

**Held-out ROS comparison** · [33/33 episodes passed](docs/held-out-14.json) across three controllers, with 15 correct placements and 18 expected exits. [Results and limitations](STATUS.md) · [Reproduction steps](docs/CONTROL_COMPARISON.md#headless-timing-replication)

## Capabilities

- Track the tray handle from overhead and wrist RGB images using capture-time transforms.
- Estimate target motion and predict the interception position.
- Use calibrated class confidence to select a bin, request another view or let a tray pass.
- Plan collision-aware arm movements and use Cartesian Servo for approach and alignment.
- Grip, lift and place the tray through physical finger contact.
- Enforce exclusive ownership of planned, Servo and hold commands.
- Check contact forces, tray slip, reset state, timestamps and evaluator isolation.
- Use NVIDIA EGL for native rendering and moving-inspection cameras.

## System architecture

```mermaid
flowchart LR
    C[RGB cameras] --> L[Capture-time localization]
    L --> T[Motion estimate]
    C --> K[Calibrated classifier]
    T --> S[Inspection supervisor]
    K --> S
    S --> P[MoveIt planning and Servo]
    P --> G[Command ownership gate]
    G --> R[ros2_control]
    R --> M[MuJoCo Panda and conveyor]
    M --> C
```

## Recorded simulation results

| Evaluation | Recorded result |
| --- | --- |
| Static grasp, lift and reset | 20 / 20 cycles |
| Moving grasp with oracle target input | 20 / 20 trials |
| Camera-driven moving pickup | 19 / 20 trials |
| Classified fixed-view sorting | 20 / 20 nominal sorts across two bins |
| Covered-fruit rejection | Both class fixtures passed |
| Stationary active inspection | All six clear, partial and covered fixtures passed |
| Moving inspection and timing | All seven engineering cases passed |
| Integrated inspection and physical sorting | 10 / 10 seeded M4 cases |
| Learned view selection and physical sorting | 11 / 11 seeded M5 cases. Five sorts and six tray exits. |

These results apply to the documented synthetic scenes and speeds.
The classifier reads red and green cues.
The learned selector ranks two extra wrist views from a fresh assess image and the available time.
See [Status](STATUS.md) for the offline and live evaluation scope.

## Getting started

1. Follow [Setup](docs/SETUP.md) to install dependencies and build the workspace.
2. Follow [Running](docs/RUNNING.md) to launch the viewer and run the supported workflows.
3. Read [Validation](docs/VALIDATION.md) for test commands and evaluation scope.
4. Follow [Control comparison](docs/CONTROL_COMPARISON.md) for the node-free demo, fresh M5F regression and matched predictive, recovery and held-out runs.

## Code map

| Package | Responsibility |
| --- | --- |
| `sorting_description` | Panda model, tray, handle, bins and camera descriptions |
| `sorting_interfaces` | Project messages and services |
| `sorting_simulation` | Physics, conveyor transport, contact sensing and reset |
| `sorting_control` | Planning, Servo, interception and command ownership |
| `sorting_perception` | Localization, filtering and calibrated classification |
| `sorting_supervisor` | Inspection execution, confidence policy and deadline checks |

See [GPU rendering](docs/GPU_RENDERING.md) for device selection and measured rendering cost.
See [Architecture](docs/ARCHITECTURE.md) and [Project scope](PROJECT_PLAN.md) for design details.
The repository contains the current implementation, model assets and automated tests.
Generated datasets, execution logs and local development archives are excluded.

## License

Project code uses [Apache-2.0](LICENSE).
Robot assets retain their supplied model licenses.
Maintainer [SahilRMane](https://github.com/SahilRMane).

The `tools/` directory contains the seeded runner, calibration and view-selector code.
Each tool accepts explicit input and output paths. Run a tool with `--help` to list its inputs.
Use [Active inspection](docs/ACTIVE_INSPECTION.md) for the live validation sequence.

See the [current validation tracker](IMPLEMENTATION_TRACKER.md), [control experiments and architecture](docs/CONTROL_COMPARISON.md), [RoboStack build](scripts/jazzy/README.md) and [offline fruit experiment](tools/fruit_recognition/README.md). The experimental controllers and fruit proposals have no hardware validation.

## Realistic fruit and inbound demonstration

[Scanned fruit, data sources and recognition results](tools/produce/README.md) include raw, ripe and rotten photo labels. The three previews are actual MuJoCo renders. The [three-bin MuJoCo demo](tools/live_produce/README.md) uses RGB templates of scanned fruit with synthetic peel conditions. The [ROS inbound comparison](docs/CONTROL_COMPARISON.md#inbound-moving-belt-demonstration) uses the original color cues.

| Apple | Banana | Orange |
|---|---|---|
| ![Apple](docs/produce/apple.png) | ![Banana](docs/produce/banana.png) | ![Orange](docs/produce/orange.png) |

Apple and banana scans by Poly Haven. Orange adapted from the YCB Object and Model Set via AI Habitat under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
