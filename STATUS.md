# Project status

**Three-bin ROS integration passed.** The [ROS 2 wrist inspection and sorting pipeline](docs/ros-produce/README.md) classified and physically sorted all nine simulated combinations of apple, banana and orange with ripe, raw and rotten peel appearances. The [replayed results](docs/ros-produce/verified.json) show three correct placements per bin, zero command overlaps, all resets and a maximum slip of 2.417 mm. The three scan identities are shared across training and testing. Real fruit condition recognition remains unverified.

**Held-out comparison passed on 19 December 2026.** [Run 14](docs/held-out-14.json) completed all 33 planned episodes in 105 minutes. Each controller made five correct physical placements and six verified exits. All episodes reset and ended in HOLD with zero command overlaps. The largest measured overhead delivery age was 32 ms against a 50 ms budget.

| Controller | Passed | Mean tracking RMS (mm) | Mean horizontal closure error (mm) | Mean interception (s) |
|---|---:|---:|---:|---:|
| Baseline | 11/11 | 0.310 | 0.083 | 7.160 |
| Predictive | 11/11 | 0.297 | 0.088 | 7.136 |
| Recovery enabled | 11/11 | 0.306 | 0.067 | 7.160 |

Means cover the five matched sorts per mode. Recovery never activated. The test varies simulated color cues in the two-bin ROS task. It does not evaluate the three-bin produce demo or establish real-world performance.

The simulated Panda tracks moving trays, inspects fruit cues and sorts trays into two bins.
The pipeline uses capture-time RGB images, MoveIt 2, Cartesian Servo and physical finger contact.
The supervisor keeps arm command ownership exclusive.

| Checkpoint | Recorded scope |
| --- | --- |
| M4 integration | 10 of 10 seeded cases passed at 1 mm/s, with direct sorts, inspection sorts and passes |
| M5 offline selector | 192 held-out cases per deadline window. In the widest window, the learned selector made 144 correct accepts and the fixed-left policy made 96. Both made zero wrong accepts. |
| M5 live inspection | Left, right and late cases passed with the frozen selector |
| M5 physical sorting | The left-view pilot sorted to bin A. The right-view pilot sorted to bin B. Both passed reset and ended in HOLD with zero command overlap. |
| M5 seeded selector | 11 of 11 seeded cases passed. Five trays reached the correct bins and six trays exited. Every reset passed with zero command overlaps. |

These results use simulated trays with red and green cues.
The current code includes a two-view selector, independent evaluation and NVIDIA camera rendering.
The source tree includes the benchmark code. Run reports and trained selector files are generated locally.

## After M5F (4a8cc79)

The [control comparison](docs/CONTROL_COMPARISON.md) adds opt-in predictive interception, one bounded pregrasp reacquisition and matched development and held-out appearance runs. Each profile schedules 11 conditions across three modes at 1 mm/s. The completed development and inbound batches are summarized below. The recorded M5F results above apply to the earlier revision.

The node-free delayed-integrator demo gave 5.381 mm nominal approach RMS for baseline and 5.389 mm for predictive control. With one dropped frame the recovery mode braked once and resumed after 20 ms. These are synthetic controller checks only. See below for the separate MuJoCo measurements.

The [tracker](IMPLEMENTATION_TRACKER.md) separates current runs from historical M5F. The updated build passed 777 repository tests, 37 tool tests and six stationary pilots. The engineering stress test completed 40 of 90 delayed-integrator traces. Fifty traces stopped on freshness, recovery or deadline limits. The [offline MobileNetV3 experiments](tools/fruit_recognition/README.md) failed acceptance, so the baseline remains in use.

## Current simulation results

| Run | Passed | Failed | Unexecuted | Finding |
|---|---:|---:|---:|---|
| M4 seeded | 10 | 0 | 0 | All expected actions |
| M5F revised runner | 11 | 0 | 0 | Five correct sorts, six exits and all resets |
| Inbound | 6 | 0 | 0 | All three modes placed red in A and green in B while tracking inbound trays |
| Development | 33 | 0 | 0 | Five correct sorts and six verified exits per mode |
| Held-out 01 | 6 | 1 | 26 | Stale wall feedback |
| Held-out 02 | 7 | 1 | 25 | Stale simulation feedback |
| Held-out 03 | 2 | 1 | 30 | Stale simulation feedback |
| Held-out 04 | 4 | 1 | 28 | Camera delivery over budget |
| Held-out 01 with supplements | 9 | 4 | 20 | Retains the first seven results. Stopped on lost Servo input in case 13 |

**Historical failures before run 14.** The last row includes the first held-out attempt. Never add them together. Supplements only ran previously unexecuted cases. The final stop occurred during transfer. HOLD and pause were verified, with zero overlaps. Neither placement nor reset was verified. The runner permits continuation after narrowly defined pre-grasp timing failures only. The later full replication retained the original conditions.

![Per-sort tracking and closure error](docs/comparison.png)

In development, predictive control reduced mean per-sort tracking RMS from 0.330 to 0.312 mm while closure error increased from 0.040 to 0.077 mm. Only five matched sorts per mode were available. Recovery did not activate during the successful batches. [Measured summaries](docs/measured-results.json) retain the failed attempts. The separate [realistic fruit scenes and photo results](tools/produce/README.md) are offline experiments. The robot still sorts using simulated color cues.

## Standalone three-bin demonstration

[Run the viewer](tools/live_produce/README.md) or [watch a physical tray sort](docs/produce/inbound.mp4). All [nine simulated combinations](docs/produce/live-results.json) passed, including bilateral pickup and settled placement. The desktop viewer also placed a rotten banana tray in C. The belt drives toward the arm at 15 mm/s. The scanner uses overhead RGB templates of synthetic conditions on three real meshes. This separate MuJoCo experiment leaves the two-bin ROS comparison unchanged.

## Held-out timing follow-up

Attempt 05 was interrupted without a batch summary. Attempts 06, 07 and 08 stopped on the finger-open guard or camera timing. With the viewer disabled and a quiet host, attempt 09 passed 15 episodes before the system suspended. On wake the arm gate faulted on stale feedback. The final 17 episodes were unexecuted. This run failed. See the [headless replication procedure](docs/CONTROL_COMPARISON.md#headless-timing-replication).

Attempt 10 never started on battery. Runs 11, 12 and 13 stopped on collision scene discovery, Servo publisher discovery and a startup timeout respectively. Run 14 used staggered startup, Cyclone DDS, NVIDIA EGL, separate CPU sets and temporary idle inhibition. The complete comparison used one fresh plan with unchanged controller limits. See [verified episode records](docs/held-out-14.json) and [all summarized attempts](docs/measured-results.json).

## Live bounded recovery

[Two dedicated ROS trials](docs/recovery/README.md) verified successful resumption after a 20 ms brake and a precontact stop when the interruption persisted. Both retained exclusive arm ownership. The original held-out study used nominal camera delivery.
