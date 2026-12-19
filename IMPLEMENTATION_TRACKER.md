# Implementation tracker

Baseline 4a8cc79 on main. Incoming uncommitted comparison work preserved. The audit under `results/audit` records the incoming file hashes, diff, host, discovered environments and build attempts. M4B weights, M3C weights and M4B test features exist. No original M4D/M5F batch, live preflight, M5A calibration or M5C selector was found. STATUS records earlier outcomes only. Rebuild all live evidence after the source and host changes.

| Stage | State at intake | Acceptance and next action |
|---|---|---|
| M6A | Blocked at build | Rebuild six packages, pass regression, fresh M4 and M5F checks with 11/11 expected outcomes, verified HOLD, zero overlap, reset and timing. Capture commands and uncertainty. |
| M6B | Implemented, partial unit tests | Account for uncertainty and latency. Reject infeasible predictions, bound 3D speed, retain closure proofs. Compare paired error. |
| M6C | Implemented, partial unit tests | Verify single bounded brake, expiry, fresh resume, controlled failure and HOLD. |
| M6D | Implemented, partial unit tests | Account for 33 development trials including misses, failures and unexecuted cases. Measure paired tracking, saturation and time. |
| M7A | Appearance plan implemented | Freeze independent cases before running, no tuning, separate stress and physical results. |
| M7B | Partial documentation | Reproduce on a clean environment, retain commands, plots, failures and limitations. |
| E1 | Planned | Separate instance and scene groups, licensed assets, MobileNetV3, calibration, abstention, occlusion and latency. Keep baseline selectable. |
| Optional | Deferred | Assess after modular validation. No hardware commands. |

Implementation, unit tests, integration tests and simulation validation are separate gates. No live milestone is complete on this revision.

## First execution

* M6A build and regression passed. Removed a nonexistent meshes install entry in sorting_description. Built six project packages plus nine dependencies against Jazzy and MuJoCo 3.12.0. Native lift held 49.1466 mm and 20 reset checks passed. Generated required M1C3 and M1C4 fixtures. 775/775 repository tests and 23/23 tool tests passed (audit/tests3.log, audit/tools-tests.log). M4B native passed 288 replay, 144 fresh samples and 6 fixtures. Pilot 01 bound the initial settling motion as tray movement and failed in HOLD, overlap 0. Added a 2 s simulator clock startup barrier in rebuild.py. Pilot 02 passed red clear, partial and covered. Live M5F remains pending.
* E1 offline acceptance fixed before fitting. Use 6 training, 4 calibration and 4 untouched test source folders, separate scene and image identities, no test fitting. Require known clean accuracy at least 90%, accepted coverage at least 75%, wrong accepted fraction at most 5%, known ECE at most 0.10, unknown rejection at least 80% and CPU p95 below 20 ms. Report occlusion and one-extra-view outcomes separately. No physical pickup permission.

## Current revision

| Gate | Implementation and evidence | State and next action |
|---|---|---|
| M6A | camera_pickup.py and m4d_pickup.py collect synchronized uncertainty, velocity, age and computation times. The M5F runner records tracking and saturation. Rebuilt 15 packages. Six stationary passes in validation-02. Initial moving startup lost tray support, ended HOLD. Added /clock barrier to rebuild and seeded runners. | Integration testing. Finish seven moving pilots, both handoffs and physical pilots, then rerun the ten M4 and eleven M5F cases. |
| M6B | predictive_control.py, camera_pickup.py and m4d_pickup.py. Six samples plus 40 ms delay with corridor and 3D speed constraints. Existing uncertainty-adjusted remaining time shortens lease. Nominal delayed model RMS 5.389 vs 5.381 mm. | Unit tested. Require unchanged closure and safety proofs, report paired physical errors before claiming any gain. |
| M6C | Reacquisition and InspectedSortController. Single missed-frame demo resumed after 20 ms. Sustained delay at 60 ms timed out. | Unit tested. Require an open hand, current lease and newer frame under 60 ms within 160 ms, otherwise stop. Live stop and reset proof pending. |
| M6D | tools/control_comparison benchmark and conditions, M5F runner, native pose calibration in M5D/E. Paired order, plan integrity, counting and telemetry tests. | Unit tested. 33 development trials unexecuted pending M5F. Require all expected outcomes with exclusive HOLD, no overlap, timing, isolation and reset. |
| M7A | stress.py and plot_stress.py. results/stress01 frozen before execution. 40 finished, 15 recovery timeouts, 20 stale and 15 deadline stops. | Engineering simulation only. All 33 held-out physical trials unexecuted. Freeze each RGB variant with unchanged physics and do not tune against it. |
| M7B | scripts/jazzy, docs/CONTROL_COMPARISON.md, docs/stress.png, README, STATUS and PROJECT_PLAN. | Partial. Verify exported environment from a clean checkout and add physical results before release. |
| E1 | tools/fruit_recognition assets, evaluate and tests. results/fruit/run01 to run03. Clean coverage 6.25%, 0%, 31.25%. Unknown rejection 100%, 53.125%, 87.5%. | Offline integration tested, failed acceptance. Folder groups cannot prove physical instance and scene identity. Obtain new multi-view groups with instance IDs, expand calibration negatives, keep synthetic baseline. |

Recheck logs under results/audit. regression4.log passed 775 tests and regression-tools4.log passed 29, including three stress and three fruit tests. No physical hardware was commanded.

## Collision scene and contact validation

Two red pilot attempts on validation-02 exceeded the 150 ms scene freshness bound at closure (164 and 168 ms). Both ended in HOLD. Importing SciPy Rotation alone took 391 ms. Moved imports to module startup in camera_scene.py and sort_core.py. Suppressed telemetry on the stationary permission handshake. Rebuilt sorting_control and passed 775 tests (audit/regression-03.log). All live evidence was regenerated under results/validation-03. Six stationary and seven moving cases passed. The first green handoff exceeded the delivery and gap budgets (96 and 100 ms). Retained the failed report and reran against the checked gate. Both handoffs passed on the latest attempts.

Physical preflight passed. Red and green contact pilots sorted into A and B with horizontal closure error 0.029 and 0.069 mm respectively. Both reset and finished HOLD with zero overlaps. The seeded M4 batch follows in audit/handoff-01.log. Recheck the latest report before using the results.

## Regenerated evidence after inbound direction and cleanup changes

* validation-03 passed the 10-case M4 gate, M5A through E and five M5F trials. The sixth stopped during inspection. A deferred image-write error masked the original exception. Cleanup now waits for a terminal action after verified HOLD and the runner preserves the original error.
* validation-04 rebuilt 15 packages, verified signed transport, passed 777 repository tests and passed the latest six stationary, seven moving, two handoff and two physical pilots. The 10-case M4 gate passed. Retained all earlier timing, discovery and controller startup failures. The first M5D suite failed discovery. selector-01 exceeded its right-view correction region. M5D now uses the same bounded pose calibration as M5E. selector-02 passed the left, right and late proposals and both grasp pilots.
* M6A simulation validated. selector-02/m5f failed at case 4 on 60 ms camera delivery. m5f-03 passed 11/11 using taskset and the temporary performance profile. Added a bounded discovery prerequisite in run_episode.py after an inbound trial failed to discover a node. m5f-04 passed 11/11 on the revised runner. Five correct sorts, six exits, no overlap, all resets. Mean sort RMS 0.3176 mm, physical closure 0.0991 mm, interception 7.161 s.
* Inbound experiment in tools/control_comparison/inbound.py, conveyor_plugin.cpp, conveyor_transport.hpp, signed exit checks in m4c_core, camera_sort, camera_pickup and batch_core. inbound-01 failed camera timing. inbound-02 passed all three green trials before the discovery failure. inbound-03 passed 6/6 in one run. All three modes sorted red to A and green to B with sustained negative velocity until grip. This experiment uses clear color cues.
* M6B and M6D simulation validated. selector-02/development-01 passed 33/33. Five sorts and six verified exits per mode, no misses, wrong bins or overlaps. Mean per-sort RMS in mm was 0.3301 baseline, 0.3115 predictive, 0.3021 recovery. Mean closure errors were 0.0398, 0.0766 and 0.0705 respectively. No overall superiority claim. M6C safety checks and nominal execution passed. No live reacquisition was triggered. Bounded resumption and timeout have only synthetic evidence.
* M7A first held-out trial series held-out-01 passed 6, failed 1, left 26 unexecuted after 548 ms wall feedback age. held-out-02 passed 7, failed 1, left 25 unexecuted after 204 ms joint stamp lag. Both stopped with verified HOLD, pause and no overlap. Do not pool attempts or tune against these appearances.
* E1 tools/produce uses Poly Haven and YCB meshes. Verified unchanged mass, joint limits, inertia and home state in MuJoCo. All four produce tests passed. On 180 labeled photos, 167 joint labels correct and 5 wrong among 148 accepted. Only 6/9 rendered views ranked the type correctly. Confidence passed on 2/9. Ripeness of the three scanned instances is unverified. Keep the condition head offline.

## Release decision on 19 December

M7A blocked. held-out-03 stopped after 2 passes on 162 ms joint stamp lag. held-out-04 stopped after 4 passes on 68 ms camera delivery. Neither used retuned settings. Supplemental coverage under selector-02/supplement-01 to -03 retained every original held-out-01 row. Cases 8 and 12 failed on joint lag and camera admission respectively. Case 13 lost Servo input during physical transfer, triggering a gate stop at simulation time 164.908 s. The controller had authorized closure and confirmed lift. The independent evaluator did not certify placement or reset. Paused HOLD and zero overlaps were verified. The host showed intermittent competing CPU demand, including load averages over 25 on a 16-core host. This does not establish a single cause. Total first-series coverage with supplements is 9 passes, 4 failures and 20 unexecuted. No further supplemental continuation is eligible after a transfer failure. Collect a new full replication with a dedicated low-load host. Avoid tuning on held-out results.

M7B partial. See tools/release/report.py, docs/measured-results.json, docs/comparison.png, docs/CONTROL_COMPARISON.md and scripts/jazzy. Regression-final logs cover 777 repository and 36 tool tests. The additional release stop-proof test passed separately. The clean-machine build, live successful recovery, independent multi-instance fruit validation and release gate remain open. No VLA or hardware deployment. A local patch is prepared for review without pushing.

## E2 · Three-bin simulated produce sorting

Implemented and simulation validated for a single physical tray per session. Added tools/live_produce and docs/produce/inbound.mp4. The scripted approach uses calibrated RGB handle and appearance observations, a continuous inbound traction command, inverse kinematics and bilateral handle contact. Bins A, B and C receive ripe, raw and rotten respectively. No controller or asset in the validated ROS scenes was replaced.

* Results under results/live/check02 and docs/produce/live-results.json. All nine expected fruit-condition pairs passed the same detection, reach, physical lift, release, support and settling checks. Travel was 186.3 mm before the grasp. Seed 0 templates, seed 129 tests, shared scan identities. Viewer trial results/live/viewer01 passed with a rotten banana placed in C. The recording uses results/live/video01.
* results/audit/followup-tests.log records 777 repository tests and 14 selected tool tests passing. The interactive test used the desktop viewer and the full matrix used offscreen rendering.
* Limitations include synthetic peel changes, no distinct test specimens and a separate in-process controller. Next evaluate new scan instances and uncertain views before proposing ROS condition routing. Real fruit performance remains unknown.

## M7A timing investigation and replication

* 05 used separate CPU sets and lost its parent runner after three passes. The fourth episode independently reported Hand TF age. No complete batch summary exists. Managed runs now survive terminal closure.
* 06 stopped at startup on the finger-open guard. 07 passed one case before a 54 ms delivery. 08 disabled the viewer and passed two before a 74 ms delivery. The traced draw-to-pixels interval alone took 56.47 ms. Kept all appearance, timing and contact gates fixed.
* 09 used a 60-second low-load window, CPU affinity, temporary performance profile and headless simulation. Fifteen consecutive passes with six correct physical sorts and nine exits. Episode 16 encountered a system suspend at 01:54:15 and stale feedback on resume at 11:11:30. Gate FAULT, no certified HOLD, placement or reset. No continuation of that run. Audited completed reports via tools/release/report.py. See docs/measured-results.json.
* Added the GNOME power wrapper for a fresh replication. Three new scheduling tests pass. See docs/CONTROL_COMPARISON.md for commands. Release requires 33/33 under a single frozen plan.
* The next replication waited ten minutes for mains and timed out before creating a plan. The laptop was discharging with insufficient energy for a full run. GNOME accepted and released the idle inhibitor in a standalone smoke test. A full powered run remains pending.

## M7A · Full held-out comparison passed

Run 14 on 19 December 2026 completed 33/33 episodes in 6,320.6 seconds on one frozen plan. Each mode sorted five trays and verified six exits. No misses, forced teardown, incorrect bins or command overlaps. Every trial ended in HOLD and reset. The maximum overhead delivery age was 32 ms. No recovery was triggered. See STATUS.md for mean tracking and closure errors.

* Attempt 11 stopped after four passes when Servo lacked collision fixtures. Attempt 12 passed fifteen before the gate detected a missing Servo publisher and paused startup. Attempt 13 passed ten before a startup wall timeout. None were pooled with run 14.
* tools/control_comparison/held_out.launch.py staggers the command gate, localizer and filter by 2.5 seconds. The launch argument is a nonempty string for either viewer setting, so both modes receive this discovery window. Only headless mode was benchmarked in run 14. The service used Cyclone DDS, AC power and a quiet host. The acceptance rules were unchanged.
* M7B evidence archived in docs/held-out-14.json, docs/measured-results.json and docs/comparison.png. tools/release/verify_held_out.py verified 75 inputs and 33 reports. Repeated export matched byte for byte. The regression log results/audit/held-out-14-tests.log covers 777 repository tests and 17 tool tests. Local raw files remain in results/selector-02/held-out-14. See docs/CONTROL_COMPARISON.md for commands.
* Outstanding independent work includes clean-machine replication, live recovery activation and generalization to distinct fruit specimens.

## M6C · Live recovery and safe stop

Simulation validated with two dedicated ROS runs. tools/ros_trials/trial.py and recovery.py injected a short subscriber interruption. results/brake01 verified a single zero twist at 96 ms capture age, resumption after 20 ms simulation and 19.46 ms wall time, a 36 ms fresh observation, A placement, reset and exclusive HOLD. tools/ros_trials/stop_trial.py and outage.py sustained the fault. results/outage01 recorded the required failed episode at the existing route freshness guard, no finger contact across 10,471 physical samples, paused HOLD and no overlap. See docs/recovery for commands and report hashes. Neither trial changes the 33-case benchmark.

## E3 · Live three-bin ROS 2 integration

Simulation validated with the original Panda, signed conveyor, overhead tracking, wrist camera, planning, Servo, ownership gate, measured physical contacts and episode reset. The tools/ros_trials overlay and source changes to sorting_control, sorting_perception and sorting_simulation add the third station bin, ROS launch, nine-way wrist RGB matching, physical force monitoring and all-other-bin checks. See docs/ros-produce for commands, attribution, actual wrist frames and verified records.

* station01 detected the rotten banana and selected C. Transfer exceeded 3 mm physical slip during lowering. Paused HOLD was verified. C now uses 65 mm maximum waypoint spacing to reduce loaded handoffs. station02 passed with 2.377 mm peak slip. Original collision, speed, slip, timing and contact checks remain.
* station03 passed all nine combinations in a fresh headless ROS run. Three placements per destination. Peak slip 2.417 mm, maximum overhead delivery 24 ms, 188–192 settled samples per tray, zero ownership overlaps, all HOLD and reset checks passed. tools/release/verify_produce.py replayed the nine stored crops and verified input, case and episode hashes.
* The isolated build completed all three packages. results/audit/station03-tests.log records 777 repository and 20 tool tests passing. The original two-bin conveyor physics check passed with the rebuilt monitor. Replaying all 33 archived held-out episodes through the audit produced a byte-identical record. These are separate tests from the nine new placements.
* Further work requires independent fruit specimens and real condition labels. The present classifier uses synthetic condition variants on three scanned meshes. No physical hardware was controlled.
* station04 passed a separate visible ROS viewer trial with a ripe apple, 194.7 mm inbound travel, 1.752 mm peak slip and 5.1012 N support on A. The final regression log results/audit/station04-tests.log records 779 repository and 20 tool tests passing, including third-floor permission isolation. A second matrix audit matched all exported frames and the JSON record byte for byte.
