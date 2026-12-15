# minicar-autonomy

A ROS 2 (Jazzy) autonomy stack for a hand-built differential-drive car (two
hoverboard hub motors, a custom motor PCB, one onboard camera). The car finds an
AprilTag, works out where it is relative to the tag, and drives to a target pose
expressed relative to that tag, such as "stop 50 cm in front of the tag, facing
it", within a configurable tolerance. A learned policy can propose the driving
commands. A separate safety filter, written in C++, sits between any proposer and
the wheels and enforces speed, acceleration, timeout, e-stop and standoff limits
that the policy cannot bypass.

> **Status.** Everything runs end to end **in simulation**, from a clean checkout,
> with CI. The real-car drivetrain backend is a **stub**: the motor-control code
> was not in this repository. [HARDWARE.md](HARDWARE.md) lists what is needed.
> **All numbers below are simulation results.** The real-car results table is
> empty until the trial runner fills it on the car.

![Simulated approaches and final errors](docs/sim_trials.png)

## Why this is harder than it looks

* **The pose estimate gets worse with distance, and the error is mostly angular.**
  A 12 cm tag at 2 m covers about 27 pixels. Its rotation estimate is off by
  8–10° (median), because of the planar-pose ambiguity that every square-marker
  pose solver faces. A goal 0.5 m in front of the tag inherits that error as
  several centimetres of lateral error. The localiser therefore weights each
  sighting by expected variance (∝ d²), gates outliers such as ambiguity flips,
  and keeps the tag pose anchored in the odometry frame. The controller can then
  keep tracking the goal when the tag leaves the image.
* **Camera-to-base calibration is degenerate for a car.** Classic hand-eye
  calibration (AX = XB) needs rotations about two different axes. A car on a
  floor only turns about the vertical axis, so the camera height is unobservable.
  On the same planar data, OpenCV's Park solver returns NaN and Tsai's is off by
  about 0.5 m (table below). The solver here jointly estimates the camera mount
  and the tag pose (AX = YB) by bundle adjustment over tag-corner reprojection,
  with odometry factors between stations. It fixes the unobservable direction with
  one tape measurement: the tag height.
* **Cheap drivetrains do not do what you command.** The simulator gives the
  motors a deadband, a first-order lag, wheel slip and a mismatch between true
  and nominal geometry, so odometry drifts as it would on the real car. The
  deadband is visible in the results: the car tends to stop a few millimetres
  short, because the final creep is below the motors' stall speed.
* **A learned policy must not be trusted with the wheels.** The safety filter is
  a separate process and the only publisher on `/cmd_vel`; a launch test checks
  this. It is property-tested against arbitrary and adversarial command streams,
  including NaN, inf, 1e9 and bang-bang commands, and a policy fed garbage
  observations. The C++ node and the Python copy used in batch simulation are
  checked against each other bit for bit.

## Architecture

```mermaid
flowchart LR
  subgraph HAL["hardware abstraction (backend: sim | real)"]
    CAM["camera<br/>sim renderer | V4L2"]
    DT["drivetrain<br/>sim | serial (stub)"]
  end
  CAM -- /camera/image_raw --> LOC["tag_localizer<br/>detect + IPPE pose<br/>tag anchor in odom (Kalman)"]
  DT -- /wheel_states --> ODO["odometry"]
  ODO -- /odom, TF --> LOC
  ODO -- /odom --> D2P
  LOC -- /tags/tag_k/ground_in_odom --> D2P["drive_to_pose<br/>(DriveToTag action)<br/>controller | learned policy"]
  D2P -- "/proposal/cmd_vel (untrusted)" --> SAF["safety_filter (C++)<br/>speed · wheel · accel · timeout<br/>e-stop latch · standoff · NaN"]
  LOC -- /tags/range --> SAF
  SAF -- "/cmd_vel (only publisher)" --> DT
  TR["trial_runner"] -- goals --> D2P
  SIM["sim_world<br/>(physics, ground truth)"] -. /sim/* .- HAL
```

| package | language | what it holds |
|---|---|---|
| [`minicar_core`](src/minicar_core/minicar_core) | Python | All the algorithms, ROS-free: SE(2)/SE(3), camera model, renderer, tag pose, intrinsic and camera-to-base calibration, odometry, simulator, controller, localiser, safety filter (Python copy), policy (NumPy inference, PyTorch training), trial metrics |
| [`minicar_safety`](src/minicar_safety) | C++ | Header-only `SafetyFilter`, the `safety_filter_node`, a replay CLI, gtests, C++/Python parity test |
| [`minicar_interfaces`](src/minicar_interfaces) | IDL | `DriveToTag.action` |
| [`minicar_bringup`](src/minicar_bringup) | Python | Nodes (sim_world, drivetrain, camera, odometry, tag_localizer, drive_to_pose, trial_runner, calib_capture), launch files, car profiles, launch_testing |

Design notes, interfaces and the test plan are in [DESIGN.md](DESIGN.md).

**Goal frame.** Each tag *k* defines `tag_k_ground`: the tag centre projected
onto the floor, x pointing out of the printed face, z up. A goal is `(x, y, yaw)`
in that frame. `(0.5, 0, π)` means 0.5 m in front of the tag, facing it.

**Controller.** A polar-coordinate posture controller (ρ, α, β), which reverses
when the goal is behind. Inside the position tolerance it switches to turning in
place to the final heading. It finishes after both errors stay inside tolerance
for 0.3 s.

**Learned policy.** A goal-conditioned MLP (7 inputs → 64 → 64 → 2, tanh)
mapping the goal in the robot frame plus measured velocity to `(v, ω)`. It is
behaviour-cloned from the controller with DAgger under randomised motor lag,
deadband, slip and geometry, in 45 s on a CPU. At runtime it is pure NumPy
(24 KB of weights), so the car does not need PyTorch. It sees only true-state
inputs in training and is evaluated through the full rendered-camera loop. It
fills the same `propose(observation) → (v, ω)` slot that a larger
vision-language-action model would use, and is held to the same safety floor.

## Results

### Simulation

<!-- SIM_RESULTS:BEGIN -->
**Drive-to-pose, simulation.** Goal (0.5 m, 0, 180°) in the tag ground frame; tolerance 20 mm / 2°. Start 0.9–1.8 m from the tag, ±0.45 m lateral, heading ±20° off the tag bearing. Error = simulator ground truth vs goal after the car stops. "Declared" = the stack's own goal check; "true" = ground truth inside the tolerance.

| run (simulation) | N | declared reached | true within tol. | position error mm (median / p95 / max) | heading error ° (median / p95 / max) | reproduce |
|---|---|---|---|---|---|---|
| batch sim, analytic controller | 100 | 100% | 98% | 5.2 / 15.1 / 15.8 | 0.71 / 1.74 / 2.12 | `python3 scripts/run_sim_trials.py --mode controller --n 100 --seed 0` |
| batch sim, learned policy | 100 | 100% | 97% | 2.1 / 15.6 / 18.0 | 0.64 / 1.53 / 2.18 | `python3 scripts/run_sim_trials.py --mode policy --n 100 --seed 0` |
| ROS 2 graph, analytic controller | 20 | 100% | 100% | 4.8 / 11.6 / 14.6 | 0.70 / 1.55 / 1.77 | `scripts/run_ros_sim_trials.sh 20 controller 0` |
| ROS 2 graph, learned policy | 20 | 100% | 100% | 2.3 / 14.5 / 15.3 | 0.68 / 1.43 / 1.98 | `scripts/run_ros_sim_trials.sh 20 policy 0` |
| batch sim, controller, extrinsics off by 10 mm / 0.5° | 100 | 100% | 95% | 4.9 / 7.8 / 9.2 | 0.72 / 1.90 / 2.37 | `python3 scripts/run_sim_trials.py --mode controller --n 100 --seed 0 --extrinsics-error 10,0.5 --tag ext_err` |

**AprilTag 6-DoF pose, simulation** (0.12 m tag36h11, 640×480, 70° HFOV, distortion, noise; 60 random views per bin) — `python3 scripts/eval_tag_pose.py`

| camera–tag distance | detected | translation error mm (median / p95) | rotation error ° (median / p95) |
|---|---|---|---|
| 0.3–0.6 m | 59/60 | 1.4 / 2.0 | 0.35 / 1.05 |
| 0.6–1.0 m | 60/60 | 3.2 / 6.5 | 0.77 / 3.13 |
| 1.0–1.5 m | 60/60 | 10.5 / 18.1 | 1.97 / 10.37 |
| 1.5–2.0 m | 60/60 | 27.0 / 49.3 | 7.90 / 16.59 |
| 2.0–2.5 m | 60/60 | 46.8 / 72.3 | 10.30 / 19.88 |

**Calibration, simulation** (synthetic data with known ground truth)

| quantity | result | reproduce |
|---|---|---|
| intrinsics: mean abs. error fx / fy / cx / cy (5 runs × 25 views; fx = 457.0 px) | 1.27 / 1.28 / 1.32 / 0.29 px; reprojection RMS 0.14 px | `python3 scripts/eval_intrinsics.py` |
| camera→base, bundle adjustment (20 runs × 20 stations, odometry noise 3 mm / 0.3° per move): error median / p95 | 11.8 / 21.0 mm, 0.30 / 1.30° | `python3 scripts/eval_handeye.py` |
| camera→base, **reported residual**: tag-corner reprojection RMS (median / p95); station consistency | 0.16 / 0.20 px; 3.2 mm | same |
| camera→base, same solver with odometry taken as exact | 47.6 / 161.0 mm | same |
| classic AX=XB (OpenCV) on the same planar data: Park / Tsai | Park: NaN in 20/20 runs; Tsai: 493.4 mm, 91.3° median (degenerate) | same |

**Safety floor.** 2000 fuzzed command streams (800,000 ticks: uniform, huge, NaN/inf, bang-bang, and the learned policy fed garbage observations), with random e-stops and standoff ranges: **0 limit violations** (speed 0, wheel 0, accel 0, brake 0, estop 0, standoff 0, non_finite 0). `python3 scripts/eval_safety.py`

_Generated by `python3 scripts/update_readme.py` from `results/sim/` on 2026-12-15. All numbers in this block are simulation results._
<!-- SIM_RESULTS:END -->

**What these numbers mean.**
* Every miss is a heading error at most 0.4° over the 2° tolerance (0.2° without injected extrinsics error), while the
  stack's own estimate said it was inside. That is the perception floor: the
  tag-based heading estimate is good to a few tenths of a degree at 0.4 m.
* The along-heading bias (the car stops a few mm short) comes from the motor
  deadband: the final correction is below the stall speed.
* Calibration error passes straight through to the result. With the stack's
  camera extrinsics off by 10 mm forward, the along-heading error shifts by
  about +9 mm (`results/sim/trials_*.csv`, column `along_err_mm`). Here it
  happens to cancel the deadband bias. On the car, the residuals reported by
  `calibrate_extrinsics.py` are what to watch.
* The camera-to-base error (about 12 mm) is limited by the simulated odometry
  noise between stations. The 1σ reported by the solver is a lower bound: it
  does not cover the trade-off between the camera's lateral offset and its yaw.

### Real car

<!-- REAL_RESULTS:BEGIN -->
| run (REAL CAR) | date | N | declared reached | measured position error mm (median / p95 / max) | measured heading error ° (median / p95 / max) | self-estimated position error mm (median / max) |
|---|---|---|---|---|---|---|
| _not yet run: see "Running the real-car trials"_ | | | | | | |

_This table is filled only by `scripts/update_readme.py --real <trials.csv>` from trial-runner output whose `source` is `real`._
<!-- REAL_RESULTS:END -->

## Running it

### Simulation, without ROS (any machine with Python ≥ 3.10)

```bash
pip install -r requirements.txt
python3 -m pytest                                           # core tests (~15 s)
python3 scripts/run_sim_trials.py --mode controller --n 100 # drive-to-pose trials
python3 scripts/run_sim_trials.py --mode policy --n 100
python3 scripts/eval_tag_pose.py && python3 scripts/eval_intrinsics.py
python3 scripts/eval_handeye.py && python3 scripts/eval_safety.py
python3 scripts/update_readme.py                            # regenerate the tables above
# retrain the policy (needs PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu)
python3 scripts/train_policy.py
```

### Simulation, full ROS 2 graph (Ubuntu 24.04 + ROS 2 Jazzy, or the Docker image)

```bash
docker build -t minicar -f docker/Dockerfile .              # optional: ROS Jazzy + deps
docker run --rm -it -v $PWD:/ws/src/minicar-autonomy -w /ws minicar bash

source /opt/ros/jazzy/setup.bash
colcon build && source install/setup.bash
colcon test && colcon test-result --verbose                 # gtest, pytest, launch_testing
ros2 launch minicar_bringup sim.launch.py mode:=policy      # whole stack against the simulator
ros2 action send_goal /drive_to_tag minicar_interfaces/action/DriveToTag \
  "{tag_id: 0, x: 0.5, y: 0.0, yaw: 3.14159, mode: policy}" --feedback
ros2 launch minicar_bringup trials.launch.py n_trials:=20 mode:=controller   # N trials, one command
src/minicar-autonomy/scripts/run_ros_sim_trials.sh 20 policy                 # same, into results/sim/
```

### Running the real-car trials

1. **Hardware.** Supply the items in [HARDWARE.md](HARDWARE.md), implement
   `SerialDrivetrain`, and fill in `src/minicar_bringup/config/car.yaml`. Then
   run the bring-up checklist at the end of HARDWARE.md with the wheels off the
   ground.
2. **Print targets** at 100 % scale and measure them:
   `python3 scripts/make_targets.py tag --id 0 --size-mm 120` and
   `python3 scripts/make_targets.py board`. Mount the tag flat on a wall, measure
   its centre height, and put the size and height in `car.yaml → tags`.
3. **Intrinsics.** With `robot.launch.py` running:
   `ros2 run minicar_bringup calib_capture --ros-args -p mode:=images -p out_dir:=calib_imgs`,
   then capture 20–30 board views (tilted, near the image corners).
   Run `python3 scripts/calibrate_camera.py calib_imgs --square 0.025 --out src/minicar_bringup/config/camera.yaml`
   and set `camera: {calibration_file: camera.yaml}`. Aim for RMS < 0.5 px.
4. **Camera-to-base.** Tape-measure the camera mount into `car.yaml → extrinsics`
   as the initial guess. Run
   `ros2 run minicar_bringup calib_capture --ros-args -p mode:=stations -p out_dir:=calib_st`
   and record 15–25 stationary stations 0.6–1.3 m from the tag, varying lateral
   offset and heading, with the tag in view. Drive between stations (by teleop,
   or `ros2 topic pub /proposal/cmd_vel …`); do not carry the car. Then run
   `python3 scripts/calibrate_extrinsics.py calib_st/stations.yaml --profile src/minicar_bringup/config/car.yaml`,
   check that the residual is < 1 px, and paste the `extrinsics` block into
   `car.yaml`. Rebuild.
5. **Mark the goal.** Put tape on the floor at the goal pose: 0.5 m from the
   wall along the tag's normal, under the axle centre. Add a heading line.
6. **Run the trials (one command):**
   ```bash
   scripts/run_real_trials.sh --n 10 --mode controller --placement auto --measure manual
   ```
   The car drives itself to a random start, then to the goal. After each trial
   you are prompted for the tape-measured along, lateral and heading error
   (press Enter to skip). `--placement manual` waits for you to place the car
   instead. `--measure none` logs only the stack's own estimate. Without a
   terminal, use
   `ros2 launch minicar_bringup trials.launch.py backend:=real profile:=car.yaml`.
   Ctrl-C e-stops the car.
7. **Publish the numbers:**
   `python3 scripts/update_readme.py --real trials_out/<run>/trials.csv`.
   This copies the CSV to `results/real/` and fills the real-car table. It
   refuses files whose rows are not marked `source=real`.

The trial CSV holds, per run: success and reason, duration, start pose, the
stack's self-estimated error (along, lateral, heading), the operator-measured
error, and (simulation only) ground-truth error.

## Tests and CI

`.github/workflows/ci.yml` runs two jobs on every push:
* **core:** Python 3.12, `pytest` over `minicar_core`. This includes
  property-based safety tests (hypothesis), synthetic perception and
  calibration tests with known ground truth, closed-loop episodes, and the
  NumPy/PyTorch policy parity test.
* **ros:** `ros:jazzy-ros-base` container, `colcon build && colcon test`. This
  covers the C++ gtests, the C++/Python safety parity test, and a
  launch_testing test of the whole simulated stack: topics live, single
  `/cmd_vel` publisher, DriveToTag reaches the goal against ground truth, and
  the e-stop overrides proposals.

## Limitations

* **No real-car numbers yet.** The serial drivetrain is a stub, and every value
  in `car.yaml` is a placeholder until measured.
* **The simulator is 2D with a pinhole renderer.** There is no lighting model,
  motion blur, rolling shutter, occlusion, floor texture or wheel-terrain
  physics. The drivetrain imperfections are plausible guesses, not identified
  from the car. Expect the real car to do worse until it is tuned.
* **Simulation calibration is perfect unless stated.** The trial tables use the
  true extrinsics, except for the one perturbed row.
* **One tag at a time** drives the goal. Multiple tags are each localised, but
  not fused.
* **The safety floor only knows about the tag.** The standoff applies to the
  tag's range. There is no general obstacle sensing.
* **The policy is a small MLP imitating a controller.** It does not see images
  and is not expected to beat its teacher. It exists to exercise the
  propose → safety-floor architecture with a real learned model.
* **Timing.** In the ROS graph the camera is stamped at publish time; on the real
  car the V4L2 latency (a few frames) is not yet compensated.

## Repository map

```
DESIGN.md            design, interfaces, test and measurement plan (written first)
HARDWARE.md          what is stubbed and what is needed from the car
src/minicar_core     algorithms + tests (pytest)
src/minicar_safety   C++ safety filter node + gtests + parity test
src/minicar_bringup  ROS nodes, launch files, configs, launch_testing
scripts/             every result in this README comes from a script here
results/sim          simulation outputs (JSON/CSV) used by update_readme.py
results/real         real-car trial CSVs (empty until run on the car)
```
