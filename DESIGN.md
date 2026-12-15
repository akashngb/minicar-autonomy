# minicar-autonomy — design

Status: Phase 0 design, written before implementation. Sections marked
**[to confirm on car]** depend on measurements only the owner can make.

## 1. Scope

A ROS 2 (Jazzy) autonomy stack for a small differential-drive car (two
hoverboard hub motors on a custom PCB, one forward-facing camera) that:

1. brings up drivetrain, camera and odometry behind a hardware abstraction
   layer (HAL) with a simulated backend and a stubbed real backend;
2. calibrates the camera intrinsics and estimates the 6-DoF pose of AprilTags;
3. calibrates the camera-to-base transform (eye-in-hand) and reports a residual;
4. drives to a target pose expressed relative to a tag, within a configurable
   tolerance;
5. lets a learned policy propose velocity commands while a separate safety
   filter enforces speed, acceleration, timeout and stop limits that the policy
   cannot bypass;
6. runs N trials with one command and logs final pose error per run, in
   simulation and on the real car.

Out of scope: obstacle avoidance beyond a tag standoff distance, mapping, multi-
tag SLAM, a GPU or Gazebo dependency, the real firmware protocol (unknown: the
drivetrain code is not in this repository, see §8).

## 2. Constraints that shape the design

* **No access to the car.** Everything is built against interfaces, a
  simulator and synthetic data with known ground truth. Real-car numbers are
  left empty and filled by the trial runner.
* **Sim must exercise the real perception code.** The simulator renders camera
  images of the tags and the detector runs on those pixels. It does not
  inject tag poses directly. Errors from pixel quantisation, blur, noise and
  pose ambiguity therefore show up in the simulated results.
* **Lightweight.** A 2D kinematic/dynamic sim with a pinhole renderer
  (OpenCV) instead of Gazebo: it runs headless in CI in seconds, and
  hundreds of trials take minutes on a laptop CPU.
* **Algorithms are ROS-free.** All maths lives in `minicar_core`, a plain
  Python package that also builds as an `ament_python` package. ROS nodes are
  thin wrappers around it. This keeps the algorithms unit-testable without
  ROS and lets the batch trial scripts run much faster than real time.
* **Safety floor in C++.** The final authority over wheel commands is a small
  C++ node (`minicar_safety`) with no dependency on the policy. A Python mirror
  of the same filter is used by the batch simulator, and a parity test checks
  that both produce the same output on random command streams.

## 3. Architecture

```
                 ┌──────────────────────────── proposer (untrusted) ───────────┐
 camera ─image─▶ tag_localizer ─tag pose─▶ drive_to_pose (action server)       │
   ▲                     │                   mode = controller | policy        │
   │                     │ tag range          │ /proposal/cmd_vel (Twist)      │
   │                     ▼                    ▼                                │
   │              ┌──────────────── safety_filter (C++, final authority) ─────┘
   │              │ clamps |v|,|ω|, wheel speed, accel; timeout → stop;
   │              │ e-stop latch; standoff stop near tag; NaN → stop
   │              ▼ /cmd_vel (only publisher)
   │          drivetrain (HAL)  ──wheel ticks──▶ odometry ─/odom, TF odom→base_link─▶
   │              │ backend: sim | serial(stub)
   └── backend: sim | v4l2
```

Frames (REP 103/105): `odom` → `base_link` (axle centre, x forward, z up) →
`camera_link` → `camera_optical` (z forward, x right, y down). Each tag *k*
has an optical-style frame `tag_k` (OpenCV/AprilTag convention: x right,
y up, z out of the tag face) and a planar **goal frame** `tag_k_ground`: the
projection of the tag centre onto the floor, x along the outward face normal
(horizontal), z up. Targets are `(x, y, yaw)` in `tag_k_ground`; e.g.
`(0.5, 0, π)` means "0.5 m in front of the tag, facing it".

### Localisation strategy: tag-anchored goal in odom

When the tag is visible, `T_odom_tag = T_odom_base(t) · T_base_cam · T_cam_tag(t)`.
The goal is converted to `odom` and smoothed over sightings (SE(2) running mean
with outlier gating). The controller then tracks the goal in `odom` using wheel
odometry at control rate. The tag can leave the field of view near the goal
without breaking the approach, and each new sighting corrects odometry drift.

### Packages

| package | language | contents |
|---|---|---|
| `minicar_core` | Python | geometry, camera model, tag renderer + detector + PnP, intrinsic and hand-eye calibration, diff-drive kinematics, simulator, drive-to-pose controller, localiser, safety filter (mirror), policy inference (NumPy), policy training (PyTorch, optional import), trial metrics |
| `minicar_interfaces` | IDL | `DriveToTag.action` |
| `minicar_safety` | C++ | header-only `SafetyFilter`, `safety_filter_node`, `safety_filter_replay` CLI, gtests |
| `minicar_bringup` | Python | nodes (sim_world, drivetrain, camera, odometry, tag_localizer, drive_to_pose, trial_runner, calibration capture), launch files, configs, launch_testing tests |

## 4. Interfaces

### Hardware abstraction (`minicar_core.hal`)

```python
class DrivetrainBackend(ABC):
    def set_wheel_velocities(self, left_rad_s: float, right_rad_s: float) -> None
    def read_state(self) -> WheelState   # cumulative ticks L/R, stamp, battery V, fault flags
    def stop(self) -> None               # immediate zero, must be idempotent
    def close(self) -> None

class CameraBackend(ABC):
    def read(self) -> tuple[np.ndarray, float] | None   # BGR8 image, stamp (s)
    def camera_model(self) -> CameraModel
```

Backends: `SimDrivetrain`, `SimCamera` (render from sim ground truth),
`SerialDrivetrain` (stub: interface, config and checklist, raises until the
owner supplies the protocol), `V4L2Camera` (OpenCV `VideoCapture`).

### ROS topics

| topic | type | producer → consumer |
|---|---|---|
| `/camera/image_raw`, `/camera/camera_info` | `sensor_msgs/Image`, `CameraInfo` | camera → tag_localizer |
| `/tags/detections` | `geometry_msgs/PoseArray` (camera_optical) | tag_localizer |
| `/tags/range` | `std_msgs/Float32` (closest tag, m; NaN when none) | tag_localizer → safety |
| `/wheel_states` | `sensor_msgs/JointState` (position = ticks→rad, velocity) | drivetrain → odometry |
| `/odom` + TF `odom→base_link` | `nav_msgs/Odometry` | odometry |
| `/proposal/cmd_vel` | `geometry_msgs/Twist` | drive_to_pose (controller or policy) → safety |
| `/cmd_vel` | `geometry_msgs/Twist` | **safety_filter only** → drivetrain |
| `/safety/estop` | `std_msgs/Bool` (true latches, false + `/safety/reset` clears) | anyone |
| `/sim/ground_truth` | `nav_msgs/Odometry` | sim_world → trial_runner |
| `/sim/reset` | `geometry_msgs/Pose2D`-equivalent `PoseStamped` | trial_runner → sim_world |
| action `/drive_to_tag` | `minicar_interfaces/DriveToTag` | trial_runner/CLI → drive_to_pose |

### Calibration files

* `camera.yaml`: ROS `camera_calibration_parsers` format (K, D, R, P).
* `extrinsics.yaml`: `base_link → camera_optical` (xyz + quaternion), plus
  calibration residuals and date.

## 5. Control and safety

**Controller.** Polar-coordinate posture controller (ρ, α, β) with
reverse-direction support, followed by an in-place rotation to the final
heading when ρ < tolerance. Commands are scaled to preserve curvature under
saturation. The goal is reached when position and yaw errors stay inside the
configured tolerances for a short dwell time.

**Policy.** A goal-conditioned MLP (inputs: goal in the robot frame and the
measured wheel velocities; outputs: `(v, ω)`), behaviour-cloned from the
controller with DAgger under randomised dynamics. It is trained with PyTorch
and exported to `.npz`. The runtime uses NumPy, so the car needs no PyTorch.
The same "goal reached" check stops it. It is a stand-in for a larger
vision-language-action policy behind the same interface (`propose(obs) -> (v, ω)`).

**Safety filter** (applied to every proposal, in this order):
1. non-finite input → treat as zero request;
2. e-stop latched → output exactly zero (no ramp), until explicitly reset;
3. no proposal for `timeout` s → target zero;
4. standoff: if the tag range is known and below `standoff_m`, forward `v` is clamped to ≤ 0;
5. clamp `|v| ≤ v_max`, `|ω| ≤ ω_max`, and per-wheel `|v ± ω·b/2| ≤ wheel_max`
   (curvature-preserving scale);
6. rate limit `|Δv| ≤ a_max·dt`, `|Δω| ≤ α_max·dt` (braking towards zero may
   use `a_brake ≥ a_max`).

Properties tested directly (property-based, random and adversarial streams):
bounds always hold; e-stop gives zero on the next tick; a timeout reaches zero
within `timeout + v_max/a_brake`; standoff is never violated; only the safety
node publishes `/cmd_vel` in the launched graph.

## 6. Test plan

| level | what | tool |
|---|---|---|
| unit | SE(3)/SE(2) maths, projection, odometry integration, controller convergence, safety properties, policy NumPy/PyTorch parity | pytest + hypothesis |
| synthetic perception | intrinsics recovered from rendered checkerboards with known K/D; tag pose vs ground truth over distance/angle | pytest |
| synthetic hand-eye | known `T_base_cam` recovered from rendered stations with odometry noise; planar-motion degeneracy demonstrated | pytest |
| closed loop (core) | full sim episodes: render → detect → localise → control → safety → dynamics | pytest |
| C++ | SafetyFilter gtests; Python/C++ parity on random streams | gtest, pytest |
| ROS integration | sim launch comes up; topics live; `/cmd_vel` has exactly one publisher; DriveToTag succeeds in sim within tolerance | launch_testing |
| CI | job 1: core tests on Python 3.12 (CPU PyTorch); job 2: `colcon build && colcon test` in `ros:jazzy` | GitHub Actions |

## 7. Measurement plan

All numbers come from scripts in `scripts/`. Each writes JSON to
`results/sim/`, and `scripts/update_readme.py` renders the README tables from
those files. **Every simulated number is labelled "simulation".**

1. Intrinsic calibration: error in fx, fy, cx, cy and RMS reprojection (px).
2. Tag pose: translation (mm) and rotation (deg) error, median/p95, binned by distance.
3. Hand-eye: recovered vs true `T_base_cam` (mm, deg) and residual (px, mm).
4. Drive-to-pose: N trials from random starts, per mode (controller, policy):
   final position error (mm) and heading error (deg) against simulator ground
   truth, as mean/median/p95/max, plus success rate within tolerance.
5. Safety floor: count of violated limits over M fuzzed streams (expected 0).
6. ROS end-to-end: a smaller N run through the real launch graph and the trial runner.

Real car: `ros2 launch minicar_bringup trials.launch.py backend:=real` writes
`trials.csv`. The car has no external ground truth, so each row records the
stack's own tag-based estimate of the final error and, if the operator enters
them at the prompt, tape-measured offsets. The README's real-results table is
marked and empty until `scripts/update_readme.py --real <csv>` fills it.

## 8. What the owner must supply [to confirm on car]

The drivetrain code is not in this repository, so `SerialDrivetrain` is a
stub. `HARDWARE.md` lists what is needed: the wire protocol (or the existing
control code), wheel radius, track width, encoder counts per revolution and
direction, motor limits, camera device and mounting, and tag size and
mounting height.
