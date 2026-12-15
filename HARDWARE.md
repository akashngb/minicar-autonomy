# Hardware: what is stubbed and what I need from you

The repository did not contain the car's drivetrain control code, so the real
drivetrain backend (`SerialDrivetrain` in `src/minicar_core/minicar_core/hal.py`)
is a stub. It raises `NotConfiguredError` with a pointer here. Everything else
(camera, perception, calibration, control, safety, trials) runs on the real car
once the items below are supplied.

## The interface the drivetrain must satisfy

```python
class DrivetrainBackend:
    def set_wheel_velocities(self, left_rad_s: float, right_rad_s: float) -> None
        # wheel angular velocity, + = this wheel drives the car forward
    def read_state(self) -> WheelState | None
        # cumulative encoder ticks (left, right), + = forward; host receive time; battery V; fault flags
    def stop(self) -> None
        # immediate zero, idempotent
```

The drivetrain node calls these at 50 Hz, converts `/cmd_vel` with the
nominal wheel radius and track width, and stops the motors itself if
`/cmd_vel` is silent for 0.5 s. That is a second watchdog behind the
safety filter's 0.25 s timeout.

## What I need from you

1. **The drivetrain code or protocol.** Either the existing firmware/host
   code, or a description of:
   - transport (UART/USB-CDC/CAN), port name, baud rate;
   - command frame: start bytes, field order, types and units (rad/s? RPM?
     PWM/torque?), byte order, checksum;
   - feedback frame: what it reports (hall ticks? speed?), rate, rollover;
   - the firmware's own command timeout and what it does on timeout;
   - fault/status flags (over-current, under-voltage, hall error).
2. **Wheel geometry:** effective rolling radius (drive 5 m straight, divide
   by wheel revolutions) and track width (wheel contact centres; refine by
   spinning 10 turns in place and comparing the odometry heading).
3. **Encoders:** counts per wheel revolution and sign convention per side.
   Hoverboard hall sensors are usually 90 states/rev (15 pole pairs × 6); I
   assumed that.
4. **Limits:** the maximum safe wheel speed and acceleration for your motors
   and battery. `config/car.yaml` starts at 0.25 m/s and 0.4 m/s².
5. **Camera:** the device (`/dev/videoN`), resolution and frame rate, and a
   tape-measured mount position (x forward, y left, z up from the axle
   centre on the floor) and tilt. This is only the initial guess for the
   calibration.
6. **Tags:** the printed black-square size (measure the print) and the tag
   centre height above the floor. The camera-to-base calibration uses that
   height to fix the camera height, which planar motion cannot observe.

## Where each value goes

| item | file / key |
|---|---|
| protocol | implement `_encode_command`, `_decode_feedback`, `set_wheel_velocities`, `read_state`, `stop` in `SerialDrivetrain` (`hal.py`) |
| wheel radius, track width, ticks/rev, max wheel speed | `src/minicar_bringup/config/car.yaml` → `drivetrain` |
| safety limits | `car.yaml` → `safety` (keep `track_width` equal to the drivetrain's) |
| intrinsics | `scripts/calibrate_camera.py` → `camera.yaml`, then `car.yaml` → `camera.calibration_file` |
| extrinsics | `scripts/calibrate_extrinsics.py` → paste `extrinsics` into `car.yaml` |
| tag size / height | `car.yaml` → `tags` |

After editing `car.yaml`, rebuild (`colcon build`) or launch with an
absolute `profile:=/path/to/car.yaml`.

## Bring-up checklist (wheels off the ground first)

1. `ros2 launch minicar_bringup robot.launch.py`, then send
   `ros2 topic pub -r 20 /proposal/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1}}"`.
   Both wheels must turn forward, and `/wheel_states` positions must increase.
   Stop publishing: the wheels must stop within 0.25 s (safety timeout).
2. `ros2 topic pub --once /safety/estop std_msgs/msg/Bool "{data: true}"`
   must stop the wheels immediately. `ros2 service call /safety/reset std_srvs/srv/Trigger` clears it.
3. Rotate one wheel by hand one turn: `/wheel_states` must change by 2π.
4. Hold the car 1 m from the tag: `/tags/range` should read about 1 m.
