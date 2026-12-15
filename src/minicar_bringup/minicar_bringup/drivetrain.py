"""Drivetrain node: /cmd_vel -> wheel velocities through the HAL; publishes wheel states.

  sub /cmd_vel        geometry_msgs/Twist (from the safety filter only)
  pub /wheel_states   sensor_msgs/JointState position = wheel angle [rad], velocity [rad/s]

Parameters: backend (sim | serial), port, baud, cmd_timeout (s), rate (Hz).
A second watchdog lives here: if /cmd_vel goes quiet for ``cmd_timeout``,
the motors are stopped even if the safety node itself died.
"""
from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from minicar_core.diffdrive import twist_to_wheels
from minicar_core.hal import DrivetrainBackend, SerialDrivetrain, WheelState
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .ros_utils import resolve_profile, spin, stamp_to_s


class SimDrivetrainBackend(DrivetrainBackend):
    """Speaks to sim_world over /sim/* topics, as the serial backend would speak to the PCB."""

    def __init__(self, node: Node):
        self.node = node
        self.pub = node.create_publisher(JointState, "/sim/wheel_cmd", 10)
        self.state: WheelState | None = None
        node.create_subscription(JointState, "/sim/wheel_ticks", self._on_ticks, 10)

    def _on_ticks(self, m: JointState):
        if len(m.position) >= 2:
            self.state = WheelState(int(m.position[0]), int(m.position[1]), stamp_to_s(m.header.stamp))

    def set_wheel_velocities(self, left_rad_s, right_rad_s):
        js = JointState()
        js.header.stamp = self.node.get_clock().now().to_msg()
        js.velocity = [float(left_rad_s), float(right_rad_s)]
        self.pub.publish(js)

    def read_state(self):
        return self.state

    def stop(self):
        self.set_wheel_velocities(0.0, 0.0)


class Drivetrain(Node):
    def __init__(self):
        super().__init__("drivetrain")
        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        backend = self.declare_parameter("backend", "sim").value
        port = self.declare_parameter("port", "/dev/ttyUSB0").value
        baud = self.declare_parameter("baud", 115200).value
        self.cmd_timeout = self.declare_parameter("cmd_timeout", 0.5).value
        rate = self.declare_parameter("rate", 50.0).value
        if backend == "sim":
            self.backend: DrivetrainBackend = SimDrivetrainBackend(self)
        elif backend == "serial":
            self.backend = SerialDrivetrain(port=port, baud=baud)
        else:
            raise ValueError(f"unknown drivetrain backend {backend!r}")
        self.p = self.profile.drivetrain
        self.cmd = (0.0, 0.0)
        self.cmd_t = None
        self.pub = self.create_publisher(JointState, "/wheel_states", 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.create_timer(1.0 / rate, self._tick)
        self._last = None
        self.get_logger().info(f"drivetrain backend={backend}")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, m: Twist):
        v, w = m.linear.x, m.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            v, w = 0.0, 0.0
        self.cmd = (v, w)
        self.cmd_t = self._now()

    def _tick(self):
        if self.cmd_t is None or self._now() - self.cmd_t > self.cmd_timeout:
            self.backend.stop()
        else:
            wl, wr = twist_to_wheels(*self.cmd, self.p)
            lim = self.p.max_wheel_speed
            self.backend.set_wheel_velocities(max(-lim, min(lim, wl)), max(-lim, min(lim, wr)))
        st = self.backend.read_state()
        if st is None:
            return
        k = self.p.rad_per_tick
        pos = (st.ticks_left * k, st.ticks_right * k)
        vel = (0.0, 0.0)
        if self._last is not None and st.stamp > self._last[2]:
            dt = st.stamp - self._last[2]
            vel = ((pos[0] - self._last[0]) / dt, (pos[1] - self._last[1]) / dt)
        self._last = (pos[0], pos[1], st.stamp)
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ["left_wheel_joint", "right_wheel_joint"]
        js.position = [float(pos[0]), float(pos[1])]
        js.velocity = [float(vel[0]), float(vel[1])]
        self.pub.publish(js)

    def destroy_node(self):
        # Stop the motors on shutdown. The sim backend publishes over ROS, which
        # may already be shut down; a real (serial) backend does not need ROS.
        try:
            self.backend.stop()
        except Exception:  # noqa: BLE001
            pass
        super().destroy_node()


def main():
    rclpy.init()
    spin(Drivetrain())


if __name__ == "__main__":
    main()
