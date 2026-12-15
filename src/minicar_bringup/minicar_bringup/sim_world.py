"""Simulated world: drivetrain physics and ground truth (the stand-in for the real car).

The drivetrain and camera nodes, with ``backend:=sim``, talk to this node
the way their real backends would talk to the motor PCB and the camera:

  sub /sim/wheel_cmd     sensor_msgs/JointState  velocity = [left, right] rad/s
  pub /sim/wheel_ticks   sensor_msgs/JointState  position = cumulative ticks [left, right]
  pub /sim/ground_truth  nav_msgs/Odometry       true base pose in `world`
  sub /sim/reset         geometry_msgs/PoseStamped teleport; frame `world` or `tag_<id>_ground`
"""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from minicar_core.sim import DiffDriveSim, SimParams
from minicar_core.transforms import T_to_se2, se2_to_T
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .ros_utils import quat_yaw, resolve_profile, spin, yaw_quat


class SimWorld(Node):
    def __init__(self):
        super().__init__("sim_world")
        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        rate = self.declare_parameter("rate", 100.0).value
        seed = self.declare_parameter("seed", 0).value
        sx = self.declare_parameter("start_x", 1.2).value
        sy = self.declare_parameter("start_y", 0.0).value
        syaw = self.declare_parameter("start_yaw_deg", 180.0).value
        self.start_tag = self.declare_parameter("start_tag", 0).value
        sp = SimParams(nominal=self.profile.drivetrain)
        self.sim = DiffDriveSim(sp, render=False, seed=seed, tags=list(self.profile.tags.values()))
        self.sim.reset(self._ground_to_world(self.start_tag, (sx, sy, math.radians(syaw))))
        self.pub_ticks = self.create_publisher(JointState, "/sim/wheel_ticks", 10)
        self.pub_gt = self.create_publisher(Odometry, "/sim/ground_truth", 10)
        self.create_subscription(JointState, "/sim/wheel_cmd", self._on_cmd, 10)
        self.create_subscription(PoseStamped, "/sim/reset", self._on_reset, 10)
        self._last = time.monotonic()
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f"sim world up ({len(self.profile.tags)} tags), start {self.sim.pose.round(3)}")

    def _ground_to_world(self, tag_id: int, pose):
        tag = self.profile.tags[tag_id]
        return T_to_se2(tag.T_world_ground() @ se2_to_T(pose))

    def _on_cmd(self, m: JointState):
        if len(m.velocity) >= 2:
            self.sim.set_wheel_command(float(m.velocity[0]), float(m.velocity[1]))

    def _on_reset(self, m: PoseStamped):
        pose = (m.pose.position.x, m.pose.position.y, quat_yaw(m.pose.orientation))
        frame = m.header.frame_id
        if frame.startswith("tag_") and frame.endswith("_ground"):
            pose = self._ground_to_world(int(frame[4:-7]), pose)
        ticks = self.sim.ticks_f.copy()
        self.sim.reset(np.array(pose, dtype=float))
        self.sim.ticks_f = ticks  # encoders do not jump when the car is carried
        self.get_logger().info(f"reset to world pose {np.round(pose, 3)}")

    def _tick(self):
        now = time.monotonic()
        dt = min(now - self._last, 0.1)
        self._last = now
        if dt > 0:
            self.sim.step(dt)
        stamp = self.get_clock().now().to_msg()
        js = JointState()
        js.header.stamp = stamp
        js.name = ["left_wheel_joint", "right_wheel_joint"]
        js.position = [float(v) for v in self.sim.encoder_ticks()]
        self.pub_ticks.publish(js)
        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id = "world"
        od.child_frame_id = "base_link_gt"
        od.pose.pose.position.x, od.pose.pose.position.y = float(self.sim.pose[0]), float(self.sim.pose[1])
        od.pose.pose.orientation = yaw_quat(float(self.sim.pose[2]))
        self.pub_gt.publish(od)


def main():
    rclpy.init()
    spin(SimWorld())


if __name__ == "__main__":
    main()
