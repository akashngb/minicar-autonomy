"""Wheel odometry node.

  sub /wheel_states  sensor_msgs/JointState (wheel angles, rad)
  pub /odom          nav_msgs/Odometry (odom -> base_link) + TF
"""
from __future__ import annotations

import rclpy
from minicar_core.diffdrive import WheelOdometry
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

from .ros_utils import T_to_transform, spin, stamp_to_s, yaw_quat
from minicar_core.transforms import se2_to_T


class OdometryNode(Node):
    def __init__(self):
        super().__init__("odometry")
        from .ros_utils import resolve_profile

        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        self.publish_tf = self.declare_parameter("publish_tf", True).value
        self.odo = WheelOdometry(self.profile.drivetrain)
        self.k = self.profile.drivetrain.rad_per_tick
        self.pub = self.create_publisher(Odometry, "/odom", 20)
        self.tfb = TransformBroadcaster(self)
        self.create_subscription(JointState, "/wheel_states", self._on_wheels, 20)

    def _on_wheels(self, m: JointState):
        if len(m.position) < 2:
            return
        t = stamp_to_s(m.header.stamp)
        pose = self.odo.update(m.position[0] / self.k, m.position[1] / self.k, t)
        od = Odometry()
        od.header.stamp = m.header.stamp
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = float(pose[0]), float(pose[1])
        od.pose.pose.orientation = yaw_quat(float(pose[2]))
        od.twist.twist.linear.x = float(self.odo.v)
        od.twist.twist.angular.z = float(self.odo.w)
        self.pub.publish(od)
        if self.publish_tf:
            self.tfb.sendTransform(T_to_transform(se2_to_T(pose), "odom", "base_link", m.header.stamp))


def main():
    rclpy.init()
    spin(OdometryNode())


if __name__ == "__main__":
    main()
