"""Camera node: publishes /camera/image_raw and /camera/camera_info from a HAL backend.

backend:=sim renders the profile's tags from /sim/ground_truth with the
profile's intrinsics and extrinsics (the same renderer as the offline
benchmarks). backend:=v4l2 reads a UVC/V4L2 device.
"""
from __future__ import annotations

import time

import numpy as np
import rclpy
from minicar_core.hal import CameraBackend, V4L2Camera
from minicar_core.render import Renderer
from minicar_core.transforms import se2_to_T
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from .ros_utils import camera_info, image_to_msg, quat_yaw, resolve_profile, spin


class SimCameraBackend(CameraBackend):
    def __init__(self, node: Node, profile, seed: int = 0):
        self.profile = profile
        self.renderer = Renderer(profile.camera, background_seed=seed)
        self.quads = [t.quad() for t in profile.tags.values()]
        self.rng = np.random.default_rng(seed)
        self.pose = None
        node.create_subscription(Odometry, "/sim/ground_truth", self._on_gt, 10)

    def _on_gt(self, m: Odometry):
        p = m.pose.pose
        self.pose = np.array([p.position.x, p.position.y, quat_yaw(p.orientation)])

    def read(self):
        if self.pose is None:
            return None
        stamp = time.time()
        T_world_cam = se2_to_T(self.pose) @ self.profile.T_base_cam
        return self.renderer.render(T_world_cam, self.quads, rng=self.rng), stamp

    def camera_model(self):
        return self.profile.camera


class CameraNode(Node):
    def __init__(self):
        super().__init__("camera")
        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        backend = self.declare_parameter("backend", "sim").value
        device = self.declare_parameter("device", "/dev/video0").value
        rate = self.declare_parameter("rate", 15.0).value
        seed = self.declare_parameter("seed", 0).value
        self.frame_id = self.declare_parameter("frame_id", "camera_optical").value
        if backend == "sim":
            self.backend: CameraBackend = SimCameraBackend(self, self.profile, seed)
        elif backend == "v4l2":
            dev = int(device) if str(device).isdigit() else device
            self.backend = V4L2Camera(dev, self.profile.camera, fps=rate)
        else:
            raise ValueError(f"unknown camera backend {backend!r}")
        self.pub_img = self.create_publisher(Image, "/camera/image_raw", qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/camera_info", qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f"camera backend={backend} {self.profile.camera.width}x{self.profile.camera.height}")

    def _tick(self):
        # Stamp with the ROS clock at capture (read() returns a backend-local stamp).
        stamp = self.get_clock().now().to_msg()
        got = self.backend.read()
        if got is None:
            return
        img, _ = got
        self.pub_img.publish(image_to_msg(img, stamp, self.frame_id))
        self.pub_info.publish(camera_info(self.backend.camera_model(), stamp, self.frame_id))


def main():
    rclpy.init()
    node = CameraNode()
    try:
        spin(node)
    finally:
        node.backend.close()


if __name__ == "__main__":
    main()
