"""Interactive capture for calibration on the car (run with `ros2 run`, needs a terminal).

mode:=images    each Enter saves the current camera frame to out_dir (for intrinsics:
                show a printed checkerboard at varied poses, covering the image corners).
mode:=stations  each Enter records one hand-eye station: the tag corners (averaged
                over ``window`` s while standing still) and the odometry pose. Move
                the car between stations (vary distance, lateral offset and heading;
                the tag must stay in view). Writes stations.yaml for
                scripts/calibrate_extrinsics.py.
"""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from minicar_core.tags import TagDetector
from nav_msgs.msg import Odometry
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .ros_utils import msg_to_image, quat_yaw


class CalibCapture(Node):
    def __init__(self):
        super().__init__("calib_capture")
        self.mode = self.declare_parameter("mode", "images").value
        self.out_dir = self.declare_parameter("out_dir", "calib_capture").value
        self.tag_id = self.declare_parameter("tag_id", 0).value
        self.window = self.declare_parameter("window", 1.0).value
        self.lock = threading.Lock()
        self.img = None
        self.odom = None
        self.recording: list | None = None
        self.detector = TagDetector()
        self.create_subscription(Image, "/camera/image_raw", self._on_img, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)

    def _on_img(self, m):
        img = msg_to_image(m)
        with self.lock:
            self.img = img
            if self.recording is not None:
                for d in self.detector.detect(img):
                    if d.tag_id == self.tag_id:
                        self.recording.append(d.corners)

    def _on_odom(self, m):
        p = m.pose.pose
        with self.lock:
            self.odom = [p.position.x, p.position.y, quat_yaw(p.orientation)]

    def run(self):
        os.makedirs(self.out_dir, exist_ok=True)
        stations = []
        k = 0
        print(f"[calib_capture] mode={self.mode}; Enter = capture, q + Enter = finish")
        while True:
            if input("> ").strip().lower() == "q":
                break
            if self.mode == "images":
                with self.lock:
                    img = None if self.img is None else self.img.copy()
                if img is None:
                    print("no image yet")
                    continue
                p = os.path.join(self.out_dir, f"img_{k:03d}.png")
                cv2.imwrite(p, img)
                print(f"saved {p}")
                k += 1
            else:
                with self.lock:
                    self.recording = []
                    o0 = self.odom
                time.sleep(self.window)
                with self.lock:
                    rec, self.recording = self.recording, None
                    o1 = self.odom
                if not rec or o0 is None:
                    print("tag not seen (or no odometry); move so the tag is in view")
                    continue
                if np.hypot(o1[0] - o0[0], o1[1] - o0[1]) > 0.002:
                    print("car moved during capture; hold still and retry")
                    continue
                corners = np.mean(np.array(rec), axis=0)
                stations.append({"odom": [float(v) for v in o1], "corners": corners.round(3).tolist(), "frames": len(rec)})
                print(f"station {len(stations)}: odom={np.round(o1, 3).tolist()} ({len(rec)} frames)")
        if self.mode == "stations":
            p = os.path.join(self.out_dir, "stations.yaml")
            with open(p, "w") as f:
                yaml.safe_dump({"tag_id": self.tag_id, "stations": stations}, f)
            print(f"wrote {p} ({len(stations)} stations)")


def main():
    rclpy.init()
    node = CalibCapture()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.run()
    finally:
        ex.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
