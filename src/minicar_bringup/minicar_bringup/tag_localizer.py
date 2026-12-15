"""Tag localiser node: detects tags, estimates 6-DoF poses, anchors each tag in odom.

  sub /camera/image_raw                      sensor_msgs/Image
  sub /odom                                  nav_msgs/Odometry (pose history for capture-time lookup)
  pub /tags/detections                       geometry_msgs/PoseArray (camera_optical; order = /tags/ids)
  pub /tags/ids                              std_msgs/Int32MultiArray
  pub /tags/range                            std_msgs/Float32 (closest tag, NaN if none)
  pub /tags/tag_<id>/ground_in_odom          geometry_msgs/PoseWithCovarianceStamped
  TF  odom -> tag_<id>_ground
  srv /tags/reset                            std_srvs/Trigger (forget all anchors)
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from minicar_core.localizer import OdomHistory, TagGoalLocalizer
from minicar_core.tags import TagDetector, estimate_tag_pose
from minicar_core.transforms import se2_to_T
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Int32MultiArray
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from .ros_utils import T_to_pose, T_to_transform, msg_to_image, quat_yaw, resolve_profile, spin, stamp_to_s, yaw_quat


class TagLocalizerNode(Node):
    def __init__(self):
        super().__init__("tag_localizer")
        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        self.detector = TagDetector(self.declare_parameter("corner_refine", "subpix").value)
        self.hist = OdomHistory(horizon=3.0)
        self.dist = 0.0
        self.rot = 0.0
        self._last_odom = None
        self._make_localizers()
        self.pub_det = self.create_publisher(PoseArray, "/tags/detections", 10)
        self.pub_ids = self.create_publisher(Int32MultiArray, "/tags/ids", 10)
        self.pub_range = self.create_publisher(Float32, "/tags/range", 10)
        self.pub_ground = {
            i: self.create_publisher(PoseWithCovarianceStamped, f"/tags/tag_{i}/ground_in_odom", 10)
            for i in self.profile.tags
        }
        self.tfb = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/odom", self._on_odom, 50)
        self.create_subscription(Image, "/camera/image_raw", self._on_image, qos_profile_sensor_data)
        self.create_service(Trigger, "/tags/reset", self._on_reset)
        self.get_logger().info(f"tag localizer: tags {sorted(self.profile.tags)}")

    def _make_localizers(self):
        self.loc = {
            i: TagGoalLocalizer(self.profile.T_base_cam, t.height, self.profile.localizer)
            for i, t in self.profile.tags.items()
        }

    def _on_reset(self, req, res):
        self._make_localizers()
        res.success, res.message = True, "tag anchors cleared"
        return res

    def _on_odom(self, m: Odometry):
        p = m.pose.pose
        pose = np.array([p.position.x, p.position.y, quat_yaw(p.orientation)])
        if self._last_odom is not None:
            self.dist += math.hypot(pose[0] - self._last_odom[0], pose[1] - self._last_odom[1])
            self.rot += abs(math.remainder(pose[2] - self._last_odom[2], 2 * math.pi))
        self._last_odom = pose
        self.hist.add(stamp_to_s(m.header.stamp), pose)

    def _on_image(self, m: Image):
        t = stamp_to_s(m.header.stamp)
        odom_at = self.hist.at(t)
        img = msg_to_image(m)
        pa = PoseArray()
        pa.header = m.header
        ids = Int32MultiArray()
        rmin = float("nan")
        for loc in self.loc.values():
            loc.predict(self.dist, self.rot)
        for det in self.detector.detect(img):
            tag = self.profile.tags.get(det.tag_id)
            if tag is None:
                continue
            tp = estimate_tag_pose(det, tag.size, self.profile.camera)
            if tp is None:
                continue
            pa.poses.append(T_to_pose(tp.T_cam_tag))
            ids.data.append(det.tag_id)
            rmin = tp.distance if not (rmin <= tp.distance) else rmin
            if odom_at is not None:
                self.loc[det.tag_id].update(tp.T_cam_tag, odom_at, t, tp.reproj_err_px)
        self.pub_det.publish(pa)
        self.pub_ids.publish(ids)
        self.pub_range.publish(Float32(data=rmin))
        for i, loc in self.loc.items():
            if not loc.initialised:
                continue
            msg = PoseWithCovarianceStamped()
            msg.header.stamp = m.header.stamp
            msg.header.frame_id = "odom"
            msg.pose.pose.position.x, msg.pose.pose.position.y = float(loc.x[0]), float(loc.x[1])
            msg.pose.pose.orientation = yaw_quat(float(loc.x[2]))
            cov = np.zeros(36)
            cov[0], cov[7], cov[35] = loc.var
            msg.pose.covariance = [float(c) for c in cov]
            self.pub_ground[i].publish(msg)
            self.tfb.sendTransform(T_to_transform(se2_to_T(loc.x), "odom", f"tag_{i}_ground", m.header.stamp))


def main():
    rclpy.init()
    spin(TagLocalizerNode())


if __name__ == "__main__":
    main()
