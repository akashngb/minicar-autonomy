"""Drive-to-pose action server: proposes velocities towards a goal given in a tag's ground frame.

  action /drive_to_tag          minicar_interfaces/DriveToTag
  sub    /odom                  nav_msgs/Odometry
  sub    /tags/tag_<id>/ground_in_odom
  pub    /proposal/cmd_vel      geometry_msgs/Twist  (proposals only; the safety node decides)

``mode`` selects the proposer: ``controller`` (analytic) or ``policy`` (learned).
Neither can reach /cmd_vel; only the safety node publishes there.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from minicar_core.policy import PolicyProposer
from minicar_core.trials import ControllerProposer, Observation
from minicar_core.transforms import se2_compose, se2_relative, wrap_angle
from minicar_interfaces.action import DriveToTag
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from .ros_utils import quat_yaw, resolve_profile, spin


class DriveToPoseNode(Node):
    def __init__(self):
        super().__init__("drive_to_pose")
        self.profile = resolve_profile(self.declare_parameter("profile", "").value)
        self.default_mode = self.declare_parameter("mode", "controller").value
        self.policy_weights = self.declare_parameter("policy_weights", "").value
        self.rate = self.declare_parameter("rate", 20.0).value
        self.default_timeout = self.declare_parameter("timeout", 60.0).value
        self.search_w = self.declare_parameter("search_w", 0.4).value
        self.cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.odom = None  # (pose, v, w)
        self.ground = {}  # tag id -> (x, y, yaw) in odom
        self.pub = self.create_publisher(Twist, "/proposal/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20, callback_group=self.cb)
        for i in self.profile.tags:
            self.create_subscription(
                PoseWithCovarianceStamped, f"/tags/tag_{i}/ground_in_odom",
                lambda m, i=i: self._on_ground(i, m), 10, callback_group=self.cb,
            )
        self._busy = False
        ActionServer(
            self, DriveToTag, "/drive_to_tag", execute_callback=self._execute,
            goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=self.cb,
        )
        self.get_logger().info(f"drive_to_pose ready (default mode={self.default_mode})")

    def _on_odom(self, m: Odometry):
        p = m.pose.pose
        with self.lock:
            self.odom = (
                np.array([p.position.x, p.position.y, quat_yaw(p.orientation)]),
                m.twist.twist.linear.x, m.twist.twist.angular.z,
            )

    def _on_ground(self, i, m: PoseWithCovarianceStamped):
        p = m.pose.pose
        with self.lock:
            self.ground[i] = np.array([p.position.x, p.position.y, quat_yaw(p.orientation)])

    def _on_goal(self, goal):
        if self._busy:
            self.get_logger().warn("rejecting goal: already executing")
            return GoalResponse.REJECT
        if goal.tag_id not in self.profile.tags:
            self.get_logger().error(f"rejecting goal: unknown tag {goal.tag_id}")
            return GoalResponse.REJECT
        if goal.mode not in ("", "controller", "policy"):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _publish(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def _make_proposer(self, mode, params):
        if mode == "policy":
            return PolicyProposer(self.policy_weights or None, params)
        return ControllerProposer(params)

    def _execute(self, gh):
        self._busy = True
        try:
            return self._run(gh)
        finally:
            self._busy = False
            for _ in range(3):
                self._publish(0.0, 0.0)

    def _run(self, gh):
        g = gh.request
        mode = g.mode or self.default_mode
        params = replace(self.profile.controller)
        if g.pos_tolerance > 0:
            params.pos_tol = g.pos_tolerance
        if g.yaw_tolerance > 0:
            params.yaw_tol = g.yaw_tolerance
        timeout = g.timeout if g.timeout > 0 else self.default_timeout
        proposer = self._make_proposer(mode, params)
        proposer.reset()
        goal_ground = np.array([g.x, g.y, g.yaw])
        t0 = time.monotonic()
        dt = 1.0 / self.rate
        result = DriveToTag.Result()
        fb = DriveToTag.Feedback()
        reason = "timeout"
        self.get_logger().info(f"goal: tag {g.tag_id} ({g.x:.3f}, {g.y:.3f}, {math.degrees(g.yaw):.1f} deg) mode={mode}")
        while rclpy.ok():
            t = time.monotonic() - t0
            if gh.is_cancel_requested:
                reason = "canceled"
                break
            if t > timeout:
                reason = "timeout" if g.tag_id in self.ground else "tag_not_found"
                break
            with self.lock:
                odom = self.odom
                ground = self.ground.get(g.tag_id)
            if odom is None:
                time.sleep(dt)
                continue
            if ground is None:
                self._publish(0.0, self.search_w)  # turn on the spot to find the tag
                fb.phase, fb.tag_localized = "SEARCH", False
                gh.publish_feedback(fb)
                time.sleep(dt)
                continue
            goal_odom = se2_compose(ground, goal_ground)
            out = proposer.propose(Observation(t, odom[0], goal_odom, odom[1], odom[2]))
            fb.distance_remaining, fb.yaw_remaining = float(out.rho), float(out.yaw_err)
            fb.phase, fb.tag_localized = out.phase, True
            gh.publish_feedback(fb)
            if out.done:
                reason = "reached"
                break
            self._publish(out.v, out.w)
            time.sleep(dt)
        self._publish(0.0, 0.0)
        with self.lock:
            odom = self.odom
            ground = self.ground.get(g.tag_id)
        if odom is not None and ground is not None:
            pose_ground = se2_relative(ground, odom[0])
            e = se2_relative(goal_ground, pose_ground)
            result.est_pos_error = float(math.hypot(e[0], e[1]))
            result.est_yaw_error = float(abs(wrap_angle(pose_ground[2] - g.yaw)))
            result.est_along_error, result.est_lateral_error = float(e[0]), float(e[1])
        else:
            result.est_pos_error = result.est_yaw_error = float("nan")
        result.success = reason == "reached"
        result.reason = reason
        result.duration = float(time.monotonic() - t0)
        self.get_logger().info(
            f"result: {reason} est_err={result.est_pos_error * 1e3:.1f} mm "
            f"{math.degrees(result.est_yaw_error):.2f} deg in {result.duration:.1f}s"
        )
        if reason == "canceled":
            gh.canceled()
        elif result.success:
            gh.succeed()
        else:
            gh.abort()
        return result


def main():
    rclpy.init()
    spin(DriveToPoseNode(), MultiThreadedExecutor(num_threads=4))


if __name__ == "__main__":
    main()
