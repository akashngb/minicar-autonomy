"""Tag-anchored localisation: keep an estimate of a tag's ground frame in odom.

Each sighting gives T_odom_ground = T_odom_base(t_capture) · T_base_cam ·
T_cam_tag · T_tag_ground. The estimate is a per-axis Kalman filter on
(x, y, yaw):

* measurement noise grows with the square of tag distance (pixel noise
  maps to metric error ∝ d²), so close sightings dominate;
* process noise grows with distance driven and angle turned, because odom
  drifts away from the world while the tag stays fixed;
* sightings whose Mahalanobis distance exceeds a gate are rejected. This
  catches IPPE flips, where the pose jumps to the mirror solution.

The goal (x, y, yaw in the tag ground frame) is mapped into odom through
the current estimate. The controller then tracks it with odometry,
including when the tag is out of view.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .scene import T_tag_ground
from .transforms import T_to_se2, se2_compose, se2_to_T, wrap_angle


@dataclass
class LocalizerParams:
    meas_sigma_xy0: float = 0.002  # m at 0 distance
    meas_sigma_xy_k: float = 0.012  # m per m^2 of distance
    meas_sigma_yaw0: float = math.radians(0.3)
    meas_sigma_yaw_k: float = math.radians(1.5)  # rad per m^2
    drift_xy_per_m: float = 0.02  # odometry drift (1-sigma) per metre driven
    drift_yaw_per_rad: float = 0.02  # rad of yaw drift per rad turned
    drift_yaw_per_m: float = 0.01
    gate_sigma: float = 4.0
    max_range: float = 2.5  # m: ignore sightings farther than this
    max_reproj_px: float = 2.0
    min_init_range: float = 2.0  # first sighting must be closer than this


class OdomHistory:
    """Odom poses by time, to look up the pose at an image's capture time."""

    def __init__(self, horizon: float = 2.0):
        self.buf: deque = deque()
        self.horizon = horizon

    def add(self, t: float, pose) -> None:
        self.buf.append((t, np.array(pose, dtype=float)))
        while self.buf and self.buf[0][0] < t - self.horizon:
            self.buf.popleft()

    def at(self, t: float):
        if not self.buf:
            return None
        if t <= self.buf[0][0]:
            return self.buf[0][1]
        if t >= self.buf[-1][0]:
            return self.buf[-1][1]
        for (t0, p0), (t1, p1) in zip(self.buf, list(self.buf)[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                yaw = p0[2] + a * wrap_angle(p1[2] - p0[2])
                return np.array([p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]), wrap_angle(yaw)])
        return self.buf[-1][1]


class TagGoalLocalizer:
    def __init__(self, T_base_cam: np.ndarray, tag_height: float, params: LocalizerParams | None = None):
        self.p = params or LocalizerParams()
        self.T_base_cam = T_base_cam
        self.T_tag_ground = T_tag_ground(tag_height)
        self.x: np.ndarray | None = None  # tag ground frame in odom (x, y, yaw)
        self.var = np.zeros(3)
        self.n_accepted = 0
        self.n_rejected = 0
        self.last_range = float("nan")
        self.last_seen: float | None = None
        self._last_dist = 0.0
        self._last_rot = 0.0

    @property
    def initialised(self) -> bool:
        return self.x is not None

    def predict(self, odom_distance: float, odom_rotation: float) -> None:
        """Grow uncertainty with motion since the last call (cumulative odometry totals)."""
        dd = max(0.0, odom_distance - self._last_dist)
        dr = max(0.0, odom_rotation - self._last_rot)
        self._last_dist, self._last_rot = odom_distance, odom_rotation
        if self.x is None:
            return
        p = self.p
        self.var[:2] += (p.drift_xy_per_m * dd) ** 2 + (p.drift_yaw_per_rad * dr * 0.5) ** 2
        self.var[2] += (p.drift_yaw_per_rad * dr) ** 2 + (p.drift_yaw_per_m * dd) ** 2

    def measurement(self, T_cam_tag: np.ndarray, odom_pose_at_capture) -> np.ndarray:
        T_base_ground = self.T_base_cam @ T_cam_tag @ self.T_tag_ground
        return se2_compose(odom_pose_at_capture, T_to_se2(T_base_ground))

    def update(self, T_cam_tag: np.ndarray, odom_pose_at_capture, t: float, reproj_px: float = 0.0) -> bool:
        p = self.p
        d = float(np.linalg.norm(T_cam_tag[:3, 3]))
        self.last_range = d
        self.last_seen = t
        if d > p.max_range or reproj_px > p.max_reproj_px:
            self.n_rejected += 1
            return False
        z = self.measurement(T_cam_tag, odom_pose_at_capture)
        r_xy = (p.meas_sigma_xy0 + p.meas_sigma_xy_k * d * d) ** 2
        r_yaw = (p.meas_sigma_yaw0 + p.meas_sigma_yaw_k * d * d) ** 2
        R = np.array([r_xy, r_xy, r_yaw])
        if self.x is None:
            if d > p.min_init_range:
                self.n_rejected += 1
                return False
            self.x, self.var = z, R.copy()
            self.n_accepted += 1
            return True
        innov = z - self.x
        innov[2] = wrap_angle(innov[2])
        S = self.var + R
        if np.any(innov**2 / S > p.gate_sigma**2):
            self.n_rejected += 1
            # If we keep rejecting while the estimate is uncertain, the
            # estimate is probably what is wrong: let it re-initialise.
            if self.n_rejected > 3 * max(1, self.n_accepted) and d < p.min_init_range:
                self.x, self.var = z, R.copy()
                self.n_accepted += 1
                return True
            return False
        K = self.var / S
        self.x = self.x + K * innov
        self.x[2] = wrap_angle(self.x[2])
        self.var = (1.0 - K) * self.var
        self.n_accepted += 1
        return True

    def goal_in_odom(self, goal_in_ground) -> np.ndarray | None:
        if self.x is None:
            return None
        return se2_compose(self.x, np.asarray(goal_in_ground, dtype=float))

    def pose_in_ground(self, odom_pose) -> np.ndarray | None:
        """The robot's pose in the tag ground frame, according to the estimate."""
        if self.x is None:
            return None
        from .transforms import se2_relative

        return se2_relative(self.x, np.asarray(odom_pose, dtype=float))

    def T_odom_ground(self) -> np.ndarray | None:
        return None if self.x is None else se2_to_T(self.x)
