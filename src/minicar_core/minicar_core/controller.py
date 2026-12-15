"""Drive-to-pose controller for a differential-drive base.

Two phases:

* APPROACH: polar-coordinate posture controller (Siegwart et al., 2011,
  "Introduction to Autonomous Mobile Robots", §3.6). With ρ the distance to
  the goal, α the bearing of the goal relative to the heading and β the
  remaining heading error, the law v = k_ρ ρ, ω = k_α α + k_β β is
  exponentially stable for k_ρ > 0, k_β < 0, k_α > k_ρ. When the goal is
  behind the car (|α| > π/2) and reversing is allowed, the same law runs on
  the flipped heading and v changes sign.
* ALIGN: once inside the position tolerance, turn in place to the goal
  heading while correcting the small along-track error.

The goal is reached when both errors stay inside tolerance for ``dwell`` s.
The output is a *proposal*; the safety filter limits it downstream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .transforms import se2_relative, wrap_angle


@dataclass
class ControllerParams:
    k_rho: float = 0.6
    k_alpha: float = 1.8
    k_beta: float = -0.5
    k_theta: float = 2.0  # ALIGN heading gain
    k_fine: float = 0.8  # ALIGN along-track gain
    v_max: float = 0.35  # m/s (proposal; safety enforces its own limits)
    w_max: float = 1.5  # rad/s
    v_min: float = 0.04  # m/s: overcome motor deadband while far from goal
    w_min: float = 0.25  # rad/s: overcome deadband when turning in place
    pos_tol: float = 0.02  # m
    yaw_tol: float = math.radians(2.0)
    align_radius_frac: float = 0.6  # enter ALIGN when rho < frac * pos_tol
    dwell: float = 0.3  # s inside tolerance to declare success
    allow_reverse: bool = True


@dataclass
class ControlOutput:
    v: float
    w: float
    phase: str
    rho: float
    yaw_err: float
    done: bool


class DriveToPoseController:
    def __init__(self, params: ControllerParams | None = None):
        self.p = params or ControllerParams()
        self.reset()

    def reset(self):
        self.phase = "APPROACH"
        self._inside_since: float | None = None

    @staticmethod
    def polar(pose, goal):
        """(rho, alpha, beta) of ``pose`` relative to ``goal`` (both SE(2) in one frame)."""
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        rho = math.hypot(dx, dy)
        alpha = wrap_angle(math.atan2(dy, dx) - pose[2])
        beta = wrap_angle(goal[2] - pose[2] - alpha)
        return rho, alpha, beta

    def _approach(self, pose, goal):
        p = self.p
        rho, alpha, beta = self.polar(pose, goal)
        sign = 1.0
        if p.allow_reverse and abs(alpha) > math.pi / 2:
            flipped = np.array([pose[0], pose[1], wrap_angle(pose[2] + math.pi)])
            gflip = np.array([goal[0], goal[1], wrap_angle(goal[2] + math.pi)])
            rho, alpha, beta = self.polar(flipped, gflip)
            sign = -1.0
        v = p.k_rho * rho
        w = p.k_alpha * alpha + p.k_beta * beta
        # Do not crawl forward while the goal is far off-axis: turn first.
        v *= max(0.0, math.cos(alpha))
        if rho > p.align_radius_frac * p.pos_tol:
            v = max(v, p.v_min)
        return sign * v, w

    def _align(self, pose, goal):
        p = self.p
        rel = se2_relative(pose, goal)  # goal in the robot frame
        yaw_err = wrap_angle(goal[2] - pose[2])
        v = p.k_fine * rel[0]
        w = p.k_theta * yaw_err
        if abs(yaw_err) > p.yaw_tol * 0.5 and abs(w) < p.w_min:
            w = math.copysign(p.w_min, w)
        return v, w

    def update(self, pose, goal, t: float) -> ControlOutput:
        p = self.p
        rho = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        yaw_err = wrap_angle(goal[2] - pose[2])
        if self.phase == "APPROACH" and rho < p.align_radius_frac * p.pos_tol:
            self.phase = "ALIGN"
        elif self.phase == "ALIGN" and rho > p.pos_tol:
            self.phase = "APPROACH"

        inside = rho <= p.pos_tol and abs(yaw_err) <= p.yaw_tol
        if inside:
            if self._inside_since is None:
                self._inside_since = t
            if t - self._inside_since >= p.dwell:
                return ControlOutput(0.0, 0.0, "DONE", rho, yaw_err, True)
        else:
            self._inside_since = None

        if inside:
            v, w = 0.0, 0.0  # hold still during the dwell
        elif self.phase == "APPROACH":
            v, w = self._approach(pose, goal)
        else:
            v, w = self._align(pose, goal)
        s = max(abs(v) / p.v_max, abs(w) / p.w_max, 1.0)  # keep curvature under saturation
        return ControlOutput(v / s, w / s, self.phase, rho, yaw_err, False)
