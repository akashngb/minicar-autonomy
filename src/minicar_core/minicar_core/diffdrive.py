"""Differential-drive kinematics and wheel odometry."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .transforms import wrap_angle


@dataclass
class DiffDriveParams:
    """Nominal geometry. Placeholder values; measure on the car (see HARDWARE.md).

    Defaults: 6.5" hoverboard hub wheels (~165 mm diameter), hall-sensor
    commutation counts (15 pole pairs x 6 = 90 per revolution).
    """

    wheel_radius: float = 0.0825  # m
    track_width: float = 0.36  # m, wheel contact centre to centre
    ticks_per_rev: int = 90
    max_wheel_speed: float = 12.0  # rad/s (~1 m/s)

    @property
    def rad_per_tick(self) -> float:
        return 2.0 * math.pi / self.ticks_per_rev


def twist_to_wheels(v: float, w: float, p: DiffDriveParams) -> tuple[float, float]:
    """Body twist (m/s, rad/s) -> wheel angular velocities (rad/s), left/right."""
    half = p.track_width / 2.0
    return (v - w * half) / p.wheel_radius, (v + w * half) / p.wheel_radius


def wheels_to_twist(wl: float, wr: float, p: DiffDriveParams) -> tuple[float, float]:
    vl, vr = wl * p.wheel_radius, wr * p.wheel_radius
    return (vl + vr) / 2.0, (vr - vl) / p.track_width


def integrate_arc(pose: np.ndarray, ds: float, dth: float) -> np.ndarray:
    """Exact integration of a constant-curvature step (ds along the arc, dth heading change)."""
    x, y, th = pose
    if abs(dth) < 1e-9:
        dx, dy = ds * math.cos(th + dth / 2.0), ds * math.sin(th + dth / 2.0)
    else:
        r = ds / dth
        dx = r * (math.sin(th + dth) - math.sin(th))
        dy = -r * (math.cos(th + dth) - math.cos(th))
    return np.array([x + dx, y + dy, wrap_angle(th + dth)])


class WheelOdometry:
    """Integrates cumulative encoder ticks into an (x, y, yaw) pose in the odom frame."""

    def __init__(self, params: DiffDriveParams):
        self.p = params
        self.pose = np.zeros(3)
        self.v = 0.0
        self.w = 0.0
        self._last: tuple[int, int, float] | None = None
        self.distance = 0.0  # total path length (m), used to grow localiser uncertainty
        self.rotation = 0.0  # total absolute rotation (rad)

    def reset(self, pose=(0.0, 0.0, 0.0)):
        self.pose = np.array(pose, dtype=float)
        self._last = None

    def update(self, ticks_l: int, ticks_r: int, stamp: float) -> np.ndarray:
        if self._last is None:
            self._last = (ticks_l, ticks_r, stamp)
            return self.pose
        l0, r0, t0 = self._last
        dl = (ticks_l - l0) * self.p.rad_per_tick * self.p.wheel_radius
        dr = (ticks_r - r0) * self.p.rad_per_tick * self.p.wheel_radius
        ds = (dl + dr) / 2.0
        dth = (dr - dl) / self.p.track_width
        self.pose = integrate_arc(self.pose, ds, dth)
        dt = stamp - t0
        if dt > 1e-6:
            self.v, self.w = ds / dt, dth / dt
        self.distance += abs(ds)
        self.rotation += abs(dth)
        self._last = (ticks_l, ticks_r, stamp)
        return self.pose
