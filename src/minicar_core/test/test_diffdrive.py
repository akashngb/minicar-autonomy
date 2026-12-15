import math

import numpy as np
import pytest

from minicar_core.diffdrive import DiffDriveParams, WheelOdometry, integrate_arc, twist_to_wheels, wheels_to_twist
from minicar_core.sim import DiffDriveSim, SimParams


def test_twist_wheel_roundtrip():
    p = DiffDriveParams()
    for v, w in [(0.3, 0.0), (0.0, 1.0), (-0.2, 0.5)]:
        wl, wr = twist_to_wheels(v, w, p)
        assert np.allclose(wheels_to_twist(wl, wr, p), (v, w))


def test_arc_full_circle_returns_home():
    pose = np.zeros(3)
    for _ in range(100):
        pose = integrate_arc(pose, 2 * math.pi * 0.5 / 100, 2 * math.pi / 100)
    assert np.allclose(pose[:2], 0, atol=1e-9)


def test_odometry_straight_line():
    p = DiffDriveParams()
    odo = WheelOdometry(p)
    odo.update(0, 0, 0.0)
    n = p.ticks_per_rev * 2  # two wheel revolutions
    odo.update(n, n, 1.0)
    assert odo.pose[0] == pytest.approx(2 * 2 * math.pi * p.wheel_radius)
    assert odo.pose[1] == pytest.approx(0.0) and odo.pose[2] == pytest.approx(0.0)
    assert odo.v == pytest.approx(odo.pose[0])


def test_odometry_tracks_ideal_sim():
    """With an ideal drivetrain (no slip, nominal geometry) odometry matches ground truth."""
    sp = SimParams(radius_scale_l=1.0, radius_scale_r=1.0, track_scale=1.0, slip_sigma=0.0, deadband=0.0)
    sim = DiffDriveSim(sp, render=False)
    odo = WheelOdometry(sp.nominal)
    odo.update(*sim.encoder_ticks(), 0.0)
    for k in range(200):
        sim.set_wheel_command(*twist_to_wheels(0.3, 0.6 * math.sin(k / 30), sp.nominal))
        sim.step(0.02)
        odo.update(*sim.encoder_ticks(), sim.t)
    err = np.hypot(*(odo.pose[:2] - sim.pose[:2]))
    assert err < 0.01  # tick quantisation only
    assert abs(odo.pose[2] - sim.pose[2]) < math.radians(1.5)


def test_sim_deadband_and_lag():
    sim = DiffDriveSim(SimParams(slip_sigma=0.0), render=False)
    sim.set_wheel_command(0.2, 0.2)  # below the deadband
    sim.step(0.5)
    assert np.allclose(sim.pose, 0)
    sim.set_wheel_command(5.0, 5.0)
    sim.step(0.02)
    assert 0 < sim.w_act[0] < 5.0  # first-order lag
    sim.step(1.0)
    assert sim.w_act[0] == pytest.approx(5.0, rel=1e-3)
