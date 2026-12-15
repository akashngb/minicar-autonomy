import math

import numpy as np
import pytest

from minicar_core.controller import ControllerParams, DriveToPoseController
from minicar_core.diffdrive import integrate_arc
from minicar_core.transforms import wrap_angle


def simulate_kinematic(start, goal, params=None, dt=0.02, t_max=40.0):
    """Unicycle with perfect actuation: isolates the control law."""
    c = DriveToPoseController(params)
    pose = np.array(start, dtype=float)
    t = 0.0
    while t < t_max:
        out = c.update(pose, goal, t)
        if out.done:
            return pose, t, True
        pose = integrate_arc(pose, out.v * dt, out.w * dt)
        t += dt
    return pose, t, False


@pytest.mark.parametrize("seed", range(20))
def test_converges_from_random_starts(seed):
    rng = np.random.default_rng(seed)
    goal = np.array([0.5, 0.0, math.pi])
    start = np.array([rng.uniform(0.8, 2.0), rng.uniform(-0.8, 0.8), rng.uniform(-math.pi, math.pi)])
    p = ControllerParams()
    pose, t, done = simulate_kinematic(start, goal, p)
    assert done, f"no convergence from {start}"
    assert math.hypot(*(pose[:2] - goal[:2])) <= p.pos_tol
    assert abs(wrap_angle(pose[2] - goal[2])) <= p.yaw_tol


def test_reverses_when_goal_is_behind():
    c = DriveToPoseController()
    out = c.update(np.array([0.0, 0.0, 0.0]), np.array([-0.5, 0.0, 0.0]), 0.0)
    assert out.v < 0


def test_forward_only_mode_never_reverses():
    p = ControllerParams(allow_reverse=False)
    c = DriveToPoseController(p)
    pose = np.array([0.0, 0.0, 0.0])
    goal = np.array([-0.6, 0.3, math.pi / 2])
    for k in range(2000):
        out = c.update(pose, goal, k * 0.02)
        assert out.v >= -1e-12 or out.phase == "ALIGN"
        if out.done:
            break
        pose = integrate_arc(pose, out.v * 0.02, out.w * 0.02)
    assert out.done


def test_output_respects_proposal_limits():
    p = ControllerParams()
    c = DriveToPoseController(p)
    out = c.update(np.zeros(3), np.array([5.0, 3.0, 1.0]), 0.0)
    assert abs(out.v) <= p.v_max + 1e-12 and abs(out.w) <= p.w_max + 1e-12


def test_requires_dwell_before_done():
    p = ControllerParams(dwell=0.3)
    c = DriveToPoseController(p)
    g = np.array([0.0, 0.0, 0.0])
    assert not c.update(g, g, 0.0).done
    assert not c.update(g, g, 0.2).done
    assert c.update(g, g, 0.31).done
