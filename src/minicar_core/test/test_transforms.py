import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from minicar_core.transforms import (
    R_to_quat,
    R_to_rpy,
    T_to_se2,
    inv_T,
    log_R,
    make_T,
    quat_to_R,
    rodrigues,
    rpy_to_R,
    se2_compose,
    se2_inverse,
    se2_relative,
    se2_to_T,
    wrap_angle,
)

angles = st.floats(-math.pi + 1e-3, math.pi - 1e-3)
small = st.floats(-1.4, 1.4)
coord = st.floats(-5, 5)


@given(small, small, angles)
def test_rpy_roundtrip(r, p, y):
    rr, pp, yy = R_to_rpy(rpy_to_R(r, p, y))
    assert np.allclose([rr, pp, yy], [r, p, y], atol=1e-9)


@given(st.lists(st.floats(-3, 3), min_size=3, max_size=3))
def test_rodrigues_log_roundtrip(v):
    v = np.array(v)
    if np.linalg.norm(v) >= math.pi - 1e-3:
        return
    assert np.allclose(log_R(rodrigues(v)), v, atol=1e-8)


def test_log_near_pi():
    R = rodrigues([0, 0, math.pi])
    assert abs(np.linalg.norm(log_R(R)) - math.pi) < 1e-6


@given(small, small, angles)
def test_quat_roundtrip(r, p, y):
    R = rpy_to_R(r, p, y)
    assert np.allclose(quat_to_R(R_to_quat(R)), R, atol=1e-9)


@given(coord, coord, angles, coord, coord, angles)
def test_se2_matches_se3(x1, y1, a1, x2, y2, a2):
    a, b = np.array([x1, y1, a1]), np.array([x2, y2, a2])
    c = se2_compose(a, b)
    T = se2_to_T(a) @ se2_to_T(b)
    assert np.allclose(c[:2], T_to_se2(T)[:2], atol=1e-9)
    assert abs(wrap_angle(c[2] - T_to_se2(T)[2])) < 1e-9
    r = se2_relative(a, c)
    assert np.allclose(r[:2], b[:2], atol=1e-8) and abs(wrap_angle(r[2] - b[2])) < 1e-8


@settings(max_examples=50)
@given(coord, coord, angles)
def test_se2_inverse(x, y, a):
    p = np.array([x, y, a])
    i = se2_compose(p, se2_inverse(p))
    assert np.allclose(i, 0, atol=1e-9)


def test_inv_T():
    T = make_T(rpy_to_R(0.1, -0.2, 0.3), [1, 2, 3])
    assert np.allclose(T @ inv_T(T), np.eye(4))


def test_wrap_angle():
    assert abs(wrap_angle(3 * math.pi) - (-math.pi)) < 1e-12
    assert np.allclose(wrap_angle(np.array([0.0, 2 * math.pi + 0.1])), [0.0, 0.1])
