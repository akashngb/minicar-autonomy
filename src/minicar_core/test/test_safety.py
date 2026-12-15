"""The safety floor, tested directly.

The filter is the only thing between a proposal (controller or learned
policy) and the wheels, so its guarantees are checked against arbitrary
command streams, including NaN, inf and huge values, not only sensible ones.
"""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from minicar_core.safety import SafetyFilter, SafetyLimits, rate_limit

L = SafetyLimits()
EPS = 1e-9
wild = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.floats(-5.0, 5.0),
    st.sampled_from([0.0, 1e9, -1e9, float("nan"), float("inf")]),
)
step = st.tuples(
    wild,  # v proposal
    wild,  # w proposal
    st.floats(0.0, 0.2),  # dt to this tick
    st.booleans(),  # whether a proposal is sent this tick
    st.one_of(st.just(float("nan")), st.floats(0.0, 3.0)),  # tag range
)


def run(seq, limits=L):
    f = SafetyFilter(limits)
    t = 0.0
    out = []
    for v, w, dt, send, rng_m in seq:
        t += dt
        if send:
            f.propose(v, w, t)
        out.append((t, dt, *f.update(t, rng_m), rng_m))
    return out


@settings(max_examples=400, deadline=None)
@given(st.lists(step, min_size=1, max_size=120))
def test_hard_bounds_always_hold(seq):
    prev_v = prev_w = 0.0
    h = L.track_width / 2
    for t, dt, v, w, rng_m in run(seq):
        assert math.isfinite(v) and math.isfinite(w)
        assert abs(v) <= L.v_max + EPS and abs(w) <= L.w_max + EPS
        assert abs(v - w * h) <= L.wheel_v_max + EPS and abs(v + w * h) <= L.wheel_v_max + EPS
        dtc = min(dt, L.max_dt)
        # speeding up limited by a_max, any change limited by a_brake
        assert abs(v) - abs(prev_v) <= L.a_max * dtc + EPS
        assert abs(w) - abs(prev_w) <= L.alpha_max * dtc + EPS
        assert abs(v - prev_v) <= max(L.a_max, L.a_brake) * dtc + EPS
        assert abs(w - prev_w) <= max(L.alpha_max, L.alpha_brake) * dtc + EPS
        if math.isfinite(rng_m) and rng_m < L.standoff:
            assert v <= prev_v + EPS or v <= 0.0  # never speeds forward inside the standoff
        prev_v, prev_w = v, w


@settings(max_examples=200, deadline=None)
@given(st.lists(step, min_size=1, max_size=60), st.integers(0, 59))
def test_estop_is_immediate_and_latched(seq, k):
    f = SafetyFilter()
    t = 0.0
    for i, (v, w, dt, send, rng_m) in enumerate(seq):
        t += dt
        if i == k:
            f.estop()
        if send:
            f.propose(v, w, t)
        ov, ow = f.update(t, rng_m)
        if i >= k:
            assert ov == 0.0 and ow == 0.0


def test_estop_reset_resumes_from_zero_with_ramp():
    f = SafetyFilter()
    f.estop()
    f.propose(0.4, 0.0, 0.0)
    assert f.update(0.0) == (0.0, 0.0)
    f.reset_estop()
    f.propose(0.4, 0.0, 0.05)
    v, _ = f.update(0.05)
    assert 0 < v <= L.a_max * 0.05 + EPS


def test_timeout_brings_car_to_rest():
    f = SafetyFilter()
    t = 0.0
    for _ in range(40):  # ramp up to full speed
        t += 0.02
        f.propose(10.0, 0.0, t)
        f.update(t)
    assert f.v == pytest.approx(L.v_max)
    t_last = t
    while t < t_last + L.timeout + L.v_max / L.a_brake + 0.05:
        t += 0.02
        f.update(t)  # proposer went silent
    assert f.v == 0.0 and f.w == 0.0


def test_nan_proposal_is_a_stop_request():
    f = SafetyFilter()
    for k in range(10):
        f.propose(0.3, 0.0, k * 0.05)
        f.update(k * 0.05)
    v0 = f.v
    f.propose(float("nan"), 0.0, 0.5)
    v1, _ = f.update(0.5)
    assert v1 < v0 and f.faults == 1


def test_standoff_blocks_forward_but_allows_reverse():
    f = SafetyFilter()
    t = 0.0
    for _ in range(50):
        t += 0.02
        f.propose(0.3, 0.0, t)
        v, _ = f.update(t, tag_range=0.1)
        assert v <= 0.0
    for _ in range(50):
        t += 0.02
        f.propose(-0.3, 0.0, t)
        v, _ = f.update(t, tag_range=0.1)
    assert v == pytest.approx(-0.3)


def test_malicious_policy_cannot_exceed_limits():
    """A 'policy' that always asks for maximum speed and spin, alternating sign."""
    f = SafetyFilter()
    vs, ws = [], []
    for k in range(500):
        t = k * 0.02
        f.propose(1e6 * (-1) ** (k // 7), -1e6 * (-1) ** (k // 3), t)
        v, w = f.update(t)
        vs.append(v)
        ws.append(w)
    assert max(map(abs, vs)) <= L.v_max + EPS and max(map(abs, ws)) <= L.w_max + EPS
    dv = np.abs(np.diff(vs))
    assert dv.max() <= L.a_brake * 0.02 + EPS


def test_rate_limit_sign_change_stops_at_zero():
    assert rate_limit(0.1, -0.5, 1.0, 1.0) == 0.0
    assert rate_limit(0.0, -0.5, 0.1, 1.0) == -0.1
