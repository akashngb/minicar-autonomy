"""Safety filter: the last stage before the wheels. Python mirror of minicar_safety (C++).

Every velocity proposal (from the analytic controller or a learned policy)
passes through this filter. The C++ node is the runtime authority on the
car; this mirror drives the batch simulator, and a parity test checks that
the two give the same output. Keep the two in sync.

Order of operations each tick (dt = time since the previous tick):

1. e-stop latched → output exactly (0, 0); state reset to zero.
2. stale proposal (older than ``timeout``) → target (0, 0).
3. non-finite proposal → target (0, 0) (counted as a fault).
4. standoff: if a tag range is known and < ``standoff``, forward v ≤ 0.
5. clamp |v| ≤ v_max, |ω| ≤ w_max; scale (v, ω) together so that each wheel
   satisfies |v ± ω·b/2| ≤ wheel_v_max.
6. rate-limit v and ω independently: speeding up at most a_max·dt (α_max·dt),
   slowing towards zero at most a_brake·dt (α_brake·dt). Sign changes stop
   at zero for one tick.
7. if the rate-limited point violates the wheel limit (the box between the
   previous and the target command can leave the wheel diamond), move back
   along the segment from the previous output to the boundary (closed form).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class SafetyLimits:
    v_max: float = 0.40  # m/s
    w_max: float = 1.8  # rad/s
    a_max: float = 0.6  # m/s^2
    a_brake: float = 1.2  # m/s^2
    alpha_max: float = 4.0  # rad/s^2
    alpha_brake: float = 8.0  # rad/s^2
    wheel_v_max: float = 0.5  # m/s per wheel (rim speed)
    track_width: float = 0.36  # m
    timeout: float = 0.25  # s without a fresh proposal -> stop
    standoff: float = 0.20  # m camera-to-tag range below which forward motion is refused
    max_dt: float = 0.1  # s: cap on dt (a stalled loop must not permit a big step)


def rate_limit(prev: float, target: float, up: float, down: float) -> float:
    """Move prev towards target; |speed| may grow by ``up`` and shrink by ``down``."""
    if prev > 0.0:
        if target >= prev:
            return min(target, prev + up)
        return max(max(target, 0.0), prev - down)
    if prev < 0.0:
        if target <= prev:
            return max(target, prev - up)
        return min(min(target, 0.0), prev + down)
    return max(-up, min(up, target))


class SafetyFilter:
    def __init__(self, limits: SafetyLimits | None = None):
        self.lim = limits or SafetyLimits()
        self.v = 0.0
        self.w = 0.0
        self.estopped = False
        self._prop = (0.0, 0.0)
        self._prop_t: float | None = None
        self._last_t: float | None = None
        self.faults = 0
        self.interventions = 0  # ticks where output != proposal (excluding ramps)

    # ----------------------------------------------------------- inputs
    def propose(self, v: float, w: float, t: float) -> None:
        self._prop = (v, w)
        self._prop_t = t

    def estop(self) -> None:
        self.estopped = True

    def reset_estop(self) -> None:
        self.estopped = False

    # ---------------------------------------------------------- helpers
    def _wheel_ok(self, v: float, w: float) -> bool:
        h = self.lim.track_width / 2.0
        return abs(v - w * h) <= self.lim.wheel_v_max + 1e-12 and abs(v + w * h) <= self.lim.wheel_v_max + 1e-12

    def _wheel_scale(self, v: float, w: float) -> tuple[float, float]:
        h = self.lim.track_width / 2.0
        m = max(abs(v - w * h), abs(v + w * h))
        if m > self.lim.wheel_v_max:
            s = self.lim.wheel_v_max / m
            return v * s, w * s
        return v, w

    def _segment_limit(self, v0: float, w0: float, v1: float, w1: float) -> float:
        """Largest s in [0, 1] with (v0, w0) + s((v1, w1) - (v0, w0)) inside the wheel limits."""
        h = self.lim.track_width / 2.0
        W = self.lim.wheel_v_max
        s = 1.0
        for f0, f1 in ((v0 - w0 * h, v1 - w1 * h), (v0 + w0 * h, v1 + w1 * h)):
            if abs(f1) > W and f1 != f0:
                bound = W if f1 > 0 else -W
                s = min(s, max(0.0, (bound - f0) / (f1 - f0)))
        return s

    # ------------------------------------------------------------- tick
    def update(self, t: float, tag_range: float = float("nan")) -> tuple[float, float]:
        L = self.lim
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), L.max_dt)
        self._last_t = t
        if self.estopped:
            self.v, self.w = 0.0, 0.0
            return 0.0, 0.0
        if self._prop_t is None or t - self._prop_t > L.timeout:
            tv, tw = 0.0, 0.0
        else:
            tv, tw = self._prop
            if not (math.isfinite(tv) and math.isfinite(tw)):
                self.faults += 1
                tv, tw = 0.0, 0.0
        req = (tv, tw)
        if math.isfinite(tag_range) and tag_range < L.standoff:
            tv = min(tv, 0.0)
        tv = max(-L.v_max, min(L.v_max, tv))
        tw = max(-L.w_max, min(L.w_max, tw))
        tv, tw = self._wheel_scale(tv, tw)
        if (tv, tw) != req:
            self.interventions += 1
        nv = rate_limit(self.v, tv, L.a_max * dt, L.a_brake * dt)
        nw = rate_limit(self.w, tw, L.alpha_max * dt, L.alpha_brake * dt)
        if not self._wheel_ok(nv, nw):
            s = self._segment_limit(self.v, self.w, nv, nw)
            nv, nw = self.v + s * (nv - self.v), self.w + s * (nw - self.w)
        self.v, self.w = nv, nw
        return nv, nw
