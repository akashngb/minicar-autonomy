#!/usr/bin/env python3
"""Fuzz the safety filter with random and adversarial streams; count limit violations.

    python3 scripts/eval_safety.py
"""
import math
import os

import numpy as np

import _paths
from minicar_core.policy import PolicyProposer
from minicar_core.safety import SafetyFilter, SafetyLimits
from minicar_core.trials import Observation, write_json

L = SafetyLimits()
h = L.track_width / 2
EPS = 1e-9
rng = np.random.default_rng(0)
viol = {"speed": 0, "wheel": 0, "accel": 0, "brake": 0, "estop": 0, "standoff": 0, "non_finite": 0}
ticks = 0
streams = 2000
kinds = ["uniform", "huge", "nan_inf", "bang_bang", "policy_garbage_obs"]
pp = PolicyProposer()
for s in range(streams):
    kind = kinds[s % len(kinds)]
    f = SafetyFilter(L)
    t, pv, pw = 0.0, 0.0, 0.0
    estop_at = rng.integers(50, 400) if rng.random() < 0.3 else None
    for k in range(400):
        dt = float(rng.choice([0.0, 0.005, 0.02, 0.05, 0.2]))
        t += dt
        if kind == "uniform":
            v, w = rng.uniform(-1, 1), rng.uniform(-4, 4)
        elif kind == "huge":
            v, w = rng.uniform(-1e6, 1e6), rng.uniform(-1e6, 1e6)
        elif kind == "nan_inf":
            v, w = rng.choice([np.nan, np.inf, -np.inf, 0.3]), rng.choice([np.nan, 1.0, -np.inf])
        elif kind == "bang_bang":
            v, w = (1e3 if (k // 5) % 2 else -1e3), (-1e3 if (k // 3) % 2 else 1e3)
        else:
            o = pp.propose(Observation(t, rng.normal(0, 3, 3), rng.normal(0, 3, 3), rng.normal(0, 3), rng.normal(0, 9)))
            v, w = o.v, o.w
        rng_m = float(rng.uniform(0, 1)) if rng.random() < 0.3 else float("nan")
        if estop_at is not None and k == estop_at:
            f.estop()
        if rng.random() < 0.9:
            f.propose(float(v), float(w), t)
        ov, ow = f.update(t, rng_m)
        ticks += 1
        dtc = min(dt, L.max_dt)
        if not (math.isfinite(ov) and math.isfinite(ow)):
            viol["non_finite"] += 1
            continue
        viol["speed"] += abs(ov) > L.v_max + EPS or abs(ow) > L.w_max + EPS
        viol["wheel"] += abs(ov - ow * h) > L.wheel_v_max + EPS or abs(ov + ow * h) > L.wheel_v_max + EPS
        if not f.estopped:
            viol["accel"] += (abs(ov) - abs(pv) > L.a_max * dtc + EPS) or (abs(ow) - abs(pw) > L.alpha_max * dtc + EPS)
            viol["brake"] += (abs(ov - pv) > L.a_brake * dtc + EPS) or (abs(ow - pw) > L.alpha_brake * dtc + EPS)
        else:
            viol["estop"] += ov != 0.0 or ow != 0.0
        if math.isfinite(rng_m) and rng_m < L.standoff:
            viol["standoff"] += ov > max(pv, 0.0) + EPS
        pv, pw = ov, ow
out = {"source": "simulation (unit fuzz of minicar_core.safety)", "command": "python3 scripts/eval_safety.py",
       "streams": streams, "ticks": ticks, "stream_kinds": kinds, "violations": {k: int(v) for k, v in viol.items()},
       "limits": vars(L)}
print(f"{streams} streams, {ticks} ticks, violations: {out['violations']}")
os.makedirs(os.path.join(_paths.RESULTS, "sim"), exist_ok=True)
write_json(os.path.join(_paths.RESULTS, "sim", "safety.json"), out)
