"""The C++ filter (runtime authority) and the Python mirror (batch simulator) must agree."""
import math
import os
import random
import shutil
import subprocess

import pytest

from minicar_core.safety import SafetyFilter


def _replay_binary():
    exe = os.environ.get("SAFETY_REPLAY")
    if exe and os.path.exists(exe):
        return exe
    return shutil.which("safety_filter_replay")


def _stream(seed, n=300):
    r = random.Random(seed)
    t = 0.0
    rows = []
    for _ in range(n):
        t += r.choice([0.0, 0.005, 0.02, 0.02, 0.02, 0.05, 0.3])
        v = r.choice([r.uniform(-1, 1), r.uniform(-1e3, 1e3), float("nan"), float("inf"), 0.0])
        w = r.choice([r.uniform(-3, 3), r.uniform(-1e3, 1e3), float("-inf"), 0.0])
        send = r.random() < 0.85
        rng_m = r.choice([float("nan"), r.uniform(0.0, 1.0)])
        estop = r.random() < 0.01
        reset = r.random() < 0.05
        rows.append((t, v, w, send, rng_m, estop, reset))
    return rows


@pytest.mark.parametrize("seed", range(20))
def test_cpp_and_python_filters_agree(seed):
    exe = _replay_binary()
    if exe is None:
        pytest.skip("safety_filter_replay not built")
    rows = _stream(seed)
    text = "".join(f"{t!r} {v!r} {w!r} {int(s)} {g!r} {int(e)} {int(rs)}\n" for t, v, w, s, g, e, rs in rows)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    f = SafetyFilter()
    for (t, v, w, s, g, e, rs), line in zip(rows, out):
        if e:
            f.estop()
        if rs:
            f.reset_estop()
        if s:
            f.propose(v, w, t)
        pv, pw = f.update(t, g)
        cv, cw = (float(x) for x in line.split())
        assert math.isclose(pv, cv, abs_tol=1e-12) and math.isclose(pw, cw, abs_tol=1e-12), (t, pv, pw, cv, cw)
