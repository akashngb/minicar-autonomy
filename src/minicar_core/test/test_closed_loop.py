"""Full closed loop in the batch simulator: rendering → detection → control → safety → dynamics."""
import numpy as np
import pytest

from minicar_core.sim import DiffDriveSim
from minicar_core.trials import ControllerProposer, EpisodeConfig, run_episode, sample_start, summarize


@pytest.mark.slow
def test_controller_reaches_goal_within_tolerance():
    sim = DiffDriveSim(seed=7)
    rng = np.random.default_rng(7)
    cfg = EpisodeConfig()
    res = [run_episode(sim, ControllerProposer(cfg.controller), sample_start(rng), cfg, i) for i in range(4)]
    s = summarize(res, cfg.controller.pos_tol * 1e3, np.degrees(cfg.controller.yaw_tol))
    assert s["declared_success_rate"] == 1.0
    assert s["pos_err_mm"]["max"] < 30.0
    assert s["yaw_err_deg"]["max"] < 3.0
    for r in res:
        assert r.max_speed <= cfg.safety.v_max + 1e-9
