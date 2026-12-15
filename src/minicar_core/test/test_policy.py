import math

import numpy as np
import pytest

from minicar_core.controller import ControllerParams
from minicar_core.policy import DEFAULT_WEIGHTS, MLPWeights, PolicyProposer, features, mlp_forward
from minicar_core.safety import SafetyFilter
from minicar_core.sim import DiffDriveSim
from minicar_core.trials import Observation, run_episode, sample_start


def test_shipped_weights_load_and_are_finite():
    w = MLPWeights.load(DEFAULT_WEIGHTS)
    assert len(w.layers) == 3
    assert all(np.all(np.isfinite(W)) for W, _ in w.layers)
    assert "DAgger" in w.meta["trainer"]


def test_output_is_bounded_by_construction():
    w = MLPWeights.load(DEFAULT_WEIGHTS)
    x = np.random.default_rng(0).normal(0, 100, (1000, 7)).astype(np.float32)
    y = mlp_forward(w, x)
    assert np.all(np.abs(y[:, 0]) <= w.y_scale[0] + 1e-6) and np.all(np.abs(y[:, 1]) <= w.y_scale[1] + 1e-6)


def test_numpy_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from minicar_core.policy_train import export, torch_forward

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 16), torch.nn.Tanh(), torch.nn.Linear(16, 16), torch.nn.Tanh(),
        torch.nn.Linear(16, 2), torch.nn.Tanh(),
    )
    w = export(model, np.zeros(7, np.float32), np.ones(7, np.float32), np.array([0.3, 1.5], np.float32), {})
    p = tmp_path / "w.npz"
    w.save(str(p))
    w2 = MLPWeights.load(str(p))
    x = np.random.default_rng(1).normal(size=(64, 7)).astype(np.float32)
    assert np.allclose(mlp_forward(w2, x), torch_forward(model, w, x), atol=1e-5)


def test_features_are_frame_invariant():
    a = features([0, 0, 0], [1, 0.5, 0.3], 0.1, 0.2)
    # rotate and translate both poses together
    c, s = math.cos(1.0), math.sin(1.0)
    p = [2.0, -1.0, 1.0]
    g = [2.0 + c * 1 - s * 0.5, -1.0 + s * 1 + c * 0.5, 1.3]
    assert np.allclose(a, features(p, g, 0.1, 0.2), atol=1e-5)


def test_proposer_holds_then_finishes_inside_tolerance():
    pp = PolicyProposer(params=ControllerParams(dwell=0.3))
    g = np.array([0.5, 0.0, math.pi])
    assert pp.propose(Observation(0.0, g, g, 0.0, 0.0)).phase == "HOLD"
    assert pp.propose(Observation(0.35, g, g, 0.0, 0.0)).done


def test_policy_proposals_always_pass_through_safety():
    """Whatever the policy says, what reaches the wheels respects the limits."""
    pp = PolicyProposer()
    f = SafetyFilter()
    rng = np.random.default_rng(0)
    for k in range(500):
        obs = Observation(k * 0.05, rng.normal(0, 2, 3), rng.normal(0, 2, 3), rng.normal(0, 2), rng.normal(0, 5))
        out = pp.propose(obs)
        f.propose(out.v, out.w, obs.t)
        v, w = f.update(obs.t)
        assert abs(v) <= f.lim.v_max + 1e-9 and abs(w) <= f.lim.w_max + 1e-9


@pytest.mark.slow
def test_policy_closed_loop_reaches_goal():
    sim = DiffDriveSim(seed=3)
    rng = np.random.default_rng(3)
    for i in range(3):
        r = run_episode(sim, PolicyProposer(), sample_start(rng), trial=i)
        assert r.success
        assert r.pos_err_mm < 30.0 and r.yaw_err_deg < 3.0
