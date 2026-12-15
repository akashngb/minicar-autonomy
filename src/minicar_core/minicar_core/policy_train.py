"""Train the goal-conditioned policy: behaviour cloning + DAgger from the analytic controller.

Requires PyTorch (training only). Rollouts use the drivetrain simulator
without rendering, with the true pose as the observation and domain
randomisation over motor lag, deadband, slip and geometry mismatch. The
rendered perception loop is used only for evaluation, so the evaluation
includes perception noise that the policy never saw in training.

DAgger (Ross et al., 2011): each iteration rolls out a mixture of expert and
learner, labels every visited state with the expert's action, aggregates the
data and retrains. This fixes the compounding errors of plain BC.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .controller import ControllerParams, DriveToPoseController
from .diffdrive import WheelOdometry, twist_to_wheels
from .policy import FEATURES, MLPWeights, features, mlp_forward
from .safety import SafetyFilter, SafetyLimits
from .sim import DiffDriveSim, SimParams
from .transforms import wrap_angle


@dataclass
class TrainConfig:
    seed: int = 0
    hidden: int = 64
    dagger_iters: int = 6
    episodes_per_iter: int = 60
    epochs: int = 60
    lr: float = 3e-3
    batch: int = 512
    control_dt: float = 0.05
    episode_s: float = 20.0
    beta0: float = 1.0  # expert mixing at iteration 0, decays geometrically
    beta_decay: float = 0.5


def _random_sim(rng) -> DiffDriveSim:
    sp = SimParams(
        radius_scale_l=rng.uniform(0.98, 1.02),
        radius_scale_r=rng.uniform(0.98, 1.02),
        track_scale=rng.uniform(0.96, 1.05),
        motor_tau=rng.uniform(0.05, 0.2),
        deadband=rng.uniform(0.0, 0.6),
        slip_sigma=rng.uniform(0.0, 0.02),
    )
    return DiffDriveSim(sp, render=False, seed=int(rng.integers(1 << 30)))


def _random_task(rng):
    goal = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-math.pi, math.pi)])
    r = rng.uniform(0.05, 1.8)
    a = rng.uniform(-math.pi, math.pi)
    start = np.array([goal[0] + r * math.cos(a), goal[1] + r * math.sin(a), rng.uniform(-math.pi, math.pi)])
    return start, goal


def rollout(rng, ctrl_params, safety_limits, policy: MLPWeights | None, beta: float, cfg: TrainConfig):
    """One episode; returns (features, expert actions). Observation = true pose."""
    sim = _random_sim(rng)
    start, goal = _random_task(rng)
    sim.reset(start)
    expert = DriveToPoseController(ctrl_params)
    safety = SafetyFilter(safety_limits)
    odo = WheelOdometry(sim.p.nominal)
    odo.update(*sim.encoder_ticks(), 0.0)
    X, Y = [], []
    t = 0.0
    use_expert = rng.random() < beta  # per-episode mixing
    while t < cfg.episode_s:
        x = features(sim.pose, goal, odo.v, odo.w)
        e = expert.update(sim.pose, goal, t)
        if e.done:
            break
        if e.phase != "DONE" and not (e.v == 0.0 and e.w == 0.0 and e.rho <= ctrl_params.pos_tol):
            X.append(x)
            Y.append((e.v, e.w))
        if use_expert or policy is None:
            v, w = e.v, e.w
        else:
            v, w = mlp_forward(policy, x)
        safety.propose(float(v), float(w), t)
        v, w = safety.update(t)
        sim.set_wheel_command(*twist_to_wheels(v, w, sim.p.nominal))
        sim.step(cfg.control_dt)
        t = sim.t
        odo.update(*sim.encoder_ticks(), t)
    return X, Y


def train(cfg: TrainConfig | None = None, ctrl_params: ControllerParams | None = None, log=print) -> MLPWeights:
    import torch
    from torch import nn

    cfg = cfg or TrainConfig()
    ctrl_params = ctrl_params or ControllerParams()
    limits = SafetyLimits()
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    y_scale = np.array([ctrl_params.v_max, ctrl_params.w_max], np.float32)

    model = nn.Sequential(
        nn.Linear(len(FEATURES), cfg.hidden), nn.Tanh(),
        nn.Linear(cfg.hidden, cfg.hidden), nn.Tanh(),
        nn.Linear(cfg.hidden, 2), nn.Tanh(),
    )
    X_all, Y_all = [], []
    weights = None
    x_mean = x_std = None
    for it in range(cfg.dagger_iters):
        t0 = time.time()
        beta = cfg.beta0 * cfg.beta_decay**it
        n0 = len(X_all)
        for _ in range(cfg.episodes_per_iter):
            X, Y = rollout(rng, ctrl_params, limits, weights, beta, cfg)
            X_all += X
            Y_all += Y
        X = np.array(X_all, np.float32)
        Y = np.array(Y_all, np.float32) / y_scale
        if x_mean is None:
            x_mean, x_std = X.mean(0), X.std(0) + 1e-3
        Xt = torch.from_numpy((X - x_mean) / x_std)
        Yt = torch.from_numpy(np.clip(Y, -0.995, 0.995))
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
        for _ in range(cfg.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), cfg.batch):
                idx = perm[i : i + cfg.batch]
                loss = nn.functional.mse_loss(model(Xt[idx]), Yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        with torch.no_grad():
            full = float(nn.functional.mse_loss(model(Xt), Yt))
        weights = export(model, x_mean, x_std, y_scale, {"dagger_iter": it, "samples": len(X_all)})
        log(f"iter {it}: beta={beta:.3f} +{len(X_all) - n0} samples (total {len(X_all)}) "
            f"mse={full:.5f} [{time.time() - t0:.1f}s]")
    weights.meta.update(
        {
            "features": ",".join(FEATURES),
            "trainer": "BC+DAgger from DriveToPoseController",
            "seed": cfg.seed,
            "dagger_iters": cfg.dagger_iters,
            "episodes_per_iter": cfg.episodes_per_iter,
            "hidden": cfg.hidden,
        }
    )
    return weights


def export(model, x_mean, x_std, y_scale, meta) -> MLPWeights:
    linears = [m for m in model if hasattr(m, "weight")]
    layers = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in linears]
    return MLPWeights(layers, x_mean.astype(np.float32), x_std.astype(np.float32), y_scale, dict(meta))


def torch_forward(model, w: MLPWeights, x: np.ndarray) -> np.ndarray:
    """Reference forward pass in PyTorch (for the NumPy parity test)."""
    import torch

    with torch.no_grad():
        xt = torch.from_numpy((np.asarray(x, np.float32) - w.x_mean) / w.x_std)
        return model(xt).numpy() * w.y_scale


__all__ = ["TrainConfig", "train", "export", "rollout", "torch_forward", "wrap_angle"]
