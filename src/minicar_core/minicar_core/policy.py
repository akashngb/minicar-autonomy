"""Learned goal-conditioned policy: NumPy inference (no PyTorch needed on the car).

The policy maps the goal expressed in the robot frame plus the measured body
velocity to a proposed (v, ω). It is trained by behaviour cloning with DAgger
from the analytic controller (see ``policy_train.py``) and exported to
``.npz``. Its output is only a proposal. Stopping uses the same tolerance and
dwell check as the controller, and everything passes through the safety filter.

The interface ``propose(Observation) -> ControlOutput`` is the slot where a
larger model (e.g. a vision-language-action policy) would plug in.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .controller import ControllerParams, ControlOutput
from .transforms import se2_relative, wrap_angle

FEATURES = ("dx", "dy", "cos_dyaw", "sin_dyaw", "log_rho", "v_meas", "w_meas")
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), "data", "policy_v1.npz")


def features(odom_pose, goal_odom, v_meas: float, w_meas: float) -> np.ndarray:
    rel = se2_relative(np.asarray(odom_pose, float), np.asarray(goal_odom, float))  # goal in robot frame
    rho = math.hypot(rel[0], rel[1])
    return np.array(
        [rel[0], rel[1], math.cos(rel[2]), math.sin(rel[2]), math.log(rho + 1e-3), v_meas, w_meas],
        dtype=np.float32,
    )


@dataclass
class MLPWeights:
    layers: list  # [(W, b), ...]; W: (out, in)
    x_mean: np.ndarray
    x_std: np.ndarray
    y_scale: np.ndarray  # (v_max, w_max) of the tanh output
    meta: dict

    @classmethod
    def load(cls, path: str) -> "MLPWeights":
        z = np.load(path, allow_pickle=False)
        n = int(z["n_layers"])
        layers = [(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n)]
        meta = {k[5:]: str(z[k]) for k in z.files if k.startswith("meta_")}
        return cls(layers, z["x_mean"], z["x_std"], z["y_scale"], meta)

    def save(self, path: str) -> None:
        arrays = {"n_layers": np.array(len(self.layers))}
        for i, (W, b) in enumerate(self.layers):
            arrays[f"W{i}"], arrays[f"b{i}"] = W, b
        arrays.update(x_mean=self.x_mean, x_std=self.x_std, y_scale=self.y_scale)
        for k, v in self.meta.items():
            arrays[f"meta_{k}"] = np.array(str(v))
        np.savez(path, **arrays)


def mlp_forward(w: MLPWeights, x: np.ndarray) -> np.ndarray:
    """tanh MLP with a tanh-squashed, scaled output. x: (..., n_features)."""
    h = (np.asarray(x, np.float32) - w.x_mean) / w.x_std
    for i, (W, b) in enumerate(w.layers):
        h = h @ W.T + b
        h = np.tanh(h)  # hidden layers and the output squash
    return h * w.y_scale


class PolicyProposer:
    name = "policy"

    def __init__(self, weights: MLPWeights | str | None = None, params: ControllerParams | None = None):
        if weights is None or isinstance(weights, str):
            weights = MLPWeights.load(weights or DEFAULT_WEIGHTS)
        self.w = weights
        self.params = params or ControllerParams()
        self.reset()

    def reset(self):
        self._inside_since = None

    def propose(self, obs) -> ControlOutput:
        p = self.params
        goal, pose = obs.goal_odom, obs.odom_pose
        rho = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        yaw_err = wrap_angle(goal[2] - pose[2])
        inside = rho <= p.pos_tol and abs(yaw_err) <= p.yaw_tol
        if inside:
            if self._inside_since is None:
                self._inside_since = obs.t
            if obs.t - self._inside_since >= p.dwell:
                return ControlOutput(0.0, 0.0, "DONE", rho, yaw_err, True)
            return ControlOutput(0.0, 0.0, "HOLD", rho, yaw_err, False)
        self._inside_since = None
        v, w = mlp_forward(self.w, features(pose, goal, obs.v_meas, obs.w_meas))
        return ControlOutput(float(v), float(w), "POLICY", rho, yaw_err, False)
