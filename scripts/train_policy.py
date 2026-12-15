#!/usr/bin/env python3
"""Train the learned policy (BC + DAgger) and export NumPy weights.

    python3 scripts/train_policy.py            # writes src/minicar_core/minicar_core/data/policy_v1.npz
"""
import argparse
import json
import os
import time

import _paths  # noqa: F401
from minicar_core.policy import DEFAULT_WEIGHTS
from minicar_core.policy_train import TrainConfig, train

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", default=DEFAULT_WEIGHTS)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--iters", type=int, default=TrainConfig.dagger_iters)
ap.add_argument("--episodes", type=int, default=TrainConfig.episodes_per_iter)
args = ap.parse_args()

cfg = TrainConfig(seed=args.seed, dagger_iters=args.iters, episodes_per_iter=args.episodes)
t0 = time.time()
w = train(cfg)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
w.save(args.out)
print(f"saved {args.out} in {time.time() - t0:.0f}s")
print(json.dumps(w.meta, indent=1))
