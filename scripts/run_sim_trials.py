#!/usr/bin/env python3
"""Batch drive-to-pose trials in the rendered simulator (no ROS). SIMULATION RESULTS.

Each trial: random start 0.9-1.8 m from the tag (±0.45 m lateral, heading
±20° off the tag bearing), goal (0.5, 0, 180°) in the tag ground frame, full
loop (render → detect → localise → propose → safety → dynamics). Final error
is measured against simulator ground truth.

    python3 scripts/run_sim_trials.py --mode controller --n 100
    python3 scripts/run_sim_trials.py --mode policy --n 100
    python3 scripts/run_sim_trials.py --mode controller --n 100 --extrinsics-error 10,0.5
"""
import argparse
import math
import multiprocessing as mp
import os
import time

import numpy as np

import _paths
from minicar_core.policy import PolicyProposer
from minicar_core.sim import DiffDriveSim
from minicar_core.transforms import make_T, rot_z
from minicar_core.trials import ControllerProposer, EpisodeConfig, run_episode, sample_start, summarize, write_csv, write_json


def one(args):
    i, mode, seed, ext_err = args
    rng = np.random.default_rng(seed * 100003 + i)
    sim = DiffDriveSim(seed=seed * 100003 + i)
    start = sample_start(rng)
    cfg = EpisodeConfig()
    prop = PolicyProposer(params=cfg.controller) if mode == "policy" else ControllerProposer(cfg.controller)
    T_stack = None
    if ext_err is not None:
        dx_mm, dyaw_deg = ext_err
        T_stack = make_T(rot_z(math.radians(dyaw_deg)), [dx_mm / 1e3, 0, 0]) @ sim.T_base_cam
    return run_episode(sim, prop, start, cfg, trial=i, T_base_cam_stack=T_stack)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["controller", "policy"], default="controller")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--extrinsics-error", default=None,
                    help="'dx_mm,dyaw_deg': the stack uses a camera mount offset by this much")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    ext = tuple(float(v) for v in args.extrinsics_error.split(",")) if args.extrinsics_error else None
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        res = pool.map(one, [(i, args.mode, args.seed, ext) for i in range(args.n)])
    cfg = EpisodeConfig()
    s = summarize(res, cfg.controller.pos_tol * 1e3, math.degrees(cfg.controller.yaw_tol))
    s.update(source="simulation", mode=args.mode, seed=args.seed, extrinsics_error=args.extrinsics_error,
             goal=list(cfg.goal), command="python3 scripts/run_sim_trials.py " + " ".join(
                 f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items() if v not in (None, "") and k != "workers"),
             safety_max_speed=max(r.max_speed for r in res), v_max=cfg.safety.v_max,
             est_minus_true_pos_mm_median=float(np.median([abs(r.est_pos_err_mm - r.pos_err_mm) for r in res])),
             wall_time_s=time.time() - t0)
    name = f"trials_{args.mode}{('_' + args.tag) if args.tag else ''}"
    out = os.path.join(_paths.RESULTS, "sim")
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, name + ".csv"), res)
    write_json(os.path.join(out, name + ".json"), s)
    print(f"[SIMULATION] {args.mode}: n={s['n']} within tolerance {100 * s['within_tolerance_rate']:.0f}% | "
          f"pos err median {s['pos_err_mm']['median']:.1f} mm p95 {s['pos_err_mm']['p95']:.1f} mm max "
          f"{s['pos_err_mm']['max']:.1f} mm | yaw err median {s['yaw_err_deg']['median']:.2f} deg p95 "
          f"{s['yaw_err_deg']['p95']:.2f} deg | {s['wall_time_s']:.0f}s")


if __name__ == "__main__":
    main()
