#!/usr/bin/env python3
"""Intrinsic calibration on rendered checkerboards with known K, D. SIMULATION RESULTS.

    python3 scripts/eval_intrinsics.py
"""
import os

import numpy as np

import _paths
from minicar_core.calib import BoardSpec, calibrate_intrinsics, synth_board_views
from minicar_core.camera import CameraModel
from minicar_core.trials import write_json

D = [-0.25, 0.08, 0.001, -0.0005, -0.01]
cam = CameraModel.from_fov(640, 480, 70.0, D=D)
board = BoardSpec()
runs = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    imgs, _ = synth_board_views(cam, board, 25, rng)
    res = calibrate_intrinsics(imgs, board)
    K = res.camera.K
    runs.append({
        "seed": seed, "views_used": len(res.used_images), "rms_px": res.rms_px,
        "fx_err_px": K[0, 0] - cam.K[0, 0], "fy_err_px": K[1, 1] - cam.K[1, 1],
        "cx_err_px": K[0, 2] - cam.K[0, 2], "cy_err_px": K[1, 2] - cam.K[1, 2],
        "k1_err": float(res.camera.D[0] - cam.D[0]),
    })
    print(f"[SIMULATION] seed {seed}: rms {res.rms_px:.3f} px, fx err {runs[-1]['fx_err_px']:+.2f} px, "
          f"cx err {runs[-1]['cx_err_px']:+.2f} px, cy err {runs[-1]['cy_err_px']:+.2f} px")
agg = {k: float(np.mean(np.abs([r[k] for r in runs]))) for k in runs[0] if k.endswith("_px") or k == "k1_err"}
out = {"source": "simulation", "command": "python3 scripts/eval_intrinsics.py",
       "true_fx": cam.K[0, 0], "board": vars(board), "views_per_run": 25, "runs": runs, "mean_abs": agg}
os.makedirs(os.path.join(_paths.RESULTS, "sim"), exist_ok=True)
write_json(os.path.join(_paths.RESULTS, "sim", "intrinsics.json"), out)
