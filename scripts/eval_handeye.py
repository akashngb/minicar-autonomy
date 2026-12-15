#!/usr/bin/env python3
"""Camera-to-base calibration on rendered stations with known transforms. SIMULATION RESULTS.

20 stations per run, odometry random walk of 3 mm / 0.3° per station,
initial guess 2-3 cm and 3° off. Compares the bundle adjustment (odometry
refined), the same solver with odometry taken as exact, and OpenCV's
classic AX=XB (Park), which is degenerate for planar motion.

    python3 scripts/eval_handeye.py
"""
import math
import os

import cv2
import numpy as np

import _paths
from minicar_core.camera import CameraModel
from minicar_core.handeye import calibrate_base_camera, classic_handeye, station_pattern, synthesize_stations
from minicar_core.scene import TagSpec, camera_mount
from minicar_core.transforms import pose_error
from minicar_core.trials import write_json

cam = CameraModel.from_fov(640, 480, 70.0, D=[-0.25, 0.08, 0.001, -0.0005, -0.01])
TAG = TagSpec(tag_id=0, x=0.0, y=0.0, normal_yaw=0.0, height=0.22, size=0.12)
X_TRUE = camera_mount(0.12, 0.01, 0.20, math.radians(3), yaw=math.radians(2), roll=math.radians(1))
X_INIT = camera_mount(0.10, 0.0, 0.18, 0.0)
rows = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    st, _ = synthesize_stations(cam, TAG, X_TRUE, station_pattern(20, rng), rng)
    ba = calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT)
    fx = calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT, odom_sigma_xy=None, odom_sigma_yaw=None)
    cl = classic_handeye(st, cv2.CALIB_HAND_EYE_PARK)
    ts = classic_handeye(st, cv2.CALIB_HAND_EYE_TSAI)
    e_ba, e_fx = pose_error(ba.T_base_cam, X_TRUE), pose_error(fx.T_base_cam, X_TRUE)
    e_cl = pose_error(cl, X_TRUE) if np.all(np.isfinite(cl)) else (float("nan"), float("nan"))
    e_ts = pose_error(ts, X_TRUE) if np.all(np.isfinite(ts)) else (float("nan"), float("nan"))
    rows.append({
        "seed": seed, "stations": ba.n_stations,
        "ba_trans_mm": e_ba[0] * 1e3, "ba_rot_deg": math.degrees(e_ba[1]),
        "ba_rms_px": ba.rms_px, "ba_consistency_mm": ba.consistency_mm, "ba_consistency_deg": ba.consistency_deg,
        "ba_sigma_xyz_mm": [ba.sigma[k] * 1e3 for k in ("x", "y", "z")],
        "fixed_trans_mm": e_fx[0] * 1e3, "fixed_rot_deg": math.degrees(e_fx[1]), "fixed_rms_px": fx.rms_px,
        "park_trans_mm": e_cl[0] * 1e3, "park_rot_deg": math.degrees(e_cl[1]),
        "tsai_trans_mm": e_ts[0] * 1e3, "tsai_rot_deg": math.degrees(e_ts[1]),
    })
    r = rows[-1]
    print(f"[SIMULATION] seed {seed}: BA {r['ba_trans_mm']:.1f} mm {r['ba_rot_deg']:.2f} deg (rms {r['ba_rms_px']:.2f} px) | "
          f"fixed-odom {r['fixed_trans_mm']:.1f} mm | AX=XB Park {r['park_trans_mm']:.0f} mm, Tsai {r['tsai_trans_mm']:.0f} mm")


def med(k):
    v = np.array([r[k] for r in rows], dtype=float)
    ok = v[np.isfinite(v)]
    return {"median": float(np.median(ok)) if ok.size else None,
            "p95": float(np.percentile(ok, 95)) if ok.size else None,
            "failed_nan": int(np.sum(~np.isfinite(v))), "runs": int(v.size)}


out = {"source": "simulation", "command": "python3 scripts/eval_handeye.py", "runs": rows,
       "summary": {k: med(k) for k in ("ba_trans_mm", "ba_rot_deg", "ba_rms_px", "ba_consistency_mm",
                                        "fixed_trans_mm", "fixed_rot_deg", "park_trans_mm", "tsai_trans_mm",
                                        "tsai_rot_deg")}}
os.makedirs(os.path.join(_paths.RESULTS, "sim"), exist_ok=True)
write_json(os.path.join(_paths.RESULTS, "sim", "handeye.json"), out)
print(out["summary"])
