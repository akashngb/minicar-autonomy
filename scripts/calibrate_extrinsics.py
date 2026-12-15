#!/usr/bin/env python3
"""Camera-to-base (eye-in-hand) calibration from recorded stations.

    # capture 15-25 stations (tag in view; vary distance 0.6-1.3 m, lateral offset, heading):
    ros2 run minicar_bringup calib_capture --ros-args -p mode:=stations -p out_dir:=calib_stations
    python3 scripts/calibrate_extrinsics.py calib_stations/stations.yaml --profile src/minicar_bringup/config/car.yaml
    # --synthetic runs the same solver on rendered stations with a known answer (self-test)

Uses the profile's intrinsics, tag size and tag height, and its current
extrinsics as the initial guess. Prints the result, the residuals and a
YAML block to paste into the profile.
"""
import argparse
import json
import math

import numpy as np
import yaml

import _paths  # noqa: F401
from minicar_core.config import load_profile
from minicar_core.handeye import Station, calibrate_base_camera, station_pattern, synthesize_stations
from minicar_core.scene import R_LINK_OPTICAL, camera_mount
from minicar_core.tags import TagDetection, estimate_tag_pose
from minicar_core.transforms import R_to_quat, R_to_rpy, pose_error, se2_to_T

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("stations", nargs="?")
ap.add_argument("--profile", default="src/minicar_bringup/config/car.yaml")
ap.add_argument("--odom-sigma-mm", type=float, default=3.0, help="odometry noise per station move (1-sigma)")
ap.add_argument("--odom-sigma-deg", type=float, default=0.3)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--out", default="extrinsics.yaml")
args = ap.parse_args()

prof = load_profile(args.profile)
truth = None
if args.synthetic:
    tag = prof.tags[next(iter(prof.tags))]
    truth = camera_mount(0.12, 0.01, 0.20, math.radians(3), yaw=math.radians(2), roll=math.radians(1))
    rng = np.random.default_rng(0)
    stations, _ = synthesize_stations(prof.camera, tag, truth, station_pattern(20, rng), rng)
else:
    if not args.stations:
        ap.error("give stations.yaml or --synthetic")
    d = yaml.safe_load(open(args.stations))
    tag = prof.tags[int(d["tag_id"])]
    stations = []
    for s in d["stations"]:
        det = TagDetection(tag.tag_id, np.array(s["corners"], dtype=float))
        tp = estimate_tag_pose(det, tag.size, prof.camera)
        if tp is not None:
            stations.append(Station(se2_to_T(s["odom"]), det.corners, tp.T_cam_tag))

res = calibrate_base_camera(
    stations, prof.camera, tag.size, tag.height, prof.T_base_cam,
    odom_sigma_xy=args.odom_sigma_mm / 1e3, odom_sigma_yaw=math.radians(args.odom_sigma_deg),
)
T = res.T_base_cam
link_rpy = [math.degrees(a) for a in R_to_rpy(T[:3, :3] @ R_LINK_OPTICAL.T)]
report = {
    "stations": res.n_stations,
    "residual_rms_px": res.rms_px,
    "station_consistency_mm": res.consistency_mm,
    "station_consistency_deg": res.consistency_deg,
    "sigma_xyz_mm": [res.sigma[k] * 1e3 for k in ("x", "y", "z")],
    "sigma_rot_deg": [math.degrees(res.sigma[k]) for k in ("rx", "ry", "rz")],
    "xyz_m": T[:3, 3].tolist(),
    "camera_link_rpy_deg": link_rpy,
}
if truth is not None:
    dt, dR = pose_error(T, truth)
    report["synthetic_error_mm"], report["synthetic_error_deg"] = dt * 1e3, math.degrees(dR)
print(json.dumps(report, indent=1))
block = {"extrinsics": {"xyz": [round(v, 5) for v in T[:3, 3].tolist()],
                        "quat_xyzw": [round(v, 7) for v in R_to_quat(T[:3, :3]).tolist()]},
         "calibration": {k: report[k] for k in ("stations", "residual_rms_px", "station_consistency_mm")}}
with open(args.out, "w") as f:
    yaml.safe_dump(block, f, sort_keys=False)
print(f"\nwrote {args.out}; paste its 'extrinsics' block into {args.profile}")
if res.rms_px > 1.0:
    print("WARNING: residual > 1 px: check intrinsics, tag size/height, or stations where the car moved")
