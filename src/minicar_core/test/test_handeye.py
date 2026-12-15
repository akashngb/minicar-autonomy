import math

import numpy as np
import pytest

from minicar_core.handeye import calibrate_base_camera, classic_handeye, station_pattern, synthesize_stations
from minicar_core.scene import TagSpec, camera_mount
from minicar_core.transforms import pose_error

TAG = TagSpec(tag_id=0, x=0.0, y=0.0, normal_yaw=0.0, height=0.22, size=0.12)
X_TRUE = camera_mount(0.12, 0.01, 0.20, math.radians(3), yaw=math.radians(2), roll=math.radians(1))
X_INIT = camera_mount(0.10, 0.0, 0.18, 0.0)  # "tape measure" guess: 2-3 cm, 3 deg off


def test_recovers_mount_with_exact_odometry(cam, rng):
    st, _ = synthesize_stations(cam, TAG, X_TRUE, station_pattern(15, rng), rng, odom_sigma_xy=0, odom_sigma_yaw=0)
    res = calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT, odom_sigma_xy=None, odom_sigma_yaw=None)
    dt, dR = pose_error(res.T_base_cam, X_TRUE)
    assert dt < 0.003 and math.degrees(dR) < 0.3
    assert res.rms_px < 0.5


def test_bundle_adjustment_beats_fixed_odometry(cam):
    fixed, ba = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        st, _ = synthesize_stations(cam, TAG, X_TRUE, station_pattern(18, rng), rng)
        r1 = calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT, odom_sigma_xy=None, odom_sigma_yaw=None)
        r2 = calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT)
        fixed.append(pose_error(r1.T_base_cam, X_TRUE)[0])
        ba.append(pose_error(r2.T_base_cam, X_TRUE)[0])
        assert r2.rms_px < 1.0
    assert np.mean(ba) < 0.5 * np.mean(fixed)
    assert np.max(ba) < 0.025


def test_classic_ax_xb_is_degenerate_for_planar_motion(cam, rng):
    """Camera height is unobservable from planar motion alone: OpenCV's AX=XB fails."""
    st, _ = synthesize_stations(cam, TAG, X_TRUE, station_pattern(15, rng), rng)
    X = classic_handeye(st)
    err = np.linalg.norm(X[:3, 3] - X_TRUE[:3, 3]) if np.all(np.isfinite(X)) else np.inf
    assert err > 0.05


def test_needs_three_stations(cam, rng):
    st, _ = synthesize_stations(cam, TAG, X_TRUE, station_pattern(2, rng), rng)
    with pytest.raises(ValueError):
        calibrate_base_camera(st, cam, TAG.size, TAG.height, X_INIT)
