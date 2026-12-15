import math

import numpy as np
import pytest
import yaml

from minicar_core.config import load_profile
from minicar_core.hal import NotConfiguredError, SerialDrivetrain


def test_profile_loads(tmp_path, cam):
    cam.save(str(tmp_path / "cam.yaml"))
    prof = {
        "name": "t",
        "drivetrain": {"wheel_radius": 0.08, "track_width": 0.3},
        "camera": {"calibration_file": "cam.yaml"},
        "extrinsics": {"xyz": [0.1, 0, 0.2], "camera_link_rpy_deg": [0, 5, 0]},
        "tags": [{"id": 3, "size": 0.1, "height": 0.2}],
        "controller": {"pos_tol": 0.03, "yaw_tol_deg": 3.0},
        "safety": {"v_max": 0.3},
    }
    p = tmp_path / "car.yaml"
    p.write_text(yaml.safe_dump(prof))
    P = load_profile(str(p))
    assert P.drivetrain.track_width == 0.3
    assert P.tags[3].size == 0.1
    assert P.controller.yaw_tol == pytest.approx(math.radians(3))
    assert P.safety.v_max == 0.3
    # optical z axis points forward and 5 deg down
    z = P.T_base_cam[:3, 2]
    assert z[0] > 0.99 and z[2] == pytest.approx(-math.sin(math.radians(5)))
    assert np.allclose(P.camera.K, cam.K)


def test_unknown_keys_rejected(tmp_path):
    prof = {
        "drivetrain": {"wheel_radius": 0.08, "typo_key": 1},
        "camera": {"width": 640, "height": 480, "hfov_deg": 70},
        "extrinsics": {"xyz": [0, 0, 0], "rpy_deg": [0, 0, 0]},
    }
    p = tmp_path / "car.yaml"
    p.write_text(yaml.safe_dump(prof))
    with pytest.raises(ValueError):
        load_profile(str(p))


def test_serial_drivetrain_is_an_explicit_stub():
    with pytest.raises(NotConfiguredError):
        SerialDrivetrain("/dev/null")
