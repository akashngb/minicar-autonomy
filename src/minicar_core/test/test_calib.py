import numpy as np

from minicar_core.calib import BoardSpec, calibrate_intrinsics, synth_board_views
from minicar_core.camera import CameraModel


def test_intrinsics_recovered_from_synthetic_views(cam, rng):
    board = BoardSpec()
    images, _ = synth_board_views(cam, board, 20, rng)
    res = calibrate_intrinsics(images, board)
    assert len(res.used_images) >= 18
    assert res.rms_px < 0.4
    k = res.camera.K
    assert abs(k[0, 0] - cam.K[0, 0]) / cam.K[0, 0] < 0.01
    assert abs(k[1, 1] - cam.K[1, 1]) / cam.K[1, 1] < 0.01
    assert abs(k[0, 2] - cam.K[0, 2]) < 4.0
    assert abs(k[1, 2] - cam.K[1, 2]) < 4.0
    assert abs(res.camera.D[0] - cam.D[0]) < 0.02


def test_camera_yaml_roundtrip(cam, tmp_path):
    p = tmp_path / "cam.yaml"
    cam.save(str(p))
    c2 = CameraModel.load(str(p))
    assert np.allclose(c2.K, cam.K) and np.allclose(c2.D, cam.D)
    assert (c2.width, c2.height) == (640, 480)
