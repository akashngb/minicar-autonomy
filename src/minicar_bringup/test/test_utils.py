import numpy as np

from minicar_bringup.ros_utils import camera_info, image_to_msg, msg_to_image
from minicar_bringup.trial_runner import FIELDS, summarize_rows
from minicar_core.camera import CameraModel


def test_image_roundtrip_mono_and_bgr():
    g = (np.arange(48 * 64) % 251).astype(np.uint8).reshape(48, 64)
    assert np.array_equal(msg_to_image(image_to_msg(g, _stamp(), "c")), g)
    c = np.dstack([g, g // 2, g // 3])
    assert np.array_equal(msg_to_image(image_to_msg(c, _stamp(), "c")), c)


def _stamp():
    from builtin_interfaces.msg import Time

    return Time()


def test_camera_info_matches_model():
    cam = CameraModel.from_fov(640, 480, 70.0, D=[0.1, 0, 0, 0, 0])
    ci = camera_info(cam, _stamp(), "camera_optical")
    assert np.allclose(np.array(ci.k).reshape(3, 3), cam.K) and ci.d[0] == 0.1


def test_summary_counts_sources():
    rows = []
    for i, (pe, ye) in enumerate([(5.0, 0.5), (25.0, 0.5), (10.0, 3.0)]):
        r = dict.fromkeys(FIELDS, "")
        r.update(success=True, true_pos_err_mm=pe, true_yaw_err_deg=ye, est_pos_err_mm=pe, est_yaw_err_deg=ye)
        rows.append(r)
    s = summarize_rows(rows, 20.0, 2.0)
    assert s["n"] == 3 and abs(s["true_within_tolerance_rate"] - 1 / 3) < 1e-9
    assert "meas_pos_err_mm" not in s
