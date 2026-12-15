import math

import numpy as np
import pytest

from minicar_core.render import Photometric, Renderer
from minicar_core.scene import TagSpec, T_tag_ground, camera_mount
from minicar_core.tags import TagDetector, detect_tag_poses, tag_object_points
from minicar_core.transforms import T_to_se2, inv_T, pose_error, se2_to_T, wrap_angle

TAG = TagSpec(tag_id=7, x=0.0, y=0.0, normal_yaw=0.0, height=0.22, size=0.12)
MOUNT = camera_mount(0.12, 0.0, 0.20, 0.0)


def _view(rng, d, lateral=0.25, yaw=0.3):
    return se2_to_T((d, rng.uniform(-lateral, lateral) * d, math.pi + rng.uniform(-yaw, yaw)))


def test_corner_order_matches_projection(cam, rng):
    r = Renderer(cam)
    T_world_cam = se2_to_T((0.6, 0.0, math.pi)) @ MOUNT
    img = r.render(T_world_cam, [TAG.quad()], Photometric(noise_sigma=0, blur_sigma=0), rng)
    dets = TagDetector().detect(img)
    assert [d.tag_id for d in dets] == [7]
    T_cam_tag = inv_T(T_world_cam) @ TAG.T_world_tag()
    pc = (T_cam_tag[:3, :3] @ tag_object_points(TAG.size).T).T + T_cam_tag[:3, 3]
    assert np.max(np.linalg.norm(cam.project(pc) - dets[0].corners, axis=1)) < 0.35


@pytest.mark.parametrize("dist,max_med_mm,max_med_deg", [(0.5, 4.0, 1.0), (1.0, 15.0, 3.0), (2.0, 60.0, 15.0)])
def test_pose_accuracy_vs_distance(cam, rng, dist, max_med_mm, max_med_deg):
    """6-DoF pose of a rendered tag against ground truth, binned by distance."""
    r = Renderer(cam)
    det = TagDetector()
    errs = []
    for _ in range(12):
        T_world_base = _view(rng, dist, lateral=0.15, yaw=0.2)
        T_world_cam = T_world_base @ MOUNT
        poses = detect_tag_poses(r.render(T_world_cam, [TAG.quad()], rng=rng), cam, {7: TAG.size}, det)
        assert poses, "tag not detected"
        dt, dR = pose_error(poses[0].T_cam_tag, inv_T(T_world_cam) @ TAG.T_world_tag())
        errs.append((dt * 1e3, math.degrees(dR)))
    med = np.median(np.array(errs), axis=0)
    assert med[0] < max_med_mm and med[1] < max_med_deg, med


def test_planar_goal_frame_estimate(cam, rng):
    """Tag ground frame in the base frame (what the controller uses)."""
    r = Renderer(cam)
    T_world_base = se2_to_T((0.7, 0.1, math.pi + 0.15))
    img = r.render(T_world_base @ MOUNT, [TAG.quad()], rng=rng)
    p = detect_tag_poses(img, cam, TAG.size)[0]
    est = T_to_se2(MOUNT @ p.T_cam_tag @ T_tag_ground(TAG.height))
    true = T_to_se2(inv_T(T_world_base) @ TAG.T_world_ground())
    assert np.hypot(*(est[:2] - true[:2])) < 0.01
    assert abs(wrap_angle(est[2] - true[2])) < math.radians(2)


def test_unknown_size_is_skipped(cam, rng):
    r = Renderer(cam)
    img = r.render(se2_to_T((0.6, 0, math.pi)) @ MOUNT, [TAG.quad()], rng=rng)
    assert detect_tag_poses(img, cam, {3: 0.1}) == []


def test_no_tag_no_detection(cam, rng):
    r = Renderer(cam)
    img = r.render(se2_to_T((0.6, 0, 0.0)) @ MOUNT, [TAG.quad()], rng=rng)  # facing away
    assert detect_tag_poses(img, cam, TAG.size) == []
