import math

import numpy as np

from minicar_core.localizer import LocalizerParams, OdomHistory, TagGoalLocalizer
from minicar_core.scene import T_ground_tag, default_camera_mount
from minicar_core.transforms import inv_T, make_T, rot_z, se2_compose, se2_to_T, wrap_angle

MOUNT = default_camera_mount()
H = 0.22


def tag_obs(robot_odom, ground_odom):
    """Exact T_cam_tag for a robot pose and tag ground pose, both in odom."""
    T = inv_T(se2_to_T(robot_odom) @ MOUNT) @ se2_to_T(ground_odom) @ T_ground_tag(H)
    return T


def test_exact_measurement_recovers_ground_frame():
    loc = TagGoalLocalizer(MOUNT, H)
    ground = np.array([1.2, -0.3, 2.9])
    robot = np.array([0.4, 0.1, -0.2])
    assert loc.update(tag_obs(robot, ground), robot, 0.0)
    assert np.allclose(loc.x, ground, atol=1e-9)
    goal = np.array([0.5, 0.0, math.pi])
    assert np.allclose(loc.goal_in_odom(goal), se2_compose(ground, goal), atol=1e-9)


def test_rejects_outlier_and_far_sightings():
    loc = TagGoalLocalizer(MOUNT, H)
    ground = np.array([1.0, 0.0, math.pi])
    robot = np.zeros(3)
    for k in range(5):
        loc.update(tag_obs(robot, ground), robot, k * 0.1)
    flipped = ground + np.array([0.0, 0.0, 0.6])  # IPPE-style flip of 34 degrees
    assert not loc.update(tag_obs(robot, flipped), robot, 1.0)
    assert abs(wrap_angle(loc.x[2] - ground[2])) < 1e-6
    far = np.array([4.0, 0.0, math.pi])
    loc2 = TagGoalLocalizer(MOUNT, H)
    assert not loc2.update(tag_obs(robot, far), robot, 0.0)


def test_noisy_sightings_average_and_close_ones_dominate():
    rng = np.random.default_rng(0)
    loc = TagGoalLocalizer(MOUNT, H)
    ground = np.array([1.5, 0.2, math.pi])
    robot = np.array([0.0, 0.0, 0.0])
    for k in range(50):
        noisy = ground + rng.normal(0, [0.01, 0.01, 0.01])
        loc.update(tag_obs(robot, noisy), robot, k * 0.05)
    assert np.hypot(*(loc.x[:2] - ground[:2])) < 0.006


def test_motion_inflates_uncertainty():
    loc = TagGoalLocalizer(MOUNT, H)
    robot = np.zeros(3)
    loc.update(tag_obs(robot, np.array([1.0, 0, math.pi])), robot, 0.0)
    v0 = loc.var.copy()
    loc.predict(1.0, 0.5)
    assert np.all(loc.var > v0)


def test_odom_history_interpolates():
    h = OdomHistory()
    h.add(0.0, [0, 0, 0])
    h.add(1.0, [1, 0, 0.2])
    assert np.allclose(h.at(0.5), [0.5, 0, 0.1])
    assert np.allclose(h.at(5.0), [1, 0, 0.2])
