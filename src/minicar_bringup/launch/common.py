"""Shared launch helpers: load the profile and build the node list."""
import os

import yaml
from launch_ros.actions import Node


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(share, profile):
    if os.path.isabs(profile) or os.path.exists(profile):
        return os.path.abspath(profile)
    return os.path.join(share, "config", profile)


def extrinsics_args(prof):
    """static_transform_publisher args for base_link -> camera_optical."""
    from minicar_core.config import _transform
    from minicar_core.transforms import R_to_quat

    T = _transform(prof["extrinsics"])
    q = R_to_quat(T[:3, :3])
    xyz = T[:3, 3]
    return [
        "--x", str(xyz[0]), "--y", str(xyz[1]), "--z", str(xyz[2]),
        "--qx", str(q[0]), "--qy", str(q[1]), "--qz", str(q[2]), "--qw", str(q[3]),
        "--frame-id", "base_link", "--child-frame-id", "camera_optical",
    ]


def stack_nodes(profile_path, drivetrain_backend, camera_backend, mode, extra=None):
    extra = extra or {}
    prof = load_yaml(profile_path)
    safety = {k: float(v) for k, v in prof.get("safety", {}).items()}
    p = {"profile": profile_path}
    nodes = [
        Node(package="minicar_bringup", executable="drivetrain", name="drivetrain",
             parameters=[{**p, "backend": drivetrain_backend, **extra.get("drivetrain", {})}], output="screen"),
        Node(package="minicar_bringup", executable="camera", name="camera",
             parameters=[{**p, "backend": camera_backend, **extra.get("camera", {})}], output="screen"),
        Node(package="minicar_bringup", executable="odometry", name="odometry", parameters=[p], output="screen"),
        Node(package="minicar_bringup", executable="tag_localizer", name="tag_localizer", parameters=[p],
             output="screen"),
        Node(package="minicar_bringup", executable="drive_to_pose", name="drive_to_pose",
             parameters=[{**p, "mode": mode}], output="screen"),
        Node(package="minicar_safety", executable="safety_filter_node", name="safety_filter",
             parameters=[safety], output="screen"),
        Node(package="tf2_ros", executable="static_transform_publisher", name="camera_extrinsics",
             arguments=extrinsics_args(prof), output="log"),
    ]
    return nodes
