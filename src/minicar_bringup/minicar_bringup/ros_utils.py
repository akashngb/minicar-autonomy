"""Small conversions shared by the nodes (no cv_bridge dependency)."""
from __future__ import annotations

import os

import numpy as np
from geometry_msgs.msg import Pose, Quaternion, TransformStamped
from minicar_core.config import Profile, load_profile
from minicar_core.transforms import R_to_quat, quat_to_R, rot_z
from sensor_msgs.msg import CameraInfo, Image


def share_dir() -> str:
    from ament_index_python.packages import get_package_share_directory

    return get_package_share_directory("minicar_bringup")


def resolve_profile(path: str) -> Profile:
    if not path:
        path = os.path.join(share_dir(), "config", "sim_car.yaml")
    elif not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(share_dir(), "config", path)
    return load_profile(path)


def stamp_to_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_quat(yaw: float) -> Quaternion:
    q = R_to_quat(rot_z(yaw))
    return Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])


def quat_yaw(q) -> float:
    R = quat_to_R([q.x, q.y, q.z, q.w])
    return float(np.arctan2(R[1, 0], R[0, 0]))


def T_to_pose(T: np.ndarray) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    q = R_to_quat(T[:3, :3])
    p.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
    return p


def T_to_transform(T: np.ndarray, parent: str, child: str, stamp) -> TransformStamped:
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (float(v) for v in T[:3, 3])
    q = R_to_quat(T[:3, :3])
    tf.transform.rotation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
    return tf


def image_to_msg(img: np.ndarray, stamp, frame_id: str) -> Image:
    m = Image()
    m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = img.shape[:2]
    if img.ndim == 2:
        m.encoding, m.step = "mono8", img.shape[1]
    else:
        m.encoding, m.step = "bgr8", img.shape[1] * 3
    m.data = np.ascontiguousarray(img).tobytes()
    return m


def msg_to_image(m: Image) -> np.ndarray:
    buf = np.frombuffer(m.data, np.uint8)
    if m.encoding == "mono8":
        return buf.reshape(m.height, m.step)[:, : m.width]
    if m.encoding in ("bgr8", "rgb8"):
        img = buf.reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
        return img[:, :, ::-1] if m.encoding == "rgb8" else img
    raise ValueError(f"unsupported encoding {m.encoding}")


def camera_info(cam, stamp, frame_id: str) -> CameraInfo:
    ci = CameraInfo()
    ci.header.stamp = stamp
    ci.header.frame_id = frame_id
    ci.width, ci.height = cam.width, cam.height
    ci.distortion_model = "plumb_bob"
    ci.d = [float(v) for v in cam.D]
    ci.k = [float(v) for v in cam.K.ravel()]
    ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    P = np.hstack([cam.K, np.zeros((3, 1))])
    ci.p = [float(v) for v in P.ravel()]
    return ci


def spin(node, executor=None) -> None:
    """Spin until shutdown; exit quietly on Ctrl-C / launch SIGINT."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    try:
        if executor is None:
            rclpy.spin(node)
        else:
            executor.add_node(node)
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
