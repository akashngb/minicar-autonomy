"""Full stack on the real car: serial drivetrain (stub until the protocol is supplied) + V4L2 camera.

    ros2 launch minicar_bringup robot.launch.py profile:=car.yaml camera_device:=/dev/video0 port:=/dev/ttyUSB0
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve, stack_nodes  # noqa: E402


def _setup(context):
    share = get_package_share_directory("minicar_bringup")
    profile = resolve(share, LaunchConfiguration("profile").perform(context))
    return stack_nodes(
        profile, "serial", "v4l2", LaunchConfiguration("mode").perform(context),
        {"drivetrain": {"port": LaunchConfiguration("port").perform(context)},
         "camera": {"device": LaunchConfiguration("camera_device").perform(context)}},
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("profile", default_value="car.yaml"),
        DeclareLaunchArgument("mode", default_value="controller"),
        DeclareLaunchArgument("port", default_value="/dev/ttyUSB0"),
        DeclareLaunchArgument("camera_device", default_value="/dev/video0"),
        OpaqueFunction(function=_setup),
    ])
