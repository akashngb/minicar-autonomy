"""Full stack against the simulator: sim world + drivetrain/camera (sim backends) + perception + control + safety.

    ros2 launch minicar_bringup sim.launch.py mode:=controller|policy
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve, stack_nodes  # noqa: E402


def _setup(context):
    share = get_package_share_directory("minicar_bringup")
    profile = resolve(share, LaunchConfiguration("profile").perform(context))
    mode = LaunchConfiguration("mode").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    sim = Node(
        package="minicar_bringup", executable="sim_world", name="sim_world", output="screen",
        parameters=[{"profile": profile, "seed": seed,
                     "start_x": float(LaunchConfiguration("start_x").perform(context)),
                     "start_y": float(LaunchConfiguration("start_y").perform(context)),
                     "start_yaw_deg": float(LaunchConfiguration("start_yaw_deg").perform(context))}],
    )
    return [sim] + stack_nodes(profile, "sim", "sim", mode, {"camera": {"seed": seed}})


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("profile", default_value="sim_car.yaml"),
        DeclareLaunchArgument("mode", default_value="controller", description="controller | policy"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("start_x", default_value="1.2"),
        DeclareLaunchArgument("start_y", default_value="0.2"),
        DeclareLaunchArgument("start_yaw_deg", default_value="190.0"),
        OpaqueFunction(function=_setup),
    ])
