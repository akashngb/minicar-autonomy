"""N trials with one command. Shuts everything down when the runner finishes.

    ros2 launch minicar_bringup trials.launch.py n_trials:=20 mode:=policy            # simulation
    ros2 launch minicar_bringup trials.launch.py backend:=real profile:=car.yaml      # real car, automatic placement

For manual placement or tape-measured errors on the real car (needs a
terminal), use scripts/run_real_trials.sh instead.
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve  # noqa: E402


def _setup(context):
    share = get_package_share_directory("minicar_bringup")
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    backend = lc("backend")
    default_profile = "sim_car.yaml" if backend == "sim" else "car.yaml"
    profile = resolve(share, lc("profile") or default_profile)
    stack = "sim.launch.py" if backend == "sim" else "robot.launch.py"
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", stack)),
        launch_arguments={"profile": profile, "mode": lc("mode"), "seed": lc("seed")}.items(),
    )
    runner = Node(
        package="minicar_bringup", executable="trial_runner", name="trial_runner", output="screen",
        parameters=[{
            "profile": profile, "backend": backend, "mode": lc("mode"), "n_trials": int(lc("n_trials")),
            "goal_x": float(lc("goal_x")), "goal_y": float(lc("goal_y")), "goal_yaw_deg": float(lc("goal_yaw_deg")),
            "seed": int(lc("seed")), "out_dir": lc("out_dir"), "placement": "auto", "measure": "none",
            "timeout": float(lc("timeout")),
        }],
    )
    stop = RegisterEventHandler(OnProcessExit(target_action=runner, on_exit=[EmitEvent(event=Shutdown())]))
    return [include, runner, stop]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="sim", description="sim | real"),
        DeclareLaunchArgument("profile", default_value=""),
        DeclareLaunchArgument("mode", default_value="controller", description="controller | policy"),
        DeclareLaunchArgument("n_trials", default_value="10"),
        DeclareLaunchArgument("goal_x", default_value="0.5"),
        DeclareLaunchArgument("goal_y", default_value="0.0"),
        DeclareLaunchArgument("goal_yaw_deg", default_value="180.0"),
        DeclareLaunchArgument("timeout", default_value="60.0"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("out_dir", default_value=""),
        OpaqueFunction(function=_setup),
    ])
