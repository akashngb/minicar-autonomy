from glob import glob

from setuptools import find_packages, setup

package_name = "minicar_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    description="Bringup for the minicar: HAL nodes, perception, control, trials, launch files.",
    license="MIT",
    entry_points={
        "console_scripts": [
            f"{n} = minicar_bringup.{m}:main"
            for n, m in [
                ("sim_world", "sim_world"),
                ("drivetrain", "drivetrain"),
                ("camera", "camera"),
                ("odometry", "odometry"),
                ("tag_localizer", "tag_localizer"),
                ("drive_to_pose", "drive_to_pose"),
                ("trial_runner", "trial_runner"),
                ("calib_capture", "calib_capture"),
            ]
        ],
    },
)
