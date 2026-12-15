from setuptools import find_packages, setup

package_name = "minicar_core"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={package_name: ["data/*"]},
    include_package_data=True,
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["numpy", "scipy", "pyyaml"],
    extras_require={"train": ["torch"]},
    zip_safe=True,
    description="ROS-free algorithms for the minicar autonomy stack.",
    license="MIT",
    tests_require=["pytest"],
)
