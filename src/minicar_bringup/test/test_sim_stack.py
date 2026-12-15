"""launch_testing: the full simulated stack comes up, is wired safely, and drives to a tag.

Checks:
  * camera, odometry and the filtered command stream are live;
  * /cmd_vel has exactly one publisher, the safety filter;
  * proposals come only from drive_to_pose;
  * a DriveToTag goal succeeds, and the simulator's ground truth confirms it;
  * the e-stop zeroes /cmd_vel while a proposer keeps asking to move.
"""
import math
import os
import threading
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from launch.launch_description_sources import PythonLaunchDescriptionSource
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from minicar_core.config import load_profile
from minicar_core.transforms import T_to_se2, inv_T, se2_relative, se2_to_T, wrap_angle
from minicar_interfaces.action import DriveToTag


@pytest.mark.launch_test
def generate_test_description():
    share = get_package_share_directory("minicar_bringup")
    sim = launch.actions.IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", "sim.launch.py")),
        launch_arguments={"mode": "controller", "start_x": "1.1", "start_y": "-0.15", "start_yaw_deg": "175"}.items(),
    )
    return launch.LaunchDescription([sim, launch_testing.actions.ReadyToTest()])


class TestSimStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("test_sim_stack")
        cls.ex = SingleThreadedExecutor()
        cls.ex.add_node(cls.node)
        cls.th = threading.Thread(target=cls.ex.spin, daemon=True)
        cls.th.start()
        cls.msgs = {"img": 0, "odom": 0, "cmd": []}
        cls.gt = None
        n = cls.node
        n.create_subscription(Image, "/camera/image_raw", lambda m: cls._inc("img"), qos_profile_sensor_data)
        n.create_subscription(Odometry, "/odom", lambda m: cls._inc("odom"), 10)
        n.create_subscription(Twist, "/cmd_vel", lambda m: cls.msgs["cmd"].append((time.monotonic(), m)), 50)
        n.create_subscription(Odometry, "/sim/ground_truth", cls._on_gt, 10)

    @classmethod
    def _inc(cls, k):
        cls.msgs[k] += 1

    @classmethod
    def _on_gt(cls, m):
        p = m.pose.pose
        q = p.orientation
        cls.gt = np.array([p.position.x, p.position.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))])

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.try_shutdown()
        cls.ex.shutdown(timeout_sec=2.0)
        cls.th.join(timeout=2.0)

    def _wait_for(self, cond, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.05)
        return False

    def test_1_topics_live(self):
        self.assertTrue(self._wait_for(lambda: self.msgs["img"] > 5 and self.msgs["odom"] > 20 and
                                       len(self.msgs["cmd"]) > 20, 30.0), self.msgs)

    def test_2_only_safety_publishes_cmd_vel(self):
        self._wait_for(lambda: len(self.node.get_publishers_info_by_topic("/cmd_vel")) > 0, 20.0)
        pubs = self.node.get_publishers_info_by_topic("/cmd_vel")
        self.assertEqual([p.node_name for p in pubs], ["safety_filter"])
        props = [p.node_name for p in self.node.get_publishers_info_by_topic("/proposal/cmd_vel")]
        self.assertEqual(props, ["drive_to_pose"])
        subs = [s.node_name for s in self.node.get_subscriptions_info_by_topic("/cmd_vel")]
        self.assertIn("drivetrain", subs)

    def test_3_drive_to_tag_succeeds(self):
        cli = ActionClient(self.node, DriveToTag, "/drive_to_tag")
        self.assertTrue(cli.wait_for_server(timeout_sec=30.0))
        g = DriveToTag.Goal()
        g.tag_id, g.x, g.y, g.yaw, g.timeout = 0, 0.5, 0.0, math.pi, 60.0
        gh_f = cli.send_goal_async(g)
        self.assertTrue(self._wait_for(gh_f.done, 10.0))
        gh = gh_f.result()
        self.assertTrue(gh.accepted)
        res_f = gh.get_result_async()
        self.assertTrue(self._wait_for(res_f.done, 70.0))
        res = res_f.result().result
        self.assertTrue(res.success, res.reason)
        time.sleep(0.8)
        prof = load_profile(os.path.join(get_package_share_directory("minicar_bringup"), "config", "sim_car.yaml"))
        final = T_to_se2(inv_T(prof.tags[0].T_world_ground()) @ se2_to_T(self.gt))
        e = se2_relative(np.array([0.5, 0.0, math.pi]), final)
        pos_err = math.hypot(e[0], e[1])
        yaw_err = abs(wrap_angle(final[2] - math.pi))
        print(f"ROS sim drive-to-tag: true error {pos_err * 1e3:.1f} mm, {math.degrees(yaw_err):.2f} deg "
              f"(self-estimate {res.est_pos_error * 1e3:.1f} mm)")
        self.assertLess(pos_err, 0.03)
        self.assertLess(yaw_err, math.radians(3.0))

    def test_4_estop_overrides_proposals(self):
        pub_prop = self.node.create_publisher(Twist, "/proposal/cmd_vel", 10)
        pub_stop = self.node.create_publisher(Bool, "/safety/estop", 10)
        fast = Twist()
        fast.linear.x = -5.0  # reverse, away from the tag: only the e-stop should stop it
        for _ in range(40):
            pub_prop.publish(fast)
            time.sleep(0.02)
        self.assertLess(self.msgs["cmd"][-1][1].linear.x, -0.05)
        self.assertGreaterEqual(self.msgs["cmd"][-1][1].linear.x, -0.4 - 1e-9)  # v_max from the profile
        t_stop = time.monotonic()
        pub_stop.publish(Bool(data=True))
        for _ in range(30):
            pub_prop.publish(fast)
            time.sleep(0.02)
        after = [m for (t, m) in self.msgs["cmd"] if t > t_stop + 0.1]
        self.assertTrue(after)
        self.assertTrue(all(m.linear.x == 0.0 and m.angular.z == 0.0 for m in after))
        cli = self.node.create_client(Trigger, "/safety/reset")
        self.assertTrue(cli.wait_for_service(timeout_sec=5.0))
        f = cli.call_async(Trigger.Request())
        self.assertTrue(self._wait_for(f.done, 5.0))


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        # static_transform_publisher and our nodes exit cleanly on SIGINT (or by signal)
        for info in proc_info:
            self.assertIn(info.returncode, (0, -2, -15, 130, 143), info.process_name)

