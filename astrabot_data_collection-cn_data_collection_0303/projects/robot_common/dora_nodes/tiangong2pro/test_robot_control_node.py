import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_control_tiangong2pro import Tiangong2ProRobotController
from robot_control_tiangong2pro_node import NodeConfig, Tiangong2ProRobotNode


class FakeTransform:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def to_rep(self, to_rep):
        assert to_rep == "rotation_6d"
        return self.value


class FakeRobot:
    def __init__(self):
        self.raw_pose = FakeTransform(np.arange(9, dtype=np.float32))
        self.filtered_pose = FakeTransform(np.arange(9, dtype=np.float32) + 10)
        self.ee_states = {
            side: {
                "vr_ee_pose": self.raw_pose,
                "vr_ee_pose_filter": self.filtered_pose,
            }
            for side in ("left", "right")
        }
        self.gripper_state = {
            "left": {"cmd": 1.0},
            "right": {"cmd": 0.0},
        }

    def get_state(self):
        return {}


class FakeNode:
    def __init__(self):
        self.outputs = {}

    def send_output(self, key, value):
        self.outputs[key] = value.to_pylist()


class TestArmFrame(unittest.TestCase):
    def test_both_tcp_lookups_are_torso_relative(self):
        robot = Tiangong2ProRobotController.__new__(Tiangong2ProRobotController)
        calls = []

        def lookup(parent, child, stamp):
            calls.append((parent, child))
            value = SimpleNamespace(x=0., y=0., z=0., w=1.)
            return SimpleNamespace(transform=SimpleNamespace(translation=value, rotation=value))

        robot.tf_buffer = SimpleNamespace(lookup_transform=lookup)
        robot.get_arm_ee_pose()
        self.assertEqual(calls, [('waist_yaw_link', 'left_tcp_link'),
                                 ('waist_yaw_link', 'right_tcp_link')])


class TestInputTimeout(unittest.TestCase):
    def test_lost_input_reanchors_without_release_gate(self):
        node = Tiangong2ProRobotNode.__new__(Tiangong2ProRobotNode)
        node.last_input = {"left": -1., "right": -1.}
        node.arm_step_flags = {"left": True, "right": False}
        anchors = []
        node.robot = SimpleNamespace(set_new_origin=anchors.append, step_teleop=self.fail)
        node._handle_step_tick()
        self.assertEqual(anchors, ["left"])
        self.assertFalse(node.arm_step_flags["left"])


class TestActionGate(unittest.TestCase):
    def test_first_valid_action_is_accepted(self):
        node = Tiangong2ProRobotNode.__new__(Tiangong2ProRobotNode)
        node.config = NodeConfig(
            teleop_mode=True,
            output_raw_vr=True,
            output_filter_vr=False,
        )
        node.last_input = {"left": 0., "right": 0.}
        node.arm_step_flags = {"left": False, "right": False}
        node.reset_count = 0
        calls = []
        node.robot = SimpleNamespace(
            step_gripper=lambda action, side: calls.append(("grip", side)),
            get_state=lambda: calls.append(("state",)),
            set_new_origin=lambda side: calls.append(("origin", side)),
            abs_quat_to_rot6d=lambda *args, **kwargs: None,
            ee_states={
                side: {
                    "origin": SimpleNamespace(translation=np.zeros(3)),
                    "vr_ee_pose": SimpleNamespace(translation=np.zeros(3)),
                }
                for side in ("left", "right")
            },
            sw_pose_filters={
                "left": SimpleNamespace(reset_state=lambda: calls.append(("filter", "left"))),
                "right": SimpleNamespace(reset_state=lambda: None),
            },
        )
        event = {
            "metadata": {"is_valid": True},
            "value": SimpleNamespace(to_numpy=lambda: np.zeros(8)),
        }

        node._handle_teleop_action(event, "left")

        self.assertTrue(node.arm_step_flags["left"])
        self.assertGreater(node.last_input["left"], 0.0)
        self.assertIn(("origin", "left"), calls)


class TestActionSource(unittest.TestCase):
    def test_action_is_independent_of_raw_debug_flag(self):
        for enable_filter in (False, True):
            node = Tiangong2ProRobotNode.__new__(Tiangong2ProRobotNode)
            node.config = NodeConfig(
                teleop_mode=True,
                output_raw_vr=False,
                output_filter_vr=enable_filter,
            )
            node.robot = FakeRobot()
            node.node = FakeNode()
            node.last_action_publish_time = -1.0
            node.ACTION_PUBLISH_INTERVAL = 0.067

            node._handle_state_tick()

            expected_pose = (
                np.arange(9, dtype=np.float32) + (10 if enable_filter else 0)
            )
            for side, gripper in (("left", 1.0), ("right", 0.0)):
                action = np.asarray(
                    node.node.outputs[f"action_{side}"], dtype=np.float32
                )
                np.testing.assert_array_equal(action[:9], expected_pose)
                self.assertEqual(action[9], gripper)


class TestGripperObservation(unittest.TestCase):
    def test_observation_keeps_feedback_after_command(self):
        robot = Tiangong2ProRobotController.__new__(Tiangong2ProRobotController)
        robot.gripper_state = {
            "left": {"cmd": 0.0, "state": 0.0},
            "right": {"cmd": 0.0, "state": 0.0},
        }
        robot.gripper_control_state = {
            "left": {"hold": False, "trigger": False},
            "right": {"hold": False, "trigger": False},
        }
        robot.pub_dict = {"left_gripper": None}

        robot._gripper_state_callback("left", SimpleNamespace(data=0.37))
        robot.step_gripper(np.array([0.0] * 7 + [0.95]), "left")

        self.assertAlmostEqual(robot.gripper_state["left"]["state"], 0.37)
        self.assertEqual(robot.gripper_state["left"]["cmd"], 1.0)


if __name__ == "__main__":
    unittest.main()
