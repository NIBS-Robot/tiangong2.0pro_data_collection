"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-14 12:55:07
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-05 10:25:50
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/control/gripper_ros2_bridge.py
Description:
"""

#!/usr/bin/env python3
import rclpy
import threading

from std_msgs.msg import Float64
from rclpy.node import Node


class BridgeNode(Node):
    def __init__(self, name, init_node=True):
        # read
        # action
        self.l_gripper_pos_cmd = None
        self.r_gripper_pos_cmd = None
        # state
        self.l_gripper_pos_state = None
        self.r_gripper_pos_state = None
        # write
        self.commands = None

        if init_node:
            rclpy.init()
        super().__init__(name)
        self.get_logger().info("BridgeNode:%s init." % name)

        # read
        # action
        # create subscribe for left_gripper_cmd
        self.l_gripper_pos_cmd_sub_ = self.create_subscription(
            Float64,
            "/rm_left/rm_driver/teleop_gripper_float",
            self.l_gripper_pos_cmd_cb,
            10,
        )
        # create subscribe for right_girpper_cmd
        self.r_gripper_pos_cmd_sub_ = self.create_subscription(
            Float64,
            "/rm_right/rm_driver/teleop_gripper_float",
            self.r_gripper_pos_cmd_cb,
            10,
        )
        self.gripper_mutex = threading.Lock()

        # create publisher for left gripper postion
        self.l_gripper_pos_cmd_pub_ = self.create_publisher(
            Float64, "/rm_left/rm_driver/teleop_gripper_float", 10
        )
        # create publisher for right gripper postion
        self.r_gripper_pos_cmd_pub_ = self.create_publisher(
            Float64, "/rm_right/rm_driver/teleop_gripper_float", 10
        )

        # hold gripper
        self.hold_gripper_left = False
        self.trigger_gripper_left = False
        self.hold_gripper_right = False
        self.trigger_gripper_right = False
        # Add gripper_pos_cmd
        self.gripper_pos_cmd_quest_left = 0.0
        self.gripper_pos_cmd_quest_right = 0.0
        self.print_count = 0

    # action and state
    def l_gripper_pos_cmd_cb(self, msg):
        with self.gripper_mutex:
            self.l_gripper_pos_cmd = msg.data
            self.l_gripper_pos_state = msg.data
            # print(f'msg:{msg}')

    def r_gripper_pos_cmd_cb(self, msg):
        with self.gripper_mutex:
            self.r_gripper_pos_cmd = msg.data
            self.r_gripper_pos_state = msg.data

    def node_spin(self):
        rclpy.spin(self)

    # new
    def activation(self):
        print("astrabot is activated.")
        return True

    def step_l(self, gripper_position: float):
        self.gripper_pos_cmd_quest_left = gripper_position
        msg = Float64()
        msg.data = gripper_position
        self.l_gripper_pos_cmd_pub_.publish(msg)

        return None

    def step_r(self, gripper_position: float):
        self.gripper_pos_cmd_quest_right = gripper_position
        msg = Float64()
        msg.data = gripper_position
        self.r_gripper_pos_cmd_pub_.publish(msg)

        return None

    def close(self):
        print("Closing robot connections...")
        rclpy.shutdown()


def main(args=None):
    node = BridgeNode("lerobot_ros2_bridge")
    rclpy.spin(node)
    rclpy.shutdown()
