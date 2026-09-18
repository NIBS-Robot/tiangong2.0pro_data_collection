'''
Author: connor.jiang
Date: 2024-10-11 10:06:04
LastEditors: connor.jiang
LastEditTime: 2025-08-13 19:52:33
'''
#!/usr/bin/env python3
import rclpy
import threading
import copy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from std_msgs.msg import Float64, String, Float64MultiArray
# from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import TransformStamped, PoseArray, Pose
from tf2_ros import Buffer, TransformListener
import tf2_ros
import time
import threading

import numpy as np
from transform import Transform, Rotation
from typing import Dict
import json

# Import TwistStamped
from geometry_msgs.msg import TwistStamped

# Import Odometry
from nav_msgs.msg import Odometry

class BridgeNode(Node):
    def __init__(self,name,init_node=True):
        # read
        # action
        self.ee_pose_cmds = []
        self.l_gripper_pos_cmd = None
        self.r_gripper_pos_cmd = None
        # state
        self.ee_pose_states = []
        self.l_gripper_pos_state = None
        self.r_gripper_pos_state = None
        self.joint_states = JointState()
        self.l_arm_joint_ang = None
        self.r_arm_joint_ang = None
        # Add mpc_joint_ang
        self.mpc_joint_ang_left = None
        self.mpc_joint_ang_right = None
        # Add mpc_ee_pose
        self.mpc_ee_pose_left = None
        self.mpc_ee_pose_right = None
        # write
        self.commands = None

        # Add chassis_cmd_vel
        self.chassis_cmd_vel = None

        # Add chassis_observation_vel
        self.chassis_obs_vel = None

        if(init_node):
            rclpy.init()
        super().__init__(name)
        self.get_logger().info("BridgeNode:%s init." % name)

        # read
        # action
        #create subscribe for ee_pose_cmds
        self.ee_pose_cmds_sub_ = self.create_subscription(PoseArray,"/ref/pose",self.ee_pose_cmds_callback,10)
        self.ee_pose_mutex = threading.Lock()
        #create subscribe for left_gripper_cmd
        self.l_gripper_pos_cmd_sub_ = self.create_subscription(Float64,"/rm_left/rm_driver/teleop_gripper_float",self.l_gripper_pos_cmd_cb,10)
        #create subscribe for right_girpper_cmd
        self.r_gripper_pos_cmd_sub_ = self.create_subscription(Float64,"/rm_right/rm_driver/teleop_gripper_float",self.r_gripper_pos_cmd_cb,10)
        self.gripper_mutex = threading.Lock()

        # Subscribe to /ecu/cmd_vel with TwistStamped message type
        self.chassis_cmd_vel_sub_ = self.create_subscription(
            TwistStamped,
            "/ecu/cmd_vel",
            self.chassis_cmd_vel_callback,
            10
        )

        # Subscribe to /odom with nav_msgs/msg/Odometry message type
        self.chassis_obs_vel_sub_ = self.create_subscription(
            Odometry,
            "/odom",
            self.chassis_obs_vel_callback,
            10
        )

        # state
        # get ee_pose_states with tf
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.process_thread = threading.Thread(target=self.process_tf)
        self.process_thread.start()

        #create subscribe for joint_states
        self.joint_states_sub_ = self.create_subscription(JointState,"astrabot/joint_states",self.joint_states_callback,10)
        self.js_mutex = threading.Lock()

        # Add subscription for mpc_joint_ang, message type is Float64MultiArray
        self.mpc_joint_ang_sub_ = self.create_subscription(
            Float64MultiArray,
            "/astrabot_arm_forward_position_controller/commands",
            self.mpc_joint_ang_callback,
            10
        )

        # Add subscription for mpc_ee_pose, message type is PoseArray, topic: "/ee/pose"
        self.mpc_ee_pose_sub_ = self.create_subscription(
            PoseArray,
            "/ee/pose",
            self.mpc_ee_pose_callback,
            10
        )

        # write
        #create publisher for ee_pose_cmds
        # self.ee_pose_cmds_pub_ = self.create_publisher(PoseArray,"/ref/pose",10)
        self.ee_pose_cmds_pub_ = self.create_publisher(String, "/reference/pose", 10)

        #create publisher for left gripper postion
        self.l_gripper_pos_cmd_pub_ = self.create_publisher(Float64,"/rm_left/rm_driver/teleop_gripper_float",10)
        #create publisher for right gripper postion
        self.r_gripper_pos_cmd_pub_ = self.create_publisher(Float64,"/rm_right/rm_driver/teleop_gripper_float",10)

        self.is_radian = True
        # Initialize arm_origin with identity transform
        self.tf_init = Transform(
            rotation=Rotation.from_euler(seq="ZYX", angles=[0.,0.,0.], degrees=True),
            translation=np.zeros(3)
        )
        self.ee_pose_l_tf = self.tf_init
        self.ee_pose_r_tf = self.tf_init
        self.arm_origin_l = self.tf_init
        self.arm_origin_r = self.tf_init
        self.arm_origin_l_pre = self.tf_init
        self.arm_origin_r_pre = self.tf_init
        self.fixed_teleop_to_ee = Transform(
            rotation=Rotation.from_euler(seq="ZYX", angles=[0.,0.,0.], degrees=True),
            # rotation=Rotation.from_euler(seq="ZYX", angles=[0.,0.,0.], degrees=True),
            translation=np.zeros(3)
        )
        self.pub_ee_pose = False
        self.target_ee_pose_l = self.tf_init
        self.target_ee_pose_r = self.tf_init

        #hold gripper
        self.hold_gripper_left = False
        self.trigger_gripper_left = False
        self.hold_gripper_right = False
        self.trigger_gripper_right = False
        # Add gripper_pos_cmd
        self.gripper_pos_cmd_quest_left = 0.0
        self.gripper_pos_cmd_quest_right = 0.0
        self.print_count = 0

    # Callback for /ecu/cmd_vel
    def chassis_cmd_vel_callback(self, msg):
        # Save the latest TwistStamped message
        self.chassis_cmd_vel = msg

    # Callback for /odom to save observed chassis velocity
    def chassis_obs_vel_callback(self, msg):
        # msg: nav_msgs/msg/Odometry
        # Only save the twist.twist part
        self.chassis_obs_vel = msg.twist.twist

    # Callback for mpc_joint_ang, message type is Float64MultiArray
    def mpc_joint_ang_callback(self, msg):
        # Assume msg.data is an array of 14 joint angles, first 7 for left_arm, last 7 for right_arm
        mpc_joint_ang_arr = np.array(msg.data)
        self.mpc_joint_ang_left = mpc_joint_ang_arr[:7]
        self.mpc_joint_ang_right = mpc_joint_ang_arr[7:14]

    # Callback for mpc_ee_pose, message type is PoseArray
    def mpc_ee_pose_callback(self, msg):
        # analysis: 0 - left arm; 1 - right arm
        # msg.poses[0] -> left arm, msg.poses[1] -> right arm
        if len(msg.poses) > 0:
            pose_l = msg.poses[0]
            pos_l = [pose_l.position.x, pose_l.position.y, pose_l.position.z]
            quat_l = [pose_l.orientation.x, pose_l.orientation.y, pose_l.orientation.z, pose_l.orientation.w]
            # Convert mpc_ee_pose_left to position+euler
            tf_translation = pos_l
            tf_rotation = Rotation.from_quat(quat_l)
            tf_target_ee = Transform(
                rotation=tf_rotation,
                translation=tf_translation
            )
            ee_pose_l = tf_target_ee.to_rep(
                to_rep="euler",
                seq="ZYX",
                degrees=not self.is_radian,
                euler_in_rpy=True
            )
            self.mpc_ee_pose_left = np.array(ee_pose_l)
        else:
            self.mpc_ee_pose_left = None
        if len(msg.poses) > 1:
            pose_r = msg.poses[1]
            pos_r = [pose_r.position.x, pose_r.position.y, pose_r.position.z]
            quat_r = [pose_r.orientation.x, pose_r.orientation.y, pose_r.orientation.z, pose_r.orientation.w]
            tf_translation = pos_r
            tf_rotation = Rotation.from_quat(quat_r)
            tf_target_ee = Transform(
                rotation=tf_rotation,
                translation=tf_translation
            )
            ee_pose_r = tf_target_ee.to_rep(
                to_rep="euler",
                seq="ZYX",
                degrees=not self.is_radian,
                euler_in_rpy=True
            )
            self.mpc_ee_pose_right = np.array(ee_pose_r)
        else:
            self.mpc_ee_pose_right = None
        # self.print_count += 1
        # if self.print_count % 1000 == 0:
        #     print(f"mpc_ee_pose_left: {self.mpc_ee_pose_left}")
        #     print(f"mpc_ee_pose_right: {self.mpc_ee_pose_right}")

    # read
    # action
    def ee_pose_cmds_callback(self,msg):
        with self.ee_pose_mutex:
            self.ee_pose_cmds = []
            ee_pose_cmds_tmp = []
            for pose in msg.poses:
                position = [pose.position.x, pose.position.y, pose.position.z]
                orientation = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
                ee_pose_cmds_tmp = ee_pose_cmds_tmp + position + orientation
            self.ee_pose_cmds = ee_pose_cmds_tmp
            # print(f'ee_pose_cmds{self.ee_pose_cmds}')

    # action and state
    def l_gripper_pos_cmd_cb(self,msg):
        with self.gripper_mutex:
            self.l_gripper_pos_cmd = msg.data
            self.l_gripper_pos_state = msg.data
            # print(f'msg:{msg}')

    def r_gripper_pos_cmd_cb(self,msg):
        with self.gripper_mutex:
            self.r_gripper_pos_cmd = msg.data
            self.r_gripper_pos_state = msg.data

    def joint_states_callback(self,msg):
        with self.js_mutex:
            self.joint_states = msg
            joint_positions = {name: pos for name, pos in zip(msg.name, msg.position)}
            target_order = [
                "left_arm_1_joint", "left_arm_2_joint", "left_arm_3_joint", "left_arm_4_joint",
                "left_arm_5_joint", "left_arm_6_joint", "left_arm_7_joint",
                "right_arm_1_joint", "right_arm_2_joint", "right_arm_3_joint", "right_arm_4_joint",
                "right_arm_5_joint", "right_arm_6_joint", "right_arm_7_joint"
            ]
            new_name = []
            new_position = []
            for joint in target_order:
                new_name.append(joint)
                new_position.append(joint_positions[joint])
            self.joint_states.name = new_name
            self.joint_states.position = new_position
            self.l_arm_joint_ang = new_position[:7]
            self.r_arm_joint_ang = new_position[7:14]
            # print(f"l_arm_joint_ang:{self.l_arm_joint_ang}")
            # self.get_logger().info(f'{self.joint_states}')

    def node_spin(self):
        rclpy.spin(self)

    def process_tf(self):
            base_link = "base_link"
            left_tcp_link = "left_tcp_link"
            right_tcp_link = "right_tcp_link"

            while rclpy.ok():
                try:
                    if not self.tf_buffer.can_transform(base_link, left_tcp_link, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1)):
                        self.get_logger().info("Waiting for transform base_link -> left_tcp_link")
                        continue
                    if not self.tf_buffer.can_transform(base_link, right_tcp_link, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1)):
                        self.get_logger().info("Waiting for transform base_link -> right_tcp_link")
                        continue

                    left_tcp = self.tf_buffer.lookup_transform(base_link, left_tcp_link, rclpy.time.Time())
                    right_tcp = self.tf_buffer.lookup_transform(base_link, right_tcp_link, rclpy.time.Time())

                    self.get_logger().info("All transforms are now available!")
                    break
                except Exception as ex:
                    self.get_logger().warn(f"Could not get transform: {ex}")
                    time.sleep(1)

            while rclpy.ok():
                try:
                    left_tcp = self.tf_buffer.lookup_transform(base_link, left_tcp_link, rclpy.time.Time())
                    # self.get_logger().info(f"Left TCP translation: {left_tcp.transform.translation.x}")
                    # self.get_logger().info(f"Left TCP rotation: {left_tcp.transform.rotation}")
                    position = [left_tcp.transform.translation.x, left_tcp.transform.translation.y, left_tcp.transform.translation.z]
                    orientation = [left_tcp.transform.rotation.x, left_tcp.transform.rotation.y, left_tcp.transform.rotation.z, left_tcp.transform.rotation.w]
                    self.ee_pose_states[:7] = position + orientation

                    tf_translation = position
                    tf_rotation = Rotation.from_quat(orientation)
                    self.ee_pose_l_tf = Transform(
                        rotation=tf_rotation,
                        translation=tf_translation
                    )

                    right_tcp = self.tf_buffer.lookup_transform(base_link, right_tcp_link, rclpy.time.Time())
                    # self.get_logger().info(f"Right TCP transform: {right_tcp}")
                    position = [right_tcp.transform.translation.x, right_tcp.transform.translation.y, right_tcp.transform.translation.z]
                    orientation = [right_tcp.transform.rotation.x, right_tcp.transform.rotation.y, right_tcp.transform.rotation.z, right_tcp.transform.rotation.w]
                    self.ee_pose_states[7:14] = position + orientation
                    # print(f'ee_pose_states:{self.ee_pose_states}......')
                    tf_translation = position
                    tf_rotation = Rotation.from_quat(orientation)
                    self.ee_pose_r_tf = Transform(
                        rotation=tf_rotation,
                        translation=tf_translation
                    )
                    time.sleep(0.01)
                except tf2_ros.TransformException as ex:
                    self.get_logger().warn(f"Could not get transform: {ex}")
                    time.sleep(1)
    # new
    def activation(self):
        print("astrabot is activated.")
        return True

    def teleop_convert_l(self, tf):
        tf_translation = tf[:3]
        tf_rotation = Rotation.from_quat(tf[3:7])

        tf_teleop = Transform(
            rotation=tf_rotation,
            translation=tf_translation
        )
        tf_target_ee = self.arm_origin_l * tf_teleop
        # test
        self.target_ee_pose_l = tf_target_ee
        target_ee = tf_target_ee.to_rep(
            to_rep="euler",
            seq="ZYX",
            degrees=not self.is_radian,
            euler_in_rpy=True
        )

        return np.concatenate([target_ee, [self.gripper_pos_cmd_quest_left]])

    def teleop_convert_r(self, tf):
        tf_translation = tf[:3]
        tf_rotation = Rotation.from_quat(tf[3:7])

        tf_teleop = Transform(
            rotation=tf_rotation,
            translation=tf_translation
        )
        tf_target_ee = self.arm_origin_r * tf_teleop

        # test
        self.target_ee_pose_r = tf_target_ee

        target_ee = tf_target_ee.to_rep(
            to_rep="euler",
            seq="ZYX",
            degrees=not self.is_radian,
            euler_in_rpy=True
        )

        return np.concatenate([target_ee, [self.gripper_pos_cmd_quest_right]])

    def step(self):
        pos_l = self.target_ee_pose_l.translation.data
        quat_l = self.target_ee_pose_l.rotation.as_quat()
        pos_r = self.target_ee_pose_r.translation.data
        quat_r = self.target_ee_pose_r.rotation.as_quat()
        msg_data = {
            "left_arm": {
                "position": [pos_l[0], pos_l[1], pos_l[2]],
                "orientation": [quat_l[0],quat_l[1],quat_l[2],quat_l[3]]
            },
            "right_arm": {
                "position": [pos_r[0], pos_r[1], pos_r[2]],
                "orientation": [quat_r[0],quat_r[1],quat_r[2],quat_r[3]]
            }
        }
        message = String()
        message.data = json.dumps(msg_data)
        self.ee_pose_cmds_pub_.publish(message)
        return None

    def step_l(self, next_pose: list, states:dict = None):
        gripper_position = next_pose[7]

        if not self.hold_gripper_left:
            if gripper_position > 0.9:
                self.trigger_gripper_left = True

            if self.trigger_gripper_left:
                if gripper_position < 0.1:
                    self.hold_gripper_left = True
                    self.trigger_gripper_left = False

        if self.hold_gripper_left:
            if gripper_position > 0.9:
                self.trigger_gripper_left = True

            if self.trigger_gripper_left:
                if gripper_position < 0.1:
                    self.hold_gripper_left = False
                    self.trigger_gripper_left = False

        if self.hold_gripper_left or self.trigger_gripper_left:
            gripper_position = 1.0

        self.gripper_pos_cmd_quest_left = gripper_position
        msg = Float64()
        msg.data = gripper_position
        self.l_gripper_pos_cmd_pub_.publish(msg)
        self.pub_ee_pose = True

        return None

    def step_r(self, next_pose: list, states:dict = None):
        gripper_position = next_pose[7]

        if not self.hold_gripper_right:
            if gripper_position > 0.9:
                self.trigger_gripper_right = True

            if self.trigger_gripper_right:
                if gripper_position < 0.1:
                    self.hold_gripper_right = True
                    self.trigger_gripper_right = False

        if self.hold_gripper_right:
            if gripper_position > 0.9:
                self.trigger_gripper_right = True

            if self.trigger_gripper_right:
                if gripper_position < 0.1:
                    self.hold_gripper_right = False
                    self.trigger_gripper_right = False

        if self.hold_gripper_right:
            gripper_position = 1.0

        self.gripper_pos_cmd_quest_right = gripper_position
        msg = Float64()
        msg.data = gripper_position
        self.r_gripper_pos_cmd_pub_.publish(msg)
        self.pub_ee_pose = True

        return None

    def set_new_origin_l(self):
        self.arm_origin_l = self.ee_pose_l_tf
        return None

    def set_new_origin_r(self):
        self.arm_origin_r = self.ee_pose_r_tf
        return None

    def get_state(self) -> Dict[str, np.ndarray]:
        position = self.ee_pose_states[:3]
        quat = self.ee_pose_states[3:7]
        # print(f"left pos:{position} quat:{quat}")
        if (position is not None and len(position) > 0 and
            quat is not None and len(quat) > 0):
            position = np.array(position)
            quat =  np.array(quat)

            rotation = Rotation.from_quat(quat)

            tf_tmp = Transform(
                rotation=rotation,
                translation=position
            )
            ee_pose_l = tf_tmp.to_rep(
                to_rep="euler",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True
            )
        else:
            return None

        position = self.ee_pose_states[7:10]
        quat = self.ee_pose_states[10:14]
        # print(f"right pos_r:{position} quat_r:{quat}")
        if (position is not None and len(position) > 0 and
            quat is not None and len(quat) > 0):
            position = np.array(position)
            quat =  np.array(quat)
            rotation = Rotation.from_quat(quat)

            tf_tmp = Transform(
                rotation=rotation,
                translation=position
            )
            ee_pose_r = tf_tmp.to_rep(
                to_rep="euler",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True
            )
        else:
            return None

        if (self.l_arm_joint_ang is None or
            self.r_arm_joint_ang is None or
            self.l_gripper_pos_state is None or
            self.r_gripper_pos_state is None):
            return None

        joint_angle_l = np.array(self.l_arm_joint_ang)
        joint_angle_r = np.array(self.r_arm_joint_ang)
        gripper_l = np.array([self.l_gripper_pos_state])
        gripper_r = np.array([self.r_gripper_pos_state])
        # Add mpc_joint_ang to state
        state = {
            "ee_pose_l": ee_pose_l,
            "joint_angle_l": joint_angle_l,
            "gripper_l": gripper_l,
            "ee_pose_r": ee_pose_r,
            "joint_angle_r": joint_angle_r,
            "gripper_r": gripper_r
        }
        if self.mpc_joint_ang_left is not None:
            state["mpc_joint_ang_left"] = np.concatenate([self.mpc_joint_ang_left, gripper_l])
        if self.mpc_joint_ang_right is not None:
            state["mpc_joint_ang_right"] = np.concatenate([self.mpc_joint_ang_right, gripper_r])
        # Add mpc_ee_pose to state
        if self.mpc_ee_pose_left is not None:
            state["mpc_ee_pose_left"] = np.concatenate([self.mpc_ee_pose_left, gripper_l])
        if self.mpc_ee_pose_right is not None:
            state["mpc_ee_pose_right"] = np.concatenate([self.mpc_ee_pose_right, gripper_r])

        if self.chassis_cmd_vel is not None:
            # chassis_cmd_vel is a TwistStamped message, take the twist part
            cmd_vel = np.array([
                self.chassis_cmd_vel.twist.linear.x,
                self.chassis_cmd_vel.twist.linear.y,
                self.chassis_cmd_vel.twist.angular.z
            ])
            state["chassis_cmd_vel"] = cmd_vel
        # Add chassis_obs_vel observed velocity
        if self.chassis_obs_vel is not None:
            # Convert Twist message to numpy array [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z]
            obs_vel = np.array([
                self.chassis_obs_vel.linear.x,
                self.chassis_obs_vel.linear.y,
                self.chassis_obs_vel.angular.z
            ])
            state["chassis_obs_vel"] = obs_vel
        return state

    def reset(self):
        print("homing")
        pos_l = self.target_ee_pose_l.translation.data
        quat_l = self.target_ee_pose_l.rotation.as_quat()
        pos_r = self.target_ee_pose_r.translation.data
        quat_r = self.target_ee_pose_r.rotation.as_quat()
        # msg_data = {
        #     "left_arm": {
        #         "position": [0.24341074480861002, 0.20270172465862218, 0.8721903150254733],
        #         "orientation": [-0.21443294997036247, 0.7123547815535977, -0.6193269491170522, 0.2510045921135677]
        #     },
        #     "right_arm": {
        #         "position": [0.2505307284496184, -0.358979302181211, 0.8904049646744537],
        #         "orientation": [-0.7401755608491304, 0.1724379910420439, -0.17812864687293192, 0.6250403695204636]
        #     }
        # }
        msg_data = {
            "left_arm": {
                "position": [0.042814,0.31257,0.86241],
                "orientation": [-0.21327,0.6674,-0.60693,0.37514]
            },
            "right_arm": {
                "position": [0.054747,-0.33047,0.85755],
                "orientation": [-0.67723,0.25641,-0.30999,0.61605]
            }
        }
        # msg_data = {
        #     "left_arm": {
        #         "position": [pos_l[0], pos_l[1], pos_l[2]],
        #         "orientation": [quat_l[0],quat_l[1],quat_l[2],quat_l[3]]
        #     },
        #     "right_arm": {
        #         "position": [pos_r[0], pos_r[1], pos_r[2]],
        #         "orientation": [quat_r[0],quat_r[1],quat_r[2],quat_r[3]]
        #     }
        # }
        message = String()
        message.data = json.dumps(msg_data)
        print(f"reset message:{message.data}")
        self.ee_pose_cmds_pub_.publish(message)
        return None

    def close(self):
        print("Closing robot connections...")
        rclpy.shutdown()

    def renew_ee_pose(self):
        self.target_ee_pose_l = self.arm_origin_l
        self.target_ee_pose_r = self.arm_origin_r

def main(args=None):
    node = BridgeNode("lerobot_ros2_bridge")
    rclpy.spin(node)
    rclpy.shutdown()
