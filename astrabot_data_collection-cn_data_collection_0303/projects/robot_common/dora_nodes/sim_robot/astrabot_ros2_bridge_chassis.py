'''
Author: connor.jiang
Date: 2024-10-11 10:06:04
LastEditors: connor.jiang
LastEditTime: 2025-09-12 14:43:27
'''
#!/usr/bin/env python3
import rclpy
import threading
import copy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from std_msgs.msg import Float64, String, Int32
# from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import TransformStamped, PoseArray, Pose, PoseStamped
from tf2_ros import Buffer, TransformListener
import tf2_ros
import time
import threading


import numpy as np
from transform import Transform, Rotation
from typing import Dict
import json 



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
        # write
        self.commands = None
        self.chassis_pose_state = None
  

        if(init_node):
            rclpy.init()
        super().__init__(name)
        self.get_logger().info("BridgeNode:%s init." % name)
        
        # read
        #create subscribe for left_gripper_cmd
        self.l_gripper_pos_cmd_sub_ = self.create_subscription(Float64,"/rm_left/rm_driver/teleop_gripper_float",self.l_gripper_pos_cmd_cb,10) 
        #create subscribe for right_girpper_cmd
        self.r_gripper_pos_cmd_sub_ = self.create_subscription(Float64,"/rm_right/rm_driver/teleop_gripper_float",self.r_gripper_pos_cmd_cb,10) 
        self.gripper_mutex = threading.Lock()

        # state
        # get ee_pose_states with tf
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.process_thread = threading.Thread(target=self.process_tf)
        self.process_thread.start()  

        #create subscribe for joint_states
        self.joint_states_sub_ = self.create_subscription(JointState,"astrabot/joint_states",self.joint_states_callback,10)
        self.js_mutex = threading.Lock()


        # write
        #create publisher for ee_pose_cmds
        # self.ee_pose_cmds_pub_ = self.create_publisher(PoseArray,"/ref/pose",10)
        self.ee_pose_cmds_pub_ = self.create_publisher(String, "/reference/pose", 1)
        self.b2w_cmd_pub_ = self.create_publisher(PoseStamped, '/astrabot/pose_b2w_cmd', 1)

        #create publisher for left gripper postion
        self.l_gripper_pos_cmd_pub_ = self.create_publisher(Float64,"/rm_left/rm_driver/teleop_gripper_float",10)
        #create publisher for right gripper postion
        self.r_gripper_pos_cmd_pub_ = self.create_publisher(Float64,"/rm_right/rm_driver/teleop_gripper_float",10)
        #create publisher for object reset
        self.object_reset_pub_ = self.create_publisher(Int32, "/sim/object_reset", 10)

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

        # head
        self.head_origin = self.tf_init 
        self.target_ee_pose_head = self.tf_init 
        self.ee_pose_head_tf = self.tf_init 
        #create subscribe for pose_w2b(world to base_link)
        # self.pose_w2b_sub_ = self.create_subscription(PoseStamped,"/qgrobot/pose_w2b",self.pose_w2b_callback,10)
        self.pose_w2b_sub_ = self.create_subscription(PoseStamped,"/astrabot/pose_b2w_state",self.pose_w2b_callback,10)
        # test
        # self.print_ori_h_count = 0

        #trunk
        self.trunk_origin = self.tf_init
        self.target_pose_trunk = self.tf_init
        self.trunk_tf = self.tf_init

        #hold gripper
        self.hold_gripper_left = False
        self.trigger_gripper_left = False
        self.hold_gripper_right = False
        self.trigger_gripper_right = False
        
    # read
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
            trunk_4_link = "trunk_4_link"

            while rclpy.ok():
                try:
                    if not self.tf_buffer.can_transform(base_link, left_tcp_link, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1)):
                        self.get_logger().info("Waiting for transform base_link -> left_tcp_link")
                        continue
                    if not self.tf_buffer.can_transform(base_link, right_tcp_link, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1)):
                        self.get_logger().info("Waiting for transform base_link -> right_tcp_link")
                        continue
                    if not self.tf_buffer.can_transform(base_link, trunk_4_link, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1)):
                        self.get_logger().info("Waiting for transform base_link -> trunk_4_link")
                        continue

                    left_tcp = self.tf_buffer.lookup_transform(base_link, left_tcp_link, rclpy.time.Time())
                    right_tcp = self.tf_buffer.lookup_transform(base_link, right_tcp_link, rclpy.time.Time())
                    trunk = self.tf_buffer.lookup_transform(base_link, trunk_4_link, rclpy.time.Time())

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

                    trunk = self.tf_buffer.lookup_transform(base_link, trunk_4_link, rclpy.time.Time())
                    # self.get_logger().info(f"Right TCP transform: {trunk}")
                    position = [trunk.transform.translation.x, trunk.transform.translation.y, trunk.transform.translation.z]
                    orientation = [trunk.transform.rotation.x, trunk.transform.rotation.y, trunk.transform.rotation.z, trunk.transform.rotation.w]
                    tf_translation = position
                    tf_rotation = Rotation.from_quat(orientation)
                    self.trunk_tf = Transform(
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
        # # pub to /tf
        # transform_stamped = TransformStamped()
        # transform_stamped.header.stamp = self.get_clock().now().to_msg()
        # transform_stamped.header.frame_id = "base_link"
        # transform_stamped.child_frame_id = "left_target_ee"
        
        # transform_stamped.transform.translation.x = tf_target_ee.translation[0]
        # transform_stamped.transform.translation.y = tf_target_ee.translation[1]
        # transform_stamped.transform.translation.z = tf_target_ee.translation[2]
        
        # quat = tf_target_ee.rotation.as_quat()
        # transform_stamped.transform.rotation.x = quat[0]
        # transform_stamped.transform.rotation.y = quat[1]
        # transform_stamped.transform.rotation.z = quat[2]
        # transform_stamped.transform.rotation.w = quat[3]
        
        # tf2_ros.TransformBroadcaster(self).sendTransform(transform_stamped)        

        return np.concatenate([target_ee, tf[7:]])
    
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

        return np.concatenate([target_ee, tf[7:]])        



    def step(self):
        pos_l = self.target_ee_pose_l.translation.data
        quat_l = self.target_ee_pose_l.rotation.as_quat()
        pos_r = self.target_ee_pose_r.translation.data
        quat_r = self.target_ee_pose_r.rotation.as_quat()
        pos_head = self.target_ee_pose_head.translation.data
        quat_head = self.target_ee_pose_head.rotation.as_quat()
        msg_data = {
            "left_arm": {
                "position": [pos_l[0], pos_l[1], pos_l[2]],
                "orientation": [quat_l[0],quat_l[1],quat_l[2],quat_l[3]]
            },
            "right_arm": {
                "position": [pos_r[0], pos_r[1], pos_r[2]],
                "orientation": [quat_r[0],quat_r[1],quat_r[2],quat_r[3]]
            },
            "base_chassis": {
                "position": [pos_head[0], pos_head[1], pos_head[2]],
                "orientation": [quat_head[0],quat_head[1],quat_head[2],quat_head[3]]
            }
        }
        message = String()
        message.data = json.dumps(msg_data)
        self.ee_pose_cmds_pub_.publish(message)

        msg = PoseStamped()
        msg.header.frame_id = "world"
        msg.header.stamp = self.get_clock().now().to_msg()
        
        msg.pose.position.x = pos_head[0]
        msg.pose.position.y = pos_head[1]
        msg.pose.position.z = 0.06

        # 使用 Transform 类处理四元数到欧拉角的转换
        # 创建包含位置和四元数的数组 (x, y, z, qx, qy, qz, qw)
        tf_data = np.array([pos_head[0], pos_head[1], 0.0, quat_head[0], quat_head[1], quat_head[2], quat_head[3]])
        
        # 从四元数表示创建 Transform 对象
        tf = Transform.from_rep(tf_data, from_rep="quat")
        
        # 转换为欧拉角表示 (ZYX顺序)
        euler_data = tf.to_rep(to_rep="euler", seq="ZYX", degrees=True, euler_in_rpy=True)
        
        # 屏蔽掉绕x、y轴的旋转 (roll=0, pitch=0)
        euler_data[3] = 0.0  # roll
        euler_data[4] = 0.0  # pitch
        
        # 从修改后的欧拉角创建新的 Transform 对象
        new_tf = Transform.from_rep(euler_data, from_rep="euler", seq="ZYX", degrees=True, euler_in_rpy=True)

        # 转换回四元数表示
        new_quat_data = new_tf.to_rep(to_rep="quat")
        new_quat = new_quat_data[3:7]  # 提取四元数部分 (qx, qy, qz, qw)

        # 填充到 msg
        msg.pose.orientation.x = new_quat[0]
        msg.pose.orientation.y = new_quat[1]
        msg.pose.orientation.z = new_quat[2]
        msg.pose.orientation.w = new_quat[3]
        self.b2w_cmd_pub_.publish(msg)
        return None

    def step_upbody(self):
        pos_l = self.target_ee_pose_l.translation.data
        quat_l = self.target_ee_pose_l.rotation.as_quat()
        pos_r = self.target_ee_pose_r.translation.data
        quat_r = self.target_ee_pose_r.rotation.as_quat()
        pos_head = self.target_pose_trunk.translation.data
        quat_head = self.target_pose_trunk.rotation.as_quat()
        msg_data = {
            "trunk": {
                "position": [pos_head[0], pos_head[1], pos_head[2]],
                "orientation": [quat_head[0],quat_head[1],quat_head[2],quat_head[3]]
            },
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

        # if not self.hold_gripper_left:
        #     if gripper_position > 0.9:
        #         self.trigger_gripper_left = True

        #     if self.trigger_gripper_left:
        #         if gripper_position < 0.1:
        #             self.hold_gripper_left = True
        #             self.trigger_gripper_left = False

        # if self.hold_gripper_left:
        #     if gripper_position > 0.9:
        #         self.trigger_gripper_left = True

        #     if self.trigger_gripper_left:
        #         if gripper_position < 0.1:
        #             self.hold_gripper_left = False
        #             self.trigger_gripper_left = False

        # if self.hold_gripper_left or self.trigger_gripper_left:
        #     gripper_position = 1.0

        msg = Float64()
        msg.data = gripper_position
        self.l_gripper_pos_cmd_pub_.publish(msg)
        self.pub_ee_pose = True

        return None
    
    def step_r(self, next_pose: list, states:dict = None):
        gripper_position = next_pose[7]
        msg = Float64()

        # if not self.hold_gripper_right:
        #     if gripper_position > 0.9:
        #         self.trigger_gripper_right = True

        #     if self.trigger_gripper_right:
        #         if gripper_position < 0.1:
        #             self.hold_gripper_right = True
        #             self.trigger_gripper_right = False

        # if self.hold_gripper_right:
        #     if gripper_position > 0.9:
        #         self.trigger_gripper_right = True

        #     if self.trigger_gripper_right:
        #         if gripper_position < 0.1:
        #             self.hold_gripper_right = False
        #             self.trigger_gripper_right = False

        # if self.hold_gripper_right:
        #     gripper_position = 1.0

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

        if self.chassis_pose_state is not None:
            tf = self.chassis_pose_state
            chassis_pose_state = tf.to_rep(
                to_rep="euler",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True
            )
            state["chassis_pose_state"] = chassis_pose_state
            state["chassis_pose_cmd"] = chassis_pose_state
            # print(f"chassis_pose_state:{state['chassis_pose_state']}")
        
        return state
    

    def reset(self):
        print("homing")
        pos_l = self.target_ee_pose_l.translation.data
        quat_l = self.target_ee_pose_l.rotation.as_quat()
        pos_r = self.target_ee_pose_r.translation.data
        quat_r = self.target_ee_pose_r.rotation.as_quat()
        msg_data = {
            "left_arm": {
                "position": [0.24341074480861002, 0.20270172465862218, 0.8721903150254733],
                "orientation": [-0.21443294997036247, 0.7123547815535977, -0.6193269491170522, 0.2510045921135677]
            },
            "right_arm": {
                "position": [0.2505307284496184, -0.358979302181211, 0.8904049646744537],
                "orientation": [-0.7401755608491304, 0.1724379910420439, -0.17812864687293192, 0.6250403695204636]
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

        # Publish object reset signal
        reset_msg = Int32()
        reset_msg.data = 1
        self.object_reset_pub_.publish(reset_msg)
        print("Published object reset signal")
        return None        

    def close(self):
        print("Closing robot connections...")
        rclpy.shutdown()

    def renew_ee_pose(self):
        self.target_ee_pose_l = self.arm_origin_l
        self.target_ee_pose_r = self.arm_origin_r


    #head
    def teleop_convert_head(self, tf):
        tf_translation = tf[:3]
        tf_rotation = Rotation.from_quat(tf[3:7])

        tf_teleop = Transform(
            rotation=tf_rotation,
            translation=tf_translation
        )
        tf_target_ee = self.head_origin * tf_teleop
        self.target_ee_pose_head = tf_target_ee

        self.target_pose_trunk = self.trunk_origin * tf_teleop

        target_ee = tf_target_ee.to_rep(
            to_rep="euler", 
            seq="ZYX", 
            degrees=not self.is_radian, 
            euler_in_rpy=True 
        )
        # # pub to /tf
        # transform_stamped = TransformStamped()
        # transform_stamped.header.stamp = self.get_clock().now().to_msg()
        # transform_stamped.header.frame_id = "world"
        # transform_stamped.child_frame_id = "base_link_tag"
        
        # transform_stamped.transform.translation.x = tf_target_ee.translation[0]
        # transform_stamped.transform.translation.y = tf_target_ee.translation[1]
        # transform_stamped.transform.translation.z = tf_target_ee.translation[2]
        
        # quat = tf_target_ee.rotation.as_quat()
        # transform_stamped.transform.rotation.x = quat[0]
        # transform_stamped.transform.rotation.y = quat[1]
        # transform_stamped.transform.rotation.z = quat[2]
        # transform_stamped.transform.rotation.w = quat[3]
        
        # tf2_ros.TransformBroadcaster(self).sendTransform(transform_stamped)      

        return np.concatenate([target_ee, tf[7:]])  
    
    def set_new_origin_head(self):
        self.head_origin = self.ee_pose_head_tf
        self.trunk_origin = self.trunk_tf
        # self.print_ori_h_count += 1
        # if self.print_ori_h_count > 400:
        #     print(f"head_origin: trans={self.head_origin.translation}, rot={self.head_origin.rotation.as_quat()}")
        #     self.print_ori_h_count = 0
        
        return None   
    
    def pose_w2b_callback(self, msg):
        # print(f"pose_w2b_callback:{msg}")
        try:
            self.ee_pose_head_tf = Transform(
                rotation=Rotation.from_quat([msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]),
                translation=np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
            )
            self.chassis_pose_state = self.ee_pose_head_tf
        except Exception as e:
            self.get_logger().error(f"Error in pose_w2b_callback: {e}")
            raise  # 重新抛出异常以便上层处理
        return None


def main(args=None):
    node = BridgeNode("lerobot_ros2_bridge")
    rclpy.spin(node)
    rclpy.shutdown()