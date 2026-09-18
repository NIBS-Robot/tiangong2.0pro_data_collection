"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-06-11 18:46:11
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/node/teleop/teleop_all_in_one_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.teleop_new import TeleopProcessor
from robot_data_collection.node.teleop.udp_server_new import (
    OculusTeleopUDPServer,
)
from robot_common.utils.transform_util import Transform, Rotation
import numpy as np
import yaml
import time
import os
import pyarrow as pa


class TeleopAllInOneNode:
    def __init__(self, server_config, gripper_mode, is_robot_in_radian) -> None:
        self.node = Node()
        self.server = OculusTeleopUDPServer(server_config)
        self.teleop_reader = TeleopProcessor(gripper_mode)
        self.gripper_mode = gripper_mode
        self.is_radian = is_robot_in_radian

        self.prev_is_safe_r = None
        self.prev_is_valid_action_r = (
            None  # Add this line to track previous is_valid["Action_R"] value
        )
        self.dual_teleop_mode = False
        self.data_name_list = {
            "Action_R",
            "Action_L",
            "Action_Head",
            "Button_A",
            "Button_B",
            "Button_X",
            "Button_Y",
            "Button_RJS",
            "Button_LJS",
            "Button_Touch_A",
            "Button_Touch_B",
            "Button_Touch_X",
            "Button_Touch_Y",
            "Button_Touch_RJS",
            "Button_Touch_LJS",
            "Button_Touch_IndexTrigger_R",
            "Button_Touch_IndexTrigger_L",
            "Axis_IndexTrigger_R",
            "Axis_IndexTrigger_L",
            "Axis_HandTrigger_R",
            "Axis_HandTrigger_L",
            "Axis_IndexTrigger_R",
            "Axis_IndexTrigger_L",
            "Axis_HandTrigger_R",
            "Axis_HandTrigger_L",
            "Axis_RJS",
            "Axis_LJS",
            "isSafe_R",
            "isSafe_L",
            "isActive_Head",  # send from VR, when safe and data["isActive_Head"] is true
            "Pose_to_CalibrationBase_R",
            "Pose_to_CalibrationBase_L",
            "Pose_to_CalibrationBase_Head",
            "Function_Calibrate",
            "Function_CurrentMode",
            "Function_EpisodeMarking",
        }

        self.prev_button_state = {
            "Button_A": None,
            "Button_B": None,
            "Button_X": None,
            "Button_Y": None,
            "Button_RJS": None,
            "Button_LJS": None,
            "Button_Touch_A": None,
            "Button_Touch_B": None,
            "Button_Touch_X": None,
            "Button_Touch_Y": None,
            "Button_Touch_RJS": None,
            "Button_Touch_LJS": None,
            "Button_Touch_IndexTrigger_R": None,
            "Button_Touch_IndexTrigger_L": None,
            "Function_Calibrate": None,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }
        self.prev_text = ""

        # robot config for dual arm sync control
        self.slave_base_to_base = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[0.0, 0.0, 0.0], degrees=not self.is_radian
            ),
            translation=np.array([0.0, -760.0, 0.0]),
        )
        self.master_base_to_base = Transform.identity()

        # the pose of right arm relative to left arm when activate dual arm control
        # use to calculate the right_to_left_on_base
        self.slave_to_slave_base = None
        self.master_to_master_base = None
        self.master_arm_target_pose_to_master_base = None

    def run(self):
        self.server.start()
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    # print(data["Function_Calibrate"])
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name in self.prev_button_state.keys():
                                if (
                                    data[data_name]
                                    is not self.prev_button_state[data_name]
                                ):
                                    # print(f"Sending {data_name} with value {data[data_name]}")
                                    self.node.send_output(
                                        data_name, pa.array([data[data_name]])
                                    )
                                    self.prev_button_state[data_name] = data[data_name]

                            elif data_name.startswith("Action_R"):
                                if (
                                    not self.dual_teleop_mode
                                    or self.master_arm == "right"
                                ):
                                    self.node.send_output(
                                        data_name,
                                        pa.array(data[data_name]),
                                        metadata={
                                            "is_valid": self.is_valid["Action_R"],
                                            "relative_pose": True,
                                        },
                                    )
                                else:
                                    # TODO: IMPLEMENT DUAL ARM CONTROL
                                    # sync the gripper action of master arm to slave arm
                                    gripper_action = data["Axis_IndexTrigger_L"]
                                    slave_arm_next_pose = (
                                        self.get_slave_arm_next_action()
                                    )
                                    slave_arm_next_pose = np.concatenate(
                                        [
                                            slave_arm_next_pose[:6],
                                            np.array([gripper_action]),
                                        ]
                                    )
                                    if slave_arm_next_pose is not None:
                                        self.node.send_output(
                                            data_name,
                                            pa.array(slave_arm_next_pose),
                                            metadata={
                                                "is_valid": self.is_valid["Action_R"],
                                                "relative_pose": False,
                                            },
                                        )
                            elif data_name.startswith("Action_L"):
                                if (
                                    not self.dual_teleop_mode
                                    or self.master_arm == "left"
                                ):
                                    self.is_valid["Action_L"] = (
                                        data["Axis_HandTrigger_L"] >= 0.5
                                        and data["isSafe_L"]
                                    )
                                    self.node.send_output(
                                        data_name,
                                        pa.array(data[data_name]),
                                        metadata={
                                            "is_valid": self.is_valid["Action_L"],
                                            "relative_pose": True,
                                        },
                                    )
                                else:
                                    # TODO: IMPLEMENT DUAL ARM CONTROL
                                    # sync the gripper action of master arm to slave arm
                                    gripper_action = data["Axis_IndexTrigger_R"]
                                    slave_arm_next_pose = (
                                        self.get_slave_arm_next_action()
                                    )
                                    slave_arm_next_pose = np.concatenate(
                                        [
                                            slave_arm_next_pose[:6],
                                            np.array([gripper_action]),
                                        ]
                                    )
                                    if slave_arm_next_pose is not None:
                                        self.node.send_output(
                                            data_name,
                                            pa.array(slave_arm_next_pose),
                                            metadata={
                                                "is_valid": self.is_valid["Action_L"],
                                                "relative_pose": False,
                                            },
                                        )
                            elif data_name.startswith("isActive_Head"):
                                self.is_valid["Action_Head"] = data["isActive_Head"]
                            elif data_name.startswith("Action_Head"):
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_Head"]},
                                )
                            elif data_name.startswith("Pose_to_CalibrationBase"):
                                # print("len(data[data_name]): ", len(data[data_name]), data[data_name])
                                self.node.send_output(
                                    data_name, pa.array(data[data_name])
                                )
                            else:
                                self.node.send_output(
                                    data_name, pa.array([data[data_name]])
                                )
                elif event["id"] == "master_arm_action":
                    master_arm_target_pose = event["value"].to_numpy()
                    master_arm_target_pose = master_arm_target_pose[:6]
                    # print("target_left_ee_pose: ", target_left_ee_pose) # in radian
                    master_arm_target_rotation = Rotation.from_euler(
                        "ZYX",
                        master_arm_target_pose[3:],
                        degrees=not self.is_radian,  # Changed to False since input is in radians
                    )
                    # print("target_left_ee_rotation tf: ", target_left_ee_rotation.as_quat())
                    master_arm_target_translation = master_arm_target_pose[:3]
                    master_arm_target_pose_tf = Transform(
                        rotation=master_arm_target_rotation,
                        translation=master_arm_target_translation,
                    )
                    self.master_arm_target_pose_to_master_base = (
                        master_arm_target_pose_tf
                    )

                elif event["id"] == "master_ee_pose":
                    master_ee_pose_np = event["value"].to_numpy()
                    master_ee_pose_tf = Transform(
                        rotation=Rotation.from_euler(
                            "ZYX", master_ee_pose_np[3:], degrees=not self.is_radian
                        ),
                        translation=master_ee_pose_np[:3],
                    )
                    self.master_to_master_base = master_ee_pose_tf

                elif event["id"] == "slave_ee_pose":
                    slave_ee_pose_np = event["value"].to_numpy()
                    slave_ee_pose_tf = Transform(
                        rotation=Rotation.from_euler(
                            "ZYX", slave_ee_pose_np[3:], degrees=not self.is_radian
                        ),
                        translation=slave_ee_pose_np[:3],
                    )
                    self.slave_to_slave_base = slave_ee_pose_tf

                elif event["id"] == "sync_teleop_mode_switch":
                    self.dual_teleop_mode = not self.dual_teleop_mode
                    print(
                        f"dual_teleop_mode: {'sync' if self.dual_teleop_mode else 'single'}"
                    )
                    if self.dual_teleop_mode:
                        # set slave to master ee pose
                        self.get_slaveEE_to_masterEE_on_base()
                    else:
                        self.slaveEE_to_masterEE_on_base = None
                        self.left_to_left_base = None

                elif event["id"] == "send_text":
                    text_received = str(event["value"][0].as_py())
                    if text_received != self.prev_text:
                        self.prev_text = text_received
                        print(f"Sending text: {text_received}")
                        self.server.update_broadcast_info("head", text_received)
                elif event["id"] == "stop":
                    self.stop()
                    while self.server.is_running:
                        time.sleep(0.1)
                    break

    def get_slaveEE_to_masterEE_on_base(self):
        # use left arm signal to control right arm, force them to have a fix relative pose.
        slave_to_base = self.slave_to_slave_base * self.slave_base_to_base
        master_to_base = self.master_to_master_base * self.master_base_to_base
        self.slaveEE_to_masterEE_on_base = (
            master_to_base.inverse() * self.slave_base_to_base * slave_to_base
        )

    def get_slave_arm_next_action(self):
        if self.slaveEE_to_masterEE_on_base is None:
            print("slaveEE_to_masterEE_on_base is not set, please set it first")
            return None
        slave_arm_next_pose = (
            self.slave_base_to_base.inverse()
            * self.master_arm_target_pose_to_master_base
            * self.slaveEE_to_masterEE_on_base
        )
        slave_arm_next_pose = slave_arm_next_pose.to_rep(
            to_rep="euler", seq="ZYX", degrees=not self.is_radian, euler_in_rpy=True
        )
        return np.concatenate([slave_arm_next_pose, np.array([0.0])])

    def stop(self):
        self.server.stop()

    def read_data(self):
        for part, mydeque in self.server.buffer.items():
            if len(mydeque) > 0:
                next_frame = mydeque.popleft()
                self.teleop_reader.process_message(next_frame, part)
        return self.teleop_reader.dora_data


if __name__ == "__main__":
    server_config = yaml.safe_load(open(os.getenv("SERVER_CONFIG"), "r"))
    # teleop_config = yaml.safe_load(open(os.getenv("TELEOP_CONFIG"), 'r'))
    gripper_mode = int(os.getenv("GRIPPER_MODE", "0"))
    master_arm = os.getenv("MASTER_ARM", "left")
    is_robot_in_radian = True if os.getenv("IS_ROBOT_IN_RADIAN", "1") == "1" else False
    node = TeleopAllInOneNode(
        server_config=server_config,
        gripper_mode=gripper_mode,
        is_robot_in_radian=is_robot_in_radian,
    )
    node.run()
