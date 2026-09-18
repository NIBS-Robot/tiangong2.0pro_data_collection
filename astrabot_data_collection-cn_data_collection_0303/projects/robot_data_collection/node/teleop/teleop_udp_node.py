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
import yaml
import time
import os
import pyarrow as pa


class TeleopAllInOneNode:
    def __init__(self, server_config, gripper_mode) -> None:
        self.node = Node()
        self.server = OculusTeleopUDPServer(server_config)
        self.teleop_reader = TeleopProcessor(gripper_mode)
        self.gripper_mode = gripper_mode

        self.prev_is_safe_r = None
        self.prev_is_valid_action_r = (
            None  # Add this line to track previous is_valid["Action_R"] value
        )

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
            "Function_Exit",
        }

        self.prev_button_state = {
            "Button_A": False,
            "Button_B": False,
            "Button_X": False,
            "Button_Y": False,
            "Button_RJS": False,
            "Button_LJS": False,
            "Button_Touch_A": False,
            "Button_Touch_B": False,
            "Button_Touch_X": False,
            "Button_Touch_Y": False,
            "Button_Touch_RJS": False,
            "Button_Touch_LJS": False,
            "Button_Touch_IndexTrigger_R": False,
            "Button_Touch_IndexTrigger_L": False,
            "Function_Calibrate": False,
        }

        self.prev_key_state = {
            "Function_EpisodeMarking": "0",
            "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }
        self.prev_text = ""

    def run(self):
        self.server.start()
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    # print(data)
                    # print(data["Function_Calibrate"])
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name in self.prev_button_state.keys():
                                if (
                                    data[data_name]
                                    is not self.prev_button_state[data_name]
                                ):
                                    # print(
                                    #     f"Sending {data_name} with value {data[data_name]}"
                                    # )
                                    self.node.send_output(
                                        data_name, pa.array([data[data_name]])
                                    )
                                    self.prev_button_state[data_name] = data[data_name]
                            elif data_name.startswith("Action_R"):
                                new_is_valid = (
                                    data["Axis_HandTrigger_R"] >= 0.5
                                    and data["isSafe_R"]
                                )
                                self.is_valid["Action_R"] = new_is_valid
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_R"]},
                                )
                            elif data_name.startswith("Action_L"):
                                self.is_valid["Action_L"] = (
                                    data["Axis_HandTrigger_L"] >= 0.5
                                    and data["isSafe_L"]
                                )
                                # print(data["Action_L"])
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_L"]},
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
                            elif data_name.startswith("Function_EpisodeMarking"):
                                self.send_episode_marking(data, data_name)
                            elif data_name.startswith("Function_Exit"):
                                current_data = data[data_name]
                                if current_data and (
                                    current_data != self.prev_key_state[data_name]
                                ):
                                    print("fun_exit")
                                    self.node.send_output("Fun_exit", pa.array([0]))

                                self.prev_key_state[data_name] = current_data
                            else:
                                # if data_name.startswith("Function_Calibrate"):
                                #     print(data[data_name])
                                self.node.send_output(
                                    data_name, pa.array([data[data_name]])
                                )
                if event["id"] == "send_text":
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

    def stop(self):
        self.server.stop()

    def read_data(self):
        for part, mydeque in self.server.buffer.items():
            if len(mydeque) > 0:
                next_frame = mydeque.popleft()
                self.teleop_reader.process_message(next_frame, part)
        return self.teleop_reader.dora_data

    def send_episode_marking(self, data, data_name):
        current_data = data[data_name]
        # print(f"[udp node]marking data: {current_data}")
        if self.prev_key_state[data_name] != current_data:
            if current_data == 1: # RJS push left
                self.node.send_output("Fun_status_corrected", pa.array([0]))
                print("fun_status_corrected")
            elif current_data == 2: # RJS push up
                self.node.send_output("Fun_status_abort", pa.array([0]))
                print("fun_status_abort")
            elif current_data == 3: # RJS push right
                self.node.send_output("Fun_status_smooth", pa.array([0]))
                print("fun_status_smooth")
            elif current_data == 4: # RJS push down
                self.node.send_output("Fun_status_fail", pa.array([0]))
                print("fun_status_fail")
        self.prev_key_state[data_name] = current_data


if __name__ == "__main__":
    server_config = yaml.safe_load(open(os.getenv("SERVER_CONFIG"), "r"))
    # teleop_config = yaml.safe_load(open(os.getenv("TELEOP_CONFIG"), 'r'))
    gripper_mode = int(os.getenv("GRIPPER_MODE", "0"))
    node = TeleopAllInOneNode(server_config=server_config, gripper_mode=gripper_mode)
    node.run()
