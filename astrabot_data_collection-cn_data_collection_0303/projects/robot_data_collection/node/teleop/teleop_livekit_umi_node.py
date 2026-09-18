"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-08-06 12:03:02
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_umi_teleop_handler import (
    TeleopFrame,
)
import pyarrow as pa
from collections import deque
import os

GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))
# PUBLISH_NULL_ACTION = os.getenv("PUBLISH_NULL_ACTION", "0") == "1"


class TeleopAllInOneNode:
    def __init__(self) -> None:
        self.node = Node()
        self.frame_queue = deque(maxlen=2)
        self.last_frame_data = TeleopFrame.default_data().data
        self.previous_status = {
            "Button_RJS": False,
            "Button_LJS": False,
            "right_gripper_pause_state": False,
            "left_gripper_pause_state": False,
            "Axis_IndexTrigger_R": 0.0,
            "Axis_IndexTrigger_L": 0.0,
            "Button_Touch_IndexTrigger_R": False,
            "Button_Touch_IndexTrigger_L": False,
            "trigger_toggle_state_R": False,
            "trigger_toggle_state_L": False,
        }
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

        self.prev_key_state = {
            "Function_EpisodeMarking": "0",
            "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

    def run(self):
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    # print(f"[Teleop] Data: {data}")
                    if data is None:
                        continue
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name.startswith("Button"):
                                if (
                                    data[data_name]
                                    is not self.prev_button_state[data_name]
                                ):
                                    # print(
                                    #     f"[Teleop] {data_name} changed to {data[data_name]}"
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
                                # print(f"[Teleop] Action_R: {data[data_name]}")
                                self.is_valid["Action_R"] = new_is_valid
                                # if (
                                #     not PUBLISH_NULL_ACTION
                                #     and not self.is_valid["Action_R"]
                                # ):
                                #     continue
                                # else:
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
                                # if (
                                #     not PUBLISH_NULL_ACTION
                                #     and not self.is_valid["Action_L"]
                                # ):
                                #     continue
                                # else:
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
                                self.node.send_output(
                                    data_name, pa.array([data[data_name]])
                                )
                elif event["id"] == "teleop_raw_data":
                    raw_data = str(event["value"][0].as_py())
                    self.process_raw_data(raw_data)
                elif event["id"] == "canvas_pointing":
                    print("canvas_pointing received")
                    pointing_data = event["value"][0].as_py()
                    print(f"[Teleop] Pointing data: {pointing_data}")
                    # self.process_pointing_data(pointing_data)
                # elif event["id"] == "send_text":
                #     text_received = str(event["value"][0].as_py())
                #     if text_received != self.prev_text:
                #         self.prev_text = text_received
                #         print(f"Sending text: {text_received}")
                #         self.send_boardcast_info(text_received, "teleop-boardcast")
                elif event["id"] == "keyboard_event":
                    keyboard_event = event["value"][0].as_py()
                    print(f"[Teleop] Trigger: kb_{keyboard_event}")
                    self.node.send_output(f"kb_{keyboard_event}", pa.array([0]))

                if event["id"] == "stop":
                    self.stop()
                    break

    def stop(self):
        print("[Teleop] Teleop node stopped.")

    def read_data(self):
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            self.last_frame_data = frame_data
            return frame_data
        else:
            return self.last_frame_data

    def send_episode_marking(self, data, data_name):
        current_data = data[data_name]
        # print(f"[udp node]marking data: {current_data}")
        if self.prev_key_state[data_name] != current_data:
            if current_data == 1:  # RJS push left
                self.node.send_output("Fun_status_corrected", pa.array([0]))
                print("fun_status_corrected")
            elif current_data == 2:  # RJS push up
                self.node.send_output("Fun_status_abort", pa.array([0]))
                print("fun_status_abort")
            elif current_data == 3:  # RJS push right
                self.node.send_output("Fun_status_smooth", pa.array([0]))
                print("fun_status_smooth")
            elif current_data == 4:  # RJS push down
                self.node.send_output("Fun_status_fail", pa.array([0]))
                print("fun_status_fail")
        self.prev_key_state[data_name] = current_data

    # def send_boardcast_info(self, data: str, topic: str):
    #     data = f"BOARDCAST|{data}|END"
    #     self.teleop_receiver.send_datapacket(data, topic)

    def process_raw_data(self, raw_data: str):
        frame = TeleopFrame.from_vr_data(raw_data, GRIPPER_MODE, self.previous_status)
        self.frame_queue.append(frame.data.copy())


if __name__ == "__main__":
    node = TeleopAllInOneNode()
    node.run()
