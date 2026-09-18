"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-09-04 13:52:31
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    TeleopFrame,
)
import pyarrow as pa
from collections import deque
import os
# from robot_runtime.dora import (
#     DoraNodeChild,
#     TimerOutput,
#     NodeOutput,
#     NodeInput,
#     PythonSource,
# )

GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))
# PUBLISH_NULL_ACTION = os.getenv("PUBLISH_NULL_ACTION", "0") == "1"


# class TeleopLivekitNodeConfig(DoraNodeChild):
#     def _source(self):
#         return PythonSource(module="robot_data_collection.node.teleop.teleop_livekit_node")

#     def _inputs(self):
#         return [
#             NodeInput(name="tick", data_type="timer").with_source(
#                 TimerOutput(interval="millis/5")
#             ),
#             NodeInput(name="stop"),
#             NodeInput(name="teleop_raw_data"),
#         ]

#     def _outputs(self):
#         return [
#             # Actions: pose + quat + gripper =  3 + 4 + 1
#             NodeOutput(name="Action_R"),
#             NodeOutput(name="Action_L"),
#             NodeOutput(name="Action_Head"),
#             # Buttons: Boolean
#             NodeOutput(name="Button_A"),
#             NodeOutput(name="Button_B"),
#             NodeOutput(name="Button_X"),
#             NodeOutput(name="Button_Y"),
#             NodeOutput(name="Button_RJS"),
#             NodeOutput(name="Button_LJS"),
#             # Pressed to switch the gripper pose (true, false)
#             NodeOutput(name="Button_Trigger_R"),
#             NodeOutput(name="Button_Trigger_L"),
#             # Touch Buttons: Boolean
#             NodeOutput(name="Button_Touch_A"),
#             NodeOutput(name="Button_Touch_B"),
#             NodeOutput(name="Button_Touch_X"),
#             NodeOutput(name="Button_Touch_Y"),
#             NodeOutput(name="Button_Touch_RJS"),
#             NodeOutput(name="Button_Touch_LJS"),
#             NodeOutput(name="Button_Touch_IndexTrigger_R"),
#             NodeOutput(name="Button_Touch_IndexTrigger_L"),
#             # Axes: Float
#             NodeOutput(name="Axis_IndexTrigger_R"),
#             NodeOutput(name="Axis_IndexTrigger_L"),
#             NodeOutput(name="Axis_HandTrigger_R"),
#             NodeOutput(name="Axis_HandTrigger_L"),
#             NodeOutput(name="Axis_RJS"),
#             NodeOutput(name="Axis_LJS"),
#             # Safety and Status
#             NodeOutput(name="isSafe_R"),
#             NodeOutput(name="isSafe_L"),
#             # Pose to Calibration Base
#             NodeOutput(name="Pose_to_CalibrationBase_R"),
#             NodeOutput(name="Pose_to_CalibrationBase_L"),
#             NodeOutput(name="Pose_to_CalibrationBase_Head"),
#             # Function States
#             NodeOutput(name="Function_Calibrate"),
#             NodeOutput(name="Function_CurrentMode"),
#             NodeOutput(name="Fun_status_corrected"),
#             NodeOutput(name="Fun_status_abort"),
#             NodeOutput(name="Fun_status_smooth"),
#             NodeOutput(name="Fun_status_fail"),
#             NodeOutput(name="Fun_exit"),
#         ]

#     # TODO: add config


class TeleopAllInOneNode:
    def __init__(self) -> None:
        self.node = Node()
        self.frame_queue = deque(maxlen=1)
        self.output_list = None
        self.parse_output_list()
        # from pprint import pprint
        # pprint(self.output_list)
        # self.last_frame_data = TeleopFrame.default_data().data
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
            "Function_JS_DPad_left",
            "Function_JS_DPad_right",
            "Signal_Mode",
        }

        self.prev_button_state = {}

        self.prev_key_state = {
            "Function_JS_DPad_right": "0",
            "Function_JS_DPad_left": "0",
            # "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

        self.signal_mode = 0

    def run(self):
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    if data is None:
                        continue
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name.startswith("Signal_Mode"):
                                self.signal_mode = data[data_name]
                            elif data_name.startswith("Button"):
                                parsed_topic = self.parse_topic(data_name)
                                if self.signal_mode == 0:
                                    if data[
                                        data_name
                                    ] is not self.prev_button_state.get(
                                        parsed_topic, False
                                    ):
                                        # print(
                                        #     f"[Teleop] {parsed_topic} changed to {data[data_name]}"
                                        # )
                                        self.send_output(
                                            data_name, pa.array([data[data_name]])
                                        )
                                        self.prev_button_state[parsed_topic] = data[
                                            data_name
                                        ]
                                elif self.signal_mode == 1:
                                    if data[data_name] and (
                                        data[data_name]
                                        is not self.prev_button_state.get(
                                            parsed_topic, False
                                        )
                                    ):
                                        # print(
                                        #     f"[Teleop] {parsed_topic} changed to {data[data_name]}"
                                        # )
                                        self.send_output(
                                            data_name, pa.array([data[data_name]])
                                        )
                                    self.prev_button_state[parsed_topic] = data[
                                        data_name
                                    ]
                            elif data_name.startswith("Action_R"):
                                new_is_valid = data.get(
                                    "Axis_HandTrigger_R", 0.0
                                ) >= 0.5 and data.get("isSafe_R", False)
                                # print(f"[Teleop] Action_R: {data[data_name]}")
                                self.is_valid["Action_R"] = new_is_valid
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_R"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("Action_L"):
                                self.is_valid["Action_L"] = data.get(
                                    "Axis_HandTrigger_L", 0.0
                                ) >= 0.5 and data.get("isSafe_L", False)
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_L"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("isActive_Head"):
                                self.is_valid["Action_Head"] = data.get(
                                    "isActive_Head", False
                                )
                            elif data_name.startswith("Action_Head"):
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_Head"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("Pose_to_CalibrationBase"):
                                self.send_output(data_name, [data[data_name]])
                            elif data_name.startswith("Function_JS_DPad"):
                                self.send_js_dpad(data, data_name)
                            else:
                                self.send_output(data_name, [data[data_name]])
                elif event["id"] == "teleop_raw_data":
                    raw_data = str(event["value"][0].as_py())
                    # print(f"[Teleop] raw_data: {raw_data}")
                    self.process_raw_data(raw_data)

                elif event["id"] == "keyboard_event":
                    keyboard_event = event["value"][0].as_py()
                    self.send_output(f"kb_{keyboard_event}", [0])
                    # print(f"[Teleop] Trigger: kb_{keyboard_event}")

                if event["id"] == "stop":
                    self.stop()
                    break

    def parse_topic(self, topic: str):
        if self.signal_mode == 0:
            return topic
        else:
            return f"Fun_{topic}"

    def stop(self):
        print("[Teleop] Teleop node stopped.")

    def read_data(self):
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            # print(f"[Teleop] frame_data: {frame_data}")
            # self.last_frame_data = frame_data
            return frame_data
        else:
            return None

    def send_js_dpad(self, data, data_name):
        current_data = data.get(data_name, 0)
        side = data_name.split("_")[-1]
        if self.prev_key_state.get(data_name, "0") != current_data:
            if current_data == 1:  # RJS push left
                self.send_output(f"JS_{side}_push_left", [True])
                print(self.parse_topic(f"JS_{side}_push_left"))
            elif current_data == 2:  # RJS push up
                self.send_output(f"JS_{side}_push_up", [True])
                print(self.parse_topic(f"JS_{side}_push_up"))
            elif current_data == 3:  # RJS push right
                self.send_output(f"JS_{side}_push_right", [True])
                print(self.parse_topic(f"JS_{side}_push_right"))
            elif current_data == 4:  # RJS push down
                self.send_output(f"JS_{side}_push_down", [True])
                print(self.parse_topic(f"JS_{side}_push_down"))
        self.prev_key_state[data_name] = current_data

    def send_output(self, topic: str, data: list, metadata: dict = None):
        parsed_topic = self.parse_topic(topic)
        if self.output_list is not None:
            if parsed_topic in self.output_list or topic in self.output_list:
                if topic.startswith("kb_"):
                    self.node.send_output(topic, pa.array(data), metadata=metadata)
                    # print(f"[Teleop] Trigger: {topic}")
                else:
                    self.node.send_output(
                        parsed_topic, pa.array(data), metadata=metadata
                    )
        else:
            self.node.send_output(parsed_topic, pa.array(data), metadata=metadata)

    def process_raw_data(self, raw_data: str):
        frame = TeleopFrame.from_vr_data(raw_data, GRIPPER_MODE, self.previous_status)
        if frame is not None:
            self.frame_queue.append(frame.data.copy())
        # else:
        #     print(f"[Teleop] Parsed string error, return None frame.")

    def parse_output_list(self):
        try:
            for node in self.node.dataflow_descriptor().get("nodes", []):
                if node.get("id") == "teleop":
                    self.output_list = node.get("custom", {}).get("outputs")
                    return
        except Exception as e:
            print(f"[Teleop] Error parsing output list: {e}")

        print(
            f"[Teleop] Please set the teleop node id to 'teleop' to avoid unexpected warnings"
        )


if __name__ == "__main__":
    node = TeleopAllInOneNode()
    node.run()
