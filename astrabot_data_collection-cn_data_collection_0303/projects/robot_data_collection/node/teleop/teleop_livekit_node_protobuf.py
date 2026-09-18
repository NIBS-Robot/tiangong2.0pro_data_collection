"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-09-04 13:52:31
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.Protos.TeleopFrame_pb2 import (
    TeleopFrame as TeleopFrameProto,
)
import pyarrow as pa
from collections import deque
import os
import numpy as np


GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))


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
                    # Handle protobuf byte data
                    raw_data = bytes(event["value"][0].as_py())
                    # print(f"[Teleop] raw_data: {raw_data}")
                    if isinstance(raw_data, bytes):
                        self.process_raw_data(raw_data)
                    elif isinstance(raw_data, str):
                        # Fallback for string data (legacy support)
                        self.process_raw_data(raw_data.encode("utf-8"))
                    else:
                        print(f"[Teleop] Unexpected data type: {type(raw_data)}")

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
                self.send_output(f"JS_{side}_push_left", [0])
                print(self.parse_topic(f"JS_{side}_push_left"))
            elif current_data == 2:  # RJS push up
                self.send_output(f"JS_{side}_push_up", [0])
                print(self.parse_topic(f"JS_{side}_push_up"))
            elif current_data == 3:  # RJS push right
                self.send_output(f"JS_{side}_push_right", [0])
                print(self.parse_topic(f"JS_{side}_push_right"))
            elif current_data == 4:  # RJS push down
                self.send_output(f"JS_{side}_push_down", [0])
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

    def update_gripper(self, data_dict: dict) -> dict:
        """Update gripper state based on gripper mode and previous status"""
        if data_dict.get("Signal_Mode", 0) == 0:
            if GRIPPER_MODE == 0:
                # Mode 0: Joystick button toggle gripper pause
                rjs = np.linalg.norm(data_dict.get("Axis_RJS", [0, 0])) > 0.5
                ljs = np.linalg.norm(data_dict.get("Axis_LJS", [0, 0])) > 0.5
                button_rising_edge_rjs = (
                    rjs != self.previous_status["Button_RJS"]
                ) and rjs
                button_rising_edge_ljs = (
                    ljs != self.previous_status["Button_LJS"]
                ) and ljs

                if button_rising_edge_rjs:
                    self.previous_status[
                        "right_gripper_pause_state"
                    ] = not self.previous_status["right_gripper_pause_state"]
                if self.previous_status["right_gripper_pause_state"]:
                    data_dict["Action_R"][-1] = self.previous_status[
                        "Axis_IndexTrigger_R"
                    ]
                else:
                    self.previous_status["Axis_IndexTrigger_R"] = data_dict.get(
                        "Axis_IndexTrigger_R", 0.0
                    )

                if button_rising_edge_ljs:
                    self.previous_status[
                        "left_gripper_pause_state"
                    ] = not self.previous_status["left_gripper_pause_state"]
                if self.previous_status["left_gripper_pause_state"]:
                    data_dict["Action_L"][-1] = self.previous_status[
                        "Axis_IndexTrigger_L"
                    ]
                else:
                    self.previous_status["Axis_IndexTrigger_L"] = data_dict.get(
                        "Axis_IndexTrigger_L", 0.0
                    )

                self.previous_status["Button_RJS"] = rjs
                self.previous_status["Button_LJS"] = ljs

            elif GRIPPER_MODE == 1:
                # Mode 1: Trigger touch toggle gripper state
                current_trigger_state_r = (
                    data_dict.get("Axis_IndexTrigger_R", 0.0) > 0.5
                )
                if (
                    self.previous_status["Button_Touch_IndexTrigger_R"]
                    and not current_trigger_state_r
                ):
                    self.previous_status[
                        "trigger_toggle_state_R"
                    ] = not self.previous_status["trigger_toggle_state_R"]
                self.previous_status["Button_Touch_IndexTrigger_R"] = (
                    current_trigger_state_r
                )
                data_dict["Action_R"][-1] = float(
                    self.previous_status["trigger_toggle_state_R"]
                )

                current_trigger_state_l = (
                    data_dict.get("Axis_IndexTrigger_L", 0.0) > 0.5
                )
                if (
                    self.previous_status["Button_Touch_IndexTrigger_L"]
                    and not current_trigger_state_l
                ):
                    self.previous_status[
                        "trigger_toggle_state_L"
                    ] = not self.previous_status["trigger_toggle_state_L"]
                self.previous_status["Button_Touch_IndexTrigger_L"] = (
                    current_trigger_state_l
                )
                data_dict["Action_L"][-1] = float(
                    self.previous_status["trigger_toggle_state_L"]
                )

            elif GRIPPER_MODE == 2:
                # Mode 2: Raw gripper mode (no modification)
                pass
            else:
                raise ValueError(f"Invalid gripper mode: {GRIPPER_MODE}")

        return data_dict

    def protobuf_to_dict(self, raw_data: bytes) -> dict:
        """Convert protobuf byte data to dictionary format compatible with existing code"""
        try:
            # Parse protobuf data
            # print(f"[Teleop] raw_data: {raw_data}")
            proto_frame = TeleopFrameProto()
            proto_frame.ParseFromString(raw_data)

            # action_r = proto_frame.data_body.action_right
            # logging_action_r = [action_r.pos_x, action_r.pos_y, action_r.pos_z,
            #                     action_r.rot_x, action_r.rot_y, action_r.rot_z, action_r.rot_w]
            # print(f"[Teleop] logging_action_r: {logging_action_r}")
            data = {}
            # Extract action poses (7 elements: pos + quat, gripper will be added later)
            if proto_frame.data_body.HasField("action_right"):
                action_r = proto_frame.data_body.action_right
                data["Action_R"] = [
                    action_r.pos_x,
                    action_r.pos_y,
                    action_r.pos_z,
                    action_r.rot_x,
                    action_r.rot_y,
                    action_r.rot_z,
                    action_r.rot_w,
                    proto_frame.data_body.axes.axis_trig_right,  # Placeholder for gripper value, will be updated by update_gripper
                ]
            else:
                # Default Action_R if not present
                data["Action_R"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            if proto_frame.data_body.HasField("action_left"):
                action_l = proto_frame.data_body.action_left
                data["Action_L"] = [
                    action_l.pos_x,
                    action_l.pos_y,
                    action_l.pos_z,
                    action_l.rot_x,
                    action_l.rot_y,
                    action_l.rot_z,
                    action_l.rot_w,
                    proto_frame.data_body.axes.axis_trig_left,  # Placeholder for gripper value, will be updated by update_gripper
                ]
            else:
                # Default Action_L if not present
                data["Action_L"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            if proto_frame.data_body.HasField("action_head"):
                action_h = proto_frame.data_body.action_head
                data["Action_Head"] = [
                    action_h.pos_x,
                    action_h.pos_y,
                    action_h.pos_z,
                    action_h.rot_x,
                    action_h.rot_y,
                    action_h.rot_z,
                    action_h.rot_w,  # Placeholder for gripper value, will be updated by update_gripper
                    0.0,  # Placeholder for gripper value, will be updated by update_gripper
                ]
            else:
                # Default Action_Head if not present
                data["Action_Head"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            # Extract button states
            if proto_frame.data_body.HasField("buttons"):
                buttons = proto_frame.data_body.buttons
                data["Button_A"] = buttons.button_a
                data["Button_B"] = buttons.button_b
                data["Button_X"] = buttons.button_x
                data["Button_Y"] = buttons.button_y
                data["Button_RJS"] = buttons.button_js_right
                data["Button_LJS"] = buttons.button_js_left

                # Touch buttons
                data["Button_Touch_A"] = buttons.button_a_touch
                data["Button_Touch_B"] = buttons.button_b_touch
                data["Button_Touch_X"] = buttons.button_x_touch
                data["Button_Touch_Y"] = buttons.button_y_touch
                data["Button_Touch_RJS"] = buttons.button_js_right_touch
                data["Button_Touch_LJS"] = buttons.button_js_left_touch
                data["Button_Touch_IndexTrigger_R"] = buttons.button_trig_right_touch
                data["Button_Touch_IndexTrigger_L"] = buttons.button_trig_left_touch
            else:
                # Default button states if not present
                data["Button_A"] = False
                data["Button_B"] = False
                data["Button_X"] = False
                data["Button_Y"] = False
                data["Button_RJS"] = False
                data["Button_LJS"] = False
                data["Button_Touch_A"] = False
                data["Button_Touch_B"] = False
                data["Button_Touch_X"] = False
                data["Button_Touch_Y"] = False
                data["Button_Touch_RJS"] = False
                data["Button_Touch_LJS"] = False
                data["Button_Touch_IndexTrigger_R"] = False
                data["Button_Touch_IndexTrigger_L"] = False

            # Extract axis values
            if proto_frame.data_body.HasField("axes"):
                axes = proto_frame.data_body.axes
                data["Axis_IndexTrigger_R"] = axes.axis_trig_right
                data["Axis_IndexTrigger_L"] = axes.axis_trig_left
                data["Axis_HandTrigger_R"] = axes.axis_grip_right
                data["Axis_HandTrigger_L"] = axes.axis_grip_left
                data["Axis_RJS"] = axes.axis_js_right
                data["Axis_LJS"] = axes.axis_js_left
            else:
                # Default axis values if not present
                data["Axis_IndexTrigger_R"] = 0.0
                data["Axis_IndexTrigger_L"] = 0.0
                data["Axis_HandTrigger_R"] = 0.0
                data["Axis_HandTrigger_L"] = 0.0
                data["Axis_RJS"] = [0.0, 0.0]
                data["Axis_LJS"] = [0.0, 0.0]
                data["Action_R"][-1] = 0.0
                data["Action_L"][-1] = 0.0

            # Extract safety flags
            # if proto_frame.HasField("header"):
            data["isSafe_R"] = proto_frame.header.pose_valid_right
            data["isSafe_L"] = proto_frame.header.pose_valid_left
            data["isActive_Head"] = proto_frame.header.pose_valid_head

            # Extract calibration poses
            if proto_frame.data_body.HasField("calibration_poses"):
                calib = proto_frame.data_body.calibration_poses
                if calib.HasField("pose_to_calibration_base_right"):
                    pose_r = calib.pose_to_calibration_base_right
                    data["Pose_to_CalibrationBase_R"] = [
                        pose_r.pos_x,
                        pose_r.pos_y,
                        pose_r.pos_z,
                        pose_r.rot_x,
                        pose_r.rot_y,
                        pose_r.rot_z,
                        pose_r.rot_w,
                    ]

                if calib.HasField("pose_to_calibration_base_left"):
                    pose_l = calib.pose_to_calibration_base_left
                    data["Pose_to_CalibrationBase_L"] = [
                        pose_l.pos_x,
                        pose_l.pos_y,
                        pose_l.pos_z,
                        pose_l.rot_x,
                        pose_l.rot_y,
                        pose_l.rot_z,
                        pose_l.rot_w,
                    ]

                if calib.HasField("pose_to_calibration_base_head"):
                    pose_h = calib.pose_to_calibration_base_head
                    data["Pose_to_CalibrationBase_Head"] = [
                        pose_h.pos_x,
                        pose_h.pos_y,
                        pose_h.pos_z,
                        pose_h.rot_x,
                        pose_h.rot_y,
                        pose_h.rot_z,
                        pose_h.rot_w,
                    ]

            # Extract function controls
            if proto_frame.data_body.HasField("functions"):
                functions = proto_frame.data_body.functions
                data["Function_JS_DPad_left"] = functions.function_js_dpad_left
                data["Function_JS_DPad_right"] = functions.function_js_dpad_right
            else:
                # Default function controls if not present
                data["Function_JS_DPad_left"] = 0
                data["Function_JS_DPad_right"] = 0

            # Extract signal mode
            data["Signal_Mode"] = proto_frame.data_body.signal_mode

            # Update gripper state based on gripper mode
            data = self.update_gripper(data)

            # print(f"[Teleop] data: {data}")
            return data

        except Exception as e:
            print(f"[Teleop] Error parsing protobuf data in protobuf_to_dict: {e}")
            return {}

    def process_raw_data(self, raw_data: bytes):
        """Process protobuf byte data and convert to frame queue format"""
        # Convert protobuf bytes to dictionary format
        frame_data = self.protobuf_to_dict(raw_data)
        # print(f"[Teleop] frame_data: {frame_data}")
        # Push to frame queue
        if frame_data:
            self.frame_queue.append(frame_data)
            # print(f"[Teleop] Processed protobuf frame: {len(frame_data)} fields")
        else:
            print(f"[Teleop] Empty frame data from protobuf")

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
