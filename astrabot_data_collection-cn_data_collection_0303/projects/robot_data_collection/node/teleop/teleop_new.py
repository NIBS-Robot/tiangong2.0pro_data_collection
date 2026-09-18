"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-20 13:00:00
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-06-11 19:21:28
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/node/teleop/teleop_new.py
Description: Teleop node for xarm-gripper pause.
"""

# import json, time, zmq
import numpy as np

# from scipy.spatial.transform import Rotation
from robot_data_collection.node.teleop.utils.transform import Transform
# from robot_data_collection.node.teleop.smoother import Smoother
# import logging

# Set up logging
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)


class TeleopProcessor:
    def __init__(self, gripper_mode):
        # self.smoother_config = config["smoother"]
        self.gripper_mode = gripper_mode
        self.old_gripper_pos_L = 0
        self.old_gripper_pos_R = 0
        self.old_ljs = False
        self.old_rjs = False
        self.left_gripper_pause_state = False
        self.right_gripper_pause_state = False
        self.old_trigger_state_L = False  # Track previous trigger state
        self.trigger_toggle_state_L = False  # Track toggle state
        self.old_trigger_state_R = False  # Track previous trigger state
        self.trigger_toggle_state_R = False  # Track toggle state
        # if self.smoother_config["use_smoother"]:
        #     self.smoother = {
        #             'right': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
        #             'left': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
        #             'head': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)]
        #         }

        self.button_toggle_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
            "Touch_A": False,
            "Touch_B": False,
            "Touch_X": False,
            "Touch_Y": False,
            "Touch_RJS": False,
            "Touch_LJS": False,
        }
        self.button_prev_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
            "Touch_A": False,
            "Touch_B": False,
            "Touch_X": False,
            "Touch_Y": False,
            "Touch_RJS": False,
            "Touch_LJS": False,
        }
        self.dora_data = {
            "Action_R": None,
            "Action_L": None,
            "Action_Head": None,
            # Buttons: Boolean
            "Button_A": None,
            "Button_B": None,
            "Button_X": None,
            "Button_Y": None,
            "Button_RJS": None,
            "Button_LJS": None,
            # Touch Buttons: Boolean
            "Button_Touch_A": None,
            "Button_Touch_B": None,
            "Button_Touch_X": None,
            "Button_Touch_Y": None,
            "Button_Touch_RJS": None,
            "Button_Touch_LJS": None,
            "Button_Touch_IndexTrigger_R": None,
            "Button_Touch_IndexTrigger_L": None,
            "Button_Touch_IndexTrigger_R": None,
            "Button_Touch_IndexTrigger_L": None,
            # Axes: Float
            "Axis_IndexTrigger_R": None,
            "Axis_IndexTrigger_L": None,
            "Axis_HandTrigger_R": None,
            "Axis_HandTrigger_L": None,
            "Axis_IndexTrigger_R": None,
            "Axis_IndexTrigger_L": None,
            "Axis_HandTrigger_R": None,
            "Axis_HandTrigger_L": None,
            "Axis_RJS": None,
            "Axis_LJS": None,
            "isSafe_R": None,
            "isSafe_L": None,
            "isActive_Head": None,
            "Pose_to_CalibrationBase_R": None,
            "Pose_to_CalibrationBase_L": None,
            "Pose_to_CalibrationBase_Head": None,
            "Function_Calibrate": None,
            "Function_CurrentMode": None,
            "Function_EpisodeMarking": None,
        }

    def process_message(self, data_frame, part: str):
        # HEADER|LENGTH|DATA|SEQUENCE_NUM|TIMESTAMP|VRIP|VRPORT|CHECKSUM|END

        if part == "right":
            # Action_right = self.smooth(data_frame.action, "right")
            Action_right = data_frame.action

            self.dora_data["Axis_HandTrigger_R"] = data_frame.axisHandTrigger
            self.dora_data["Axis_HandTrigger_R"] = data_frame.axisHandTrigger
            self.dora_data["Button_RJS"] = data_frame.buttonJS
            self.dora_data["Axis_RJS"] = data_frame.axisJS

            if self.gripper_mode == 0:
                rjs = np.linalg.norm(self.dora_data["Axis_RJS"]) > 0.5
                button_rising_edge = (rjs != self.old_rjs) and (rjs)
                if button_rising_edge:
                    self.right_gripper_pause_state = not self.right_gripper_pause_state
                if self.right_gripper_pause_state:
                    self.dora_data["Axis_IndexTrigger_R"] = self.old_gripper_pos_R
                else:
                    self.dora_data["Axis_IndexTrigger_R"] = data_frame.axisIndexTrigger
                    self.old_gripper_pos_R = self.dora_data["Axis_IndexTrigger_R"]

                self.old_rjs = rjs
                self.dora_data["Action_R"] = np.array(
                    Action_right.tolist() + [self.dora_data["Axis_IndexTrigger_R"]]
                )

            elif self.gripper_mode == 1:
                self.dora_data["Axis_IndexTrigger_R"] = data_frame.axisIndexTrigger
                current_trigger_state = data_frame.axisIndexTrigger > 0.5
                if self.old_trigger_state_R and not current_trigger_state:
                    self.trigger_toggle_state_R = not self.trigger_toggle_state_R
                self.old_trigger_state_R = current_trigger_state
                self.dora_data["Action_R"] = np.array(
                    Action_right.tolist() + [self.trigger_toggle_state_R]
                )

            elif self.gripper_mode == 2:
                self.dora_data["Axis_IndexTrigger_R"] = data_frame.axisIndexTrigger
                self.dora_data["Action_R"] = np.array(
                    Action_right.tolist()
                    + [1 if self.dora_data["Axis_IndexTrigger_R"] > 0.5 else 0]
                )

            self.dora_data["Button_A"] = data_frame.buttonA
            self.dora_data["Button_B"] = data_frame.buttonB
            self.dora_data["Button_Touch_A"] = data_frame.buttonTouchA
            self.dora_data["Button_Touch_B"] = data_frame.buttonTouchB
            self.dora_data["Button_Touch_RJS"] = data_frame.buttonTouchJS
            self.dora_data["Button_Touch_IndexTrigger_R"] = (
                data_frame.buttonTouchIndexTrigger
            )
            self.dora_data["isSafe_R"] = data_frame.isSafe
            self.dora_data["Pose_to_CalibrationBase_R"] = (
                data_frame.poseToCalibrationBase
            )

        elif part == "left":
            Action_left = self.smooth(data_frame.action, "left")
            self.dora_data["Axis_HandTrigger_L"] = data_frame.axisHandTrigger
            self.dora_data["Button_LJS"] = data_frame.buttonJS
            self.dora_data["Axis_LJS"] = data_frame.axisJS

            if self.gripper_mode == 0:
                ljs = np.linalg.norm(self.dora_data["Axis_LJS"]) > 0.5
                button_rising_edge = (ljs != self.old_ljs) and (ljs)
                if button_rising_edge:
                    self.left_gripper_pause_state = not self.left_gripper_pause_state
                if self.left_gripper_pause_state:
                    self.dora_data["Axis_IndexTrigger_L"] = self.old_gripper_pos_L
                else:
                    self.dora_data["Axis_IndexTrigger_L"] = data_frame.axisIndexTrigger
                    self.old_gripper_pos_L = self.dora_data["Axis_IndexTrigger_L"]
                self.old_ljs = ljs
                self.dora_data["Action_L"] = np.array(
                    Action_left.tolist() + [self.dora_data["Axis_IndexTrigger_L"]]
                )

            elif self.gripper_mode == 1:
                self.dora_data["Axis_IndexTrigger_L"] = data_frame.axisIndexTrigger
                current_trigger_state = data_frame.axisIndexTrigger > 0.5
                if self.old_trigger_state_L and not current_trigger_state:
                    self.trigger_toggle_state_L = not self.trigger_toggle_state_L
                self.old_trigger_state_L = current_trigger_state
                self.dora_data["Action_L"] = np.array(
                    Action_left.tolist() + [self.trigger_toggle_state_L]
                )

            elif self.gripper_mode == 2:
                self.dora_data["Axis_IndexTrigger_L"] = data_frame.axisIndexTrigger
                self.dora_data["Action_L"] = np.array(
                    Action_left.tolist()
                    + [1 if self.dora_data["Axis_IndexTrigger_L"] > 0.5 else 0]
                )

            self.dora_data["Button_X"] = data_frame.buttonA
            self.dora_data["Button_Y"] = data_frame.buttonB
            self.dora_data["Button_Touch_X"] = data_frame.buttonTouchA
            self.dora_data["Button_Touch_Y"] = data_frame.buttonTouchB
            self.dora_data["Button_Touch_LJS"] = data_frame.buttonTouchJS
            self.dora_data["Button_Touch_IndexTrigger_L"] = (
                data_frame.buttonTouchIndexTrigger
            )
            self.dora_data["isSafe_L"] = data_frame.isSafe
            self.dora_data["Pose_to_CalibrationBase_L"] = (
                data_frame.poseToCalibrationBase
            )

        elif part == "head":
            Action_head = self.smooth(data_frame.action, "head")
            self.dora_data["Action_Head"] = np.array(Action_head.tolist() + [0])
            self.dora_data["isActive_Head"] = data_frame.isActiveHead
            self.dora_data["Pose_to_CalibrationBase_Head"] = (
                data_frame.poseToCalibrationBase
            )
            self.dora_data["Function_Calibrate"] = data_frame.functionCalibrationBase
            self.dora_data["Function_CurrentMode"] = data_frame.functionCurrentMode
            self.dora_data["Function_EpisodeMarking"] = (
                data_frame.functionEpisodeMarking
            )
            self.dora_data["Function_Exit"] = data_frame.functionExit
        else:
            raise ValueError(f"Invalid part: {part}")

    def smooth(self, raw_data, part: str):
        # if self.smoother_config["use_smoother"]:
        #     raw_trn = raw_data[:3]
        #     raw_rot = Rotation.from_quat(raw_data[3:]).as_euler("xyz").tolist()
        #     smoothed_trn = [self.smoother[part][i].filter(raw_trn[i]) for i in range(3)]
        #     smoothed_rot_euler = [self.smoother[part][i + 3].filter(raw_rot[i]) for i in range(3)]
        #     smoothed_rot = Rotation.from_euler("xyz", smoothed_rot_euler).as_quat().tolist()
        #     return np.array(smoothed_trn + smoothed_rot)
        # else:
        return raw_data

    def prase_toggle_button(self, button: bool, button_name: str):
        if button and (button is not self.button_prev_state[button_name]):
            self.button_toggle_state[button_name] = not self.button_toggle_state[
                button_name
            ]
        self.button_prev_state[button_name] = button
        return self.button_toggle_state[button_name]

    def parse_Matrix(self, matrix: str):
        np_matrix = np.array(list(map(float, matrix.strip().split(",")))).reshape(4, 4)
        tf = Transform.from_matrix(np_matrix)
        return tf

    def parse_array(self, array: str):
        np_array = np.array(list(map(float, array.strip().split(","))))
        return np_array
