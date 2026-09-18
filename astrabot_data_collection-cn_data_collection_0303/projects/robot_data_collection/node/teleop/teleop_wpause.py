'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-20 13:00:00
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-07 13:08:06
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/teleop_wpause.py
Description: Teleop node for xarm-gripper pause.
'''


#import json, time, zmq
import numpy as np
from scipy.spatial.transform import Rotation
from robot_data_collection.node.teleop.utils.transform import Transform
from robot_data_collection.node.teleop.smoother import Smoother
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TeleopProcessor:
    def __init__(self, config):
        self.smoother_config = config["smoother"]
        self.old_gripper_pos_L = 0
        self.old_gripper_pos_R = 0
        self.old_ljs = False
        self.old_rjs = False
        self.left_gripper_pause_state = False
        self.right_gripper_pause_state = False
        if self.smoother_config["use_smoother"]:
            self.smoother = {
                    'right': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
                    'left': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
                    'head': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)]
                }

        self.button_toggle_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
        }
        self.button_prev_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
        }
        self.dora_data = {
            # Function specific outputs
            "teleop_follow_right": None,
            "teleop_follow_left": None,
            "teleop_record": None,
            "teleop_gohome": None,
            "teleop_emergency_stop": None,
            # Actions: pose + quat + gripper =  3 + 4 + 1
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
            # Axes: Float
            "Axis_Trigger_R": None,
            "Axis_Trigger_L": None,
            "Axis_Gripper_R": None,
            "Axis_Gripper_L": None,
            "Axis_RJS": None,
            "Axis_LJS": None,
            
            "isActive_Head": None,
        }

    def process_message(self, message, part: str):
        # HEADER|LENGTH|DATA|TIMESTAMP|VRIP|VRPORT|CHECKSUM|END

        if message == "":
            return
        raw_split_data = message.split("|")
        if len(raw_split_data) > 2:
            data = raw_split_data[2]
        else:
            data = raw_split_data
        
        split_data = data.strip().split(";")
        if part == "right":
            Action_right = self.smooth(self.parse_array(split_data[0]), "right")
                
            self.dora_data["Axis_Gripper_R"] = float(split_data[5])
            self.dora_data["Button_RJS"] = split_data[3].strip() == "1"
            self.dora_data["Axis_RJS"] = self.parse_array(split_data[6])
            rjs = np.linalg.norm(self.dora_data["Axis_RJS"]) > 0.5
            #logger.info(f"Axis_RJS: {self.dora_data['Axis_RJS']}")
            # Detect rising edge (False to True transition)
            button_rising_edge = (rjs != self.old_rjs) and (rjs)
            
            
            # Toggle pause state on rising edge
            if button_rising_edge:
                self.right_gripper_pause_state = not self.right_gripper_pause_state
            
            # Use old position if paused, otherwise use new position
            if self.right_gripper_pause_state:
                self.dora_data["Axis_Trigger_R"] = self.old_gripper_pos_R
                
            else:
                self.dora_data["Axis_Trigger_R"] = float(split_data[4])
                self.old_gripper_pos_R = self.dora_data["Axis_Trigger_R"]
            
            self.old_rjs = rjs
            
            # self.dora_data["Action_R"] = np.array(Action_right.tolist() + [1 if self.dora_data["Axis_Trigger_R"] > 0.5 else 0])
            self.dora_data["Action_R"] = np.array(Action_right.tolist() + [self.dora_data["Axis_Trigger_R"]])
            self.dora_data["Button_A"] = split_data[1].strip() == "1" 
            self.dora_data["Button_B"] = split_data[2].strip() == "1"
            
            
            self.dora_data["teleop_follow_right"] = self.dora_data["Axis_Gripper_R"] >= 0.5
            self.dora_data["teleop_record"] = self.prase_toggle_button(self.dora_data["Button_A"], "A")         
            
        elif part == "left":
            Action_left = self.smooth(self.parse_array(split_data[0]), "left")
                
            self.dora_data["Axis_Gripper_L"] = float(split_data[5])
            self.dora_data["Button_LJS"] = split_data[3].strip() == "1"
            self.dora_data["Axis_LJS"] = self.parse_array(split_data[6])
            #logger.info(f"Axis_LJS: {self.dora_data['Axis_LJS']}")
            ljs = np.linalg.norm(self.dora_data["Axis_LJS"]) > 0.5
            # Detect rising edge (False to True transition)
            button_rising_edge = (ljs != self.old_ljs) and (ljs)
            
            
            # Toggle pause state on rising edge
            if button_rising_edge:
                self.left_gripper_pause_state = not self.left_gripper_pause_state
            
            # Use old position if paused, otherwise use new position
            if self.left_gripper_pause_state:
                self.dora_data["Axis_Trigger_L"] = self.old_gripper_pos_L
                
            else:
                self.dora_data["Axis_Trigger_L"] = float(split_data[4])
                self.old_gripper_pos_L = self.dora_data["Axis_Trigger_L"]
            
            self.old_ljs = ljs
            
            # self.dora_data["Action_L"] = np.array(Action_left.tolist() + [1 if self.dora_data["Axis_Trigger_L"] > 0.5 else 0])
            self.dora_data["Action_L"] = np.array(Action_left.tolist() + [self.dora_data["Axis_Trigger_L"]])
            self.dora_data["Button_X"] = split_data[1].strip() == "1" 
            self.dora_data["Button_Y"] = split_data[2].strip() == "1"
            
            
            self.dora_data["teleop_follow_left"] = self.dora_data["Axis_Gripper_L"] >= 0.5
            
        elif part == "head":
            Action_head = self.smooth(self.parse_array(split_data[0]), "head")
            self.dora_data["Action_Head"] = np.array(Action_head.tolist() + [0])
            self.dora_data["isActive_Head"] = split_data[1].strip() == "1"
        else:
            raise ValueError(f"Invalid part: {part}")
        
    def smooth(self, raw_data, part: str):
        if self.smoother_config["use_smoother"]:
            raw_trn = raw_data[:3]
            raw_rot = Rotation.from_quat(raw_data[3:]).as_euler("xyz").tolist()
            smoothed_trn = [self.smoother[part][i].filter(raw_trn[i]) for i in range(3)]
            smoothed_rot_euler = [self.smoother[part][i + 3].filter(raw_rot[i]) for i in range(3)]
            smoothed_rot = Rotation.from_euler("xyz", smoothed_rot_euler).as_quat().tolist()
            return np.array(smoothed_trn + smoothed_rot)
        else:
            return raw_data
        
    def prase_toggle_button(self, button: bool, button_name: str):  
        if button and (button is not self.button_prev_state[button_name]):
            self.button_toggle_state[button_name] = not self.button_toggle_state[button_name]
        self.button_prev_state[button_name] = button
        return self.button_toggle_state[button_name]

    def parse_Matrix(self, matrix: str):
        np_matrix = np.array(list(map(float, matrix.strip().split(",")))).reshape(4, 4)
        tf = Transform.from_matrix(np_matrix)
        return tf
    
    def parse_array(self, array: str):
        np_array = np.array(list(map(float, array.strip().split(","))))
        return np_array