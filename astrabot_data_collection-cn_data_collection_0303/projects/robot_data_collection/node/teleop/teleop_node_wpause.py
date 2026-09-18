'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-21 13:00:00
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-16 20:09:58
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/teleop_node_wpause.py
Description: 

'''
from dora import Node
from robot_data_collection.node.teleop.teleop_wpause import TeleopProcessor
import pyarrow as pa
import yaml
import os


node = Node()

teleop_config = yaml.safe_load(open(os.getenv("TELEOP_CONFIG"), 'r'))
teleop = TeleopProcessor(teleop_config)

# message
data_name_list = {
    # "teleop_follow_right", 
    # "teleop_follow_left", 
    # "teleop_record", 
    # "teleop_gohome", 

    "Action_R",
    "Action_L",
    # "Action_Head",

    "Button_A",
    "Button_B",
    "Button_X",
    "Button_Y",
    "Button_RJS",
    "Button_LJS",

    "Axis_Trigger_R",
    "Axis_Trigger_L",
    "Axis_Gripper_R",
    "Axis_Gripper_L",
    "Axis_RJS",
    "Axis_LJS",
}

prev_button_state = {
    "Button_A": None,
    "Button_B": None,
    "Button_X": None,
    "Button_Y": None,
    "Button_RJS": None,
    "Button_LJS": None,
}

print("[Teleop] Teleop node spinning.")
for event in node:
    if event["type"] == "INPUT":
        if event["id"] == "right_message":
            msg = event["value"][0].as_py()            
            teleop.process_message(msg, "right")
            
        elif event["id"] == "left_message":
            msg = event["value"][0].as_py()
            teleop.process_message(msg, "left")
        elif event["id"] == "head_message":
            msg = event["value"][0].as_py()
            teleop.process_message(msg, "head")
        elif event["id"] == "tick":
            data = teleop.dora_data
            for data_name in data_name_list:
                if data[data_name] is not None:
                    if data_name.startswith("Button"):
                        if data[data_name] is not prev_button_state[data_name]:   # only send when it is true
                            node.send_output(data_name, pa.array([data[data_name]]))
                            prev_button_state[data_name] = data[data_name]
                    elif data_name.startswith("Action_R"):
                        node.send_output(data_name, pa.array(data[data_name]), metadata={"is_valid": data["Axis_Gripper_R"] >= 0.5})
                    elif data_name.startswith("Action_L"):
                        node.send_output(data_name, pa.array(data[data_name]), metadata={"is_valid": data["Axis_Gripper_L"] >= 0.5})
                    # elif data_name.startswith("Action_Head"):
                    #     is_valid_head = data["Axis_Gripper_R"] >= 0.5 or data["Axis_Gripper_L"] >= 0.5
                    #     node.send_output(data_name, pa.array(data[data_name]), metadata={"is_valid": is_valid_head})
                    else:
                        # TODO(jinhong): Use zero-copy to handle this.
                        node.send_output(data_name, pa.array([data[data_name]]))
        if event["id"] == "stop":
            break
print("[Teleop] Exit teleop dora node.")
