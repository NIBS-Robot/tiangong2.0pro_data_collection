"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 12:08:54
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 16:18:18
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm_wsg/xarm_wsg_control_node.py
Description: Dora-based xarm-wsg Teleoperation control.
"""

import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm_wsg.control.xarm_wsg_robot_control import XarmWsgRobotControl
from robot_common.dora_nodes.node_struct.dora_node import DoraNode
from robot_common.constants import LIB_DIR

class XarmWsgControlNode(DoraNode):
    def __init__(self, robot: XarmWsgRobotControl):
        self.robot = robot
        self.node = dora.Node()
    
    def run(self):
        for event in self.node:
            # event: Getting event from teleop node.
            if event["type"] == "INPUT":
                dora_id = event["id"]
                dora_data = event["value"]
                if dora_id == "action":
                    # End effector position control.
                    # if not teleop_mode:
                    # TODO(jinhong): Add a flag to indicate if the joystick grip is released.
                    metadata = event["metadata"]
                    is_action_valid = metadata["is_valid"]
                    if is_action_valid:
                        # TODO(siyuan): unify this.
                        # In deployment this means this is the action to be executed;
                        # In teleop mode this means the trigger is pressed and action is sent.
                        # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.

                        action = dora_data.to_numpy()  # In case of modifying original data.
                        # print("!!Action: ", action)
                        if teleop_mode:
                            action = self.robot.teleop_convert(action)
                            self.node.send_output("action", pa.array(action))
                        self.robot.step(action)
                    else:
                        if teleop_mode:
                            self.robot.set_new_origin()
                    # else:
                    #     tf = np.array(dora_data[0].as_py()) # TODO(jinhong): use zero-copy for these array transfer.
                    #     # TODO(jinhong): use metadata to determine if the grip is triggered.
                    #     # is_action_valid = metadata["is_valid"]
                    #     # if not is_action_valid:
                    #     #     robot.set_new_origin()
                    #     if np.allclose(
                    #         tf[:7], np.array([0., 0., 0., 0., 0., 0., 1.]), atol = 1e-5
                    #     ): # stop
                    #         # When joystick grip is released, set the new origin.
                    #         robot.set_new_origin()
                    #     else:
                    #         action = robot.teleop_convert(tf)
                    #         # print("[xarm_wsg_control] Command: ", command)
                    #         robot.step(action)
                    #         # print("[xarm_wsg_control] Action: ", action)
                    #         node.send_output("action", pa.array(action))
                    # states = robot.get_state()
                    # for key, value in states.items():
                    #     node.send_output(key, pa.array(value))
                elif dora_id == "state_tick":
                    # This is an optional way to update the state at a fixed frequency.
                    # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
                    # TODO(siyuan): We need to think about if put it here or after action execution.
                    # start_ts = time.time()
                    states = self.robot.get_state()
                    for key, value in states.items():
                        self.node.send_output(key, pa.array(value))
                    # end_ts = time.time()
                    # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)
                elif dora_id == "reset":
                    print("Resetting robot.")
                    pressed = dora_data[
                        0
                    ].as_py()  # If True: On pressed / False: On released.
                    if pressed:
                        self.robot.reset()
                elif dora_id == "stop":
                    break
        self.robot.reset()
        time.sleep(3.0)
        self.robot.close()
    
    @classmethod
    def get_yaml(cls):
        return {
            "id": "control_left",
            "custom": {
                "source": f"{LIB_DIR}/robot/xarm_wsg/xarm_wsg_control_node.py",
                "inputs": {
                    "action": "teleop/Action_L",
                    "state_tick": "dora/timer/millis/20",  # Publish state at 50Hz.
                    "reset": "teleop/Button_Y",
                    "stop": "keyboard/esc"
                },
                "outputs": [
                    "joint_angle",
                    "ee_pose",
                    "gripper_position",
                    "action"
                ],
                "envs": {
                    "XARM_IP": "192.168.10.238",  
                    "TELEOP_MODE": 1,
                    "NODE_ID": "control_left",
                    "ENABLE_WSG": 1,
                    "WSG_IP": "192.168.10.242",
                    "WSG_PORT": 1000
                }
            }
        }


if __name__ == "__main__":
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    enable_wsg = bool(int(os.getenv("ENABLE_WSG")))
    wsg_ip = str(os.getenv("WSG_IP"))
    wsg_port = int(os.getenv("WSG_PORT"))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_control] Xarm IP: ", xarm_ip)
    print("[xarm_wsg_control] Enable WSG: ", enable_wsg)
    if enable_wsg:
        print("[xarm_wsg_control] WSG IP: ", wsg_ip)
        print("[xarm_wsg_control] WSG Port: ", wsg_port)

    robot = XarmWsgRobotControl(
        xarm_ip=xarm_ip,
        enable_wsg=enable_wsg,
        wsg_ip=wsg_ip,
        wsg_port=wsg_port,
        is_radian=True,  # Everything is in radian.
    )

    robot.activation()
    # robot.reset()
    time.sleep(1.0)
    robot.reset()
    time.sleep(2.0)
    print("[xarm_wsg_control] Spinning...")
    node = XarmWsgControlNode(robot)
    node.run()


# def main():
#     # ================Initialize robot.==============
#     xarm_ip = str(os.getenv("XARM_IP"))
#     enable_wsg = bool(int(os.getenv("ENABLE_WSG")))
#     wsg_ip = str(os.getenv("WSG_IP"))
#     wsg_port = int(os.getenv("WSG_PORT"))
#     teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
#     print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
#     print("[xarm_wsg_control] Xarm IP: ", xarm_ip)
#     print("[xarm_wsg_control] Enable WSG: ", enable_wsg)
#     if enable_wsg:
#         print("[xarm_wsg_control] WSG IP: ", wsg_ip)
#         print("[xarm_wsg_control] WSG Port: ", wsg_port)

#     robot = XarmWsgRobot(
#         xarm_ip=xarm_ip,
#         enable_wsg=enable_wsg,
#         wsg_ip=wsg_ip,
#         wsg_port=wsg_port,
#         is_radian=True,  # Everything is in radian.
#     )

#     robot.activation()
#     # robot.reset()
#     time.sleep(1.0)
#     robot.reset()
#     time.sleep(2.0)
#     print("[xarm_wsg_control] Spinning...")
#     # ================Initialize dora.===============
#     node = dora.Node()
#     for event in node:
#         # event: Getting event from teleop node.
#         if event["type"] == "INPUT":
#             dora_id = event["id"]
#             dora_data = event["value"]
#             if dora_id == "action":
#                 # End effector position control.
#                 # if not teleop_mode:
#                 # TODO(jinhong): Add a flag to indicate if the joystick grip is released.
#                 metadata = event["metadata"]
#                 is_action_valid = metadata["is_valid"]
#                 if is_action_valid:
#                     # TODO(siyuan): unify this.
#                     # In deployment this means this is the action to be executed;
#                     # In teleop mode this means the trigger is pressed and action is sent.
#                     # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.

#                     action = dora_data.to_numpy()  # In case of modifying original data.
#                     # print("!!Action: ", action)
#                     if teleop_mode:
#                         action = robot.teleop_convert(action)
#                         node.send_output("action", pa.array(action))
#                     robot.step(action)
#                 else:
#                     if teleop_mode:
#                         robot.set_new_origin()
#                 # else:
#                 #     tf = np.array(dora_data[0].as_py()) # TODO(jinhong): use zero-copy for these array transfer.
#                 #     # TODO(jinhong): use metadata to determine if the grip is triggered.
#                 #     # is_action_valid = metadata["is_valid"]
#                 #     # if not is_action_valid:
#                 #     #     robot.set_new_origin()
#                 #     if np.allclose(
#                 #         tf[:7], np.array([0., 0., 0., 0., 0., 0., 1.]), atol = 1e-5
#                 #     ): # stop
#                 #         # When joystick grip is released, set the new origin.
#                 #         robot.set_new_origin()
#                 #     else:
#                 #         action = robot.teleop_convert(tf)
#                 #         # print("[xarm_wsg_control] Command: ", command)
#                 #         robot.step(action)
#                 #         # print("[xarm_wsg_control] Action: ", action)
#                 #         node.send_output("action", pa.array(action))
#                 # states = robot.get_state()
#                 # for key, value in states.items():
#                 #     node.send_output(key, pa.array(value))
#             elif dora_id == "state_tick":
#                 # This is an optional way to update the state at a fixed frequency.
#                 # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
#                 # TODO(siyuan): We need to think about if put it here or after action execution.
#                 # start_ts = time.time()
#                 states = robot.get_state()
#                 for key, value in states.items():
#                     node.send_output(key, pa.array(value))
#                 # end_ts = time.time()
#                 # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)
#             elif dora_id == "reset":
#                 print("Resetting robot.")
#                 pressed = dora_data[
#                     0
#                 ].as_py()  # If True: On pressed / False: On released.
#                 if pressed:
#                     robot.reset()
#             elif dora_id == "stop":
#                 break
#     robot.reset()
#     time.sleep(3.0)
#     robot.close()


# if __name__ == "__main__":
#     main()
