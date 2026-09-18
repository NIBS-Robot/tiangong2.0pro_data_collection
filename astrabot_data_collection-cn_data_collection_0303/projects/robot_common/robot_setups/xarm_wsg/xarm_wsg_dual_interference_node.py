"""
Author: Jihai Zhao 
Date: 2025-05-28
LastEditors: Jihai Zhao
LastEditTime: 2025-05-28
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm_wsg/xarm_wsg_dual_interference_node.py
Description: Dora-based xarm-wsg dual robot interference control.
"""
import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm_wsg.control.xarm_wsg_robot_control import XarmWsgRobotControl


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    enable_wsg = bool(int(os.getenv("ENABLE_WSG", 1)))
    wsg_ip = str(os.getenv("WSG_IP"))
    wsg_port = int(os.getenv("WSG_PORT", 1000))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[xarm_wsg_dual_interference] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_dual_interference] Xarm IP: ", xarm_ip)
    print("[xarm_wsg_dual_interference] Enable WSG: ", enable_wsg)
    if enable_wsg:
        print("[xarm_wsg_dual_interference] WSG IP: ", wsg_ip)
        print("[xarm_wsg_dual_interference] WSG Port: ", wsg_port)

    robot = XarmWsgRobotControl(
        xarm_ip=xarm_ip,
        enable_wsg=enable_wsg,
        wsg_ip=wsg_ip,
        wsg_port=wsg_port,
        is_radian=True,  # Everything is in radian.
    )

    robot.activation()
    time.sleep(1.0)
    robot.reset()
    time.sleep(2.0)
    print("[xarm_wsg_dual_interference] Spinning...")
    # ================Initialize dora.===============
    node = dora.Node()
    for event in node:
        # event: Getting event from teleop node.
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            if dora_id == "interfer_trigger":
                if dora_data[0].as_py():
                    teleop_mode = not teleop_mode
                    if not teleop_mode:
                        print("!!Replanning both arms.")
                        node.send_output("replan_policy_trigger", pa.array([True]))
                    else:
                        robot.set_new_origin()
                    print("[xarm_wsg_dual_interference] Teleop mode: ", teleop_mode)
            elif dora_id == "action_policy":
                if teleop_mode:
                    continue
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    node.send_output("action", pa.array(action))
                    robot.step(action)
            elif dora_id == "action_teleop":
                if not teleop_mode:
                    node.send_output("recording", pa.array([False]))
                    continue
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    action = robot.teleop_convert(action)  # In teleop mode, the action is converted to the action for the robot.
                    node.send_output("action", pa.array(action))
                    node.send_output("recording", pa.array([True]))
                    robot.step(action)
                else:
                    node.send_output("recording", pa.array([False]))
                    robot.set_new_origin()
            elif dora_id == "state_tick":
                # This is an optional way to update the state at a fixed frequency.
                states = robot.get_state()
                for key, value in states.items():
                    node.send_output(key, pa.array(value))
            elif dora_id == "reset":
                print("Resetting robot.")
                pressed = dora_data[0].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    robot.reset()
            elif dora_id == "stop":
                break
    robot.reset()
    time.sleep(3.0)
    robot.close()


if __name__ == "__main__":
    main() 