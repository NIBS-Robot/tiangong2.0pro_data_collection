"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-20 13:57:40
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-10-20 16:07:02
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/nodes/xarm_dual_control_human_inter_node.py
Description: 1. v2 control node explicitly separate the teleop and policy control.

"""

import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import (
    XarmGripperRobotControl,
)


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    teleop_mode = False

    is_gripper_enabled = bool(int(os.getenv("IS_GRIPPER_ENABLED", 1)))
    print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_control] Xarm IP: ", xarm_ip)
    print("[xarm_wsg_control] Gripper enabled: ", is_gripper_enabled)
    is_g2_gripper = bool(int(os.getenv("IS_G2_GRIPPER", 0)))
    print("[xarm_wsg_control] G2 Gripper: ", is_g2_gripper)

    robot = XarmGripperRobotControl(
        xarm_ip=xarm_ip,
        is_g2_gripper=is_g2_gripper,
        is_radian=True,  # Everything is in radian.
        is_gripper_enabled=is_gripper_enabled,
    )

    robot.activation()
    # robot.reset()
    time.sleep(1.0)
    robot.reset()
    time.sleep(2.0)
    print("[xarm_wsg_control] Spinning...")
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
                    print("[xarm_dual_interference] Teleop mode: ", teleop_mode)
                    node.send_output("teleop_mode", pa.array([teleop_mode]))
            if dora_id == "action_policy":
                if teleop_mode:
                    continue
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    # TODO(siyuan): unify this.
                    # In deployment this means this is the action to be executed;
                    # In teleop mode this means the trigger is pressed and action is sent.
                    # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.

                    action = dora_data.to_numpy()  # In case of modifying original data.
                    # print("!!Action: ", action)

                    node.send_output("action", pa.array(action))
                    # node.send_output("recording",pa.array([True]))
                    robot.step(action)
            if dora_id == "action_teleop":
                if not teleop_mode:
                    node.send_output("recording", pa.array([False]))
                    continue
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    # print("!!Action: ", action)

                    action = robot.teleop_convert(
                        action
                    )  # In teleop mode, the action is converted to the action for the robot.
                    node.send_output("action", pa.array(action))
                    node.send_output("recording", pa.array([True]))
                    # print("!!Action: ", action)
                    robot.step(action)
                else:
                    node.send_output("recording", pa.array([False]))
                    robot.set_new_origin()
            elif dora_id == "state_tick":
                # This is an optional way to update the state at a fixed frequency.
                # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
                # TODO(siyuan): We need to think about if put it here or after action execution.
                # start_ts = time.time()
                states = robot.get_state()
                for key, value in states.items():
                    node.send_output(key, pa.array(value))
                # end_ts = time.time()
                # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)
            elif dora_id == "reset":
                print("Resetting robot.")
                pressed = dora_data[
                    0
                ].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    robot.reset()
            elif dora_id == "stop":
                break
    robot.reset()
    time.sleep(3.0)
    robot.close()


if __name__ == "__main__":
    main()
