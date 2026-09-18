'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-20 12:08:54
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-10 11:56:00
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm/xarm_dual_control_node_new_origin.py
Description: Dora-based xarm-gripper Teleoperation control.
'''
import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_dual_new_origin_align import XarmDualRobot


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    is_gripper_enabled = bool(int(os.getenv("IS_GRIPPER_ENABLED", 1)))
    print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_control] Xarm IP: ", xarm_ip)
    print("[xarm_wsg_control] Gripper enabled: ", is_gripper_enabled)
    robot = XarmDualRobot(
        xarm_ip=xarm_ip,
        is_radian=True,  # Everything is in radian.
        is_gripper_enabled=is_gripper_enabled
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
            if dora_id == "action":
                # End effector position control.
                # if not teleop_mode:
                # TODO(jinhong): Add a flag to indicate if the joystick grip is released.
                #print("action received")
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
                        action = robot.teleop_convert(action)
                        node.send_output("action", pa.array(action))
                        #print("!!Action: ", action)
                    robot.step(action)
                else:
                    if teleop_mode:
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
                pressed = dora_data[0].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    robot.reset()
            elif dora_id == "stop":
                break
            elif dora_id == "calibrate":
                pressed = dora_data[
                    0
                ].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    robot.align_to_handset()
            elif dora_id == "calibrate_pose":
                action = dora_data.to_numpy()
                robot.set_align_target(action)
    robot.reset()
    time.sleep(3.0)
    robot.close()


if __name__ == "__main__":
    main()