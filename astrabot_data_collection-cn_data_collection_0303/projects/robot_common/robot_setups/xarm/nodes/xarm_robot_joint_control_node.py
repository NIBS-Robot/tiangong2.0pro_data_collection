'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-28 12:34:32
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-24 11:26:49
FilePath: /rndcode/projects/common/robot_setups/xarm/nodes/xarm_robot_joint_control_node.py
Description: 

'''
import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_robot_joint_control import XarmRobotJointControl


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[xarm_joint_control] Teleop mode: ", teleop_mode)
    print("[xarm_joint_control] Xarm IP: ", xarm_ip)

    robot = XarmRobotJointControl(
        xarm_ip=xarm_ip,
        is_radian=True  # Everything is in radian.
    )

    robot.activation()
    # robot.reset()
    time.sleep(1.0)
    robot.reset()
    time.sleep(2.0)
    print("[xarm_joint_control] Spinning...")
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
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    #print("!!Action: ", action)
                    if teleop_mode:
                        action = robot.teleop_convert(action)
                        node.send_output("action", pa.array(action))
                        # print("!!Action: ", action)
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
                #print("!!States: ", states)
                # end_ts = time.time()
                # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)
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