"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-02-05
LastEditors: Siyuan.Huang
LastEditTime: 2025-03-18 20:04:59
FilePath: /robot_learning/data_collection_dora/node/control/realman_control_node.py
Description:
"""

import os
import time
import numpy as np
import dora
import pyarrow as pa
# import logging
# from numpy import array
import sys
import threading
# import copy
from astrabot_ros2_bridge_chassis import BridgeNode
# import numpy as np
# from robot_learning.common.transform_util import Transform, Rotation

sys.stdout.reconfigure(line_buffering=True)  # Python 3.7+

# qg_lerobot related content
class ThreadSafeBridgeNode(BridgeNode):
    def __init__(self, node_name):
        super().__init__(node_name)


def thread_task(qg_bot):
    print("Thread starting")
    qg_bot.node_spin()
    print("Thread finishing")


def main():
    # Set up logging

    # ================Initialize robots==============
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[Realman_control] Teleop mode: ", teleop_mode)

    # qg_lerobot related content
    qg_bot = ThreadSafeBridgeNode("astrabot_bridge_node")

    thread1 = threading.Thread(target=thread_task, args=(qg_bot,))
    thread1.start()
    time.sleep(2)

    qg_bot.activation()
    print("[Realman_control] Spinning...")

    set_l_flag = False
    set_r_flag = False
    set_head_flag = False
    reset_count = 0
    renew_ee_pose_flag = False
    renew_ee_pose_count = 0

    reset_count_flag = 0
    test_count = 0
    time_tick_count = 0
    control_trunk = False
    # ================Initialize dora.===============
    robot_state = None
    node = dora.Node()
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            if dora_id == "action_l":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                action = dora_data.to_numpy()

                # robot move gripper
                qg_bot.step_l(action, robot_state)
                if is_action_valid:
                    if teleop_mode:
                        # convert quest action(pose+quat+gripper = 3+4+1) to robot action (pos+euler+gripper = 3+3+1）
                        action = qg_bot.teleop_convert_l(action)
                        node.send_output("action_l", pa.array(action))
                        reset_count = 0
                    set_l_flag = True
                else:
                    if teleop_mode:
                        qg_bot.set_new_origin_l()
                    set_l_flag = False

            elif dora_id == "action_r":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                action = dora_data.to_numpy()

                # robot move gripper
                qg_bot.step_r(action, robot_state)
                if is_action_valid:
                    if teleop_mode:
                        # convert quest action(pos+quat+gripper = 3+4+1) to robot action（pos+euler+gripper = 3+3+1）
                        action = qg_bot.teleop_convert_r(action)
                        node.send_output("action_r", pa.array(action))
                        reset_count = 0
                    set_r_flag = True
                else:
                    if teleop_mode:
                        qg_bot.set_new_origin_r()
                    set_r_flag = False

            elif dora_id == "action_head":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                action = dora_data.to_numpy()
                # test_count += 1
                # if test_count > 3000:
                #     test_count = 0
                #     print(f"action_head: {action}")

                if is_action_valid:
 
                    if teleop_mode:
                        # 如果action为[0. 0. 0. 0. 0. 0. 1. 0.]，则is_action_valid为false
                        if (action == np.array([0., 0., 0., 0., 0., 0., 1., 0.])).all():
                            print("-----action_head: ", action)
                        else:
                            # convert quest action(pos+quat+gripper = 3+4+1) to robot action（pos+euler+gripper = 3+3+1）
                            action = qg_bot.teleop_convert_head(action)
                            node.send_output("action_head", pa.array(action))
                            set_head_flag = True
                else:
                    if teleop_mode:
                        # print("......................................")
                        qg_bot.set_new_origin_head()
                    set_head_flag = False

            elif dora_id == "state_tick":
                states = qg_bot.get_state()
                if states is None:
                    continue
                robot_state = states
                # print(f"states: {states}")
                for key, value in states.items():
                    node.send_output(key, pa.array(value))

            elif dora_id == "time_tick":
                if renew_ee_pose_flag:
                    renew_ee_pose_count += 1
                    if renew_ee_pose_count > 10:
                        renew_ee_pose_flag = False
                        renew_ee_pose_count = 0
                        qg_bot.renew_ee_pose()

                if reset_count_flag:
                    reset_count += 1
                else:
                    reset_count = 0
                # time_tick_count += 1
                # if time_tick_count > 3000:
                #     time_tick_count = 0
                #     print("time_tick.............. ")

            elif dora_id == "pub_tick":
                if set_l_flag or set_r_flag or set_head_flag:
                    if control_trunk:
                        qg_bot.step_upbody()
                    else:
                        qg_bot.step()


            elif dora_id == "stop":
                print("stop detected")
                # Reset robot before breaking
                try:
                    print("[Realman_control] Resetting robot before stopping.")
                    # qg_bot.reset()
                    # time.sleep(3.0)
                except Exception as e:
                    print(f"Reset error: {e}")
                break

            elif dora_id == "reset":
                pressed = dora_data[0].as_py()
                if pressed:
                    reset_count_flag = True
                    reset_count = 0

                else:
                    if reset_count > 10:
                        print("[Realman_control] Resetting robot.")
                        qg_bot.reset()  # robot go home pose
                        renew_ee_pose_flag = True
                    reset_count_flag = False
                    reset_count = 0

            elif dora_id == "control_switch":
                pressed = dora_data[0].as_py()
                if pressed:
                    control_trunk = not control_trunk  # toggle control_trunk state
                    print(f"control_trunk:{control_trunk}")


    print("Shutting down...")
    try:
        print("Closing robot connection...")
        qg_bot.close()
    except Exception as e:
        print(f"Closing error: {e}")


if __name__ == "__main__":
    main()
