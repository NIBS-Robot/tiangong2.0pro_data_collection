"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-02-05
LastEditors: connor.jiang
LastEditTime: 2025-03-18 20:11:31
FilePath: /robot_learning/data_collection_dora/node/control/realman_control_node.py
Description:
"""

import os
import dora
import pyarrow as pa
import time
import threading
from astrabot_ros2_bridge import BridgeNode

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
    reset_count = 0
    renew_ee_pose_flag = False
    renew_ee_pose_count = 0

    reset_count_flag = 0
    print_count = 0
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

            elif dora_id == "state_tick":
                states = qg_bot.get_state()
                if states is None:
                    print_count += 1
                    if print_count > 100:
                        print("[ROS2 Bridge] get_state() return None, please check the robot connection.")
                        print_count = 0
                    continue
                robot_state = states
                # print(f"states: {states}")
                for key, value in states.items():
                    # # Test actual FPS vs theoretical FPS - print average every 10 seconds
                    # if key == "ee_pose_r":
                    #     current_time = time.time()
                    #     if 'fps_stats_obs' not in locals():
                    #         fps_stats_obs = {
                    #             'last_time': current_time,
                    #             'frame_times': [],
                    #             'last_print_time': current_time
                    #         }
                        
                    #     # Calculate frame interval
                    #     frame_interval = current_time - fps_stats_obs['last_time']
                    #     if frame_interval > 0:
                    #         fps_stats_obs['frame_times'].append(frame_interval)
                        
                    #     # Print average FPS every 10 seconds
                    #     if current_time - fps_stats_obs['last_print_time'] >= 10.0:
                    #         if fps_stats_obs['frame_times']:
                    #             avg_interval = sum(fps_stats_obs['frame_times']) / len(fps_stats_obs['frame_times'])
                    #             avg_fps = 1.0 / avg_interval if avg_interval > 0 else 0
                    #             # print(f"[ROS2 Bridge] State Tick - Theoretical FPS: 100Hz, Average Actual FPS (last 10s): {avg_fps:.2f}")
                    #             # print(f"[ROS2 Bridge] Frame intervals (ms): {[f'{interval*1000:.2f}' for interval in fps_stats_obs['frame_times'][:100]]}")  # Show first 10 intervals
                    #             intervals_ms = [interval*1000 for interval in fps_stats_obs['frame_times']]
                    #             import statistics
                    #             print(f"observation:Average Actual FPS (last 10s): {avg_fps:.2f} Frame intervals (ms): min={min(intervals_ms):.2f}, max={max(intervals_ms):.2f}, variance={statistics.variance(intervals_ms):.2f}")
                    #             fps_stats_obs['frame_times'] = []  # Reset for next 10 seconds
                    #         fps_stats_obs['last_print_time'] = current_time
                        
                    #     fps_stats_obs['last_time'] = current_time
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

            elif dora_id == "pub_tick":
                if set_l_flag or set_r_flag:
                    qg_bot.step()

            elif dora_id == "stop":
                print("stop detected")
                # Reset robot before breaking
                try:
                    print("[Realman_control] Resetting robot before stopping.")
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

    print("Shutting down...")
    try:
        print("Closing robot connection...")
        qg_bot.close()
    except Exception as e:
        print(f"Closing error: {e}")


if __name__ == "__main__":
    main()
