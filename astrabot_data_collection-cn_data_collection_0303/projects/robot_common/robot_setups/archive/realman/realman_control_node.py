'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-02-05
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-02-05 15:48:08
FilePath: /robot_learning/data_collection_dora/node/control/realman_control_node.py
Description: 
'''
import os
import time
import dora
import pyarrow as pa
# from robot_common.robot_setups.realman.realman_single_robot import RealmanSingleRobot
from robot_common.robot_setups.realman.realman_single_robot_beijing import RealmanSingleRobot

# from dora import DoraStatus
# from dora import tracing
import logging

def main():
    # ================Initialize robots==============
    arm_ip = str(os.getenv("ARM_IP"))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[Realman_control] Teleop mode: ", teleop_mode)
    print("[Realman_control] arm_ip: ", arm_ip)
    
    robot = RealmanSingleRobot(arm_ip=arm_ip)
    
    robot.activation()
    time.sleep(1.0)
    print("[Realman_control] Spinning...")
    
    # ================Initialize dora.===============
    # Initialize logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    robot_state = None
    node = dora.Node()
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            
            if dora_id == "action":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    action = dora_data.to_numpy()
                    try:
                        if teleop_mode:
                            action = robot.teleop_convert(action)
                            logger.info(f"Converted action: {action}")
                            node.send_output("action", pa.array(action))
                        robot.step(action, robot_state)
                    except ValueError as e:
                        logger.error(f"Invalid movement detected: {e}")
                        # Optionally reset robot or take other safety measures
                        logger.info("Skipping this action due to safety limits")
                        continue
                    except Exception as e:
                        logger.error(f"Unexpected error during robot step: {e}")
                        continue
                else:
                    if teleop_mode:
                        robot.set_new_origin()
            elif dora_id == "state_tick":
                states = robot.get_state()
                robot_state = states
                for key, value in states.items():
                    node.send_output(key, pa.array(value))
            elif dora_id == "stop":
                print("stop detected")
                # Reset robot before breaking
                try:
                    print("[Realman_control] Resetting robot before stopping.")
                    robot.reset()
                    time.sleep(3.0)
                except Exception as e:
                    print(f"Reset error: {e}")
                break

            elif dora_id == "reset":
                pressed = dora_data[0].as_py()
                if pressed:
                    print("[Realman_control] Resetting robot.")
                    robot.reset()

    print("Shutting down...")
    try:
        print("Closing robot connection...")
        robot.close()
    except Exception as e:
        print(f"Closing error: {e}")


if __name__ == "__main__":
    main()