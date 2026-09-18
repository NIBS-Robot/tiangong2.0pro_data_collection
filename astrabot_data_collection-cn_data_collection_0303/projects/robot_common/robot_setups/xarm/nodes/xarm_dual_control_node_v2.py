'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-07 11:18:16
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 11:28:47
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/nodes/xarm_dual_control_node_v2.py
Description: Dora-based xarm-gripper Teleoperation control.
- Use a separate thread to send robot state at a fixed frequency, without the need to use a tick.
'''
import os
import time
import dora
import threading
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import XarmGripperRobotControl


def send_robot_state(
    robot: XarmGripperRobotControl,
    node: dora.Node,
    update_interval: float = 0.01,
    stop_event: threading.Event = None,
):
    while True:
        # Check if we should stop
        if stop_event and stop_event.is_set():
            print("[xarm_wsg_control] State update thread stopping...")
            break
        states = robot.get_state()
        for key, value in states.items():
            node.send_output(key, pa.array(value))
        time.sleep(update_interval)


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    state_update_frequency = float(os.getenv("STATE_FPS", 50))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    is_gripper_enabled = bool(int(os.getenv("IS_GRIPPER_ENABLED", 1)))
    print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_control] Xarm IP: ", xarm_ip)
    print("[xarm_wsg_control] Gripper enabled: ", is_gripper_enabled)
    robot = XarmGripperRobotControl(
        xarm_ip=xarm_ip,
        is_radian=True,  # Everything is in radian.
        is_gripper_enabled=is_gripper_enabled,
    )

    robot.activation()
    # robot.reset()
    time.sleep(1.0)
    robot.reset()  # TODO: How can we make sure the robot is reset to desired position?
    time.sleep(2.0)
    print("[xarm_wsg_control] Spinning...")

    # ================Initialize dora.===============
    node = dora.Node()

    # Create a stop event for graceful thread termination
    stop_event = threading.Event()
    # Open up a state update thread, updating the state at a fixed frequency.
    state_update_thread = threading.Thread(
        target=send_robot_state,
        args=(robot, node, 1.0 / state_update_frequency, stop_event),
    )
    state_update_thread.start()
    

    for event in node:
        # event: Getting event from teleop node.
        if not event["type"] == "INPUT":
            continue
        dora_id = event["id"]
        dora_data = event["value"]
        if dora_id == "action":
            # End effector pose control.
            metadata = event["metadata"]
            # TODO(siyuan): Can we use a metadata dataclass for this?
            is_action_valid = metadata["is_valid"]
            if is_action_valid:
                # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.
                action = dora_data.to_numpy()  # In case of modifying original data.
                # print("!!Action: ", action)
                if teleop_mode:
                    # Quest action needs conversion.
                    action = robot.teleop_convert(action)
                    # Send action as feature to dataset.
                    node.send_output("action", pa.array(action))
                    # print("!!Action: ", action)
                robot.step(action)
            else:
                if teleop_mode:
                    robot.set_new_origin()
        elif dora_id == "reset":
            print("Resetting robot.")
            # If True: On pressed / False: On released.
            pressed = dora_data[0].as_py()
            if pressed:
                robot.reset()
        elif dora_id == "stop":
            break
        else:
            print(f"[xarm_wsg_control] Unknown dora_id: {dora_id}")
    
    # Gracefully stop the state update thread
    print("[xarm_wsg_control] Stopping state update thread...")
    stop_event.set()
    
    # Wait for thread to finish with timeout
    state_update_thread.join(timeout=3.0)

    # If thread is still alive after timeout, force termination (not ideal but prevents hanging)
    if state_update_thread.is_alive():
        print("[xarm_wsg_control] Warning: State update thread did not stop gracefully")
        # Note: Python threads cannot be forcefully killed, so we just log and continue
    else:
        print("[xarm_wsg_control] State update thread stopped successfully")

    robot.reset()
    time.sleep(3.0)
    robot.close()
    print("[xarm_dual_control] Node stopped.")


if __name__ == "__main__":
    main()
