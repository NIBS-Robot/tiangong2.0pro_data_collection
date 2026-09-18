"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-20 12:08:54
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 11:53:54
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/nodes/xarm_dual_control_node.py
Description: Dora-based xarm-gripper Teleoperation control.
"""

import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import (
    XarmGripperRobotControl,
)
from robot_runtime.dora import (
    DoraNodeChild,
    PythonSource,
    NodeInput,
    NodeOutput,
    TimerOutput,
)
from pydantic import Field


class XArmDualControlNodeConfig(DoraNodeChild):
    """Configuration for the XArm dual control node."""

    def _source(self):
        return PythonSource(
            module="robot_common.robot_setups.xarm.nodes.xarm_dual_control_node"
        )

    def _inputs(self):
        return [
            NodeInput(name="action", description="Desired Action"),
            NodeInput(
                name="state_tick", description="control rate", data_type="timer"
            ).with_source(TimerOutput(interval="millis/20")),
            NodeInput(name="reset", description="reset signal"),
            NodeInput(name="stop", description="stop signal"),
        ]

    def _outputs(self):
        self.joint_angle = NodeOutput(name="joint_angle")
        self.ee_pose = NodeOutput(name="ee_pose")
        self.gripper_position = NodeOutput(name="gripper_position")
        self.action = NodeOutput(name="action")
        return [
            self.joint_angle,
            self.ee_pose,
            self.gripper_position,
            self.action,
        ]

    xarm_ip: str = Field(description="The IP address of the XArm")
    teleop_mode: bool = Field(description="Whether in teleop mode", default=True)
    is_gripper_enabled: bool = Field(description="Whether to use gripper", default=True)
    is_g2_gripper: bool = Field(description="Whether to use G2 Gripper", default=False)


def main():
    # ================Initialize robot.==============
    # node = RuntimeNode(XArmDualControlNodeConfig)
    # try:
    #     xarm_ip = node.config.xarm_ip
    #     teleop_mode = node.config.teleop_mode
    #     is_gripper_enabled = node.config.is_gripper_enabled
    # except Exception:
    node = dora.Node()
    xarm_ip = str(os.getenv("XARM_IP"))
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    is_gripper_enabled = bool(
        int(os.getenv("IS_GRIPPER_ENABLED", 1))
    )  # TODO: remove this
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
    for event in node:
        # event: Getting event from teleop node.
        if event["type"] == "INPUT":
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
                        action = robot.teleop_convert(action)
                        node.send_output(
                            "action", pa.array(action)
                        )  # As feature to dataset.
                        # print("!!Action: ", action)
                    robot.step(action)
                else:
                    if teleop_mode:
                        robot.set_new_origin()
            elif dora_id == "state_tick":
                # This is an optional way to update the state at a fixed frequency.
                # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
                # TODO(siyuan): Maybe use a new thread for this? We shuold avoid blocking the main thread.
                # start_ts = time.time()
                states = robot.get_state()
                # print(f"[xarm_wsg_control] States: {states}")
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
