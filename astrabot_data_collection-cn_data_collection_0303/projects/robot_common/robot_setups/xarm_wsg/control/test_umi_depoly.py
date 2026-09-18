"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 19:34:27
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-06 20:02:00
FilePath: /rndcode/projects/robot_common/robot_setups/xarm_wsg/control/test_robot.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
"""

from robot_common.robot_setups.xarm_wsg.control.xarm_wsg_robot_control import (
    XarmWsgRobotControl,
)

# from robot_data_collection.scripts.umi_data_utils import umi_action_to_robot_action
import pandas as pd
import numpy as np
import time
from robot_common.utils.transform_util import Transform
from robot_common.data_types import RotationRepr


def read_trajectory_from_parquet(file_path: str):
    """Read trajectory from action_right column in a parquet file.

    Args:
        file_path (str): Path to the parquet file

    Returns:
        list: List of action arrays from action_right column
    """
    given_df = pd.read_parquet(file_path)

    if "action_right" not in given_df.columns:
        raise ValueError(f"No action_right column found in {file_path}")

    # Extract action_right column
    actions = given_df["action_right"].tolist()

    # Convert to numpy arrays if they are lists
    actions = [
        np.array(action, dtype=float) if isinstance(action, list) else action
        for action in actions
    ]

    tf_robot = None
    actions = []
    for i, action in enumerate(actions):
        # get action in robot frame
        umi_action_translation = action[:3]
        umi_action_rotation = action[3:9]
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_action_translation, umi_action_rotation]),
            from_rep=RotationRepr.ROTATION_6D,
        )
        if i == 0:
            tf_robot = tf_umi
        else:
            tf_robot = tf_robot.inverse() * tf_umi
        actions.append(tf_robot)
    print(f"Loaded {len(actions)} actions from {file_path}")
    return actions


def execute_trajectory(robot: XarmWsgRobotControl, actions: list, delay: float = 2):
    """Execute a trajectory on the robot.

    Args:
        robot: XarmRobotControl instance
        actions: List of action arrays
        delay: Delay between actions in seconds
    """
    print(f"Executing trajectory with {len(actions)} actions...")

    for i, action in enumerate(actions):
        # get robot ee pose
        robot_ee_pose = robot.get_state()["ee_pose"]
        tf_robot = Transform.from_rep(
            tf=np.concatenate([robot_ee_pose, np.zeros(3)]),
            from_rep=RotationRepr.EULER,
            seq="ZYX",
            degrees=False,
            euler_in_rpy=True,
        )

        # convert the goal at umi frame to robot frame
        tf_robot = tf_robot * action
        robot_ee_pose = tf_robot.to_rep(
            to_rep=RotationRepr.EULER, seq="ZYX", degrees=False
        )

        try:
            # Execute the action
            # print(f"Executing action {i + 1}/{len(actions)}: {action}")
            robot.step(robot_ee_pose)
            print(f"Executed action {i + 1}/{len(actions)}")

            # Wait for the specified delay
            time.sleep(delay)

        except Exception as e:
            print(f"Error executing action {i + 1}: {e}")
            break


def test_trajectory_execution(robot_ip: str, parquet_file: str, delay: float = 0.1):
    """Test trajectory execution with given parameters.

    Args:
        robot_ip: Robot IP address
        parquet_file: Path to parquet file
        delay: Delay between actions
    """
    # Initialize robot
    robot = XarmWsgRobotControl(xarm_ip=robot_ip, is_radian=False)

    try:
        # Activate robot
        if not robot.activation():
            print("Failed to activate robot")
            return

        # Set new origin (current position as reference)
        robot.set_new_origin()
        print("Robot activated and origin set")

        # Read trajectory from parquet file
        actions = read_trajectory_from_parquet(parquet_file)

        # Execute trajectory
        execute_trajectory(robot, actions, delay=delay)

        print("Trajectory execution completed")

    except Exception as e:
        print(f"Error during execution: {e}")

    finally:
        # Close robot connection
        robot.close()


def main():
    """Main function to test trajectory execution."""
    # Robot configuration
    robot_ip = "192.168.10.239"  # Change this to your robot's IP
    parquet_file = "/home/qtus-szx/do-space/datasets/xarm_umi/UMI_100_2025-07-31/data/chunk-000/episode_000001.parquet"  # Change this to your parquet file

    # Initialize robot
    robot = XarmWsgRobotControl(xarm_ip=robot_ip, is_radian=False)

    # try:
    # Activate robot
    robot.activation()
    robot.reset()
    time.sleep(5)
    # Set new origin (current position as reference)
    robot.set_new_origin()
    print("Robot activated and origin set")

    # Read trajectory from parquet file
    actions = read_trajectory_from_parquet(parquet_file)
    print(f"Loaded {len(actions)} actions from {parquet_file}")
    time.sleep(5)
    # Execute trajectory
    print("Executing trajectory")
    execute_trajectory(robot, actions, delay=2)

    print("Trajectory execution completed")

    # except Exception as e:
    #     print(f"Error during execution: {e}")

    # finally:
    #     # Close robot connection
    robot.close()


if __name__ == "__main__":
    main()
