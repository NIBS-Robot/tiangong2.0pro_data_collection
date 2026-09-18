"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-04 14:37:38
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-04 15:50:23
FilePath: /rndcode/projects/robot_data_collection/node/umi/motion_generator_node.py
Description:

"""

from dora import Node
from pathlib import Path
from robot_data_collection.umi.common.lakefs_utils import (
    DatasetManager,
    DatasetManagerCfg,
)
from robot_common.utils.transform_util import Transform
from robot_common.data_types import RotationRepr
import pandas as pd
import numpy as np
import pyarrow as pa

dataset_manager = DatasetManager(
    cfg=DatasetManagerCfg(
        dataset_root="lakefs://cn-dataset/dataset_xarm_dual_coffee_serve_20251104/",
        lakefs_cache_path=str(Path.home() / ".cache" / "lakefs" / "datasets"),
    )
)
rel_data_dir = "xarm_dual/xarm_dual:coffee_serve/dataset_2025-11-04_14-33-04/"
full_data_dir = dataset_manager.get_dataset(rel_data_dir)

parquet_file = sorted(list(full_data_dir.rglob("*.parquet")))[1]
df = pd.read_parquet(parquet_file, columns=["action_right"])
robot_action_abs = np.stack(df["action_right"].values)
gripper = robot_action_abs[:, -1:]  # Save the last element (gripper)
robot_action_abs = robot_action_abs[:, :9]
robot_action_abs_tf = Transform.from_rep(
    robot_action_abs, from_rep=RotationRepr.ROTATION_6D
)
robot_actions = robot_action_abs_tf.to_rep(
    to_rep=RotationRepr.EULER, seq="ZYX", degrees=True, euler_in_rpy=True
)
print(robot_actions.shape)
robot_actions = np.concatenate([robot_actions, gripper], axis=1)  # Append gripper back


def main():
    node = Node()
    action_index = 0
    total_actions = len(robot_actions)
    started = False

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "start":
                started = True
                print(f"Started! Ready to send {total_actions} actions")

            if event["id"] == "tick" and started:
                if action_index < total_actions:
                    current_action = robot_actions[action_index]
                    node.send_output("robot_action", pa.array(current_action), metadata={"is_valid": True})
                    print(f"Sent action: {current_action}")
                    print(f"Sent action {action_index + 1}/{total_actions}")
                    action_index += 1
                else:
                    print(f"All {total_actions} actions have been sent")

            if event["id"] == "stop":
                print("Stop")
                started = False
                action_index = 0


if __name__ == "__main__":
    main()
