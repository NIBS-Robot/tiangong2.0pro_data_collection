"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 19:34:27
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-07 16:43:52
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_action_publisher_node.py
Description:
"""

# from robot_data_collection.scripts.umi_data_utils import umi_action_to_robot_action
import pandas as pd
import numpy as np
from robot_common.utils.transform_util import Transform
from robot_common.data_types import RotationRepr
import dora
import os
import pyarrow as pa


def main():
    node = dora.Node()
    dataset_path = os.getenv("DATASET_PATH")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    # get the robot action from the dataset
    df = pd.read_parquet(dataset_path, columns=["action_right"])
    robot_action_abs = np.stack(df["action_right"].values)
    robot_action_abs = robot_action_abs[:, :9]
    robot_action_abs_tf = Transform.from_rep(
        robot_action_abs, from_rep=RotationRepr.ROTATION_6D
    )

    # preprocess the robot action from absolute to relative (assume this is the output of the model)
    first_state = robot_action_abs[0, :]
    first_state_tf = Transform.from_rep(first_state, from_rep=RotationRepr.ROTATION_6D)
    robot_action_rel_tf = robot_action_abs_tf.to_relative(first_state_tf)

    # execute the robot action
    # convert the robot from relative to absolute at robot
    dummy_state = np.array([0, 0, 0, 0, 0, 0, 1])
    dummy_state_tf = Transform.from_rep(dummy_state, from_rep=RotationRepr.QUAT)
    robot_action_abs_tf = dummy_state_tf * robot_action_rel_tf
    robot_action_abs = robot_action_abs_tf.to_rep(to_rep=RotationRepr.ROTATION_6D)

    print(robot_action_abs)
    print(robot_action_abs.shape)

    # publish the robot action
    for i, event in enumerate(node):
        if event["type"] == "INPUT":
            dora_id = event["id"]
            if dora_id == "tick":
                node.send_output("robot_action", pa.array(robot_action_abs[i, :]))
                i += 1


if __name__ == "__main__":
    main()
