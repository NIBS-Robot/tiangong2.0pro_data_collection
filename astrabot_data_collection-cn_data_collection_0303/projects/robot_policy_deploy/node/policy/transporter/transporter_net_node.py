"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-17 13:51:25
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-19 15:15:00
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/policy/transporter_net_node.py
Description:
"""

import os
import dora
import pyarrow as pa
import numpy as np
from policy_learning.transporter_net.non_equi_transporter import (
    TransporterAgent as non_equi_agent,
)


def main():
    # ================Initialize Policy.===============
    ckpt_path = str(os.getenv("CKPT_PATH"))
    n_iters = int(os.getenv("N_ITERS"))
    # ================Initialize dora.===============
    node = dora.Node()
    # load the model
    agent = non_equi_agent(name="", task="", root_dir=ckpt_path)
    agent.load(n_iters)
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["id"] == "combined_map":
            combined_map = event["value"].to_numpy(zero_copy_only=False)
            print(f"[Policy Node] combined_map shape: {combined_map.shape}")
            combined_map = combined_map.reshape(event["metadata"]["shape"])
            cmap = combined_map[..., :3]
            hmap = combined_map[..., 3:]
            if hmap.ndim == 3 and hmap.shape[2] == 1:
                hmap = hmap[..., 0]  # 从 (H, W, 1) 变为 (H, W)
            if cmap is None or hmap is None:
                continue
            print(f"[Policy Node] cmap: {np.min(cmap)} max: {np.max(cmap)}")
            print(f"[Policy Node] hmap: {np.min(hmap)} max: {np.max(hmap)}")
            print(f"[Policy Node] cmap type: {type(cmap)}")
            print(f"[Policy Node] hmap type: {type(hmap)}")
            action_pred = agent.act(cmap, hmap)
            print(f"[Policy Node] action_pred: {action_pred}")
            pose0_pos, pose0_rot = action_pred["pose0"]
            pose0_pos = pose0_pos * 1000  # Convert to millimeters
            # Add gripper offset to end-effector
            pose0_pos[2] += 85

            # Get pose1 position and orientation
            pose1_pos, pose1_rot = action_pred["pose1"]
            pose1_pos = pose1_pos * 1000  # Convert to millimeters
            # Add gripper offset to end-effector and add 100mm to height
            pose1_pos[2] += 210
            print(f"[Policy Node] Action predicted: {action_pred}")

        elif event["id"] == "ee_pose":
            ee_pose = event["value"].to_numpy(zero_copy_only=False)

        elif event["id"] == "pick":
            initial_pose = np.append(ee_pose, 0.0)
            prepare_pick_pose = np.array([400.0, 0.0, 400.0, 3.1415926, 0.0, 0.0, 0.0])
            # Get pose0 position and orientation
            action_pick = np.append(np.concatenate([pose0_pos, pose0_rot]), 1.0)

            action_pred = np.array([initial_pose, prepare_pick_pose, action_pick])
            event["metadata"]["is_valid"] = True
            event["metadata"]["action_step"] = 3
            print(f"[Policy Node] pick action need to send: {action_pred}")

            node.send_output(
                "action",
                pa.array(action_pred.ravel()),
                metadata=event["metadata"],
            )

        elif event["id"] == "place":
            initial_pose = np.append(ee_pose, 0.0)
            action_prepare_place = np.append(
                np.concatenate([pose1_pos[0:2], [400], pose1_rot]), 1.0
            )
            action_place = np.append(np.concatenate([pose1_pos, pose1_rot]), 0.0)

            action_pred = np.array([initial_pose, action_prepare_place, action_place])
            event["metadata"]["is_valid"] = True
            event["metadata"]["action_step"] = 3
            print(f"[Policy Node] place action need to send: {action_pred}")

            node.send_output(
                "action",
                pa.array(action_pred.ravel()),
                metadata=event["metadata"],
            )

        elif event["id"] == "stop":
            break
    # print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
