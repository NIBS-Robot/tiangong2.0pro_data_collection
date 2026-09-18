'''
Author: Zhexin Shen
Date: 2025-04-09 05:01:57
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-09 13:36:37
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/policy/gr00t_policy_node.py
Description: Bridging Original GR00T policy with Dora.

'''
import os
import dora
import pyarrow as pa
import torch
import numpy as np
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy
#from gr00t.data.transform.obs_buffer import ObsBufferTransform


def main():
    # ================Initialize Policy.===============
    ckpt_path = str(os.getenv("CKPT_PATH"))
    embodiment_tag = str(os.getenv("EMBODIMENT_TAG"))
    data_config_map = str(os.getenv("DATA_CONFIG_MAP"))
    # dataset_config = str(os.getenv("DATASET_CONFIG"))
    data_config = DATA_CONFIG_MAP[data_config_map]
    policy = Gr00tPolicy(
        model_path=ckpt_path,
        modality_config=data_config.modality_config(),
        modality_transform=data_config.deployment_transform(),
        embodiment_tag=embodiment_tag,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    
    # ================Initialize dora.===============
    node = dora.Node()
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            # event: Getting event from teleop node.
            dora_id = event["id"]
            match dora_id:
                case "obs_dict":
                    # This is the way of getting the dictionary from pa, but cannot take advantage of zero copy.
                    # TODO: How to get rid of the zero copy only = False? will this affect performance?
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    obs_dict["observation_images_head"] = obs_dict["observation_images_head"].reshape(480, 640, 3)
                    obs_dict["observation_images_left_wrist"] = obs_dict["observation_images_left_wrist"].reshape(480, 640, 3)
                    obs_dict["observation_images_right_wrist"] = obs_dict["observation_images_right_wrist"].reshape(480, 640, 3)
                    for key in obs_dict.keys():
                        obs_dict[key] = obs_dict[key][None, ...]
                    # print(f"[Policy Node] This obs dict:")
                    obs_dict["annotation.human.action.task_description"] = ["Pour the breans from the cup to the target, and place the cup on the holder."]
                    action_pred = policy.get_action(obs_dict)
                    # for key in action_pred.keys():
                    #     print(f"[Policy Node] Action predicted: {key} {action_pred[key].shape}")
                    action_pred = np.concatenate(
                        [action_pred["action.left_arm_joint_pos"],
                         action_pred["action.left_gripper_close"][..., None],
                         action_pred["action.right_arm_joint_pos"],
                         action_pred["action.right_gripper_close"][..., None]],
                        axis=-1
                    )
                    #print(f"[Policy Node] Action predicted: {action_pred.shape}")
                    # print(f"[Policy Node] Action predicted: {action_pred}")
                    event["metadata"]["action_step"] = action_pred.shape[0]
                    # Save the action pred.
                    # np.save("action_pred.npy", action_pred)
                    node.send_output(
                        "action_pred",
                        pa.array(action_pred.ravel()),
                        metadata=event["metadata"],
                    )
                    print(f"[Policy Node] Action predicted shape: {action_pred.shape}")
                # =================Buffer Observation===============
                case "stop":
                    break
    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()