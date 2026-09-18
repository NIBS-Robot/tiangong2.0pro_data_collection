'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 12:08:54
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 18:48:18
FilePath: /rndcode/projects/robot_policy_deploy/node/policy/sequential_skill_policy_node_v3.py
Description: Dora-based xarm-wsg action buffered control.
'''

import os
import dora
import json
import pyarrow as pa
from robot_policy_deploy.deploy_configs_v3 import SinglePolicyDeployConfig
from robot_policy_deploy.common.policy.deploy_policy_wrapper_v3 import SinglePolicyDeployWrapper


def main():
    # ================Initialize Policy.===============
    ckpt_path = str(os.getenv("CKPT_PATH"))

    prompt = os.getenv("DEFAULT_PROMPT", "Perform the default action.")

    n_action_steps = os.getenv("N_ACTION_STEPS", None)
    if n_action_steps is not None:
        n_action_steps = int(n_action_steps)

    norm_images = bool(int(os.getenv("NORM_IMAGES", 1)))
    device = str(os.getenv("DEVICE", "cuda"))
    torch_compile = bool(int(os.getenv("TORCH_COMPILE", 1)))
    action_relative_to_pose = os.getenv("ACTION_RELATIVE_TO_POSE", None)
    if action_relative_to_pose is not None:
        action_relative_to_pose = json.loads(action_relative_to_pose)
        print(f"[Policy Node] Action relativity override: {action_relative_to_pose}")

    # Get the inference wrapper class for specific robot.
    cfg = SinglePolicyDeployConfig(
        pretrained_policy_path=ckpt_path,
        device=device,
        prompt=prompt,
        n_action_steps=n_action_steps,
        norm_images=norm_images,
        torch_compile=torch_compile,
        action_relative_to_pose=action_relative_to_pose,
    )
    deploy_policy = SinglePolicyDeployWrapper(cfg)
    # Explicitly load the model.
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
                    # print(f"[Policy Node] This obs dict:")
                    action_pred = deploy_policy.predict_action(obs_dict)
                    # print(f"[Policy Node] Action predicted: {action_pred.shape}")
                    # print(f"[Policy Node] Action predicted: {action_pred[0]}")
                    event["metadata"]["action_step"] = action_pred.shape[0]
                    # Save the action pred.
                    # np.save("action_pred.npy", action_pred)
                    node.send_output(
                        "action_pred",
                        pa.array(action_pred.ravel()),
                        metadata=event["metadata"],
                    )
                case "language_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                    deploy_policy.update_prompt(prompt)
                # =================Buffer Observation===============
                case "stop":
                    break
    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
