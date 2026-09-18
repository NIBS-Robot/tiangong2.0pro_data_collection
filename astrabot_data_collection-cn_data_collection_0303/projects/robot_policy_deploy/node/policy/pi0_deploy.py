"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-30 15:38:23
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-30 15:40:37
FilePath: /rndcode/projects/robot_policy_deploy/node/policy/pi0_deploy.py
Description:
"""

import os
import json
import time
import dora
import pyarrow as pa
from robot_policy_deploy.common.policy.deploy_policy_pi0 import Pi0DeployPolicyWrapper
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from robot_common.robot_setups.xarm.xarm_setup_configs import (
    XarmDualPI0JaxSetupConfig,
    XarmMobileDualPI0JaxSetupConfig,
)
import pathlib


def main():
    """Main entry point of the script."""
    ckpt_path = str(os.getenv("CKPT_PATH"))
    checkpoint_dir = pathlib.Path(ckpt_path)
    config_name = str(os.getenv("CONFIG_NAME"))
    default_prompt = str(os.getenv("DEFAULT_PROMPT"))
    N_ACTION_STEPS = int(os.getenv("N_ACTION_STEPS"))
    if config_name == "xarm_mobile_dual":
        robot_setup_config = XarmMobileDualPI0JaxSetupConfig()
    elif config_name == "xarm_dual":
        robot_setup_config = XarmDualPI0JaxSetupConfig()
    else:
        raise ValueError(f"Invalid config name: {config_name}")

    policy_wrapper = Pi0DeployPolicyWrapper(
        _pi0_jax_config.Pi0JaxConfig(),
        checkpoint_dir,
        robot_setup_config,
        default_prompt,
    )

    print("finish init policy")
    # ================Initialize dora.===============
    node = dora.Node()
    prompt = None
    uv_data = []
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            match dora_id:
                case "uv_data":
                    print("[Policy Node] receive uv_data")
                    # Parse the JSON string to extract coordinates
                    uv_json_str = event["value"].to_numpy(zero_copy_only=False)[0]
                    try:
                        uv_parsed = json.loads(uv_json_str)
                        coordinates = (
                            uv_parsed["intersectionPoint"]["x"],
                            uv_parsed["intersectionPoint"]["y"],
                        )
                        print(f"[Policy Node] uv_parsed: {uv_parsed}")
                        action_type = uv_parsed.get("action_type")
                        if action_type is not None:
                            if uv_parsed["action_type"] == "pick":
                                coordinates = (coordinates[0], coordinates[1])
                                prompt = (
                                    f"pick up bounding_box_object"
                                    + f"at point {coordinates} in head camera"
                                )
                            elif uv_parsed["action_type"] == "place":
                                prompt = (
                                    f"place object on bounding_box"
                                    + f"at point {coordinates} in head camera"
                                )
                        else:
                            uv_data.append(coordinates)
                            if len(uv_data) == 1:
                                print(f"uv_data: {uv_data}")
                                prompt = (
                                    f"pick up bounding_box_object"
                                    + f"at point {uv_data} in head camera"
                                )
                            elif len(uv_data) == 2:
                                prompt = (
                                    f"place object on bounding_box"
                                    + f"at point {uv_data[1]} in head camera"
                                )
                                uv_data = []
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"Error parsing uv_data: {e}")
                        print(f"Received data: {uv_json_str}")
                case "obs_dict":
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    time_start = time.time()
                    action_pred = policy_wrapper.predict_action(obs_dict, prompt)
                    time_end = time.time()
                    print(f"time cost: {time_end - time_start}")

                    # print(f"action_pred shape: {action_pred.shape}")
                    # TODO: transfrom rotation6d to euler
                    event["metadata"]["action_step"] = N_ACTION_STEPS
                    action_pred = action_pred[:N_ACTION_STEPS, ...]
                    # print(f"gripper: {action_pred_euler[:, 6], action_pred_euler[:, 13]}")
                    print(f"action_pred: {action_pred[0]}")

                    node.send_output(
                        "action_pred",
                        pa.array(action_pred.ravel()),
                        metadata=event["metadata"],
                    )
                # =================Buffer Observation===============
                case "stop":
                    break
                case "language_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                case "voice_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")

    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
