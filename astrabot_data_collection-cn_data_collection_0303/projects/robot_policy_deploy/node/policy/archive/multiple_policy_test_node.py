"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-03-10 17:08:54
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-11 17:08:54
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/policy/multiple_policy_test_node.py
Description:
1. This is a temporary test node for loading a sequence of specialist policies.
"""

import os
import yaml
from robot_common.robot_setups.base_inference_wrapper import BaseInferenceWrapper
import dora
import hydra
import pyarrow as pa


def main():
    # ================Initialize Policy.===============
    ckpt_folder = str(
        os.getenv("CKPT_PATH")
    )  # Input folder containing checkpoint files
    # Get all checkpoint files from the folder
    ckpt_list = []
    for file in os.listdir(ckpt_folder):
        if file.endswith(".ckpt"):  # Assuming checkpoint files end with .ckpt
            ckpt_list.append(os.path.join(ckpt_folder, file))

    print(f"[MultiPolicyNode] {len(ckpt_list)} policies in the test sequence.")
    print(f"[MultiPolicyNode] Policy sequence: {ckpt_list}")
    # Get the inference wrapper class for specific robot.
    sensor_config = str(os.getenv("DATASET_CONFIG"))
    sensor_config = yaml.safe_load(open(sensor_config, "r"))
    # Get the inference wrapper class for specific robot.
    inference_policy_wrapper_cls = hydra.utils.get_class(
        str(os.getenv("INFERENCE_WRAPPER"))
    )
    sensor_shape_meta = sensor_config["features"]
    inference_policy_wrapper: BaseInferenceWrapper = inference_policy_wrapper_cls(
        sensor_shape_meta=sensor_shape_meta,  # read actual sensor shape.
        device="cuda:0",
    )
    # Explicitly load the model.
    inference_policy_wrapper.load_model(ckpt_list[0])
    current_policy_idx = 0
    # ================Initialize dora.===============
    node = dora.Node()
    print("[Policy Node] Spinning.")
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
                    action_pred = inference_policy_wrapper.predict_action(obs_dict)
                    # print(f"[Policy Node] Action predicted: {action_pred.shape}")
                    # print(f"[Policy Node] Action predicted: {action_pred}")
                    event["metadata"]["action_step"] = action_pred.shape[0]
                    node.send_output(
                        "action_pred",
                        pa.array(action_pred.ravel()),
                        metadata=event["metadata"],
                    )
                case "next_policy":
                    # Switch to the next policy.
                    if current_policy_idx + 1 >= len(ckpt_list):
                        print("[MultiPolicyNode] No more policies to switch to.")
                        continue
                    current_policy_idx += 1
                    ckpt_path = ckpt_list[current_policy_idx]
                    inference_policy_wrapper.load_model(ckpt_path)
                # =================Buffer Observation===============
                case "stop":
                    break
    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
