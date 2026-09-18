"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 12:08:54
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-19 17:52:19
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/policy/policy_node.py
Description: Dora-based xarm-wsg action buffered control.
"""

import os
import yaml
from robot_common.robot_setups.base_inference_wrapper import BaseInferenceWrapper
import dora
import pyarrow as pa
import hydra


def main():
    # ================Initialize Policy.===============
    ckpt_path = str(os.getenv("CKPT_PATH"))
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
    inference_policy_wrapper.load_model(ckpt_path)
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
                    action_pred = inference_policy_wrapper.predict_action(obs_dict)
                    # print(f"[Policy Node] Action predicted: {action_pred.shape}")
                    # print(f"[Policy Node] Action predicted: {action_pred}")
                    event["metadata"]["action_step"] = action_pred.shape[0]
                    node.send_output(
                        "action_pred",
                        pa.array(action_pred.ravel()),
                        metadata=event["metadata"],
                    )
                # =================Buffer Observation===============
                case "stop":
                    break
    # print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
