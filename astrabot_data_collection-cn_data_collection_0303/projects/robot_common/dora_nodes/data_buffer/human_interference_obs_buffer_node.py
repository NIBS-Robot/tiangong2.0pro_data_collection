"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-25 16:41:26
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-25 16:41:26
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/human_interference_obs_buffer_node.py
Description:
TODO: Deprecate this file. Left for reference.
1. Multi-observation ring buffer.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.
3. The buffer is used to record the human interference.
"""

import dora
import yaml
import os
import time
import numpy as np
import pyarrow as pa
from robot_common.constants import (
    ACTION,
    OBS_PREFIX,
)
from robot_common.utils.transform_util import Transform
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
)


def parse_buffer_features(features: dict, buffer_action: bool = False):
    """
    Get keys that need to be converted.
    """
    buffer_features = {}
    keys_to_convert = []
    filter = (OBS_PREFIX,)
    if buffer_action:
        filter = filter + (ACTION,)
    for key in features.keys():
        if key in features:
            if key.startswith(filter):
                buffer_features[key] = features[key].copy()
                if "raw_shape" in buffer_features[key]:
                    buffer_features[key]["shape"] = buffer_features[key]["raw_shape"]
                    del buffer_features[key]["raw_shape"]
                    keys_to_convert.append(key)
    return buffer_features, keys_to_convert


def main():
    dataset_config = str(os.getenv("DATASET_CONFIG"))
    dataset_config = yaml.safe_load(open(dataset_config, "r"))
    obs_step = int(os.getenv("OBS_STEP", "1"))  # Must be specified for deployment.
    sample_fps = float(
        os.getenv("SAMPLE_FPS", "0")
    )  # Must be specified for deployment.
    data_retrival_latency = float(
        os.getenv("DATA_RETRIVAL_LATENCY", "0.001")
    )  # Must be specified for deployment.
    buffer_action = True
    # buffer_action = (
    #     sample_fps == 0
    # )  # Open when recording dataset, the sample_fps is 0; during policy rollout, the sample_fps should be non-zero.
    features: dict = dataset_config["features"]
    buffer_features, keys_to_convert = parse_buffer_features(
        features, buffer_action=buffer_action
    )
    teleop_interference = False
    print(f"[obs buffer] dataset_config: {dataset_config}")
    # print(f"[obs buffer] obs_step: {obs_step}, sample_fps: {sample_fps}, data_retrival_latency: {data_retrival_latency}")
    print(
        "buffer features:",
        buffer_features.keys(),
        "\nkeys_to_convert:",
        keys_to_convert,
    )
    if sample_fps == 0:
        # Data collection mode
        sample_fps = dataset_config["fps"]
        episode_start = False
    else:
        episode_start = True
    # 1. Create the buffer
    shared_obs_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=obs_step,  # when used for r
        sample_fps=sample_fps,
        redundency_step=2,
        buffer_action=buffer_action,
        data_retrival_latency=data_retrival_latency,
        flatten_data=True,  # Data in the buffer is flattened.
    )

    # keys_to_convert = []
    # if "buffer_features" in dataset_config:
    #     keys_to_convert = get_conversion_keys(features, buffer_features)
    #     print(f"[xarm_wsg_recorder] Keys to convert: {keys_to_convert}")

    # 2. Publish the buffer
    print(f"[obs_buffer_node] episode_start: {episode_start}")
    node = dora.Node()
    print("[obs_buffer_node] Spinning...")
    for event in node:
        if event["type"] == "INPUT":
            # Subscribe to data and send to buffer.
            dora_id: str = event["id"]
            if dora_id == "teleop_interference":
                if event["value"][0].as_py():
                    teleop_interference = not teleop_interference
            elif dora_id in buffer_features.keys():
                if not episode_start:
                    continue

                    # shared_obs_buffer.put(key=dora_id, value=teleop_interference)
                else:
                    value = event["value"].to_numpy()
                    if (
                        dora_id == "action_teleop_interference_label"
                        and teleop_interference
                    ):
                        value = 1
                    elif (
                        dora_id == "action_teleop_interference_label"
                        and not teleop_interference
                    ):
                        value = 0
                    shared_obs_buffer.put(key=dora_id, value=value)
            # elif dora_id.endswith("teleop") and teleop_interference:
            #     action_part = dora_id[:-7]
            #     print(event["value"].to_numpy().shape)
            #     shared_obs_buffer.put(key=action_part, value=event["value"].to_numpy())
            # elif dora_id.endswith("policy") and (not teleop_interference):
            #     action_part = dora_id[:-7]
            #     shared_obs_buffer.put(key=action_part, value=event["value"].to_numpy())

            # Publish the buffer.
            # ====================Tick is the sampling timer====================
            # If tick is set, means that this is the record mode that sample from the buffer
            # at a fixed rate.
            elif dora_id == "tick":
                # assert buffer_action, "Buffer action is not set."
                # shared_obs_buffer.put(key="action_teleop_interference_label", value=teleop_interference)
                # print(f"[obs_buffer_node] teleop_interference: {teleop_interference}")
                if not (episode_start):
                    # print("[obs_buffer_node] Waiting for observation buffer to be full...")
                    # for key in feature_keys:
                    continue
                frame = shared_obs_buffer.get_last()  # Flattened data
                for key in keys_to_convert:
                    # TODO(zhexin): This is hard-coded for single arm scenario.
                    # For multi-arm scenario, The action shape is (20);
                    # The first 10 is for the first arm, the last 10 is for the second arm.
                    # Modify this to support multi-arm scenario.

                    # convert all pose representations to pos_3d + rotation_6d (+ gripper)
                    # This can handle both (T, 9) and (T, 10)
                    gripper = frame[key][..., 6:]  # (1,) or ()
                    pose_converted = Transform.convert(
                        frame[key][..., :6],
                        from_rep="euler",
                        to_rep="rotation_6d",
                        seq="ZYX",
                        degrees=False,
                        euler_in_rpy=True,
                    )
                    key_converted = np.concatenate(
                        [pose_converted, gripper], axis=-1, dtype=np.float32
                    )
                    frame[key] = key_converted
                # print("frame added")
                node.send_output("obs_dict_recorder", pa.array([frame]))
            # ====================Replan trigger====================
            # This is used to sample the latest multi-timestep frames during replan.
            elif dora_id == "replan_trigger":
                # Takes about 0.003s
                # assert not buffer_action, "Buffer action is set."
                # start_time = time.time()
                # if not shared_obs_buffer.is_buffer_full:
                #     print(
                #         "[obs_buffer_node] !!!!!!Waiting for observation buffer to be full..."
                #     )
                #     # for key in shared_obs_buffer.obs_buffers.keys():
                #     #     if not shared_obs_buffer.obs_buffers[key].is_buffer_full:
                #     #         print(f"[obs_buffer_node] {key} is not full.")
                #     continue
                # # TODO(siyuan): This is not tested.
                frame = shared_obs_buffer.get_observation()
                for key in keys_to_convert:
                    # convert all pose representations to pos_3d + rotation_6d (+ gripper)
                    # This can handle both (T, 9) and (T, 10)
                    if key not in frame.keys():
                        continue
                    pose_for_conversion = frame[key].reshape(obs_step, -1)
                    gripper = pose_for_conversion[..., 6:]  # (1,) or ()
                    pose_converted = Transform.convert(
                        pose_for_conversion[..., :6],
                        from_rep="euler",
                        to_rep="rotation_6d",
                        seq="ZYX",
                        degrees=False,
                        euler_in_rpy=True,
                    )
                    key_converted = np.concatenate(
                        [pose_converted, gripper], axis=-1, dtype=np.float32
                    )
                    frame[key] = key_converted.ravel()
                # This is the way used to publish the dictionary.
                this_frame_time_us = int(time.time() * 1e6)
                node.send_output(
                    "obs_dict",
                    pa.array([frame]),
                    metadata={"timestamp_us": this_frame_time_us},
                )
                # print(f"[obs_buffer_node] sample obs overhead: {time.time() - start_time}")
            elif dora_id == "episode_status":
                episode_start = event["value"][0].as_py()
                # print(f"[obs_buffer_node] episode_start: {episode_start}")
                shared_obs_buffer.reset()
            elif dora_id == "reset":
                shared_obs_buffer.reset()
            elif dora_id == "stop":
                break
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()
