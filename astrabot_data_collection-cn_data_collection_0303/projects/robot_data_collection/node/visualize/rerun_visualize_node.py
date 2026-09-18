"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-15 23:33:10
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-01-16 00:27:48
FilePath: /policy_learning_pipline/robot_learning/data_collection_dora/node/visualize/rerun_visualize_node.py
Description:
"""

# from robot_learning.dataset.lerobot_dataset import LeRobotDataset
# from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
from robot_learning.deployment.common.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
)
from robot_common.utils.transform_util import Transform
import pyarrow as pa
import numpy as np
import dora
import time
import os
import yaml
import rerun as rr
import logging


def get_conversion_keys(features: dict, buffer_features: dict):
    return [
        key
        for key in buffer_features.keys()
        if buffer_features[key]["shape"] != features[key]["shape"]
    ]


def main():
    # Edit the feature config file to match the sensor names and shapes.
    dataset_config = str(
        os.getenv(
            "DATASET_CONFIG",
            "/home/qtus/workspace/code/policy_learning_pipline/robot_learning/data_collection_dora/config/xarm_wsg_features.yaml",
        )
    )
    dataset_config = yaml.safe_load(open(dataset_config, "r"))
    # resume_path = os.getenv("RESUME_PATH", None)
    # task = dataset_config["task"]
    fps = dataset_config["fps"]
    # use_videos = dataset_config["use_videos"]
    # robot_type = dataset_config["robot_type"]
    features: dict = dataset_config["features"]
    buffer_features: dict = (
        features
        if "buffer_features" not in dataset_config
        else dataset_config["buffer_features"]
    )
    repo_id = dataset_config["repo_id"]
    # name after current time

    # root = dataset_config["root"].format(time.strftime("%Y-%m-%d_%H-%M-%S") )

    # This logic is for buffering raw data that need to be preprocessed before being added to the dataset.
    keys_to_convert = []
    if "buffer_features" in dataset_config:
        keys_to_convert = get_conversion_keys(features, buffer_features)
        print(f"[xarm_wsg_recorder] Keys to convert: {keys_to_convert}")

    # Initialize the shared observation buffer (includes action)
    shared_obs_buffer = MultiDataRingBuffer(
        obs_meta_dict=buffer_features,
        obs_step=1,
        sample_frequency=fps,
        redundency_step=5,
        legacy_meta=False,
        record_mode=True,
    )

    episode_start = False
    feature_keys = list(features.keys())
    print("[xarm_wsg_recorder] feature_keys: ", feature_keys)

    rr.init(f"{repo_id}/test", spawn=True)
    logging.info("Logging to Rerun")
    frame_index = 0

    # Initialize the Dora node
    node = dora.Node()
    print("[xarm_wsg_recorder] Spinning...")
    # ========================== Main loop ==========================
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            current_t = time.time()
            # TODO(dora-collection): initialize from config.
            # ========================== images ==========================
            if dora_id in buffer_features.keys():
                if episode_start:
                    pa_array: pa.Array = event["value"]
                    value = pa_array.to_numpy().reshape(
                        buffer_features[dora_id]["shape"]
                    )
                    shared_obs_buffer.put(key=dora_id, value=value, timestamp=current_t)
            # ========================== sampling timer ==========================
            elif dora_id == "tick":
                # sample frame from buffer and add to dataset
                if episode_start:
                    if not shared_obs_buffer.is_buffer_full:
                        # print("[xarm_wsg_recorder] Waiting for observation buffer to be full...")
                        # for key in feature_keys:
                        #     print(key, shared_obs_buffer.obs_buffers[key].valid_count)
                        continue
                    # print("Sampling frame from buffer at ", current_t)
                    frame = shared_obs_buffer.get_last()
                    for key in keys_to_convert:
                        # convert all pose representations to pos_3d + rotation_6d (+ gripper)
                        if "action" in key:
                            gripper = frame[key][-1:]  # (1,)
                            pose_converted = Transform.convert(
                                frame[key][:-1],
                                from_rep="euler",
                                to_rep="rotation_6d",
                                seq="ZYX",
                                degrees=False,
                                euler_in_rpy=True,
                            )
                            key_converted = np.concatenate(
                                [pose_converted, gripper], axis=-1, dtype=np.float32
                            )
                        else:
                            key_converted = Transform.convert(
                                frame[key],
                                from_rep="euler",
                                to_rep="rotation_6d",
                                seq="ZYX",
                                degrees=False,
                                euler_in_rpy=True,
                            ).astype(np.float32)
                        frame[key] = key_converted
                    # Put the frame into the Rerun SDK
                    rr.set_time_sequence("frame_index", frame_index)
                    for key, value in frame.items():
                        if "image" in key:
                            rr.log(key, rr.Image(value))
                        elif "action" in key:
                            for i in range(value.shape[0]):
                                rr.log(f"{key}/{i}", rr.Scalar(value[i]))
                    frame_index += 1
            # ========================== keyboard control ==========================
            elif dora_id == "record_toggle":
                # start a new episode / end the current episode
                dora_data = event["value"]
                pressed = dora_data[
                    0
                ].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    episode_start = not episode_start  # toggle episode start state

            elif dora_id == "terminate":
                # terminate the episode
                episode_start = False
                # terminate_episode = True
                break
            elif dora_id == "reset":
                # reset the episode
                shared_obs_buffer.reset()
    # ========================== Terminate recorder ==========================


if __name__ == "__main__":
    main()
