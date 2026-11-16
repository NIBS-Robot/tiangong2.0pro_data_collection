"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-18 00:20:08
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-11 17:45:47
FilePath: /rndcode/projects/robot_common/dora_nodes/data_buffer/data_buffer_node.py
Description:
1. Multi-observation ring buffer.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.

"""

import dora

# import yaml
import os
import time
import pyarrow as pa
from copy import deepcopy

# from enum import Enum
from robot_common.robot_setups import RobotSetupConfig
from robot_common.constants import OBS_IMAGE_PREFIX
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    DataBufferMode,
)
import numpy as np


def purge_image_data(frame: dict) -> dict:
    """
    Purge image data from the frame.

    image data are identified by type (np.ndarray) and size (3 channel, more than 1000)
    TODO: should be moved to the ring buffer class.
    """
    frame_copy = deepcopy(frame)
    for key in frame.keys():
        if isinstance(frame_copy[key], np.ndarray) and (
            len(frame_copy[key].shape) == 3 or frame_copy[key].size > 1000
        ):
            frame_copy.pop(key)
    return frame_copy


def stale_image_keys(feature_keys, optional_keys, last_received, now, max_age):
    if max_age <= 0:
        return []
    return sorted(
        key
        for key in feature_keys
        if key.startswith(OBS_IMAGE_PREFIX)
        and key not in optional_keys
        and key in last_received
        and now - last_received[key] > max_age
    )


def main():
    data_buffer_mode = DataBufferMode(os.getenv("MODE", "data_collection"))
    print(f"[data_buffer_node] Data buffer mode: {data_buffer_mode}")
    obs_step = int(os.getenv("OBS_STEP", 1))  # Must be specified for deployment.
    robot_type = str(os.getenv("ROBOT_TYPE"))
    sample_fps = float(os.getenv("SAMPLE_FPS", 0))  # Must be specified now.
    data_retrival_latency = float(os.getenv("DATA_RETRIVAL_LATENCY", "0.001"))
    image_max_age = float(os.getenv("IMAGE_MAX_AGE", "0"))

    # Optional observations that are not required for the buffer to be full.
    # Comma-separated list of observation keys, e.g. "observation_images_chest"
    optional_obs_str = os.getenv("OPTIONAL_OBSERVATIONS", "")
    optional_keys = set(k.strip() for k in optional_obs_str.split(",") if k.strip())
    if optional_keys:
        print(f"[data_buffer_node] Optional observations (will not block buffer): {optional_keys}")

    assert robot_type is not None, (
        "ROBOT_TYPE must be specified in the environment variable."
    )

    # ======================Task setup init============================
    # Acquire the task setup config.
    try:
        task_setup_config: RobotSetupConfig = RobotSetupConfig.get_task_config(
            robot_type
        )
    except ValueError as e:
        raise ValueError(
            f"Invalid robot type: {robot_type}, is this robot type a valid choice registered in the task setup config?"
        ) from e

    # TODO: Put this inside of the RingBuffer class.
    if data_buffer_mode == DataBufferMode.DATA_COLLECTION:
        record_episode_start = False
        buffer_action = True
        # Sensor features includes action features.
        buffer_features = task_setup_config.sensor_features
    elif data_buffer_mode == DataBufferMode.POLICY_ROLLOUT:
        assert sample_fps != 0, "Sample FPS must be specified."
        buffer_action = False
        buffer_features = task_setup_config.obs_features
        record_episode_start = True
    else:
        raise ValueError(f"Invalid data buffer mode: {data_buffer_mode}")
    print("[data_buffer_node] sensor features: ")
    for key in buffer_features.keys():
        print(f"{key} {buffer_features[key].shape}.")
    print("--------------------------------")

    data_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=obs_step,  # when used for recording.
        sample_fps=sample_fps,
        redundency_step=2,
        buffer_action=buffer_action,
        data_retrival_latency=data_retrival_latency,
        flatten_data=True,  # Data in the buffer is flattened.
        optional_keys=optional_keys,
    )

    # 2. Publish the buffer
    # print(f"[obs_buffer_node] episode_start: {episode_start}")
    node = dora.Node()
    last_image_received = {}
    print("[obs_buffer_node] Spinning...")

    for event in node:
        if event["type"] == "INPUT":
            # print(f"[obs_buffer_node] buffer_features: {buffer_features.keys()}")
            dora_id: str = event["id"]
            # print(f"[obs_buffer_node] dora_id: {dora_id}")
            if dora_id in buffer_features.keys():
                # Receive observation / action data.
                try:
                    value = event["value"].to_numpy()
                except Exception as e:
                    print(f"[obs_buffer_node] Received value: {event['value']} from id {dora_id}")
                    raise ValueError(f"{e} Invalid value type: {event['value']}") from e
                # print(f"[obs_buffer_node] Received value: {value}")
                data_buffer.put(key=dora_id, value=value)
                if dora_id.startswith(OBS_IMAGE_PREFIX):
                    last_image_received[dora_id] = time.monotonic()
                # print(f"action_buffer_keys: {buffer_features.keys()}")
                # print(f"[obs_buffer_node] {dora_id} is value: {event['value'].to_numpy()}")

            elif dora_id == "tick":
                # for key in data_buffer.obs_buffers.keys():
                #     print(f"[obs_buffer_node] {key} is full: {data_buffer.obs_buffers[key].is_buffer_full}")

                if not record_episode_start or not data_buffer.is_buffer_full:
                    continue
                stale = stale_image_keys(
                    buffer_features,
                    optional_keys,
                    last_image_received,
                    time.monotonic(),
                    image_max_age,
                )
                if stale:
                    raise RuntimeError(
                        f"[data_buffer_node] Required camera stream stale: {stale}"
                    )
                frame = data_buffer.get_last()  # Flattened data
                this_frame_time_us = int(
                    time.time() * 1e6
                )  # TODO: how to pass on the timestamp?
                # print(f"[obs_buffer_node] Sending obs_dict: {frame}")
                node.send_output(
                    "obs_dict",
                    pa.array([frame]),
                    metadata={"timestamp_us": this_frame_time_us},
                )
                # frame_no_image = purge_image_data(frame)
                # node.send_output(
                #     "obs_dict_remote",
                #     pa.array([frame_no_image]),
                #     metadata={"timestamp_us": this_frame_time_us},
                # )
                # print(f"send obs dict: {frame_no_image}")
                # np.save("obs_dict.npy", frame_no_image)

            elif dora_id == "replan_trigger":
                # Takes about 0.003s
                # assert not buffer_action, "Buffer action is set."
                # start_time = time.time()
                if not data_buffer.is_buffer_full:
                    print(
                        "[obs_buffer_node] !!!!!!Waiting for observation buffer to be full..."
                    )
                    for key in data_buffer.obs_buffers.keys():
                        if not data_buffer.obs_buffers[key].is_buffer_full:
                            print(f"[obs_buffer_node] {key} is not full.")
                    continue
                frame = data_buffer.get()
                # print("--------------------------------")
                # for key in frame.keys():
                #     print(f"[obs_buffer_node] {key} feature sent.")
                # print("--------------------------------")
                this_frame_time_us = int(
                    time.time() * 1e6
                )  # TODO: how to pass on the timestamp?
                node.send_output(
                    "obs_dict",
                    pa.array([frame]),
                    metadata={"timestamp_us": this_frame_time_us},
                )
                # frame_no_image = purge_image_data(frame)
                # node.send_output(
                #     "obs_dict_remote",
                #     pa.array([frame_no_image]),
                #     metadata={"timestamp_us": this_frame_time_us},
                # )
            elif dora_id == "episode_status":
                record_episode_start = event["value"][0].as_py()
                # Drop the frames buffered before the status change. Without this
                # the first frame of a new episode is a leftover from the previous
                # one, because `is_buffer_full` latches until reset.
                data_buffer.reset()
            elif dora_id == "reset":
                data_buffer.reset()
            elif dora_id == "stop":
                break
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()
