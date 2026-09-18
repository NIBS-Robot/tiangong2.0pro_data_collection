"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-18 00:20:08
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-24 17:43:35
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/obs_buffer_node.py
Description: TODO: Deprecate this file. Left for reference.
1. Multi-observation ring buffer.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.

"""

import dora
import yaml
import os
import time
import numpy as np
import pyarrow as pa
from copy import deepcopy
from robot_common.constants import (
    ACTION,
    OBS_PREFIX,
)
from robot_common.utils.transform_util import Transform
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    MultiDataRingBufferWithTimeStamps,
)


def purge_image_data(frame: dict) -> dict:
    """
    purge image data from the frame.

    image data are identified by type (np.ndarray) and size (3 channel, more than 1000)
    """
    frame_copy = deepcopy(frame)
    for key in frame.keys():
        if isinstance(frame_copy[key], np.ndarray) and (
            len(frame_copy[key].shape) == 3 or frame_copy[key].size > 1000
        ):
            frame_copy.pop(key)
    return frame_copy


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
                # Add depth-specific handling
                # if key == "observation_depth":
                #     buffer_features[key]["dtype"] = "float32"
                #     buffer_features[key]["units"] = "meters"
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
    remote: bool = os.getenv("REMOTE", "false").lower() == "true"
    buffer_action = (
        sample_fps == 0
    )  # Open when recording dataset, the sample_fps is 0; during policy rollout, the sample_fps should be non-zero.
    features: dict = dataset_config["features"]
    buffer_features, keys_to_convert = parse_buffer_features(
        features, buffer_action=buffer_action
    )
    run_convert_keys = os.getenv("RUN_CONVERT_KEYS", "true").lower() == "true"
    remote_output: bool = os.getenv("REMOTE_OUTPUT", "false").lower() == "true"
    print(f"[obs_buffer_node] Buffer features: {list(buffer_features.keys())}")
    print(f"[obs_buffer_node] Keys to convert: {keys_to_convert}")
    print(f"[obs_buffer_node] Run convert keys: {run_convert_keys}")
    # Add shape info for buffer features
    for key, value in buffer_features.items():
        print(f"[obs_buffer_node] Feature {key} shape: {value.get('shape', 'unknown')}")

    if sample_fps == 0:
        # Data collection mode
        sample_fps = dataset_config["fps"]
        episode_start = False
    else:
        episode_start = True
    # 1. Create the buffer
    obs_buffer_class = (
        MultiDataRingBufferWithTimeStamps if remote else MultiDataRingBuffer
    )
    shared_obs_buffer = obs_buffer_class(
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
            if dora_id in buffer_features.keys():
                if not episode_start:
                    continue
                value = event["value"].to_numpy()
                # Print the raw shape of the incoming value
                if remote:
                    ts = event["metadata"].get("timestamp_us", None)
                    if ts is not None:
                        ts = int(ts)
                    shared_obs_buffer.put(
                        key=dora_id,
                        value=value,
                        timestamp=ts,
                    )
                else:
                    shared_obs_buffer.put(key=dora_id, value=value)
            # Publish the buffer.
            # ====================Tick is the sampling timer====================
            # If tick is set, means that this is the record mode that sample from the buffer
            # at a fixed rate.
            elif dora_id == "tick":
                assert buffer_action, "Buffer action is not set."
                if not (shared_obs_buffer.is_buffer_full and episode_start):
                    continue
                frame = shared_obs_buffer.get_last()  # Flattened data
                # Print raw shapes before conversion
                # print(f"[obs_buffer_node] Frame keys before conversion: {list(frame.keys())}")

                # print(f"[obs_buffer] Frame keys before conversion: ", list(frame.keys()))
                if run_convert_keys:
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

                # Print shapes after conversion
                # print(f"[obs_buffer_node] Frame keys after conversion: {list(frame.keys())}")
                # for key in keys_to_convert:
                #     print(f"[obs_buffer_node] Key {key} converted shape: {np.shape(frame[key])}")

                node.send_output("obs_dict", pa.array([frame]))
                if remote_output:
                    frame_no_image = purge_image_data(frame)
                    print(frame_no_image.keys())
                    node.send_output("obs_dict_remote", pa.array([frame_no_image]))
            # ====================Replan trigger====================
            # This is used to sample the latest multi-timestep frames during replan.
            elif dora_id == "replan_trigger":
                # Takes about 0.003s
                # assert not buffer_action, "Buffer action is set."
                # start_time = time.time()
                if not shared_obs_buffer.is_buffer_full:
                    print(
                        "[obs_buffer_node] !!!!!!Waiting for observation buffer to be full..."
                    )
                    # for key in shared_obs_buffer.obs_buffers.keys():
                    #     if not shared_obs_buffer.obs_buffers[key].is_buffer_full:
                    #         print(f"[obs_buffer_node] {key} is not full.")
                    continue
                # TODO(siyuan): This is not tested.
                frame = shared_obs_buffer.get()
                # for key in frame.keys():
                #     print(key,frame[key].shape)
                if run_convert_keys:
                    for key in keys_to_convert:
                        # convert all pose representations to pos_3d + rotation_6d (+ gripper)
                        # This can handle both (T, 9) and (T, 10)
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
                if remote_output:
                    frame_no_image = purge_image_data(frame)
                    print(frame_no_image.keys())
                    node.send_output(
                        "obs_dict_remote",
                        pa.array([frame_no_image]),
                        metadata={"timestamp_us": this_frame_time_us},
                    )
                # print(f"[obs_buffer_node] sample obs overhead: {time.time() - start_time}")
            elif dora_id == "episode_status":
                episode_start = event["value"][0].as_py()
                print(f"[obs_buffer_node] episode_start: {episode_start}")
                shared_obs_buffer.reset()
            elif dora_id == "reset":
                shared_obs_buffer.reset()
            elif dora_id == "stop":
                break
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()