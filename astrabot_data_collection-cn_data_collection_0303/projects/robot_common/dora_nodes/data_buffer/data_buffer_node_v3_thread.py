'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-18 00:20:08
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 11:53:38
FilePath: /rndcode/projects/robot_common/dora_nodes/data_buffer/data_buffer_node_v2.py
Description:
1. Multi-observation ring buffer.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.
3. Use a separate thread to publish the data buffer at a fixed frequency.
'''

import os
import time
import dora
import threading
import numpy as np
import pyarrow as pa
from copy import deepcopy
from robot_common.robot_setups import RobotSetupConfig
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    DataBufferMode,
    MultiDataRingBuffer,
)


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


# def publish_data_buffer(data_buffer: MultiDataRingBuffer, node: dora.Node): 

def pop_data_buffer_thread(
    data_buffer: MultiDataRingBuffer,
    node: dora.Node,
    pop_interval: float,
    pop_control_event: threading.Event,
    termination_event: threading.Event,
):
    while True:
        if termination_event.is_set():
            break
        if not pop_control_event.is_set() or not data_buffer.is_buffer_full:
            continue
        frame = data_buffer.get_last()  # Flattened data
        this_frame_time_us = int(time.time() * 1e6)
        node.send_output(
            "obs_dict",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )
        time.sleep(pop_interval)
    return


def main():
    data_buffer_mode = DataBufferMode(os.getenv("MODE", "data_collection"))
    obs_step = int(os.getenv("OBS_STEP", 1))  # Must be specified for deployment.
    robot_type = str(
        os.getenv("ROBOT_TYPE")
    )  # Must be registered in the robot setup config.
    pop_fps = float(os.getenv("POP_FPS", 30))
    sample_fps = float(os.getenv("SAMPLE_FPS", 0))  # Must be specified now.
    data_retrival_latency = float(
        os.getenv("DATA_RETRIVAL_LATENCY", "0.01")
    )  # Must be specified for deployment.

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

    # Acquire the sensor features - buffering raw data.
    buffer_features = task_setup_config.sensor_features

    # TODO: Put this inside of the RingBuffer class.
    match data_buffer_mode:
        case DataBufferMode.DATA_COLLECTION:
            # record_episode_start = False
            buffer_action = True
            # Add action features to the buffer.
            buffer_features.update(task_setup_config.actions)
        case DataBufferMode.POLICY_ROLLOUT:
            assert sample_fps != 0, "Sample FPS must be specified."
            buffer_action = False
        case DataBufferMode.HUMAN_IN_THE_LOOP:
            raise NotImplementedError("Human in the loop is not implemented yet.")
        case _:
            raise ValueError(f"Invalid data buffer mode: {data_buffer_mode}")

    print("[data_buffer_node] sensor features: ", buffer_features)

    data_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=obs_step,  # when used for recording.
        sample_fps=sample_fps,
        redundency_step=2,
        buffer_action=buffer_action,
        data_retrival_latency=data_retrival_latency,
        flatten_data=True,  # Data in the buffer is flattened.
    )

    # 2. Publish the buffer
    # print(f"[obs_buffer_node] episode_start: {episode_start}")
    node = dora.Node()

    # Create the ticking thread if in the data collection or human in the loop mode.
    ticking_thread = None
    if data_buffer_mode in [DataBufferMode.DATA_COLLECTION, DataBufferMode.HUMAN_IN_THE_LOOP]:
        pop_control_event = threading.Event()
        termination_event = threading.Event()
        # Create the ticking thread.
        ticking_thread = threading.Thread(
            target=pop_data_buffer_thread,
            args=(data_buffer, node, 1.0 / pop_fps, pop_control_event, termination_event),
        )
        ticking_thread.start()

    for event in node:
        if not event["type"] == "INPUT":
            continue
        # print(f"[obs_buffer_node] buffer_features: {buffer_features.keys()}")
        dora_id: str = event["id"]
        # print(f"[obs_buffer_node] dora_id: {dora_id}")
        if dora_id in buffer_features.keys():
            # Receive observation / action data.
            value = event["value"].to_numpy()
            # print(f"[obs_buffer_node] Received value: {value}")
            data_buffer.put(key=dora_id, value=value)
        elif dora_id == "replan_trigger":
            # Takes about 0.003s
            # assert not buffer_action, "Buffer action is set."
            # start_time = time.time()
            if not data_buffer.is_buffer_full:
                print(
                    "[obs_buffer_node] Buffer is not full. Check sensors."
                )
                # for key in shared_obs_buffer.obs_buffers.keys():
                #     if not shared_obs_buffer.obs_buffers[key].is_buffer_full:
                #         print(f"[obs_buffer_node] {key} is not full.")
                continue
            frame = data_buffer.get()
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
            # record_episode_start = event["value"][0].as_py()
            # data_buffer.reset()
            if ticking_thread is not None:
                if event["value"][0].as_py():
                    pop_control_event.set()
                else:
                    pop_control_event.clear()
        elif dora_id == "reset":
            data_buffer.reset()
        elif dora_id == "stop":
            break
    if ticking_thread is not None:
        termination_event.set()
        ticking_thread.join(timeout=3.0)
        if ticking_thread.is_alive():
            print("[obs_buffer_node] Warning: Ticking thread did not stop gracefully.")
        else:
            print("[obs_buffer_node] Ticking thread stopped gracefully.")
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()
