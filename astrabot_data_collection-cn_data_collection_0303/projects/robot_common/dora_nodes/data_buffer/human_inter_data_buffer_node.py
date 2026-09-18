"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-25 16:41:26
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-25 16:41:26
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/human_interference_obs_buffer_node.py
Description:
1. Handle policy rollout with human interference data collection.
"""

import dora
import os
import time
import pyarrow as pa
from robot_common.robot_setups import RobotSetupConfig
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    DataBufferMode,
)


def main():
    # ============================Env var setup============================
    data_buffer_mode = DataBufferMode(os.getenv("MODE", "data_collection"))
    print(f"[human_inter_data_buffer_node] Data buffer mode: {data_buffer_mode}")
    obs_step = int(os.getenv("OBS_STEP", "1"))  # Must be specified for deployment.
    robot_type = str(os.getenv("ROBOT_TYPE"))
    sample_fps = float(
        os.getenv("SAMPLE_FPS", "0")
    )  # Must be specified for deployment.
    data_retrival_latency = float(
        os.getenv("DATA_RETRIVAL_LATENCY", "0.001")
    )  # Must be specified for deployment.

    # ======================Task setup init============================
    # Acquire the task setup config.
    task_setup_config: RobotSetupConfig = RobotSetupConfig.get_choice_class(
        robot_type
    )()
    # Acquire the sensor features - buffering raw data.
    buffer_features = (
        task_setup_config.sensor_features
    )  # Feature meta to create the buffer.
    print("[Sensor Features]: ", buffer_features)

    # ============================Data buffer status============================
    teleop_mode = False  # If teleop kicks in - if kicked in, publish the buffered data to recorder.

    # ============================Data buffer init===========================
    data_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=obs_step,  # when used for r
        sample_fps=sample_fps,
        redundency_step=2,
        buffer_action=True,
        data_retrival_latency=data_retrival_latency,
        flatten_data=True,  # Data in the buffer is flattened.
    )

    # 2. Publish the buffer
    node = dora.Node()
    print("[obs_buffer_node] Spinning...")
    for event in node:
        if event["type"] == "INPUT":
            # Subscribe to data and send to buffer.
            dora_id: str = event["id"]
            if dora_id == "teleop_mode":
                if event["value"][0].as_py():
                    teleop_mode = not teleop_mode
                print(f"[human_inter_data_buffer_node] teleop_mode: {teleop_mode}")
            elif dora_id in buffer_features.keys():
                # print(event)
                value = event["value"].to_numpy()
                data_buffer.put(key=dora_id, value=value)
            # ====================Tick is the sampling timer====================
            # If tick is set, means that this is the record mode that sample from the buffer
            # at a fixed rate.
            elif dora_id == "tick":
                if not teleop_mode:
                    # Not in teleop mode, do not publish the buffer.
                    continue
                frame = data_buffer.get_last()  # Get data involving the actions.
                # print(f"[obs_buffer_node] frame: {frame}")
                node.send_output("obs_dict_recorder", pa.array([frame]))
            # ====================Replan trigger====================
            # This is used to sample the latest multi-timestep frames during replan.
            elif dora_id == "replan_trigger":
                frame = data_buffer.get_observation()  # No action popped.
                # This is the way used to publish the dictionary.
                this_frame_time_us = int(time.time() * 1e6)
                node.send_output(
                    "obs_dict",
                    pa.array([frame]),
                    metadata={"timestamp_us": this_frame_time_us},
                )
                # print(f"[obs_buffer_node] sample obs overhead: {time.time() - start_time}")
            # elif dora_id == "episode_status":
            #     enable_data_buffer = event["value"][0].as_py()
            #     # print(f"[obs_buffer_node] enable_data_buffer: {enable_data_buffer}")
            #     data_buffer.reset()
            elif dora_id == "reset":
                data_buffer.reset()
                teleop_mode = False
            elif dora_id == "stop":
                break
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()
