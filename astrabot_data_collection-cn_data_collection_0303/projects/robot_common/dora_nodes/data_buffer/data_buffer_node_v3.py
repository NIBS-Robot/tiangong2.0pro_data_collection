'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-01-18 00:20:08
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-12-04 14:56:05
FilePath: /rndcode/projects/robot_common/dora_nodes/data_buffer/data_buffer_node_v3.py
Description:
1. Multi-observation ring buffer using new DoraNode convention.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.

'''

import time
import json
import numpy as np
import pyarrow as pa
from copy import deepcopy
from typing import Any, Dict
from robot_common.robot_setups import RobotSetupConfig
from robot_common.dora_nodes.base_node import DoraNode, register_callback
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    DataBufferMode,
)


def purge_image_data(frame: dict) -> dict:
    """
    Purge image data from the frame.

    Image data are identified by type (np.ndarray) and size (3 channel, more than 1000)
    TODO: should be moved to the ring buffer class.
    """
    frame_copy = deepcopy(frame)
    for key in list(frame.keys()):
        if isinstance(frame_copy.get(key), np.ndarray) and (
            len(frame_copy[key].shape) == 3 or frame_copy[key].size > 1000
        ):
            frame_copy.pop(key)
    return frame_copy


class DataBufferNodeV3(DoraNode):
    def __init__(self) -> None:
        super().__init__(name="DataBufferNodeV3")
        self.data_buffer_mode = self.get_env(
            "MODE", cast=DataBufferMode, default=DataBufferMode.DATA_COLLECTION
        )
        print(f"[data_buffer_node] Data buffer mode: {self.data_buffer_mode}")
        obs_step = self.get_env("OBS_STEP", cast=int, default=1)  # Must be specified for deployment.
        robot_type = self.get_env("ROBOT_TYPE", cast=str, required=True)
        sample_fps = self.get_env("SAMPLE_FPS", cast=float, default=0.0)  # Must be specified now.
        data_retrival_latency = self.get_env("DATA_RETRIVAL_LATENCY", cast=float, default=0.01)
        
        ignore_keys = self.get_env("IGNORE_KEYS", cast=str, default="[]")
        ignore_keys = json.loads(ignore_keys)
        # print(f"[data_buffer_node] Ignore keys: {ignore_keys}")
        # ======================Task setup init============================
        # Acquire the task setup config.
        try:
            task_setup_config: RobotSetupConfig = RobotSetupConfig.get_task_config(robot_type)
        except ValueError as e:
            raise ValueError(
                f"Invalid robot type: {robot_type}, is this robot type a valid choice registered in the task setup config?"
            ) from e

        # Configuration depending on mode
        self.record_episode_start: bool = False
        match self.data_buffer_mode:
            case DataBufferMode.DATA_COLLECTION:
                buffer_action = True
                self.buffer_features = task_setup_config.sensor_features
            case DataBufferMode.POLICY_ROLLOUT:
                assert sample_fps != 0, "Sample FPS must be specified."
                buffer_action = False
                self.buffer_features = task_setup_config.obs_features
            case _:
                raise ValueError(f"Invalid data buffer mode: {self.data_buffer_mode}")
        
        self.buffer_features = {key: value for key, value in self.buffer_features.items() if key not in ignore_keys}

        print("--------------------------------")
        print("[data_buffer_node] buffer features: ")
        for key in self.buffer_features.keys():
            print(f"{key} {self.buffer_features[key].shape}.")
        print("--------------------------------")

        self.data_buffer = MultiDataRingBuffer(
            feature=self.buffer_features,
            obs_step=obs_step,  # when used for recording.
            sample_fps=sample_fps,
            redundency_step=2,
            buffer_action=buffer_action,  # TODO: This is not functioning as expected.
            data_retrival_latency=data_retrival_latency,
            flatten_data=True,  # Data in the buffer is flattened.
        )
        # Register multiple features to share the same callback.
        print(f"[DataBufferNode] Registering input callbacks for keys: {self.buffer_features.keys()}")
        for key in self.buffer_features.keys():
            self.register_input_callback(key, self.on_feature_input)

    def on_feature_input(self, event: Dict[str, Any]) -> None:
        # Receive observation / action data.
        dora_id: str = event["id"]
        value = event["value"].to_numpy()
        # print(f"[DataBufferNode] Received value: {value.shape} for key: {dora_id}")
        self.data_buffer.put(key=dora_id, value=value)

    @register_callback("tick")
    def on_tick(self, _event: Dict[str, Any]) -> None:
        # Only publish on tick when recording is active and buffer is full
        if not self.record_episode_start:
            # print("[obs_buffer_node] !!!!!!Waiting for recorder to start (press SPACE to start recording)...")
            return
        if not self.data_buffer.is_buffer_full:
            unfilled = self.data_buffer.get_unfilled_buffers()
            print(f"[obs_buffer_node] Waiting for {len(unfilled)} buffers to be filled:")
            for key in unfilled:
                print(f"  - Missing: {key}")
            return
        frame = self.data_buffer.get_last()  # Flattened data
        this_frame_time_us = int(time.time() * 1e6)
        # print(f"[DataBufferNode] Sending obs_dict: {frame}")
        self.send_output(
            "obs_dict_recorder",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )
        # Optionally publish a purged version for remote sending
        # frame_no_image = purge_image_data(frame)
        # self.send_output(
        #     "obs_dict_remote",
        #     pa.array([frame_no_image]),
        #     metadata={"timestamp_us": this_frame_time_us},
        
        # )
        
    @register_callback("planning_tick")
    def on_planning_tick(self, _event: Dict[str, Any]) -> None:
        frame = self.data_buffer.get_last()
        this_frame_time_us = int(time.time() * 1e6)
        self.send_output(
            "obs_dict_planning",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )

    @register_callback("replan_trigger")
    def on_replan_trigger(self, _event: Dict[str, Any]) -> None:
        # Takes about 0.003s
        if not self.data_buffer.is_observation_full:
            print("[obs_buffer_node] !!!!!!Waiting for observation buffer to be full...")
            return
        frame = self.data_buffer.get_observation()
        this_frame_time_us = int(time.time() * 1e6)
        print(f"[DataBufferNode] Sending obs_dict_policy: {frame}")
        self.send_output(
            "obs_dict_policy",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )
        # frame_no_image = purge_image_data(frame)
        # self.send_output(
        #     "obs_dict_remote",
        #     pa.array([frame_no_image]),
        #     metadata={"timestamp_us": this_frame_time_us},
        # )

    @register_callback("episode_status")
    def on_episode_status(self, event: Dict[str, Any]) -> None:
        # Start/stop recording flag
        # Accept both pyarrow scalar and numpy conversions
        self.record_episode_start = event["value"][0].as_py()

    @register_callback("reset")
    def on_reset(self, _event: Dict[str, Any]) -> None:
        self.record_episode_start = False
        self.data_buffer.reset()


def main() -> None:
    node = DataBufferNodeV3()
    node.run()


if __name__ == "__main__":
    main()
