"""
Author: Si-Yuan Huang
Date: 2024-12-17 18:25:54
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-25 18:00:44
FilePath: /rndcode/projects/common/dora_nodes/data_buffer/shared_memory/data_ring_buffer.py
Description:
ChangeLog:
"""

import numpy as np
from enum import Enum
from typing import Dict
from loguru import logger
from robot_common.constants import (
    ACTION,
    OBS_PREFIX,
)
from robot_common.data_types import (
    ActionType,
    FeatureType,
)
from robot_common.dataset.dataset_utils.typing import (
    DATASET_DTYPE_MAPPING,
    FEATURE_DTYPE_MAPPING,
)
from robot_common.data_structs import PolicyFeatureMeta
# from opentelemetry import metrics
# from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
# from opentelemetry.sdk.resources import Resource
# from opentelemetry.sdk.metrics import MeterProvider
# from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader


class DataBufferMode(str, Enum):
    DATA_COLLECTION = "data_collection"
    POLICY_ROLLOUT = "policy_rollout"
    HUMAN_IN_THE_LOOP = "human_in_the_loop"


class SingleDataRingBuffer:
    """
    Ring Buffer for single observation with fixed frequency sampling
    """

    def __init__(
        self,
        shape: tuple,
        max_length: int = 1,
        delta_indices: list = [0],
        dtype: type | str = np.float32,
        # flatten_data: bool=True,f
        # nanosecond: bool=False,
    ):
        """Initialize the observation buffer for a single observation.

        Args:
            shape (tuple): shape of single step of the observation.
            max_length (int, optional): maximum length of the buffer. Need to be set upon initialization.
            delta_indices (list, optional): relative indices of the buffer to sample from. Defaults to [0].
                This is used to sample the buffer in a more efficient way.
            dtype (np.dtype, optional): data type of the buffer. Defaults to np.float32.
        """
        self.data_buffer = np.zeros((max_length, *shape), dtype=dtype)
        self.delta_indices = np.array(delta_indices)
        self.valid_count = 0
        self.max_length = max_length
        # Use circular buffer indices
        self.head = 0  # Position of the next data to be written.

        # TODO: Reserved for stamped buffers.
        # self.timestamps = np.zeros((1, max_length), dtype=np.int64 if nanosecond else np.float32)
        # self.flatten_data = flatten_data
        # self.lock_storage = False

    def reset(self):
        # Reset the buffer to be empty by simply setting the valid_count to 0.
        self.valid_count = 0
        self.head = 0

    @property
    def is_buffer_full(self):
        # Determined by how many data have been put into the buffer.
        return self.valid_count >= self.max_length

    def put(self, data: np.ndarray):
        """Put a data of shape (*shape) into the buffer.

        Args:
            data (np.ndarray): _description_
        """
        self.data_buffer[self.head] = data
        if self.valid_count < self.max_length:
            self.valid_count += 1
        self.head = (self.head + 1) % self.max_length

    def get(self):
        """Returns a sample from the buffer.

        Returns:
            np.ndarray: [n_steps, *shape]
        """
        # Determines the indices to sample from depending on the frequency of the sensor.
        if self.valid_count == 0:
            return None

        sample_indeces = (self.head - 1 + self.delta_indices) % self.max_length
        # Note: this copy is necessary cuz we are using zero-copy.
        # As data are modified in one numpy array ring buffer,
        # the data in the buffer will be modified in-place, leadning to sent data being modified.
        sampled_obs = self.data_buffer[sample_indeces].copy().ravel()
        return sampled_obs

    def get_last(self):
        """Get the last single observation from the buffer, this is for training.

        Returns:
            np.ndarray: [*shape]
        """
        last_index = (self.head - 1) % self.max_length
        return self.data_buffer[last_index].copy()
        # return self.data_buffer[last_index]


class MultiDataRingBuffer:
    """
    Ring Buffer for multiple observations with fixed frequency sampling
    """

    def __init__(
        self,
        feature: Dict[str, Dict | PolicyFeatureMeta],
        obs_step: int,
        sample_fps: float,  # Dataset's sample frequency.
        buffer_action: bool,  # for data collection. TODO: Use DataBufferMode instead.
        redundency_step: int,
        # legacy_meta: bool = False,
        # nanosecond: bool=False, # We fix now to False.
        # Latency
        data_retrival_latency: float,  # TODO
        flatten_data: bool = False,
        optional_keys: set | None = None,
        **kwargs,
    ):
        """Shared buffer for observations.

        Args:
            feature (Dict): feature metadata dictionary.
            obs_step (int, optional): number of obs steps to sample. Defaults to 2.
            sample_fps (int, optional): sample frequency. Defaults to 15.
            buffer_action (bool, optional): whether to buffer action. Defaults to False.
            redundency_step (int, optional): number of steps to redundency. Defaults to 1.
            data_retrival_latency (float, optional): data retrival latency. Defaults to 0.
            flatten_data (bool, optional): whether to flatten the data.
                This is to save the need of flattening the data before sending it through dora.
            optional_keys (set, optional): keys that are not required for the buffer to be considered full.
                When these keys have no data, they will be filled with zeros instead of blocking.
        """
        # ========================= initialize observation buffers =========================
        # Get least frequency
        self.obs_buffers: Dict[str, SingleDataRingBuffer] = {}
        self.sample_fps: float = sample_fps
        self.obs_step: int = obs_step
        self._is_buffer_full: bool = False
        self.data_retrival_latency: float = data_retrival_latency
        self.redundency_step = redundency_step
        self.flatten_data = flatten_data
        self.optional_keys: set = optional_keys or set()

        if sample_fps == 0:
            assert obs_step == 1, "Observation step must be 1 if sample_fps is 0."

        # ========================= initialize observation buffers =========================
        # Determines if recording or deployment.
        # key_filter = (OBS_PREFIX, ACTION) if buffer_action else (OBS_PREFIX,)
        self.observation_keys = []
        self.action_keys = []

        for key, attr in feature.items():
            # if key.startswith(key_filter):
            if isinstance(attr, PolicyFeatureMeta):
                self.add_field(
                    key=key,
                    shape=attr.shape,
                    sensor_fps=attr.fps,
                    dtype=attr.dtype,
                )
            else:
                # TODO: This is for backward compatibility.
                self.add_field(
                    key=key,
                    shape=attr["shape"],
                    sensor_fps=attr["hz"],
                    dtype=attr["dtype"],
                )

    def reset(self):
        # This simplr reset the valid_count in each buffer
        # and set the head to 0.
        for obs_buffer in self.obs_buffers.values():
            obs_buffer.reset()
        self._is_buffer_full = False

    def get_unfilled_buffers(self):
        """
        Returns a list of keys for buffers that are not yet full.

        Returns:
            list[str]: List of buffer keys that are not full
        """
        return [
            key
            for key, obs_buffer in self.obs_buffers.items()
            if not obs_buffer.is_buffer_full
        ]

    @property
    def is_buffer_full(self):
        """
        Check if all required (non-optional) buffers are full.
        Optional keys (e.g. chest_camera) are excluded from this check,
        so the pipeline can proceed even if those sensors are unavailable.
        """
        if self._is_buffer_full is False:
            for key, obs_buffer in self.obs_buffers.items():
                if key in self.optional_keys:
                    continue
                if not obs_buffer.is_buffer_full:
                    print(f"[data_ring_buffer] {key} is not full.")
                    return False
            self._is_buffer_full = all(
                obs_buffer.is_buffer_full
                for key, obs_buffer in self.obs_buffers.items()
                if key not in self.optional_keys
            )
        return self._is_buffer_full
    
    
    @property
    def is_observation_full(self):
        """
        Check if all observation buffers are full.
        """
        return all([obs_buffer.is_buffer_full for key, obs_buffer in self.obs_buffers.items() if key.startswith(OBS_PREFIX)])

    def buffer_warmup(self):
        """
        Wait for all buffers to be full.
        """
        while not self.is_buffer_full:
            pass
        return True

    def get(self):
        """Get the all of the observations from the buffer.

        Returns:
            Dict[str, np.ndarray]: The observation dictionary.
        """
        return {key: obs_buffer.get() for key, obs_buffer in self.obs_buffers.items()}

    def get_observation(self):
        """
        Get the observation from the buffer.
        """
        return {key: self.obs_buffers[key].get() for key in self.observation_keys if self.obs_buffers[key].valid_count > 0}

    def get_action(self):
        """
        Get the action from the buffer.
        """
        return {key: self.obs_buffers[key].get() for key in self.action_keys}

    def get_last(self):
        """
        Get the last observation and actions from the buffer.
        """
        return {
            key: obs_buffer.get_last() for key, obs_buffer in self.obs_buffers.items()
        }

    def get_last_observation(self):
        """
        Get the last observation from the buffer.
        """
        return {
            key: obs_buffer.get_last()
            for key, obs_buffer in self.obs_buffers.items()
            if key.startswith(OBS_PREFIX)
        }

    def get_last_action(self):
        """
        Get the last action from the buffer.
        """
        return {
            key: obs_buffer.get_last()
            for key, obs_buffer in self.obs_buffers.items()
            if key.startswith(ACTION)
        }

    def put(self, key, value):
        """
        Put the observation into the buffer.
        """
        self.obs_buffers[key].put(value)

    def add_field(
        self,
        key: str,
        shape: tuple,
        sensor_fps: float,
        dtype: type | str = "float32",
    ):
        if key in self.obs_buffers:
            raise ValueError(f"Field {key} already exists in the buffer.")
        if key.startswith(OBS_PREFIX):
            self.observation_keys.append(key)
        elif key.startswith(ACTION):
            self.action_keys.append(key)
        shape = tuple(shape)
        # Make sure that the buffer have enough observation steps to sample.
        # Also take into account the data retrival latency so that when retriving data,
        # the retrived part is not modified by other processes.
        if self.sample_fps == 0:
            sample_indices_interval = 1
        else:
            sample_indices_interval = np.round(sensor_fps / self.sample_fps, decimals=0)
        this_buffer_length = (
            sample_indices_interval * (self.obs_step - 1)
            + 1
            + np.round(self.data_retrival_latency * sensor_fps, decimals=0)
            + self.redundency_step
        )
        this_buffer_length = int(this_buffer_length)
        # TODO: check if this is correct. this take care of the latency.

        if isinstance(dtype, FeatureType):
            dtype = FEATURE_DTYPE_MAPPING.get(dtype)
            if dtype is None:
                raise ValueError(f"[data_ring_buffer] Invalid dtype: {dtype}.")
        elif isinstance(dtype, ActionType):
            dtype = np.float32
        elif isinstance(dtype, str):
            dtype = DATASET_DTYPE_MAPPING.get(dtype)
        else:
            raise ValueError(f"[data_ring_buffer] Invalid dtype: {dtype}.")
        # Prepare delta indices like LeRobot's way of sampling from buffer.
        # This determines the index step for sampling, which is more efficient.
        delta_indices = [
            int(i * sample_indices_interval) for i in range(-self.obs_step + 1, 1)
        ]  # [-]
        # print("Delta indices: ", delta_indices)
        if self.flatten_data:
            sensor_shape = (int(np.prod(shape)),)
        self.obs_buffers[key] = SingleDataRingBuffer(
            shape=sensor_shape,
            max_length=this_buffer_length,
            delta_indices=delta_indices,
            dtype=dtype,
            # flatten_data=flatten_data
        )
        #print(f"[data_ring_buffer] Added {key}. shape: {sensor_shape}, dtype: {dtype}.")

    def delete_field(self, key):
        if key in self.obs_buffers:
            del self.obs_buffers[key]
            if key.startswith(OBS_PREFIX):
                self.observation_keys.remove(key)
            elif key.startswith(ACTION):
                self.action_keys.remove(key)
        else:
            raise ValueError(f"Field {key} not found in the buffer.")
        return


class MultiDataRingBufferWithTimeStamps(MultiDataRingBuffer):
    """
    MultiObsRingBuffer with timestamps for remote recording which might have synchronization issue.
    """

    def __init__(
        self,
        feature: Dict[str, Dict],
        obs_step: int,
        sample_fps: float,
        buffer_action: bool,
        redundency_step: int,
        **kwargs,
    ):
        super().__init__(
            feature, obs_step, sample_fps, buffer_action, redundency_step, **kwargs
        )

        # setup otlp exporter
        resource = Resource(attributes={"service.name": "obs_buffer"})  # noqa: F821

        otlp_exporter = OTLPMetricExporter(  # noqa: F821
            endpoint="http://localhost:4317", insecure=True
        )
        provider = MeterProvider(  # noqa: F821
            [PeriodicExportingMetricReader(otlp_exporter, export_interval_millis=1000)],  # noqa: F821
            resource=resource,
        )

        metrics.set_meter_provider(provider)  # noqa: F821

        # init
        self.buffer_timestamps: Dict[str, int] = {}
        self.meter = metrics.get_meter("obs_buffer.meter")  # noqa: F821
        # self.timestamp_histogram = self.meter.create_histogram(
        #     "obs_buffer.timestamp",
        #     description="The timestamp of the observation buffer",
        #     unit="us",
        # )
        self.timestamp_mean = self.meter.create_gauge(
            "obs_buffer.timestamp.mean",
            description="The mean of the timestamp of the observation buffer",
            unit="us",
        )
        self.timestamp_std_dev = self.meter.create_gauge(
            "obs_buffer.timestamp.std_dev",
            description="The standard deviation of the timestamp of the observation buffer",
            unit="us",
        )

    def put(self, key, value, timestamp: int | None = None):
        super().put(key, value)
        if timestamp is not None:
            self.buffer_timestamps[key] = timestamp

    def _report_metrics(self, starts_with: str | None = None):
        """
        Report metrics for the buffer.

        Args:
            starts_with (str | None, optional): The prefix of the keys to report metrics for. Defaults to None.
        """
        if starts_with is None:
            keys = self.buffer_timestamps.keys()
        else:
            keys = [
                key
                for key in self.buffer_timestamps.keys()
                if key.startswith(starts_with)
            ]

        values: list[int] = [self.buffer_timestamps[key] for key in keys]
        # print(f"Reporting metrics for {keys}")
        std_dev = np.std(values)
        #print(f"std: {std_dev} us")

        # TODO (Zhexin): only warning for now, what should we do?
        if std_dev > 30000:
            logger.warning(f"Data timestamp deviation is too high: {std_dev / 1000} ms")
        # self.timestamp_histogram.record(values)
        self.timestamp_mean.set(np.mean(values))
        self.timestamp_std_dev.set(np.std(values))

        # clear the buffer timestamps
        self.buffer_timestamps = {}

    def get(self):
        self._report_metrics()
        return super().get()

    def get_last(self):
        self._report_metrics()
        return super().get_last()

    def get_last_observation(self):
        self._report_metrics(starts_with=OBS_PREFIX)
        return super().get_last_observation()

    def get_last_action(self):
        self._report_metrics(starts_with=ACTION)
        return super().get_last_action()


if __name__ == "__main__":
    pass
