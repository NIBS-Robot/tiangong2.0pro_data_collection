"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-24 19:45:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-01 13:22:22
FilePath: /rndcode/projects/robot_data_collection/umi/utils/time_aligned_buffer.py
Description: Thread-safe time-aligned buffer for multi-frequency data synchronization
"""

from __future__ import annotations

import numpy as np
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
from loguru import logger
from concurrent.futures import ThreadPoolExecutor, as_completed


@dataclass
class DataStream:
    """Represents a single data stream with timestamps"""

    name: str
    timestamps: List[float] = field(default_factory=list)
    values: List[Any] = field(default_factory=list)
    fps: Optional[float] = None
    lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def add_sample(self, timestamp: float, value: Any):
        """Thread-safe add sample"""
        with self.lock:
            self.timestamps.append(timestamp)
            self.values.append(value)

    def get_data(self) -> Tuple[np.ndarray, List[Any]]:
        """Get timestamps and values as arrays"""
        with self.lock:
            return np.array(self.timestamps), self.values.copy()

    def __len__(self):
        return len(self.timestamps)


class TimeAlignedBuffer:
    """
    Thread-safe buffer for aligning multi-frequency data streams.

    Features:
    - Accepts data streams at different frequencies
    - Aligns all streams to a common timeline using interpolation
    - Thread-safe concurrent writes
    - Supports both scalar and array data

    Example:
        buffer = TimeAlignedBuffer(target_fps=30)

        # Add data from different sources
        buffer.add_stream("action", fps=50)
        buffer.add_sample("action", timestamp=0.02, value=[1,2,3])

        buffer.add_stream("gripper", fps=30)
        buffer.add_sample("gripper", timestamp=0.033, value=0.5)

        # Align all streams to target FPS
        aligned_data = buffer.align_all()
    """

    def __init__(
        self,
        target_fps: float = 30.0,
        tolerance_s: float = 0.02,
        interpolation_method: str = "linear",
    ):
        """
        Initialize TimeAlignedBuffer

        Args:
            target_fps: Target FPS for aligned output
            tolerance_s: Timestamp matching tolerance in seconds
            interpolation_method: 'linear', 'nearest', or 'cubic'
        """
        self.target_fps = target_fps
        self.tolerance_s = tolerance_s
        self.interpolation_method = interpolation_method

        # Data streams
        self.streams: Dict[str, DataStream] = {}
        self.lock = threading.Lock()

        # Metadata
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    def add_stream(self, name: str, fps: Optional[float] = None):
        """
        Register a new data stream

        Args:
            name: Stream name (e.g., "action_left", "gripper_right")
            fps: Nominal FPS of this stream (optional)
        """
        with self.lock:
            if name in self.streams:
                logger.warning(f"Stream '{name}' already exists, will be overwritten")
            self.streams[name] = DataStream(name=name, fps=fps)
            logger.debug(f"Added stream '{name}' with fps={fps}")

    def add_sample(self, stream_name: str, timestamp: float, value: Any):
        """
        Add a data sample to a stream (thread-safe)

        Args:
            stream_name: Name of the stream
            timestamp: Timestamp in seconds
            value: Data value (scalar or array)
        """
        if stream_name not in self.streams:
            logger.warning(f"Stream '{stream_name}' not registered, auto-creating")
            self.add_stream(stream_name)

        self.streams[stream_name].add_sample(timestamp, value)

        # Update time bounds
        with self.lock:
            if self.start_time is None or timestamp < self.start_time:
                self.start_time = timestamp
            if self.end_time is None or timestamp > self.end_time:
                self.end_time = timestamp

    def add_batch(self, stream_name: str, timestamps: List[float], values: List[Any]):
        """
        Add multiple samples at once

        Args:
            stream_name: Name of the stream
            timestamps: List of timestamps
            values: List of values
        """
        if len(timestamps) != len(values):
            raise ValueError("Timestamps and values must have same length")

        for ts, val in zip(timestamps, values):
            self.add_sample(stream_name, ts, val)

    def get_stream_info(self) -> Dict[str, Dict]:
        """Get information about all streams"""
        info = {}
        for name, stream in self.streams.items():
            timestamps, _ = stream.get_data()
            if len(timestamps) > 0:
                info[name] = {
                    "count": len(timestamps),
                    "start": float(timestamps[0]),
                    "end": float(timestamps[-1]),
                    "duration": float(timestamps[-1] - timestamps[0]),
                    "nominal_fps": stream.fps,
                    "actual_fps": len(timestamps) / (timestamps[-1] - timestamps[0])
                    if len(timestamps) > 1
                    else 0,
                }
        return info

    def align_all(
        self, num_workers: int = 4
    ) -> Dict[str, Tuple[np.ndarray, List[Any]]]:
        """
        Align all streams to common timeline at target FPS

        Args:
            num_workers: Number of threads for parallel alignment

        Returns:
            Dictionary mapping stream names to (timestamps, values)
        """
        if not self.streams:
            logger.warning("No streams to align")
            return {}

        # Calculate common timeline
        if self.start_time is None or self.end_time is None:
            logger.error("No data in buffer")
            return {}

        duration = self.end_time - self.start_time
        num_frames = int(duration * self.target_fps)

        # Generate target timestamps
        target_timestamps = np.linspace(self.start_time, self.end_time, num_frames)

        logger.info(
            f"Aligning {len(self.streams)} streams: "
            f"duration={duration:.2f}s, target_fps={self.target_fps}, "
            f"frames={num_frames}"
        )

        # Align each stream in parallel
        aligned_data = {}

        if num_workers > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(
                        self._align_stream, stream_name, target_timestamps
                    ): stream_name
                    for stream_name in self.streams
                }

                for future in as_completed(futures):
                    stream_name = futures[future]
                    try:
                        aligned_values = future.result()
                        aligned_data[stream_name] = (target_timestamps, aligned_values)
                    except Exception as e:
                        logger.error(f"Failed to align stream '{stream_name}': {e}")
        else:
            # Single-threaded alignment
            for stream_name in self.streams:
                aligned_values = self._align_stream(stream_name, target_timestamps)
                aligned_data[stream_name] = (target_timestamps, aligned_values)

        return aligned_data

    def _align_stream(
        self, stream_name: str, target_timestamps: np.ndarray
    ) -> List[Any]:
        """
        Align a single stream to target timestamps

        Args:
            stream_name: Name of stream to align
            target_timestamps: Target timestamps

        Returns:
            Aligned values
        """
        stream = self.streams[stream_name]
        source_timestamps, source_values = stream.get_data()

        if len(source_timestamps) == 0:
            logger.warning(f"Stream '{stream_name}' has no data")
            return [None] * len(target_timestamps)

        # Check data type
        first_value = source_values[0]
        is_array = isinstance(first_value, (list, np.ndarray))

        if is_array:
            # Interpolate array data element-wise
            aligned_values = self._interpolate_array_data(
                source_timestamps, source_values, target_timestamps
            )
        else:
            # Interpolate scalar data
            aligned_values = self._interpolate_scalar_data(
                source_timestamps, source_values, target_timestamps
            )

        logger.debug(
            f"Aligned '{stream_name}': {len(source_values)} → {len(aligned_values)} frames"
        )

        return aligned_values

    def _interpolate_scalar_data(
        self, source_ts: np.ndarray, source_values: List[float], target_ts: np.ndarray
    ) -> List[float]:
        """Interpolate scalar data"""
        # Check if data is string type
        if source_values and isinstance(source_values[0], str):
            # For string data, just forward fill (use first value)
            logger.debug(
                f"String data detected, using forward fill instead of interpolation"
            )
            return [source_values[0]] * len(target_ts)

        try:
            source_array = np.array(source_values, dtype=np.float32)
        except (ValueError, TypeError) as e:
            logger.warning(f"Cannot convert to numeric array: {e}, using forward fill")
            return [source_values[0]] * len(target_ts)

        if self.interpolation_method == "linear":
            interpolated = np.interp(target_ts, source_ts, source_array)
        elif self.interpolation_method == "nearest":
            # Find nearest neighbor
            indices = np.searchsorted(source_ts, target_ts)
            indices = np.clip(indices, 0, len(source_ts) - 1)
            interpolated = source_array[indices]
        else:
            raise ValueError(
                f"Unknown interpolation method: {self.interpolation_method}"
            )

        return interpolated.tolist()

    def _interpolate_array_data(
        self, source_ts: np.ndarray, source_values: List, target_ts: np.ndarray
    ) -> List:
        """Interpolate array data element-wise"""
        # Convert to numpy array
        source_array = np.array(
            [list(v) if isinstance(v, (list, tuple)) else v for v in source_values],
            dtype=np.float32,
        )

        # Interpolate each dimension
        num_dims = source_array.shape[1]
        interpolated_array = np.zeros((len(target_ts), num_dims), dtype=np.float32)

        for dim in range(num_dims):
            if self.interpolation_method == "linear":
                interpolated_array[:, dim] = np.interp(
                    target_ts, source_ts, source_array[:, dim]
                )
            elif self.interpolation_method == "nearest":
                indices = np.searchsorted(source_ts, target_ts)
                indices = np.clip(indices, 0, len(source_ts) - 1)
                interpolated_array[:, dim] = source_array[indices, dim]

        # Convert back to list of lists
        return [row.tolist() for row in interpolated_array]

    def clear(self):
        """Clear all data"""
        with self.lock:
            self.streams.clear()
            self.start_time = None
            self.end_time = None
        logger.debug("Buffer cleared")

    def __repr__(self):
        stream_info = ", ".join(
            [f"{name}({len(stream)})" for name, stream in self.streams.items()]
        )
        return (
            f"TimeAlignedBuffer(target_fps={self.target_fps}, streams=[{stream_info}])"
        )


if __name__ == "__main__":
    # Example usage
    buffer = TimeAlignedBuffer(target_fps=30)

    # Simulate action data at 50Hz
    buffer.add_stream("action", fps=50)
    for i in range(100):
        ts = i * 0.02  # 50Hz
        value = [ts * 10, ts * 20, ts * 30]  # XYZ
        buffer.add_sample("action", ts, value)

    # Simulate gripper data at 30Hz
    buffer.add_stream("gripper", fps=30)
    for i in range(60):
        ts = i * 0.033  # 30Hz
        value = np.sin(ts)  # Scalar value
        buffer.add_sample("gripper", ts, value)

    # Print stream info
    print("Stream Info:")
    for name, info in buffer.get_stream_info().items():
        print(f"  {name}: {info}")

    # Align all streams
    aligned = buffer.align_all(num_workers=2)

    print("\nAligned Data:")
    for name, (timestamps, values) in aligned.items():
        print(f"  {name}: {len(timestamps)} frames")
        print(f"    First timestamp: {timestamps[0]:.3f}")
        print(f"    Last timestamp: {timestamps[-1]:.3f}")
        print(f"    First value: {values[0]}")
