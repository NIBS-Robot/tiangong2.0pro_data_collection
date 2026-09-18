"""
Author: Adapted from LeRobot
Date: 2025-01-14 15:47:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-03 17:51:16
FilePath: /rndcode/projects/robot_common/dataset/dataset_utils/video_utils.py
Description:

"""

import cv2
# import decord
import gc
import importlib
import io
import json
import logging
import subprocess
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
import numpy as np
import pyarrow as pa
import torch
import torchvision
from datasets.features.features import register_feature
from PIL import Image
from threading import Lock
import fsspec
# import skvideo.io
from collections import OrderedDict


def get_frames_by_indices(
    video_path: str,
    indices: list[int] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    to_tensor: bool = True,
) -> torch.Tensor:
    if video_backend == "decord":
    #     vr = decord.VideoReader(video_path, **video_backend_kwargs)
    #     frames = vr.get_batch(indices)
    #     # logging.info(f"frames.shape: {frames.shape}")
    #     # print(type(frames))
    #     np_frames = frames.asnumpy()
    #     if to_tensor:
    #         return torch.from_numpy(np_frames).permute(0, 3, 1, 2).contiguous()
    #     else:
    #         return np_frames
    # elif video_backend == "opencv":
        frames = []
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        if to_tensor:
            frames = torch.tensor(frames).permute(0, 3, 1, 2).contiguous()
        else:
            frames = frames
        return frames
    else:
        raise NotImplementedError


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    """Get frames from a video at specified timestamps.
    Args:
        video_path (str): Path to the video file.
        timestamps (list[int] | np.ndarray): Timestamps to retrieve frames for, in seconds.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
    Returns:
        np.ndarray: Frames at the specified timestamps.
    """
    if video_backend == "decord":
        vr = decord.VideoReader(video_path, **video_backend_kwargs)

        num_frames = len(vr)
        # Retrieve the timestamps for each frame in the video
        frame_ts: np.ndarray = vr.get_frame_timestamp(range(num_frames))
        # Map each requested timestamp to the closest frame index
        # Only take the first element of the frame_ts array which corresponds to start_seconds
        indices = np.abs(frame_ts[:, :1] - timestamps).argmin(axis=0)
        frames = vr.get_batch(indices)
        return frames
    elif video_backend == "opencv":
        # Open the video file
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        # Retrieve the total number of frames
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Calculate timestamps for each frame
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_ts = np.arange(num_frames) / fps
        frame_ts = frame_ts[
            :, np.newaxis
        ]  # Reshape to (num_frames, 1) for broadcasting
        # Map each requested timestamp to the closest frame index
        indices = np.abs(frame_ts - timestamps).argmin(axis=0)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = torch.tensor(frames)
        return frames
    elif video_backend == "torchvision_av":
        # set backend
        torchvision.set_video_backend("pyav")
        # set a video stream reader
        reader = torchvision.io.VideoReader(video_path, "video")
        # set the first and last requested timestamps
        # Note: previous timestamps are usually loaded, since we need to access the previous key frame
        first_ts = timestamps[0]
        last_ts = timestamps[-1]
        # access closest key frame of the first requested frame
        # Note: closest key frame timestamp is usally smaller than `first_ts` (e.g. key frame can be the first frame of the video)
        # for details on what `seek` is doing see: https://pyav.basswood-io.com/docs/stable/api/container.html?highlight=inputcontainer#av.container.InputContainer.seek
        reader.seek(first_ts, keyframes_only=True)
        # load all frames until last requested frame
        loaded_frames = []
        loaded_ts = []
        for frame in reader:
            current_ts = frame["pts"]
            loaded_frames.append(frame["data"])
            loaded_ts.append(current_ts)
            if current_ts >= last_ts:
                break
            if len(loaded_frames) >= len(timestamps):
                break
        reader.container.close()
        reader = None
        return torch.stack(loaded_frames)
        # frames = np.array(loaded_frames)
        # return frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError


def decode_all_video_frames_torchvision(
    video_path: Path | str,
    backend: str = "pyav",
):
    """Decodes all video frames from a video file.
    returns a torch.Tensor of shape (num_frames, height, width, channels)
    in uint8 format [0, 255] - to save memory.

    Args:
        video_path (Path | str): Path to the video file.
        backend (str, optional): Backend to use for decoding. Defaults to "pyav".

    Returns:
        _type_: _description_
    """
    video_path = str(video_path)
    # set backend
    # keyframes_only = False
    torchvision.set_video_backend(backend)
    # if backend == "pyav":
    #     keyframes_only = True  # pyav doesnt support accuracte seek

    # set a video stream reader
    # TODO(rcadene): also load audio stream at the same time
    frames = []
    reader = torchvision.io.VideoReader(video_path, "video")
    for frame in reader:
        frames.append(frame["data"])
    frames = torch.stack(frames)
    return frames


def decode_all_video_frames_torchcodec(
    video_path: Path | str,
    device: str = "cuda",
):
    """Decodes all video frames from a video file using torchcodec.
    returns a torch.Tensor of shape (num_frames, channels, height, width)
    in float32 format [0, 1].

    Args:
        video_path (Path | str): Path to the video file.
        device (str, optional): Device to decode on. Defaults to "cuda".

    Returns:
        torch.Tensor: Video frames tensor
    """
    if importlib.util.find_spec("torchcodec"):
        from torchcodec.decoders import VideoDecoder
    else:
        raise ImportError("torchcodec is required but not available.")

    # Initialize decoder
    decoder = VideoDecoder(video_path, device=device, seek_mode="approximate")

    # Get metadata for frame information
    metadata = decoder.metadata
    num_frames = metadata.num_frames

    # Get all frames by index
    frames_batch = decoder.get_frames_at(indices=list(range(num_frames)))

    # Stack frames and normalize
    frames = frames_batch.data
    frames = frames.float() / 255.0  # Convert to float32 [0,1] range

    return frames


# def decode_all_video_frames_skvideo(
#     video_path: Path | str,
#     grayscale: bool = False,
# ):
#     """Decodes all video frames from a video file.
#     returns a torch.Tensor of shape (num_frames, height, width, channels)
#     in uint8 format [0, 255] - to save memory.

#     Args:
#         video_path (Path | str): Path to the video file.
#         backend (str, optional): Backend to use for decoding. Defaults to "pyav".

#     Returns:
#         _type_: _description_
#     """
#     video_path = str(video_path)
#     frames = skvideo.io.vread(video_path)
#     # print(frames.dtype)
#     # Frames
#     if grayscale:
#         frames = np.mean(frames.astype(np.float32), axis=-1, keepdims=True)
#         frames = frames.astype(np.uint8)
#     return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def decode_video_frames_torchvision(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str = "pyav",
    log_loaded_timestamps: bool = False,
    storage_options: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Loads frames associated to the requested timestamps of a video

    The backend can be either "pyav" (default) or "video_reader".
    "video_reader" requires installing torchvision from source, see:
    https://github.com/pytorch/vision/blob/main/torchvision/csrc/io/decoder/gpu/README.rst
    (note that you need to compile against ffmpeg<4.3)

    While both use cpu, "video_reader" is supposedly faster than "pyav" but requires additional setup.
    For more info on video decoding, see `benchmark/video/README.md`

    See torchvision doc for more info on these two backends:
    https://pytorch.org/vision/0.18/index.html?highlight=backend#torchvision.set_video_backend

    Note: Video benefits from inter-frame compression. Instead of storing every frame individually,
    the encoder stores a reference frame (or a key frame) and subsequent frames as differences relative to
    that key frame. As a consequence, to access a requested frame, we need to load the preceding key frame,
    and all subsequent frames until reaching the requested frame. The number of key frames in a video
    can be adjusted during encoding to take into account decoding time and video size in bytes.

    Supports HuggingFace paths (hf://) via fsspec when backend="pyav".
    """
    video_path_str = str(video_path)

    # set backend
    keyframes_only = False
    torchvision.set_video_backend(backend)
    if backend == "pyav":
        keyframes_only = True  # pyav doesnt support accuracte seek

    # Check if this is a HuggingFace path and handle it with fsspec
    is_huggingface = video_path_str.startswith('hf://')
    container = None
    file_handle = None

    if is_huggingface and backend == "pyav":
        # Use PyAV directly with fsspec for HuggingFace paths
        import av

        # Get HuggingFace token
        hf_token = True  # Use default HF_TOKEN env var
        if storage_options:
            hf_token = storage_options.get('token', True)

        # Strip hf:// prefix for fsspec
        hf_path = video_path_str.replace('hf://', '')

        # Open file using fsspec
        hf_fs = fsspec.filesystem('hf', token=hf_token)
        file_handle = hf_fs.open(hf_path, 'rb')

        # Open with PyAV directly (av.open supports file-like objects)
        container = av.open(file_handle, metadata_errors="ignore")

        # Get video stream
        video_stream = container.streams.video[0]
    else:
        # For local paths, use torchvision.io.VideoReader
        # set a video stream reader
        # TODO(rcadene): also load audio stream at the same time
        reader = torchvision.io.VideoReader(video_path_str, "video")

    # set the first and last requested timestamps
    # Note: previous timestamps are usually loaded, since we need to access the previous key frame
    first_ts = timestamps[0]
    last_ts = timestamps[-1]
    #print(f"first_ts: {first_ts}, last_ts: {last_ts}")
    # load all frames until last requested frame
    loaded_frames = []
    loaded_ts = []

    try:
        if is_huggingface and backend == "pyav":
            # Use PyAV container directly for HuggingFace paths
            import av

            # Seek to the first timestamp (in AV_TIME_BASE units)
            # AV_TIME_BASE is 1000000 (1 microsecond precision)
            first_ts = max(first_ts, 0.0)
            seek_target = int(first_ts /video_stream.time_base)
            container.seek(seek_target, stream=video_stream)

            # Decode frames
            frame_count = 0
            for frame in container.decode(video=0):
                current_ts = float(frame.pts * frame.time_base) if frame.pts is not None else None

                if current_ts is None:
                    print(f"Warning: Frame {frame_count} has no PTS, skipping")
                    frame_count += 1
                    continue

                # Skip frames that are too early (before first_ts with some buffer)
                if current_ts < first_ts - 1.0:
                    frame_count += 1
                    continue

                if log_loaded_timestamps:
                    logging.info(f"frame loaded at timestamp={current_ts:.4f}")

                # Convert frame to tensor (CHW format, RGB)
                frame_tensor = torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2, 0, 1)
                loaded_frames.append(frame_tensor)
                loaded_ts.append(current_ts)
                frame_count += 1

                if current_ts >= last_ts:
                    #print(f"current_ts: {current_ts}, last_ts: {last_ts}")
                    break

            #print(f"Loaded {len(loaded_frames)} frames from HuggingFace video (processed {frame_count} total frames)")

        else:
            # Use torchvision VideoReader for local paths
            # access closest key frame of the first requested frame
            # Note: closest key frame timestamp is usally smaller than `first_ts` (e.g. key frame can be the first frame of the video)
            # for details on what `seek` is doing see: https://pyav.basswood-io.com/docs/stable/api/container.html?highlight=inputcontainer#av.container.InputContainer.seek
            reader.seek(first_ts, keyframes_only=keyframes_only)

            for frame in reader:
                current_ts = frame["pts"]
                if log_loaded_timestamps:
                    logging.info(f"frame loaded at timestamp={current_ts:.4f}")
                loaded_frames.append(frame["data"])
                loaded_ts.append(current_ts)
                if current_ts >= last_ts:
                    break

    except Exception as e:
        print(f"Error loading video frames for {video_path_str}: {e}")
        print(
            "Please delete the video file and re-run the dataset.consolidate() function."
        )
        raise e
    finally:
        # Always cleanup resources, even if an exception occurred
        if is_huggingface and backend == "pyav":
            if container is not None:
                try:
                    # Explicitly close all streams to release codec contexts
                    for stream in container.streams:
                        try:
                            stream.codec_context.close()
                        except:
                            pass
                    container.close()
                except:
                    pass
            if file_handle is not None:
                try:
                    file_handle.close()
                except:
                    pass
        else:
            if backend == "pyav" and reader is not None:
                try:
                    reader.container.close()
                except:
                    pass
            reader = None

        # Force garbage collection to free C-level PyAV buffers immediately
        gc.collect()

    query_ts = torch.tensor(timestamps)
    loaded_ts = torch.tensor(loaded_ts)

    # compute distances between each query timestamp and timestamps of all loaded frames
    # print(f"query_ts shape: {query_ts.shape}")
    # print(f"loaded_ts shape: {loaded_ts.shape}")
    dist = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    min_, argmin_ = dist.min(1)

    is_within_tol = min_ < tolerance_s
    try:
        assert is_within_tol.all(), (
            f"One or several query timestamps unexpectedly violate the tolerance ({min_[~is_within_tol]} > {tolerance_s})."
            "It means that the closest frame that can be loaded from the video is too far away in time."
            "This might be due to synchronization issues with timestamps during data collection."
            "To be safe, we advise to ignore this item during training."
            f"\nqueried timestamps: {query_ts}"
            f"\nloaded timestamps: {loaded_ts}"
            f"\nvideo: {video_path}"
            f"\nbackend: {backend}"
        )
    except AssertionError as exc:
        print(
            f"Video query error: {exc}, query_ts: {query_ts}, loaded_ts: {loaded_ts}, tolerance_s: {tolerance_s}"
        )
        # return None

    # get closest frames to the query timestamps
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]

    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    # convert to the pytorch format which is float32 in [0,1] range (and channel first)
    closest_frames = closest_frames.type(torch.float32) / 255

    assert len(timestamps) == len(closest_frames)
    return closest_frames


class VideoDecoderCache:
    """Thread-safe cache for video decoders to avoid expensive re-initialization.

    This caches decord VideoReader instances and their associated file handles to avoid
    re-opening the same video files repeatedly, which is especially important for remote
    files (e.g., LakeFS) where opening connections is expensive.
    """

    def __init__(self, storage_options: dict[str, Any] | None = None):
        self._storage_options = storage_options or {}
        self._cache: dict[str, tuple[Any, Any]] = {}  # {video_path: (VideoReader, file_handle)}
        self._lock = Lock()

    def get_video_reader(self, video_path: str, ctx) -> Any:
        """Get a cached VideoReader or create a new one.

        Args:
            video_path: Path to the video file (can be lakefs:// URL)
            ctx: Decord context (cpu or gpu)

        Returns:
            VideoReader instance (cached or newly created)
        """
        if importlib.util.find_spec("decord"):
            from decord import VideoReader
        else:
            raise ImportError("decord is required but not available.")

        video_path_str = str(video_path)

        with self._lock:
            if video_path_str not in self._cache:
                # Check if this is a LakeFS path
                is_lakefs = video_path_str.startswith('lakefs://')
                is_huggingface = video_path_str.startswith('hf://')

                if is_lakefs and self._storage_options:
                    # For LakeFS paths, use LakeFSIOWrapper
                    from robot_common.utils.lakefs_utils import LakeFSIOWrapper, LakeFSManager

                    # Parse lakefs path
                    repository, branch, file_path = LakeFSManager.parse_lakefs_path(video_path_str)
                    lakefs_path = f"{repository}/{branch}/{file_path}"

                    # Get lakefs filesystem
                    lakefs_fs = fsspec.filesystem('lakefs', **self._storage_options)

                    # Open the file and wrap it
                    file_handle = lakefs_fs.open(lakefs_path, 'rb')
                    wrapped_reader = LakeFSIOWrapper(file_handle)

                    # Create VideoReader from wrapped file handle
                    vr = VideoReader(wrapped_reader, ctx=ctx)

                    # Cache both the VideoReader and the file handle
                    self._cache[video_path_str] = (vr, file_handle)
                elif is_huggingface:
                    # For HuggingFace paths, use HFIOWrapper
                    # Get HuggingFace token from storage_options or use default auth
                    hf_token = None
                    if self._storage_options:
                        hf_token = self._storage_options.get('token', True)
                    else:
                        hf_token = True  # Use default HF_TOKEN env var

                    # Strip the hf:// prefix for fsspec
                    # hf://datasets/... -> datasets/...
                    hf_path = video_path_str.replace('hf://', '')

                    # Open file using fsspec with HuggingFace filesystem
                    hf_fs = fsspec.filesystem('hf', token=hf_token)
                    file_handle = hf_fs.open(hf_path, 'rb')

                    # Wrap the file handle
                    wrapped_reader = HFIOWrapper(file_handle)

                    # Create VideoReader from wrapped file handle
                    vr = VideoReader(wrapped_reader, ctx=ctx)

                    # Cache both the VideoReader and the file handle
                    self._cache[video_path_str] = (vr, file_handle)
                else:
                    # For local paths, use direct path (no file handle to cache)
                    vr = VideoReader(video_path_str, ctx=ctx)
                    self._cache[video_path_str] = (vr, None)

            return self._cache[video_path_str][0]

    def clear(self):
        """Clear the cache and close file handles."""
        with self._lock:
            for vr, file_handle in self._cache.values():
                if file_handle is not None:
                    file_handle.close()
            self._cache.clear()

    def size(self) -> int:
        """Return the number of cached decoders."""
        with self._lock:
            return len(self._cache)


_default_decoder_cache = None

def decode_video_frames_decord(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    device: str = "gpu",
    gpu_id: int = 0,
    log_loaded_timestamps: bool = False,
    storage_options: dict[str, Any] | None = None,
    decoder_cache: VideoDecoderCache | None = None,
) -> torch.Tensor:
    """Load frames associated with the requested timestamps of a video using decord.

    Args:
        video_path (Path | str): Path to the video file. Can be local path or lakefs:// URL.
        timestamps (list[float]): List of timestamps to load.
        tolerance_s (float): Tolerance for the timestamps.
        device (str, optional): Device to decode on. Can be 'cpu' or 'gpu'. Defaults to "cpu".
        gpu_id (int, optional): GPU device id to use if device='gpu'. Defaults to 0.
        log_loaded_timestamps (bool, optional): Whether to log the loaded timestamps. Defaults to False.
        storage_options (dict, optional): Storage options for remote filesystems (e.g., LakeFS credentials).
        decoder_cache (VideoDecoderCache, optional): Cache for VideoReader instances. If None, uses default cache.

    Returns:
        torch.Tensor: Tensor of loaded frames in float32 format [0,1] range
    """
    global _default_decoder_cache

    if importlib.util.find_spec("decord"):
        from decord import VideoReader, cpu, gpu
    else:
        raise ImportError("decord is required but not available.")

    # Set decord context based on device
    if device.lower() == "cpu":
        ctx = cpu(0)
    elif device.lower() == "gpu":
        ctx = gpu(gpu_id)
    else:
        raise ValueError(f"Unknown device {device}. Must be either 'cpu' or 'gpu'")

    # Initialize decoder cache if needed
    if decoder_cache is None:
        if _default_decoder_cache is None:
            _default_decoder_cache = VideoDecoderCache(storage_options=storage_options)
        decoder_cache = _default_decoder_cache

    # Get cached VideoReader or create new one
    video_path_str = str(video_path)
    try:
        vr = decoder_cache.get_video_reader(video_path_str, ctx)
    except Exception as e:
        raise RuntimeError(f"Failed to load video {video_path} with error: {str(e)}")

    # Get total number of frames
    num_frames = len(vr)

    # Get timestamps for all frames - returns (N,2) array of (start_time, end_time)
    frame_ts = vr.get_frame_timestamp(range(num_frames))
    loaded_ts = []

    # Find closest frame indices for requested timestamps
    indices = []
    for ts in timestamps:
        # Calculate middle point of each frame's timestamp
        frame_mid_ts = (frame_ts[:, 0] + frame_ts[:, 1]) / 2
        # Find index of frame with closest timestamp
        dist = np.abs(frame_mid_ts - ts)
        idx = int(np.argmin(dist))  # Convert to int for indexing
        min_dist = float(dist[idx])  # Convert to float for comparison

        if min_dist > tolerance_s:
            raise ValueError(
                f"One or several query timestamps unexpectedly violate the tolerance ({min_dist} > {tolerance_s})."
                "It means that the closest frame that can be loaded from the video is too far away in time."
                "This might be due to synchronization issues with timestamps during data collection."
                "To be safe, we advise to ignore this item during training."
                f"\nqueried timestamp: {ts}"
                f"\nclosest frame time range: [{frame_ts[idx, 0]:.4f}, {frame_ts[idx, 1]:.4f}]"
                f"\nvideo: {video_path}"
            )

        indices.append(idx)
        loaded_ts.append(frame_mid_ts[idx])

        if log_loaded_timestamps:
            logging.info(
                f"Frame loaded at timestamp range: [{frame_ts[idx, 0]:.4f}, {frame_ts[idx, 1]:.4f}]"
            )

    try:
        # Load the frames at selected indices efficiently using get_batch
        frames = vr.get_batch(indices)
        # Convert from uint8 [0,255] to float32 [0,1] and from HWC to CHW format
        # If using GPU, do the conversion on GPU to avoid extra transfers
        if device.lower() == "gpu":
            frames = torch.from_numpy(frames.asnumpy()).cuda(gpu_id)
            frames = frames.float() / 255.0
            frames = frames.permute(0, 3, 1, 2).contiguous()
        else:
            frames = torch.from_numpy(frames.asnumpy()).float() / 255.0
            frames = frames.permute(0, 3, 1, 2).contiguous()

        return frames

    except Exception as e:
        print(f"Error decoding video {video_path}: {e}")
        # Fallback to CPU decoding if GPU fails
        if device.lower() == "gpu":
            print("Falling back to CPU decoding...")
            return decode_video_frames_decord(
                video_path, timestamps, tolerance_s, device="cpu"
            )
        raise


def decode_video_frames_torchcodec(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    log_loaded_timestamps: bool = False,
    decoder_cache: VideoDecoderCache | None = None,
) -> torch.Tensor:
    """Loads frames associated with the requested timestamps of a video using torchcodec.

    Args:
        video_path: Path to the video file.
        timestamps: List of timestamps to extract frames.
        tolerance_s: Allowed deviation in seconds for frame retrieval.
        log_loaded_timestamps: Whether to log loaded timestamps.
        decoder_cache: Optional decoder cache instance. Uses default if None.

    Note: Setting device="cuda" outside the main process, e.g. in data loader workers, will lead to CUDA initialization errors.

    Note: Video benefits from inter-frame compression. Instead of storing every frame individually,
    the encoder stores a reference frame (or a key frame) and subsequent frames as differences relative to
    that key frame. As a consequence, to access a requested frame, we need to load the preceding key frame,
    and all subsequent frames until reaching the requested frame. The number of key frames in a video
    can be adjusted during encoding to take into account decoding time and video size in bytes.
    """
    if decoder_cache is None:
        decoder_cache = _default_decoder_cache

    # Use cached decoder instead of creating new one each time
    decoder = decoder_cache.get_decoder(str(video_path))

    loaded_ts = []
    loaded_frames = []

    # get metadata for frame information
    metadata = decoder.metadata
    average_fps = metadata.average_fps
    # convert timestamps to frame indices
    frame_indices = [round(ts * average_fps) for ts in timestamps]
    # retrieve frames based on indices
    frames_batch = decoder.get_frames_at(indices=frame_indices)

    for frame, pts in zip(frames_batch.data, frames_batch.pts_seconds, strict=True):
        loaded_frames.append(frame)
        loaded_ts.append(pts.item())
        if log_loaded_timestamps:
            logging.info(f"Frame loaded at timestamp={pts:.4f}")

    query_ts = torch.tensor(timestamps)
    loaded_ts = torch.tensor(loaded_ts)

    # compute distances between each query timestamp and loaded timestamps
    dist = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    min_, argmin_ = dist.min(1)

    is_within_tol = min_ < tolerance_s
    assert is_within_tol.all(), (
        f"One or several query timestamps unexpectedly violate the tolerance ({min_[~is_within_tol]} > {tolerance_s=})."
        "It means that the closest frame that can be loaded from the video is too far away in time."
        "This might be due to synchronization issues with timestamps during data collection."
        "To be safe, we advise to ignore this item during training."
        f"\nqueried timestamps: {query_ts}"
        f"\nloaded timestamps: {loaded_ts}"
        f"\nvideo: {video_path}"
    )

    # get closest frames to the query timestamps
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]

    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    # convert to float32 in [0,1] range
    closest_frames = (closest_frames / 255.0).type(torch.float32)

    if not len(timestamps) == len(closest_frames):
        raise FrameTimestampError(
            f"Retrieved timestamps differ from queried {set(closest_frames) - set(timestamps)}"
        )

    return closest_frames


def encode_video_frames(
    imgs_dir: Path | str,
    video_path: Path | str,
    fps: int,
    vcodec: str = "h264",
    pix_fmt: str = "yuv420p",
    g: int | None = 2,
    crf: int | None = 30,
    fast_decode: int = 0,
    log_level: str | None = "error",
    overwrite: bool = False,
) -> None:
    """More info on ffmpeg arguments tuning on `benchmark/video/README.md`"""
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_args = OrderedDict(
        [
            ("-f", "image2"),
            ("-r", str(fps)),
            ("-i", str(imgs_dir / "frame_%06d.jpg")),
            ("-vcodec", vcodec),
            ("-pix_fmt", pix_fmt),
        ]
    )

    if g is not None:
        ffmpeg_args["-g"] = str(g)

    if crf is not None:
        ffmpeg_args["-crf"] = str(crf)

    if fast_decode:
        key = "-svtav1-params" if vcodec == "libsvtav1" else "-tune"
        value = f"fast-decode={fast_decode}" if vcodec == "libsvtav1" else "fastdecode"
        ffmpeg_args[key] = value

    if log_level is not None:
        ffmpeg_args["-loglevel"] = str(log_level)

    ffmpeg_args = [item for pair in ffmpeg_args.items() for item in pair]
    if overwrite:
        ffmpeg_args.append("-y")

    ffmpeg_cmd = ["ffmpeg"] + ffmpeg_args + [str(video_path)]
    # redirect stdin to subprocess.DEVNULL to prevent reading random keyboard inputs from terminal
    subprocess.run(ffmpeg_cmd, check=True, stdin=subprocess.DEVNULL)

    if not video_path.exists():
        raise OSError(
            f"Video encoding did not work. File not found: {video_path}. "
            f"Try running the command manually to debug: `{''.join(ffmpeg_cmd)}`"
        )


def encode_video_frames_imageio(
    imgs_dir: Path | str,
    video_path: Path | str,
    fps: int,
    overwrite: bool = False,
) -> bool:
    """Encodes a sequence of images into a video file using ImageIO.

    Args:
        imgs_dir: Directory containing the image frames
        video_path: Output path for the video file
        fps: Frames per second for the output video
        overwrite: Whether to overwrite existing video file
    """
    import glob
    import imageio.v3 as iio

    video_path = Path(video_path)
    imgs_dir = Path(imgs_dir)

    # Create output directory if needed
    video_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if file exists and overwrite flag
    if video_path.exists() and not overwrite:
        raise FileExistsError(
            f"Video file {video_path} already exists and overwrite=False"
        )

    # Get list of image files
    image_files = sorted(glob.glob(str(imgs_dir / "frame_*.jpg")))
    if not image_files:
        raise ValueError(f"No frame_*.jpg files found in {imgs_dir}")

    # Encode video
    frames_array = []
    for image_file in image_files:
        frame = iio.imread(image_file)
        frames_array.append(frame)

    iio.imwrite(
        str(video_path),
        frames_array,
        plugin="pyav",
        fps=fps,
        codec="libx264",
    )
    if not video_path.exists():
        raise OSError(f"Video encoding did not work. File not found: {video_path}")
    return True


def encode_video_frames_cv2(
    imgs_dir: Path | str,
    video_path: Path | str,
    fps: int,
    overwrite: bool = False,
    **kwargs,
) -> bool:
    """Encodes a sequence of images into a video file using OpenCV.

    Args:
        imgs_dir: Directory containing the image frames
        video_path: Output path for the video file
        fps: Frames per second for the output video
        overwrite: Whether to overwrite existing video file
    """
    import cv2
    import glob

    video_path = Path(video_path)
    imgs_dir = Path(imgs_dir)

    # Create output directory if needed
    video_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if file exists and overwrite flag
    if video_path.exists() and not overwrite:
        raise FileExistsError(
            f"Video file {video_path} already exists and overwrite=False"
        )

    # Get list of image files
    image_files = sorted(glob.glob(str(imgs_dir / "frame_*.jpg")))
    if not image_files:
        raise ValueError(f"No frame_*.jpg files found in {imgs_dir}")

    # Read first image to get dimensions
    frame = cv2.imread(image_files[0])
    if frame is None:
        raise ValueError(f"Could not read image file: {image_files[0]}")
    height, width = frame.shape[:2]

    # Initialize video writer with H.264 codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # MP4 codec
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    try:
        # Write frames
        for image_file in image_files:
            frame = cv2.imread(image_file)
            if frame is None:
                raise ValueError(f"Could not read image file: {image_file}")
            out.write(frame)

    finally:
        # Make sure to release the VideoWriter
        out.release()

    if not video_path.exists():
        raise OSError(f"Video encoding did not work. File not found: {video_path}")
    return True


@dataclass
class VideoFrame:
    # TODO(rcadene, lhoestq): move to Hugging Face `datasets` repo
    """
    Provides a type for a dataset containing video frames.

    Example:

    ```python
    data_dict = [{"image": {"path": "videos/episode_0.mp4", "timestamp": 0.3}}]
    features = {"image": VideoFrame()}
    Dataset.from_dict(data_dict, features=Features(features))
    ```
    """

    pa_type: ClassVar[Any] = pa.struct({"path": pa.string(), "timestamp": pa.float32()})
    _type: str = field(default="VideoFrame", init=False, repr=False)

    def __call__(self):
        return self.pa_type


with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        "'register_feature' is experimental and might be subject to breaking changes in the future.",
        category=UserWarning,
    )
    # to make VideoFrame available in HuggingFace `datasets`
    register_feature(VideoFrame, "VideoFrame")


def get_audio_info(video_path: Path | str) -> dict:
    ffprobe_audio_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels,codec_name,bit_rate,sample_rate,bit_depth,channel_layout,duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(
        ffprobe_audio_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Error running ffprobe: {result.stderr}")

    info = json.loads(result.stdout)
    audio_stream_info = info["streams"][0] if info.get("streams") else None
    if audio_stream_info is None:
        return {"has_audio": False}

    # Return the information, defaulting to None if no audio stream is present
    return {
        "has_audio": True,
        "audio.channels": audio_stream_info.get("channels", None),
        "audio.codec": audio_stream_info.get("codec_name", None),
        "audio.bit_rate": int(audio_stream_info["bit_rate"])
        if audio_stream_info.get("bit_rate")
        else None,
        "audio.sample_rate": int(audio_stream_info["sample_rate"])
        if audio_stream_info.get("sample_rate")
        else None,
        "audio.bit_depth": audio_stream_info.get("bit_depth", None),
        "audio.channel_layout": audio_stream_info.get("channel_layout", None),
    }


def get_video_info(video_path: Path | str) -> dict:
    ffprobe_video_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,width,height,codec_name,nb_frames,duration,pix_fmt",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(
        ffprobe_video_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Error running ffprobe: {result.stderr}")

    info = json.loads(result.stdout)
    video_stream_info = info["streams"][0]

    # Calculate fps from r_frame_rate
    r_frame_rate = video_stream_info["r_frame_rate"]
    num, denom = map(int, r_frame_rate.split("/"))
    fps = num / denom

    pixel_channels = get_video_pixel_channels(video_stream_info["pix_fmt"])

    video_info = {
        "video.fps": fps,
        "video.height": video_stream_info["height"],
        "video.width": video_stream_info["width"],
        "video.channels": pixel_channels,
        "video.codec": video_stream_info["codec_name"],
        "video.pix_fmt": video_stream_info["pix_fmt"],
        "video.is_depth_map": False,
        **get_audio_info(video_path),
    }

    return video_info


def get_video_pixel_channels(pix_fmt: str) -> int:
    if "gray" in pix_fmt or "depth" in pix_fmt or "monochrome" in pix_fmt:
        return 1
    elif "rgba" in pix_fmt or "yuva" in pix_fmt:
        return 4
    elif "rgb" in pix_fmt or "yuv" in pix_fmt:
        return 3
    else:
        raise ValueError("Unknown format")


def get_image_pixel_channels(image: Image):
    if image.mode == "L":
        return 1  # Grayscale
    elif image.mode == "LA":
        return 2  # Grayscale + Alpha
    elif image.mode == "RGB":
        return 3  # RGB
    elif image.mode == "RGBA":
        return 4  # RGBA
    else:
        raise ValueError("Unknown format")


