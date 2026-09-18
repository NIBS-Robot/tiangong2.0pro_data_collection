"""First frame variance inspection handler."""

import base64
import logging
import numpy as np
import cv2 as cv
from typing import Callable, Dict, Any
import json

from ..config import get_storage

logger = logging.getLogger(__name__)


def std_overlay(stack_f32: np.ndarray, bg_u8: np.ndarray) -> np.ndarray:
    """
    Create a standard deviation overlay visualization.

    Args:
        stack_f32: Stack of frames as float32 array (N, H, W, C)
        bg_u8: Background image as uint8 array (H, W, C)

    Returns:
        Overlay image as uint8 array (H, W, C)
    """
    std = stack_f32.std(axis=0).mean(axis=2)  # (H,W)
    if std.max() <= 1e-6:
        heat_u8 = np.zeros_like(std, dtype=np.uint8)
    else:
        heat_u8 = (255 * (std / std.max())).astype(np.uint8)
    heat = cv.applyColorMap(heat_u8, cv.COLORMAP_INFERNO)
    return cv.addWeighted(bg_u8, 0.60, heat, 0.95, 0)


def encode_image_to_base64(image: np.ndarray) -> str:
    """Encode an image array to base64 PNG string."""
    _, buffer = cv.imencode(".png", image)
    return base64.b64encode(buffer).decode("utf-8")


async def compute_first_frame_variance(
    dataset_path: str, update_progress: Callable[[float, str], None]
) -> Dict[str, Any]:
    """
    Compute first frame variance for all views in a dataset.

    This function:
    1. Loads all episodes in the dataset
    2. For each camera view, collects the first frame from all episodes
    3. Computes std_overlay for each view
    4. Returns the overlay images as base64-encoded PNGs

    Args:
        dataset_path: Path to the dataset
        update_progress: Callback to update progress (0-100)

    Returns:
        Dictionary containing overlay images and statistics for each view
    """
    try:
        update_progress(0, "Initializing inspection...")
        storage = get_storage()
        clean_path = dataset_path.strip("/")

        # Get dataset info
        update_progress(5, "Loading dataset information...")

        # Read dataset info.json
        info_content = await storage.read_file_content(f"{clean_path}/meta/info.json")
        if isinstance(info_content, bytes):
            info_content = info_content.decode("utf-8")
        info_meta = json.loads(info_content)

        # Extract video features (camera views)
        video_features = {
            key: val
            for key, val in info_meta["features"].items()
            if val["dtype"] == "video"
        }

        if not video_features:
            raise ValueError("No video features found in dataset")

        total_episodes = info_meta.get("total_episodes", 0)
        if total_episodes == 0:
            raise ValueError("Dataset has no episodes")

        video_path_fmt = info_meta["video_path"]

        # Read episodes metadata
        update_progress(10, "Reading episode metadata...")
        episodes_content = await storage.read_file_content(
            f"{clean_path}/meta/episodes.jsonl"
        )
        if isinstance(episodes_content, bytes):
            episodes_content = episodes_content.decode("utf-8")

        episode_lines = [line for line in episodes_content.strip().split("\n") if line]
        total_episodes = min(total_episodes, len(episode_lines))

        results = {"views": {}}

        # Process each video feature (camera view)
        for view_idx, (view_name, view_info) in enumerate(video_features.items()):
            base_progress = 10 + (80 * view_idx / len(video_features))
            view_progress_range = 80 / len(video_features)

            update_progress(
                base_progress + 5,
                f"Processing view: {view_name} (collecting frames...)",
            )

            frames = []
            valid_episodes = 0

            # Collect first frame from each episode
            for ep_idx in range(total_episodes):
                progress = base_progress + (
                    view_progress_range * 0.7 * ep_idx / total_episodes
                )

                if ep_idx % 10 == 0:
                    update_progress(
                        progress,
                        f"View {view_name}: Processing episode {ep_idx}/{total_episodes}",
                    )

                try:
                    # Construct video path for this episode
                    episode_chunk = 0  # Assuming single chunk for now
                    video_path = video_path_fmt.format(
                        episode_chunk=episode_chunk,
                        episode_index=ep_idx,
                        video_key=view_name,
                    )

                    full_video_path = f"{clean_path}/{video_path}"

                    # Read video and extract first frame
                    async with await storage.get_file_stream(
                        full_video_path
                    ) as video_stream:
                        video_bytes = await video_stream.read()

                    # Use temporary file for OpenCV (it doesn't handle memory buffers well)
                    import tempfile

                    with tempfile.NamedTemporaryFile(
                        suffix=".mp4", delete=True
                    ) as tmp_file:
                        tmp_file.write(video_bytes)
                        tmp_file.flush()

                        cap = cv.VideoCapture(tmp_file.name)
                        if cap.isOpened():
                            ret, frame = cap.read()
                            cap.release()

                            if ret and frame is not None:
                                frames.append(frame)
                                valid_episodes += 1
                        else:
                            logger.warning(
                                f"Could not open video for episode {ep_idx}, view {view_name}"
                            )

                except Exception as e:
                    logger.warning(
                        f"Failed to read frame from episode {ep_idx}, view {view_name}: {e}"
                    )
                    continue

            if len(frames) < 2:
                logger.warning(
                    f"Insufficient frames for view {view_name} (got {len(frames)})"
                )
                results["views"][view_name] = {
                    "error": f"Insufficient frames (need at least 2, got {len(frames)})",
                    "episodes_processed": valid_episodes,
                }
                continue

            update_progress(
                base_progress + view_progress_range * 0.8,
                f"View {view_name}: Computing variance overlay...",
            )

            # Stack frames and convert to float32
            frame_stack = np.array(frames, dtype=np.float32)

            # Use the median frame as background for better stability
            bg_frame = np.median(frame_stack, axis=0).astype(np.uint8)

            # Compute std overlay
            overlay = std_overlay(frame_stack, bg_frame)

            # Calculate statistics
            std_per_frame = frame_stack.std(axis=0)
            max_std = float(std_per_frame.max())
            mean_std = float(std_per_frame.mean())

            # Encode overlay as base64 PNG
            overlay_b64 = encode_image_to_base64(overlay)

            # Also encode the background frame for reference
            bg_b64 = encode_image_to_base64(bg_frame)

            results["views"][view_name] = {
                "overlay_image": f"data:image/png;base64,{overlay_b64}",
                "background_image": f"data:image/png;base64,{bg_b64}",
                "stats": {
                    "num_episodes": valid_episodes,
                    "max_std": max_std,
                    "mean_std": mean_std,
                    "image_shape": list(bg_frame.shape),
                },
            }

            update_progress(
                base_progress + view_progress_range * 0.95,
                f"View {view_name}: Complete",
            )

        update_progress(95, "Finalizing results...")

        # Add summary statistics
        results["summary"] = {
            "total_views": len(video_features),
            "views_processed": len(
                [v for v in results["views"].values() if "overlay_image" in v]
            ),
            "total_episodes_requested": total_episodes,
        }

        update_progress(100, "Inspection complete")
        return results

    except Exception as e:
        logger.error(f"First frame variance inspection failed: {str(e)}")
        raise
