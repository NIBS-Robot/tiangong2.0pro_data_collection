#!/usr/bin/env python3
"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-20 17:26:56
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 17:28:06
FilePath: /rndcode/projects/policy_learning/script/vit_mae/convert_video_to_image.py
Description: 

Multi-threaded Video to Image Frame Converter

This script finds all MP4 files in a directory and converts them to PNG image frames
with a configurable sample rate (frames per second). Uses multi-threading for faster
processing of large video datasets.

Examples:
  # Basic usage with auto-detected thread count
  python vit_mae/convert_video_to_image.py data/videos /tmp/test_output --sample-rate 10
  
  # Use specific number of threads for optimal performance
  python vit_mae/convert_video_to_image.py data/videos /tmp/test_output --max-workers 8
  
  # Preview mode to estimate processing time
  python vit_mae/convert_video_to_image.py data/videos /tmp/test_output --preview
"""

import os
import cv2
import argparse
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


def get_video_info(video_path):
    """Get basic information about a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0

    cap.release()
    return {"fps": fps, "frame_count": frame_count, "duration": duration}


def extract_frames(
    video_path, output_dir, sample_rate=10, max_frames=None, progress_callback=None
):
    """
    Extract frames from a video at a specified sample rate.

    Args:
        video_path: Path to the input video file
        output_dir: Directory to save extracted frames
        sample_rate: Frames per second to extract (default: 10 Hz)
        max_frames: Maximum number of frames to extract (None for all)
        progress_callback: Optional callback function for progress updates

    Returns:
        Dict with extraction results
    """
    result = {
        "video_path": video_path,
        "extracted_count": 0,
        "success": False,
        "error": None,
        "output_dir": output_dir,
    }

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            result["error"] = f"Could not open video {video_path}"
            return result

        # Get video properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if original_fps <= 0:
            result["error"] = f"Invalid FPS for video {video_path}"
            cap.release()
            return result

        # Calculate frame interval based on sample rate
        frame_interval = max(1, int(original_fps / sample_rate))

        # Create output directory
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        frame_count = 0
        extracted_count = 0

        # Log video info (thread-safe)
        thread_id = threading.current_thread().name
        if progress_callback:
            progress_callback(
                "info",
                f"[{thread_id}] Processing {video_path.name}: "
                f"{original_fps:.2f} FPS, {total_frames} frames",
            )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Extract frame at specified intervals
            if frame_count % frame_interval == 0:
                if max_frames and extracted_count >= max_frames:
                    break

                # Generate output filename
                frame_filename = f"frame_{extracted_count:06d}.png"
                frame_path = output_dir / frame_filename

                # Save frame as PNG
                cv2.imwrite(str(frame_path), frame)
                extracted_count += 1

            frame_count += 1

            # Update progress periodically
            if progress_callback and frame_count % 100 == 0:
                progress_callback(
                    "progress",
                    f"[{thread_id}] {video_path.name}: "
                    f"{frame_count}/{total_frames} frames",
                )

        cap.release()

        result["extracted_count"] = extracted_count
        result["success"] = True

        if progress_callback:
            progress_callback(
                "complete",
                f"[{thread_id}] Extracted {extracted_count} frames "
                f"from {video_path.name}",
            )

    except Exception as e:
        result["error"] = f"Error processing {video_path}: {str(e)}"

    return result


def process_single_video(args_tuple):
    """
    Process a single video - wrapper function for thread pool.

    Args:
        args_tuple: Tuple containing (video_path, output_path, input_path, sample_rate, max_frames, progress_callback)

    Returns:
        Result dictionary from extract_frames
    """
    video_path, output_path, input_path, sample_rate, max_frames, progress_callback = (
        args_tuple
    )

    # Create output directory maintaining the folder structure
    relative_path = video_path.relative_to(input_path)
    video_name = video_path.stem  # filename without extension

    # Create output path: output_base/dataset_name/chunk-000/observation_images_chest/episode_000000/
    output_dir = output_path / relative_path.parent / video_name

    # Check if already processed
    if output_dir.exists():
        return {
            "video_path": video_path,
            "extracted_count": 0,
            "success": True,
            "error": None,
            "output_dir": output_dir,
            "skipped": True,
        }

    # Extract frames
    return extract_frames(
        video_path, output_dir, sample_rate, max_frames, progress_callback
    )


class ProgressTracker:
    """Thread-safe progress tracker for multi-threaded video processing."""

    def __init__(self, total_videos):
        self.total_videos = total_videos
        self.completed = 0
        self.total_frames = 0
        self.failed_videos = []
        self.skipped_videos = []
        self.lock = threading.Lock()
        self.start_time = time.time()

    def log_progress(self, msg_type, message):
        """Thread-safe logging function."""
        with self.lock:
            timestamp = time.strftime("%H:%M:%S")
            print(f"[{timestamp}] {message}")

    def update_completion(self, result):
        """Update completion stats with result from a video processing."""
        with self.lock:
            self.completed += 1

            if result.get("skipped"):
                self.skipped_videos.append(result["video_path"])
            elif result["success"]:
                self.total_frames += result["extracted_count"]
            else:
                self.failed_videos.append((result["video_path"], result["error"]))

            # Log progress every 10 completed videos
            if self.completed % 10 == 0 or self.completed == self.total_videos:
                elapsed = time.time() - self.start_time
                rate = self.completed / elapsed if elapsed > 0 else 0
                eta = (self.total_videos - self.completed) / rate if rate > 0 else 0

                print(
                    f"\nProgress: {self.completed}/{self.total_videos} videos "
                    f"({self.completed/self.total_videos*100:.1f}%) "
                    f"Rate: {rate:.1f} videos/sec "
                    f"ETA: {eta/60:.1f}min"
                )


def process_videos(
    input_dir, output_base_dir, sample_rate=10, max_frames=None, max_workers=None
):
    """
    Process all MP4 files in the input directory and subdirectories using multi-threading.

    Args:
        input_dir: Directory containing MP4 files
        output_base_dir: Base directory for output images
        sample_rate: Frames per second to extract
        max_frames: Maximum frames per video (None for all)
        max_workers: Maximum number of worker threads (None for auto)
    """
    input_path = Path(input_dir)
    output_path = Path(output_base_dir)

    # Find all MP4 files recursively
    video_files = list(input_path.rglob("*.mp4"))

    if not video_files:
        print(f"No MP4 files found in {input_dir}")
        return

    # Determine optimal number of workers
    if max_workers is None:
        max_workers = min(32, (os.cpu_count() or 1) + 4)  # Conservative default

    print(f"Found {len(video_files)} MP4 files to process")
    print(f"Using {max_workers} worker threads")
    print(f"Sample rate: {sample_rate} Hz")
    if max_frames:
        print(f"Max frames per video: {max_frames}")

    # Initialize progress tracker
    progress_tracker = ProgressTracker(len(video_files))

    # Prepare arguments for each video
    video_args = [
        (
            video_path,
            output_path,
            input_path,
            sample_rate,
            max_frames,
            progress_tracker.log_progress,
        )
        for video_path in video_files
    ]

    # Process videos in parallel
    print(f"\nStarting multi-threaded processing...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_video = {
            executor.submit(process_single_video, args): args[0] for args in video_args
        }

        # Process results as they complete
        for future in as_completed(future_to_video):
            video_path = future_to_video[future]
            try:
                result = future.result()
                progress_tracker.update_completion(result)

                if result.get("skipped"):
                    progress_tracker.log_progress(
                        "info", f"Skipped {video_path.name} (already exists)"
                    )
                elif not result["success"]:
                    progress_tracker.log_progress(
                        "error", f"Failed {video_path.name}: {result['error']}"
                    )

            except Exception as e:
                error_msg = f"Unexpected error processing {video_path}: {str(e)}"
                progress_tracker.log_progress("error", error_msg)
                progress_tracker.update_completion(
                    {
                        "video_path": video_path,
                        "success": False,
                        "error": error_msg,
                        "extracted_count": 0,
                    }
                )

    # Final summary
    elapsed_time = time.time() - progress_tracker.start_time
    successful_videos = (
        len(video_files)
        - len(progress_tracker.failed_videos)
        - len(progress_tracker.skipped_videos)
    )

    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total time: {elapsed_time/60:.1f} minutes")
    print(f"Processing rate: {len(video_files)/elapsed_time:.1f} videos/second")
    print(f"Successfully processed: {successful_videos}/{len(video_files)} videos")
    print(f"Skipped (already exist): {len(progress_tracker.skipped_videos)}")
    print(f"Failed: {len(progress_tracker.failed_videos)}")
    print(f"Total frames extracted: {progress_tracker.total_frames:,}")
    print(f"Output directory: {output_path}")

    if progress_tracker.failed_videos:
        print(f"\nFailed videos ({len(progress_tracker.failed_videos)}):")
        for video_path, error in progress_tracker.failed_videos:
            print(f"  - {video_path.name}: {error}")

    return {
        "successful": successful_videos,
        "failed": len(progress_tracker.failed_videos),
        "skipped": len(progress_tracker.skipped_videos),
        "total_frames": progress_tracker.total_frames,
        "elapsed_time": elapsed_time,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert MP4 videos to PNG image frames",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract frames at 10 Hz from all videos (multi-threaded)
  python convert_video_to_image.py /path/to/videos /path/to/output --sample-rate 10
  
  # Extract frames at 5 Hz with maximum 100 frames per video using 8 threads
  python convert_video_to_image.py /path/to/videos /path/to/output --sample-rate 5 --max-frames 100 --max-workers 8
  
  # Preview mode to see video statistics before processing
  python convert_video_to_image.py /path/to/videos /path/to/output --preview
        """,
    )

    parser.add_argument(
        "input_dir", help="Directory containing MP4 files (will search recursively)"
    )

    parser.add_argument("output_dir", help="Output directory for extracted frames")

    parser.add_argument(
        "--sample-rate",
        "-r",
        type=float,
        default=10.0,
        help="Sample rate in Hz (frames per second to extract, default: 10)",
    )

    parser.add_argument(
        "--max-frames",
        "-m",
        type=int,
        default=None,
        help="Maximum number of frames to extract per video (default: all frames)",
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview mode: show video info without extracting frames",
    )

    parser.add_argument(
        "--max-workers",
        "-w",
        type=int,
        default=None,
        help="Maximum number of worker threads (default: auto-detect based on CPU cores)",
    )

    args = parser.parse_args()

    # Validate input directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return 1

    if args.preview:
        # Preview mode: just show video information
        input_path = Path(args.input_dir)
        video_files = list(input_path.rglob("*.mp4"))

        print(f"Found {len(video_files)} MP4 files:")
        for video_path in video_files[:10]:  # Show first 10
            info = get_video_info(video_path)
            if info:
                print(
                    f"  {video_path.name}: {info['duration']:.1f}s, {info['fps']:.1f} FPS, {info['frame_count']} frames"
                )

        if len(video_files) > 10:
            print(f"  ... and {len(video_files) - 10} more videos")

        estimated_frames = 0
        for video_path in video_files:
            info = get_video_info(video_path)
            if info and info["fps"] > 0:
                estimated_frames += int(info["duration"] * args.sample_rate)

        print(
            f"\nEstimated total frames at {args.sample_rate} Hz: {estimated_frames:,}"
        )
        return 0

    # Process videos with multi-threading
    result = process_videos(
        args.input_dir,
        args.output_dir,
        args.sample_rate,
        args.max_frames,
        args.max_workers,
    )

    # Return appropriate exit code
    if result and result["failed"] > 0:
        print(f"\nWarning: {result['failed']} videos failed to process")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
