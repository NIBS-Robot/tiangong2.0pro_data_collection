"""
Test script to inspect dataset batches from a robot learning pipeline.
"""
import torch
import logging
from robot_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset
from robot_common.utils.utils_fn import init_logging
import argparse
import random


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--sample_fps", type=int, default=30)
    parser.add_argument("--num_samples", type=int, default=100)
    return parser.parse_args()


def check_action_padding(dataset, num_samples=100, sample_fps=30):
    """Check action padding behavior for randomly sampled frames.
    
    Args:
        dataset: Dataset instance
        num_samples: Number of random frames to check
        sample_fps: Sampling FPS (affects stride between frames)
    """
    # Get total number of frames in dataset
    total_frames = len(dataset)
    
    # Calculate stride based on sample_fps (assuming original video is 30fps)
    stride = 30 // sample_fps if sample_fps <= 30 else 1
    
    # Randomly sample frame indices
    frame_indices = random.sample(
        range(0, total_frames - stride * 32),  # Leave room for future frames
        num_samples
    )
    
    logging.info(f"Checking {num_samples} random frames with stride {stride}")
    
    for frame_idx in frame_indices:
        try:
            base_frame = dataset.__getitem__(frame_idx)
            base_task = base_frame["task"]
            base_episode_idx = base_frame["episode_index"]
            
            logging.info(
                f"\nBase frame {frame_idx} - "
                f"Task: {base_task}, Episode: {base_episode_idx}"
            )
            
            # Create expected padding tensor
            expected_padding = torch.zeros(32, dtype=torch.bool)
            
            # Check all subsequent frames based on stride
            for i in range(32):
                next_frame_idx = frame_idx + (i * stride)
                curr_frame = dataset.__getitem__(next_frame_idx)
                curr_task = curr_frame["task"]
                curr_episode_idx = curr_frame["episode_index"]
                
                # Set expected padding if task or episode changes
                expected_padding[i] = (
                    curr_task != base_task or 
                    curr_episode_idx != base_episode_idx
                )
            
            # Get actual padding tensor
            reported_padding = base_frame["action_is_pad"]
            
            # Compare tensors
            if not torch.equal(reported_padding, expected_padding):
                logging.info("Padding Mismatch:")
                logging.info(f"Base frame: {frame_idx}")
                logging.info("Reported padding pattern:")
                logging.info(reported_padding.tolist())
                logging.info("Expected padding pattern:")
                logging.info(expected_padding.tolist())
                logging.info(f"Base task: {base_task}")
                logging.info(f"Base episode: {base_episode_idx}")
                
                # Print details of mismatched frames
                for i in range(32):
                    if reported_padding[i] != expected_padding[i]:
                        next_frame_idx = frame_idx + (i * stride)
                        curr_frame = dataset.__getitem__(next_frame_idx)
                        logging.info(
                            f"Mismatch at offset {i} (frame {next_frame_idx}):"
                        )
                        logging.info(
                            f"  Task: {curr_frame['task']}, "
                            f"Episode: {curr_frame['episode_index']}"
                        )
                breakpoint()
            else:
                logging.info(
                    f"Frame {frame_idx}: Padding pattern correct"
                )
                
        except Exception as e:
            logging.error(f"Error at frame {frame_idx}: {str(e)}")


def main():
    args = parse_args()
    init_logging()

    # Create dataset with decord backend and caching
    dataset = LeRobotSingleDataset(
        repo_id="test",
        root=args.data_root,
        video_backend="decord",
        cache_video_workers=4,
        n_obs_steps=1,
        action_horizon=32,
        sample_fps=args.sample_fps,
    )
    
    # Cache video frames to speed up sampling
    dataset.cache_video()
    
    # Check action padding behavior
    check_action_padding(
        dataset,
        num_samples=args.num_samples,
        sample_fps=args.sample_fps
    )


if __name__ == "__main__":
    main()
