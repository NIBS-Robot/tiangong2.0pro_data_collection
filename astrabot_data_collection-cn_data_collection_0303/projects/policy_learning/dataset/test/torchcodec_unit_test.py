'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-19 17:55:54
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-19 18:45:43
FilePath: /code/policy_learning_pipline/robot_learning/dataset/unit_tests/torchcodec_unit_test.py
Description: Compare performance between torchvision and torchcodec video decoders
'''
import unittest
import time
#import torch
import logging
#from pathlib import Path
from tqdm import tqdm
#from dataclasses import dataclass

from robot_learning.dataset.lerobot_dataset import LeRobotDataset
from robot_common.dataset.dataset_utils.video_utils import (
    decode_video_frames_torchvision,
    decode_video_frames_torchcodec
)

class TorchcodecTest(unittest.TestCase):
    def setUp(self):
        self.dataset_path = "/scratch/szx/beijing_data/Beijing_task1_refined"
        self.repo_id = "test_dataset"
        
        # Initialize dataset with minimal settings
        self.dataset = LeRobotDataset(
            repo_id=self.repo_id,
            root=self.dataset_path,
            obs_step=1,
            action_horizon=1,
            sample_fps=None,
            tolerance_s=1e-4,
            cache_video_frames=None,  # Disable caching to test raw decoder performance
            cache_frame_size=None,
            cache_video_workers=1,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True,
            download_videos=False,
            composed_action_output=True,
            #action_relative_to_pose=None
        )

    def test_decoder_comparison(self):
        """Compare performance between torchvision and torchcodec decoders"""
        
        n_samples = len(self.dataset)
        logging.info(f"Testing on {n_samples} samples")

        # Test torchvision decoder
        torchvision_times = []
        logging.info("Testing torchvision decoder...")
        for idx in tqdm(range(n_samples)):
            start_time = time.time()
            hf_item = self.dataset.hf_dataset[idx]
            ep_idx = hf_item["episode_index"].item()
            current_ts = hf_item["timestamp"].item()
            
            # Get video paths and timestamps
            query_timestamps = {
                key: [current_ts] for key in self.dataset.load_video_keys
            }
            
            # Load videos using torchvision
            for vid_key, query_ts in query_timestamps.items():
                video_path = self.dataset.root / self.dataset.meta.get_video_file_path(ep_idx, vid_key)
                _ = decode_video_frames_torchvision(
                    video_path, 
                    query_ts,
                    self.dataset.tolerance_s,
                    self.dataset.video_backend
                )
            torchvision_times.append(time.time() - start_time)

        # Test torchcodec decoder 
        torchcodec_times = []
        logging.info("Testing torchcodec decoder...")
        for idx in tqdm(range(n_samples)):
            start_time = time.time()
            hf_item = self.dataset.hf_dataset[idx]
            ep_idx = hf_item["episode_index"].item()
            current_ts = hf_item["timestamp"].item()
            
            # Get video paths and timestamps
            query_timestamps = {
                key: [current_ts] for key in self.dataset.load_video_keys
            }
            
            # Load videos using torchcodec
            for vid_key, query_ts in query_timestamps.items():
                video_path = self.dataset.root / self.dataset.meta.get_video_file_path(ep_idx, vid_key)
                _ = decode_video_frames_torchcodec(
                    video_path,
                    query_ts,
                    self.dataset.tolerance_s,
                    device="cpu"
                )
            torchcodec_times.append(time.time() - start_time)

        # Calculate and log statistics
        avg_torchvision = sum(torchvision_times) / len(torchvision_times)
        avg_torchcodec = sum(torchcodec_times) / len(torchcodec_times)
        
        logging.info(f"\nResults over {n_samples} samples:")
        logging.info(f"Average torchvision decode time: {avg_torchvision:.4f}s")
        logging.info(f"Average torchcodec decode time: {avg_torchcodec:.4f}s")
        logging.info(f"Speedup factor: {avg_torchvision/avg_torchcodec:.2f}x")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    unittest.main()
