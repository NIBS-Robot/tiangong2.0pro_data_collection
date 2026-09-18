'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-21 13:55:54
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-21 14:43:33
FilePath: /code/policy_learning_pipline/robot_learning/dataset/unit_tests/decorder_unit_test.py
Description: Compare performance between CPU and GPU decoding using decord with LeRobotDataset._query_videos
'''
import unittest
import time
import logging
from tqdm import tqdm

from robot_learning.dataset.lerobot_dataset import LeRobotDataset
#from robot_common.dataset.dataset_utils.video_utils import decode_video_frames_torchvision

class DecordTest(unittest.TestCase):
    def setUp(self):
        self.dataset_path = "/scratch/szx/beijing_data/dataset_2025-03-21_15-32-14"
        self.repo_id = "test_dataset"
        
        # Initialize dataset with minimal settings
        self.dataset = LeRobotDataset(
            repo_id=self.repo_id,
            root=self.dataset_path,
            obs_step=1,
            action_horizon=1,
            sample_fps=None,
            tolerance_s=0.02,  # Changed from 1e-4 to 0.02 to account for 30Hz video (1/30 ≈ 0.033)
            cache_video_frames=None,  # Disable caching to test raw decoder performance
            cache_frame_size=None,
            cache_video_workers=1,
            debug_sampling=True,
            video_backend="cpu",  # For decord CPU testing
            local_files_only=True,
            download_videos=False,
            composed_action_output=True,
            #gpu_id=0,  # For decord GPU testing
        )

    def test_decoder_comparison(self):
        """Compare performance between CPU and GPU decoding using LeRobotDataset._query_videos"""
        
        n_samples = len(self.dataset)
        logging.info(f"Testing on {n_samples} samples")

        # # Test decord CPU decoder
        # cpu_times = []
        # logging.info("Testing decord CPU decoder...")
        # self.dataset.video_backend = "cpu"
        # for idx in tqdm(range(n_samples)):
        #     start_time = time.time()
        #     hf_item = self.dataset.hf_dataset[idx]
        #     ep_idx = hf_item["episode_index"].item()
        #     current_ts = hf_item["timestamp"].item()
            
        #     # Get video paths and timestamps using dataset method
        #     query_timestamps = self.dataset._get_query_timestamps(current_ts)
            
        #     # Load videos using decord through dataset method
        #     _ = self.dataset._query_videos(
        #         query_timestamps,
        #         ep_idx,
        #         decoder="decord"
        #     )
        #     cpu_times.append(time.time() - start_time)

        #Test decord GPU decoder
        gpu_times = []
        logging.info("Testing decord GPU decoder...")
        self.dataset.video_backend = "gpu"
        for idx in tqdm(range(n_samples)):
            start_time = time.time()
            hf_item = self.dataset.hf_dataset[idx]
            ep_idx = hf_item["episode_index"].item()
            current_ts = hf_item["timestamp"].item()
            
            # Get video paths and timestamps using dataset method
            query_timestamps = self.dataset._get_query_timestamps(current_ts)
            
            # Load videos using decord through dataset method
            _ = self.dataset._query_videos(
                query_timestamps,
                ep_idx,
                decoder="decord"
            )
            gpu_times.append(time.time() - start_time)

        # Test torchvision for comparison
        torchvision_times = []
        logging.info("Testing torchvision decoder for comparison...")
        self.dataset.video_backend = "pyav"
        for idx in tqdm(range(n_samples)):
            start_time = time.time()
            hf_item = self.dataset.hf_dataset[idx]
            ep_idx = hf_item["episode_index"].item()
            current_ts = hf_item["timestamp"].item()
            
            # Get video paths and timestamps using dataset method
            query_timestamps = self.dataset._get_query_timestamps(current_ts)
            
            # Load videos using torchvision through dataset method
            _ = self.dataset._query_videos(
                query_timestamps,
                ep_idx,
                decoder="torchvision"
            )
            torchvision_times.append(time.time() - start_time)

        # Calculate and log statistics
        # avg_cpu = sum(cpu_times) / len(cpu_times)
        #avg_gpu = sum(gpu_times) / len(gpu_times)
        avg_torchvision = sum(torchvision_times) / len(torchvision_times)
        
        logging.info(f"\nResults over {n_samples} samples:")
        # logging.info(f"Average decord CPU decode time: {avg_cpu:.4f}s")
        #logging.info(f"Average decord GPU decode time: {avg_gpu:.4f}s")
        logging.info(f"Average torchvision decode time: {avg_torchvision:.4f}s")
        #logging.info(f"GPU vs CPU speedup: {avg_cpu/avg_gpu:.2f}x")
        #logging.info(f"GPU vs torchvision speedup: {avg_torchvision/avg_gpu:.2f}x")

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    unittest.main()
