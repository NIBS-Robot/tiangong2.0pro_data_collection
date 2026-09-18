"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-03-21 18:00:00
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-21 19:07:07
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/termination_sampler_test.py
Description: Unit test for TerminationSampler that verifies frame-level data
"""

import unittest
import argparse
from pathlib import Path
import json
import datasets
from robot_learning.dataset.dataset_sampler import TerminationSampler
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager


class TestTerminationSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Get dataset path from command line arguments
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--dataset_path",
            type=Path,
            required=True,
            help="Path to the dataset directory",
        )
        args, _ = parser.parse_known_args()

        cls.dataset_path = args.dataset_path
        cls.dataset = LeRobotDatasetManager(
            repo_id="test",
            root=cls.dataset_path,
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True,
        )
        print(f"Testing with dataset at: {cls.dataset_path}")

    def test_termination_sampler(self):
        # Load all episode info to get breakpoints
        episodes_file = self.dataset_path / "meta" / "episodes.jsonl"
        with open(episodes_file, "r") as f:
            episodes = [json.loads(line) for line in f]

        # Get total counts for verification
        total_frames_by_termination = {}
        all_termination_values = set()

        print("\nAnalyzing all episodes...")
        for episode_idx in range(len(episodes)):
            # Load episode data
            parquet_path = self.dataset_path / self.dataset.meta.get_data_file_path(
                episode_idx
            )
            episode_data = datasets.Dataset.from_parquet(str(parquet_path))
            termination_values = episode_data["termination"]
            
            # Count frames for each termination value
            for term_val in termination_values:
                total_frames_by_termination[term_val] = (
                    total_frames_by_termination.get(term_val, 0) + 1
                )
                all_termination_values.add(term_val)

        print(f"Total frames by termination value: {total_frames_by_termination}")

        # Test for each termination value
        for term_value in all_termination_values:
            print(f"\nTesting termination value: {term_value}")
            sampler = TerminationSampler(
                dataset=self.dataset,
                termination_value=term_value,
            )

            # Verify sampler length matches total frames for this termination value
            expected_length = total_frames_by_termination[term_value]
            self.assertEqual(
                len(sampler), 
                expected_length,
                f"Sampler length mismatch for termination value {term_value}. "
                f"Expected {expected_length}, got {len(sampler)}"
            )

            # Get sampled indices and verify frame data
            sampled_indices = list(iter(sampler))
            print(f"Sampled indices count: {len(sampled_indices)}")
            print(f"First few sampled indices: {sampled_indices[:5]}...")

            # Verify each sampled frame
            for idx in sampled_indices:
                # Find which episode this frame belongs to
                episode_idx = None
                local_idx = None
                for ep_idx in range(len(episodes)):
                    ep_start = self.dataset.episode_data_index["from"][ep_idx].item()
                    ep_end = self.dataset.episode_data_index["to"][ep_idx].item()
                    if ep_start <= idx < ep_end:
                        episode_idx = ep_idx
                        local_idx = idx - ep_start
                        break

                self.assertIsNotNone(
                    episode_idx,
                    f"Frame index {idx} does not belong to any episode"
                )

                # Load episode data and verify termination value
                parquet_path = self.dataset_path / self.dataset.meta.get_data_file_path(
                    episode_idx
                )
                episode_data = datasets.Dataset.from_parquet(str(parquet_path))
                actual_term_val = episode_data["termination"][local_idx]

                self.assertEqual(
                    actual_term_val,
                    term_value,
                    f"Frame {idx} (episode {episode_idx}, local index {local_idx}) "
                    f"has incorrect termination value. Expected {term_value}, got {actual_term_val}"
                )

            print(
                f"Successfully verified {len(sampled_indices)} frames "
                f"for termination value {term_value}"
            )


if __name__ == "__main__":
    unittest.main(argv=["first-arg-is-ignored"])
