'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-12 11:46:07
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/dataset_merging_test.py
Description: Unit test for dataset merging functionality

Run command from
    python unit_tests.dataset_merging_test
'''

import unittest
import shutil
from pathlib import Path
#import numpy as np
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.utils import load_jsonlines, TASKS_PATH


class TestDatasetMerging(unittest.TestCase):
    @staticmethod
    def get_dataset_1_path():
        """Path to first test dataset"""
        return Path("/home/qtus-szx/Data/subtasks_test/left_grab_left_drawer")
    
    @staticmethod
    def get_dataset_2_path():
        """Path to second test dataset"""
        return Path("/home/qtus-szx/Data/subtasks_test/left_grab_right_drawer")

    def setUp(self):
        """Set up test datasets"""
        # Ensure both datasets exist and have the same task format
        #tasks_path1 = self.get_dataset_1_path() / "meta/tasks.jsonl"
        #tasks_path2 = self.get_dataset_2_path() / "meta/tasks.jsonl"
        
        # This line overwrites dataset1's tasks.jsonl with dataset2's
        #shutil.copy2(tasks_path2, tasks_path1)

        # Initialize datasets
        self.dataset1 = LeRobotDatasetManager(
            repo_id="bean_4_labeling_test",
            root=self.get_dataset_1_path(),
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )
        
        self.dataset2 = LeRobotDatasetManager(
            repo_id="bean_4_labeling_test_2", 
            root=self.get_dataset_2_path(),
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )

        # Store initial counts
        self.initial_episodes_1 = self.dataset1.meta.total_episodes
        self.initial_frames_1 = self.dataset1.meta.total_frames
        self.initial_tasks_1 = len(self.dataset1.meta.tasks)

    def test_merge_datasets(self):
        """Test merging two datasets"""
        # Print initial task files content
        print("\nInitial tasks file contents:")
        print(f"Dataset 1 tasks file: {open(self.get_dataset_1_path() / 'meta/tasks.jsonl').read()}")
        print(f"Dataset 2 tasks file: {open(self.get_dataset_2_path() / 'meta/tasks.jsonl').read()}")
        
        print("\nInitial loaded tasks:")
        print(f"Dataset 1 meta.tasks: {self.dataset1.meta.tasks}")
        print(f"Dataset 2 meta.tasks: {self.dataset2.meta.tasks}")

        # First verify that all episodes in metadata actually exist
        print("\nVerifying initial dataset integrity:")
        for ep_idx in range(self.initial_episodes_1):
            parquet_path = self.dataset1.root / self.dataset1.meta.get_data_file_path(ep_idx)
            exists = parquet_path.exists()
            print(f"Episode {ep_idx}: {'exists' if exists else 'missing'}")
            if not exists:
                print(f"WARNING: Episode {ep_idx} is in metadata but file is missing")
        
        # Print initial counts for debugging
        print(f"\nInitial episodes in dataset1: {self.initial_episodes_1}")
        print(f"Episodes in dataset2: {self.dataset2.meta.total_episodes}")
        print(f"Expected total: {self.initial_episodes_1 + self.dataset2.meta.total_episodes}")
        
        # Verify source files exist
        print("\nVerifying source files:")
        for edx in range(self.dataset2.meta.total_episodes):
            src_parquet = self.dataset2.root / self.dataset2.meta.get_data_file_path(edx)
            print(f"Source episode {edx}: {'exists' if src_parquet.exists() else 'missing'} at {src_parquet}")
        
        # Perform merge
        self.dataset1.merge_lerobot_datasets(self.dataset2)
        
        # Verify final dataset integrity
        print("\nVerifying final dataset integrity:")
        for ep_idx in range(self.dataset1.meta.total_episodes):
            parquet_path = self.dataset1.root / self.dataset1.meta.get_data_file_path(ep_idx)
            exists = parquet_path.exists()
            print(f"Episode {ep_idx}: {'exists' if exists else 'missing'}")

        # Test episode count
        expected_episodes = self.initial_episodes_1 + self.dataset2.meta.total_episodes
        self.assertEqual(self.dataset1.meta.total_episodes, expected_episodes,
                        "Total episodes count incorrect after merge")

        # Test frame count
        expected_frames = self.initial_frames_1 + self.dataset2.meta.total_frames
        self.assertEqual(self.dataset1.meta.total_frames, expected_frames,
                        "Total frames count incorrect after merge")

        # Test task merging
        self.assertGreaterEqual(len(self.dataset1.meta.tasks), self.initial_tasks_1,
                              "Tasks were not properly merged")

        # Test if parquet files exist for all episodes
        for ep_idx in range(self.dataset1.meta.total_episodes):
            parquet_path = self.dataset1.root / self.dataset1.meta.get_data_file_path(ep_idx)
            self.assertTrue(parquet_path.exists(), f"Parquet file missing for episode {ep_idx}")

        # Test if video files exist for all episodes
        for ep_idx in range(self.dataset1.meta.total_episodes):
            for vid_key in self.dataset1.meta.video_keys:
                video_path = self.dataset1.root / self.dataset1.meta.get_video_file_path(ep_idx, vid_key)
                self.assertTrue(video_path.exists(), f"Video file missing for episode {ep_idx}, camera {vid_key}")

        # Test if metadata files were updated
        self.assertTrue((self.dataset1.root / "meta/info.json").exists(), "info.json not found")
        self.assertTrue((self.dataset1.root / "meta/tasks.jsonl").exists(), "tasks.jsonl not found")
        self.assertTrue((self.dataset1.root / "meta/episodes.jsonl").exists(), "episodes.jsonl not found")

    def test_task_index_mapping(self):
        """Test if task indices are properly mapped when there are conflicts"""
        # Create fresh dataset instances to avoid interference with other tests
        dataset1 = LeRobotDatasetManager(
            repo_id="bean_4_labeling_test",
            root=self.get_dataset_1_path(),
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )
        
        dataset2 = LeRobotDatasetManager(
            repo_id="bean_4_labeling_test_2", 
            root=self.get_dataset_2_path(),
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )
        
        # Get initial task mapping
        initial_task_mapping = {task: idx for idx, task in dataset1.meta.tasks.items()}
        
        # Merge datasets
        dataset1.merge_lerobot_datasets(dataset2)
        
        # Check if original task indices are preserved
        for task, idx in initial_task_mapping.items():
            self.assertIn(task, dataset1.meta.tasks.values(),
                         f"Original task {task} lost after merge")

        # Check if new tasks were added with unique indices
        all_indices = list(dataset1.meta.tasks.keys())
        self.assertEqual(len(all_indices), len(set(all_indices)),
                        "Task indices are not unique after merge")

    def test_task_format(self):
        """Print task formats from both datasets"""
        # Print tasks from first dataset
        tasks1 = load_jsonlines(self.dataset1.root / TASKS_PATH)
        print("Dataset 1 tasks:", tasks1[:2])
        
        # Print tasks from second dataset
        tasks2 = load_jsonlines(self.dataset2.root / TASKS_PATH)
        print("Dataset 2 tasks:", tasks2[:2])

    def tearDown(self):
        """Clean up after tests"""
        # Remove any backup files created during merge
        backup_files = list(self.dataset1.root.parent.glob(f"{self.dataset1.root.name}_backup_*"))
        for backup in backup_files:
            if backup.is_dir():
                shutil.rmtree(backup)

if __name__ == '__main__':
    unittest.main()
