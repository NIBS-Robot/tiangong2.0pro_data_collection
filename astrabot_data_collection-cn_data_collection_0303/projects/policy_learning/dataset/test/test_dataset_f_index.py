'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-17 16:16:15
LastEditors: Zhexin Shen
LastEditTime: 2025-02-17 16:16:15
FilePath: /code/policy_learning_pipline/robot_learning/dataset/unit_tests/test_dataset_f_index.py
Description: Test the create_dataset_f_index function
'''
import unittest
#import os
#import shutil
#import torch
#from pathlib import Path

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager


class TestDatasetFIndex(unittest.TestCase):
    def setUp(self):
        # Set up test data path
        self.data_path = "/scratch/boston_data/xarm_wsg/coffee/jan_26"
        
        # Initialize dataset manager
        self.dataset_manager = LeRobotDatasetManager(
            repo_id="ZhexinShen/xarm_wsg_stir_dataset",
            root=self.data_path,
            local_files_only=True
        )

    def test_create_dataset_f_index(self):
        # Create a new dataset with only episodes
        index = [12, 20, 27]
        new_dataset = self.dataset_manager.create_dataset_f_index(index)
        
        # Check that the new dataset has correct number of episodes
        self.assertEqual(new_dataset.num_episodes, 3)
        
        # Check that episodes are correctly indexed
        for i in range(3):
            print(i)
            self.assertEqual(new_dataset.meta.episodes[i]["episode_index"], i)
        
        # Check total frames is correct
        expected_frames = sum(self.dataset_manager.meta.episodes[i]["length"] for i in index)
        self.assertEqual(new_dataset.num_frames, expected_frames)
        
        # Clean up the new dataset directory
        # if os.path.exists(new_dataset.root):
        #     shutil.rmtree(new_dataset.root)


if __name__ == '__main__':
    unittest.main()
