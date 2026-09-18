'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-02-27 11:58:08
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-12 13:53:56
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/dataset_validation_test.py
Description: 

'''

import unittest
#import os
from pathlib import Path
#import json
#import jsonlines
import argparse
#import sys
import warnings

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager

def parse_args():
    parser = argparse.ArgumentParser(description='Dataset validation test')
    parser.add_argument('--root', type=str, required=True,
                      help='Path to the dataset directory')
    return parser.parse_args()

class TestDatasetValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test dataset path and create dataset manager instance"""
        # Get the command line arguments
        if not hasattr(cls, 'dataset_path'):
            # If running from command line, parse arguments
            args = parse_args()
            cls.dataset_path = Path(args.root)
        
        if not cls.dataset_path.exists():
            raise FileNotFoundError(f"Test dataset not found at {cls.dataset_path}")
        
        # Create dataset manager instance
        cls.dataset = LeRobotDatasetManager(
            repo_id="test_dataset",
            root=cls.dataset_path,
            local_files_only=True
        )
        print(f"\nValidating dataset at: {cls.dataset_path}")

    def test_check_consistency(self):
        """Test the check_consistency function"""
        # Capture warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.dataset.check_consistency()
            
            # Print all warnings for debugging
            for warning in w:
                print(f"Warning: {warning.message}")

def main():
    # Get command line arguments
    args = parse_args()
    
    # Set the dataset path as a class attribute
    TestDatasetValidation.dataset_path = Path(args.root)
    
    # Run the tests
    unittest.main(argv=['dummy'])

if __name__ == "__main__":
    main()