'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-16 15:15:39
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-21 16:24:13
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/test_dataset_w_rerun.py
Description: 
'''

import random
#import time
from typing import List
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
#from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
from robot_learning.dataset.script.visualize_dataset import visualize_dataset
import argparse



def visualize_multiple_episodes(dataset: LeRobotDatasetManager, visualzied_episode_num: int = 50, episode_indices: List[int] = None):
    if episode_indices is None:
        episode_indices = random.sample(range(dataset.meta.total_episodes), min(visualzied_episode_num, dataset.meta.total_episodes))   

    try:
        for episode_index in episode_indices:
            print(f"\nVisualizing episode {episode_index}...")
            visualize_dataset(dataset, episode_index)
            
            # print("\nPress ENTER to continue to next episode, or type 'q'+ENTER to quit...")
            # user_input = input().strip().lower()
            
            # if user_input == 'q':
            #     print(f"Visualization stopped at episode {episode_index}")
            #     return False
            
        print("Dataset examination complete! Visualization Test passed")
        return True
            
    except Exception as e:
        print(f"Error during visualization: {e}")
        return False
        

def main(root_path=None):
    if root_path is None:
        root_path = "/home/zhexin/data/xarm_bean_feb_5/coffee_bean/feb_12"
    
    dataset = LeRobotDatasetManager(
        repo_id="coffee_test",
        root=root_path
    )

    visualize_multiple_episodes(dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize dataset episodes')
    parser.add_argument('--root', type=str, default=None, 
                        help='Root path to the dataset')
    args = parser.parse_args()
    
    main(args.root)

