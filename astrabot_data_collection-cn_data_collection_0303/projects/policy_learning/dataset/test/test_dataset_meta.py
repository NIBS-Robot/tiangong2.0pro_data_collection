'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-04-04 11:12:51
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-09 23:14:40
FilePath: /code/projects/robot_learning/robot_learning/dataset/test/test_dataset_meta.py
Description: 

'''
from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata


def test_load_existing_dataset():
    # Load existing dataset
    dataset = LeRobotDatasetMetadata(
        repo_id="test/dataset",  # This doesn't matter for local files
        root="/home/qtus-szx/Data/dataset_2025-03-28_19-53-06",
        local_files_only=True
    )
    
    # Print the subtasks
    print("Loaded subtasks:")
    print(dataset.subtasks)
    print(dataset.task_to_task_index)
    print(dataset.subtask_to_subtask_index)


if __name__ == "__main__":
    test_load_existing_dataset()