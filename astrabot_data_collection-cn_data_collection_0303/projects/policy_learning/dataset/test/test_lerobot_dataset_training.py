'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-02-12 13:04:12
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-12 21:12:03
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/test_dataset_loading.py
Description: /
'''
from robot_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset
from robot_common.utils.utils_fn import init_logging
from torch.utils.data import DataLoader

from tqdm import tqdm

def test_lerobot_dataset_training():
    dataset = LeRobotSingleDataset(
        "test",
        root="/scratch/hsy/code/data/xarm_dual/pour_1000_new",
        n_obs_steps=2,
        action_horizon=16,
        sample_fps=15,
        use_relative_action=True,
        action_relative_to_pose={
            "action_left": "observation_states_ee_pose_left",
            "action_right": "observation_states_ee_pose_right"
        }
    )

    dataloader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True
    )
    
    for batch in tqdm(dataloader):
        pass

if __name__ == "__main__":
    init_logging()
    test_lerobot_dataset_training()