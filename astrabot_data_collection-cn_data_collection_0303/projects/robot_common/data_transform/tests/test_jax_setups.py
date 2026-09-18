'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-09-03 19:17:30
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-09-03 19:26:44
FilePath: /rndcode/projects/robot_common/tests/test_jax_setups.py
Description: 

'''
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualPI0JaxSetupConfig


def test_xarm_dual_pi0jax_setup_config():
    config = XarmDualPI0JaxSetupConfig()
    dataset_features = config.dataset_features
    post_dataset_features = config.post_dataset_features
    print('-'*100)
    for key, value in dataset_features.items():
        print(f"{key}: {value}")
    print('-'*100)
    for key, value in post_dataset_features.items():
        print(f"{key}: {value}")
    print('-'*100)
    # format print the dictionary


if __name__ == "__main__":
    test_xarm_dual_pi0jax_setup_config()