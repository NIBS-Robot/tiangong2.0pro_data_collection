'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-14 17:19:05
FilePath: /rndcode/projects/policy_learning/script/tests/test_in_dataset_action_conversion.py
Description: 

'''
# import argparse
from robot_common.utils.utils_fn import init_logging
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualSetupConfig
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualPoints4DataCfg
# from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig
import time

def main():
    robot_setup = XarmDualSetupConfig(
        # data_transform=XarmDualPoints4DataCfg()
    )

    overall_start_time = time.time()
    dataset_features = robot_setup.dataset_features
    print("Time taken to get dataset features:", time.time() - overall_start_time)
    start_time = time.time()
    post_dataset_features = robot_setup.post_dataset_features
    print("Time taken to get post dataset features:", time.time() - start_time)
    start_time = time.time()
    policy_features, policy_actions = robot_setup.policy_features
    print("Time taken to get policy features:", time.time() - start_time)
    print(f"Time taken to get features: {time.time() - overall_start_time} seconds")
    print("Dataset features:")
    for key, feature_meta in dataset_features.items():
        print(f"  {key}: {feature_meta}")
    print("Post dataset features:")
    # Formatted print the dataset features.
    for key, feature_meta in post_dataset_features.items():
        print(f"  {key}: {feature_meta}")
    print("Policy features:")
    # Formatted print the policy features.
    for key, feature_meta in policy_features.items():
        print(f"  {key}: {feature_meta}")
    print("Policy actions:")
    for key, feature_meta in policy_actions.items():
        print(f"  {key}: {feature_meta}")
    


if __name__ == "__main__":
    init_logging()
    main()