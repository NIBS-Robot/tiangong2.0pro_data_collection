'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-30 05:25:28
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-31 00:22:42
FilePath: /rndcode/projects/policy_learning/dataset/test/test_multi_lerobotdataset.py
Description: 

Test the multi-dataset config.

python -m policy_learning.dataset.test.test_multi_lerobotdataset \
    --datasets='[{"root": "/scratch/hsy/datasets/pack_pink_box_to_bag/"},{"root": "/scratch/hsy/datasets/zipping_bag/"},{"root": "/scratch/hsy/datasets/serve_pasta_0612"},{"root": "/scratch/hsy/datasets/chess_play2/"}]'\
    --uncommon_feature_handling='discard'
'''

import logging
from policy_learning.config import parser
from robot_common.dataset.dataset_configs import TrainLeRobotMultiDatasetConfig
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
# from policy_learning.dataset.lerobot_dataset_training import LeRobotMultiDataset


# Set logging level to debug.
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


@parser.wrap()
def main(cfg: TrainLeRobotMultiDatasetConfig):
    # Get the robot setup config  to get the dataset postprocess.
    ignore_feature_keys = [
        "observation_images_left_eye",
        "observation_images_right_eye_mask",
        "observation_images_chest",
        "observation_states_joint_angle_right",
        "observation_states_joint_angle_left",
        
    ]
    robot_setup_cfg = RobotSetupConfig.get_task_config(
        "xarm_dual",
        ignore_feature_keys=ignore_feature_keys
    )
    # print("resolved dataset config: ", robot_setup_cfg.policy_features)
    dataset_postprocess = robot_setup_cfg.data_transform.dataset_postprocessor

    multi_dataset = cfg.build(
        dataset_postprocess=dataset_postprocess,
        n_obs_steps=1,
        action_horizon=50,
        sample_fps=15,
        use_relative_action=True,
        action_relative_to_pose={
            "action_left": "observation_states_ee_pose_left",
            "action_right": "observation_states_ee_pose_right",
        },
        long_horizon_training=True,
        ignore_feature_keys=ignore_feature_keys,
    )
    for key, value in multi_dataset.stats.items():
        print(f"{key} Stats: {value}")
    # # print(dataset)
    # print("Length of dataset: ", len(multi_dataset))
    # for i, dataset in enumerate(multi_dataset.datasets):
    #     print(f"Length of dataset {i}: {len(dataset)}")
    #     print(dataset.meta.skills)
    #     print(dataset.meta.skill_ids)

    # Test load the edge cases.
    accumulated_length = 0
    for i in range(len(multi_dataset.datasets) - 1):
        print(f"Getting last of dataset {i}: ")
        this_dataset_length = len(multi_dataset.datasets[i])
        accumulated_length += this_dataset_length
        data = multi_dataset[accumulated_length-1]
        for key, value in data.items():
            try:
                print(f"{key}: {value.shape}")
            except:
                print(f"{key}: {value}")

        print(f"Getting first of dataset {i+1}: ")
        data = multi_dataset[accumulated_length]
        for key, value in data.items():
            try:
                print(f"{key}: {value.shape}")
            except:
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()