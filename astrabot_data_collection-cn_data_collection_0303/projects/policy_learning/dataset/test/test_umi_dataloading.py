from robot_common.dataset.dataset_configs import (
    TrainLeRobotDatasetConfig
)
from robot_common.robot_setups.umi.umi_setup_configs import UmiSetupConfig

'''
--dataset.type=lerobot \
--dataset.root=/scratch/hsy/datasets/UMI_100_2025-07-30/ \
--dataset.load_additional_info=false \
--dataset.load_prompt=false \
--dataloader.collate_fn=prompts_as_list \
'''

dataset_config = TrainLeRobotDatasetConfig(
    root="/scratch/hsy/datasets/UMI_100_2025-07-30/",
    load_additional_info=False,
    load_prompt=False,
    # collate_fn="prompts_as_list",
)

umi_setup_config = UmiSetupConfig()

dataset = dataset_config.build(
    dataset_postprocess=umi_setup_config.data_transform.dataset_postprocessor,
    n_obs_steps=2,
    action_horizon=32,
    sample_fps=15.0,
    use_relative_action=True,
    action_relative_to_pose=umi_setup_config.robot.action_relative_to_pose,
    long_horizon_training=False,
)

print(dataset[0])


