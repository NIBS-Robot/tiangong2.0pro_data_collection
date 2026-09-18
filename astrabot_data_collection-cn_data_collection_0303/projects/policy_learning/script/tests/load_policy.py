'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-27 00:38:27
FilePath: /rndcode/projects/policy_learning/script/tests/load_policy.py
Description: 

'''
# import argparse
import logging
from robot_common.utils.utils_fn import init_logging
from pathlib import Path
from robot_common.dataset.dataset_configs import (
    TrainLeRobotDatasetConfig,
    TrainLeRobotMultiDatasetConfig, 
)
from policy_learning.policy.factory import make_training_policy
# from policy_learning.policy import PreTrainedConfig
# from policy_learning.policy.factory import make_training_policy
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualSetupConfig
# from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualPoints4DataCfg
# from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig
from policy_learning.policy.diffpo.dit_policy_config import DiffPoViTMAEDiTConfig
from torch.utils.data import DataLoader
from policy_learning.training.collate.dataset_collate_fn import PromptAsListCollator
from tqdm import tqdm

# python ./projects/ray_cluster/job_submit_cli.py \
#     --submission-id smolvla_pt_12_chest \
#     --num-gpus 1 \
#     --num-cpus 20 \
#     --runtime-env-yaml projects/ray_cluster/ray_custom_scripts/runtime_env.yaml \
#     --output-dir outputs \
#     --data data_backup/packing_stage1_250805 \
#     --data data_backup/packing_stage1_250806 \
#     --data data_backup/packing_stage2_250811 \
#     --data data_backup/packing_stage2_250814 \
#     --data data_backup/original_datasets/package_glasses_0702 \
#     --data data_backup/original_datasets/pack_pink_box_to_bag \
#     --data data_backup/original_datasets/packing_0716 \
#     --data data_backup/original_datasets/zipping_bag \
#     --data data_backup/xarm_mobile_dual/chess_play2 \
#     --data data_backup/xarm_mobile_dual/scoop_both_bowls_0626 \
#     --data data_backup/xarm_mobile_dual/scoop_pasta_0625 \
#     --data data_backup/xarm_mobile_dual/serve_pasta_0612 \
#     --description "'SmolVLA pretraining with chest camera included, using 12 datasets.'" \
#     ./projects/ray_cluster/smolvla_pretrain_chest.bash

def main():
    dataset_roots = [
        # "/home/hsy/workspace/rndcode/data/packing_stage2_250811",
        "/home/hsy/workspace/rndcode/data/packing_stage2_250811",
        # "/scratch/data_backup/packing_stage1_250806",
        # "/scratch/data_backup/packing_stage2_250811",
        # "/scratch/data_backup/packing_stage2_250814",
        # "/scratch/data_backup/original_datasets/pack_pink_box_to_bag",
        # "/scratch/data_backup/original_datasets/packing_0716",
        # "/scratch/data_backup/original_datasets/zipping_bag",
        # "/scratch/data_backup/xarm_mobile_dual/chess_play2",
        # "/scratch/data_backup/xarm_mobile_dual/scoop_both_bowls_0626",
        # "/scratch/data_backup/xarm_mobile_dual/scoop_pasta_0625",
        # "/scratch/data_backup/xarm_mobile_dual/serve_pasta_0612",
    ]
    # pretrained_path = Path(
    #     "/scratch/hsy/rndcode/data/069999/pretrained_model"
    # )
    policy_config = DiffPoViTMAEDiTConfig(
        
    )
    policy_config.obs_encoder.model_id = "/home/hsy/workspace/hf_tests/mae_packing0805-0806/vitmae_packing0805-0806/"

    # Make datasets
    robot_setup_config = XarmDualSetupConfig(
        # data_transform=XarmDualPoints4DataCfg(),
        ignore_feature_keys=["observation_images_left_eye",],
    )

    dataset_config = TrainLeRobotMultiDatasetConfig(
        datasets=[TrainLeRobotDatasetConfig(root=root) for root in dataset_roots],
        # select_stats_from_datasets=[0,1],
        load_additional_info=True,
        # load_padding_mask=True,
        # select_stats_from_datasets=[0,1,2,3],
        load_prompt=False,
        uncommon_feature_handling='fill',
        # image_stats_preset="imagenet",
    )

    training_dataset = dataset_config.build(
        robot_setup_config=robot_setup_config,
        policy_config=policy_config,
        long_horizon_training=True,
    )
    print(training_dataset.stats)

    policy, _ = make_training_policy(
        cfg=policy_config,
        device="cuda",
        dataset_stats=training_dataset.stats,
        robot_setup=robot_setup_config,
        use_compile=True,
    )
    # print("policy", policy)
    for name, param in policy.named_parameters():
        print(name, param.shape, param.dtype, param.requires_grad)
    # Print number of parameters.
    num_params = sum(p.numel() for p in policy.parameters())
    print(f"Number of parameters: {num_params}")
    # Number of trainable parameters.
    num_trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_trainable_params}")
    
    print(policy.model.visual_encoders.keys())



    # # Traverse the dataset.
    dataloader = DataLoader(
        training_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        # collate_fn=PromptAsListCollator(),
    )
    for i, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc="Loading dataset"):
        logging.info(f"--------------------------------")
        for key in batch:
            if key.startswith("padding_mask"):
                print(key, ~batch[key][:, -1].bool())
    return


if __name__ == "__main__":
    # logging.info(f"--------------------------------")
    init_logging(level=logging.INFO)
    main()