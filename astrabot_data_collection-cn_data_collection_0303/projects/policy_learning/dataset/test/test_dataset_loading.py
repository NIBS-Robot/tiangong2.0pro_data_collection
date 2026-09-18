'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-02-12 13:04:12
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-12 21:12:03
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/test_dataset_loading.py
Description: /
'''
from robot_learning.dataset.lerobot_dataset import LeRobotDataset
# import pytest
from omegaconf import OmegaConf
import hydra

def test_termination_dataset_loading():
    # Create a minimal config using OmegaConf
    config = OmegaConf.create({
        "_target_": "robot_learning.dataset.lerobot_dataset.LeRobotDataset",
        "load_shape_meta": {
            "observation_images_d455": {
                "dtype": "video",
                "shape": [3, 224, 224],
                "names": ["height", "width", "channel"],
                "hz": 30
            },
            "observation_images_gopro": {
                "dtype": "video",
                "shape": [3, 224, 224],
                "names": ["height", "width", "channel"],
                "hz": 30
            },
            "observation_states_ee_pose": {
                "dtype": "float32",
                "shape": [9],
                "rep": "rotation_6d",
                "names": ['x', 'y', 'z', 'a11', 'a12', 'a13', 'a21', 'a22', 'a23'],
                "hz": 50
            },
            "observation_states_joint_angle": {
                "dtype": "float32",
                "shape": [7],
                "names": None,
                "hz": 50
            },
            "observation_states_gripper_position": {
                "dtype": "float32",
                "shape": [1],
                "names": None,
                "hz": 50
            },
            "action": {
                "dtype": "float32",
                "shape": [11],  # In position - rotation6d - gripper - termination flag, adding up to 11.
                "rep": "rotation_6d",
                "compose": ["action", "termination"],  # Change aciton compose here.
                "relative_to_pose": ["observation_states_ee_pose", None],
                "names": ['x', 'y', 'z', 'a11', 'a12', 'a13', 'a21', 'a22', 'a23', 'gripper', 'termination']
            }
        },
        "repo_id": "astra/xarm_coffee",
        "root": "/media/qtus/t7-hsy/datasets/xarm_wsg/coffee/jan_28_termination",
        "episodes": [0, 1],
        "load_labels": None,
        "image_transforms": [
            {
                "type": "RandomCrop",
                "image_shape": [3, 224, 224],
                "crop_square": True,
                "ratio": 0.95,
                "resize": True
            },
            {
                "_target_": "torchvision.transforms.v2.ColorJitter",
                "brightness": 0.2,
                "contrast": 0.2,
                "hue": 0.02,
                "saturation": 0.1
            },
            {
                "_target_": "torchvision.transforms.v2.RandomAdjustSharpness",
                "sharpness_factor": 2,
                "p": 1
            }
        ],
        "obs_step": 2,  # Assuming n_obs_steps=1
        "action_horizon": 16,  # Assuming horizon=10
        "sample_fps": 15.0,
        "tolerance_s": 1.0e-3,
        "cache_video_frames": "all",
        "cache_frame_size": [240, 320],
        "cache_video_workers": 4,
        "debug_sampling": False,
        "local_files_only": True,
        "composed_action_output": True
    })
    print(f"[LeRobotDataset] Config: {config}")
    # Initialize the dataset
    dataset: LeRobotDataset = hydra.utils.instantiate(config)
    import torch
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False)
    
    batch = next(iter(data_loader))
    # for key, value in batch.items():
    #     print(f"[test] Key: {key}, Value: {value.shape}")
    # print(batch["action"].shape)
    # print(batch["action"])
    # print(batch["termination"])
    normalizer = dataset.get_normalizer()
    normalized_batch = normalizer(batch)
    recovered_batch = normalizer.unnormalize(normalized_batch)
    
    for key, value in recovered_batch.items():
        # check if the recovered batch is close to the original batch
        assert torch.allclose(value, batch[key], atol=1e-3)
    
    normalized_action = normalizer["action"](batch["action"])
    print(f"[test] Normalized action: {normalized_action.shape}")
    
    # # Add basic assertions to verify initialization
    # assert dataset is not None
    # assert dataset.root == config.root
    # assert dataset.load_labels == config.load_labels
    # assert dataset.sample_fps == config.sample_fps


if __name__ == "__main__":
    test_termination_dataset_loading()