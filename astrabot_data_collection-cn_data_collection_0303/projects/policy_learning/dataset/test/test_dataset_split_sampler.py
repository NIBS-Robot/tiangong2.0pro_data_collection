from robot_learning.dataset.dataset_sampler import EpisodeLabeledSegmentSampler
from robot_learning.dataset.lerobot_dataset import LeRobotDataset
import pytest
import os
import torch
from torch.utils.data import DataLoader
# import torchvision.transforms.v2


def test_dataset_split_sampler():
    dataset_path = "/scratch/hsy/code/policy_learning_pipline/data/task1_0321"
    if not os.path.exists(dataset_path):
        pytest.skip(f"Dataset path {dataset_path} does not exist, skipping test")
    
    # Initialize dataset with configuration from evt1c_rel.yaml
    shape_meta = {
        "observation_images_head": {
            "dtype": "video",
            "shape": [3, 224, 224],
            "names": ["height", "width", "channel"],
            "hz": 30
        },
        "observation_images_left_wrist": {
            "dtype": "video",
            "shape": [3, 224, 224],
            "names": ["height", "width", "channel"],
            "hz": 30
        },
        "observation_images_right_wrist": {
            "dtype": "video",
            "shape": [3, 224, 224],
            "names": ["height", "width", "channel"],
            "hz": 30
        },
        "observation_images_chest": {
            "dtype": "video",
            "shape": [3, 224, 224],
            "names": ["height", "width", "channel"],
            "hz": 30
        },
        "observation_states_ee_pose_left": {
            "dtype": "float32",
            "shape": [9],
            "rep": "rotation_6d",
            "names": ['x', 'y', 'z', 'a11', 'a12', 'a13', 'a21', 'a22', 'a23'],
            "hz": 50
        },
        "observation_states_ee_pose_right": {
            "dtype": "float32",
            "shape": [9],
            "rep": "rotation_6d",
            "names": ['x', 'y', 'z', 'a11', 'a12', 'a13', 'a21', 'a22', 'a23'],
            "hz": 50
        },
        "observation_states_joint_angle_left": {
            "dtype": "float32",
            "shape": [7],
            "names": None,
            "hz": 50
        },
        "observation_states_joint_angle_right": {
            "dtype": "float32",
            "shape": [7],
            "names": None,
            "hz": 50
        },
        "observation_states_gripper_left": {
            "dtype": "float32",
            "shape": [1],
            "names": None,
            "hz": 50
        },
        "observation_states_gripper_right": {
            "dtype": "float32",
            "shape": [1],
            "names": None,
            "hz": 50
        },
        "action": {
            "dtype": "float32",
            "shape": [20],
            "rep": "rotation_6d",
            "compose": ["action_left", "action_right"],
            "relative_to_pose": ["observation_states_ee_pose_left", "observation_states_ee_pose_right"],
            "names": ['x', 'y', 'z', 'a11', 'a12', 'a13', 'a21', 'a22', 'a23', 'gripper']
        }
    }
    
    # Image transforms as specified in the config
    # image_transforms = [
    #     {
    #         "type": "RandomCrop",
    #         "image_shape": [3, 224, 224],
    #         "crop_square": False,
    #         "ratio": 0.9,
    #         "resize": True
    #     },
    #     torchvision.transforms.v2.ColorJitter(
    #         brightness=0.2,
    #         contrast=0.2,
    #         hue=0.02,
    #         saturation=0.1
    #     ),
    #     torchvision.transforms.v2.RandomAdjustSharpness(
    #         sharpness_factor=2,
    #         p=1
    #     )
    # ]
    
    # Create dataset exactly as in the config
    dataset = LeRobotDataset(
        load_shape_meta=shape_meta,
        repo_id="xarm_wsg/coffee_bean",
        root=dataset_path,
        episodes="0:10",
        load_labels=["success", "recovered"],
        image_transforms=None,
        obs_step=2,  # Using placeholder value since ${n_obs_steps} is not defined
        action_horizon=16,  # Using placeholder value since ${horizon} is not defined
        sample_fps=15.0,
        tolerance_s=1.0e-3,
        cache_video_frames="all",
        cache_frame_size=[240, 320],
        cache_video_workers=8,
        composed_action_output=True,
        debug_sampling=False,
        local_files_only=True
    )
    print(f"[LeRobotDataset] :Length of dataset: {len(dataset)}")

    dataset.skip_video_frame_query = True

    sampled_data = dataset[0]
    for key, value in sampled_data.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}")
        else:
            print(f"{key}: {value}")

    # breakpoint()

    sampler = EpisodeLabeledSegmentSampler(
        dataset=dataset,
        label_key="breakpoints",
        load_segments=[2]
    )

    dataloader = DataLoader(dataset, batch_size=4, sampler=sampler)
    print(f"[DataLoader] :Length of dataloader: {len(dataloader)}")


if __name__ == "__main__":
    test_dataset_split_sampler()


