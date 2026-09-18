"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-13 11:22:46
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-19 11:52:47
FilePath: /code/projects/robot_learning/robot_learning/script/train_transporter_net.py
Description:
"""

import os
import numpy as np

from robot_learning.dataset.transporter_net_dataset import Dataset
import argparse

# import tensorflow as tf
import torch
import torch.backends.cudnn as cudnn

from policy_learning.transporter_net.non_equi_transporter import (
    TransporterAgent as non_equi_agent,
)
from policy_learning.transporter_net.equivariant_transporter import (
    TransporterAgent as equ_agent,
)
from policy_learning.transporter_net.utils.dataset_stats import (
    compute_dataset_stats,
    save_stats,
    load_stats,
)

# from networks.femi_transporter import TransporterAgent as femi_agent
# from networks.semi_transporter import TransporterAgent as semi_agent
# from networks.equivariant_transporter_tail import TransporterAgent as equ_agent_tail
# from networks.equivariant_transporter import TransporterAgent as equ_agent

parser = argparse.ArgumentParser(description="ravens")
parser.add_argument("--train_dir", type=str, default=".")
parser.add_argument("--data_dir", type=str, default=".")
parser.add_argument("--task", type=str, default="pick_and_place")
parser.add_argument("--n_demos", type=int, default=22)
parser.add_argument(
    "--n_steps", type=int, default=10000
)  # the total train step n_steps/intervel = epoch
parser.add_argument(
    "--interval", type=int, default=1000
)  # the training step for one epoch interval/n_demos = the number of resued data
parser.add_argument("--n_runs", type=int, default=1)  # not important
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--lite", action="store_true", default=False)
parser.add_argument("--load", type=int, default=0)
parser.add_argument("--angle_lite", action="store_true", default=False)
parser.add_argument("--equ", action="store_true", default=False)
parser.add_argument("--femi", action="store_true", default=False)
parser.add_argument("--semi", action="store_true", default=False)
parser.add_argument("--non", action="store_true", default=False)
parser.add_argument("--tail", action="store_true", default=False)
parser.add_argument("--init", action="store_true", default=False)
parser.add_argument("--cam_config", type=str, default=".")

# Dataset statistics arguments
parser.add_argument(
    "--compute_stats",
    action="store_true",
    default=False,
    help="Compute dataset statistics from training data",
)
parser.add_argument(
    "--stats_file",
    type=str,
    default="dataset_stats.npy",
    help="Path to save/load dataset statistics",
)
parser.add_argument(
    "--use_custom_stats",
    action="store_true",
    default=False,
    help="Use custom dataset statistics instead of simulation defaults",
)
parser.add_argument(
    "--stats_sample_size",
    type=int,
    default=None,
    help="Number of samples to use for computing statistics (None = use all)",
)

args = parser.parse_args()

"""
CUDA_VISIBLE_DEVICES=5 python train_transporter_net.py \
--data_dir /scratch/jihai/transporter_net_xyz_rpy \
--equ \
--task pick_and_place \
--interval 5000 \
--n_steps 100000 \
--cam_config /scratch/jihai/workspace/code/projects/robot_learning/robot_learning/data_collection_dora/graph/calibration_data/EYE_IN_HAND_calibration.json \
--compute_stats \
--init
"""


def load_hand_eye_calibration(file_path):
    """Load hand-eye calibration from a file"""

    # Check if file exists
    if not os.path.exists(file_path):
        print(f"[CalibrationNode] Hand-eye calibration file not found: {file_path}")
        return False

    # Load calibration data
    import json

    with open(file_path, "r") as f:
        hand_eye_data = json.load(f)

    # Set calibration parameters for JSON format
    try:
        # here the unit is meter
        camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
        camera_to_ee[:3, 3] = camera_to_ee[:3, 3] * 1000  # convert to mm
        intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
        distortion_coefficients = np.array(hand_eye_data["distortion_coefficients"])
        print(f"[CalibrationNode] Camera to end-effector: {camera_to_ee}")
        print(f"[CalibrationNode] Intrinsic matrix: {intrinsic_matrix}")
        print(f"[CalibrationNode] Distortion coefficients: {distortion_coefficients}")
    except Exception as e:
        print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
        return False
    config = {
        "intrinsics": intrinsic_matrix,
        "distortion_coefficients": distortion_coefficients,
        "camera_to_ee": camera_to_ee,
    }
    return config


def main(args):
    train_dataset = Dataset(args.data_dir)
    # cam_config = load_hand_eye_calibration(args.cam_config)
    bounds = np.array([[0.240, 0.500], [-0.205, 0.228], [0.0, 0.5]])
    # Handle dataset statistics
    dataset_stats = None
    if args.use_custom_stats or args.compute_stats:
        if args.compute_stats:
            print("=" * 50)
            print("Computing dataset statistics...")

            # Create a subset dataset if sample_size is specified
            if args.stats_sample_size is not None:
                # Sample episodes for statistics computation
                total_episodes = min(args.stats_sample_size, train_dataset.n_episodes)
                episode_indices = np.random.choice(
                    train_dataset.n_episodes, size=total_episodes, replace=False
                )
                print(
                    f"Computing statistics from {total_episodes} episodes (sampled from {train_dataset.n_episodes})"
                )

                # Create a temporary dataset with selected episodes
                import copy

                temp_dataset = copy.deepcopy(train_dataset)
                temp_dataset.set(episode_indices)
                dataset_stats = compute_dataset_stats(temp_dataset, bounds)
            else:
                print(
                    f"Computing statistics from all {train_dataset.n_episodes} episodes"
                )
                dataset_stats = compute_dataset_stats(train_dataset, bounds)

            if dataset_stats is not None:
                save_stats(dataset_stats, args.stats_file)
                print(f"Statistics saved to: {args.stats_file}")
            else:
                print("Failed to compute statistics!")
                dataset_stats = None

        elif args.use_custom_stats:
            if os.path.exists(args.stats_file):
                print(f"Loading dataset statistics from: {args.stats_file}")
                dataset_stats = load_stats(args.stats_file)
                print(f"Loaded statistics:")
                print(
                    f"Color - Mean: {dataset_stats['color_mean']:.8f}, Std: {dataset_stats['color_std']:.8f}"
                )
                print(
                    f"Depth - Mean: {dataset_stats['depth_mean']:.8f}, Std: {dataset_stats['depth_std']:.8f}"
                )
            else:
                print(f"Statistics file not found: {args.stats_file}")
                print("Falling back to simulation default statistics.")
                dataset_stats = None

        print("=" * 50)

    for train_run in range(args.n_runs):
        name = f"{args.task}-{args.n_demos}-{train_run}"
        print('name',name)
        # set seed
        np.random.seed(train_run + 1)
        torch.set_num_threads(train_run + 1)
        torch.manual_seed(train_run + 1)
        cudnn.benchmark = False
        cudnn.deterministic = True

        # Limit random sampling during training to a fixed dataset.
        max_demos = train_dataset.n_episodes
        print("max_demos", max_demos)
        # Use all episodes
        episodes = range(max_demos)
        print("using all episodes:", episodes)
        train_dataset.set(episodes)
        print(
            "use all {} demos and train {} steps per epoch".format(
                max_demos, args.interval
            )
        )

        if args.non:
            print("no equivariant agent")
            agent = non_equi_agent(
                name=name,
                task=args.task,
                root_dir=args.data_dir,
                load=args.load,
                dataset_stats=dataset_stats,
            )
        elif args.equ:
            print("using equivariant agent")
            agent = equ_agent(
                name='pick_and_place_equ',
                task=args.task,
                root_dir=args.data_dir,
                load=args.load,
                dataset_stats=dataset_stats,
                init=args.init,
            )

        while agent.total_steps < args.n_steps:
            for _ in range(args.interval):
                agent.train(train_dataset)
            agent.save()


if __name__ == "__main__":
    main(args)
