'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-26 20:18:26
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-01 10:49:18
FilePath: /robot_learning/robot_learning/dataset/script/consolidate_dataset.py
Description: Consolidate the dataset after data collection.
- Convert the images to video.
- Convert the depth images to zarr.
- Calculate the dataset statistics.
'''
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--path", type=str)
parser.add_argument("--encoder", type=str, default="ffmpeg")
args = parser.parse_args()

dataset = LeRobotDatasetManager(
    repo_id="astra/dataset",
    root=args.path,
    local_files_only=True,
    tolerance_s=1e-3,
    video_encode_method="cv2"  # ADDED: "ffmpeg" or "cv2"
)

dataset.consolidate(
    run_compute_stats=True,
    keep_image_files=True,
    encode_depth_files=True,
    keep_depth_files=True,
    save_depth_images=True,
    save_depth_videos=True,
)
