'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-26 20:18:26
LastEditors: junhao.tu
LastEditTime: 2025-06-23 01:35:59
FilePath: /code/projects/robot_learning/robot_learning/dataset/script/consolidate_dataset.py
Description: Consolidate the dataset after data collection.
- Convert the images to video.
- Convert the depth images to zarr.
- Calculate the dataset statistics.
'''
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
import argparse
import os
import subprocess
from pycsghub.repository import Repository


def reencode_mp4_inplace(input_path):
    """Re-encode MP4 file to H.264 format in place."""
    tmp_output = input_path + ".tmp_h264.mp4"
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-level", "4.0",
        "-movflags", "+faststart",
        tmp_output
    ]
    print(f"Re-encoding: {input_path} -> {tmp_output}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode == 0:
        os.replace(tmp_output, input_path)
        print(f"Success: {input_path} (overwritten with H.264)")
        return True
    else:
        print(f"Failed: {input_path}")
        print(result.stderr.decode())
        if os.path.exists(tmp_output):
            os.remove(tmp_output)
        return False


def reencode_all_mp4_files(root_path):
    """Re-encode all MP4 files in the given root directory and subdirectories."""
    print(f"Starting re-encoding of all MP4 files in: {root_path}")
    
    total_files = 0
    successful_files = 0
    
    for dirpath, dirnames, filenames in os.walk(root_path):
        for filename in filenames:
            if filename.endswith(".mp4"):
                input_file = os.path.join(dirpath, filename)
                total_files += 1
                if reencode_mp4_inplace(input_file):
                    successful_files += 1
    
    print(f"Re-encoding completed! {successful_files}/{total_files} files processed successfully.")


parser = argparse.ArgumentParser()
parser.add_argument("--path", type=str)
parser.add_argument("--encoder", type=str, default="ffmpeg")
parser.add_argument("--repo_id", type=str, default="astrabot/dataset1")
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
)

# Re-encode MP4 files if using cv2 encoding method
if dataset.video_encode_method == "cv2":
    print("\nCV2 encoding method detected. Starting H.264 re-encoding process...")
    reencode_all_mp4_files(args.path)
    print("Dataset consolidation and re-encoding completed!")
else:
    print("Dataset consolidation completed!")


# token = "your access token"
token = "504f5c535db34fbdbdeab6503014c1b4"
endpoint = "http://csghub.astrabot.com:8080"
repo_type = "dataset"
user_name = "shared"

r = Repository(
    repo_id=args.repo_id,
    upload_path=args.path,
    user_name=user_name,
    token=token,
    repo_type=repo_type,
    endpoint=endpoint,
)

print(f"Uploading dataset to {r.repo_id} at {r.endpoint}...")
r.upload()