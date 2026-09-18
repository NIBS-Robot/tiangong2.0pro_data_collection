'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-07-21 11:11:32
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-08-29 17:51:08
FilePath: /rndcode/projects/policy_learning/dataset/script/reencode_mp4.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
import os
import subprocess

# Set your root directory here
ROOT = "/home/zhexin/workspace/rndcode/projects/robot_data_collection/graph/data/pour-rice_250820"

def reencode_mp4_inplace(input_path):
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

for dirpath, dirnames, filenames in os.walk(ROOT):
    for filename in filenames:
        if filename.endswith(".mp4"):
            input_file = os.path.join(dirpath, filename)
            reencode_mp4_inplace(input_file)

print("All done!")