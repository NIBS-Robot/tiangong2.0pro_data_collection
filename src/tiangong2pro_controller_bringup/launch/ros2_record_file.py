#!/usr/bin/env python3

import os
import subprocess
import time
import shutil
import datetime
from pathlib import Path
from natsort import natsorted


# ======= 配置参数 =======
bag_dir = Path("./ros2_bags")  # 存放rosbag的路径
# 要录制的topic，根据实际需要修改
topics = [
    "/joint_states",
    "/left_arm_controller/state",
    "/right_arm_controller/state"
]
max_files = 5                      # 最多保留5个bag文件夹
recording_duration = 300            # 每个bag文件录制时长（秒）
overlap_duration = 5               # 重叠录制时间（秒）

# ======= 启动 ros2 bag record =======
def start_ros2_bag():
    # 创建新的输出目录
    output_dir = bag_dir / f"rosbag2_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    bag_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "ros2", "bag", "record",
        "--output", str(output_dir),
    ]
    # 添加要录制的话题
    # cmd.extend(topics)
    cmd.extend(["--all"])
    
    print(f"执行命令: {' '.join(cmd)}")
    # return subprocess.Popen(cmd), output_dir
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    ), output_dir

# ======= 删除旧bag子目录 =======
def cleanup_old_bags():
    # 获取所有bag文件夹并按时间排序（从新到旧）
    bags = sorted([p for p in bag_dir.glob("rosbag2_*") if p.is_dir()], 
                 key=lambda x: x.stat().st_mtime, 
                 reverse=True)
    
    # 如果文件数超过限制，删除最旧的文件
    if len(bags) > max_files:
        # 保留最新的max_files个文件
        bags_to_keep = bags[:max_files]
        bags_to_delete = bags[max_files:]
        
        # 删除旧文件
        for old_bag in bags_to_delete:
            try:
                print(f"🗑️ 删除旧包: {old_bag}")
                shutil.rmtree(old_bag)
            except Exception as e:
                print(f"删除文件 {old_bag} 时出错: {e}")

# ======= 主循环 =======
def main():
    print("🚀 启动 ros2 bag record ...")
    print(f"录制话题: {topics}")
    print(f"每个文件录制时长: {recording_duration}秒")
    print(f"重叠录制时间: {overlap_duration}秒")
    
    try:
        proc1 = None
        proc2 = None
        
        while True:
            # 启动第一个录制
            if proc1 is None or proc1.poll() is not None:
                proc1, output_dir1 = start_ros2_bag()
                print(f"🚀 启动第一个录制: {output_dir1}")
            
            # 等待指定时长后启动第二个录制
            time.sleep(recording_duration - overlap_duration)
            
            # 启动第二个录制
            if proc2 is None or proc2.poll() is not None:
                proc2, output_dir2 = start_ros2_bag()
                print(f"🚀 启动第二个录制: {output_dir2}")
            
            # 等待重叠时间后结束第一个录制
            time.sleep(overlap_duration)
            
            # 结束第一个录制
            if proc1 and proc1.poll() is None:
                print(f"🛑 结束第一个录制: {output_dir1}")
                proc1.terminate()
                proc1.wait()
                proc1 = None
            
            # 清理旧文件
            cleanup_old_bags()
            
            # 稍作等待
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("🛑 中止 rosbag 录制")
        if proc1 and proc1.poll() is None:
            proc1.terminate()
        if proc2 and proc2.poll() is None:
            proc2.terminate()
    except Exception as e:
        print(f"录制出错: {e}")
        if proc1 and proc1.poll() is None:
            proc1.terminate()
        if proc2 and proc2.poll() is None:
            proc2.terminate()

if __name__ == "__main__":
    main()
