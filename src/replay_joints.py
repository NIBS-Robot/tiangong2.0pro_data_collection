#!/usr/bin/env python3
"""
Gazebo 仿真关节数据重放脚本

从 parquet 数据集中读取记录的关节角度，
通过 ForwardController 发送到 Gazebo 仿真中的机器人。

用法:
    source venv_replay/bin/activate
    python3 replay_joints.py [--episode 0] [--speed 1.0] [--loop]

依赖:
    pip install pandas pyarrow
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


# ============================================================
# 配置
# ============================================================
DATASET_DIR = Path(__file__).parent / "dataset/dataset_2026-08-11_10-35-25"
DATA_GLOB = "data/chunk-000/episode_*.parquet"

# ── 回零等待时间（秒） ──────────────────────────────
HOME_DURATION = 2.0  # 发送 HOME_POSITION 后的等待时间

# ── 重放频率（Hz） ──────────────────────────────────
REPLAY_HZ = 15.0  # 数据采集频率

# ── 初始位置（14 个关节的目标角度，单位 rad） ──────────────────
HOME_POSITION = np.array([
 -0.35712398404387014,
 1.1576514454734814,
 0.8974501962929281,
 1.1423325582217554,
 1.5101815271324153,
 1.5218114601005581,
 -1.0401528836509117,
 -0.5074742229182324,
 -0.19193459985650554,
 0.2791563052189388,
 -2.11409810807681,
 -1.2949655264947932,
 -0.09348929445376301,
 0.07331402980913343
], dtype=np.float64)

# 关节索引映射 (与 ForwardController 的 joints 参数一致)
# astrabot_arm_forward_position_controller: 14 joints
#   left_arm_1~7, right_arm_1~7
ARM_JOINT_ORDER = [
    "left_arm_1_joint",
    "left_arm_2_joint",
    "left_arm_3_joint",
    "left_arm_4_joint",
    "left_arm_5_joint",
    "left_arm_6_joint",
    "left_arm_7_joint",
    "right_arm_1_joint",
    "right_arm_2_joint",
    "right_arm_3_joint",
    "right_arm_4_joint",
    "right_arm_5_joint",
    "right_arm_6_joint",
    "right_arm_7_joint",
]

# 夹爪映射: 数据集 0=打开, 1=闭合 → 关节位置 0~0.045m
GRIPPER_MAX = 0.045  # 夹爪关节最大行程 (米)


class JointReplayNode(Node):
    """从 parquet 数据重放关节角度到 Gazebo 仿真

    使用 action_left / action_right 中的关节角相对变化（增量），
    从 HOME_POSITION 出发累积重放。
    """

    def __init__(self, episode_idx: int, speed: float = 1.0, loop: bool = False,
                 dataset_dir: Path = None):
        super().__init__("joint_replay_node")

        self.episode_idx = episode_idx
        self.speed = speed
        self.loop = loop
        self.dataset_dir = dataset_dir or DATASET_DIR

        # 发布者 — 与 ForwardController 话题对接
        self.arm_pub = self.create_publisher(
            Float64MultiArray, "/astrabot_arm_forward_position_controller/commands", 10
        )
        self.head_pub = self.create_publisher(
            Float64MultiArray, "/astrabot_neck_forward_controller/commands", 10
        )
        self.left_gripper_pub = self.create_publisher(
            Float64MultiArray, "/left_gripper_controller/commands", 10
        )
        self.right_gripper_pub = self.create_publisher(
            Float64MultiArray, "/right_gripper_controller/commands", 10
        )

        # 加载数据（action 增量）
        self.actions = self._load_episode(episode_idx)
        if self.actions is None:
            self.get_logger().error(f"无法加载 episode {episode_idx:06d}")
            sys.exit(1)

        self.get_logger().info(
            f"加载 episode {episode_idx:06d}: {len(self.actions)} 帧, "
            f"速度 x{speed:.1f}"
        )

        # 时间戳提取
        self.timestamps = np.array([a["timestamp"] for a in self.actions])
        self.timestamps -= self.timestamps[0]  # 从 0 开始

        # ── 回零阶段 ──
        self.get_logger().info(f"发送 HOME_POSITION，等待 {HOME_DURATION}s ...")
        self._send_home()
        self._home_start_time = time.time()
        self._homed = False

        # 当前关节角（从 HOME_POSITION 出发）
        self.current_joint_left = HOME_POSITION[0:7].copy()
        self.current_joint_right = HOME_POSITION[7:14].copy()

        self.frame_idx = 0
        self.start_time = None

        # 定时器（10 ms）
        self.timer = self.create_timer(0.01, self._replay_callback)

    def _load_episode(self, episode_idx: int):
        """加载指定 episode 的 parquet 数据，提取 action 增量"""
        parquet_path = self.dataset_dir / "data" / "chunk-000" / f"episode_{episode_idx:06d}.parquet"
        if not parquet_path.exists():
            self.get_logger().error(f"文件不存在: {parquet_path}")
            return None

        df = pd.read_parquet(str(parquet_path))

        actions = []
        for _, row in df.iterrows():
            action_left = np.array(row["action_left"], dtype=np.float64)
            action_right = np.array(row["action_right"], dtype=np.float64)
            a = {
                "timestamp": float(row["timestamp"]),
                # action[0:7] = 7 个关节角增量, action[7] = 夹爪状态 (0=打开, 1=闭合)
                "delta_joint_left": action_left[0:7].copy(),
                "delta_joint_right": action_right[0:7].copy(),
                "gripper_left": float(action_left[7]),
                "gripper_right": float(action_right[7]),
            }
            actions.append(a)

        return actions

    def _send_home(self):
        """发送 HOME_POSITION 到所有控制器"""
        arm_msg = Float64MultiArray()
        arm_msg.data = HOME_POSITION.tolist()
        self.arm_pub.publish(arm_msg)

        left_gripper_msg = Float64MultiArray()
        left_gripper_msg.data = [0.0]
        self.left_gripper_pub.publish(left_gripper_msg)

        right_gripper_msg = Float64MultiArray()
        right_gripper_msg.data = [0.0]
        self.right_gripper_pub.publish(right_gripper_msg)

    def _replay_callback(self):
        """定时回调: 先回零，再按固定 15Hz 发送关节命令"""
        # ── 回零阶段：持续发送 HOME_POSITION ──
        if not self._homed:
            self._send_home()
            if time.time() - self._home_start_time >= HOME_DURATION:
                self._homed = True
                self.start_time = time.time()
                self.get_logger().info("回零完成，开始重放")
                # 发送第一帧
                self._send_frame(0)
                self.frame_idx = 1
            return

        # ── 正常重放阶段：按 15Hz 固定间隔发送 ──
        elapsed = (time.time() - self.start_time) * self.speed
        target_frame = int(elapsed * REPLAY_HZ)

        while self.frame_idx < len(self.actions) and self.frame_idx <= target_frame:
            self._send_frame(self.frame_idx)
            self.frame_idx += 1

        # 播放完毕
        if self.frame_idx >= len(self.actions):
            if self.loop:
                self.get_logger().info("循环重放...")
                # 回到 HOME_POSITION
                self.current_joint_left = HOME_POSITION[0:7].copy()
                self.current_joint_right = HOME_POSITION[7:14].copy()
                self.frame_idx = 0
                self.start_time = time.time()
            else:
                self.get_logger().info("重放完成")
                self.timer.cancel()

    def _send_frame(self, idx: int):
        """累积关节角增量，发送关节命令"""
        a = self.actions[idx]

        # 累积关节角增量
        self.current_joint_left += a["delta_joint_left"]
        self.current_joint_right += a["delta_joint_right"]

        # 双臂: left_arm_1~7 + right_arm_1~7
        arm_msg = Float64MultiArray()
        arm_msg.data = np.concatenate([
            self.current_joint_left, self.current_joint_right
        ]).tolist()
        self.arm_pub.publish(arm_msg)

        # 左夹爪: 0=打开→0, 1=闭合→GRIPPER_MAX
        left_gripper_msg = Float64MultiArray()
        left_gripper_msg.data = [a["gripper_left"] * GRIPPER_MAX]
        self.left_gripper_pub.publish(left_gripper_msg)

        # 右夹爪
        right_gripper_msg = Float64MultiArray()
        right_gripper_msg.data = [a["gripper_right"] * GRIPPER_MAX]
        self.right_gripper_pub.publish(right_gripper_msg)


def main():
    parser = argparse.ArgumentParser(description="Gazebo 关节数据重放（增量模式）")
    parser.add_argument("--episode", type=int, default=0, help="Episode 编号 (默认 0)")
    parser.add_argument("--speed", type=float, default=1.0, help="播放速度倍率 (默认 1.0)")
    parser.add_argument("--loop", action="store_true", help="循环播放")
    parser.add_argument("--dataset", type=str, default=None,
                        help="数据集目录路径 (默认使用内置 DATASET_DIR)")
    args = parser.parse_args()

    rclpy.init()
    node = JointReplayNode(
        episode_idx=args.episode,
        speed=args.speed,
        loop=args.loop,
        dataset_dir=Path(args.dataset) if args.dataset else None,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
