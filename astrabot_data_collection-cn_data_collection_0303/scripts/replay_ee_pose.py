#!/usr/bin/env python3
"""
末端位姿数据重放脚本 (话题与真机一致, 仿真/真机均可重放)

从 parquet 数据集中读取 action_left / action_right，
以末端位姿 (position + quaternion + gripper) 的形式
通过 /reference/pose (String JSON) 与真机夹爪遥操作话题重放。

数据格式 (参考 dataset_2026-07-16_11-16-54):
    action_* 共 10 维:
        [0:3]  position (x, y, z)
        [3:9]  rotation_6d (6D 连续旋转表示)
        [9]    gripper_state (0=打开, 1=闭合)

用法:
    source .venv/bin/activate
    source install/setup.bash
    python3 replay_ee_pose.py [--episode 0] [--speed 1.0] [--loop]

依赖:
    pip install pandas pyarrow pyyaml
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String


# ============================================================
# 配置
# ============================================================
DATASET_DIR = Path("/home/astrabot/workspace/connor_ws/robot_packages/projects/robot_data_collection/graph/data/dataset_2026-08-17_14-12-34_pose")

# ── 初始位姿 ──────────────────────────────────────
# DEFAULT_LEFT_RESET_POSITION = [0.22677, 0.43133, 0.91769]       # xr1 chucan2
# DEFAULT_LEFT_RESET_ORIENTATION = [-0.12058, 0.74318, -0.64789, 0.1157]  # xyzw
# DEFAULT_RIGHT_RESET_POSITION = [0.172, -0.377, 0.875]           # xr1 chucan2
# DEFAULT_RIGHT_RESET_ORIENTATION = [0.513, -0.379, 0.613, -0.467]  # xyzw

DEFAULT_LEFT_RESET_POSITION = [0.271, 0.454, 0.923]
DEFAULT_LEFT_RESET_ORIENTATION = [-0.308, 0.698, -0.577, 0.291]
DEFAULT_RIGHT_RESET_POSITION = [0.302, -0.280, 0.900]
DEFAULT_RIGHT_RESET_ORIENTATION = [-0.668, 0.251, -0.355, 0.604]


# ── 夹爪 ──────────────────────────────────────────
# 与真机一致: 发布 Float64 到 /rm_{left,right}/rm_driver/teleop_gripper_float,
# 值域 0~1 (0=打开, 1=闭合/保持), 无需行程换算。

# ── 回零等待时间（秒） ──────────────────────────────
HOME_DURATION = 2.0

# ── 重放频率（Hz） ──────────────────────────────────
REPLAY_HZ = 15.0

# ── 列名 ──────────────────────────────────────────
COL_LEFT = "action_left"
COL_RIGHT = "action_right"


# ============================================================
# rotation_6d → quaternion 转换
# ============================================================
def rotation_6d_to_quaternion(r6d: np.ndarray) -> np.ndarray:
    """将 6D 连续旋转表示转为四元数 [x, y, z, w]

    参考: Zhou et al. "On the Continuity of Rotation Representations
          in Neural Networks", CVPR 2019.

    注意: 本数据集的 rotation_6d 是旋转矩阵的前两行 (row-major),
         而非前两列。

    步骤:
        1. 取旋转矩阵前两行 a = row1, b = row2
        2. Gram-Schmidt 正交化, row3 = row1 × row2
        3. 旋转矩阵 → 四元数
    """
    a = r6d[0:3].astype(np.float64)
    b = r6d[3:6].astype(np.float64)

    # Gram-Schmidt 正交化 (行向量)
    a_norm = a / np.linalg.norm(a)
    b = b - np.dot(a_norm, b) * a_norm
    b_norm = b / np.linalg.norm(b)
    c = np.cross(a_norm, b_norm)  # row3 = row1 × row2

    # R = 按行堆叠: rotation_6d 是旋转矩阵前两行
    # row1 = a_norm, row2 = b_norm, row3 = cross(row1, row2)
    R = np.vstack([a_norm, b_norm, c])

    # 旋转矩阵 → 四元数 [x, y, z, w]
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return np.array([x, y, z, w], dtype=np.float64)


# ============================================================
# 消息构建
# ============================================================
def build_reset_msg() -> dict:
    """构建回零消息"""
    return {
        "left_arm": {
            "position": list(DEFAULT_LEFT_RESET_POSITION),
            "orientation": list(DEFAULT_LEFT_RESET_ORIENTATION),
        },
        "right_arm": {
            "position": list(DEFAULT_RIGHT_RESET_POSITION),
            "orientation": list(DEFAULT_RIGHT_RESET_ORIENTATION),
        },
    }


def action_to_pose_msg(action: np.ndarray) -> dict:
    """将 10 维 action 向量转为 /reference/pose 消息 dict

    action[0:3] = position (x, y, z)
    action[3:9] = rotation_6d → 转为 quaternion (x, y, z, w)
    action[9]   = gripper_state (0~1), 由 _send_frame 调用 _send_gripper 单独发布
    """
    quat = rotation_6d_to_quaternion(action[3:9])
    return {
        "position": action[0:3].tolist(),
        "orientation": quat.tolist(),
    }


class EEPoseReplayNode(Node):
    """末端位姿重放节点

    流程:
        1. 发送 HOME 位姿并等待 HOME_DURATION 秒
        2. 按 REPLAY_HZ 频率逐帧发送 /reference/pose
    """

    def __init__(
        self,
        episode_idx: int = 0,
        speed: float = 1.0,
        loop: bool = False,
        dataset_dir: Path | None = None,
    ):
        super().__init__("ee_pose_replay_node")

        self.episode_idx = episode_idx
        self.speed = speed
        self.loop = loop
        self.dataset_dir = dataset_dir or DATASET_DIR

        # 发布者 → /reference/pose (JSON String)
        self.pub = self.create_publisher(String, "/reference/pose", 10)

        # 夹爪发布者 (与真机遥操作话题一致, Float64, 0~1)
        self.left_gripper_pub = self.create_publisher(
            Float64, "/rm_left/rm_driver/teleop_gripper_float", 10
        )
        self.right_gripper_pub = self.create_publisher(
            Float64, "/rm_right/rm_driver/teleop_gripper_float", 10
        )

        # 加载数据
        self.actions_left, self.actions_right, self.timestamps = self._load_episode(episode_idx)
        if self.actions_left is None:
            self.get_logger().error(f"无法加载 episode {episode_idx:06d}")
            sys.exit(1)

        n_frames = len(self.actions_left)
        self.get_logger().info(
            f"加载 episode {episode_idx:06d}: {n_frames} 帧, 速度 x{speed:.1f}"
        )

        # ── 阶段 1: 回零 ──
        self.get_logger().info(f"发送 HOME 位姿，等待 {HOME_DURATION}s ...")
        self._publish(build_reset_msg())
        self._home_start = time.time()
        self._homed = False

        self.frame_idx = 0
        self.replay_start: float | None = None

        # 10 ms 定时器
        self.timer = self.create_timer(0.01, self._callback)

    # ── 数据加载 ────────────────────────────────────
    def _load_episode(self, episode_idx: int):
        parquet_path = (
            self.dataset_dir / "data" / "chunk-000" / f"episode_{episode_idx:06d}.parquet"
        )
        if not parquet_path.exists():
            self.get_logger().error(f"文件不存在: {parquet_path}")
            return None, None, None

        df = pd.read_parquet(str(parquet_path))

        # 检查列是否存在
        for col in [COL_LEFT, COL_RIGHT]:
            if col not in df.columns:
                self.get_logger().error(f"缺少列: {col}")
                return None, None, None

        actions_l = np.stack(df[COL_LEFT].to_numpy())
        actions_r = np.stack(df[COL_RIGHT].to_numpy())

        # 时间戳归一化
        ts = df["timestamp"].to_numpy(dtype=np.float64)
        ts -= ts[0]

        return actions_l, actions_r, ts

    # ── 发布 ────────────────────────────────────────
    def _publish(self, data: dict):
        msg = String()
        msg.data = json.dumps(data)
        self.pub.publish(msg)

    # ── 主回调 ──────────────────────────────────────
    def _callback(self):
        # 阶段 1: 回零
        if not self._homed:
            self._publish(build_reset_msg())
            self._send_gripper_home()
            if time.time() - self._home_start >= HOME_DURATION:
                self._homed = True
                self.replay_start = time.time()
                self.get_logger().info("回零完成，开始重放")
                # 立即发送第一帧
                self._send_frame(0)
                self.frame_idx = 1
            return

        # 阶段 2: 重放
        n_frames = len(self.actions_left)
        elapsed = (time.time() - self.replay_start) * self.speed
        target_frame = int(elapsed * REPLAY_HZ)

        while self.frame_idx < n_frames and self.frame_idx <= target_frame:
            self._send_frame(self.frame_idx)
            self.frame_idx += 1

        # 播放完毕
        if self.frame_idx >= n_frames:
            if self.loop:
                self.get_logger().info("循环重放...")
                self.frame_idx = 0
                self.replay_start = time.time()
            else:
                self.get_logger().info("重放完成")
                self.timer.cancel()

    def _send_gripper_home(self):
        """发送夹爪初始位置 (全开 = 0.0)"""
        for pub in (self.left_gripper_pub, self.right_gripper_pub):
            msg = Float64()
            msg.data = 0.0
            pub.publish(msg)

    def _send_gripper(self, gripper_left: float, gripper_right: float):
        """发送夹爪命令 (0~1, 与真机遥操作话题语义一致: 0=打开, 1=闭合/保持)"""
        l_msg = Float64()
        l_msg.data = float(gripper_left)
        self.left_gripper_pub.publish(l_msg)

        r_msg = Float64()
        r_msg.data = float(gripper_right)
        self.right_gripper_pub.publish(r_msg)

    def _send_frame(self, idx: int):
        """发送单帧数据 (末端位姿 + 夹爪)"""
        msg_data = {
            "left_arm": action_to_pose_msg(self.actions_left[idx]),
            "right_arm": action_to_pose_msg(self.actions_right[idx]),
        }
        self._publish(msg_data)

        # 夹爪: action[9] = gripper_state
        self._send_gripper(
            float(self.actions_left[idx][9]),
            float(self.actions_right[idx][9]),
        )


# ============================================================
# 入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="末端位姿数据重放")
    parser.add_argument("--episode", type=int, default=0, help="Episode 编号")
    parser.add_argument("--speed", type=float, default=1.0, help="播放速度倍率")
    parser.add_argument("--loop", action="store_true", help="循环播放")
    parser.add_argument("--dataset", type=str, default=None, help="数据集目录路径")
    args = parser.parse_args()

    rclpy.init()
    node = EEPoseReplayNode(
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
