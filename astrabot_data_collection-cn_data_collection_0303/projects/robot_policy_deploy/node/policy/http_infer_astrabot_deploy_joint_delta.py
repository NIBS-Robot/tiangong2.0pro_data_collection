#!/usr/bin/env python
"""
HTTP 推理部署节点 (Dora Node) — 空格切换连续执行版 (关节增量 action_chunk)

数据输入与 pi05_astrabot_deploy_node.py 一致:
  - 输入: data_buffer/obs_dict, keyboard/space, keyboard/esc
  - 输出: action_pred (Dora), 并通过 ROS2 发布关节指令
          (forward_position_controller, 14 维绝对关节位置 [左7|右7]) 和夹爪指令

与推理服务器的通信与 client_example.py 一致 (HTTP JSON):
  POST {INFER_SERVER_URL}/infer
  请求: {"task": str, "state": [34 维 float], "images": {"head": b64, ...},
         "disabled_cameras": [...] (可选)}
  响应: {"inference_time_ms": float, "action": [16 维 float],
         "action_chunk": [[16], ...]}

动作格式 (16 维, 先左后右):
  [Δj_left(7), gripper_left(1), Δj_right(7), gripper_right(1)]

用法:
  在 astrabot_pi05_deploy.yaml 图中使用此节点:
  ```yaml
  - id: policy
    custom:
      source: ../../node/policy/http_infer_astrabot_deploy_joint_delta.py
      inputs:
        space: keyboard/space
        obs_dict: data_buffer/obs_dict
        stop: keyboard/esc
      outputs:
        - action_pred
      envs:
        INFER_SERVER_URL: "http://127.0.0.1:4320"
        TASK_PROMPT: "pick the blue 24-well plate from the table and place it into the brown box"
        DISABLED_CAMERAS: "left_wrist"
        INFER_TIMEOUT: "120"
        ACTIONS_PER_INFER: "8"
        RESET_ON_START: "1"
        STEP_INTERVAL: "0.5"
        ACTIVE_ARMS: "both"
        JOINT_CMD_TOPIC: "/astrabot_arm_forward_position_controller/commands"
  ```
"""

from __future__ import annotations

import os
import sys
import time
import base64
import io
import threading
import traceback
from typing import Any, Optional

import numpy as np
import pyarrow as pa

import dora

import requests
from PIL import Image

# ROS2
import rclpy
from rclpy.node import Node as RosNode
from std_msgs.msg import Float64, Float64MultiArray

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# PI05 模型期望的图像尺寸 (仅用于展平图像恢复时的备选分辨率)
PI05_IMAGE_SIZE = (224, 224)

# 34 维状态向量规格: (obs_dict 键, 维度)
# 顺序必须与推理服务器侧的 STATE_COLUMNS 保持一致:
#   [joint_left(7), joint_right(7), ee_pose_left(9), ee_pose_right(9),
#    gripper_left(1), gripper_right(1)]
_STATE_SPEC: list[tuple[str, int]] = [
    ("observation_states_joint_angle_left", 7),
    ("observation_states_joint_angle_right", 7),
    ("observation_states_ee_pose_left", 9),
    ("observation_states_ee_pose_right", 9),
    ("observation_states_gripper_left", 1),
    ("observation_states_gripper_right", 1),
]
_STATE_DIM = sum(dim for _, dim in _STATE_SPEC)  # 34

# 相机映射: (服务器侧相机名, obs_dict 键)
_CAMERA_MAPPINGS: list[tuple[str, str]] = [
    ("head", "observation_images_head"),
    ("left_wrist", "observation_images_left_wrist"),
    ("right_wrist", "observation_images_right_wrist"),
]

# 关节指令话题: forward_position_controller, 14 维绝对关节位置 [左臂7 | 右臂7] (rad)
JOINT_CMD_TOPIC_DEFAULT = "/astrabot_arm_forward_position_controller/commands"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _ensure_uint8_hwc(img: np.ndarray) -> np.ndarray:
    """确保图像为 uint8 (H, W, 3) 格式。

    处理扁平化图像、通道优先 (C,H,W) 图像、以及 float [0,1] 等异常情况。
    """
    img = np.asarray(img)

    # 展平恢复: 尝试标准分辨率
    if img.ndim == 1:
        size = img.size
        for h, w in [(480, 640), (720, 1280), (1200, 1600), (224, 224)]:
            if size == h * w * 3:
                img = img.reshape(h, w, 3)
                break
        else:
            print(f"无法恢复图像形状: size={size}", flush=True)
            return np.zeros((*PI05_IMAGE_SIZE, 3), dtype=np.uint8)

    # 通道优先 (C, H, W) → 通道最后 (H, W, C)
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))

    # float [0,1] → uint8 [0,255]
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(img, 0.0, 1.0 if img.max() <= 1.0 else 255.0)
        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

    return img


def _encode_image_b64(img: np.ndarray) -> str:
    """将 uint8 (H, W, 3) 图像编码为 JPEG base64 字符串。

    与 client_example.py 一致: 直接发送原始图像字节, 尺寸缩放由服务器负责。
    """
    img = _ensure_uint8_hwc(img)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# HTTP 推理部署节点
# ---------------------------------------------------------------------------

class HttpInferAstrabotDeployNode:
    """HTTP 推理部署节点 — 空格触发模式。

    职责:
      1. 每次运行开始时双臂复位到默认关节角 (RESET_ON_START=1)
      2. 持续缓存最新观测 (obs_dict)
      3. 空格键切换连续执行: 开启后按 STEP_INTERVAL 间隔执行动作块中的动作
      4. 动作块耗尽 (每执行 ACTIONS_PER_INFER 步) 时, 构造 HTTP JSON 请求
         (与 client_example.py 一致) 并 POST 到 /infer 获取新动作块
      5. 将动作 (关节角增量) 转为绝对关节目标, 通过 ROS2 发送给关节控制器和夹爪控制器
    """

    def __init__(self) -> None:
        # --- 环境变量配置 ---
        self.infer_url: str = os.getenv(
            "INFER_SERVER_URL", "http://127.0.0.1:4320"
        ).rstrip("/")
        self.task_prompt: str = os.getenv(
            "TASK_PROMPT",
            "pick the blue 24-well plate from the table and place it into the brown box",
        )
        self.active_arms: str = os.getenv("ACTIVE_ARMS", "both")
        # 关节指令话题 (绝对关节位置, 14 维 [左7|右7], rad)
        self.joint_cmd_topic: str = os.getenv(
            "JOINT_CMD_TOPIC", JOINT_CMD_TOPIC_DEFAULT
        )
        self.infer_timeout: float = float(os.getenv("INFER_TIMEOUT", "120"))
        # 每轮推理执行的动作步数, 用完后重新推理
        self.actions_per_infer: int = int(os.getenv("ACTIONS_PER_INFER", "8"))
        # 每次运行开始时是否先回到初始位姿 (RESET_ON_START=0 可关闭)
        self.reset_on_start: bool = os.getenv("RESET_ON_START", "1") == "1"
        # 连续执行模式下相邻两步之间的间隔 (秒)
        self.step_interval: float = float(os.getenv("STEP_INTERVAL", "0.5"))
        # 关节增量缩放系数 (模型输出量级异常时用于补偿, 默认 1.0)
        self.joint_delta_scale: float = float(os.getenv("JOINT_DELTA_SCALE", "1.0"))

        disabled = os.getenv("DISABLED_CAMERAS", "")
        self.disabled_cameras: set[str] = {
            cam.strip() for cam in disabled.split(",") if cam.strip()
        }

        # --- 运行时状态 ---
        self.node: Optional[dora.Node] = None

        # 最新观测缓存: { "observation_images_head": np.ndarray, ... }
        self._latest_obs: dict[str, np.ndarray] = {}

        # 动作块缓存: 一次推理返回的多步动作, 连续模式下按间隔逐步执行
        self._action_chunk: Optional[np.ndarray] = None
        self._chunk_step: int = 0

        # 内部关节目标缓存 (14 维 [左7|右7]): 增量累加基准
        # None 表示尚未标定, 下一次执行时用最新观测重新标定
        self._joint_target: Optional[np.ndarray] = None

        # 连续执行模式开关 (空格切换)
        self._continuous: bool = False

        # ROS2
        self._ros_node: Optional[RosNode] = None
        self._ros_publishers: dict[str, Any] = {}
        self._spin_thread: Optional[threading.Thread] = None

        # 统计
        self._inference_count: int = 0
        self._total_inference_time: float = 0.0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def setup(self) -> bool:
        """初始化 ROS2。HTTP 为无状态连接, 无需预先建立。返回 True 表示成功。"""
        print(f"推理服务器: {self.infer_url}/infer (HTTP)", flush=True)
        self._init_ros()
        return True

    def _init_ros(self) -> None:
        """初始化 ROS2 节点和发布者 (关节指令 + 夹爪指令)。"""
        rclpy.init()
        self._ros_node = RosNode("http_infer_policy_node")
        self._ros_publishers = {
            "joint_command": self._ros_node.create_publisher(
                Float64MultiArray, self.joint_cmd_topic, 10
            ),
            "left_gripper": self._ros_node.create_publisher(
                Float64, "/rm_left/rm_driver/teleop_gripper_float", 10
            ),
            "right_gripper": self._ros_node.create_publisher(
                Float64, "/rm_right/rm_driver/teleop_gripper_float", 10
            ),
        }
        self._spin_thread = threading.Thread(
            target=rclpy.spin, args=(self._ros_node,), daemon=True
        )
        self._spin_thread.start()
        print("ROS2 发布者已初始化 (关节指令 + 夹爪)", flush=True)

    def run(self) -> None:
        """Dora 事件主循环 — 空格切换连续执行模式。"""
        self.node = dora.Node()
        print(
            f"HTTP 推理部署节点已启动 (空格切换连续执行) | "
            f"服务器: {self.infer_url}/infer | "
            f"手臂: {self.active_arms} | "
            f"关节指令话题: {self.joint_cmd_topic} | "
            f"每轮推理步数: {self.actions_per_infer} | "
            f"步进间隔: {self.step_interval}s | "
            f"屏蔽相机: {sorted(self.disabled_cameras) if self.disabled_cameras else '无'} | "
            f"启动复位: {'开' if self.reset_on_start else '关'}",
            flush=True,
        )

        # 每次运行开始先回到初始位置
        if self.reset_on_start:
            self._reset_to_default_pose()

        # 非阻塞轮询: 既响应键盘/观测事件, 又在连续模式下按间隔步进
        last_step_time = 0.0
        while True:
            event = self.node.next(0.05)  # 50ms 轮询
            if event is not None:
                if event["type"] == "STOP":
                    print("收到停止信号, 退出", flush=True)
                    break
                if event["type"] != "INPUT":
                    continue

                dora_id: str = event["id"]

                # -- 停止信号 --
                if dora_id == "stop":
                    print("收到停止信号, 退出", flush=True)
                    break

                # -- 空格键切换连续执行 (开/关) --
                if dora_id == "space":
                    self._toggle_continuous()
                    continue

                # -- 观测数据收集 --
                if dora_id == "obs_dict":
                    self._cache_observation(dora_id, event["value"])

            # -- 连续执行模式: 按固定间隔执行动作块中的一步 --
            if self._continuous:
                now = time.perf_counter()
                if now - last_step_time >= self.step_interval:
                    last_step_time = now
                    self._execute_next_step()

        self._log_stats()

    # ------------------------------------------------------------------
    # 观测缓存
    # ------------------------------------------------------------------

    def _cache_observation(self, key: str, value: Any) -> None:
        """缓存最新观测值到 self._latest_obs。"""
        try:
            self._latest_obs = value.to_numpy(zero_copy_only=False)[0]
        except Exception:
            print(f"缓存观测失败: key={key}", flush=True)

    # ------------------------------------------------------------------
    # 连续执行 (空格切换 + 动作块分步执行 + 推理, 核心逻辑)
    # ------------------------------------------------------------------

    def _toggle_continuous(self) -> None:
        """空格键: 切换连续执行模式 (开/关)。

        开启后主循环按 STEP_INTERVAL 间隔自动执行动作块中的动作;
        再次按下空格停止。
        """
        self._continuous = not self._continuous
        if self._continuous:
            print("▶️ 连续执行已开启 (再次按空格停止)", flush=True)
            # 开启时立即执行一步, 避免等待第一个间隔
            self._execute_next_step()
        else:
            print("⏸ 连续执行已停止", flush=True)

    def _execute_next_step(self) -> None:
        """执行动作块中的一步; 动作块耗尽时先请求新推理。

          - 动作块中还有剩余动作 → 直接弹出下一步执行
          - 动作块已执行完 ACTIONS_PER_INFER 步 → 先 HTTP 推理获取新块,
            再执行新块的第一步
        """
        if not self._latest_obs:
            print("⚠ 尚未收到观测数据, 跳过推理", flush=True)
            return

        # 动作块已耗尽 (或从未推理) → 请求新推理
        if self._action_chunk is None or self._chunk_step >= len(self._action_chunk):
            if self._action_chunk is not None:
                print(
                    f"🔄 动作块已执行完 {self._chunk_step}/{len(self._action_chunk)} 步, "
                    "请求新推理",
                    flush=True,
                )
            self._request_inference()
        if self._action_chunk is None or self._chunk_step >= len(self._action_chunk):
            # 推理失败, 本次不执行动作
            return

        # 弹出动作块中的下一个动作执行
        action = self._action_chunk[self._chunk_step]
        self._chunk_step += 1
        self._execute_action(
            action,
            source=f"chunk {self._chunk_step}/{len(self._action_chunk)}",
        )

    def _request_inference(self) -> None:
        """向推理服务器请求一次推理, 并用响应填充动作块缓存。

        优先使用 action_chunk (最多保留 ACTIONS_PER_INFER 步),
        无 action_chunk 时回退到单步 action。
        """
        try:
            request_data = self._build_infer_request()
            if not request_data["images"]:
                print("⚠ 没有可用相机图像, 跳过推理", flush=True)
                return

            print("🔄 推理中...", flush=True)
            t_start = time.perf_counter()
            resp = requests.post(
                f"{self.infer_url}/infer",
                json=request_data,
                timeout=self.infer_timeout,
            )
            resp.raise_for_status()
            result = resp.json()
            t_elapsed = time.perf_counter() - t_start

            # 优先使用 action_chunk 填充动作块
            chunk = result.get("action_chunk")
            if chunk:
                chunk_arr = np.asarray(chunk, dtype=np.float32)
                if chunk_arr.ndim == 1:
                    chunk_arr = chunk_arr.reshape(1, -1)
                # 每轮推理最多执行 ACTIONS_PER_INFER 步, 超出部分丢弃
                self._action_chunk = chunk_arr[: self.actions_per_infer]
            elif result.get("action") is not None:
                # 无 action_chunk: 回退到单步 action
                self._action_chunk = np.asarray(
                    result["action"], dtype=np.float32
                ).reshape(1, -1)
            else:
                print("⚠ 服务器响应中没有 'action'/'action_chunk' 字段", flush=True)
                return

            self._chunk_step = 0

            # 新动作块的增量基准失效: 下一步执行时用最新观测重新标定
            self._joint_target = None

            # 统计
            self._inference_count += 1
            self._total_inference_time += t_elapsed
            avg_ms = (self._total_inference_time / self._inference_count) * 1000
            server_ms = result.get("inference_time_ms")
            server_str = f"{server_ms:.0f}ms" if server_ms is not None else "N/A"
            print(
                f"✅ 推理 #{self._inference_count}: "
                f"动作块 {self._action_chunk.shape}, "
                f"客户端耗时 {t_elapsed*1000:.0f}ms, "
                f"服务器耗时 {server_str}, "
                f"平均 {avg_ms:.0f}ms",
                flush=True,
            )

        except requests.exceptions.RequestException as exc:
            print(f"❌ HTTP 请求失败: {exc}", flush=True)
        except Exception:
            print(f"❌ 推理失败:\n{traceback.format_exc()}", flush=True)

    def _execute_action(self, action: np.ndarray, source: str = "") -> None:
        """执行单个动作步: 解析 → 累加关节增量 → 发布关节指令/夹爪 → Dora 输出。

        增量累加语义 (防止运动被观测滞后抵消):
          - 块内第一步: 用最新观测关节角标定基准, target = 基准 + 增量
          - 后续步骤:   在上一次内部目标上累加, target = 上次目标 + 增量
        增量永远不会被直接当作关节目标值下发; 基准缺失时跳过本步。
        """
        try:
            # 解析 16 维关节增量动作 (先左后右)
            left_delta, left_gripper, right_delta, right_gripper = (
                self._parse_joint_action(action)
            )

            # 增量缩放 (可选补偿)
            if self.joint_delta_scale != 1.0:
                left_delta = left_delta * self.joint_delta_scale
                right_delta = right_delta * self.joint_delta_scale

            # 累加得到绝对关节目标
            left_target, right_target = self._accumulate_joint_targets(
                left_delta, right_delta
            )
            if left_target is None or right_target is None:
                # 缺少当前关节角, 无法标定基准 → 跳过本步, 避免增量被直接下发
                return

            # 打印调试信息
            self._print_joint_action(
                source=source,
                left_delta=left_delta,
                right_delta=right_delta,
                left_target=left_target,
                right_target=right_target,
                left_gripper=left_gripper,
                right_gripper=right_gripper,
            )

            # 发布关节指令和夹爪指令
            self._publish_joint_command(
                left_target, left_gripper, right_target, right_gripper
            )

            # 也通过 Dora 输出 (兼容下游节点)
            self._send_action(action)
        except Exception:
            print(f"❌ 动作执行失败:\n{traceback.format_exc()}", flush=True)

    # ------------------------------------------------------------------
    # ROS2 发布 (关节指令 + 夹爪)
    # ------------------------------------------------------------------
    # 启动复位默认关节角: 14 维绝对关节位置 [左臂7 | 右臂7] (rad)
    # 与 go_home_joints.py 第一版初始动作一致
    DEFAULT_RESET_JOINTS = np.array([
        -0.033994955408073686,  # 左臂 J1
        0.16442166721041807,    # 左臂 J2
        0.372482869207398,      # 左臂 J3
        0.07517821775531211,    # 左臂 J4
        1.51181890123321,       # 左臂 J5
        -0.11507608721199776,   # 左臂 J6
        -0.20361316769892948,   # 左臂 J7
        0.17157740820302056,    # 右臂 J1
        -0.7398761444222974,    # 右臂 J2
        -0.4314377362280862,    # 右臂 J3
        -1.9984761860683462,    # 右臂 J4
        -2.2677480905731886,    # 右臂 J5
        -0.07599090222363683,   # 右臂 J6
        1.5689794708369675,     # 右臂 J7
    ], dtype=np.float64)

    def _publish_joint_command(
        self,
        left_target: np.ndarray,
        left_gripper: float,
        right_target: np.ndarray,
        right_gripper: float,
    ) -> None:
        """将绝对关节目标发布到 forward_position_controller。

        - 关节指令: Float64MultiArray, 14 维 [左臂7关节 | 右臂7关节] (rad)
        - 夹爪指令: Float64, 归一化开度 [0, 1]
        """
        cmd = Float64MultiArray()
        cmd.data = [float(x) for x in np.concatenate([left_target, right_target])]
        self._ros_publishers["joint_command"].publish(cmd)

        # 发布夹爪指令 (钳位到 [0, 1])
        for side, gripper_val in (("left", left_gripper), ("right", right_gripper)):
            gripper_msg = Float64()
            gripper_msg.data = float(np.clip(gripper_val, 0.0, 1.0))
            self._ros_publishers[f"{side}_gripper"].publish(gripper_msg)

        print(
            f"📤 已发送关节指令: 左 {len(left_target)} 关节 + 右 {len(right_target)} 关节, "
            f"夹爪 左={left_gripper:.3f} 右={right_gripper:.3f}",
            flush=True,
        )

    def _reset_to_default_pose(self) -> None:
        """回到初始位置: 将默认关节角发布到 forward_position_controller。

        DEFAULT_RESET_JOINTS: 14 维绝对关节位置 [左臂7 | 右臂7] (rad)。
        重复发布数帧, 确保控制器收到指令。
        """
        cmd = Float64MultiArray()
        cmd.data = self.DEFAULT_RESET_JOINTS.tolist()
        for _ in range(20):
            self._ros_publishers["joint_command"].publish(cmd)
            time.sleep(0.01)
        # 复位后以默认关节角作为内部增量累加基准
        self._joint_target = self.DEFAULT_RESET_JOINTS.copy()
        print("🏠 已发布初始关节角 (双臂复位到默认位置)", flush=True)

    def _parse_joint_action(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        """解析 16 维关节增量动作 (先左后右)。

        格式: [Δj_left(7), gripper_left(1), Δj_right(7), gripper_right(1)]
        返回 (left_delta, left_gripper, right_delta, right_gripper)。
        非活跃手臂 (ACTIVE_ARMS 未包含) 的增量置零, 即保持当前位置。
        """
        action = action.ravel()
        if action.shape[0] < 16:
            print(f"⚠ 动作维度异常: {action.shape[0]} (期望 16)", flush=True)
            return (
                np.zeros(7, dtype=np.float32),
                0.0,
                np.zeros(7, dtype=np.float32),
                0.0,
            )

        left_delta = np.asarray(action[0:7], dtype=np.float32)
        left_gripper = float(action[7])
        right_delta = np.asarray(action[8:15], dtype=np.float32)
        right_gripper = float(action[15])

        if self.active_arms not in ("both", "left"):
            left_delta = np.zeros(7, dtype=np.float32)
        if self.active_arms not in ("both", "right"):
            right_delta = np.zeros(7, dtype=np.float32)

        return left_delta, left_gripper, right_delta, right_gripper

    def _accumulate_joint_targets(
        self, left_delta: np.ndarray, right_delta: np.ndarray
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """增量累加 → 绝对关节目标 (14 维 [左7|右7])。

        - 内部基准 (_joint_target) 未标定时: 用最新观测的关节角标定
        - 已标定: 在上一次内部目标上直接累加, 不依赖实时观测反馈
           (避免观测/控制器滞后把已执行的运动拉回, 导致轨迹被压缩)
        - 观测中缺少关节角时返回 (None, None), 调用方跳过本步,
          保证增量永远不会被直接当作关节目标值下发
        """
        delta = np.concatenate([left_delta, right_delta])

        if self._joint_target is None:
            cur_parts: list[np.ndarray] = []
            for side in ("left", "right"):
                cur = self._latest_obs.get(
                    f"observation_states_joint_angle_{side}"
                )
                if cur is None:
                    print(
                        f"⚠ 观测缺少 observation_states_joint_angle_{side}, "
                        "无法标定关节基准, 跳过本步",
                        flush=True,
                    )
                    return None, None
                cur_parts.append(np.asarray(cur, dtype=np.float32).flatten()[:7])
            self._joint_target = np.concatenate(cur_parts).astype(np.float32)

        target = (self._joint_target + delta).astype(np.float32)
        self._joint_target = target
        return target[:7], target[7:]

    def _print_joint_action(
        self,
        source: str,
        left_delta: np.ndarray,
        right_delta: np.ndarray,
        left_target: np.ndarray,
        right_target: np.ndarray,
        left_gripper: float,
        right_gripper: float,
    ) -> None:
        """以关节增量/目标角度格式打印推理结果 (便于调试)。"""

        def _fmt_arm(
            name: str,
            delta: np.ndarray,
            target: np.ndarray,
            gripper: float,
        ) -> None:
            delta_str = ", ".join(f"{x:.4f}" for x in delta)
            target_str = ", ".join(f"{x:.4f}" for x in target)
            print(
                f"  {name}: Δj=[{delta_str}] → target=[{target_str}] "
                f"gripper={gripper:.3f}",
                flush=True,
            )

        header = "📐 关节增量动作"
        if source:
            header += f" [{source}]"
        print(f"{header}:", flush=True)
        print(
            f"  |Δj| 范数: 左={np.linalg.norm(left_delta):.5f} rad, "
            f"右={np.linalg.norm(right_delta):.5f} rad",
            flush=True,
        )
        _fmt_arm("左臂", left_delta, left_target, left_gripper)
        _fmt_arm("右臂", right_delta, right_target, right_gripper)

    # ------------------------------------------------------------------
    # 构建 HTTP 推理请求 (与 client_example.py 一致)
    # ------------------------------------------------------------------

    def _build_infer_request(self) -> dict[str, Any]:
        """将 Astrabot 观测转换为 client_example.py 格式的 HTTP 请求负载。

        请求格式:
          - task:             任务指令字符串
          - state:            34 维状态向量 (ee_pose + joint_angle + gripper, 双臂)
          - images:           {相机名: base64 字符串}, 仅包含可用且未屏蔽的相机
          - disabled_cameras: 显式屏蔽的相机列表 (可选)
        """
        obs = self._latest_obs
        request: dict[str, Any] = {
            "task": self.task_prompt,
            "state": self._build_state(obs),
            "images": {},
        }

        for cam, astrabot_key in _CAMERA_MAPPINGS:
            if cam in self.disabled_cameras:
                continue
            img = obs.get(astrabot_key)
            if img is None:
                continue
            try:
                request["images"][cam] = _encode_image_b64(img)
            except Exception:
                print(f"⚠ 图像编码失败, 屏蔽相机: {cam}", flush=True)

        if self.disabled_cameras:
            request["disabled_cameras"] = sorted(self.disabled_cameras)

        return request

    def _build_state(self, obs: dict[str, Any]) -> list[float]:
        """按 _STATE_SPEC 顺序构建 34 维状态向量。

        顺序与推理服务器侧的 STATE_COLUMNS 保持一致:
          [joint_left(7), joint_right(7), ee_pose_left(9), ee_pose_right(9),
           gripper_left(1), gripper_right(1)]
        其中 ee_pose 为 rotation_6d 表示 (旋转矩阵前两行展开, 9 维)。
        缺失的特征用零填充, 维度不匹配时打印警告并截断/补零。
        """
        parts: list[np.ndarray] = []
        for key, expected_dim in _STATE_SPEC:
            arr = obs.get(key)
            if arr is not None:
                a = np.asarray(arr, dtype=np.float32).flatten()
                if a.shape[0] != expected_dim:
                    print(
                        f"⚠ {key} 维度异常: 期望 {expected_dim}, 实际 {a.shape[0]}",
                        flush=True,
                    )
                    a = (
                        np.pad(a, (0, expected_dim - a.shape[0]))
                        if a.shape[0] < expected_dim
                        else a[:expected_dim]
                    )
            else:
                a = np.zeros(expected_dim, dtype=np.float32)
            parts.append(a)
        return np.concatenate(parts).tolist()

    # ------------------------------------------------------------------
    # 动作输出
    # ------------------------------------------------------------------

    def _send_action(self, action: np.ndarray) -> None:
        """将单个动作步输出到 Dora 数据流。

        输出格式兼容 dual_action_buffer_node:
          - action_pred: 展平为一维 pyarrow 数组
          - metadata["action_step"]: 动作步数 (此处为 1, 逐步输出)
          - metadata["is_valid"]: 动作有效性标志
        """
        try:
            action_flat = np.asarray(action, dtype=np.float32).ravel()
            metadata: dict[str, Any] = {
                "action_step": 1,
                "is_valid": True,
            }
            self.node.send_output(
                "action_pred",
                pa.array(action_flat),
                metadata=metadata,
            )
        except Exception:
            print(f"发送动作失败:\n{traceback.format_exc()}", flush=True)

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def _log_stats(self) -> None:
        avg_ms = (
            self._total_inference_time / max(1, self._inference_count) * 1000
        )
        print(
            f"节点退出 | "
            f"总推理次数: {self._inference_count} | "
            f"平均耗时: {avg_ms:.0f}ms",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 独立测试模式
# ---------------------------------------------------------------------------

def run_standalone_test() -> None:
    """独立测试: 不依赖 Dora 图, 使用随机数据测试 HTTP 推理。

    用法:
      INFER_SERVER_URL=http://192.168.1.100:4320 python http_infer_astrabot_deploy_node.py --standalone
    """
    print("=" * 60, flush=True)
    print("  HTTP 推理 Astrabot 独立测试模式", flush=True)
    print("=" * 60, flush=True)

    infer_url = os.getenv("INFER_SERVER_URL", "http://127.0.0.1:4320").rstrip("/")
    timeout = float(os.getenv("INFER_TIMEOUT", "120"))

    print(f"\n推理服务器: {infer_url}/infer", flush=True)

    # 模拟 34 维状态 (joint 7+7 + ee_pose 9+9 + gripper 1+1)
    print("\n构造模拟观测数据 (34 维状态 + 2 路随机图像)...", flush=True)
    mock_state = np.random.randn(_STATE_DIM).astype(np.float32)

    mock_images = {
        "head": _encode_image_b64(
            np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        ),
        "right_wrist": _encode_image_b64(
            np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        ),
    }

    payload = {
        "task": "pick up the plate",
        "state": mock_state.tolist(),
        "images": mock_images,
    }

    # 推理
    print("执行推理...", flush=True)
    t_start = time.perf_counter()
    resp = requests.post(f"{infer_url}/infer", json=payload, timeout=timeout)
    resp.raise_for_status()
    result = resp.json()
    t_elapsed = time.perf_counter() - t_start

    action = np.asarray(result.get("action", []), dtype=np.float32)
    print(f"\n推理完成, 客户端耗时: {t_elapsed*1000:.1f}ms", flush=True)
    server_ms = result.get("inference_time_ms")
    if server_ms is not None:
        print(f"服务器耗时: {server_ms:.1f}ms", flush=True)
    print(f"动作形状: {action.shape}", flush=True)
    action_chunk = result.get("action_chunk")
    if action_chunk is not None:
        print(f"动作块长度: {len(action_chunk)}", flush=True)
    if action.size > 0:
        print(f"动作统计:", flush=True)
        print(f"  Min:  {np.min(action, axis=0)}", flush=True)
        print(f"  Max:  {np.max(action, axis=0)}", flush=True)
        print(f"  Mean: {np.mean(action, axis=0)}", flush=True)
        print(f"  Std:  {np.std(action, axis=0)}", flush=True)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main() -> None:
    if "--standalone" in sys.argv:
        run_standalone_test()
    else:
        node = HttpInferAstrabotDeployNode()
        if not node.setup():
            print("节点初始化失败, 退出", flush=True)
            sys.exit(1)
        node.run()


if __name__ == "__main__":
    main()
