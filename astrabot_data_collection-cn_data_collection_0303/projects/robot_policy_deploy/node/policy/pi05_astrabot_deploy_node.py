"""
PI05 Astrabot 部署节点 (Dora Node) — 空格触发推理版

通过 WebSocket 连接远程 PI05 策略服务器进行推理。
每按一次空格键触发一步推理，结果通过 ROS2 发送到 MPC 和夹爪控制器。

用法:
  在 astrabot_pi05_deploy.yaml 图中使用此节点:
  ```yaml
  - id: policy
    custom:
      source: ../node/policy/pi05_astrabot_deploy_node.py
      inputs:
        space: keyboard/space
        obs_dict: data_buffer/obs_dict
        stop: keyboard/esc
      outputs:
        - action_pred
      envs:
        POLICY_SERVER_HOST: "0.0.0.0"
        POLICY_SERVER_PORT: "8000"
        ACTIVE_ARMS: "right"
        ACTION_FORMAT: "rotation_6d"
  ```
"""

from __future__ import annotations

import os
import sys
import time
import json
import threading
import traceback
from typing import Any, Optional

import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation as R

import dora

# OpenPI 客户端
from openpi_client import image_tools
from openpi_client import websocket_client_policy

# ROS2
import rclpy
from rclpy.node import Node as RosNode
from std_msgs.msg import Float64, String

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# PI05 模型期望的图像尺寸 (SigLIP 视觉编码器输入)
PI05_IMAGE_SIZE = (224, 224)

# 每臂状态维度: joint_angle (7) + gripper (1) = 8
_ARM_STATE_DIM = 8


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


def _build_arm_state(
    joint_angle: Optional[np.ndarray],
    gripper: Optional[np.ndarray],
) -> np.ndarray:
    """将单臂状态拼接为状态向量。

    返回 [joint(7) + gripper(1)] = 8 维。
    缺失的状态用零填充。
    """
    parts: list[np.ndarray] = []
    for arr, expected_dim, label in [
        (joint_angle, 7, "joint_angle"),
        (gripper, 1, "gripper"),
    ]:
        if arr is not None:
            a = np.asarray(arr, dtype=np.float32).flatten()
            if a.shape[0] != expected_dim:
                print(f"{label} 维度异常: 期望 {expected_dim}, 实际 {a.shape[0]}", flush=True)
            parts.append(a)
        else:
            parts.append(np.zeros(expected_dim, dtype=np.float32))
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# PI05 部署节点
# ---------------------------------------------------------------------------

class Pi05AstrabotDeployNode:
    """PI05 Astrabot 策略部署节点 — 空格触发模式。

    职责:
      1. 连接远程 PI05 WebSocket 策略服务器
      2. 持续缓存最新观测 (obs_dict)
      3. 空格键按下时触发一次推理
      4. 将推理结果通过 ROS2 发送给 MPC (/reference/pose) 和夹爪控制器
    """

    def __init__(self) -> None:
        # --- 环境变量配置 ---
        self.policy_host: str = os.getenv("POLICY_SERVER_HOST", "0.0.0.0")
        self.policy_port: int = int(os.getenv("POLICY_SERVER_PORT", "8000"))
        self.active_arms: str = os.getenv("ACTIVE_ARMS", "both")
        self.action_format: str = os.getenv("ACTION_FORMAT", "rotation_6d")

        # --- 运行时状态 ---
        self.policy_client: Optional[websocket_client_policy.WebsocketClientPolicy] = None
        self.node: Optional[dora.Node] = None

        # 最新观测缓存: { "observation_images_head": np.ndarray, ... }
        self._latest_obs: dict[str, np.ndarray] = {}

        # Prompt — 可由外部 planning 节点动态设置
        self._current_prompt: str = ""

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
        """连接 PI05 策略服务器并初始化 ROS2。返回 True 表示成功。"""
        try:
            uri = f"ws://{self.policy_host}:{self.policy_port}"
            print(f"正在连接 PI05 策略服务器: {uri}", flush=True)
            self.policy_client = websocket_client_policy.WebsocketClientPolicy(
                self.policy_host, self.policy_port
            )
            print("PI05 策略服务器已连接", flush=True)
        except Exception:
            print(f"连接策略服务器失败:\n{traceback.format_exc()}", flush=True)
            return False

        # 初始化 ROS2 发布者
        self._init_ros()
        return True

    def _init_ros(self) -> None:
        """初始化 ROS2 节点和发布者 (MPC 参考位姿 + 夹爪指令)。"""
        rclpy.init()
        self._ros_node = RosNode("pi05_policy_node")
        self._ros_publishers = {
            "reference_pose": self._ros_node.create_publisher(
                String, "/reference/pose", 10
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
        print("ROS2 发布者已初始化 (MPC + 夹爪)", flush=True)

    def run(self) -> None:
        """Dora 事件主循环 — 空格触发推理模式。"""
        self.node = dora.Node()
        print(
            f"PI05 部署节点已启动 (空格触发模式) | "
            f"服务器: ws://{self.policy_host}:{self.policy_port} | "
            f"手臂: {self.active_arms} | "
            f"动作格式: {self.action_format}",
            flush=True,
        )

        for event in self.node:
            if event["type"] != "INPUT":
                continue

            dora_id: str = event["id"]

            # -- 停止信号 --
            if dora_id == "stop":
                print("收到停止信号, 退出", flush=True)
                break

            # -- 空格键触发推理 (按下/松开均触发一次) --
            if dora_id == "space":
                print("空格触发推理", flush=True)
                self._on_space()
                continue

            # -- 观测数据收集 --
            if dora_id == "obs_dict":
                self._cache_observation(dora_id, event["value"])

        self._log_stats()

    # ------------------------------------------------------------------
    # 观测缓存
    # ------------------------------------------------------------------

    def _cache_observation(self, key: str, value: Any) -> None:
        """缓存最新观测值到 self._latest_obs。"""
        try:
            self._latest_obs = value.to_numpy(zero_copy_only=False)[0]
            # print(f"self._latest_obs 更新: {list(self._latest_obs.keys())}", flush=True)
        except Exception:
            print(f"缓存观测失败: key={key}", flush=True)

    # def _update_prompt(self, value: Any) -> None:
    #     """更新当前任务指令。"""
    #     try:
    #         if isinstance(value, pa.Array):
    #             prompt_val = value.to_numpy(zero_copy_only=False)
    #             if prompt_val.size > 0:
    #                 self._current_prompt = str(prompt_val.flat[0])
    #         elif isinstance(value, bytes):
    #             self._current_prompt = value.decode("utf-8")
    #         else:
    #             self._current_prompt = str(value)
    #         print(f"[PI05Deploy] INFO 更新 prompt: {self._current_prompt}")
    #     except Exception:
    #         pass

    # ------------------------------------------------------------------
    # 空格触发推理 (核心逻辑)
    # ------------------------------------------------------------------

    def _on_space(self) -> None:
        """空格键按下: 执行一次推理并将结果发送到 MPC 和夹爪控制器。"""
        if not self._latest_obs:
            print("⚠ 尚未收到观测数据, 跳过推理", flush=True)
            return

        if self.policy_client is None:
            print("⚠ 策略客户端未连接", flush=True)
            return

        try:
            request_data = self._build_pi05_request()
            print("🔄 推理中...", flush=True)
            t_start = time.perf_counter()
            response = self.policy_client.infer(request_data)
            t_elapsed = time.perf_counter() - t_start

            actions = response.get("actions")
            if actions is None:
                print("⚠ 服务器响应中没有 'actions' 字段", flush=True)
                return

            actions = np.asarray(actions, dtype=np.float32)
            # 取第一个动作步 (模型可能返回多步)
            if actions.ndim == 2:
                action = actions[0]
            else:
                action = actions

            # 打印 RPY 格式的推理结果 (便于调试)
            self._print_action_rpy(action)

            # 发送到 MPC 和夹爪控制器
            self._publish_to_mpc(action)

            # 也通过 Dora 输出 (兼容下游节点)
            self._send_action(action)

            # 统计
            self._inference_count += 1
            self._total_inference_time += t_elapsed
            avg_ms = (self._total_inference_time / self._inference_count) * 1000
            print(
                f"✅ 推理 #{self._inference_count}: "
                f"动作 {action.shape}, "
                f"耗时 {t_elapsed*1000:.0f}ms, "
                f"平均 {avg_ms:.0f}ms",
                flush=True,
            )

        except Exception:
            print(f"❌ 推理失败:\n{traceback.format_exc()}", flush=True)

    # ------------------------------------------------------------------
    # ROS2 发布 (MPC + 夹爪)
    # ------------------------------------------------------------------
    DEFAULT_LEFT_RESET_POSITION = [0.22677, 0.43133, 0.91769]# <-xr1 chucan2(ng/fg)
    DEFAULT_LEFT_RESET_ORIENTATION = [-0.12058, 0.74318, -0.64789, 0.1157]# <-xr1 chucan2
    DEFAULT_RIGHT_RESET_POSITION = [0.172, -0.377, 0.875]# <-xr1 chucan2
    DEFAULT_RIGHT_RESET_ORIENTATION = [0.513, -0.379, 0.613, -0.467]# <-xr1 chucan2

    def _publish_to_mpc(self, action: np.ndarray) -> None:
        """将模型输出动作转换为 MPC 格式并发布到 ROS2。

        活跃手臂发布推理结果，非活跃手臂发布默认复位位姿。
        MPC /reference/pose 需要: position [x,y,z] + quaternion [qx,qy,qz,qw]
        """
        left_pose_quat, right_pose_quat = self._parse_actions(action)

        # 构建 /reference/pose JSON 消息 (始终包含双臂)
        msg_data: dict[str, Any] = {}

        # 左臂: 活跃则用推理结果, 否则用默认值
        if left_pose_quat is not None:
            msg_data["left_arm"] = {
                "position": [float(x) for x in left_pose_quat[:3]],
                "orientation": [float(x) for x in left_pose_quat[3:7]],
            }
        else:
            msg_data["left_arm"] = {
                "position": [float(x) for x in self.DEFAULT_LEFT_RESET_POSITION],
                "orientation": [float(x) for x in self.DEFAULT_LEFT_RESET_ORIENTATION],
            }

        # 右臂: 活跃则用推理结果, 否则用默认值
        if right_pose_quat is not None:
            msg_data["right_arm"] = {
                "position": [float(x) for x in right_pose_quat[:3]],
                "orientation": [float(x) for x in right_pose_quat[3:7]],
            }
        else:
            msg_data["right_arm"] = {
                "position": [float(x) for x in self.DEFAULT_RIGHT_RESET_POSITION],
                "orientation": [float(x) for x in self.DEFAULT_RIGHT_RESET_ORIENTATION],
            }

        msg = String()
        msg.data = json.dumps(msg_data)
        self._ros_publishers["reference_pose"].publish(msg)

        # 发布夹爪指令
        if left_pose_quat is not None:
            gripper_msg = Float64()
            gripper_msg.data = float(left_pose_quat[7])
            self._ros_publishers["left_gripper"].publish(gripper_msg)

        if right_pose_quat is not None:
            gripper_msg = Float64()
            gripper_msg.data = float(right_pose_quat[7])
            self._ros_publishers["right_gripper"].publish(gripper_msg)

        arms_str = []
        if left_pose_quat is not None:
            arms_str.append("左(推理)")
        else:
            arms_str.append("左(默认)")
        if right_pose_quat is not None:
            arms_str.append("右(推理)")
        else:
            arms_str.append("右(默认)")
        print(f"📤 已发送到 MPC + 夹爪: {'+'.join(arms_str)}臂", flush=True)

    def _parse_actions(
        self, action: np.ndarray
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """解析模型输出，返回 (left_pose_quat, right_pose_quat)。

        每臂格式: [x, y, z, qx, qy, qz, qw, gripper] (8 维)
        """
        action = action.ravel()
        per_arm_dim = 10 if self.action_format == "rotation_6d" else 7

        left_pose_quat: Optional[np.ndarray] = None
        right_pose_quat: Optional[np.ndarray] = None

        if self.active_arms == "both":
            left_raw = action[:per_arm_dim]
            right_raw = action[per_arm_dim : per_arm_dim * 2]
            left_pose_quat = self._convert_action(left_raw)
            right_pose_quat = self._convert_action(right_raw)
        elif self.active_arms == "left":
            left_pose_quat = self._convert_action(action[:per_arm_dim])
        elif self.active_arms == "right":
            right_pose_quat = self._convert_action(action[:per_arm_dim])

        return left_pose_quat, right_pose_quat

    def _convert_action(self, raw_action: np.ndarray) -> np.ndarray:
        """将原始动作转换为 [x,y,z, qx,qy,qz,qw, gripper] (8 维)。"""
        if self.action_format == "rotation_6d":
            pos = raw_action[:3]
            rot6d = raw_action[3:9]
            quat = self._rot6d_to_quat(rot6d)
            gripper = raw_action[9:10]
            return np.concatenate([pos, quat, gripper])
        elif self.action_format == "euler":
            pos = raw_action[:3]
            rpy = raw_action[3:6]
            quat = R.from_euler("xyz", rpy).as_quat()  # [x, y, z, w]
            gripper = raw_action[6:7]
            return np.concatenate([pos, quat, gripper])
        else:
            raise ValueError(f"未知的动作格式: {self.action_format}")

    @staticmethod
    def _rot6d_to_quat(rot6d: np.ndarray) -> np.ndarray:
        """将 rotation_6d (旋转矩阵前两行) 转换为四元数 [x, y, z, w]。

        rotation_6d = [r1..r6] 是 3×3 旋转矩阵的前两行。
        通过 Gram-Schmidt 正交化补全第三行，再转为四元数。
        """
        a1 = rot6d[:3].astype(np.float64)
        a2 = rot6d[3:6].astype(np.float64)
        b1 = a1 / np.linalg.norm(a1)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / np.linalg.norm(b2)
        b3 = np.cross(b1, b2)
        rot_mat = np.vstack([b1, b2, b3])
        return R.from_matrix(rot_mat).as_quat()  # [x, y, z, w]

    @staticmethod
    def _rot6d_to_euler(rot6d: np.ndarray) -> np.ndarray:
        """将 rotation_6d (旋转矩阵前两行) 转换为 RPY 欧拉角 (度). [roll, pitch, yaw]"""
        a1 = rot6d[:3].astype(np.float64)
        a2 = rot6d[3:6].astype(np.float64)
        b1 = a1 / np.linalg.norm(a1)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / np.linalg.norm(b2)
        b3 = np.cross(b1, b2)
        rot_mat = np.vstack([b1, b2, b3])
        return R.from_matrix(rot_mat).as_euler("xyz", degrees=True)

    def _print_action_rpy(self, action: np.ndarray) -> None:
        """以 RPY 欧拉角格式打印推理结果 (便于调试)。"""
        action = action.ravel()
        per_arm_dim = 10 if self.action_format == "rotation_6d" else 7

        def _fmt_arm(raw: np.ndarray, name: str) -> None:
            if self.action_format == "rotation_6d":
                pos = raw[:3]
                rpy = self._rot6d_to_euler(raw[3:9])
                gripper = raw[9]
                print(
                    f"  {name}: "
                    f"pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] "
                    f"rpy=[{rpy[0]:.2f}°, {rpy[1]:.2f}°, {rpy[2]:.2f}°] "
                    f"gripper={gripper:.3f}",
                    flush=True,
                )
            elif self.action_format == "euler":
                pos = raw[:3]
                rpy = np.degrees(raw[3:6])
                gripper = raw[6]
                print(
                    f"  {name}: "
                    f"pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] "
                    f"rpy=[{rpy[0]:.2f}°, {rpy[1]:.2f}°, {rpy[2]:.2f}°] "
                    f"gripper={gripper:.3f}",
                    flush=True,
                )

        print("📐 推理结果 (RPY 角度):", flush=True)
        if self.active_arms == "both":
            _fmt_arm(action[:per_arm_dim], "左臂")
            _fmt_arm(action[per_arm_dim : per_arm_dim * 2], "右臂")
        elif self.active_arms == "left":
            _fmt_arm(action[:per_arm_dim], "左臂")
        elif self.active_arms == "right":
            _fmt_arm(action[:per_arm_dim], "右臂")

    # ------------------------------------------------------------------
    # 构建 PI05 推理请求
    # ------------------------------------------------------------------

    def _build_pi05_request(self) -> dict[str, Any]:
        """将 Astrabot 观测转换为 PI05 服务器期望的格式。

        参考 OpenPI droid/main.py 中的请求构建:
          - base_0_rgb:            [224, 224, 3] uint8  (头部相机)
          - left_wrist_0_rgb:      [224, 224, 3] uint8  (左手腕)
          - right_wrist_0_rgb:     [224, 224, 3] uint8  (右手腕)
          - state:                 关节夹爪状态向量 (float32)
          - prompt:                            任务指令字符串
        """
        request: dict[str, Any] = {}

        # --- 图像 ---
        image_mappings = [
            ("base_0_rgb", "observation_images_head"),
            ("left_wrist_0_rgb", "observation_images_left_wrist"),
            ("right_wrist_0_rgb", "observation_images_right_wrist"),
        ]

        request["image"] = {}
        request["image_mask"] = {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.False_,
            "right_wrist_0_rgb": np.True_,
        }
        for pi05_key, astrabot_key in image_mappings:
            img = self._latest_obs.get(astrabot_key)
            if img is not None:
                try:
                    img = _ensure_uint8_hwc(img)
                    request["image"][pi05_key] = image_tools.resize_with_pad(
                        img, *PI05_IMAGE_SIZE
                    )
                except Exception:
                    print(f"图像预处理失败: {astrabot_key}", flush=True)
                    request["image_mask"][pi05_key] = np.False_
            else:
                request["image_mask"][pi05_key] = np.False_

        # --- 状态向量 ---
        state_parts: list[np.ndarray] = []

        state_parts.append(
            _build_arm_state(
                self._latest_obs.get("observation_states_joint_angle_left"),
                self._latest_obs.get("observation_states_gripper_left"),
            )
        )

        state_parts.append(
            _build_arm_state(
                self._latest_obs.get("observation_states_joint_angle_right"),
                self._latest_obs.get("observation_states_gripper_right"),
            )
        )

        if state_parts:
            state = np.concatenate(state_parts).astype(np.float32)
            request["state"] = state

        # --- 指令 ---
        request["prompt"] = "pick the blue 24-well plate from the table and place it into the brown box"

        return request

    # ------------------------------------------------------------------
    # 动作输出
    # ------------------------------------------------------------------

    def _send_action(self, action: np.ndarray) -> None:
        """将单个动作步输出到 Dora 数据流。

        输出格式兼容 dual_action_buffer_node:
          - action_pred: 展平为一维 pyarrow 数组
          - metadata["action_step"]: 动作步数 (此处为 1, 逐步输出)
          - metadata["is_valid"]: 动作有效性标志

        注意:
          PI05 服务器返回的动作格式取决于训练时的 data transform。
          对于 astrabot 双臂部署:
            - 若训练使用 rotation_6d:  20 维 (每臂 10: xyz+rotation_6d+gripper)
            - 若训练使用 euler:        14 维 (每臂  7: xyz+rpy+gripper)
          此处直接透传服务器输出，格式由训练侧和 action_buffer 协商一致。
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
    """独立测试: 不依赖 Dora 图, 使用随机数据测试 WebSocket 推理。

    用法:
      POLICY_SERVER_HOST=192.168.1.100 python pi05_astrabot_deploy_node.py --standalone
    """
    print("=" * 60, flush=True)
    print("  PI05 Astrabot 独立测试模式", flush=True)
    print("=" * 60, flush=True)

    host = os.getenv("POLICY_SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("POLICY_SERVER_PORT", "8000"))

    print(f"\n连接策略服务器: ws://{host}:{port}", flush=True)
    client = websocket_client_policy.WebsocketClientPolicy(host, port)
    metadata = client.get_server_metadata()
    print(f"服务器元数据: {json.dumps(metadata, indent=2, default=str)}", flush=True)

    # 模拟双臂观测 (每臂 8 维: 7 joint + 1 gripper = 16 维)
    print("\n构造模拟观测数据 (双臂, 8+8=16 维状态)...", flush=True)
    mock_state_left = np.random.randn(8).astype(np.float32)
    mock_state_right = np.random.randn(8).astype(np.float32)
    mock_state = np.concatenate([mock_state_left, mock_state_right])

    mock_obs: dict[str, Any] = {
        "image": {
            "base_0_rgb": np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8),
            "left_wrist_0_rgb": np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8),
            "right_wrist_0_rgb": np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8),
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.False_,
            "right_wrist_0_rgb": np.True_,
        },
        "state": mock_state,
        "prompt": "pick up the plate",
    }

    # 推理
    print("执行推理...", flush=True)
    t_start = time.perf_counter()
    response = client.infer(mock_obs)
    t_elapsed = time.perf_counter() - t_start

    actions = np.asarray(response.get("actions", []))
    print(f"\n推理完成, 耗时: {t_elapsed*1000:.1f}ms", flush=True)
    print(f"动作形状: {actions.shape}", flush=True)
    if actions.size > 0:
        print(f"动作统计:", flush=True)
        print(f"  Min:  {np.min(actions, axis=0)}", flush=True)
        print(f"  Max:  {np.max(actions, axis=0)}", flush=True)
        print(f"  Mean: {np.mean(actions, axis=0)}", flush=True)
        print(f"  Std:  {np.std(actions, axis=0)}", flush=True)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main() -> None:
    if "--standalone" in sys.argv:
        run_standalone_test()
    else:
        node = Pi05AstrabotDeployNode()
        if not node.setup():
            print("节点初始化失败, 退出", flush=True)
            sys.exit(1)
        node.run()


if __name__ == "__main__":
    main()
