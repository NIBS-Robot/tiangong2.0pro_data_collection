#!/usr/bin/env python
"""
HTTP 推理部署节点 (Dora Node) — 空格切换连续执行版 (action_chunk)

数据输入/输出与 pi05_astrabot_deploy_node.py 一致:
  - 输入: data_buffer/obs_dict, keyboard/space, keyboard/esc
  - 输出: action_pred (Dora), 并通过 ROS2 发布到 MPC (/reference/pose) 和夹爪控制器

与推理服务器的通信与 client_example.py 一致 (HTTP JSON):
  POST {INFER_SERVER_URL}/infer
  请求: {"task": str, "state": [34 维 float], "images": {"head": b64, ...},
         "disabled_cameras": [...] (可选)}
  响应: {"inference_time_ms": float, "action": [20 维 float],
         "action_chunk": [[20], ...]}

用法:
  在 astrabot_pi05_deploy.yaml 图中使用此节点:
  ```yaml
  - id: policy
    custom:
      source: ../../node/policy/http_infer_astrabot_deploy_node.py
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
        ACTIVE_ARMS: "right"
        ACTION_FORMAT: "rotation_6d"
  ```
"""

from __future__ import annotations

import os
import sys
import time
import json
import base64
import io
import threading
import traceback
from typing import Any, Optional

import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation as R

import dora

import requests
from PIL import Image

# ROS2
import rclpy
from rclpy.node import Node as RosNode
from std_msgs.msg import Float64, String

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
      1. 每次运行开始时双臂复位到初始位姿 (RESET_ON_START=1)
      2. 持续缓存最新观测 (obs_dict)
      3. 空格键切换连续执行: 开启后按 STEP_INTERVAL 间隔执行动作块中的动作
      4. 动作块耗尽 (每执行 ACTIONS_PER_INFER 步) 时, 构造 HTTP JSON 请求
         (与 client_example.py 一致) 并 POST 到 /infer 获取新动作块
      5. 将动作通过 ROS2 发送给 MPC (/reference/pose) 和夹爪控制器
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
        self.action_format: str = os.getenv("ACTION_FORMAT", "rotation_6d")
        self.infer_timeout: float = float(os.getenv("INFER_TIMEOUT", "120"))
        # 每轮推理执行的动作步数, 用完后重新推理
        self.actions_per_infer: int = int(os.getenv("ACTIONS_PER_INFER", "8"))
        # 每次运行开始时是否先回到初始位姿 (RESET_ON_START=0 可关闭)
        self.reset_on_start: bool = os.getenv("RESET_ON_START", "1") == "1"
        # 连续执行模式下相邻两步之间的间隔 (秒)
        self.step_interval: float = float(os.getenv("STEP_INTERVAL", "0.5"))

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

        # 连续执行模式开关 (空格切换)
        self._continuous: bool = False

        # 连续执行节拍计时 (避免开启瞬间连续执行两步)
        self._last_step_time: float = 0.0

        # 后台推理线程状态: 网络 I/O 在线程中执行, 结果由主循环线程收集,
        # 从而保证推理期间事件循环仍然响应键盘/停止信号。
        self._infer_thread: Optional[threading.Thread] = None
        self._infer_result: Optional[dict[str, Any]] = None
        self._infer_error: Optional[str] = None
        self._infer_elapsed: float = 0.0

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
        """初始化 ROS2 节点和发布者 (MPC 参考位姿 + 夹爪指令)。"""
        rclpy.init()
        self._ros_node = RosNode("http_infer_policy_node")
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
        """Dora 事件主循环 — 空格切换连续执行模式。"""
        self.node = dora.Node()
        print(
            f"HTTP 推理部署节点已启动 (空格切换连续执行) | "
            f"服务器: {self.infer_url}/infer | "
            f"手臂: {self.active_arms} | "
            f"动作格式: {self.action_format} | "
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
        self._last_step_time = 0.0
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
                if now - self._last_step_time >= self.step_interval:
                    self._last_step_time = now
                    self._execute_next_step()

        if self._infer_thread is not None and self._infer_thread.is_alive():
            print("⚠ 退出时仍有后台推理进行中 (daemon 线程将随进程结束)", flush=True)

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
            # 开启时立即尝试执行一步 (需要推理时在后台线程进行, 不阻塞事件循环)
            self._execute_next_step()
            # 同步节拍计时器, 避免主循环在开启瞬间紧接着再执行一步
            self._last_step_time = time.perf_counter()
        else:
            print("⏸ 连续执行已停止", flush=True)

    def _execute_next_step(self) -> None:
        """执行动作块中的一步; 动作块耗尽时在后台线程请求新推理。

          - 动作块中还有剩余动作 → 直接弹出下一步执行
          - 动作块已执行完 → 启动后台推理 (不阻塞事件循环), 本次不执行动作
          - 后台推理完成 → 收集结果填充动作块, 下一个节拍再执行
        """
        if not self._latest_obs:
            print("⚠ 尚未收到观测数据, 跳过推理", flush=True)
            return

        # 有后台推理在运行: 尝试收集结果
        if self._infer_thread is not None:
            self._try_collect_inference()

        # 动作块已耗尽 (或从未推理) → 启动后台推理
        if self._action_chunk is None or self._chunk_step >= len(self._action_chunk):
            if self._action_chunk is not None:
                print(
                    f"🔄 动作块已执行完 {self._chunk_step}/{len(self._action_chunk)} 步, "
                    "请求新推理",
                    flush=True,
                )
            self._start_inference()
            # 推理尚未完成 (或失败), 本次不执行动作
            return

        # 弹出动作块中的下一个动作执行
        action = self._action_chunk[self._chunk_step]
        self._chunk_step += 1
        self._execute_action(
            action,
            source=f"chunk {self._chunk_step}/{len(self._action_chunk)}",
        )

    def _start_inference(self) -> bool:
        """构建推理请求并在后台线程发起 HTTP 推理, 不阻塞事件主循环。

        返回 False 表示当前无法发起推理 (已在推理中 / 无图像 / 请求构建失败)。
        """
        if self._infer_thread is not None and self._infer_thread.is_alive():
            return False
        try:
            request_data = self._build_infer_request()
        except Exception:
            print(f"❌ 构建推理请求失败:\n{traceback.format_exc()}", flush=True)
            return False
        if not request_data["images"]:
            print("⚠ 没有可用相机图像, 跳过推理", flush=True)
            return False

        print("🔄 推理中...", flush=True)
        self._infer_error = None
        self._infer_result = None
        self._infer_thread = threading.Thread(
            target=self._infer_worker,
            args=(request_data,),
            daemon=True,
        )
        self._infer_thread.start()
        return True

    def _infer_worker(self, request_data: dict[str, Any]) -> None:
        """后台线程: 执行 HTTP 推理。只写结果字段, 不做任何状态变更,
        由主循环线程通过 _try_collect_inference 收集。
        """
        t_start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.infer_url}/infer",
                json=request_data,
                timeout=self.infer_timeout,
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.RequestException as exc:
            self._infer_error = f"HTTP 请求失败: {exc}"
        except Exception:
            self._infer_error = f"推理失败:\n{traceback.format_exc()}"
        else:
            self._infer_result = result
        finally:
            self._infer_elapsed = time.perf_counter() - t_start

    def _try_collect_inference(self) -> bool:
        """主循环线程: 后台推理结束后把结果填入动作块缓存。

        返回 True 表示成功拿到新动作块。
        """
        thread = self._infer_thread
        if thread is None or thread.is_alive():
            return False
        thread.join()  # 确保结果字段写入完毕
        self._infer_thread = None

        if self._infer_error is not None:
            print(f"❌ {self._infer_error}", flush=True)
            self._infer_error = None
            return False

        result = self._infer_result
        self._infer_result = None
        if not isinstance(result, dict):
            print("❌ 推理失败: 服务器响应格式异常", flush=True)
            return False

        try:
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
                return False
        except Exception:
            print(f"❌ 解析推理结果失败:\n{traceback.format_exc()}", flush=True)
            return False

        self._chunk_step = 0

        # 统计
        t_elapsed = self._infer_elapsed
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
        return True

    def _execute_action(self, action: np.ndarray, source: str = "") -> None:
        """执行单个动作步: 解析 → 打印 RPY → 发布 MPC/夹爪 → Dora 输出。"""
        try:
            # 解析双臂动作并打印 RPY 格式 (便于调试)
            left_pose_quat, right_pose_quat = self._parse_actions(action)
            self._print_action_rpy(left_pose_quat, right_pose_quat, source=source)

            # 发送到 MPC 和夹爪控制器
            self._publish_to_mpc(left_pose_quat, right_pose_quat)

            # 也通过 Dora 输出 (兼容下游节点)
            self._send_action(action)
        except Exception:
            print(f"❌ 动作执行失败:\n{traceback.format_exc()}", flush=True)

    # ------------------------------------------------------------------
    # ROS2 发布 (MPC + 夹爪)
    # ------------------------------------------------------------------
    # DEFAULT_LEFT_RESET_POSITION = [0.22677, 0.43133, 0.91769]  # <-xr1 chucan2(ng/fg)
    # DEFAULT_LEFT_RESET_ORIENTATION = [-0.12058, 0.74318, -0.64789, 0.1157]  # <-xr1 chucan2
    # DEFAULT_RIGHT_RESET_POSITION = [0.172, -0.377, 0.875]  # <-xr1 chucan2
    # DEFAULT_RIGHT_RESET_ORIENTATION = [0.513, -0.379, 0.613, -0.467]  # <-xr1 chucan2


    DEFAULT_LEFT_RESET_POSITION = [0.271, 0.454, 0.923]
    DEFAULT_LEFT_RESET_ORIENTATION = [-0.308, 0.698, -0.577, 0.291]
    DEFAULT_RIGHT_RESET_POSITION = [0.302, -0.280, 0.900]
    DEFAULT_RIGHT_RESET_ORIENTATION = [-0.668, 0.251, -0.355, 0.604]

    # 夹爪二值化阈值: 推理返回值 >= 阈值 → 1.0 (闭合), < 阈值 → 0.0 (打开)
    GRIPPER_THRESHOLD = 0.4

    def _publish_to_mpc(
        self,
        left_pose_quat: Optional[np.ndarray],
        right_pose_quat: Optional[np.ndarray],
    ) -> None:
        """将模型输出动作转换为 MPC 格式并发布到 ROS2。

        活跃手臂发布推理结果; 非活跃手臂发布其当前位姿 (保持不动),
        避免每步都把非活跃手臂拉回复位位姿。
        MPC /reference/pose 需要: position [x,y,z] + quaternion [qx,qy,qz,qw]
        """
        # 构建 /reference/pose JSON 消息 (始终包含双臂)
        msg_data: dict[str, Any] = {}

        # 左臂: 活跃则用推理结果, 否则保持当前位姿
        if left_pose_quat is not None:
            msg_data["left_arm"] = {
                "position": [float(x) for x in left_pose_quat[:3]],
                "orientation": [float(x) for x in left_pose_quat[3:7]],
            }
        else:
            msg_data["left_arm"] = self._get_hold_pose("left")

        # 右臂: 活跃则用推理结果, 否则保持当前位姿
        if right_pose_quat is not None:
            msg_data["right_arm"] = {
                "position": [float(x) for x in right_pose_quat[:3]],
                "orientation": [float(x) for x in right_pose_quat[3:7]],
            }
        else:
            msg_data["right_arm"] = self._get_hold_pose("right")

        msg = String()
        msg.data = json.dumps(msg_data)
        self._ros_publishers["reference_pose"].publish(msg)

        # 发布夹爪指令 (按阈值二值化: >= GRIPPER_THRESHOLD → 1.0, 否则 → 0.0)
        if left_pose_quat is not None:
            gripper_msg = Float64()
            gripper_msg.data = 1.0 if float(left_pose_quat[7]) >= self.GRIPPER_THRESHOLD else 0.0
            self._ros_publishers["left_gripper"].publish(gripper_msg)

        if right_pose_quat is not None:
            gripper_msg = Float64()
            gripper_msg.data = 1.0 if float(right_pose_quat[7]) >= self.GRIPPER_THRESHOLD else 0.0
            self._ros_publishers["right_gripper"].publish(gripper_msg)

        arms_str = []
        arms_str.append("左(推理)" if left_pose_quat is not None else "左(保持)")
        arms_str.append("右(推理)" if right_pose_quat is not None else "右(保持)")
        print(f"📤 已发送到 MPC + 夹爪: {'+'.join(arms_str)}臂", flush=True)

    def _get_hold_pose(self, side: str) -> dict[str, list[float]]:
        """非活跃手臂的保持位姿: 优先取最新观测中的当前 ee_pose。

        观测键为 9 维 rotation_6d (xyz + rot6d); 观测不可用或异常时
        回退到默认复位位姿并打印警告。
        """
        state_key = f"observation_states_ee_pose_{side}"
        name = "左臂" if side == "left" else "右臂"
        arr = (self._latest_obs or {}).get(state_key)
        if arr is not None:
            a = np.asarray(arr, dtype=np.float32).ravel()
            if a.shape[0] >= 9:
                try:
                    quat = self._rot6d_to_quat(a[3:9])
                    return {
                        "position": [float(x) for x in a[:3]],
                        "orientation": [float(x) for x in quat],
                    }
                except Exception:
                    pass
        print(f"⚠ {name}无当前位姿观测, 回退到默认复位位姿", flush=True)
        if side == "left":
            return {
                "position": [float(x) for x in self.DEFAULT_LEFT_RESET_POSITION],
                "orientation": [float(x) for x in self.DEFAULT_LEFT_RESET_ORIENTATION],
            }
        return {
            "position": [float(x) for x in self.DEFAULT_RIGHT_RESET_POSITION],
            "orientation": [float(x) for x in self.DEFAULT_RIGHT_RESET_ORIENTATION],
        }

    def _reset_to_default_pose(self) -> None:
        """回到初始位置: 双臂发布默认复位位姿到 MPC /reference/pose。"""
        msg_data: dict[str, Any] = {
            "left_arm": {
                "position": [float(x) for x in self.DEFAULT_LEFT_RESET_POSITION],
                "orientation": [float(x) for x in self.DEFAULT_LEFT_RESET_ORIENTATION],
            },
            "right_arm": {
                "position": [float(x) for x in self.DEFAULT_RIGHT_RESET_POSITION],
                "orientation": [float(x) for x in self.DEFAULT_RIGHT_RESET_ORIENTATION],
            },
        }
        msg = String()
        msg.data = json.dumps(msg_data)
        self._ros_publishers["reference_pose"].publish(msg)
        print("🏠 已发布初始位姿 (双臂复位到默认位置)", flush=True)

    def _parse_actions(
        self, action: np.ndarray
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """解析模型输出，返回 (left_pose_quat, right_pose_quat)。

        每臂格式: [x, y, z, rot6d(6), gripper] (10 维) 或 [x, y, z, rpy(3), gripper] (7 维)。
        两种服务器输出约定均支持:
          - 输出 2*per_arm_dim: 完整双臂输出 (左臂在前, 右臂在后),
            按 ACTIVE_ARMS 取对应半段。
          - 输出 per_arm_dim: 单臂输出, 直接映射到 ACTIVE_ARMS 指定的手臂。
        """
        action = action.ravel()
        per_arm_dim = 10 if self.action_format == "rotation_6d" else 7
        total = action.shape[0]

        left_pose_quat: Optional[np.ndarray] = None
        right_pose_quat: Optional[np.ndarray] = None

        if total >= per_arm_dim * 2:
            # 完整双臂输出
            left_raw = action[:per_arm_dim]
            right_raw = action[per_arm_dim : per_arm_dim * 2]
            if self.active_arms in ("both", "left"):
                left_pose_quat = self._convert_action(left_raw)
            if self.active_arms in ("both", "right"):
                right_pose_quat = self._convert_action(right_raw)
        elif total >= per_arm_dim:
            # 单臂输出: 映射到活跃手臂
            converted = self._convert_action(action[:per_arm_dim])
            if self.active_arms == "left":
                left_pose_quat = converted
            elif self.active_arms == "right":
                right_pose_quat = converted
            else:
                print(
                    f"⚠ 服务器仅返回单臂动作 ({total} 维), 但 ACTIVE_ARMS={self.active_arms}, "
                    "按左臂处理",
                    flush=True,
                )
                left_pose_quat = converted
        else:
            print(
                f"⚠ 动作维度异常: {total} (期望 {per_arm_dim} 或 {per_arm_dim * 2})",
                flush=True,
            )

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
        # 零向量保护: 避免除零产生 NaN 被发布到 MPC
        n1 = np.linalg.norm(a1)
        b1 = a1 / n1 if n1 > 1e-12 else np.array([1.0, 0.0, 0.0])
        b2 = a2 - np.dot(b1, a2) * b1
        n2 = np.linalg.norm(b2)
        if n2 <= 1e-12:
            # b2 退化: 任取与 b1 正交的向量 (处理 b1 与 x 轴平行的情况)
            b2 = np.cross(b1, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(b2) <= 1e-12:
                b2 = np.cross(b1, np.array([0.0, 1.0, 0.0]))
            b2 = b2 / np.linalg.norm(b2)
        else:
            b2 = b2 / n2
        b3 = np.cross(b1, b2)
        rot_mat = np.vstack([b1, b2, b3])
        return R.from_matrix(rot_mat).as_quat()  # [x, y, z, w]

    def _print_action_rpy(
        self,
        left_pose_quat: Optional[np.ndarray],
        right_pose_quat: Optional[np.ndarray],
        source: str = "",
    ) -> None:
        """以 RPY 欧拉角格式打印推理结果 (便于调试)。"""

        def _fmt_arm(pose_quat: np.ndarray, name: str) -> None:
            pos = pose_quat[:3]
            rpy = R.from_quat(pose_quat[3:7]).as_euler("xyz", degrees=True)
            gripper = pose_quat[7]
            print(
                f"  {name}: "
                f"pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] "
                f"rpy=[{rpy[0]:.2f}°, {rpy[1]:.2f}°, {rpy[2]:.2f}°] "
                f"gripper={gripper:.3f}",
                flush=True,
            )

        header = "📐 推理结果 (RPY 角度)"
        if source:
            header += f" [{source}]"
        print(f"{header}:", flush=True)
        if left_pose_quat is not None:
            _fmt_arm(left_pose_quat, "左臂")
        if right_pose_quat is not None:
            _fmt_arm(right_pose_quat, "右臂")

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
