#!/usr/bin/env python3
"""
U-Arm 同构臂双臂遥操 + 数据采集桥接节点 (Dora).

功能:
  1. 读取左右 U-Arm 中林舵机角度 (通过 CH340 USB ×2)
  2. 关节映射: U-Arm → Astrabot 双臂 14 关节
  3. 发布到 ROS2 关节控制器控制机器人
  4. 读取机器人状态 (关节角、EE位姿、夹爪、底盘)
  5. 输出 dora 消息供 data_buffer / recorder 采集
  6. 键盘输入模拟 VR 按钮信号，控制录制状态

用法:
  # 1) 先启动 ROS2 控制栈
  #    ros2 launch astrabot_hwcontrol astrabot_xr1_evt2_arm_forward_ros2_control.launch.py
  # 2) 再通过 dora 启动本 graph
  #    dora start astrabot_data_collection_xr1_thor_uarm.yaml

数据格式:
  与 VR 遥操采集完全一致，保证下游训练兼容。
  - action_left/action_right: rotation_6d (9维) + gripper (1维) = 10维
  - observation_states_*: 与 VR 模式格式相同
"""

import os
import sys
import time
import json
import threading
import numpy as np
from typing import Optional, Literal
from collections import deque

# ---- 将 U-Arm bridge 源码加入 path (新版本, 位于 ~/mjitian_ws) ----
_BRIDGE_SRC = os.path.join(os.path.expanduser("~"), "mjitian_ws", "src", "astrabot_uarm_bridge")
if os.path.isdir(_BRIDGE_SRC):
    sys.path.insert(0, _BRIDGE_SRC)

# ---- 标定配置文件路径 ----
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# 优先使用 astrabot_uarm_bridge 包的标定文件 (双臂支持, 位于 ~/mjitian_ws)
_CALIB_DIR_NEW = os.path.join(os.path.expanduser("~"), "mjitian_ws", "src", "astrabot_uarm_bridge", "config")
_CALIB_DIR_OLD = os.path.join(
    _THIS_DIR, "..", "..", "..", "..",
    "LeRobot-Anything-U-Arm", "uarm_bridge_backup", "config")
_DEFAULT_MAPPING_YAML = os.path.join(_CALIB_DIR_NEW, "joint_mapping.yaml")
if not os.path.isfile(_DEFAULT_MAPPING_YAML):
    _DEFAULT_MAPPING_YAML = os.path.join(_CALIB_DIR_OLD, "joint_mapping.yaml")

import dora
import pyarrow as pa
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float64, String
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, Point, Quaternion, TwistStamped
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener

from scipy.spatial.transform import Rotation as R

# ---- U-Arm bridge 模块 ----
from astrabot_uarm_bridge.servo_reader import ServoReader
from astrabot_uarm_bridge.joint_mapper import JointMapper
from astrabot_uarm_bridge.safety_filter import SafetyFilter

# ---- Astrabot 工具 ----
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "robot_common"))
from robot_common.utils.astrabot.transform_util import Transform, Rotation


# ============================================================
# 标定配置加载
# ============================================================

def _load_joint_mapping(yaml_path: str | None = None) -> dict:
    """从 YAML 文件加载双臂关节映射参数；文件不存在时返回默认值。

    Returns:
        dict: {
            "max_step_rad": ..., "jump_threshold_rad": ..., "max_consecutive_miss": ...,
            "startup_delay": ..., "align_duration": ...,
            "right_ch340_port": [...], "left_ch340_port": [...],
            "right": {右臂标定}, "left": {左臂标定},
        }
    """
    # 单臂默认值模板
    _arm_default = {
        "joint_order": list(range(7)),
        "joint_sign": [1] * 7,
        "joint_offset_deg": [0.0] * 7,
        "joint_lower_limit_deg": [-170.0] * 7,
        "joint_upper_limit_deg": [170.0] * 7,
        "gripper_enabled": False,
        "gripper_servo_idx": 7,
        "gripper_deg_min": 0.0,
        "gripper_deg_max": 90.0,
        "gripper_invert": False,
    }

    default = {
        "max_step_rad": 0.05,
        "jump_threshold_rad": 0.3,
        "max_consecutive_miss": 20,
        "startup_delay": 2.0,
        "align_duration": 5.0,
        "right_ch340_port": [4, 2, 2],
        "left_ch340_port": [4, 2, 1],
        "right": dict(_arm_default),
        "left": dict(_arm_default),
    }

    path = yaml_path or os.getenv("UARM_MAPPING_YAML", _DEFAULT_MAPPING_YAML)
    if not path or not os.path.isfile(path):
        print(f"[UArmTeleop] ⚠️ 标定文件不存在: {path}, 使用默认参数 (所有关节同向无偏移)")
        return default

    try:
        # 尝试用 yaml 库加载
        import yaml as _yaml
        with open(path, "r") as f:
            data = _yaml.safe_load(f)
    except ImportError:
        print(f"[UArmTeleop] ⚠️ PyYAML 未安装，使用默认参数")
        return default
    except Exception as e:
        print(f"[UArmTeleop] ⚠️ 标定文件加载失败: {e}, 使用默认参数")
        return default

    # 提取 uarm_bridge_node 下的 ros__parameters
    params = data.get("uarm_bridge_node", {}).get("ros__parameters", data)

    # ==== 共享参数 ====
    for key in ["max_step_rad", "jump_threshold_rad", "max_consecutive_miss",
                 "startup_delay", "align_duration"]:
        if key in params:
            default[key] = float(params[key])

    # ==== CH340 端口 ====
    for key in ["right_ch340_port", "left_ch340_port"]:
        if key in params:
            default[key] = [int(v) for v in params[key]]

    # ==== 双臂标定 (right_*, left_* 前缀) ====
    def _parse_arm_params(prefix: str) -> dict:
        arm = dict(_arm_default)
        for arm_key in _arm_default:
            full_key = f"{prefix}_{arm_key}"
            if full_key in params:
                val = params[full_key]
                if isinstance(val, list):
                    if "joint_order" in arm_key:
                        val = [int(v) for v in val]
                    else:
                        val = [float(v) for v in val]
                elif isinstance(val, (int, float)):
                    val = float(val)
                elif isinstance(val, bool):
                    pass  # keep bool as-is
                arm[arm_key] = val
        return arm

    default["right"] = _parse_arm_params("right")
    default["left"] = _parse_arm_params("left")

    # ==== 向后兼容旧格式 (无 right_/left_ 前缀的平铺参数 → 右臂) ====
    if "joint_sign" in params:
        print("[UArmTeleop] ⚠️ 检测到旧格式标定文件，将平铺参数映射到右臂")
        for arm_key in _arm_default:
            if arm_key in params:
                val = params[arm_key]
                if isinstance(val, list):
                    if "joint_order" in arm_key:
                        val = [int(v) for v in val]
                    else:
                        val = [float(v) for v in val]
                default["right"][arm_key] = val
        # 共享参数回退
        for key in ["max_step_rad", "jump_threshold_rad", "max_consecutive_miss"]:
            if key in params:
                default[key] = float(params[key])

    print(f"[UArmTeleop] ✅ 已加载标定: {path}")
    for side in ["right", "left"]:
        arm = default[side]
        print(f"  [{side}] sign={arm['joint_sign']}  "
              f"offset={[f'{v:.2f}' for v in arm['joint_offset_deg']]}  "
              f"gripper={'ON' if arm['gripper_enabled'] else 'OFF'}")
    return default


# ============================================================
# 常量
# ============================================================

LEFT_JOINTS_NAME  = [f"left_arm_{i}_joint"  for i in range(1, 8)]
RIGHT_JOINTS_NAME = [f"right_arm_{i}_joint" for i in range(1, 8)]
HEAD_JOINTS_NAME  = ["head_pitch_joint", "head_yaw_joint"]

# ROS2 控制话题
JOINT_CMD_TOPIC = "/astrabot_arm_forward_position_controller/commands"

# 默认参数
DEFAULT_READ_HZ   = 50
DEFAULT_PUB_HZ    = 50
DEFAULT_FPS       = 15  # 采集帧率


def _ensure_numpy(v):
    """确保 value 是 numpy array。"""
    if v is None:
        return None
    return np.asarray(v, dtype=np.float64)


# ============================================================
# ROS2 机器人接口
# ============================================================

class RobotInterface(Node):
    """封装机器人 ROS2 通信: 订阅状态, 发布关节指令。"""

    def __init__(self):
        super().__init__("uarm_teleop_control_node")

        # ---- 关节状态 ----
        self.joint_positions = {
            "left":  [0.0] * 7,
            "right": [0.0] * 7,
            "head":  [0.0] * 2,
        }
        self.gripper_state = {
            "left":  {"cmd": 0.0, "state": 0.0},
            "right": {"cmd": 0.0, "state": 0.0},
        }

        # ---- 底盘 ----
        self.chassis_cmd_vel = None
        self.chassis_obs_vel = None
        self.chassis_pose     = None

        # ---- 订阅 ----
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self.create_subscription(TwistStamped, "/ecu/cmd_vel", self._on_chassis_cmd_vel, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)

        # ---- 发布 (关节指令) ----
        self._cmd_pub = self.create_publisher(Float64MultiArray, JOINT_CMD_TOPIC, 10)

        # ---- 发布 (夹爪) ----
        self._right_gripper_pub = self.create_publisher(Float64, "/rm_right/rm_driver/teleop_gripper_float", 10)
        self._left_gripper_pub = self.create_publisher(Float64, "/rm_left/rm_driver/teleop_gripper_float", 10)

        # ---- TF ----
        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- 后台 spin 线程 ----
        self._spin_thread = threading.Thread(target=rclpy.spin, args=(self,), daemon=True)
        self._spin_thread.start()

    # ---- 回调 ----
    def _on_joint_states(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            for i, ln in enumerate(LEFT_JOINTS_NAME):
                if name == ln:
                    self.joint_positions["left"][i] = pos
                    break
            for i, rn in enumerate(RIGHT_JOINTS_NAME):
                if name == rn:
                    self.joint_positions["right"][i] = pos
                    break
            for i, hn in enumerate(HEAD_JOINTS_NAME):
                if name == hn:
                    self.joint_positions["head"][i] = pos
                    break

    def _on_chassis_cmd_vel(self, msg: TwistStamped):
        self.chassis_cmd_vel = msg

    def _on_odom(self, msg: Odometry):
        self.chassis_obs_vel = msg.twist.twist
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.chassis_pose = np.array([pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w])

    # ---- 发布关节命令 ----
    def publish_joint_cmd(self, left_joints: np.ndarray, right_joints: np.ndarray):
        """发布 14 维关节命令 [左7 | 右7]"""
        cmd = Float64MultiArray()
        cmd.data = list(left_joints) + list(right_joints)
        self._cmd_pub.publish(cmd)

    # ---- 发布夹爪 ----
    def publish_gripper(self, side: str, normalized: float):
        """发布夹爪开度 (0=关, 1=开)。

        Args:
            side: "left" 或 "right"
            normalized: 归一化开度 [0, 1]
        """
        pub = self._right_gripper_pub if side == "right" else self._left_gripper_pub
        msg = Float64()
        msg.data = float(normalized)
        pub.publish(msg)

    # ---- EE 位姿 (通过 TF) ----
    def wait_for_tf(self, timeout: float = 10.0) -> bool:
        """等待 TF 树就绪（left_tcp_link 和 right_tcp_link 均可查询）。

        Returns:
            True  TF 就绪
            False 超时
        """
        print(f"[RobotInterface] 等待 TF 连接 (超时 {timeout}s) ...", flush=True)
        start = time.time()
        while time.time() - start < timeout:
            try:
                left_ok = self.tf_buffer.can_transform(
                    "base_link", "left_tcp_link", rclpy.time.Time())
                right_ok = self.tf_buffer.can_transform(
                    "base_link", "right_tcp_link", rclpy.time.Time())
                if left_ok and right_ok:
                    elapsed = time.time() - start
                    print(f"[RobotInterface] ✅ TF 已连接 (耗时 {elapsed:.1f}s)", flush=True)
                    return True
            except Exception:
                pass
            time.sleep(0.5)

        print("[RobotInterface] ❌ TF 连接超时！请确认：", flush=True)
        print("  1. ROS2 控制栈已启动：ros2 launch astrabot_hwcontrol ...", flush=True)
        print("  2. robot_state_publisher 正在运行", flush=True)
        print("  3. /joint_states 话题有数据", flush=True)
        return False

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (left_ee_7d, right_ee_7d) 各为 [x,y,z, qx,qy,qz,qw]"""
        result = {}
        for side, link in [("left", "left_tcp_link"), ("right", "right_tcp_link")]:
            try:
                tcp = self.tf_buffer.lookup_transform("base_link", link, rclpy.time.Time())
                pos = [tcp.transform.translation.x, tcp.transform.translation.y, tcp.transform.translation.z]
                ori = [tcp.transform.rotation.x, tcp.transform.rotation.y,
                       tcp.transform.rotation.z, tcp.transform.rotation.w]
                result[side] = np.array(pos + ori)
            except Exception:
                result[side] = np.zeros(7)
        return result.get("left", np.zeros(7)), result.get("right", np.zeros(7))

    def shutdown(self):
        self.destroy_node()


# ============================================================
# 键盘监听 (非阻塞)
# ============================================================

class KeyboardListener:
    """在后台线程中监听键盘按键，映射为按钮信号。

    按键映射:
      A / a          → record toggle (Button_A)
      B / b          → reset (Button_B)
      Q / q          → Fun_Button_Y (terminate)
      R / r          → Fun_JS_right_push_up (smooth)
      F / f          → Fun_JS_right_push_down (fail)
      T / t          → Fun_JS_right_push_right (abort)
      E / e          → Fun_JS_right_push_left (corrected)
      I / i          → Fun_JS_left_push_up (head up)
      K / k          → Fun_JS_left_push_down (head down)

      注意: X (下一个skill) 和 Y (完成) 已屏蔽，专注录制单个 skill。
    """

    KEY_MAP = {
        "a": "Button_A",
        "b": "Button_B",
        # "x": "Button_X",   # 已屏蔽: 专注单 skill
        # "y": "Button_Y",   # 已屏蔽: 专注单 skill
        "q": "Fun_Button_Y",
        "r": "Fun_JS_right_push_up",
        "f": "Fun_JS_right_push_down",
        "t": "Fun_JS_right_push_right",
        "e": "Fun_JS_right_push_left",
        "i": "Fun_JS_left_push_up",
        "k": "Fun_JS_left_push_down",
        "1": "Button_LJS",
    }
    # 按钮功能描述
    BUTTON_DESC = {
        "Button_A": "录制开关 (Toggle Record)",
        "Button_B": "重置 Skill (Reset Skill)",
        # "Button_X": "下一个 Skill",   # 已屏蔽
        # "Button_Y": "完成 (Done)",     # 已屏蔽
        "Fun_Button_Y": "终止 (Terminate)",
        "Fun_JS_right_push_up": "标记: 成功 (Smooth)",
        "Fun_JS_right_push_down": "标记: 失败 (Fail)",
        "Fun_JS_right_push_right": "标记: 中断 (Abort)",
        "Fun_JS_right_push_left": "标记: 纠正 (Corrected)",
        "Fun_JS_left_push_up": "抬头 (Head Up)",
        "Fun_JS_left_push_down": "低头 (Head Down)",
        "Button_LJS": "底盘控制切换",
    }
    def __init__(self):
        self._lock = threading.Lock()
        self._button_states: dict[str, bool] = {}
        self._button_edge: dict[str, int] = {}   # 0=none, 1=rising, -1=falling
        self._running = False
        self._thread  = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="kb-listener")
        self._thread.start()
        print("[UArmTeleop] 键盘监听已启动.", flush=True)
        print("  按键映射: A=录制开关 X=下一个skill Y=完成 Q=终止", flush=True)
        print("           R=状态成功 F=状态失败 T=状态中断 E=状态纠正 I=抬头 K=低头", flush=True)

    def stop(self):
        self._running = False

    def _loop(self):
        """键盘读取主循环: 轮询命令文件 /tmp/uarm_kb_cmd。

        为什么不用 /dev/tty 直读:
          dora run 是前台进程组，子进程读 /dev/tty 会触发 SIGTTIN 
          被内核挂起。所以改为文件轮询——简单可靠，无需终端权限。
        """
        cmd_file = "/tmp/uarm_kb_cmd"
        print(f"[UArmTeleop] ⌨  键盘模式: 轮询 {cmd_file}", flush=True)
        print(f"  另开终端运行: python3 kb_send.py  (推荐，交互式)", flush=True)
        print(f"  或直接:       echo a > {cmd_file}  (录制开关)", flush=True)
        last_mtime = 0
        while self._running:
            try:
                if os.path.exists(cmd_file):
                    mtime = os.path.getmtime(cmd_file)
                    if mtime > last_mtime:
                        last_mtime = mtime
                        with open(cmd_file, "r") as f:
                            ch = f.read(1).strip().lower()
                        if ch:
                            self._handle_key(ch)
            except Exception:
                pass
            time.sleep(0.1)

    def _handle_key(self, ch: str):
        if ch not in self.KEY_MAP:
            return
        name = self.KEY_MAP[ch]
        with self._lock:
            prev = self._button_states.get(name, False)
            if not prev:
                # 上升沿
                self._button_states[name] = True
                self._button_edge[name] = 1
                desc = self.BUTTON_DESC.get(name, name)
                print(f"[UArmTeleop] ⌨  {ch.upper()} → {name} ({desc})", flush=True)
                # 自动释放 (150ms 后)
                threading.Timer(0.15, self._auto_release, (name,)).start()

    def _auto_release(self, name: str):
        with self._lock:
            if self._button_states.get(name, False):
                self._button_states[name] = False
                if self._button_edge.get(name, 0) != -1:
                    self._button_edge[name] = -1  # 下降沿

    def get_and_clear_edge(self, name: str) -> bool:
        """读取是否有上升沿并清除。"""
        with self._lock:
            val = self._button_edge.pop(name, 0)
        return val == 1

    def get_state(self, name: str) -> bool:
        """读取当前按钮状态。"""
        with self._lock:
            return self._button_states.get(name, False)


# ============================================================
# 主节点
# ============================================================

class UArmTeleopControlNode:
    """U-Arm 同构臂双臂遥操 + 控制 + 数据采集 一体化 Dora 节点。

    替代原有的 teleop (VR) + control_astrabot + robot_daemon 三个节点。
    支持左右两个 U-Arm 同时控制 AstraBot 双臂。
    输出与原有节点完全一致的数据格式。
    """

    def __init__(self):
        # ---- 环境变量 ----
        self.fps          = float(os.getenv("FPS", DEFAULT_FPS))
        self.robot_type   = os.getenv("ROBOT_TYPE", "evt11")
        self.read_hz      = float(os.getenv("UARM_READ_HZ", DEFAULT_READ_HZ))
        self.pub_hz       = float(os.getenv("UARM_PUB_HZ", DEFAULT_PUB_HZ))
        self.align_dur    = float(os.getenv("UARM_ALIGN_DURATION", 5.0))
        self.startup_delay = float(os.getenv("UARM_STARTUP_DELAY", 2.0))

        # ---- ROS2 ----
        rclpy.init()
        self.robot = RobotInterface()

        # ---- 标定加载 ----
        calib = _load_joint_mapping()
        self.calib = calib  # 完整标定: calib["right"], calib["left"], 共享参数

        # 使用标定文件中的 startup_delay / align_dur (如果存在)
        self.startup_delay = float(calib.get("startup_delay", self.startup_delay))
        self.align_dur = float(calib.get("align_duration", self.align_dur))

        # ---- U-Arm 舵机读取器 (双臂) ----
        print("[UArmTeleop] 正在初始化双臂舵机读取器 ...")
        right_port = calib.get("right_ch340_port", None)
        left_port  = calib.get("left_ch340_port", None)

        self._right_reader = ServoReader(num_servos=8, port_numbers=right_port)
        self._left_reader  = ServoReader(num_servos=8, port_numbers=left_port)
        self._right_reader.start(hz=self.read_hz)
        self._left_reader.start(hz=self.read_hz)
        print(f"[UArmTeleop] 双臂舵机读取器已启动 @ {self.read_hz}Hz")
        if right_port:
            print(f"  右手 port={right_port}")
        if left_port:
            print(f"  左手 port={left_port}")

        # ---- 右臂映射 + 安全 ----
        rc = calib["right"]
        self._right_mapper = JointMapper(
            joint_order=rc["joint_order"],
            joint_sign=rc["joint_sign"],
            joint_offset_deg=rc["joint_offset_deg"],
            lower_limit_deg=rc["joint_lower_limit_deg"],
            upper_limit_deg=rc["joint_upper_limit_deg"],
        )
        self._right_safety = SafetyFilter(
            lower_limit_rad=self._right_mapper.lower_limit_rad,
            upper_limit_rad=self._right_mapper.upper_limit_rad,
            max_step_rad=calib["max_step_rad"],
            jump_threshold_rad=calib["jump_threshold_rad"],
            max_consecutive_miss=int(calib["max_consecutive_miss"]),
        )

        # ---- 左臂映射 + 安全 ----
        lc = calib["left"]
        self._left_mapper = JointMapper(
            joint_order=lc["joint_order"],
            joint_sign=lc["joint_sign"],
            joint_offset_deg=lc["joint_offset_deg"],
            lower_limit_deg=lc["joint_lower_limit_deg"],
            upper_limit_deg=lc["joint_upper_limit_deg"],
        )
        self._left_safety = SafetyFilter(
            lower_limit_rad=self._left_mapper.lower_limit_rad,
            upper_limit_rad=self._left_mapper.upper_limit_rad,
            max_step_rad=calib["max_step_rad"],
            jump_threshold_rad=calib["jump_threshold_rad"],
            max_consecutive_miss=int(calib["max_consecutive_miss"]),
        )

        # ---- 键盘监听 ----
        self.kb = KeyboardListener()
        self.kb.start()

        # ---- Dora 节点 ----
        self.node = dora.Node()

        # ---- 等待 TF 就绪 ----
        if not self.robot.wait_for_tf(timeout=10.0):
            print("[UArmTeleop] ❌ TF 未就绪，节点退出。请先启动 ROS2 控制栈。", flush=True)
            self._shutdown()
            raise RuntimeError("TF tree not available — is the ROS2 control stack running?")

        # ---- 状态机 ----
        self._start_time = time.time()
        self._phase = "startup"  # startup → align → teleop
        self._align_start_right = None  # 软对齐: 右臂初始位置
        self._align_start_left  = None  # 软对齐: 左臂初始位置
        self._safety_warn_count = 0

        # ---- 缓存 ----
        self._prev_button: dict[str, bool] = {}
        self._episode_recording = False

        print("[UArmTeleop] 双臂遥操初始化完成。")

    # ================================================================
    # 主循环
    # ================================================================

    def run(self):
        pub_interval  = 1.0 / self.pub_hz
        state_interval = 1.0 / self.fps
        last_pub_time   = 0.0
        last_state_time = 0.0

        print("[UArmTeleop] 开始双臂遥操主循环 ...")

        for event in self.node:
            now = time.time()

            if event["type"] == "INPUT":
                eid = event["id"]

                if eid == "tick":
                    # ---- 控制循环 ----
                    if now - last_pub_time >= pub_interval:
                        last_pub_time = now
                        self._control_step(now)

                    # ---- 状态输出 ----
                    if now - last_state_time >= state_interval:
                        last_state_time = now
                        self._publish_state()

                    # ---- 按钮输出 ----
                    self._publish_buttons()

                elif eid == "stop":
                    break

        self._shutdown()

    # ================================================================
    # 控制步 (双臂)
    # ================================================================

    def _control_step(self, now: float):
        """读取左右 U-Arm，映射关节，安全过滤，发布双臂指令。"""
        elapsed = now - self._start_time

        # ---- 启动延迟 ----
        if elapsed < self.startup_delay:
            return

        # ---- 读取左右 U-Arm ----
        right_uarm = self._right_reader.latest  # 8 舵机角度 (度)
        left_uarm  = self._left_reader.latest

        # ---- 关节映射 → 目标关节角 (弧度) ----
        if right_uarm is None or np.any(np.isnan(right_uarm)):
            right_target = None
        else:
            right_target = self._right_mapper.map(right_uarm)

        if left_uarm is None or np.any(np.isnan(left_uarm)):
            left_target = None
        else:
            left_target = self._left_mapper.map(left_uarm)

        # ---- 软对齐 ----
        if self._phase == "startup":
            self._phase = "align"
            self._align_start_right = _ensure_numpy(self.robot.joint_positions["right"])
            self._align_start_left  = _ensure_numpy(self.robot.joint_positions["left"])
            self._right_safety.reset()
            self._left_safety.reset()
            print(f"[UArmTeleop] 开始双臂软对齐 ({self.align_dur}s) ...")
            print(f"  右臂起点: {np.degrees(self._align_start_right).round(1)}°")
            print(f"  左臂起点: {np.degrees(self._align_start_left).round(1)}°")

        if self._phase == "align":
            align_elapsed = elapsed - self.startup_delay
            blend = align_elapsed / self.align_dur
            blend = blend * blend * (3.0 - 2.0 * blend)  # smoothstep

            if align_elapsed >= self.align_dur:
                self._phase = "teleop"
                self._right_safety.reset()
                self._left_safety.reset()
                print("[UArmTeleop] ✅ 双臂软对齐完成! 进入遥操模式")
                # 直接使用映射值
                right_cmd = right_target if right_target is not None else np.zeros(7)
                left_cmd  = left_target  if left_target  is not None else np.zeros(7)
            else:
                # 混合阶段
                right_cmd = right_target if right_target is not None else np.zeros(7)
                left_cmd  = left_target  if left_target  is not None else np.zeros(7)
                if self._align_start_right is not None and right_target is not None:
                    right_cmd = self._align_start_right + blend * (right_target - self._align_start_right)
                if self._align_start_left is not None and left_target is not None:
                    left_cmd = self._align_start_left + blend * (left_target - self._align_start_left)
        else:
            # teleop 阶段: 直接使用映射值
            right_cmd = right_target if right_target is not None else np.zeros(7)
            left_cmd  = left_target  if left_target  is not None else np.zeros(7)

        # ---- 安全过滤 ----
        right_filtered, right_ok = self._right_safety.filter(right_cmd)
        left_filtered, left_ok   = self._left_safety.filter(left_cmd)

        if not right_ok or not left_ok:
            self._safety_warn_count += 1
            if self._safety_warn_count % 50 == 1:
                print(f"[UArmTeleop] ⚠️ 安全过滤器触发! (R={right_ok} L={left_ok})", flush=True)
            # 安全过滤失败时仍输出过滤后的值（filter 内部已刹车）
            # 不要 return，继续发布刹车指令

        # ---- 发布双臂命令 (14 维: [左7 | 右7]) ----
        self.robot.publish_joint_cmd(left_filtered, right_filtered)

        # ---- 夹爪控制 ----
        if right_uarm is not None:
            self._step_gripper("right", self.calib["right"], right_uarm)
        if left_uarm is not None:
            self._step_gripper("left", self.calib["left"], left_uarm)

    # ================================================================
    # 夹爪控制 (支持左右)
    # ================================================================

    def _step_gripper(self, side: str, arm_calib: dict, uarm_angles: np.ndarray):
        """从 U-Arm 第 8 路舵机读取夹爪角度，归一化后发布。

        Args:
            side: "left" 或 "right"
            arm_calib: 该臂的标定参数字典
            uarm_angles: 8 路舵机角度 (度), index 7 = 夹爪
        """
        if not arm_calib.get("gripper_enabled", False):
            return

        idx   = int(arm_calib.get("gripper_servo_idx", 7))
        deg   = float(uarm_angles[idx])
        d_min = float(arm_calib.get("gripper_deg_min", 0.0))
        d_max = float(arm_calib.get("gripper_deg_max", 90.0))
        inv   = bool(arm_calib.get("gripper_invert", False))

        if d_max == d_min:
            return
        normalized = np.clip((deg - d_min) / (d_max - d_min), 0.0, 1.0)
        if inv:
            normalized = 1.0 - normalized

        self.robot.publish_gripper(side, normalized)
        # 同步更新夹爪状态（供数据采集使用）
        self.robot.gripper_state[side]["cmd"]   = normalized
        self.robot.gripper_state[side]["state"] = normalized

    # ================================================================
    # 状态发布
    # ================================================================

    def _publish_state(self):
        """读取机器人状态并以 dora 消息输出。格式与 control_astrabot 完全一致。"""
        # 关节角
        joint_l = np.array(self.robot.joint_positions["left"], dtype=np.float64)
        joint_r = np.array(self.robot.joint_positions["right"], dtype=np.float64)
        joint_h = np.array(self.robot.joint_positions["head"], dtype=np.float64)

        self.node.send_output("joint_angle_l", pa.array(joint_l))
        self.node.send_output("joint_angle_r", pa.array(joint_r))
        self.node.send_output("joint_angle_head", pa.array(joint_h))

        # EE 位姿 (rotation_6d)
        ee_l, ee_r = self.robot.get_ee_pose()  # [x,y,z,qx,qy,qz,qw]
        ee_6d_l = self._pose_to_rotation6d(ee_l)
        ee_6d_r = self._pose_to_rotation6d(ee_r)
        self.node.send_output("ee_pose_l", pa.array(ee_6d_l))
        self.node.send_output("ee_pose_r", pa.array(ee_6d_r))

        # 夹爪状态
        gripper_l = self.robot.gripper_state["left"]["state"]
        gripper_r = self.robot.gripper_state["right"]["state"]
        self.node.send_output("gripper_l", pa.array([float(gripper_l)]))
        self.node.send_output("gripper_r", pa.array([float(gripper_r)]))

        # 底盘状态
        if self.robot.chassis_obs_vel is not None:
            obs_vel = np.array([
                self.robot.chassis_obs_vel.linear.x,
                self.robot.chassis_obs_vel.linear.y,
                self.robot.chassis_obs_vel.angular.z,
            ])
            self.node.send_output("chassis_state", pa.array(obs_vel))

        if self.robot.chassis_pose is not None:
            cp = self.robot.chassis_pose
            tf_cp = Transform(rotation=Rotation.from_quat(cp[3:]), translation=cp[:3])
            self.node.send_output("chassis_pose", pa.array(tf_cp.to_rep(to_rep="rotation_6d")))

        # ---- Action 输出 (rotation_6d + gripper) ----
        # 使用机器人当前 EE 位姿作为 action (因为机器人在跟随 U-Arm)
        action_left  = np.concatenate([ee_6d_l, [float(gripper_l)]])
        action_right = np.concatenate([ee_6d_r, [float(gripper_r)]])
        self.node.send_output("action_left",  pa.array(action_left))
        self.node.send_output("action_right", pa.array(action_right))

        # 底盘 action
        if self.robot.chassis_cmd_vel is not None:
            cmd_vel = np.array([
                self.robot.chassis_cmd_vel.twist.linear.x,
                self.robot.chassis_cmd_vel.twist.linear.y,
                self.robot.chassis_cmd_vel.twist.angular.z,
            ])
            self.node.send_output("action_chassis", pa.array(cmd_vel))

    @staticmethod
    def _pose_to_rotation6d(pose_7d: np.ndarray) -> np.ndarray:
        """[x,y,z,qx,qy,qz,qw] → rotation_6d [x,y,z, r1..r6]"""
        tf = Transform(
            rotation=Rotation.from_quat(pose_7d[3:]),
            translation=pose_7d[:3],
        )
        return tf.to_rep(to_rep="rotation_6d")

    # ================================================================
    # 按钮发布
    # ================================================================

    def _publish_buttons(self):
        """输出 VR 按钮对应的 dora 信号 (来源于键盘)。
        
        行为与原始 teleop 节点一致: 仅在状态变化时发布。
        """
        # 需要监听并发布的按钮列表
        monitored_buttons = [
            "Button_A",
            "Button_B",
            # "Button_X", "Button_Y",  # 已屏蔽: 专注单 skill
            "Fun_Button_Y",
            "Fun_JS_right_push_up", "Fun_JS_right_push_down",
            "Fun_JS_right_push_right", "Fun_JS_right_push_left",
            "Fun_JS_left_push_up", "Fun_JS_left_push_down",
            "Button_LJS",
        ]

        for name in monitored_buttons:
            has_edge = self.kb.get_and_clear_edge(name)  # 上升沿
            current  = self.kb.get_state(name)
            prev     = self._prev_button.get(name, False)

            if has_edge:
                # 上升沿: 发送 True
                self.node.send_output(name, pa.array([True]))
                self._prev_button[name] = True
                desc = KeyboardListener.BUTTON_DESC.get(name, name)
                print(f"[UArmTeleop] ✅ 已发送: {name} ({desc})", flush=True)
            elif prev and not current:
                # 下降沿: 发送 False
                self.node.send_output(name, pa.array([False]))
                self._prev_button[name] = False

        # 遥杆信号: 发送一次初始中立值即可 (后续仅在变化时发送)
        if "Axis_LJS" not in self._prev_button:
            self.node.send_output("Axis_LJS", pa.array([[0.0, 0.0]]))
            self.node.send_output("Axis_RJS", pa.array([[0.0, 0.0]]))
            self._prev_button["Axis_LJS"] = True
            self._prev_button["Axis_RJS"] = True

    # ================================================================
    # 清理
    # ================================================================

    def _shutdown(self):
        print("[UArmTeleop] 正在关闭 ...")
        self.kb.stop()
        self._right_reader.stop()
        self._left_reader.stop()
        self.robot.shutdown()
        try:
            rclpy.shutdown()
        except Exception:
            pass
        print("[UArmTeleop] 已关闭。")


# ============================================================
# 入口
# ============================================================

def main():
    node = UArmTeleopControlNode()
    node.run()


if __name__ == "__main__":
    main()
