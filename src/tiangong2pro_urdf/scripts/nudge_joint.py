#!/usr/bin/env python3
"""
nudge_joint.py — 真机上机标定用小工具: 只动一个关节, 只动一点点。

用途 (上机验证 Stage 2):
    核对"真机动的关节"与"RViz 里同名的关节"是不是同一个, 方向对不对。

为什么不用 `ros2 topic pub /arm/cmd_pos`:
    真机硬件接口本身就在以 200 Hz 往 /arm/cmd_pos 发指令, 手动 pub 会和它
    打架。正确做法是走 ForwardCommandController 的命令话题, 让指令经过
    硬件接口的正常链路 (含位置限位 / 限速软启动), 既测了真实路径又安全。

用法:
    # 列出关节与当前角度, 不动
    python3 nudge_joint.py --list

    # 把左肩俯仰 (shoulder_pitch_l_joint) 正方向推 1°
    python3 nudge_joint.py shoulder_pitch_l_joint 1.0

    # 反方向推 0.5°
    python3 nudge_joint.py shoulder_pitch_l_joint -0.5

安全设计:
    - 默认只允许 +/-2°, 想更大必须显式 --allow-big
    - 发送前打印"关节名 -> 当前角度 -> 目标角度", 发送后再回读确认
    - 一次只改一个关节, 其余 13 个原样回填, 避免别的关节被带到 0
"""

import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

CONTROLLER = "tiangong2pro_arm_forward_position_controller"
CMD_TOPIC = f"/{CONTROLLER}/commands"

# 必须与 real_controllers.yaml 里 ForwardCommandController 的 joints 顺序一致。
JOINTS = [
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
]


class Nudger(Node):
    def __init__(self):
        super().__init__("nudge_joint")
        self._js = None
        self.create_subscription(
            JointState, "/joint_states", self._on_js,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.pub = self.create_publisher(Float64MultiArray, CMD_TOPIC, 10)

    def _on_js(self, msg):
        self._js = msg

    def wait_for_state(self, timeout=10.0):
        import time
        t0 = time.time()
        while self._js is None and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.2)
        return self._js is not None

    def current(self):
        """按 JOINTS 顺序取出当前位置; 缺任何一个都报错。"""
        by_name = dict(zip(self._js.name, self._js.position))
        missing = [j for j in JOINTS if j not in by_name]
        if missing:
            raise SystemExit(f"/joint_states 里缺这些关节: {missing}\n"
                             f"实际收到: {sorted(by_name)}")
        return [by_name[j] for j in JOINTS]

    def send(self, values, repeats=5):
        import time
        msg = Float64MultiArray()
        msg.data = [float(v) for v in values]
        # 硬件接口对指令做限速, 单发一条可能只走一小步; 多刷几次让它走完。
        # ForwardCommandController 会锁存最后一条, 所以重复发同一组值是安全的。
        for _ in range(repeats):
            self.pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.1)
            time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(description="只动一个关节, 只动一点点 (真机标定用)")
    ap.add_argument("joint", nargs="?", help="关节名, 例如 shoulder_pitch_l_joint")
    ap.add_argument("delta_deg", nargs="?", type=float, help="角度增量(度), 正负均可")
    ap.add_argument("--list", action="store_true", help="只列出关节与当前角度")
    ap.add_argument("--allow-big", action="store_true",
                    help="允许超过 +/-2° (默认拒绝, 防手滑)")
    args = ap.parse_args()

    rclpy.init()
    node = Nudger()

    if not node.wait_for_state():
        node.get_logger().error("/joint_states 没有数据 —— 硬件接口起来了吗?")
        return 1

    cur = node.current()

    if args.list or args.joint is None:
        print(f"{'关节':26s} {'当前角度(rad)':>14s} {'当前角度(deg)':>14s}")
        print("-" * 58)
        for name, val in zip(JOINTS, cur):
            print(f"{name:26s} {val:>14.5f} {val * 180.0 / 3.141592653589793:>14.3f}")
        if args.joint is None and not args.list:
            print("\n未指定关节。用法: nudge_joint.py <关节名> <角度增量>")
        return 0

    if args.joint not in JOINTS:
        print(f"未知关节: {args.joint}\n可用: {', '.join(JOINTS)}")
        return 1
    if args.delta_deg is None:
        print("缺少角度增量。用法: nudge_joint.py <关节名> <角度增量>")
        return 1
    if abs(args.delta_deg) > 2.0 and not args.allow_big:
        print(f"拒绝执行: 增量 {args.delta_deg}° 超过 +/-2°。"
              f"确认无误请加 --allow-big。")
        return 1

    idx = JOINTS.index(args.joint)
    before = cur[idx]
    target = before + args.delta_deg * 3.141592653589793 / 180.0

    print(f"关节:     {args.joint}  (index {idx})")
    print(f"当前:     {before:+.5f} rad  ({before * 180 / 3.141592653589793:+.3f}°)")
    print(f"目标:     {target:+.5f} rad  (+{args.delta_deg}°)")
    print(f"指令话题: {CMD_TOPIC}")
    print()
    print("★ 现在盯着真机: 动的是不是这个关节? 方向是不是正的?")

    values = list(cur)
    values[idx] = target
    node.send(values)

    # 回读确认
    import time
    t0 = time.time()
    node._js = None
    while node._js is None and time.time() - t0 < 3.0:
        rclpy.spin_once(node, timeout_sec=0.2)
    if node._js is not None:
        after = dict(zip(node._js.name, node._js.position)).get(args.joint)
        if after is not None:
            d = (after - before) * 180.0 / 3.141592653589793
            print(f"\n回读:     {after:+.5f} rad  (实际变化 {d:+.3f}°)")
            if abs(d) < 0.05:
                print("  ↑ 几乎没动。可能是: 指令被硬件接口限速(正常, 会慢慢跟上),")
                print("    或 spd 单位配错导致驱动器不动, 或该关节被限位挡住。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
