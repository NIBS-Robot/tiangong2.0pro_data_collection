#!/usr/bin/env python3
"""MPC 指令输出回归测试（金标准回放）。

思路:
    在与真机隔离的 ROS_DOMAIN_ID 中启动与生产相同的 launch
    (tiangong2pro_controller_bringup tiangong2pro_arm.launch.py),
    用固定的 /reference/pose 输入驱动如下链路:

        /reference/pose -> astrabot_arbitration -> /reference/cmd
        -> tiangong2pro_mrt (referenceCallback -> TargetTrajectories)
        -> tiangong2pro_mpc (policy)
        -> tiangong2pro_mrt (follow_controller)
        -> /tiangong2pro_arm_forward_position_controller/commands

    录制 commands 输出并与金标准文件对比。代码改动(例如删除死代码)后重跑,
    若尾窗(稳态)内每关节输出与金标准一致(容差内), 则认为功能未受影响。

    对比口径:
        - 主判据: /ee/pose_cmd (控制器对指令关节做 FK 得到的双末端位姿)。
          冗余臂可能收敛到不同的零空间解(关节角不同但末端位姿相同),
          用末端位姿判断"功能是否一致"更稳定。
        - 辅助信息: /tiangong2pro_arm_forward_position_controller/commands
          的每关节均值差(只打印, 不作为通过条件)。

用法(先 source /opt/ros/jazzy/setup.bash 和 workspace 的 install/setup.bash):
    # 1) 录制金标准(改动前)
    python3 mpc_commands_regression.py record /tmp/tiangong2pro_golden.json
    # 2) 代码改动后重跑并对比(退出码 0=通过, 1=失败)
    python3 mpc_commands_regression.py compare /tmp/tiangong2pro_golden.json

注意:
    - 默认使用 ROS_DOMAIN_ID=77, 拒绝使用真机的 42 域(除非 --allow-real-domain)。
    - 观测(/joint_states)由本脚本以固定零位发布, 因此测试不依赖真机/仿真。
    - 只对比记录尾窗(默认最后 4s)的每关节均值; 时间抖动不影响判定。
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time

# 固定参考输入(与 interactive marker 默认位姿一致的常量, 决定测试的可重复性)
FIXED_REFERENCE = {
    "ctrl_name": "wbmpc_simulation_ctrl",
    "left_arm": {"position": [0.35, 0.30, 0.90], "orientation": [-0.5, 0.5, -0.5, 0.5]},
    "right_arm": {"position": [0.35, -0.30, 0.90], "orientation": [-0.5, 0.5, -0.5, 0.5]},
}

# 固定的"实机"观测: 14 个臂关节全部保持 0 位(与 task.info initialState.arm 一致)
ARM_JOINTS = [
    "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint", "wrist_roll_l_joint",
    "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint",
]

COMMANDS_TOPIC = "/tiangong2pro_arm_forward_position_controller/commands"
EE_CMD_TOPIC = "/ee/pose_cmd"
POLICY_TOPIC = "/mobile_manipulator_mpc_policy"
REAL_DOMAIN_ID = 42


def start_stack(domain_id, log_path):
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(domain_id)
    cmd = [
        "ros2", "launch", "tiangong2pro_controller_bringup", "tiangong2pro_arm.launch.py",
        "time_compensate:=true",
    ]
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, logf


def stop_stack(proc, logf):
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    logf.close()


def run_session(args):
    """启动栈, 喂固定参考, 录制 commands/ee_pose_cmd; 返回两个 [(t_rel, [values...]), ...]"""
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseArray
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String
    from ocs2_msgs.msg import MpcFlattenedController

    # 必须在 rclpy.init 之前设置, 保证本进程也在测试域
    os.environ["ROS_DOMAIN_ID"] = str(args.domain_id)

    proc, logf = start_stack(args.domain_id, args.launch_log)
    cmd_samples = []
    ee_samples = []
    try:
        rclpy.init()
        node = Node("mpc_commands_regression")
        js_pub = node.create_publisher(JointState, "/joint_states", 10)
        ref_pub = node.create_publisher(String, "/reference/pose", 10)

        def cmds_cb(msg):
            cmd_samples.append((time.monotonic(), list(msg.data)))

        node.create_subscription(Float64MultiArray, COMMANDS_TOPIC, cmds_cb, 50)

        def ee_cb(msg):
            vals = []
            for p in msg.poses:
                vals += [p.position.x, p.position.y, p.position.z,
                         p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
            ee_samples.append((time.monotonic(), vals))

        node.create_subscription(PoseArray, EE_CMD_TOPIC, ee_cb, 50)

        policy_seen = [0]

        def policy_cb(msg):
            policy_seen[0] += 1

        node.create_subscription(MpcFlattenedController, POLICY_TOPIC, policy_cb, 10)

        js = JointState()
        js.name = ARM_JOINTS
        js.position = [0.0] * len(ARM_JOINTS)
        ref_msg = String()
        ref_msg.data = json.dumps(FIXED_REFERENCE)

        def pump(pub_ref=False):
            js.header.stamp = node.get_clock().now().to_msg()
            js_pub.publish(js)
            if pub_ref:
                ref_pub.publish(ref_msg)
            rclpy.spin_once(node, timeout_sec=0.002)

        # 阶段 1: 等栈就绪(MPC 开始出 policy)
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline and policy_seen[0] == 0:
            pump()
            time.sleep(0.01)
        if policy_seen[0] == 0:
            raise RuntimeError(
                f"启动超时: {args.startup_timeout}s 内未见 {POLICY_TOPIC} 数据; "
                f"请检查 {args.launch_log}"
            )

        # 阶段 2: 固定参考 + 录制
        cmd_samples.clear()
        ee_samples.clear()
        t_start = time.monotonic()
        t_end = t_start + args.duration
        while time.monotonic() < t_end:
            pump(pub_ref=True)
            time.sleep(0.005)

        # 收尾: 再消化一点回调
        for _ in range(50):
            pump()
            time.sleep(0.002)

        node.destroy_node()
        rclpy.shutdown()

        if not cmd_samples:
            raise RuntimeError(
                f"未录制到任何 {COMMANDS_TOPIC} 数据; 请检查 {args.launch_log}"
            )
        if not ee_samples:
            raise RuntimeError(
                f"未录制到任何 {EE_CMD_TOPIC} 数据; 请检查 {args.launch_log}"
            )

        t0 = min(cmd_samples[0][0], ee_samples[0][0])
        cmd_rel = [(t - t0, vals) for (t, vals) in cmd_samples]
        ee_rel = [(t - t0, vals) for (t, vals) in ee_samples]
        return cmd_rel, ee_rel
    finally:
        stop_stack(proc, logf)


def tail_window_mean(samples, window):
    t_last = samples[-1][0]
    sel = [vals for (t, vals) in samples if t >= t_last - window]
    if not sel:
        raise RuntimeError("尾窗内没有样本")
    n = len(sel[0])
    means = [sum(v[i] for v in sel) / len(sel) for i in range(n)]
    return means, len(sel)


def cmd_record(args):
    cmd_samples, ee_samples = run_session(args)
    data = {
        "fixed_reference": FIXED_REFERENCE,
        "duration": args.duration,
        "samples": [[t, vals] for (t, vals) in cmd_samples],
        "ee_samples": [[t, vals] for (t, vals) in ee_samples],
    }
    with open(args.golden, "w") as f:
        json.dump(data, f)
    print(f"[record] 已保存 commands {len(cmd_samples)} 条 / ee_pose_cmd {len(ee_samples)} 条 -> {args.golden}")


def cmd_compare(args):
    with open(args.golden) as f:
        golden = json.load(f)
    g_samples = [(t, vals) for (t, vals) in golden["samples"]]
    g_ee = [(t, vals) for (t, vals) in golden["ee_samples"]]
    if golden["fixed_reference"] != FIXED_REFERENCE:
        raise RuntimeError("金标准文件与当前脚本的固定参考输入不一致, 拒绝比较")

    new_samples, new_ee = run_session(args)
    with open(args.save_new, "w") as f:
        json.dump({"fixed_reference": FIXED_REFERENCE, "duration": args.duration,
                   "samples": [[t, vals] for (t, vals) in new_samples],
                   "ee_samples": [[t, vals] for (t, vals) in new_ee]}, f)

    # ── 主判据: 末端位姿 ──────────────────────────────
    g_ee_mean, g_ee_n = tail_window_mean(g_ee, args.window)
    n_ee_mean, n_ee_n = tail_window_mean(new_ee, args.window)
    if len(g_ee_mean) != len(n_ee_mean):
        print(f"[compare] FAIL: ee_pose_cmd 维度不一致 golden={len(g_ee_mean)} new={len(n_ee_mean)}")
        return 1

    n_poses = len(g_ee_mean) // 7
    passed = True
    print(f"[compare] ee_pose_cmd: golden 尾窗 {g_ee_n} 样本 / new 尾窗 {n_ee_n} 样本")
    for p in range(n_poses):
        base = p * 7
        dp = max(abs(g_ee_mean[base + k] - n_ee_mean[base + k]) for k in range(3))
        gq = g_ee_mean[base + 3: base + 7]
        nq = n_ee_mean[base + 3: base + 7]
        dot = abs(sum(a * b for a, b in zip(gq, nq)))
        dq = 1.0 - min(dot, 1.0)
        ok = dp <= args.tol_pos and dq <= args.tol_orient
        passed = passed and ok
        print(f"[compare]   pose[{p}] 位置差 {dp:.6f} m (容差 {args.tol_pos}) | "
              f"姿态差 {dq:.6f} (容差 {args.tol_orient}) {'OK' if ok else '<-- 超差'}")

    # ── 辅助信息: 关节指令 ─────────────────────────────
    g_mean, g_n = tail_window_mean(g_samples, args.window)
    n_mean, n_n = tail_window_mean(new_samples, args.window)
    if len(g_mean) == len(n_mean):
        jdiffs = [abs(a - b) for (a, b) in zip(g_mean, n_mean)]
        worst = max(range(len(jdiffs)), key=lambda i: jdiffs[i])
        print(f"[compare] (参考) commands: golden {g_n} 样本 / new {n_n} 样本; "
              f"最大关节均值偏差 joint[{worst}] {jdiffs[worst]:.6f}")
    print(f"[compare] new 记录已保存 -> {args.save_new}")

    if passed:
        print("[compare] PASS: 末端位姿输出与金标准一致(容差内)")
        return 0
    print("[compare] FAIL: 末端位姿输出与金标准不一致")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "compare"])
    parser.add_argument("golden", help="金标准文件路径(record 时写出, compare 时读入)")
    parser.add_argument("--domain-id", type=int, default=77)
    parser.add_argument("--duration", type=float, default=15.0, help="固定参考的喂入时长(秒)")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--window", type=float, default=4.0, help="对比用的尾部稳态窗口(秒)")
    parser.add_argument("--tol-pos", type=float, default=0.005, help="末端位置均值容差(米)")
    parser.add_argument("--tol-orient", type=float, default=0.002, help="末端姿态容差(1-|q1.q2|)")
    parser.add_argument("--launch-log", default="/tmp/tiangong2pro_regression_launch.log")
    parser.add_argument("--save-new", default="/tmp/tiangong2pro_regression_new.json")
    parser.add_argument("--allow-real-domain", action="store_true",
                        help=f"允许在真机域({REAL_DOMAIN_ID})上运行(危险, 默认拒绝)")
    args = parser.parse_args()

    if args.domain_id == REAL_DOMAIN_ID and not args.allow_real_domain:
        print(f"拒绝在真机域 {REAL_DOMAIN_ID} 上运行(加 --allow-real-domain 强制)")
        return 2

    try:
        if args.mode == "record":
            cmd_record(args)
            return 0
        return cmd_compare(args)
    except Exception as e:  # noqa: BLE001 - 顶层测试脚本, 打印后以非零退出
        print(f"[{args.mode}] ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
