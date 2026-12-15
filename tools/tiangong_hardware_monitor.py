"""Monitor vendor feedback without loading any motor command interfaces."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from bodyctrl_msgs.msg import MotorStatusMsg, PowerBoardKeyStatus
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

NS = '/tiangong_hw'
ROOT = Path(__file__).resolve().parents[1]
ARM = '/arm/status'
KEY = '/power/board/key_status'


def joint_map():
    path = ROOT / 'src/tiangong2pro_urdf/ros2_control/tiangong2pro_real_control.xacro'
    joints = ET.parse(path).findall('.//{http://www.ros.org/wiki/xacro}tg2_joint')
    mapping = {int(j.attrib['id']): j.attrib['name'] for j in joints}
    if len(joints) != 14 or len(set(mapping.values())) != 14:
        raise ValueError(f'双臂电机映射无效: {path}')
    return dict(sorted(mapping.items()))


def arm_positions(message, mapping):
    positions = {}
    for motor in message.status:
        if motor.name not in mapping:
            continue
        if motor.name in positions or not math.isfinite(motor.pos) or motor.error:
            raise ValueError(f'电机 {motor.name} 重复、位置异常或报错 (error={motor.error})')
        positions[motor.name] = motor.pos
    if missing := mapping.keys() - positions.keys():
        raise ValueError(f'缺少电机 {sorted(missing)}')
    return [positions[i] for i in mapping]


def start_view(children):
    # Keep feedback, TF and robot description separate from the control graph.
    urdf = Path(get_package_share_directory('tiangong2pro_urdf')) / 'urdf/tiangong2.0_pro_urdf.urdf'
    config = ROOT / 'src/tiangong2pro_differential_ik/rviz/tiangong2pro_control.rviz'
    remap = ['--ros-args']
    for topic in ('joint_states', 'tf', 'tf_static', 'robot_description'):
        remap.extend(['-r', f'/{topic}:={NS}/{topic}'])
    rsp = Path(get_package_prefix('robot_state_publisher')) / 'lib/robot_state_publisher/robot_state_publisher'
    children.append(subprocess.Popen([str(rsp), str(urdf), *remap]))
    children.append(subprocess.Popen(['rviz2', '-d', str(config), *remap]))


def monitor(node, args, children):
    mapping = joint_map()
    pub = None if args.check else node.create_publisher(JointState, NS + '/joint_states', 10)
    last = {}
    positions = []
    alarm = '未知'
    problem = '未收到数据'

    def arm(msg):
        nonlocal positions, problem
        try:
            positions = arm_positions(msg, mapping)
        except ValueError as exc:
            problem = str(exc)
            last.pop(ARM, None)
            return
        last[ARM] = time.monotonic()
        if pub:
            state = JointState(name=list(mapping.values()), position=positions)
            state.header.stamp = node.get_clock().now().to_msg()
            pub.publish(state)

    def key(msg):
        nonlocal alarm
        last[KEY] = time.monotonic()
        alarm = '、'.join(label for label, flag in (
            ('急停', msg.is_estop.data), ('远程急停', msg.is_remote_estop.data),
            ('未上电', not msg.is_power_on.data)) if flag)

    node.create_subscription(MotorStatusMsg, ARM, arm, qos_profile_sensor_data)
    node.create_subscription(PowerBoardKeyStatus, KEY, key, qos_profile_sensor_data)
    if args.rviz:
        start_view(children)
    print('等待 /arm/status 和 /power/board/key_status；电机顺序', list(mapping))
    start = time.monotonic()
    report = start
    ready = False
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if any(child.poll() is not None for child in children):
            return next(child.returncode for child in children if child.returncode is not None)
        now = time.monotonic()
        # Vendor key status is only 1 Hz. Do not apply the arm timeout to it.
        missing = [topic for topic, age in ((ARM, 0.5), (KEY, 3.0))
                   if topic not in last or now - last[topic] > age]
        if missing:
            if ready or now - start >= args.timeout:
                detail = problem if ARM in missing and ARM not in last else '反馈超时'
                print(f'{missing}: {detail}。请检查 body_control、DDS 域和网络发现范围。', file=sys.stderr)
                return 1
            continue
        ready = True
        if args.check or now >= report:
            print(f'电源板: {alarm or "已上电，未报告急停"} | 关节角(rad):',
                  ' '.join(f'{v:+.3f}' for v in positions))
            report = now + 1
        if args.check:
            return 2 if alarm else 0
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--rviz', action='store_true')
    parser.add_argument('--timeout', type=float, default=10.0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout 需要正数')
    if args.rviz and not os.getenv('DISPLAY'):
        parser.error('--rviz 需要 DISPLAY')
    children = []
    rclpy.init()
    node = rclpy.create_node('tiangong_hardware_monitor')
    try:
        return monitor(node, args, children)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
