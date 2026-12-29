"""Closed-loop ROS transport test. All command and feedback topics are test-only."""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String


def rotation(axis, angle):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[i, i] = r[j, j] = math.cos(angle)
    r[j, i] = math.sin(angle)
    r[i, j] = -r[j, i]
    return r


def fk(q, side):
    # Real URDF geometry including wrist offset. Frame is waist_yaw_link.
    mount = rotation(0, side * 0.087266)
    shoulder = np.array([0, side * 0.1444, 0.37712]) + mount @ [0, side * 0.068, 0]
    r3 = mount @ rotation(1, q[0]) @ rotation(0, q[1]) @ rotation(2, q[2])
    r4 = r3 @ rotation(1, q[3])
    wrist = shoulder + r3 @ [0.02, 0, -0.3] + r4 @ [-0.02, 0, -0.243]
    r6 = r4 @ rotation(2, q[4]) @ rotation(1, q[5])
    r7 = r6 @ rotation(0, q[6])
    return wrist - 0.02 * r6[:, 2] - 0.0848 * r7[:, 2], r7


def target(pose):
    p, r = pose
    w = math.sqrt(1 + np.trace(r)) / 2
    xyz = (r - r.T) / (4 * w)
    return dict(position=p.tolist(), orientation=[xyz[2, 1], xyz[0, 2], xyz[1, 0], w])


def exercise(node, process, prefix, solver):
    names = [f'{joint}_{side}_joint' for side in ('l', 'r') for joint in
             ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch',
              'elbow_yaw', 'wrist_pitch', 'wrist_roll')]
    state = node.create_publisher(JointState, prefix + '/feedback', 10)
    reference = node.create_publisher(String, prefix + '/reference', 10)
    commands = []
    node.create_subscription(Float64MultiArray, prefix + '/command',
                             lambda msg: commands.append(list(msg.data)), 100)
    initial = [0., 0., 0., -math.pi/3, 0., 0., 0.] * 2
    goals = [fk([-0.18, s * 0.15, 0., -1.25, 0., 0.1, s * 0.4], s)
             for s in (1, -1)]
    msg = String(data=json.dumps(dict(left_arm=target(goals[0]), right_arm=target(goals[1]))))

    def run(seconds, ref=None, feedback=True, yaw=None, feedback_position=None):
        start = time.monotonic()
        next_send = start
        while time.monotonic() - start < seconds:
            assert process.poll() is None, "controller exited"
            if time.monotonic() >= next_send:
                q = (np.array(feedback_position, dtype=float)
                     if feedback_position is not None
                     else (commands[-1] if commands else initial))
                if feedback:
                    feedback_msg = JointState(name=names.copy(), position=q.copy())
                    if yaw is not None:
                        feedback_msg.name.append('body_yaw_joint')
                        feedback_msg.position.append(yaw)
                    state.publish(feedback_msg)
                if ref:
                    reference.publish(ref)
                next_send += 0.005
            rclpy.spin_once(node, timeout_sec=0.001)

    def assert_gate_stops():
        run(0.3)
        count = len(commands)
        run(0.2)
        assert len(commands) == count, 'publishing must stop without /reference/cmd'

    hold = String(data=json.dumps(dict(left_arm=target(fk(initial, 1)),
                                       right_arm=target(fk(initial, -1)))))
    run(0.3)
    assert not commands, 'must not publish before /reference/cmd'
    run(1, hold)
    assert commands and np.allclose(commands[-1], initial, atol=1e-5), 'initial hold'
    p_hold, r_hold = fk(initial, 1)
    small = String(data=json.dumps(dict(left_arm=target((
        p_hold + np.array([0.0002, 0.0, 0.0]), r_hold)))))
    count = len(commands)
    run(0.15, small)
    assert len(commands) > count and np.allclose(commands[-1], initial, atol=1e-9), 'target deadband'
    run(0.15, hold)
    if solver == 'lqr':
        for yaw in (0.35, -0.45):
            count = len(commands)
            run(0.2, hold, yaw=yaw)
            assert len(commands) > count and np.allclose(commands[count:], initial, atol=1e-5)
        run(0.3, msg, yaw=0.35)
        for i, side in enumerate((1, -1)):
            pos, _ = fk(commands[-1][i*7:i*7+7], side)
            start, _ = fk(initial, side)
            assert np.linalg.norm(pos - goals[i][0]) < np.linalg.norm(start - goals[i][0])
        frozen = np.array(commands[-1], dtype=float)
        count = len(commands)
        run(0.5, msg, yaw=0.35, feedback_position=frozen)
        assert len(commands) > count
        assert np.max(np.abs(commands[-1] - frozen)) > 0.05, 'command must accumulate while feedback lags'
        assert_gate_stops()
        return
    frozen = np.array(commands[-1], dtype=float)
    count = len(commands)
    run(0.5, msg, feedback_position=frozen)
    assert len(commands) > count
    assert np.max(np.abs(commands[-1] - frozen)) > 0.05, 'analytical command must accumulate while feedback lags'
    before = len(commands)
    run(2, msg)
    hz = (len(commands) - before) / 2
    print('Command rate', hz, 'Hz')
    assert 170 < hz < 230
    for i, s in enumerate((1, -1)):
        p, r = fk(commands[-1][i*7:i*7+7], s)
        pos_error = np.linalg.norm(p - goals[i][0])
        rot_error = np.linalg.norm(r - goals[i][1])
        print('Arm', s, 'position error m', pos_error, 'rotation matrix error', rot_error)
        assert pos_error < 0.001 and rot_error < 0.002
    # The same target relative to the torso must not cause compensating motion.
    settled = commands[-1]
    for yaw in (0.35, -0.45):
        count = len(commands)
        run(0.2, msg, yaw=yaw)
        assert len(commands) > count and np.allclose(commands[count:], settled, atol=1e-4)
    back = String(data=json.dumps(dict(left_arm=target(fk(initial, 1)))))
    right = commands[-1][7:]
    run(0.06, back)
    run(0.4)
    assert commands[-1][7:] == right, 'right arm holds while only left target is fresh'
    run(0.25, msg, feedback=False)
    assert commands[-1] == commands[-15], 'state timeout'
    assert np.isfinite(commands).all()
    assert_gate_stops()


if __name__ == '__main__':
    rclpy.init()
    node = rclpy.create_node('analytical_tracking_test')
    prefix = '/test_ik_' + str(os.getpid())
    urdf = get_package_share_directory('tiangong2pro_urdf') + '/urdf/tiangong2.0_pro_urdf.urdf'
    solver = sys.argv[2] if len(sys.argv) > 2 else 'analytical'
    args = [sys.argv[1], '--ros-args', '-p', 'solver:=' + solver, '-p', 'publish_enabled:=true',
            '-p', 'urdfFile:=' + urdf, '-r', '/joint_states:=' + prefix + '/feedback',
            '-r', '/reference/cmd:=' + prefix + '/reference', '-p', 'command_topic:=' + prefix + '/command']
    with subprocess.Popen(args) as process:
        try:
            exercise(node, process, prefix, solver)
        finally:
            process.terminate()
            node.destroy_node()
            rclpy.shutdown()
