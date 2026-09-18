"""
Author: yu-jinh yjh849625800@gmail.com
Date: 2025-04-24 22:37:23
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 12:13:51
FilePath: /code_new/projects/common/dora_nodes/sensors/zed_head_node.py
Description:

"""

from dora import Node
import pyarrow as pa
from robot_common.dora_nodes.sensors.dynamixel.active_cam import DynamixelAgent
from robot_common.constants import LIB_DIR
from robot_common.utils.transform_util import Rotation
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os
import time


class ZedHeadNode:
    def __init__(self, motor_port, agent, plot=False):
        self.node = Node()
        self.agent = agent
        self.camera_pose = []
        self.signal_pose = []
        self.camera_timestamps = []
        self.signal_timestamps = []
        self.motor_port = motor_port
        self.plot = plot

    def run(self):
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "action":
                    metadata = event["metadata"]
                    is_action_valid = metadata["is_valid"]
                    target_pose = [0, 0]
                    if is_action_valid:
                        action = event["value"].to_numpy()
                        tf_rotation = Rotation.from_quat(action[3:7]).as_euler(
                            "ZYX", degrees=False
                        )
                        target_pose = -tf_rotation[:2]
                        self.agent._robot.command_joint_state(target_pose)
                    else:
                        self.agent._robot.command_joint_state(target_pose)
                    if self.plot:
                        self.signal_pose.append(target_pose)
                        self.signal_timestamps.append(time.time())

                    self.agent._robot._driver._read_joint_angles()
                    states = self.agent._robot._driver.get_joints()
                    if self.plot:
                        self.camera_pose.append(states - [3.14312663, 3.14312663])
                        self.camera_timestamps.append(time.time())

                if event["id"] == "state_tick":
                    self.agent._robot._driver._read_joint_angles()
                    states = self.agent._robot._driver.get_joints()
                    self.node.send_output("head_pos", pa.array(states))
                elif event["id"] == "stop":
                    if self.plot:
                        self.plot_statistics(
                            self.camera_pose,
                            self.signal_pose,
                            self.camera_timestamps,
                            self.signal_timestamps,
                        )
                    break

    @classmethod
    def get_yaml(cls):
        return {
            "id": "zed_head",
            "custom": {
                "source": f"{LIB_DIR}/dora_node/sensors/zed_head_node.py",
                "inputs": {
                    "action": "teleop/Action_Head",
                    "state_tick": "dora/timer/millis/5",
                    "stop": "keyboard/esc",
                },
                "outputs": ["head_pos"],
                "envs": {
                    "MOTOR_PORT": "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTA2U0WN-if00-port0"
                },
            },
        }

    def plot_statistics(
        self, camera_pose, signal_pose, camera_timestamps, signal_timestamps
    ):
        # Convert to numpy arrays
        camera_pose = np.array(camera_pose)
        signal_pose = np.array(signal_pose)
        camera_timestamps = np.array(camera_timestamps)
        signal_timestamps = np.array(signal_timestamps)

        # Calculate velocities
        camera_velocities = np.zeros_like(camera_pose)
        signal_velocities = np.zeros_like(signal_pose)

        # Calculate camera velocities
        for i in range(1, len(camera_pose)):
            dt = camera_timestamps[i] - camera_timestamps[i - 1]
            if dt > 0:
                camera_velocities[i] = (camera_pose[i] - camera_pose[i - 1]) / dt

        # Calculate signal velocities
        for i in range(1, len(signal_pose)):
            dt = signal_timestamps[i] - signal_timestamps[i - 1]
            if dt > 0:
                signal_velocities[i] = (signal_pose[i] - signal_pose[i - 1]) / dt

        # Create output directory if it doesn't exist
        output_dir = "plot_outputs"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Generate timestamp for filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Calculate statistics
        error = camera_pose - signal_pose
        error_magnitude = np.sqrt(np.sum(error**2, axis=1))

        # Calculate delay using timestamps
        delays = []
        threshold = 0.1  # 误差阈值，当误差小于此值时认为到达目标位置

        for i in range(len(signal_pose)):
            target = signal_pose[i]
            target_time = signal_timestamps[i]
            # 从当前位置开始向后搜索，找到第一个误差小于阈值的位置
            for j in range(i, len(camera_pose)):
                if np.linalg.norm(camera_pose[j] - target) < threshold:
                    delay = camera_timestamps[j] - target_time
                    delays.append(delay)
                    break

        if delays:
            avg_delay = np.mean(delays)
            max_delay = np.max(delays)
            min_delay = np.min(delays)
        else:
            avg_delay = max_delay = min_delay = float("inf")

        stats = {
            "Mean Error": np.mean(error, axis=0),
            "Std Error": np.std(error, axis=0),
            "Max Error": np.max(np.abs(error), axis=0),
            "Mean Error Magnitude": np.mean(error_magnitude),
            "Max Error Magnitude": np.max(error_magnitude),
            "Camera Range": {
                "X": [np.min(camera_pose[:, 0]), np.max(camera_pose[:, 0])],
                "Y": [np.min(camera_pose[:, 1]), np.max(camera_pose[:, 1])],
            },
            "Signal Range": {
                "X": [np.min(signal_pose[:, 0]), np.max(signal_pose[:, 0])],
                "Y": [np.min(signal_pose[:, 1]), np.max(signal_pose[:, 1])],
            },
            "Delay": {"Average": avg_delay, "Max": max_delay, "Min": min_delay},
            "Velocity": {
                "Camera Max": np.max(np.abs(camera_velocities), axis=0),
                "Signal Max": np.max(np.abs(signal_velocities), axis=0),
                "Camera Mean": np.mean(np.abs(camera_velocities), axis=0),
                "Signal Mean": np.mean(np.abs(signal_velocities), axis=0),
            },
        }

        # Print statistics
        print("\nTrajectory Statistics:")
        print("---------------------")
        print(f"Mean Error (X, Y): {stats['Mean Error']}")
        print(f"Std Error (X, Y): {stats['Std Error']}")
        print(f"Max Error (X, Y): {stats['Max Error']}")
        print(f"Mean Error Magnitude: {stats['Mean Error Magnitude']:.4f}")
        print(f"Max Error Magnitude: {stats['Max Error Magnitude']:.4f}")
        print("\nMotion Ranges:")
        print(
            f"Camera X: [{stats['Camera Range']['X'][0]:.4f}, {stats['Camera Range']['X'][1]:.4f}]"
        )
        print(
            f"Camera Y: [{stats['Camera Range']['Y'][0]:.4f}, {stats['Camera Range']['Y'][1]:.4f}]"
        )
        print(
            f"Signal X: [{stats['Signal Range']['X'][0]:.4f}, {stats['Signal Range']['X'][1]:.4f}]"
        )
        print(
            f"Signal Y: [{stats['Signal Range']['Y'][0]:.4f}, {stats['Signal Range']['Y'][1]:.4f}]"
        )
        print("\nDelay Analysis:")
        print(f"Average Delay: {stats['Delay']['Average'] * 1000:.2f} ms")
        print(f"Max Delay: {stats['Delay']['Max'] * 1000:.2f} ms")
        print(f"Min Delay: {stats['Delay']['Min'] * 1000:.2f} ms")
        print("\nVelocity Analysis:")
        print(f"Camera Max Velocity (X, Y): {stats['Velocity']['Camera Max']}")
        print(f"Signal Max Velocity (X, Y): {stats['Velocity']['Signal Max']}")
        print(f"Camera Mean Velocity (X, Y): {stats['Velocity']['Camera Mean']}")
        print(f"Signal Mean Velocity (X, Y): {stats['Velocity']['Signal Mean']}")

        # Plot the trajectories
        plt.figure(figsize=(10, 6))
        plt.plot(
            camera_timestamps, camera_pose[:, 0], label="Camera Pose X", color="blue"
        )
        plt.plot(
            camera_timestamps, camera_pose[:, 1], label="Camera Pose Y", color="red"
        )
        plt.plot(
            signal_timestamps,
            signal_pose[:, 0],
            label="Signal Pose X",
            color="green",
            linestyle="--",
        )
        plt.plot(
            signal_timestamps,
            signal_pose[:, 1],
            label="Signal Pose Y",
            color="purple",
            linestyle="--",
        )

        plt.title("Camera and Signal Pose Trajectories")
        plt.xlabel("Time (s)")
        plt.ylabel("Position (radians)")
        plt.legend()
        plt.grid(True)

        # Save trajectory plot
        trajectory_filename = os.path.join(output_dir, f"trajectory_{timestamp}.jpg")
        plt.savefig(trajectory_filename, dpi=300, bbox_inches="tight")
        plt.close()

        # Plot error magnitude
        plt.figure(figsize=(10, 4))
        plt.plot(
            camera_timestamps, error_magnitude, label="Error Magnitude", color="orange"
        )
        plt.title("Error Magnitude Over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Error Magnitude (radians)")
        plt.legend()
        plt.grid(True)

        # Save error plot
        error_filename = os.path.join(output_dir, f"error_{timestamp}.jpg")
        plt.savefig(error_filename, dpi=300, bbox_inches="tight")
        plt.close()

        # Plot velocities
        plt.figure(figsize=(10, 6))
        plt.plot(
            camera_timestamps,
            camera_velocities[:, 0],
            label="Camera Velocity X",
            color="blue",
        )
        plt.plot(
            camera_timestamps,
            camera_velocities[:, 1],
            label="Camera Velocity Y",
            color="red",
        )
        plt.plot(
            signal_timestamps,
            signal_velocities[:, 0],
            label="Signal Velocity X",
            color="green",
            linestyle="--",
        )
        plt.plot(
            signal_timestamps,
            signal_velocities[:, 1],
            label="Signal Velocity Y",
            color="purple",
            linestyle="--",
        )

        plt.title("Camera and Signal Velocities")
        plt.xlabel("Time (s)")
        plt.ylabel("Velocity (radians/s)")
        plt.legend()
        plt.grid(True)

        # Save velocity plot
        velocity_filename = os.path.join(output_dir, f"velocity_{timestamp}.jpg")
        plt.savefig(velocity_filename, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"\nPlots saved as:")
        print(f"Trajectory plot: {trajectory_filename}")
        print(f"Error plot: {error_filename}")
        print(f"Velocity plot: {velocity_filename}")


if __name__ == "__main__":
    motor_port = os.environ.get(
        "MOTOR_PORT",
        "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTA2U0WN-if00-port0",
    )
    agent = DynamixelAgent(port=motor_port)
    agent._robot.set_torque_mode(True)
    agent._robot.command_joint_state([0.0, 0.0])
    agent._robot.set_moving_speed(1.0)
    node = ZedHeadNode(motor_port, agent, plot=False)
    node.run()


# node = Node()

# camera_pose = []
# signal_pose = []
# camera_timestamps = []
# signal_timestamps = []


# def plot_statistics(camera_pose, signal_pose, camera_timestamps, signal_timestamps):
#     # Convert to numpy arrays
#     camera_pose = np.array(camera_pose)
#     signal_pose = np.array(signal_pose)
#     camera_timestamps = np.array(camera_timestamps)
#     signal_timestamps = np.array(signal_timestamps)

#     # Calculate velocities
#     camera_velocities = np.zeros_like(camera_pose)
#     signal_velocities = np.zeros_like(signal_pose)

#     # Calculate camera velocities
#     for i in range(1, len(camera_pose)):
#         dt = camera_timestamps[i] - camera_timestamps[i-1]
#         if dt > 0:
#             camera_velocities[i] = (camera_pose[i] - camera_pose[i-1]) / dt

#     # Calculate signal velocities
#     for i in range(1, len(signal_pose)):
#         dt = signal_timestamps[i] - signal_timestamps[i-1]
#         if dt > 0:
#             signal_velocities[i] = (signal_pose[i] - signal_pose[i-1]) / dt

#     # Create output directory if it doesn't exist
#     output_dir = "plot_outputs"
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)

#     # Generate timestamp for filenames
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

#     # Calculate statistics
#     error = camera_pose - signal_pose
#     error_magnitude = np.sqrt(np.sum(error**2, axis=1))

#     # Calculate delay using timestamps
#     delays = []
#     threshold = 0.1  # 误差阈值，当误差小于此值时认为到达目标位置

#     for i in range(len(signal_pose)):
#         target = signal_pose[i]
#         target_time = signal_timestamps[i]
#         # 从当前位置开始向后搜索，找到第一个误差小于阈值的位置
#         for j in range(i, len(camera_pose)):
#             if np.linalg.norm(camera_pose[j] - target) < threshold:
#                 delay = camera_timestamps[j] - target_time
#                 delays.append(delay)
#                 break

#     if delays:
#         avg_delay = np.mean(delays)
#         max_delay = np.max(delays)
#         min_delay = np.min(delays)
#     else:
#         avg_delay = max_delay = min_delay = float('inf')

#     stats = {
#         'Mean Error': np.mean(error, axis=0),
#         'Std Error': np.std(error, axis=0),
#         'Max Error': np.max(np.abs(error), axis=0),
#         'Mean Error Magnitude': np.mean(error_magnitude),
#         'Max Error Magnitude': np.max(error_magnitude),
#         'Camera Range': {
#             'X': [np.min(camera_pose[:, 0]), np.max(camera_pose[:, 0])],
#             'Y': [np.min(camera_pose[:, 1]), np.max(camera_pose[:, 1])]
#         },
#         'Signal Range': {
#             'X': [np.min(signal_pose[:, 0]), np.max(signal_pose[:, 0])],
#             'Y': [np.min(signal_pose[:, 1]), np.max(signal_pose[:, 1])]
#         },
#         'Delay': {
#             'Average': avg_delay,
#             'Max': max_delay,
#             'Min': min_delay
#         },
#         'Velocity': {
#             'Camera Max': np.max(np.abs(camera_velocities), axis=0),
#             'Signal Max': np.max(np.abs(signal_velocities), axis=0),
#             'Camera Mean': np.mean(np.abs(camera_velocities), axis=0),
#             'Signal Mean': np.mean(np.abs(signal_velocities), axis=0)
#         }
#     }

#     # Print statistics
#     print("\nTrajectory Statistics:")
#     print("---------------------")
#     print(f"Mean Error (X, Y): {stats['Mean Error']}")
#     print(f"Std Error (X, Y): {stats['Std Error']}")
#     print(f"Max Error (X, Y): {stats['Max Error']}")
#     print(f"Mean Error Magnitude: {stats['Mean Error Magnitude']:.4f}")
#     print(f"Max Error Magnitude: {stats['Max Error Magnitude']:.4f}")
#     print("\nMotion Ranges:")
#     print(f"Camera X: [{stats['Camera Range']['X'][0]:.4f}, {stats['Camera Range']['X'][1]:.4f}]")
#     print(f"Camera Y: [{stats['Camera Range']['Y'][0]:.4f}, {stats['Camera Range']['Y'][1]:.4f}]")
#     print(f"Signal X: [{stats['Signal Range']['X'][0]:.4f}, {stats['Signal Range']['X'][1]:.4f}]")
#     print(f"Signal Y: [{stats['Signal Range']['Y'][0]:.4f}, {stats['Signal Range']['Y'][1]:.4f}]")
#     print("\nDelay Analysis:")
#     print(f"Average Delay: {stats['Delay']['Average']*1000:.2f} ms")
#     print(f"Max Delay: {stats['Delay']['Max']*1000:.2f} ms")
#     print(f"Min Delay: {stats['Delay']['Min']*1000:.2f} ms")
#     print("\nVelocity Analysis:")
#     print(f"Camera Max Velocity (X, Y): {stats['Velocity']['Camera Max']}")
#     print(f"Signal Max Velocity (X, Y): {stats['Velocity']['Signal Max']}")
#     print(f"Camera Mean Velocity (X, Y): {stats['Velocity']['Camera Mean']}")
#     print(f"Signal Mean Velocity (X, Y): {stats['Velocity']['Signal Mean']}")

#     # Plot the trajectories
#     plt.figure(figsize=(10, 6))
#     plt.plot(camera_timestamps, camera_pose[:, 0], label='Camera Pose X', color='blue')
#     plt.plot(camera_timestamps, camera_pose[:, 1], label='Camera Pose Y', color='red')
#     plt.plot(signal_timestamps, signal_pose[:, 0], label='Signal Pose X', color='green', linestyle='--')
#     plt.plot(signal_timestamps, signal_pose[:, 1], label='Signal Pose Y', color='purple', linestyle='--')

#     plt.title('Camera and Signal Pose Trajectories')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Position (radians)')
#     plt.legend()
#     plt.grid(True)

#     # Save trajectory plot
#     trajectory_filename = os.path.join(output_dir, f'trajectory_{timestamp}.jpg')
#     plt.savefig(trajectory_filename, dpi=300, bbox_inches='tight')
#     plt.close()

#     # Plot error magnitude
#     plt.figure(figsize=(10, 4))
#     plt.plot(camera_timestamps, error_magnitude, label='Error Magnitude', color='orange')
#     plt.title('Error Magnitude Over Time')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Error Magnitude (radians)')
#     plt.legend()
#     plt.grid(True)

#     # Save error plot
#     error_filename = os.path.join(output_dir, f'error_{timestamp}.jpg')
#     plt.savefig(error_filename, dpi=300, bbox_inches='tight')
#     plt.close()

#     # Plot velocities
#     plt.figure(figsize=(10, 6))
#     plt.plot(camera_timestamps, camera_velocities[:, 0], label='Camera Velocity X', color='blue')
#     plt.plot(camera_timestamps, camera_velocities[:, 1], label='Camera Velocity Y', color='red')
#     plt.plot(signal_timestamps, signal_velocities[:, 0], label='Signal Velocity X', color='green', linestyle='--')
#     plt.plot(signal_timestamps, signal_velocities[:, 1], label='Signal Velocity Y', color='purple', linestyle='--')

#     plt.title('Camera and Signal Velocities')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Velocity (radians/s)')
#     plt.legend()
#     plt.grid(True)

#     # Save velocity plot
#     velocity_filename = os.path.join(output_dir, f'velocity_{timestamp}.jpg')
#     plt.savefig(velocity_filename, dpi=300, bbox_inches='tight')
#     plt.close()

#     print(f"\nPlots saved as:")
#     print(f"Trajectory plot: {trajectory_filename}")
#     print(f"Error plot: {error_filename}")
#     print(f"Velocity plot: {velocity_filename}")

# for event in node:
#     if event["type"] == "INPUT":
#         if event["id"] == "action":
#             metadata = event["metadata"]
#             is_action_valid = metadata["is_valid"]
#             target_pose = [0, 0]
#             if is_action_valid:
#                 action = event["value"].to_numpy()
#                 tf_rotation = Rotation.from_quat(action[3:7]).as_euler("ZYX", degrees=False)
#                 target_pose = tf_rotation[:2]
#                 agent._robot.command_joint_state(target_pose)
#             else:
#                 agent._robot.command_joint_state(target_pose)
#             # signal_pose.append(target_pose)
#             # signal_timestamps.append(time.time())

#             agent._robot._driver._read_joint_angles()
#             states = agent._robot._driver.get_joints()
#             # camera_pose.append(states - [3.14312663, 3.14312663])
#             # camera_timestamps.append(time.time())

#         if event["id"] == "state_tick":
#             agent._robot._driver._read_joint_angles()
#             states = agent._robot._driver.get_joints()
#             node.send_output("head_pos", pa.array(states))
#         elif event["id"] == "stop":
#             # plot_statistics(camera_pose, signal_pose, camera_timestamps, signal_timestamps)
#             break
