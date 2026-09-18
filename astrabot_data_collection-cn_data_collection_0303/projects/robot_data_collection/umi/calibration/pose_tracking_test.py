"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-06 14:37:27
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-06 15:32:19
FilePath: /rndcode/projects/robot_data_collection/umi/test/pose_tracking_test.py
Description:

"""

import numpy as np
from robot_common.data_structs import RotationRepr
from robot_common.utils.transform_util import Transform, geodesic_loss
from matplotlib import pyplot as plt

np.set_printoptions(suppress=True)

robot_poses = np.array(
    [
        [571.9, 162.5, 237.3, -157.9, -50.5, 48.7],
        [571.9, 162.5, 271.4, -157.9, -50.5, 48.7],
        [571.9, 162.5, 318.1, -157.9, -50.6, 48.7],
        [571.9, 162.5, 378.3, -157.9, -50.6, 48.7],
        [571.9, 162.5, 423.2, -157.9, -50.6, 48.7],
        [584.6, 108, 423.3, -157.9, -50.6, 43.3],
        [600.4, 33.9, 393.8, -159.4, -46.6, 36.5],
        [563, 165.4, 339.8, -157.2, -54, 49.3],
        [491.9, 165.4, 339.8, -157.3, -53.8, 19.2],
        [422.9, 165.4, 339.8, -157.3, -53.7, 19.2],
        [370.6, 123.5, 304.4, -163.5, -42.9, 5.6],
        [540.3, 123.5, 304.4, -163, -43.4, 5.5],
        [573, 123.5, 366.4, -162.6, -43.7, 5.4],
        [546.1, 121.5, 364.7, -164.4, -31.6, 7.2],
    ]
)


umi_poses = np.array(
    [
        [599.32, 163.91, 226.41, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.98, 161.15, 261.10, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.54, 158.50, 308.21, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.78, 156.04, 368.36, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.77, 152.97, 412.88, 0.44, 0.85, 0.28, 0.50, -0.50, 0.70],
        [611.42, 98.18, 409.96, 0.49, 0.80, 0.35, 0.46, -0.58, 0.68],
        [626.03, 22.72, 375.44, 0.59, 0.70, 0.40, 0.42, -0.69, 0.59],
        [590.62, 162.45, 331.48, 0.41, 0.86, 0.30, 0.48, -0.48, 0.73],
        [531.64, 158.47, 329.77, 0.60, 0.50, 0.62, 0.20, -0.85, 0.49],
        [464.02, 164.06, 329.13, 0.60, 0.50, 0.62, 0.20, -0.85, 0.49],
        [408.80, 114.45, 286.80, 0.78, 0.18, 0.61, 0.05, -0.97, 0.22],
        [575.90, 105.40, 288.77, 0.77, 0.19, 0.61, 0.04, -0.97, 0.25],
        [607.50, 99.69, 350.38, 0.77, 0.20, 0.61, 0.04, -0.97, 0.26],
        [579.75, 104.76, 342.51, 0.89, 0.18, 0.43, 0.08, -0.97, 0.24],
    ]
)

robot_poses = Transform.convert(
    tf=robot_poses,
    from_rep=RotationRepr.EULER,
    to_rep=RotationRepr.MATRIX,
    euler_in_rpy=True,
    seq="ZYX",
    degrees=True,
)

umi_poses = Transform.convert(
    tf=umi_poses,
    from_rep=RotationRepr.ROTATION_6D,
    to_rep=RotationRepr.MATRIX,
    euler_in_rpy=True,
    seq="ZYX",
    degrees=True,
)

# Compute relative transforms (delta from first frame)
# Correct way: delta_i = inv(T_0) @ T_i
robot_T0_inv = np.linalg.inv(robot_poses[0])
umi_T0_inv = np.linalg.inv(umi_poses[0])

robot_poses_delta = robot_T0_inv @ robot_poses
umi_poses_delta = umi_T0_inv @ umi_poses

print(f"robot_poses_delta.shape: {robot_poses_delta.shape}")
print(f"umi_poses_delta.shape: {umi_poses_delta.shape}")

# Extract translation (last column [:, :3, 3]) and rotation (top-left [:, :3, :3])
robot_trans_delta = robot_poses_delta[:, :3, 3]
umi_trans_delta = umi_poses_delta[:, :3, 3]

robot_rot_delta = robot_poses_delta[:, :3, :3]
umi_rot_delta = umi_poses_delta[:, :3, :3]

# Compute per-frame translation error (Euclidean distance)
trans_error_per_frame = np.linalg.norm(robot_trans_delta - umi_trans_delta, axis=1)
translation_error_mean = np.mean(trans_error_per_frame)
translation_error_max = np.max(trans_error_per_frame)

# Compute rotation error using geodesic loss
rotation_error = geodesic_loss(
    robot_rot_delta, umi_rot_delta, reduce=True, return_degrees=True
)
rotation_error_per_frame = geodesic_loss(
    robot_rot_delta, umi_rot_delta, reduce=False, return_degrees=True
)

# Compute frame-to-frame errors (between consecutive frames)
robot_trans_abs = robot_poses[:, :3, 3]
umi_trans_abs = umi_poses[:, :3, 3]
robot_rot_abs = robot_poses[:, :3, :3]
umi_rot_abs = umi_poses[:, :3, :3]

# Translation difference between consecutive frames
robot_trans_diff = np.diff(robot_trans_abs, axis=0)
umi_trans_diff = np.diff(umi_trans_abs, axis=0)
trans_error_frame_to_frame = np.linalg.norm(robot_trans_diff - umi_trans_diff, axis=1)

# Rotation difference between consecutive frames
robot_rot_diff = robot_rot_abs[1:] @ np.linalg.inv(robot_rot_abs[:-1])
umi_rot_diff = umi_rot_abs[1:] @ np.linalg.inv(umi_rot_abs[:-1])
rotation_error_frame_to_frame = geodesic_loss(
    robot_rot_diff, umi_rot_diff, reduce=False, return_degrees=True
)

print(f"\n=== Chunk Relative Error (from Start) ===")
print(f"Translation error (mean): {translation_error_mean:.4f} mm")
print(f"Translation error (max): {translation_error_max:.4f} mm")
print(f"Rotation error (mean): {rotation_error:.4f} degrees")
print(f"Rotation error (max): {np.max(rotation_error_per_frame.numpy()):.4f} degrees")

print(f"\n=== Near Frame Relative Error (between consecutive frames) ===")
print(f"Translation error (mean): {np.mean(trans_error_frame_to_frame):.4f} mm")
print(f"Translation error (max): {np.max(trans_error_frame_to_frame):.4f} mm")
print(
    f"Rotation error (mean): {np.mean(rotation_error_frame_to_frame.numpy()):.4f} degrees"
)
print(
    f"Rotation error (max): {np.max(rotation_error_frame_to_frame.numpy()):.4f} degrees"
)

# Print per-frame errors for detailed analysis
print(f"\n{'Frame':<8} {'Trans Error (mm)':<18} {'Rot Error (deg)':<18}")
print("-" * 50)
for i, (t_err, r_err) in enumerate(
    zip(trans_error_per_frame, rotation_error_per_frame.numpy())
):
    print(f"{i:<8} {t_err:<18.4f} {r_err:<18.4f}")

# Visualization
fig = plt.figure(figsize=(16, 12))

# Extract frames for plotting
robot_trans = robot_poses[:, :3, 3]
umi_trans = umi_poses[:, :3, 3]
frames = np.arange(len(robot_trans))
frames_diff = np.arange(1, len(robot_trans))  # Frame indices for frame-to-frame errors

# Row 1: 3D Trajectory Comparison (spanning full width)
ax1 = fig.add_subplot(3, 2, (1, 2), projection="3d")
ax1.plot(
    robot_trans[:, 0],
    robot_trans[:, 1],
    robot_trans[:, 2],
    "b-o",
    label="Robot",
    linewidth=2,
    markersize=5,
)
ax1.plot(
    umi_trans[:, 0],
    umi_trans[:, 1],
    umi_trans[:, 2],
    "r--s",
    label="UMI",
    linewidth=2,
    markersize=5,
)
ax1.scatter(
    robot_trans[0, 0],
    robot_trans[0, 1],
    robot_trans[0, 2],
    c="green",
    s=150,
    marker="*",
    label="Start",
    zorder=10,
)
ax1.set_xlabel("X (mm)", fontsize=11)
ax1.set_ylabel("Y (mm)", fontsize=11)
ax1.set_zlabel("Z (mm)", fontsize=11)
ax1.set_title("3D Trajectory Comparison", fontsize=13, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(True)

# Row 2: Translation and Rotation Errors (Cumulative from Start)
# 2.1 Translation Error over Time
ax2 = fig.add_subplot(3, 2, 3)
ax2.plot(frames, trans_error_per_frame, "b-o", linewidth=2, markersize=4)
ax2.axhline(
    y=translation_error_mean,
    color="r",
    linestyle="--",
    label=f"Mean: {translation_error_mean:.2f} mm",
)
ax2.set_xlabel("Frame", fontsize=11)
ax2.set_ylabel("Translation Error (mm)", fontsize=11)
ax2.set_title("Chunk Relative Translation Error", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(True)

# 2.2 Rotation Error over Time
ax3 = fig.add_subplot(3, 2, 4)
ax3.plot(frames, rotation_error_per_frame.numpy(), "r-o", linewidth=2, markersize=4)
ax3.axhline(
    y=rotation_error, color="b", linestyle="--", label=f"Mean: {rotation_error:.2f}°"
)
ax3.set_xlabel("Frame", fontsize=11)
ax3.set_ylabel("Rotation Error (degrees)", fontsize=11)
ax3.set_title("Chunk Relative Rotation Error", fontsize=12, fontweight="bold")
ax3.legend(fontsize=10)
ax3.grid(True)

# Row 3: Frame-to-Frame Errors (Between Consecutive Frames)
# 3.1 Translation Error between Consecutive Frames
ax4 = fig.add_subplot(3, 2, 5)
ax4.plot(frames_diff, trans_error_frame_to_frame, "b-o", linewidth=2, markersize=4)
ax4.axhline(
    y=np.mean(trans_error_frame_to_frame),
    color="r",
    linestyle="--",
    label=f"Mean: {np.mean(trans_error_frame_to_frame):.2f} mm",
)
ax4.set_xlabel("Frame", fontsize=11)
ax4.set_ylabel("Translation Error (mm)", fontsize=11)
ax4.set_title("Near Frame Relative Translation Error", fontsize=12, fontweight="bold")
ax4.legend(fontsize=10)
ax4.grid(True)

# 3.2 Rotation Error between Consecutive Frames
ax5 = fig.add_subplot(3, 2, 6)
ax5.plot(
    frames_diff, rotation_error_frame_to_frame.numpy(), "r-o", linewidth=2, markersize=4
)
ax5.axhline(
    y=np.mean(rotation_error_frame_to_frame.numpy()),
    color="b",
    linestyle="--",
    label=f"Mean: {np.mean(rotation_error_frame_to_frame.numpy()):.2f}°",
)
ax5.set_xlabel("Frame", fontsize=11)
ax5.set_ylabel("Rotation Error (degrees)", fontsize=11)
ax5.set_title("Near Frame Relative Rotation Error", fontsize=12, fontweight="bold")
ax5.legend(fontsize=10)
ax5.grid(True)

plt.tight_layout()
plt.savefig(
    "/home/house3/junhao/rndcode/projects/robot_data_collection/umi/test/pose_tracking_comparison.png",
    dpi=150,
    bbox_inches="tight",
)
print(f"\nPlot saved to: pose_tracking_comparison.png")
plt.show()
