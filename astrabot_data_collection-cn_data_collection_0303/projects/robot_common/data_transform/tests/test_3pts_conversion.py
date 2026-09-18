"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 17:25:33
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 13:19:01
FilePath: /code/policy_learning_pipline/robot_learning/common/tests/test_3pts_conversion.py
Description:

"""

# from dora import Node
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

# import pyarrow as pa
from robot_common.utils.transform_util import Transform
from robot_learning.common.action_util import PoseGripperAction


def plot_specific_transform(ax, R, translation):
    """
    Plot a specific rotation and translation.

    Args:
        R: scipy Rotation object
        translation: [x, y, z] translation vector
    """

    limit = max(np.max(np.abs(translation)) + 1, 2)
    ax.set_xlim([-limit, limit])
    ax.set_ylim([-limit, limit])
    ax.set_zlim([-limit, limit])

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Plot transformed frame
    plot_coordinate_frame(ax, R, translation)

    # Plot reference frame at origin
    plot_coordinate_frame(ax, Rotation.identity(), [0, 0, 0])

    ax.legend()
    plt.show()


def plot_coordinate_frame(ax, R, translation=[0, 0, 0]):
    """
    Plot a coordinate frame defined by rotation matrix R and translation vector.

    Args:
        ax: Matplotlib 3D axis
        R: scipy Rotation object
        translation: [x, y, z] translation vector
    """
    colors = ["r", "g", "b"]  # x, y, z axes colors

    # Plot translation point
    ax.scatter(translation[0], translation[1], translation[2], color="k", marker="o")

    # Plot coordinate axes
    for i, color in enumerate(colors):
        axis = np.zeros(3)
        axis[i] = 1
        rotated_axis = R.apply(axis)
        ax.quiver(
            translation[0],
            translation[1],
            translation[2],
            rotated_axis[0],
            rotated_axis[1],
            rotated_axis[2],
            color=color,
            length=0.5,
            label=f"{'XYZ'[i]}-axis",
        )


def main():
    # node = Node()
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Set axis limits

    # Create rotation about Z axis and circular translation
    limit = 2.0
    ax.set_xlim([-limit, limit])
    ax.set_ylim([-limit, limit])
    ax.set_zlim([-limit, limit])

    # Set labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    tf = np.array([0.5, 0.5, 0, 0, 0, 0, 1])
    # R = Rotation.from_quat(tf[3:7])
    # translation = tf[:3]

    tf_origin = Transform(
        rotation=Rotation.from_euler("ZYX", [-80, -60, -10], degrees=True),
        translation=np.array([0, 0, 0.5]),
    )

    teleop_tf = Transform(Rotation.from_quat(tf[3:7]), translation=tf[:3])

    fix_tf = Transform(
        rotation=Rotation.from_euler("ZYX", [-90, -90, -90], degrees=True),
        translation=np.array([0, 0, 0]),
    )
    tf_in_ee = tf_origin * fix_tf.inverse() * teleop_tf * fix_tf
    plot_coordinate_frame(ax, tf_in_ee.rotation, tf_in_ee.translation)
    plot_coordinate_frame(ax, Rotation.identity(), [0, 0, 0])
    ax.legend()
    plt.draw()

    pose_9d = tf_in_ee.to_rep(to_rep="rotation_6d")
    action_9d = np.concatenate([pose_9d, [0.75]], axis=-1)
    print(action_9d)
    action_cls = PoseGripperAction.from_rep(
        action_9d,
        "rotation_6d",
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    action_3pts = action_cls.to_rep(to_rep="3_pts")
    pt_1 = action_3pts[..., :3]
    pt_2 = action_3pts[..., 3:6]
    pt_3 = action_3pts[..., 6:9]
    print(pt_1)
    print(pt_2)
    print(pt_3)
    # plot the 3 points
    ax.scatter(pt_1[0], pt_1[1], pt_1[2], color="r", marker="o")
    ax.scatter(pt_2[0], pt_2[1], pt_2[2], color="g", marker="o")
    ax.scatter(pt_3[0], pt_3[1], pt_3[2], color="b", marker="o")

    # ==== Consistency test ====
    # Consistency test
    action_3pts_batch = np.random.rand(10, 9)
    print(action_3pts_batch.shape)
    action_9d_batch = PoseGripperAction.convert(
        action_3pts_batch,
        from_rep="3_pts",
        to_rep="rotation_6d",
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    valid_action_3pts_batch = PoseGripperAction.convert(
        action_9d_batch,
        from_rep="rotation_6d",
        to_rep="3_pts",
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    recovered_action_9d_batch = PoseGripperAction.convert(
        valid_action_3pts_batch,
        from_rep="3_pts",
        to_rep="rotation_6d",
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    assert np.allclose(
        action_9d_batch, recovered_action_9d_batch
    ), "Conversion between 3_pts and rotation_6d is not consistent."
    # plot_coordinate_frame(ax, recovered_tf.rotation, recovered_tf.translation)

    action_3pts_batch = np.random.rand(10, 9)

    print(action_3pts_batch.shape)
    action_euler_batch = PoseGripperAction.convert(
        action_3pts_batch,
        from_rep="3_pts",
        to_rep="euler",
        degrees=False,
        seq="ZYX",
        euler_in_rpy=True,
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    # Plot first action
    valid_action_3pts_batch = PoseGripperAction.convert(
        action_euler_batch,
        from_rep="euler",
        degrees=False,
        seq="ZYX",
        euler_in_rpy=True,
        to_rep="3_pts",
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    # Plot first action's transform. sample from euler_batch.
    action_euler_sample = PoseGripperAction.from_rep(
        action_euler_batch[0],
        from_rep="euler",
        degrees=False,
        seq="ZYX",
        euler_in_rpy=True,
    )
    print(action_euler_batch[0, -1])
    plot_coordinate_frame(
        ax,
        action_euler_sample.transform.rotation,
        action_euler_sample.transform.translation,
    )
    action_3pts_sample = valid_action_3pts_batch[0]

    pt_1 = action_3pts_sample[..., :3]
    pt_2 = action_3pts_sample[..., 3:6]
    pt_3 = action_3pts_sample[..., 6:9]
    ax.scatter(pt_1[0], pt_1[1], pt_1[2], color="r", marker="o")
    ax.scatter(pt_2[0], pt_2[1], pt_2[2], color="g", marker="o")
    ax.scatter(pt_3[0], pt_3[1], pt_3[2], color="b", marker="o")

    recovered_action_euler_batch = PoseGripperAction.convert(
        valid_action_3pts_batch,
        from_rep="3_pts",
        to_rep="euler",
        degrees=False,
        seq="ZYX",
        euler_in_rpy=True,
        gripper_scale=0.3,
        tcp_offset=0.6,
        gripper_offset_scale=0.8,
    )
    assert np.allclose(
        action_euler_batch, recovered_action_euler_batch
    ), "Conversion between 3_pts and euler is not consistent."

    plt.savefig(
        "/scratch/hsy/code/policy_learning_pipline/data/test/test_3pts_conversion.png"
    )
    # plt.pause(0.001)
    # plt.close()


if __name__ == "__main__":
    main()
