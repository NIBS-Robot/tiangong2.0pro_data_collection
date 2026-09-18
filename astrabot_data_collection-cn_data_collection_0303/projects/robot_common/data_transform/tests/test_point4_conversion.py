"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 17:25:33
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 13:19:01
FilePath: /code/policy_learning_pipline/robot_learning/common/tests/test_3pts_conversion.py
Description:

"""

# from dora import Node
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation
from robot_common.utils.transform_util import Transform
from robot_common.action_structs import PoseGripperAction
from robot_common.data_types import PoseControlRepr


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
    print("Rot6d action for testing:", action_9d)
    action_cls = PoseGripperAction.from_rep(
        action_9d,
        from_rep=PoseControlRepr.ROTATION_6D,
    )

    action_points4 = action_cls.to_rep(
        to_rep=PoseControlRepr.POINTS_4,
        tcp_offset=0.6,
        gripper_width=1.0,
        gripper_width_offset_scale=0.0,
    )

    pt_1 = action_points4[..., :3]
    pt_2 = action_points4[..., 3:6]
    pt_3 = action_points4[..., 6:9]
    pt_4 = action_points4[..., 9:12]
    print("Points 1:", pt_1)
    print("Points 2:", pt_2)
    print("Points 3:", pt_3)
    print("Points 4:", pt_4)
    # plot the 3 points
    ax.scatter(pt_1[0], pt_1[1], pt_1[2], color="r", marker="o")
    ax.scatter(pt_2[0], pt_2[1], pt_2[2], color="g", marker="o")
    ax.scatter(pt_3[0], pt_3[1], pt_3[2], color="b", marker="o")
    ax.scatter(pt_4[0], pt_4[1], pt_4[2], color="y", marker="o")

    # ==== Consistency test ====
    # Consistency test
    action_points4_batch = np.random.rand(10, 12)
    print(action_points4_batch.shape)
    action_9d_batch = PoseGripperAction.convert(
        action_points4_batch,
        from_rep=PoseControlRepr.POINTS_4,
        from_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
        to_rep=PoseControlRepr.ROTATION_6D,
    )
    valid_action_3pts_batch = PoseGripperAction.convert(
        action_9d_batch,
        from_rep=PoseControlRepr.ROTATION_6D,
        to_rep=PoseControlRepr.POINTS_4,
        to_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
    )
    recovered_action_9d_batch = PoseGripperAction.convert(
        valid_action_3pts_batch,
        from_rep=PoseControlRepr.POINTS_4,
        from_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
        to_rep=PoseControlRepr.ROTATION_6D,
    )
    assert np.allclose(
        action_9d_batch, recovered_action_9d_batch, atol=1e-5,
    ), "Conversion between 3_pts and rotation_6d is not consistent. Error: {}, Rotation 6d action: {}, Recovered Rotation 6d action: {}".format(np.abs(action_9d_batch - recovered_action_9d_batch).max(), action_9d_batch, recovered_action_9d_batch)
    # plot_coordinate_frame(ax, recovered_tf.rotation, recovered_tf.translation)

    action_points4_batch = np.random.rand(10, 12)
    action_euler_batch = PoseGripperAction.convert(
        action_points4_batch,
        from_rep=PoseControlRepr.POINTS_4,
        from_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
        to_rep=PoseControlRepr.EULER,
        to_kwargs={
            "seq": "ZYX",
            "degrees": False,
            "euler_in_rpy": True,
        },
    )
    # Plot first action
    valid_action_3pts_batch = PoseGripperAction.convert(
        action_euler_batch,
        from_rep=PoseControlRepr.EULER,
        from_kwargs={
            "seq": "ZYX",
            "degrees": False,
            "euler_in_rpy": True,
        },
        to_rep=PoseControlRepr.POINTS_4,
        to_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
    )
    # Plot first action's transform. sample from euler_batch.
    action_euler_sample = PoseGripperAction.from_rep(
        action_euler_batch[0],
        from_rep=PoseControlRepr.EULER,
        seq="ZYX",
        degrees=False,
        euler_in_rpy=True,
    )
    print(action_euler_batch[0, -1])
    plot_coordinate_frame(
        ax,
        action_euler_sample.pose.rotation,
        action_euler_sample.pose.translation,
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
        from_rep=PoseControlRepr.POINTS_4,
        from_kwargs={
            "tcp_offset": 0.6,
            "gripper_width": 1.0,
            "gripper_width_offset_scale": 0.0,
        },
        to_rep=PoseControlRepr.EULER,
        to_kwargs={
            "seq": "ZYX",
            "degrees": False,
            "euler_in_rpy": True,
        },
    )
    assert np.allclose(
        action_euler_batch, recovered_action_euler_batch, atol=1e-5,
    ), "Conversion between 3_pts and euler is not consistent. Error: {}, Euler action: {}, Recovered Euler action: {}".format(np.abs(action_euler_batch - recovered_action_euler_batch).max(), action_euler_batch, recovered_action_euler_batch)

    plt.savefig(
        "./data/test_point4_conversion.png"
    )
    plt.pause(0.001)
    plt.close()


if __name__ == "__main__":
    for i in range(100):
        main()
