"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 17:25:33
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-06-10 18:42:33
FilePath: /code/projects/robot_learning/robot_learning/dora_node/visualize/ee_tf_visualize_node.py
Description:

"""

from dora import Node
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import pyarrow as pa
import os
from robot_common.utils.transform_util import Transform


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
    plot_coordinate_frame(ax, R, translation, "Transform ")

    # Plot reference frame at origin
    plot_coordinate_frame(ax, Rotation.identity(), [0, 0, 0], "Origin ")

    ax.legend()
    plt.show()


def plot_coordinate_frame(ax, R, translation=[0, 0, 0], label_prefix=""):
    """
    Plot a coordinate frame defined by rotation matrix R and translation vector.

    Args:
        ax: Matplotlib 3D axis
        R: scipy Rotation object
        translation: [x, y, z] translation vector
        label_prefix: prefix for axis labels to distinguish different frames
    """
    colors = ["r", "g", "b"]  # x, y, z axes colors
    axis_names = ["X", "Y", "Z"]

    # Plot translation point
    ax.scatter(translation[0], translation[1], translation[2], color="k", marker="o")

    # Plot coordinate axes
    for i, (color, axis_name) in enumerate(zip(colors, axis_names)):
        axis = np.zeros(3)
        axis[i] = 1
        rotated_axis = R.apply(axis)

        # Plot the arrow
        label = (
            f"{label_prefix}{axis_name}-axis" if label_prefix else f"{axis_name}-axis"
        )
        ax.quiver(
            translation[0],
            translation[1],
            translation[2],
            rotated_axis[0],
            rotated_axis[1],
            rotated_axis[2],
            color=color,
            length=0.5,
            label=label,
        )

        # Add text label at the end of the arrow
        arrow_end = np.array(translation) + 0.5 * rotated_axis
        ax.text(
            arrow_end[0],
            arrow_end[1],
            arrow_end[2],
            f"{label_prefix}{axis_name}",
            color=color,
            fontsize=12,
            fontweight="bold",
        )


def main():
    node = Node()

    # Enable interactive mode for dynamic plotting
    plt.ion()
    VISUALIZE_TO_GO = os.getenv("VISUALIZE_TO_GO", "False").lower() == "true"
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")

    frame_count = 0

    # Set axis limits
    left_eef_start = None
    right_eef_start = None
    constant_tf = None
    left_transform = None
    right_transform = None
    base_transform = Transform(
        rotation=Rotation.from_euler("ZYX", [0, 0, 0], degrees=False),
        translation=np.array([0, -280, 0]),
    )

    # Create rotation about Z axis and circular translation
    for event in node:
        if not plt.fignum_exists(fig.number):
            break
        if (
            event["type"] == "INPUT"
            and event["id"] == "left_eef_start"
            and left_eef_start is None
        ):
            left_eef_start = event["value"].tolist()
            left_transform = Transform(
                rotation=Rotation.from_euler("ZYX", left_eef_start[3:6], degrees=False),
                translation=left_eef_start[:3],
            )
        if (
            event["type"] == "INPUT"
            and event["id"] == "right_eef_start"
            and right_eef_start is None
        ):
            right_eef_start = event["value"].tolist()
            right_transform = Transform(
                rotation=Rotation.from_euler(
                    "ZYX", right_eef_start[3:6], degrees=False
                ),
                translation=right_eef_start[:3],
            )

        if event["type"] == "INPUT" and event["id"] == "tf":
            if (
                constant_tf is None
                and left_transform is not None
                and right_transform is not None
            ):
                constant_tf = (
                    left_transform.inverse() * base_transform * right_transform
                )
            if left_transform is None or right_transform is None:
                continue
            frame_count += 1
            ax.cla()
            limit = 1.5
            ax.set_xlim([-limit, limit])
            ax.set_ylim([-limit, limit])
            ax.set_zlim([-limit, limit])

            # Set labels
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_title(f"Transform Visualization - Frame {frame_count}")

            pa_array: pa.Array = event["value"]
            tf = pa_array.tolist()
            print(f"Frame {frame_count} - Received tf data: {tf}")
            # R = Rotation.from_quat(tf[3:7])
            # translation = tf[:3]

            # tf_origin = Transform(rotation=Rotation.from_euler('ZYX', [-10, 100, 10], degrees=True), translation=np.array([1, 1, 0]))
            # constant_tf = Transform(rotation=Rotation.from_euler('ZYX', [30, 40, 60], degrees=True), translation=np.array([500, -400, 300]))
            transform = Transform(
                rotation=Rotation.from_euler("ZYX", tf[3:6], degrees=False),
                translation=tf[:3],
            )
            right_tf = transform * constant_tf

            right_to_go = base_transform.inverse() * right_tf
            # teleop_tf = Transform(Rotation.from_quat(tf[3:7]), translation=tf[:3])

            # fix_tf = Transform(
            #     rotation=Rotation.from_euler('ZYX', [0, 90, 0], degrees=True),
            #     translation=np.array([0, 0, 0])
            # )
            # tf_in_ee = tf_origin * fix_tf.inverse() * teleop_tf * fix_tf
            euler_angles = transform.rotation.as_euler("ZYX", degrees=False)
            print(f"Translation: {transform.translation}")
            print(f"Rotation (ZYX degrees): {euler_angles}")
            print("---")
            plot_coordinate_frame(
                ax, transform.rotation, transform.translation / 1000, "Transform "
            )
            if not VISUALIZE_TO_GO:
                plot_coordinate_frame(
                    ax, right_tf.rotation, right_tf.translation / 1000, "Right "
                )
            else:
                plot_coordinate_frame(
                    ax,
                    right_to_go.rotation,
                    right_to_go.translation / 1000,
                    "Right to go",
                )
            ax.legend()

            # Force the plot to update
            plt.draw()
            plt.pause(0.001)
            fig.canvas.flush_events()

    plt.ioff()  # Turn off interactive mode
    plt.close()


if __name__ == "__main__":
    main()
