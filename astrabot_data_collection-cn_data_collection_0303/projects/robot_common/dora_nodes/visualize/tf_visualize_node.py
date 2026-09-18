'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 17:25:33
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-09 18:08:23
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/visualize/tf_visualize_node.py
Description: 

'''
from dora import Node
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import pyarrow as pa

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
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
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
    colors = ['r', 'g', 'b']  # x, y, z axes colors
    
    # Plot translation point
    ax.scatter(translation[0], translation[1], translation[2], color='k', marker='o')
    
    # Plot coordinate axes
    for i, color in enumerate(colors):
        axis = np.zeros(3)
        axis[i] = 1
        rotated_axis = R.apply(axis)
        ax.quiver(translation[0], translation[1], translation[2],
                 rotated_axis[0], rotated_axis[1], rotated_axis[2],
                 color=color, length=0.5, label=f"{'XYZ'[i]}-axis")


def main():
    node = Node()
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set axis limits
    

    # Create rotation about Z axis and circular translation
    for event in node:
        if not plt.fignum_exists(fig.number):
            break
        if event["type"] == "INPUT" and event["id"] == "tf":
            ax.cla()
            limit = 1.0
            ax.set_xlim([-limit, limit])
            ax.set_ylim([-limit, limit])
            ax.set_zlim([-limit, limit])
            
            # Set labels
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            pa_array: pa.Array = event["value"]
            tf = pa_array.tolist()[0]
            R = Rotation.from_quat(tf[3:7])
            translation = tf[:3]
            plot_coordinate_frame(ax, R, translation)
            plot_coordinate_frame(ax, Rotation.identity(), [0, 0, 0])
            ax.legend()
            plt.draw()
            plt.pause(0.001)
    plt.close()    

if __name__ == "__main__":
    main()