'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-01-13 14:31:13
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-01-15 11:03:41
FilePath: /policy_learning_pipline/robot_learning/realman_data_collection_dora/node/visualize/tf_visualize_node.py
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


def plot_coordinate_frame(ax, R, translation=[0, 0, 0], suffix='', is_reference=False):
    """
    Plot a coordinate frame defined by rotation matrix R and translation vector.
    
    Args:
        ax: Matplotlib 3D axis
        R: scipy Rotation object
        translation: [x, y, z] translation vector
        suffix: suffix for the legend
        is_reference: boolean to indicate if this is the reference frame
    """
    colors = ['r', 'g', 'b']  # x, y, z axes colors
    
    # Different markers and sizes for reference, left, and right
    marker_style = 'o' if is_reference else ('s' if suffix == '_left' else '^')
    marker_size = 50 if is_reference else 100
    
    # Plot translation point with label
    label = 'Reference' if is_reference else ('Left EEF' if suffix == '_left' else 'Right EEF')
    ax.scatter(translation[0], translation[1], translation[2], 
              color='k', marker=marker_style, s=marker_size, label=label)
    
    # Plot coordinate axes
    for i, color in enumerate(colors):
        axis = np.zeros(3)
        axis[i] = 1
        rotated_axis = R.apply(axis)
        ax.quiver(translation[0], translation[1], translation[2],
                 rotated_axis[0], rotated_axis[1], rotated_axis[2],
                 color=color, length=0.5, label=f"{'XYZ'[i]}-axis{suffix}" if i == 0 else "")


def main():
    node = Node()
    # Create a single figure with two subplots
    fig = plt.figure(figsize=(16, 8))
    ax_left = fig.add_subplot(121, projection='3d')
    ax_right = fig.add_subplot(122, projection='3d')
    
    # Add titles to the plots
    ax_left.set_title('Left End Effector Transform\nSquare: Left EEF, Circle: Reference', pad=20)
    ax_right.set_title('Right End Effector Transform\nTriangle: Right EEF, Circle: Reference', pad=20)
    
    # Keep track of the latest transforms
    tf_right = None
    tf_left = None
    
    for event in node:
        if not plt.fignum_exists(fig.number):  # Changed to check only one figure
            break
            
        # Update the stored transforms
        if event["type"] == "INPUT":
            pa_array: pa.Array = event["value"]
            tf = pa_array.tolist()[0]
            if event["id"] == "tf_right":
                tf_right = tf
            elif event["id"] == "tf_left":
                tf_left = tf
                
        # Update left figure
        if tf_left is not None:
            ax_left.cla()
            limit = 1.0
            ax_left.set_xlim([-limit, limit])
            ax_left.set_ylim([-limit, limit])
            ax_left.set_zlim([-limit, limit])
            ax_left.set_xlabel('X')
            ax_left.set_ylabel('Y')
            ax_left.set_zlabel('Z')
            
            # Plot reference and left transform
            plot_coordinate_frame(ax_left, Rotation.identity(), [0, 0, 0], suffix='_ref', is_reference=True)
            R_left = Rotation.from_quat(tf_left[3:7])
            translation_left = tf_left[:3]
            plot_coordinate_frame(ax_left, R_left, translation_left, suffix='_left')
            ax_left.legend()
            
        # Update right figure
        if tf_right is not None:
            ax_right.cla()
            limit = 1.0
            ax_right.set_xlim([-limit, limit])
            ax_right.set_ylim([-limit, limit])
            ax_right.set_zlim([-limit, limit])
            ax_right.set_xlabel('X')
            ax_right.set_ylabel('Y')
            ax_right.set_zlabel('Z')
            
            # Plot reference and right transform
            plot_coordinate_frame(ax_right, Rotation.identity(), [0, 0, 0], suffix='_ref', is_reference=True)
            R_right = Rotation.from_quat(tf_right[3:7])
            translation_right = tf_right[:3]
            plot_coordinate_frame(ax_right, R_right, translation_right, suffix='_right')
            ax_right.legend()
        
        plt.draw()
        plt.pause(0.001)
        
    plt.close('all')

if __name__ == "__main__":
    main()