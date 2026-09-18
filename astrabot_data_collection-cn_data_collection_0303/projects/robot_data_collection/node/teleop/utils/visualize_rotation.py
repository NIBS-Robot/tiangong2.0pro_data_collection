'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-02-18 10:54:48
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-16 20:29:25
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/utils/visualize_rotation.py
Description: 

'''
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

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
                 color=color, length=1, label=f"{'XYZ'[i]}-axis")

def animate_rotation_and_translation():
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set axis limits
    limit = 3
    ax.set_xlim([-limit, limit])
    ax.set_ylim([-limit, limit])
    ax.set_zlim([-limit, limit])
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Create rotation about Z axis and circular translation
    angle = 0
    while plt.fignum_exists(fig.number):
        ax.cla()
        
        # Reset view limits
        ax.set_xlim([-limit, limit])
        ax.set_ylim([-limit, limit])
        ax.set_zlim([-limit, limit])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # Create rotation matrix
        R = Rotation.from_euler('z', angle, degrees=True)
        
        # Create translation (moving in a circle)
        translation = [
            np.cos(np.radians(angle)),
            np.sin(np.radians(angle)),
            np.sin(np.radians(angle / 2))  # Adding some vertical motion
        ]
        
        # Plot coordinate frame
        plot_coordinate_frame(ax, R, translation)
        
        # Plot reference frame at origin
        plot_coordinate_frame(ax, Rotation.identity(), [0, 0, 0])
        
        # Add legend
        ax.legend()
        
        # Update angle
        angle = (angle + 2) % 360
        
        plt.draw()
        plt.pause(0.01)
        
    plt.close()



if __name__ == "__main__":
    # Example 1: Animate rotation and translation
    animate_rotation_and_translation()
    
    # Example 2: Plot specific transformation
    # R = Rotation.from_euler('xyz', [45, 30, 60], degrees=True)
    # translation = [1, 2, 0.5]
    # plot_specific_transform(R, translation)