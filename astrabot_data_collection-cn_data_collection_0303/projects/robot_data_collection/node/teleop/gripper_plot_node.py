'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-04-09 10:42:30
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-04-09 12:01:35
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/gripper_plot_node.py
Description: 

'''
from dora import Node
import matplotlib.pyplot as plt
import numpy as np  # Add import for numpy

# Initialize deques to store data
gripper_data = .0
vr_gripper_data = .0
plot_data = []
# Function to plot gripper data and save as JPG
def plot_gripper_data(data, filename=None):
    if filename is None:
        from datetime import datetime
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gripper_data_plot_{current_time}.fig"
    
    # Convert list to numpy array before slicing
    data_array = np.array(data)
        
    plt.figure(figsize=(10, 5))
    plt.plot(data_array[:, 0], label='Gripper Data')
    plt.plot(data_array[:, 1], label='VR Gripper Data')
    # plt.plot(data, label='Vr Gripper Data')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.title('VR Gripper Data')
    # plt.title('Gripper Data vs VR Gripper Data')
    plt.legend()
    plt.show()
    # plt.savefig(filename)
    # plt.close()
# Initialize the node
node = Node()

# Event loop
for event in node:
    if event["type"] == "INPUT":
        if event["id"] == "vr_gripper_data":
            # Update VR gripper data
            vr_gripper_data = event["value"][0].as_py()

        elif event["id"] == "gripper_data":
            # Update gripper data
            gripper_data = event["value"][0].as_py()

        elif event["id"] == "tick":
            # Append current data to plot_data
            plot_data.append([gripper_data / 1000.0, 1.0 - vr_gripper_data])
            # plot_data.append(vr_gripper_data)
            
            # Plot the data if we have enough
            if len(plot_data) >= 2000:
                plot_gripper_data(plot_data)
                plot_data = []

