'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-03-11 19:14:37
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-16 20:05:33
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/smoother.py
Description: 

'''
import numpy as np
# from collections import deque
from scipy.spatial.transform import Rotation as R, Slerp

class Smoother:
    def __init__(self, smoother_config, smoother_type="bezier"):
        self.smoother_type = smoother_type
        self.config = smoother_config
        self.window_size = self.config[self.smoother_type]["params"]["window_size"]
        self.T = self.config[self.smoother_type]["params"]["T"]
        if self.smoother_type == "bezier":
            self.overlap_points_level = self.config[self.smoother_type]["params"]["overlap_points_level"]
            self.overlap_points = self.config[self.smoother_type]["params"]["overlap_points"]
        self.data_window = []
        self.smooth_data = []
        self.smooth_data_index = 0

    def filter(self, data):
        if len(self.data_window) == self.window_size:
            if self.smoother_type == "bezier":
                self.data_window = np.asarray(self.data_window)
                final_p, overlap_p = self.bezier(self.data_window)
                self.data_window = [overlap_p[j] for j in range(len(overlap_p))] + [data]
                self.smooth_data = [final_p[j] for j in range(len(final_p))]
            elif self.smoother_type == "slerp":
                self.data_window = np.asarray(self.data_window)
                curve = self.slerp(self.data_window, self.T)
                self.data_window = []
                self.smooth_data = curve
            self.smooth_data_index = 0
        else:
            self.data_window.append(data)
        
        if len(self.smooth_data) > 0:
            smoothed_data = self.smooth_data[self.smooth_data_index]
            self.smooth_data_index += 1
            if self.smoother_type == "bezier":
                return smoothed_data[0]
            else:
                return smoothed_data
        else:
            return data
    
    def slerp(self, action, interpolation_num):
        action = np.array(action)
        original_action_steps = len(action)      
        # Create time points for interpolation
        key_times = np.linspace(0, 1, original_action_steps)     
        # Setup rotation interpolation
        key_rots = R.from_matrix(action)
        rot_slerp = Slerp(key_times, key_rots)
        return rot_slerp(np.linspace(0, 1, interpolation_num)).as_matrix()

    def bezier(self, points):
        final_p = []
        level = []
        overlap_p = None
        for t in np.linspace(0, 0.5, self.T, endpoint=True):
            for length in range(len(points) - 1):
                if length == 0:
                    level.append(points[:-1] + (points[1:] - points[:-1]) * t)
                else:
                    level.append(level[-1][:-1] + (level[-1][1:] - level[-1][:-1]) * t)
            final_p.append(level[-1])
            if t == 0.5:
                # if reach the end of the curve, get the overlap points from the configed level.
                overlap_p = level[self.overlap_points_level - 1][-self.overlap_points:]
            else:
                level = []
        return final_p, overlap_p

    



