import numpy as np
from collections import deque

class BezierSmoother:
    def __init__(self, smoother_config):
        self.config = smoother_config
        self.data_window = []
        self.smooth_data = []
        self.smooth_data_index = 0
        self.smooth_data_queue = deque(maxlen=self.config['smoother']['send_rate'])

    def filter(self, data):
        
        if len(self.data_window) == self.config["smoother"]["bezier_params"]["window_size"]:
            self.data_window = np.asarray(self.data_window)
            final_p, overlap_p = self.bezier_curve(self.data_window)
            self.data_window = [overlap_p[j] for j in range(len(overlap_p))] 
            self.smooth_data = [final_p[j] for j in range(len(final_p))]
            self.smooth_data_index = 0
        else:
            self.data_window.append(data)
        
        if len(self.smooth_data) > 0:
            smoothed_data = self.smooth_data[self.smooth_data_index]
            self.smooth_data_index += 1
            # print("smoothed_data", smoothed_data.shape)
            return smoothed_data[0]
        else:
            # print("data", data.shape)
            return data

    # def filter(self, data):
    #     self.return_point = self.config['smoother']['bezier_params']['return_point']
    #     self.window_size = self.config['smoother']['bezier_params']['window_size']
    #     if len(self.data_window) == self.window_size:
    #         self.data_window = np.asarray(self.data_window)
    #         final_p, overlap_p = self.bezier_curve(self.data_window)
    #         self.data_window = [overlap_p[j] for j in range(len(overlap_p))] 
    #         self.smooth_data = [final_p[j] for j in range(len(final_p))]
    #         self.smooth_data_index = 0
    #     else:
    #         self.data_window.append(data)
        
    #     if len(self.smooth_data) > 0:
    #         smoothed_data = []
    #         for _ in range(self.return_point):
    #             # set index to the last point if it is out of range
    #             if self.smooth_data_index > len(self.smooth_data) - 1:
    #                 self.smooth_data_index = len(self.smooth_data) - 1

    #             smoothed_data.append(self.smooth_data[self.smooth_data_index])
    #             self.smooth_data_index += 1
    #         return smoothed_data
    #     else:
    #         # print("data", data.shape)
    #         return [data for _ in range(self.return_point)]

    # def filter(self, data):
    #     # only maintain a smoothed list queue for other topic to read
    #     self.window_size = self.config['smoother']['bezier_params']['window_size']
        
    #     if len(self.data_window) == self.window_size:
    #         self.data_window = np.asarray(self.data_window)
    #         final_p, overlap_p = self.bezier_curve(self.data_window)
    #         self.data_window = [overlap_p[j] for j in range(len(overlap_p))] 
    #         self.data_window.append(data)
    #         self.smooth_data_queue.extend([final_p[j] for j in range(len(final_p))])
    #     else:
    #         self.data_window.append(data)

    def bezier_curve(self, seven_points, T=6):
        final_p = []
        for t in np.linspace(0, 0.5, T, endpoint=True):
            level_1 = seven_points[:-1] + (seven_points[1:] - seven_points[:-1]) * t
            level_2 = level_1[:-1] + (level_1[1:] - level_1[:-1]) * t
            level_3 = level_2[:-1] + (level_2[1:] - level_2[:-1]) * t
            level_4 = level_3[:-1] + (level_3[1:] - level_3[:-1]) * t
            level_5 = level_4[:-1] + (level_4[1:] - level_4[:-1]) * t
            level_6 = level_5[:-1] + (level_5[1:] - level_5[:-1]) * t
            final_p.append(level_6)
        return final_p, level_2[-2:]

    # def bezier_curve(self, points):
    #     T = self.config['smoother']['bezier_params']['T']
    #     overlap_points_level = self.config['smoother']['bezier_params']['overlap_points_level']
    #     overlap_points = self.config['smoother']['bezier_params']['overlap_points']
    #     final_p = []
    #     level = []
    #     overlap_p = None
    #     for t in np.linspace(0,0.5,T,endpoint=True):
    #         for l in range(len(points) - 1):
    #             if l == 0:
    #                 level.append(points[:-1] + (points[1:]-points[:-1]) * t)
    #             else:
    #                 level.append(level[-1][:-1] + (level[-1][1:]-level[-1][:-1]) * t)
    #         final_p.append(level[-1])
    #         if t == 0.5:
    #             # if reach the end of the curve, get the overlap points from the configed level.
    #             overlap_p = level[overlap_points_level + 1][-overlap_points:]
    #         else:
    #             level = []
    #     return final_p, overlap_p



