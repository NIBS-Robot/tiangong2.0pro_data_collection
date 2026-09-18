"""
Author: yanjun.wang@quantgroup.com
Created: 2025-07-27
Description: astrabot sliding window pose filter
"""


import numpy as np
from collections import deque



class SlidingWindowPoseFilter:
    """
    Sliding window attitude filter for smoothing position and quaternion attitude data
    """
    def __init__(self, window_size=5, max_dt_threshold=0.5, use_markley=True):
        self.window_size = window_size
        self.max_dt_threshold = max_dt_threshold
        self.use_markley = use_markley
        self.last_update_time = -1.0
        
        # Position and Quaternion Buffers
        self.position_buffer = deque(maxlen=window_size)
        self.quaternion_buffer = deque(maxlen=window_size)
        
    def reset_state(self):
        """
        Reset filter status
        """
        self.position_buffer.clear()
        self.quaternion_buffer.clear()
        self.last_update_time = -1.0
    
    def quaternion_log(self, q):
        """
        Calculate the logarithm of a quaternion
        """
        q = np.array(q)
        w, x, y, z = q[3], q[0], q[1], q[2]
        
        norm_v = np.sqrt(x*x + y*y + z*z)
        if norm_v < 1e-6:
            return np.array([0.0, 0.0, 0.0])
        
        theta = 2.0 * np.arctan2(norm_v, abs(w))
        if w < 0:
            theta = 2.0 * np.pi - theta
            
        return theta * np.array([x, y, z]) / norm_v
    
    def quaternion_exp(self, log_q):
        """
        Calculate the exponential mapping of a quaternion
        """
        theta = np.linalg.norm(log_q)
        if theta < 1e-6:
            return np.array([0.0, 0.0, 0.0, 1.0])
        
        cos_half = np.cos(theta / 2.0)
        sin_half = np.sin(theta / 2.0)
        axis = log_q / theta
        
        return np.array([
            sin_half * axis[0],  # x
            sin_half * axis[1],  # y
            sin_half * axis[2],  # z
            cos_half             # w
        ])
    
    def ensure_quaternion_continuity(self, q_new, q_last):
        """
        Ensure quaternion continuity
        """
        if np.dot(q_new, q_last) < 0:
            return -q_new
        return q_new
    
    def average_quaternions_markley(self, quaternions):
        """
        Calculate the average quaternion using Markley's method
        """
        if len(quaternions) == 0:
            return np.array([0.0, 0.0, 0.0, 1.0])
        
        if len(quaternions) == 1:
            return np.array(quaternions[0])
        
        # Build matrix M
        M = np.zeros((4, 4))
        for q in quaternions:
            q_vec = np.array([q[3], q[0], q[1], q[2]])
            M += np.outer(q_vec, q_vec)
        
        M /= len(quaternions)
        
        # Calculate the eigenvector corresponding to the maximum eigenvalue
        eigenvalues, eigenvectors = np.linalg.eigh(M)
        max_idx = np.argmax(eigenvalues)
        avg_quat = eigenvectors[:, max_idx]
        
        # Convert back to x,y,z,w format
        return np.array([avg_quat[1], avg_quat[2], avg_quat[3], avg_quat[0]])
    
    def update(self, position, quaternion, current_time):
        """
        Update the filter and return the smoothed position and quaternion
        
        Args:
            position: np.array([x, y, z])
            quaternion: np.array([x, y, z, w])
            current_time: float
            
        Returns:
            tuple: (filtered_position, filtered_quaternion)
        """
        dt = current_time - self.last_update_time if self.last_update_time > 0 else 0.0
        self.last_update_time = current_time
        
        # If the time interval is too large, reset the filter
        if dt > self.max_dt_threshold:
            self.reset_state()
        
        # Position filtering
        self.position_buffer.append(np.array(position))
        
        # Attitude filtering - ensure quaternion continuity
        q_input = np.array(quaternion)
        if len(self.quaternion_buffer) > 0:
            q_input = self.ensure_quaternion_continuity(q_input, self.quaternion_buffer[-1])
        
        self.quaternion_buffer.append(q_input)
        
        # If the buffer is not full, return the input as numpy arrays
        if len(self.position_buffer) < self.window_size:
            return np.array(position), np.array(quaternion)
        
        # Calculate the average position
        filtered_pos = np.mean(self.position_buffer, axis=0)
        
        # Calculate the average attitude
        if self.use_markley:
            filtered_quat = self.average_quaternions_markley(self.quaternion_buffer)
        else:
            # Use the logarithm mapping space average
            avg_log_quat = np.zeros(3)
            for q in self.quaternion_buffer:
                avg_log_quat += self.quaternion_log(q)
            avg_log_quat /= len(self.quaternion_buffer)
            filtered_quat = self.quaternion_exp(avg_log_quat)
        
        # Normalize the quaternion
        filtered_quat = filtered_quat / np.linalg.norm(filtered_quat)
        
        return filtered_pos, filtered_quat