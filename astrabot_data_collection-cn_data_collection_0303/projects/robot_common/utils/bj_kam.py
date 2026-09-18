"""
Author: Byhang yinxing.bao@quantgroup.com
Date: 2025-05-12 16:14:14
LastEditors: Byhang yinxing.bao@quantgroup.com
LastEditTime: 2025-05-12 16:14:14
FilePath: /code/projects/robot_learning/robot_learning/utils/bj_kam.py
Description: Kalman filter for 6D pose estimation.
"""

import numpy as np
import scipy.linalg


class KalmanFilter6D(object):
    """
    6D Kalman filter for tracking 6DOF poses.

    State space (12-dimensional):
    [tx, ty, tz, rx, ry, rz, v_tx, v_ty, v_tz, v_rx, v_ry, v_rz]
    """

    def __init__(self, measurement_noise_scale):
        ndim, dt = 6, 1.0  # 6 pose dimensions

        # State transition matrix (12x12)
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        # Observation matrix (6x12)
        self._update_mat = np.eye(ndim, 2 * ndim)  # 6*12
        self._update_mat_xyz = np.zeros((3, 2 * ndim))  # 2*12
        # Diagonal
        self._update_mat_xyz[0, 0] = 1
        self._update_mat_xyz[1, 1] = 1
        self._update_mat_xyz[2, 2] = 1

        # 新增xy传感器噪声参数
        self._std_weight_trans_xyz = 1.0 / 40  # xy sensor has lower noise floor
        # Process noise parameters
        self._std_weight_trans = 1.0 / 10  # Translation uncertainty
        self._std_weight_rot = 1.0 / 20  # Rotation uncertainty
        self._std_weight_vel_trans = 1.0 / 20  # Translation speed uncertainty
        self._std_weight_vel_rot = 1.0 / 40  # Rotation speed uncertainty

        self.measurement_noise_scale = measurement_noise_scale

    def initiate(self, measurement):
        """Initialize track with unassociated measurement (6DOF pose)"""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        # Initialize uncertainties
        scale_xyz = max(np.linalg.norm(measurement[:3]), 1e-5)
        scale_rot = max(np.linalg.norm(measurement[3:]), 1e-5)

        # 初始误差比较大
        std = [
            # Position uncertainties
            0.2 * self._std_weight_trans * scale_xyz,
            0.2 * self._std_weight_trans * scale_xyz,
            0.2 * self._std_weight_trans * scale_xyz,
            0.2 * self._std_weight_rot * scale_rot,
            0.2 * self._std_weight_rot * scale_rot,
            0.2 * self._std_weight_rot * scale_rot,
            # Velocity uncertainties
            1 * self._std_weight_vel_trans * scale_xyz,
            1 * self._std_weight_vel_trans * scale_xyz,
            1 * self._std_weight_vel_trans * scale_xyz,
            1 * self._std_weight_vel_rot * scale_xyz,
            1 * self._std_weight_vel_rot * scale_xyz,
            1 * self._std_weight_vel_rot * scale_xyz,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """Run Kalman filter prediction step"""
        scale_xyz = mean[2]
        scale_rot = mean[5]

        std_pos = [
            self._std_weight_trans * scale_xyz,
            self._std_weight_trans * scale_xyz,
            self._std_weight_trans * scale_xyz,
            self._std_weight_rot * scale_rot,
            self._std_weight_rot * scale_rot,
            self._std_weight_rot * scale_rot,
        ]

        std_vel = [
            self._std_weight_vel_trans * scale_xyz,
            self._std_weight_vel_trans * scale_xyz,
            self._std_weight_vel_trans * scale_xyz,
            self._std_weight_vel_rot * scale_rot,
            self._std_weight_vel_rot * scale_rot,
            self._std_weight_vel_rot * scale_rot,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = np.dot(mean, self._motion_mat.T)
        # accumulate the variance
        covariance = (
            np.linalg.multi_dot(
                (self._motion_mat, covariance, self._motion_mat.T)
            ) + motion_cov
        )

        return mean, covariance

    def project(self, mean, covariance):
        """Project state to measurement space"""
        # Initialize uncertainties
        scale_xyz = mean[2]
        scale_rot = mean[5]

        std = [
            self.measurement_noise_scale * self._std_weight_trans * scale_xyz,
            self.measurement_noise_scale * self._std_weight_trans * scale_xyz,
            self.measurement_noise_scale * self._std_weight_trans * scale_xyz,
            self.measurement_noise_scale * self._std_weight_rot * scale_rot,
            self.measurement_noise_scale * self._std_weight_rot * scale_rot,
            self.measurement_noise_scale * self._std_weight_rot * scale_rot,
        ]
        innovation_cov = np.diag(np.square(std))

        # Project state
        projected_mean = np.dot(self._update_mat, mean)
        projected_cov = (
            np.linalg.multi_dot(
                (self._update_mat, covariance, self._update_mat.T)
            ) + innovation_cov
        )

        return projected_mean, projected_cov

    def project_for_xyz(self, mean, covariance):
        scale_xyz = max(np.linalg.norm(mean[:3]), 1e-5)

        # xy sensor noise model
        std_xyz = [
            self._std_weight_trans_xyz * scale_xyz,
            self._std_weight_trans_xyz * scale_xyz,
            self._std_weight_trans_xyz * scale_xyz,
        ]
        innovation_cov = np.diag(np.square(std_xyz))

        projected_mean = np.dot(self._update_mat_xyz, mean)
        projected_cov = (
            np.linalg.multi_dot(
                (self._update_mat_xyz, covariance, self._update_mat_xyz.T)
            ) + innovation_cov
        )

        return projected_mean, projected_cov

    def update(self, mean, covariance, measurement):
        """Kalman filter correction step"""
        projected_mean, projected_cov = self.project(mean, covariance)

        # calculate kalman gain
        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat.T).T,
            check_finite=False,
        ).T

        # Update with measurement
        innovation = measurement - projected_mean  # 实际测量值-投影预测值，来产生修正
        # reweight
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        # corrected
        new_covariance = covariance - np.linalg.multi_dot(
            (kalman_gain, projected_cov, kalman_gain.T)
        )

        return new_mean, new_covariance

    def update_from_xyz(self, mean, covariance, measurement_xyz):
        """Kalman filter correction step for xyz"""
        proj_mean, proj_cov = self.project_for_xyz(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(
            proj_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat_xyz.T).T,
            check_finite=False,
        ).T

        # Update with measurement
        innovation = measurement_xyz - proj_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot(
            (kalman_gain, proj_cov, kalman_gain.T)
        )

        return new_mean, new_covariance