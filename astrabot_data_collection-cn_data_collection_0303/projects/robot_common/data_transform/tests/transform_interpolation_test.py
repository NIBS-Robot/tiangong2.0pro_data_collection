'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-13 17:33:49
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-13 18:07:10
FilePath: /code/policy_learning_pipline/robot_learning/common/tests/transform_interpolation_test.py
Description: 

'''
import unittest
import numpy as np
from robot_learning.common.action_util import (
    interpolate_action_with_gripper,
    interpolate_transform_with_gripper,
)
from robot_common.utils.transform_util import Transform

class TestTransformInterpolation(unittest.TestCase):
    def setUp(self):
        # Create sample action data with gripper positions
        # Format: [x, y, z, roll, pitch, yaw, gripper]
        self.action_euler = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Starting pose with open gripper
            [0.0, 0.2, 0.0, np.pi / 4, np.pi / 4, np.pi / 2, 0.5],  # Starting pose with open gripper
            [1.0, 1.0, 1.0, np.pi / 4, np.pi / 3, np.pi / 2, 1.0],  # End pose with closed gripper
        ])
        self.interpolation_num = 10

    def test_euler_vs_quaternion_interpolation(self):
        # Direct interpolation using euler angles
        euler_interp = np.array(interpolate_action_with_gripper(
            self.action_euler, 
            self.interpolation_num
        ))

        # Convert euler to quaternion, interpolate, then convert back to euler
        # First convert euler action to quaternion (excluding gripper)
        quat_action = Transform.convert(
            self.action_euler[:, :-1],  # Exclude gripper
            from_rep="euler",
            to_rep="quat",
            euler_in_rpy=True,  # Add this parameter to specify euler angle convention
            seq="ZYX",
            degrees=False
        )
        # Add gripper back
        quat_action_with_gripper = np.concatenate([
            quat_action,
            self.action_euler[:, -1:]  # Add gripper back
        ], axis=-1)

        # Interpolate in quaternion space, keeping output as quaternion
        quat_interp = interpolate_transform_with_gripper(
            quat_action_with_gripper,
            self.interpolation_num,
            input_type="quat",
            output_type="quat"  # Changed to keep as quaternion
        )

        # Convert quaternion interpolation result to euler for comparison
        quat_interp_euler = Transform.convert(
            quat_interp[:, :-1],  # Exclude gripper
            from_rep="quat",
            to_rep="euler",
            euler_in_rpy=True,
            seq="ZYX",
            degrees=False
        )
        # Add gripper back
        quat_interp_euler = np.concatenate([
            quat_interp_euler,
            quat_interp[:, -1:]  # Add gripper back
        ], axis=-1)

        # Compare results
        np.testing.assert_allclose(
            euler_interp,
            quat_interp_euler,
            atol=1e-2,
            err_msg="Euler and quaternion interpolation results don't match"
        )

        # Test that gripper values are properly interpolated
        self.assertEqual(
            euler_interp[0, -1],
            quat_interp_euler[0, -1],
            "Initial gripper positions don't match"
        )
        self.assertEqual(
            euler_interp[-1, -1],
            quat_interp_euler[-1, -1],
            "Final gripper positions don't match"
        )

if __name__ == '__main__':
    unittest.main()
