"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-13 16:49:27
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-13 12:34:44
FilePath: /code/policy_learning_pipline/robot_learning/common/action_util.py
Description: TODO: Legacy version for compatibility with existing code.
"""

import numpy as np
from scipy.interpolate import interp1d
from robot_common.utils.transform_util import Transform
from scipy.spatial.transform import Rotation as R, Slerp


# ================================ Action representation conversion =================================
def action_9d_to_3pts(
    action: np.ndarray,
    gripper_width: float = 110.0,
    tcp_offset: float = 240.0,
) -> np.ndarray:
    """Convert 6d action to 3 points action.
    The default gripper width and tcp offset are from the Xarm.

    Args:
        action (np.ndarray): (Ta, 10) [translation, rotation_6d, normalized_gripper_width]

    Returns:
        np.ndarray: (action_steps, 9) (ee_pos, gripper_right, gripper_left)
    """
    label_tf = Transform.from_rep(action[..., :9], from_rep="rotation_6d")
    gripper_position = action[..., -1]  # (Ta,)
    points_to_transform = np.zeros((gripper_position.shape[0], 3))  # (Ta, 3)
    points_to_transform[:, 1] = gripper_width / 2 * gripper_position
    points_to_transform[:, 2] = tcp_offset
    pt_1 = action[..., :3]
    pt_2 = label_tf.transform_point(points_to_transform)
    points_to_transform[:, 1] = -gripper_width / 2 * gripper_position
    pt_3 = label_tf.transform_point(points_to_transform)
    action_3pts = np.concatenate([pt_1, pt_2, pt_3], axis=-1)
    return action_3pts


# def action_3pts_to_tf(action: np.ndarray):
#     """
#     Convert 3 points action to 9d action.
#     TODO: Hardcoded for xarm.
#     """
#     pt_1 = action[..., :3]  # ee_pos
#     pt_2 = action[..., 3:6] # gripper_right
#     pt_3 = action[..., 6:9] # gripper_left
#     label_tf = Transform.look_at_ee(
#         ee_pos=pt_1,
#         center=(pt_2 + pt_3) / 2,
#         y=pt_2 - pt_3
#     )
#     return label_tf


# ================================ Interpolate action for deployment =================================
def interpolate_joint_angles_with_gripper(
    action_joint_angles: np.ndarray, interpolation_num: int
) -> np.ndarray:
    """Interpolates between joint angles and gripper position.

    Args:
        action_joint_angles (np.ndarray): (action_length, 8) (joint1, joint2, joint3, joint4, joint5, joint6, joint7, gripper_position)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 8)
    """
    original_action_steps = action_joint_angles.shape[0]
    output = np.zeros((interpolation_num, 8), dtype=np.float32)
    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)
    linear_interp = interp1d(
        key_times, action_joint_angles, axis=0, kind="linear", assume_sorted=True
    )
    output = linear_interp(np.linspace(0, 1, interpolation_num))
    return output.tolist()


def interpolate_smoothing_joint_angles_with_gripper(
    action_joint_angles: np.ndarray, interpolation_num: int, window_length: int = 21, poly_order: int = 3
) -> np.ndarray:
    """Interpolates between joint angles and gripper position with smoothing.

    Args:
        action_joint_angles (np.ndarray): (action_length, 8) (joint1-7, gripper_position)
        interpolation_num (int): # of interpolation points
        window_length (int): Length of the smoothing window (must be odd)
        poly_order (int): Order of polynomial to fit

    Returns:
        np.ndarray: (interpolation_num, 8)
    """
    from scipy.signal import savgol_filter
    
    original_action_steps = action_joint_angles.shape[0]
    
    # First interpolate as before
    key_times = np.linspace(0, 1, original_action_steps)
    linear_interp = interp1d(
        key_times, action_joint_angles, axis=0, kind="linear", assume_sorted=True
    )
    output = linear_interp(np.linspace(0, 1, interpolation_num))
    
    # Apply Savitzky-Golay filter to joint angles only (first 7 columns)
    # We keep the gripper position unfiltered to maintain precise gripper control
    output[:, :7] = savgol_filter(
        output[:, :7], 
        window_length=min(window_length, interpolation_num), 
        polyorder=poly_order, 
        axis=0,
        mode='nearest'
    )
    
    return output.tolist()


def interpolate_action_with_gripper(
    action: np.ndarray,
    interpolation_num: int
) -> np.ndarray:
    """Interpolates between actions.
    TODO: Suppo

    Args:
        action (np.ndarray): (action_length, 7) (x, y, z, roll, pitch, yaw, gripper_position)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 7)
    """
    original_action_steps = action.shape[0]

    output = np.zeros((interpolation_num, 7), dtype=np.float32)
    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)
    # Setup rotation interpolation
    key_rots = R.from_euler(seq="ZYX", angles=action[:, [5, 4, 3]], degrees=False)
    rot_slerp = Slerp(key_times, key_rots)

    # Setup translation interpolation
    linear_interp = interp1d(
        key_times, action[:, [0, 1, 2]], axis=0, kind="linear", assume_sorted=True  #
    )
    grip_interp = interp1d(
        key_times, action[:, 6], axis=0, kind="previous", assume_sorted=True  #
    )

    output[:, 3:6] = rot_slerp(np.linspace(0, 1, interpolation_num)).as_euler(
        seq="ZYX", degrees=False
    )[..., ::-1]
    output[:, [0, 1, 2]] = linear_interp(np.linspace(0, 1, interpolation_num))
    output[:, 6] = grip_interp(np.linspace(0, 1, interpolation_num))
    # out_grip = grip_interp(np.linspace(0, 1, interpolation_num))
    return list(output)  # To be appended to action deque.


def interpolate_action(
    action: np.ndarray, gripper: np.ndarray, interpolation_num: int
) -> np.ndarray:
    """TODO: Legacy code. Interpolates between actions

    Args:
        action (np.ndarray): (action_length, 4, 4)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 4, 4)
    """
    action = np.array(action)
    gripper = np.array(gripper)
    original_action_steps = len(action)

    output = np.zeros((interpolation_num, 4, 4), dtype=np.float32)
    output[:, 3, 3] = 1.0

    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)

    # Setup rotation interpolation
    key_rots = R.from_matrix(action[:, :3, :3])
    rot_slerp = Slerp(key_times, key_rots)

    # Setup translation interpolation
    trans_interp = interp1d(
        key_times, action[:, :3, 3], axis=0, kind="linear", assume_sorted=True
    )

    grip_interp = interp1d(key_times, gripper, axis=0, kind="previous")

    output[:, :3, :3] = rot_slerp(np.linspace(0, 1, interpolation_num)).as_matrix()
    output[:, :3, 3] = trans_interp(np.linspace(0, 1, interpolation_num))
    out_grip = grip_interp(np.linspace(0, 1, interpolation_num))
    return output.tolist(), out_grip.tolist()


def interpolate_transform_with_gripper(
    transforms: np.ndarray,
    interpolation_num: int,
    input_type: str = "euler",
    output_type: str = "euler",
) -> np.ndarray:
    transfrom_wo_gripper = transforms[:, :-1]
    gripper_position = transforms[:, -1].reshape(-1, 1)
    transforms = Transform.convert(
        transfrom_wo_gripper,
        from_rep=input_type,
        to_rep="euler",
        euler_in_rpy=True,
        seq="ZYX",
        degrees=False,
    )

    transforms = np.concatenate([transforms, gripper_position], axis=-1)

    output = np.array(interpolate_action_with_gripper(transforms, interpolation_num))
    gripper_position = output[:, -1].reshape(-1, 1)
    output = Transform.convert(
        output[:, :-1],
        from_rep="euler",
        to_rep=output_type,
        euler_in_rpy=True,
        seq="ZYX",
        degrees=False,
    )
    # Fix undefined variable
    output_with_gripper = np.concatenate([output, gripper_position], axis=-1)
    return output_with_gripper


def get_rotation_slerp(
    key_times: np.ndarray,
    rotation: R,
) -> Slerp:
    """Get the rotation slerp.

    Args:
        key_times (np.ndarray): (action_steps,)
        rotation (R): (action_steps, 3)

    Returns:
        Slerp: The rotation slerp.
    """
    return Slerp(key_times, rotation)


def get_linear_interp(
    key_times: np.ndarray,
    translation: np.ndarray,
    kind: str = "linear",
) -> interp1d:
    """Get the linear interpolation.

    Args:
        key_times (np.ndarray): (action_steps,)
        translation (np.ndarray): (action_steps, N)

    Returns:
        interp1d: The linear interpolation.
    """
    return interp1d(
        key_times,
        translation,
        axis=0,
        kind=kind,
        assume_sorted=True,
    )


# class ActionInterpolator:
#     def __init__(
#         self,
#         interpolation_num: int,
#         use_gripper: bool = True,
#         action_rep: str = "euler",
#         seq: str = "ZYX",
#         degrees: bool = False,
#     ):
#         """Action interpolator for deployment. Interpolate between actions.

#         Args:
#             action_horizon (int): Action horizon before interpolation.
#             interpolation_num (int): # of interpolation points.
#             use_gripper (bool, optional): Whether to use gripper. Defaults to True.
#             action_rep (str, optional): Action representation. Defaults to "euler".
#             seq (str, optional): Convention for euler angles. Defaults to "ZYX".
#             degrees (bool, optional): Whether to use degrees. Defaults to False.
#         """
#         assert action_rep == "euler", "Only support euler for now."
#         self.interpolation_num = interpolation_num
#         self.interpolated_steps = np.linspace(0, 1, self.interpolation_num)
#         self.use_gripper = use_gripper
#         self.action_rep = action_rep
#         self.seq = seq
#         self.degrees = degrees

#     def _interp_tf_gripper(self, action: np.ndarray) -> np.ndarray:
#         """Interpolate gripper action.

#         Args:
#             action (np.ndarray): (action_steps, 7)

#         Returns:
#             np.ndarray: (interpolation_num, 7)
#         """
#         original_action_steps = action.shape[0]
#         output = np.zeros((self.interpolation_num, 7), dtype=np.float32)
#         # Create time points for interpolation
#         key_times = np.linspace(0, 1, original_action_steps)
#         key_rots = rotation_from_rep(
#             action[:, 3:6], from_rep=self.action_rep, seq=self.seq, degrees=self.degrees
#         )

#         # Setup rotation interpolation
#         rot_slerp = Slerp(key_times, key_rots)
#         # Setup translation interpolation
#         linear_interp = interp1d(
#             key_times,
#             action[:, [0, 1, 2, 6]],
#             axis=0,
#             kind="linear",
#             assume_sorted=True,
#         )
#         # Interpolate
#         output[:, [0, 1, 2, 6]] = linear_interp(self.interpolated_steps)
#         output[:, 3:6] = rotation_to_rep(
#             rot_slerp(self.interpolated_steps),
#             to_rep=self.action_rep,
#             seq=self.seq,
#             degrees=self.degrees,
#         )
#         return output

#     def _interp_tf(self, action_tf: np.ndarray) -> np.ndarray:
#         """Interpolate tf action.

#         Args:
#             action (np.ndarray): (action_steps, 6) (x, y, z, roll, pitch, yaw)

#         Returns:
#             np.ndarray: (interpolation_num, 6)
#         """
#         # TODO: Test this
#         original_action_steps = action_tf.shape[0]
#         output = np.zeros((self.interpolation_num, 6), dtype=np.float32)
#         # Create time points for interpolation
#         key_times = np.linspace(0, 1, original_action_steps)
#         key_rots = rotation_from_rep(
#             action_tf[:, 3:6],
#             from_rep=self.action_rep,
#             seq=self.seq,
#             degrees=self.degrees,
#         )

#         # Setup rotation interpolation
#         rot_slerp = Slerp(key_times, key_rots)
#         # Setup translation interpolation
#         trans_interp = interp1d(
#             key_times, action_tf[:, :3], axis=0, kind="linear", assume_sorted=True
#         )
#         # Interpolate
#         output[:, :3] = trans_interp(self.interpolated_steps)
#         output[:, 3:6] = rotation_to_rep(
#             rot_slerp(self.interpolated_steps),
#             to_rep=self.action_rep,
#             seq=self.seq,
#             degrees=self.degrees,
#         )
#         return output

#     def interpolate(self, action: np.ndarray) -> np.ndarray:
#         """
#         If using gripper, action is (action_steps, 7) (x, y, z, roll, pitch, yaw, gripper_position)
#         If not using gripper, action is (action_steps, 6) (x, y, z, roll, pitch, yaw)

#         Args:
#             action (np.ndarray): (action_steps, 7) or (action_steps, 6)

#         Returns:
#             np.ndarray: (interpolation_num, 7) or (interpolation_num, 6)
#         """
#         if self.use_gripper:
#             return self._interp_tf_gripper(action)
#         else:
#             return self._interp_tf(action)


# def test():
#     # test interp1d
#     x = np.array([1, 2, 3, 4, 5])
#     y = np.array([1, 2, 3, 4, 5])
#     interp = interp1d(x, y, kind="linear")
#     print(interp(np.array([2.5])))
#     return


# if __name__ == "__main__":
#     test()
