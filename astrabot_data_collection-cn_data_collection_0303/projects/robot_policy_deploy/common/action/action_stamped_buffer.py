"""
Author: Si-Yuan Huang
Date: 2024-12-17 22:47:46
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-07-30 15:16:09
FilePath: /code/policy_learning_pipline/robot_learning/deployment/common/action_stamped_buffer.py
Description: TODO: deprecated. use action_buffers.py instead.
ChangeLog:
"""

from math import floor
import numpy as np
from typing import Union
import threading
import time

# from typing import Dict
# import numba
from collections import deque
from robot_common.utils.action_util import (
    interpolate_action_with_gripper,
    interpolate_joint_angles_with_gripper,
    interpolate_smoothing_joint_angles_with_gripper,
)
# from enum import Enum
from robot_policy_deploy.common.action.lipo import ActionLiPo

# # @numba.jit(nopython=True)
# def append_action_stamped_with_interpolation(
#     action: list,
#     action_ts: list,
#     incoming_action: list,
#     incoming_ts: list,
#     dt: Union[int, float],
#     alpha: float = 1,
# ):
#     """
#     [TODO(future): List implememntation, not in use;
#     for possible future use when online interpolation between new and old planned action is needed.]
#     Given a new action and its timestamp, append it to the action buffer.
#     if the incoming action and the last action have overlapping timestamps
#     (less than certain threshold), interpolate between them; else append the new action.

#     This implementation assumes: action_freq for the incoming action is the same as the action buffer.

#     action_interpolated = alpha * action + (1 - alpha) * incoming_action
#     ts_interpolated = alpha * action_ts + (1 - alpha) * incoming_ts
#     ## If alpha=1, discard the new action overlapped.
#     #

#     Args:
#         action (np.ndarray): (action_length, action_dim)
#         action_ts (int): (action_length, )
#         incoming_aciton (np.ndarray): (action_length, action_dim)
#         incoming_ts (int): (action_length, )
#         aciton_freq (int): int
#     """
#     threshold = dt // 2
#     prev_end_ts = action_ts[-1]
#     new_start_ts = incoming_ts[0]

#     ts_offset = new_start_ts - prev_end_ts

#     if ts_offset > threshold:
#         # No overlap, append the new action.
#         action.extend(incoming_action)
#         action_ts.extend(incoming_ts)
#         return action, action_ts
#     interpolate_num = (-ts_offset + threshold) // dt + 1

#     for i in range(interpolate_num):
#         action[-interpolate_num + i] = (
#             action[-interpolate_num + i] + (1 - alpha) * incoming_action[i]
#         )
#         action_ts[-interpolate_num + i] = int(
#             alpha * action_ts[-interpolate_num + i] + (1 - alpha) * incoming_ts[i]
#         )
#     # TODO(future): Bad performance, need to optimize.
#     action_ts.extend(incoming_ts[interpolate_num:])
#     action.extend(incoming_action[interpolate_num:])


def update_action_stamped_with_interpolation(
    action: np.ndarray,
    action_ts: np.ndarray,
    incoming_action: np.ndarray,
    incoming_ts: np.ndarray,
    dt: Union[int, float],
    alpha: float = 1.0,
):
    """
    Given a new action and its timestamp, update it to the action buffer.
    if the incoming action and the last action have overlapping timestamps
    (less than certain threshold), interpolate between them; else update with the new action.

    This implementation assumes: action_freq for the incoming action is the same as the action buffer.

    action_interpolated = alpha * action + (1 - alpha) * incoming_action
    ts_interpolated = alpha * action_ts + (1 - alpha) * incoming_ts
    ## If alpha=1, discard the new action overlapped.
    #

    Args:
        action (np.ndarray): (action_length, action_dim)
        action_ts (np.ndarray): (action_length, )
        incoming_action (np.ndarray): (action_length, action_dim)
        incoming_ts (np.ndarray): (action_length, )
        dt (Union[int, float]): action gap in nanosecond or second. = 1 / sample_frequency
        alpha (float): Interpolation ratio. if alpha=1, discard the new action that is overlapped with the last action.
    """
    threshold = dt // 2
    prev_end_ts = action_ts[-1]
    new_start_ts = incoming_ts[0]

    ts_offset = new_start_ts - prev_end_ts

    if ts_offset > threshold:
        # No overlap, append the new action.
        return incoming_action, incoming_ts

    interpolate_num = (-ts_offset + threshold) // dt + 1
    # del action_ts[:-interpolate_num]
    # del action[:-interpolate_num]

    # for i in range(interpolate_num):
    #     # Interpolate the action and timestamp  between new and old action.
    #     incoming_action[i] = action[-interpolate_num+i] + (1 - alpha) * incoming_action[i]
    #     incoming_ts[i] = int(alpha * action_ts[-interpolate_num+i] + (1 - alpha) * incoming_ts[i])
    incoming_action[:interpolate_num] = (
        alpha * action[-interpolate_num:]
        + (1 - alpha) * incoming_action[:interpolate_num]
    )
    incoming_ts[:interpolate_num] = (
        alpha * action_ts[-interpolate_num:]
        + (1 - alpha) * incoming_ts[:interpolate_num]
    )
    return incoming_action, incoming_ts

# class RobotActionBuffer:
#     def __init__(self, interpolation_num: int):
#         self.action_buffer = deque([])
#         self.interpolation_num = interpolation_num


# class DualArmActionBuffer:
#     def __init__(self, interpolation_num: int):
#         self.action_buffer = deque([])
#         self.interpolation_num = interpolation_num


class SingleActionBuffer:
    def __init__(
        self,
        # action_steps: int,
        # action_dim: int,
        interpolation_num: int,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer = deque([])
        self.interpolation_num = interpolation_num
        # self.action_ts = np.zeros(action_horizon)

    @property
    def replanning_needed(self):
        return len(self.action_buffer) == 0

    def update_action(self, action, current_pose=None):
        # assert action.shape[-1] == current_pose[-1] + 1
        assert (
            len(self.action_buffer) == 0
        )  # For this method we don't implement planning in advance.
        action_interpolated = interpolate_action_with_gripper(
            action=action, interpolation_num=self.interpolation_num
        )
        self.action_buffer.extend(action_interpolated)

    def pop(self):
        if len(self.action_buffer) == 0:
            return None
        return self.action_buffer.popleft()

    def reset(self):
        self.action_buffer.clear()


class SingleActionBufferJoint:
    def __init__(
        self,
        # action_steps: int,
        # action_dim: int,
        interpolation_num: int,
        smoothing_added: bool = False,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer = deque([])
        self.interpolation_num = interpolation_num
        # self.action_ts = np.zeros(action_horizon)
        self.smoothing_added = smoothing_added

    @property
    def replanning_needed(self):
        return len(self.action_buffer) == 0

    def update_action(self, action, current_pose=None):
        # assert action.shape[-1] == current_pose[-1] + 1
        assert (
            len(self.action_buffer) == 0
        )  # For this method we don't implement planning in advance.
        if self.smoothing_added:
            print(f"[SingleActionBufferJoint] Smoothing added: {self.smoothing_added}")
            action_interpolated = interpolate_smoothing_joint_angles_with_gripper(
                action_joint_angles=action,
                interpolation_num=self.interpolation_num,
                window_length=101,
                poly_order=2,
            )
        else:
            action_interpolated = interpolate_joint_angles_with_gripper(
                action_joint_angles=action, interpolation_num=self.interpolation_num
            )
        self.action_buffer.extend(action_interpolated)

    def pop(self):
        if len(self.action_buffer) == 0:
            return None
        return self.action_buffer.popleft()

    def reset(self):
        self.action_buffer.clear()


class DualActionBufferJoint:
    def __init__(self, interpolation_num: int, smoothing_added: bool = False):
        self.action_buffer_left = SingleActionBufferJoint(
            interpolation_num, smoothing_added
        )
        self.action_buffer_right = SingleActionBufferJoint(
            interpolation_num, smoothing_added
        )

    @property
    def replanning_needed(self):
        return (
            self.action_buffer_left.replanning_needed
            and self.action_buffer_right.replanning_needed
        )

    def update_action(self, action, current_pose=None):
        self.action_buffer_left.update_action(action[..., :8])
        self.action_buffer_right.update_action(action[..., 8:])

    def pop(self):
        if (
            len(self.action_buffer_left.action_buffer) == 0
            or len(self.action_buffer_right.action_buffer) == 0
        ):
            return None
        action_left = self.action_buffer_left.pop()
        action_right = self.action_buffer_right.pop()
        return np.concatenate([action_left, action_right], axis=-1)

    def reset(self):
        self.action_buffer_left.reset()
        self.action_buffer_right.reset()


class DualActionBuffer:
    def __init__(
        self,
        # action_steps: int,
        # action_dim: int,
        interpolation_num: int,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer_left = SingleActionBuffer(interpolation_num)
        self.action_buffer_right = SingleActionBuffer(interpolation_num)

        # self.action_ts = np.zeros(action_horizon)

    @property
    def replanning_needed(self):
        return (
            self.action_buffer_left.replanning_needed
            and self.action_buffer_right.replanning_needed
        )

    def update_action(self, action, current_pose=None):
        # assert action.shape[-1] == current_pose[-1] + 1
        assert (
            len(self.action_buffer_left.action_buffer) == 0
            and len(self.action_buffer_right.action_buffer) == 0
        )
        # For this method we don't implement planning in advance.
        self.action_buffer_left.update_action(action[..., :7])
        self.action_buffer_right.update_action(action[..., 7:])

    def pop(self):
        if (
            len(self.action_buffer_left.action_buffer) == 0
            or len(self.action_buffer_right.action_buffer) == 0
        ):
            return None
        action_left = self.action_buffer_left.pop()
        action_right = self.action_buffer_right.pop()
        return np.concatenate([action_left, action_right], axis=-1)

    def reset(self):
        self.action_buffer_left.reset()
        self.action_buffer_right.reset()


class SingleActionAsyncBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        replan_threshold: int = 0,
        action_exec_offset: int = 0,
        interpolate_safe_redundancy: int = 0,
    ):
        """Async action buffer.
        Trigger replanning when the action buffer falls below a certain threshold.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer = deque([])

        self.interpolation_ratio = (
            control_fps / sample_fps
        )  # interpolation num per step.
        self.replan_threshold = replan_threshold  # replan thres after interpolation.
        self.action_exec_offset = action_exec_offset  # TODO
        self.interpolate_safe_redundancy = interpolate_safe_redundancy

        self.lock = threading.Lock()
        print(
            f"!!Interpolation ratio: {self.interpolation_ratio}, Replan threshold: {self.replan_threshold}, Action exec offset: {self.action_exec_offset}, Interpolate safe redundancy: {self.interpolate_safe_redundancy}"
        )
        # self.action_ts = np.zeros(action_horizon)

    @property
    def replanning_needed(self):
        return len(self.action_buffer) <= self.replan_threshold

    def update_action(self, action, current_pose=None):
        """
        Two scenarios:
        1. The action buffer is empty - [current_pose, action]
        2. The action buffer is not empty - [action_buffer[-1], action]

        Args:
            - action: (action_length, action_dim)
            - current_pose: (pose_dim, ), action_dim = pose_dim + 1(gripper)
        """

        # assert action.shape[-1] == current_pose[-1] + 1
        # Apply action exec offset.
        def update_function_thread(action, current_pose):  # Removed self parameter
            if len(self.action_buffer) == 0:
                # Empty buffer, append current pose to the beginning of the action.
                # first_gripper_action = action[0, [-1]] # (1, )
                # current_action = np.concatenate([current_pose, first_gripper_action], axis=0)  # (action_dim, )
                action = action
            else:
                action = action[self.action_exec_offset :, ...]
                new_action_gripper = action[0, -1]  # (1, )
                last_action = self.action_buffer[-1][
                    np.newaxis, ...
                ]  # (1, action_length, action_dim)
                last_action[0, -1] = new_action_gripper
                # print(f"!!Last action: {last_action}")
                action = np.concatenate(
                    [last_action, action], axis=0
                )  # (action_length + action_length, action_dim)
                # print("action_to_interpolate: ", action.shape)
            action_length = action.shape[0]
            action_interpolated = interpolate_action_with_gripper(
                action=action,
                interpolation_num=int(self.interpolation_ratio * action_length)
                + self.interpolate_safe_redundancy,
            )
            # print(f"!!Action length: {action_length}, Action interpolated: {len(action_interpolated)}")
            with self.lock:
                self.action_buffer.extend(action_interpolated)

        # Create and start thread with proper arguments
        thread = threading.Thread(
            target=update_function_thread, args=(action, current_pose)
        )
        thread.start()

    def pop(self):
        with self.lock:
            if len(self.action_buffer) == 0:
                return None
            return self.action_buffer.popleft()

    def reset(self):
        with self.lock:
            self.action_buffer.clear()


class DualActionAsyncBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        replan_threshold: int = 0,
        action_exec_offset: int = 0,
        interpolate_safe_redundancy: int = 0,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer_left = SingleActionAsyncBuffer(
            sample_fps=sample_fps,
            control_fps=control_fps,
            replan_threshold=replan_threshold,
            action_exec_offset=action_exec_offset,
            interpolate_safe_redundancy=interpolate_safe_redundancy,
        )
        self.action_buffer_right = SingleActionAsyncBuffer(
            sample_fps=sample_fps,
            control_fps=control_fps,
            replan_threshold=replan_threshold,
            action_exec_offset=action_exec_offset,
            interpolate_safe_redundancy=interpolate_safe_redundancy,
        )

        # self.action_ts = np.zeros(action_horizon)

    @property
    def replanning_needed(self):
        return (
            self.action_buffer_left.replanning_needed
            and self.action_buffer_right.replanning_needed
        )

    def update_action(self, action, current_pose=None):
        # assert action.shape[-1] == current_pose[-1] + 1
        # assert len(self.action_buffer_left.action_buffer) == 0 \
        #     and len(self.action_buffer_right.action_buffer) == 0
        # For this method we don't implement planning in advance.
        self.action_buffer_left.update_action(action[..., :7])
        self.action_buffer_right.update_action(action[..., 7:])

    def pop(self):
        if (
            len(self.action_buffer_left.action_buffer) == 0
            or len(self.action_buffer_right.action_buffer) == 0
        ):
            return None
        action_left = self.action_buffer_left.pop()
        action_right = self.action_buffer_right.pop()
        return np.concatenate([action_left, action_right], axis=-1)

    def reset(self):
        self.action_buffer_left.reset()
        self.action_buffer_right.reset()


# class ActionStampedBuffer:
#     """
#     Ring Buffer for single observation with fixed frequency sampling
#     TODO(siyuan): support relative action setting.
#     """

#     def __init__(
#         self,
#         # action_length: int,
#         sample_frequency=15.0,
#         action_exec_frequency=200.0,
#         action_horizon=16,
#         inference_frequency=10.0,
#         action_dim=7,  # 7 or 14
#         null_action=None,
#         nanosecond=False,
#         # sample_frequency: float,
#         # interpolate_ratio: float= 14,
#         # inference_ratio: float= 1.5,
#         # action_exec_latency: int =0,
#         # nanosecond: bool = False
#     ):
#         """_summary_

#         Args:
#             sample_frequency (float): sampling frequency of the action buffer.
#             interpolate_ratio (float): CONTROL_FREQ // SAMPLE_FREQ.
#             inference_ratio (float): SAMPLE_FREQ // INFERENCE_FREQ.
#             action_exec_latency (int): action execution latency in nanosecond which will be used when selecting stamped action.
#             nanosecond (bool): whether to use nanosecond.
#         """
#         # buffer output from policy model. This will
#         self.action_buffer = None
#         # buffer timestamps for each predicted action step.
#         self.action_ts = None
#         # buffer for interpolated actions that will be executed.
#         self.action_interpolated_buffer = deque([])
#         # max length of predicted action that will be executed;
#         # actual length may be less than this due to inference latency to observation tiemstamp.
#         # self.max_sample_len = action_length
#         self.action_pointer = 0
#         self.dt = (
#             1 / sample_frequency if nanosecond else int(1 / sample_frequency * 1e9)
#         )
#         self.action_exec_latency = action_exec_latency
#         self.interpolate_ratio = action_exec_frequency / sample_frequency
#         self.inference_ratio = sample
#         self.replanning_thres = 0  # set during interpolating new action. If None: Replanning done but old action is still executing.
#         # self.last_action = np.identity(4, dtype=np.float32) # Record the last action popped for the case when waiting for new action. Init as identity matrix.

#     @property
#     def valid_count(self):
#         return len(self.action_interpolated_buffer)

#     @property
#     def replanning_needed(self):
#         return (
#             self.replanning_thres is not None
#             and self.valid_count <= self.replanning_thres
#         )

#     def update_action_pred(self, action, timestamp):
#         """This function is called when length of action interpolated buffer falls below a certain threshold.
#         Update the action buffer and discard old actions.
#         Note: This assumes all of the previous action sequence are interpoloated as a whole - will not be replanned.

#         Args:
#             action (_type_): (Ta, 4, 4)
#             timestamp (_type_): (Ta)
#         """
#         # action_list = list(action)
#         # ts_list = list(timestamp)
#         if self.action_buffer is None:
#             self.action_buffer = action
#             self.action_ts = timestamp
#             return True
#         else:
#             self.action_buffer, self.action_ts = (
#                 update_action_stamped_with_interpolation(
#                     self.action_buffer,
#                     self.action_ts,
#                     action,
#                     timestamp,
#                     self.dt,
#                     alpha=1.0,
#                 )
#             )
#             return True

#     def append_action(self, action, timestamp):
#         """Append the new action to the buffer.

#         Args:
#             action (_type_): (Ta, 4, 4)
#             timestamp (_type_): (Ta)
#         """
#         action_list = list(action)
#         ts_list = list(timestamp)
#         if len(self.action_buffer) == 0:
#             self.action_buffer.extend(action_list)
#             self.action_ts.extend(ts_list)
#             self.action_pointer = 0
#             return True
#         else:
#             append_action_stamped_with_interpolation(
#                 self.action_buffer,
#                 self.action_ts,
#                 action_list,
#                 ts_list,
#                 self.dt,
#                 alpha=1.0,
#             )
#             return True

#     def pop(self, curr_time=None, last_action=None):
#         """
#         Pop with actions; manage action exec buffer.

#         Args:
#             curr_time (_type_, optional): int, ROS timestamp.
#             prev_action (_type_, optional): (4, 4), Previously executed action.
#         """
#         # Current aciton buffer is empty.
#         if len(self.action_interpolated_buffer) == 0:
#             if self.replanning_thres is None:
#                 # New policy have been replanned at lower freq , eg. 15hz,
#                 # need to be interpolated to higher control freq, eg. 200hz.
#                 assert (
#                     curr_time is not None
#                 ), "Timestamp must be provided when buffer is empty."
#                 # 1. select starting point and interpolate new action.
#                 # Criteria: exec actions w/ newer timestamp than current time.
#                 is_new = self.action_ts + self.dt > (
#                     curr_time + self.action_exec_latency
#                 )
#                 valid_count = np.sum(is_new)
#                 if valid_count == 0:
#                     # print(self.action_ts, curr_time)e
#                     # rence latency is tooo high, need to replan.
#                     self.replanning_thres = 1000000
#                     # No new action, return the last action.
#                     print(
#                         f"[Action buffer] No valid stamped action at {curr_time}. Replanning needed."
#                     )
#                     return None

#                 # Append starting action.
#                 new_valid_action = self.action_buffer[is_new]  # (N, 4, 4)
#                 action_to_interpolate = np.concatenate(
#                     [last_action[np.newaxis, :, :], self.action_buffer[is_new]], axis=0
#                 )
#                 # action_timestamps = self.action_ts[is_new]

#                 # Interpolate the new action.
#                 self.action_interpolated_buffer = deque(
#                     interpolate_action(
#                         action=action_to_interpolate,
#                         interpolation_num=int(
#                             self.interpolate_ratio * (valid_count + 1)
#                         ),
#                     )
#                 )
#                 # 2. Load the new action to the current buffer.
#                 # self.load_new_action_interpolated()
#                 # 3. Set replanning thres. When replanning thres is set
#                 self.replanning_thres = int(
#                     self.inference_ratio * self.interpolate_ratio
#                 )
#                 # print(f"[action buffer]: valid_count {valid_count}, action exec: {len(self.action_interpolated_buffer)}")
#             else:
#                 # New policy not come yet, wait for new action.

#                 return None  # Return the last action when waiting for new action.
#         # Buffer not empty, pop previous.
#         pop_action = self.action_interpolated_buffer.popleft()
#         return pop_action

#     # ==================== For future use ====================
#     def interpolate_next_action_seq(self, cur_pose, curr_time):
#         """
#         Interpolate the action with the current action.
#         """
#         raise NotImplementedError("Not implemented yet.")

#     def inpterpolate_next_action(self, cur_pose):
#         # TODO: Implement the interpolation between the current action and the next action.
#         raise NotImplementedError("Not implemented yet.")

#     def load_new_action_interpolated(self):
#         """
#         [NOT IN USE] Load the new action to the current buffer.
#         For the case when interpolation is done offline after policy inference. Not implemented yet.
#         """
#         assert len(self.action_interpolated_buffer_next) > 0, "Next buffer is empty."
#         assert len(self.action_interpolated_buffer) == 0, "Current buffer is not empty."
#         self.action_interpolated_buffer.extend(self.action_interpolated_buffer_next)
#         self.action_interpolated_buffer_next.clear()

#     # def load_new_action_stamped_interpolated(self):
#     #     """
#     #     Load the new action to the current buffer, with timestamp selection.
#     #     """
#     #     assert len(self.action_interpolated_buffer_next) > 0, "Next buffer is empty."
#     #     assert len(self.action_interpolated_buffer) == 0, "Current buffer is not empty."
#     #     self.action_interpolated_buffer.extend(self.action_interpolated_buffer_next)
#     #     self.action_interpolated_buffer_next.clear()


class RTCSingleBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,  # Interpolation ratio = control_fps / sample_fps
        control_fps: float = 200.0,
        d: int = 5,  # Set an initial inference delay steps, actual delay time = inference_delay / sample_fps
        s: int = 10,  # minimum action chunk steps to be executed.
        update_delay: bool = False,  # Update the inference delay dynamically.
        max_delay_queue_length: int = 10,
        interpolate_safe_redundancy: int = 0,
    ):
        # Action queue for the current chunk.
        self.action_buffer = deque([])
        self.lock = threading.Lock()
        self.sample_fps = sample_fps
        self.control_fps = control_fps
        self.interpolation_ratio = control_fps / sample_fps
        self.interpolate_safe_redundancy = interpolate_safe_redundancy

        # RTC related parameters.
        self.d = d
        self.s = s
        self.action_executed = np.inf

        self.past_action_chunk = None

        # Update delay dynamically.
        self.update_delay = update_delay
        if self.update_delay:
            self.delay_queue = deque([self.d], maxlen=max_delay_queue_length)
            self.replan_start_time = None

    @property
    def replanning_needed(self):
        """ """
        if self.action_executed > (self.s - 1) * self.interpolation_ratio:
            # Have executed minimum number of action steps, trigger replanning.
            if self.past_action_chunk is not None:
                return True, self.past_action_chunk[self.s :], self.d
            else:
                return True, None, self.d
        else:
            return False, None, None

    def update_inference_delay(self):
        if self.replan_start_time is not None:
            this_delay = (
                floor((time.time() - self.replan_start_time) * self.sample_fps) + 1
            )
            self.delay_queue.append(this_delay)
            self.d = np.max(self.delay_queue)
            print(f"!!Updated inference delay: {self.d}")

    def update_action(self, action: np.ndarray, current_pose: np.ndarray):
        """
        Two scenarios:
        1. The action buffer is empty - [current_pose, action]
        2. The action buffer is not empty - [action_buffer[-1], action]

        Args:
            - action: (action_length, action_dim)
            - current_pose: (pose_dim, ), action_dim = pose_dim + 1(gripper)
        """
        if self.update_delay:
            self.update_inference_delay()

        # assert action.shape[-1] == current_pose[-1] + 1
        # Apply action exec offset.
        self.past_action_chunk = action.copy()

        def update_function_thread(action, current_pose):  # Removed self parameter
            if len(self.action_buffer) == 0:
                # Empty buffer, append current pose to the beginning of the action.
                # first_gripper_action = action[0, [-1]] # (1, )
                # current_action = np.concatenate([current_pose, first_gripper_action], axis=0)  # (action_dim, )
                action = action
            else:
                action = action[self.d :, ...]
                # new_action_gripper = action[0, -1]  # (1, )
                # last_action = self.action_buffer[-1][
                #     np.newaxis, ...
                # ]  # (1, action_length, action_dim)
                # last_action[0, -1] = new_action_gripper
                # # print(f"!!Last action: {last_action}")
                # action = np.concatenate(
                #     [last_action, action], axis=0
                # )  # (action_length + action_length, action_dim)
                # print("action_to_interpolate: ", action.shape)
            action_length = action.shape[0]
            action_interpolated = interpolate_action_with_gripper(
                action=action,
                interpolation_num=int(self.interpolation_ratio * action_length)
                + self.interpolate_safe_redundancy,
            )  # array of (action_length, action_dim)
            # print(f"!!Action length: {action_length}, Action interpolated: {len(action_interpolated)}")
            with self.lock:
                self.action_buffer.clear()
                self.action_buffer.extend(action_interpolated)
                # make action interpolated as the new action buffer.
                # self.action_buffer = action_interpolated  # as deque
                self.action_executed = self.d  # Assume first d actions are executed.

        # Create and start thread with proper arguments
        thread = threading.Thread(
            target=update_function_thread, args=(action, current_pose)
        )
        thread.start()

    def pop(self):
        with self.lock:
            if len(self.action_buffer) == 0:
                return None
            self.action_executed += 1
            return self.action_buffer.popleft()

    def reset(self):
        with self.lock:
            self.action_buffer.clear()


class RTCDualBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,  # Interpolation ratio = control_fps / sample_fps
        control_fps: float = 200.0,
        d: int = 5,  # Set an initial inference delay steps, actual delay time = inference_delay / sample_fps
        s: int = 10,  # minimum action chunk steps to be executed.
        update_delay: bool = False,  # Update the inference delay dynamically.
        max_delay_queue_length: int = 10,
        interpolate_safe_redundancy: int = 0,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_steps (int): Number of action to be executed, e.g. 8
            action_dim (int): dimension of the action
            interpolation_num (int): Interpolate to this number of action.
        """
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer_left = RTCSingleBuffer(
            sample_fps=sample_fps,
            control_fps=control_fps,
            d=d,
            s=s,
            update_delay=update_delay,
            max_delay_queue_length=max_delay_queue_length,
            interpolate_safe_redundancy=interpolate_safe_redundancy,
        )
        self.action_buffer_right = RTCSingleBuffer(
            sample_fps=sample_fps,
            control_fps=control_fps,
            d=d,
            s=s,
            update_delay=update_delay,
            max_delay_queue_length=max_delay_queue_length,
            interpolate_safe_redundancy=interpolate_safe_redundancy,
        )

        # self.action_ts = np.zeros(action_horizon)

    @property
    def replanning_needed(self):
        # We assume that the left and right buffer are synced, hence only check the left buffer.
        replanning_needed_left, action_chunk_left, delay_left = (
            self.action_buffer_left.replanning_needed
        )
        _, action_chunk_right, _ = self.action_buffer_right.replanning_needed
        return replanning_needed_left, action_chunk_left, action_chunk_right, delay_left

    def update_action(self, action, current_pose=None):
        # assert action.shape[-1] == current_pose[-1] + 1
        # assert len(self.action_buffer_left.action_buffer) == 0 \
        #     and len(self.action_buffer_right.action_buffer) == 0
        # For this method we don't implement planning in advance.
        self.action_buffer_left.update_action(action[..., :7], current_pose)
        self.action_buffer_right.update_action(action[..., 7:], current_pose)

    def pop(self):
        if (
            len(self.action_buffer_left.action_buffer) == 0
            or len(self.action_buffer_right.action_buffer) == 0
        ):
            return None
        action_left = self.action_buffer_left.pop()
        action_right = self.action_buffer_right.pop()
        return np.concatenate([action_left, action_right], axis=-1)

    def reset(self):
        self.action_buffer_left.reset()
        self.action_buffer_right.reset()


# ==================== Single Action LiPo Buffer ====================
class SingleActionLiPoBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        replan_threshold: int = 0,
        action_exec_offset: int = 0,
        interpolate_safe_redundancy: int = 0,
        # LiPo parameters
        chunk_size: int = 100,
        blending_horizon: int = 10,
        action_dim: int = 7,
        len_time_delay: int = 3,
        dt: float = 0.0333,
        epsilon_blending: float = 0.02,
        epsilon_path: float = 0.003,
        solver: str = "CLARABEL",
    ):
        """Async action buffer with LiPo optimization.
        Trigger replanning when the action buffer falls below a certain threshold.

        Args:
            sample_fps: Sampling frequency
            control_fps: Control frequency
            replan_threshold: Replanning threshold
            action_exec_offset: Action execution offset
            interpolate_safe_redundancy: Safe redundancy for interpolation
            chunk_size: LiPo chunk size for optimization
            blending_horizon: LiPo blending horizon
            action_dim: Action dimension
            len_time_delay: Time delay length for LiPo
            dt: Time step for LiPo
            epsilon_blending: Epsilon for blending in LiPo
            epsilon_path: Epsilon for path in LiPo
            solver: Solver for LiPo optimization
        """
        self.action_buffer = deque([])

        self.interpolation_ratio = (
            control_fps / sample_fps
        )  # interpolation num per step.
        self.replan_threshold = replan_threshold  # replan thres after interpolation.
        self.action_exec_offset = action_exec_offset  # TODO
        self.interpolate_safe_redundancy = interpolate_safe_redundancy

        # LiPo parameters
        self.chunk_size = chunk_size
        self.blending_horizon = blending_horizon
        self.action_dim = action_dim
        self.len_time_delay = len_time_delay
        self.dt = dt
        self.epsilon_blending = epsilon_blending
        self.epsilon_path = epsilon_path
        self.solver = solver

        # Initialize LiPo optimizer
        self.lipo = ActionLiPo(
            solver=solver,
            chunk_size=chunk_size,
            blending_horizon=blending_horizon,
            action_dim=action_dim,
            len_time_delay=len_time_delay,
            dt=dt,
            epsilon_blending=epsilon_blending,
            epsilon_path=epsilon_path
        )

        # Store previous actions for blending
        self.prev_actions = None
        self.prev_actions_len = 0

        self.lock = threading.Lock()
        print(
            f"!!Interpolation ratio: {self.interpolation_ratio}, Replan threshold: {self.replan_threshold}, "
            f"Action exec offset: {self.action_exec_offset}, Interpolate safe redundancy: {self.interpolate_safe_redundancy}"
        )
        print(
            f"!!LiPo - Chunk size: {chunk_size}, Blending horizon: {blending_horizon}, "
            f"Action dim: {action_dim}, Time delay: {len_time_delay}, DT: {dt}, "
            f"Epsilon blending: {epsilon_blending}, Epsilon path: {epsilon_path}"
        )

    @property
    def replanning_needed(self):
        return len(self.action_buffer) <= self.replan_threshold

    def update_action(self, action, current_pose=None):
        """
        Update action with LiPo optimization.
        Two scenarios:
        1. The action buffer is empty - [current_pose, action]
        2. The action buffer is not empty - [action_buffer[-1], action]

        Args:
            - action: (action_length, action_dim)
            - current_pose: (pose_dim, ), action_dim = pose_dim + 1(gripper)
        """

        def update_function_thread(action, current_pose):
            if len(self.action_buffer) == 0:
                # Empty buffer, use action as is
                action_to_process = action
            else:
                # Apply action exec offset and concatenate with last action
                action_to_process = action[self.action_exec_offset:, ...]
                new_action_gripper = action_to_process[0, -1]  # (1, )
                last_action = self.action_buffer[-1][
                    np.newaxis, ...
                ]  # (1, action_length, action_dim)
                last_action[0, -1] = new_action_gripper
                action_to_process = np.concatenate(
                    [last_action, action_to_process], axis=0
                )  # (action_length + action_length, action_dim)

            # Ensure action_to_process has the correct length for LiPo
            if len(action_to_process) != self.chunk_size:
                if len(action_to_process) < self.chunk_size:
                    # Pad with the last action if too short
                    last_action_repeated = np.tile(action_to_process[-1:], (self.chunk_size - len(action_to_process), 1))
                    action_to_process = np.concatenate([action_to_process, last_action_repeated], axis=0)
                else:
                    # Truncate if too long
                    action_to_process = action_to_process[:self.chunk_size]

            # Apply LiPo optimization
            if self.prev_actions is not None and self.prev_actions_len > 0:
                # Use LiPo to optimize with blending
                optimized_actions, _ = self.lipo.solve(
                    action_to_process, 
                    self.prev_actions, 
                    self.prev_actions_len
                )
                if optimized_actions is not None:
                    action_to_process = optimized_actions
                else:
                    print("Warning: LiPo optimization failed, using original actions")
            else:
                # First time, no previous actions for blending
                optimized_actions, _ = self.lipo.solve(
                    action_to_process, 
                    np.array([]), 
                    0
                )
                if optimized_actions is not None:
                    action_to_process = optimized_actions
                else:
                    print("Warning: LiPo optimization failed, using original actions")

            # Store current actions for next blending
            self.prev_actions = action_to_process.copy()
            self.prev_actions_len = min(len(action_to_process), self.blending_horizon)

            # Interpolate the optimized actions
            action_length = action_to_process.shape[0]
            action_interpolated = interpolate_action_with_gripper(
                action=action_to_process,
                interpolation_num=int(self.interpolation_ratio * action_length)
                + self.interpolate_safe_redundancy,
            )
            
            with self.lock:
                self.action_buffer.extend(action_interpolated)

        # Create and start thread with proper arguments
        thread = threading.Thread(
            target=update_function_thread, args=(action, current_pose)
        )
        thread.start()

    def pop(self):
        with self.lock:
            if len(self.action_buffer) == 0:
                return None
            return self.action_buffer.popleft()

    def reset(self):
        with self.lock:
            self.action_buffer.clear()
            self.prev_actions = None
            self.prev_actions_len = 0
            self.lipo.reset_log()

    def get_lipo_log(self):
        """Get LiPo optimization logs"""
        return self.lipo.get_log()

    def print_lipo_times(self):
        """Print LiPo optimization timing statistics"""
        self.lipo.print_solved_times()


# ==================== Dual Action LiPo Buffer ====================
class DualActionLiPoBuffer:
    def __init__(
        self,
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        replan_threshold: int = 0,
        action_exec_offset: int = 0,
        interpolate_safe_redundancy: int = 0,
        # LiPo parameters
        chunk_size: int = 100,
        blending_horizon: int = 10,
        action_dim: int = 7,  # Per arm action dimension
        len_time_delay: int = 3,
        dt: float = 0.0333,
        epsilon_blending: float = 0.02,
        epsilon_path: float = 0.003,
        solver: str = "CLARABEL",
    ):
        """Dual arm action buffer with LiPo optimization.
        Send replanning trigger when the action buffer is empty.

        Args:
            sample_fps: Sampling frequency
            control_fps: Control frequency
            replan_threshold: Replanning threshold
            action_exec_offset: Action execution offset
            interpolate_safe_redundancy: Safe redundancy for interpolation
            chunk_size: LiPo chunk size for optimization
            blending_horizon: LiPo blending horizon
            action_dim: Action dimension per arm
            len_time_delay: Time delay length for LiPo
            dt: Time step for LiPo
            epsilon_blending: Epsilon for blending in LiPo
            epsilon_path: Epsilon for path in LiPo
            solver: Solver for LiPo optimization
        """
        # Initialize LiPo optimizers for left and right arms
        self.lipo_left = ActionLiPo(
            solver=solver,
            chunk_size=chunk_size,
            blending_horizon=blending_horizon,
            action_dim=action_dim,
            len_time_delay=len_time_delay,
            dt=dt,
            epsilon_blending=epsilon_blending,
            epsilon_path=epsilon_path
        )
        
        self.lipo_right = ActionLiPo(
            solver=solver,
            chunk_size=chunk_size,
            blending_horizon=blending_horizon,
            action_dim=action_dim,
            len_time_delay=len_time_delay,
            dt=dt,
            epsilon_blending=epsilon_blending,
            epsilon_path=epsilon_path
        )

        # Store previous actions for blending
        self.prev_actions_left = None
        self.prev_actions_right = None
        self.prev_actions_len = 0

        # Initialize action buffers
        self.action_buffer_left = deque([])
        self.action_buffer_right = deque([])
        
        # Buffer parameters
        self.interpolation_ratio = control_fps / sample_fps
        self.replan_threshold = replan_threshold
        self.action_exec_offset = action_exec_offset
        self.interpolate_safe_redundancy = interpolate_safe_redundancy
        self.blending_horizon = blending_horizon
        self.chunk_size = chunk_size  # Add missing chunk_size attribute

        self.lock = threading.Lock()
        print(
            f"!!Dual LiPo - Interpolation ratio: {self.interpolation_ratio}, "
            f"Replan threshold: {self.replan_threshold}, Action exec offset: {self.action_exec_offset}, "
            f"Interpolate safe redundancy: {self.interpolate_safe_redundancy}"
        )
        print(
            f"!!Dual LiPo - Chunk size: {chunk_size}, Blending horizon: {blending_horizon}, "
            f"Action dim per arm: {action_dim}, Time delay: {len_time_delay}, DT: {dt}, "
            f"Epsilon blending: {epsilon_blending}, Epsilon path: {epsilon_path}"
        )

    @property
    def replanning_needed(self):
        return (
            len(self.action_buffer_left) <= self.replan_threshold
            and len(self.action_buffer_right) <= self.replan_threshold
        )

    def update_action(self, action, current_pose=None):
        """
        Update dual arm actions with LiPo optimization.
        
        Args:
            - action: (action_length, action_dim_total) where action_dim_total = left_dim + right_dim
            - current_pose: (pose_dim, ), pose_dim = left_pose_dim + right_pose_dim
        """
        # Split action into left and right arm actions
        action_dim_per_arm = action.shape[-1] // 2
        action_left = action[..., :action_dim_per_arm]
        action_right = action[..., action_dim_per_arm:]

        def update_function_thread(action_left, action_right, current_pose):
            # Process left arm
            if len(self.action_buffer_left) == 0:
                action_left_to_process = action_left
            else:
                action_left_to_process = action_left[self.action_exec_offset:, ...]
                new_action_gripper_left = action_left_to_process[0, -1]
                last_action_left = self.action_buffer_left[-1][np.newaxis, ...]
                last_action_left[0, -1] = new_action_gripper_left
                action_left_to_process = np.concatenate([last_action_left, action_left_to_process], axis=0)

            # Process right arm
            if len(self.action_buffer_right) == 0:
                action_right_to_process = action_right
            else:
                action_right_to_process = action_right[self.action_exec_offset:, ...]
                new_action_gripper_right = action_right_to_process[0, -1]
                last_action_right = self.action_buffer_right[-1][np.newaxis, ...]
                last_action_right[0, -1] = new_action_gripper_right
                action_right_to_process = np.concatenate([last_action_right, action_right_to_process], axis=0)

            # Ensure actions have the correct length for LiPo
            if len(action_left_to_process) != self.chunk_size:
                if len(action_left_to_process) < self.chunk_size:
                    # Pad with the last action if too short
                    last_action_repeated = np.tile(action_left_to_process[-1:], (self.chunk_size - len(action_left_to_process), 1))
                    action_left_to_process = np.concatenate([action_left_to_process, last_action_repeated], axis=0)
                else:
                    # Truncate if too long
                    action_left_to_process = action_left_to_process[:self.chunk_size]

            if len(action_right_to_process) != self.chunk_size:
                if len(action_right_to_process) < self.chunk_size:
                    # Pad with the last action if too short
                    last_action_repeated = np.tile(action_right_to_process[-1:], (self.chunk_size - len(action_right_to_process), 1))
                    action_right_to_process = np.concatenate([action_right_to_process, last_action_repeated], axis=0)
                else:
                    # Truncate if too long
                    action_right_to_process = action_right_to_process[:self.chunk_size]

            # Apply LiPo optimization for left arm
            if self.prev_actions_left is not None and self.prev_actions_len > 0:
                optimized_actions_left, _ = self.lipo_left.solve(
                    action_left_to_process, 
                    self.prev_actions_left, 
                    self.prev_actions_len
                )
                if optimized_actions_left is not None:
                    action_left_to_process = optimized_actions_left
                else:
                    print("Warning: LiPo optimization failed for left arm, using original actions")
            else:
                optimized_actions_left, _ = self.lipo_left.solve(
                    action_left_to_process, 
                    np.array([]), 
                    0
                )
                if optimized_actions_left is not None:
                    action_left_to_process = optimized_actions_left
                else:
                    print("Warning: LiPo optimization failed for left arm, using original actions")

            # Apply LiPo optimization for right arm
            if self.prev_actions_right is not None and self.prev_actions_len > 0:
                optimized_actions_right, _ = self.lipo_right.solve(
                    action_right_to_process, 
                    self.prev_actions_right, 
                    self.prev_actions_len
                )
                if optimized_actions_right is not None:
                    action_right_to_process = optimized_actions_right
                else:
                    print("Warning: LiPo optimization failed for right arm, using original actions")
            else:
                optimized_actions_right, _ = self.lipo_right.solve(
                    action_right_to_process, 
                    np.array([]), 
                    0
                )
                if optimized_actions_right is not None:
                    action_right_to_process = optimized_actions_right
                else:
                    print("Warning: LiPo optimization failed for right arm, using original actions")

            # Store current actions for next blending
            self.prev_actions_left = action_left_to_process.copy()
            self.prev_actions_right = action_right_to_process.copy()
            self.prev_actions_len = min(len(action_left_to_process), self.blending_horizon)

            # Interpolate the optimized actions
            action_length_left = action_left_to_process.shape[0]
            action_length_right = action_right_to_process.shape[0]
            
            action_interpolated_left = interpolate_action_with_gripper(
                action=action_left_to_process,
                interpolation_num=int(self.interpolation_ratio * action_length_left)
                + self.interpolate_safe_redundancy,
            )
            
            action_interpolated_right = interpolate_action_with_gripper(
                action=action_right_to_process,
                interpolation_num=int(self.interpolation_ratio * action_length_right)
                + self.interpolate_safe_redundancy,
            )
            
            with self.lock:
                self.action_buffer_left.extend(action_interpolated_left)
                self.action_buffer_right.extend(action_interpolated_right)

        # Create and start thread with proper arguments
        thread = threading.Thread(
            target=update_function_thread, args=(action_left, action_right, current_pose)
        )
        thread.start()

    def pop(self):
        with self.lock:
            if (
                len(self.action_buffer_left) == 0
                or len(self.action_buffer_right) == 0
            ):
                return None
            action_left = self.action_buffer_left.popleft()
            action_right = self.action_buffer_right.popleft()
            return np.concatenate([action_left, action_right], axis=-1)

    def reset(self):
        with self.lock:
            self.action_buffer_left.clear()
            self.action_buffer_right.clear()
            self.prev_actions_left = None
            self.prev_actions_right = None
            self.prev_actions_len = 0
            self.lipo_left.reset_log()
            self.lipo_right.reset_log()

    def get_lipo_log(self):
        """Get LiPo optimization logs for both arms"""
        return {
            'left': self.lipo_left.get_log(),
            'right': self.lipo_right.get_log()
        }

    def print_lipo_times(self):
        """Print LiPo optimization timing statistics for both arms"""
        print("Left arm LiPo statistics:")
        self.lipo_left.print_solved_times()
        print("Right arm LiPo statistics:")
        self.lipo_right.print_solved_times()
    
    
            
        