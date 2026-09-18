'''
Author: Si-Yuan Huang
Date: 2024-12-17 22:47:46
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-06 17:33:58
FilePath: /rndcode/projects/robot_policy_deploy/common/action_buffers_w_interpolation_v3.py
Description:
TODO: This is for v3 deployment code. A alternative design for the action buffer.
- A second version with the action interpolation handling.
- But this might be also handled inside of the policy, without the need of creating
    an action instance for multiple times. This can also make policy inference more unblocking 
    for the action buffer control loop.
'''

import time
import threading
import numpy as np
from math import floor, ceil
from typing import Dict, Any
from collections import deque
from abc import ABC, abstractmethod
from robot_common.data_types import (
    ActionType,
    PoseControlRepr,
)
from robot_common.data_structs import (
    PolicyFeatureMeta,
    get_action_cls,
)
from robot_common.utils.action_util import (
    interpolate_action_with_gripper,
    # interpolate_joint_angles_with_gripper,
    # interpolate_smoothing_joint_angles_with_gripper,
)


class ActionBuffer(ABC):
    @property
    @abstractmethod
    def is_empty(self) -> bool:
        pass

    @property
    @abstractmethod
    def replanning_needed(self) -> bool:
        pass

    @abstractmethod
    def update_action(self, action: np.ndarray):
        pass
    
    @abstractmethod
    def pop(self) -> np.ndarray:
        pass

    @abstractmethod
    def reset(self):
        pass


class SingleActionBuffer(ActionBuffer):
    """
    Buffer for a single action.
    """
    def __init__(
        self,
        action_type: ActionType,
        rep: PoseControlRepr | str | None = None,
        rep_kwargs: Dict[str, Any] = {},
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        interpolate_redundancy: int = 0,
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.

        Args:
            action_type (ActionType): Type of the action, being pose control, joint control, etc.
            rep (PoseControlRepr | str | None, optional): Representation of the action. Defaults to None.
            rep_kwargs (Dict[str, Any], optional): Keyword arguments for the representation. Defaults to {}.
            sample_fps (float, optional): FPS for the raw action prediction from the policy.
            control_fps (float, optional): FPS for the control signal. Defaults to 200.0.
            interpolate_redundancy (int, optional): Add some redundancy to the interpolated action steps. Defaults to 0.
        """
        super().__init__()
        self.action_buffer = deque([])
        self.interpolation_num = ceil(control_fps / sample_fps) + interpolate_redundancy
        self.action_cls = get_action_cls(action_type)
        self.rep_kwargs = {
            "from_rep": rep,
            **rep_kwargs,
        }  # HACK: This is very hacky. Need to unify rep and rep_kwargs, maybe a dataclass?

    @property
    def is_empty(self):
        return len(self.action_buffer) == 0

    @property
    def replanning_needed(self):
        return len(self.action_buffer) == 0

    def update_action(
        self,
        action: np.ndarray,
    ):
        # assert action.shape[-1] == current_pose[-1] + 1
        action_instance = self.action_cls.from_rep(action, **self.rep_kwargs)
        action_interpolated = action_instance.interpolate(self.interpolation_num)
        self.action_buffer.extend(action_interpolated)

    def pop(self):
        if self.is_empty:
            return None
        else:
            return self.action_buffer.popleft()

    def reset(self):
        self.action_buffer.clear()


class MultiActionBuffer(ActionBuffer):
    """
    Compose buffers for different action types.
    """
    def __init__(
        self,
        action_meta: Dict[str, PolicyFeatureMeta],
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        interpolate_redundancy: int = 0,
    ):
        """
        Args:
            action_meta: Dict[str, PolicyFeatureMeta]: Usually `RobotConfig.actions`
            sample_fps (float, optional): FPS for the raw action prediction from the policy.
            control_fps (float, optional): FPS for the control signal. Defaults to 200.0.
            interpolate_redundancy (int, optional): Add some redundancy to the interpolated action steps. Defaults to 0.
        """
        super().__init__()
        self.action_buffers: Dict[str, SingleActionBuffer] = {}
        for action_name, this_action_meta in action_meta.items():
            action_type: ActionType = this_action_meta.dtype  # ActionType
            self.action_buffers[action_name] = SingleActionBuffer(
                action_type,
                this_action_meta.rep_kwargs,  # TODO: Replace with rep.
                sample_fps=sample_fps,
                control_fps=control_fps,
                interpolate_redundancy=interpolate_redundancy,
            )

    @property
    def is_empty(self):
        return next(iter(self.action_buffers.values())).is_empty

    @property
    def replanning_needed(self):
        """
        We have an assumption here that all the action buffers are synced.
        Hence, we only need to check if the first action buffer is empty.
        """
        return next(iter(self.action_buffers.values())).replanning_needed

    def pop(self) -> Dict[str, np.ndarray] | None:
        if self.is_empty:
            return None

        popped_actions = {}
        for action_name, action_buffer in self.action_buffers.items():
            action = action_buffer.pop()
            popped_actions[action_name] = action
        return popped_actions

    def reset(self):
        for action_buffer in self.action_buffers.values():
            action_buffer.reset()

    def update_action(
        self,
        action: Dict[str, np.ndarray],
    ):
        for action_name, action in action.items():
            if action_name not in self.action_buffers:
                print(f"!!Action name {action_name} not found in action buffers.")
                continue
            self.action_buffers[action_name].update_action(action)


class SingleActionAsyncBuffer(ActionBuffer):
    def __init__(
        self,
        action_type: ActionType,
        rep: PoseControlRepr | str | None = None,
        rep_kwargs: Dict[str, Any] = {},
        # Caluculates the interpolation num based on these.
        sample_fps: float = 15.0,
        control_fps: float = 200.0,
        replan_threshold: int = 0,
        inference_delay: int = 0,
        interpolate_redundancy: int = 0,
    ):
        """
        The interpolation num is calculated as:
        `interpolation_num = int(self.interpolation_ratio * action_length) + self.interpolate_redundancy`

        The replanning threshold logic is that when the action buffer contains `replan_threshold`
        number of interpolated action steps, we trigger replanning. Note that action buffer contains interpolated actions.

        The inference delay logic is that when the new action is received, we exclude the first

        Args:
            action_type (ActionType): Type of the action, being pose control, joint control, etc.
            rep (PoseControlRepr | str | None, optional): Representation of the action. Defaults to None.
            rep_kwargs (Dict[str, Any], optional): Keyword arguments for the representation. Defaults to {}.
            sample_fps (float, optional): FPS for the raw action prediction from the policy.
            control_fps (float, optional): FPS for the control signal. Defaults to 200.0.
            replan_threshold (int, optional): Number of action steps to be executed before replanning in interpolated action steps. Defaults to 0.
            inference_delay (int, optional): Number of action steps to be executed before replanning in raw action steps. Defaults to 0.
            interpolate_redundancy (int, optional): Add some redundancy to the interpolated action steps. Defaults to 0.
        """
        super().__init__()
        # self.action_dim = action_dim
        # self.action_steps = action_steps
        self.action_buffer = deque([])

        self.interpolation_ratio = control_fps / sample_fps  # interpolation num per step.
        self.replan_threshold = replan_threshold  # replan thres after interpolation.
        self.inference_delay = inference_delay  # Number of action steps to be executed before replanning in raw action steps.
        self.interpolate_redundancy = interpolate_redundancy  # Add some redundancy to the interpolated action steps.

        assert self.inference_delay <= self.replan_threshold / self.interpolation_ratio, \
            "Replan threshold should be no smaller than the inference delay."

        # Initialize the action class and representation.
        self.action_cls = get_action_cls(action_type)
        self.rep_kwargs = {
            "from_rep": rep,
            **rep_kwargs,
        }  # HACK: This is very hacky. Need to unify rep and rep_kwargs, maybe a dataclass?

        self.buffer_lock = threading.Lock()
        print(
            f"!!Interpolation ratio: {self.interpolation_ratio}, "
            f"Replan threshold: {self.replan_threshold}, "
            f"Inference delay: {self.inference_delay}, "
            f"Interpolate safe redundancy: {self.interpolate_redundancy}"
        )
        # self.action_ts = np.zeros(action_horizon)

    @property
    def is_empty(self):
        with self.buffer_lock:
            return len(self.action_buffer) == 0

    @property
    def replanning_needed(self):
        with self.buffer_lock:
            return len(self.action_buffer) <= self.replan_threshold

    def update_action(self, action: np.ndarray):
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
        def update_function_thread(action):  # Removed self parameter
            if len(self.action_buffer) == 0:
                # Empty buffer, append current pose to the beginning of the action.
                # first_gripper_action = action[0, [-1]] # (1, )
                # current_action = np.concatenate([current_pose, first_gripper_action], axis=0)  # (action_dim, )
                action = action
            else:
                action = action[self.inference_delay :, ...]
                # Append the last action to the beginning of the action.
                last_action = self.action_buffer[-1][
                    np.newaxis, ...
                ]  # (1, action_dim)
                action = np.concatenate(
                    [last_action, action], axis=0
                )  # (action_length + 1, action_dim)

            action_length = action.shape[0]
            interpolation_num = int(self.interpolation_ratio * action_length) + self.interpolate_redundancy
            action_instance = self.action_cls.from_rep(action, **self.rep_kwargs)
            action_interpolated = action_instance.interpolate(interpolation_num)
            with self.buffer_lock:
                self.action_buffer.extend(action_interpolated)

        # Create and start thread with proper arguments
        thread = threading.Thread(
            target=update_function_thread, args=(action, )
        )
        thread.start()

    def pop(self):
        with self.buffer_lock:
            if self.is_empty:
                return None
            return self.action_buffer.popleft()

    def reset(self):
        with self.buffer_lock:
            self.action_buffer.clear()


class MultiActionAsyncBuffer(ActionBuffer):
    """
    TODO: Implement this.
    """


class RTCSingleBuffer:
    """
    TODO: Implement this.
    """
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
        self.buffer_lock = threading.Lock()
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
            with self.buffer_lock:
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
        with self.buffer_lock:
            if len(self.action_buffer) == 0:
                return None
            self.action_executed += 1
            return self.action_buffer.popleft()

    def reset(self):
        with self.buffer_lock:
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
