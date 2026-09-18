'''
Author: Si-Yuan Huang
Date: 2024-12-17 22:47:46
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 19:54:40
FilePath: /rndcode/projects/robot_policy_deploy/common/action/action_buffers_v3.py
Description:
TODO: This is for v3 deployment code.
- Initialize the action buffer based on the registered setup name.
- The action interpolation is now handled inside of the policy.
- Without the need of creating multiple buffer variants, like `dual_action_buffer_node.py`.
'''

import numpy as np
from enum import Enum
from collections import deque
from abc import ABC, abstractmethod
from robot_common.data_structs import (
    DeployLatencyStats,
)
from dataclasses import dataclass
from typing import Dict, List, Tuple


class ActionBufferMode(str, Enum):
    EXTEND = "extend"
    REPLACE = "replace"
    LINEAR_INTERPOLATE = "linear_interpolate"
    LIPO = "lipo"


@dataclass
class DeployLatencyRunningStats(DeployLatencyStats):
    inference_delay_window: int = 0

    def __post_init__(self):
        if self.inference_delay_window > 0:
            # initialize the inference delay buffer.
            self.inference_delay_buffer = deque(
                [],
                maxlen=self.inference_delay_window
            )

    def update_inference_delay(self, latency: float):
        if self.inference_delay_window > 0:
            self.inference_delay_buffer.append(latency)
        else:
            self._inference_delay_in_steps = latency

    def update_inference_interval(self, interval: float):
        # if self.inference_delay_window > 0:
        #     self.inference_interval_buffer.append(interval)
        # else:
        self._inference_interval_in_steps = interval

    @property
    def inference_delay_in_steps(self) -> int:
        if self.inference_delay_window > 0 and len(self.inference_delay_buffer) > 0:
            return max(self.inference_delay_buffer)
        else:
            return self._inference_delay_in_steps

    def get_reduced_stats(self) -> DeployLatencyStats:
        return DeployLatencyStats(
            _inference_interval_in_steps=self.inference_interval_in_steps,
            _inference_delay_in_steps=self.inference_delay_in_steps,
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
        update_mode: ActionBufferMode,
        deployment_latency_preset: DeployLatencyStats,
        replan_threshold: int = -1,
        update_replan_threshold: bool = False,
        compute_stats: bool = False,
        abort_first_stats: bool = True  # usually the first inference delay is too high.
    ):
        """Naive action buffer for deployment.
        Send replanning trigger when the action buffer is empty.
        """
        super().__init__()
        self.action_buffer: deque[np.ndarray] = deque([])
        self.update_mode = update_mode
        self.compute_stats = compute_stats

        # the difference here is that the deployment_latency_preset is a fixed preset,
        # while the deployment_latency_stats is a dynamic stats based on actual deployment latency.
        self.deployment_latency_preset = deployment_latency_preset
        self.inference_latency_in_steps = 0  # d in RTC literature.
        self.inference_interval_in_steps = 0  # s in RTC literature.
        self.update_replan_threshold = update_replan_threshold

        self.num_updates = 0
        self.abort_first_stats = abort_first_stats

        if replan_threshold == -1:
            # Set replan threshold reset to the inference interval preset with some tolerance.
            # TODO: If we do not provide a preset there will be a problem.
            replan_threshold = int(self.deployment_latency_preset.inference_delay_in_steps * 1.1)

        self.replan_threshold = replan_threshold  # Number of action steps to be executed before replanning in interpolated action steps.
        if self.compute_stats:
            # This stats is needed by such algorithms as LIPO and linear fusion.
            self.deployment_latency_stats = DeployLatencyRunningStats(
                **self.deployment_latency_preset, 
                inference_delay_window=5,
            )

    def set_replan_threshold(self, steps, tol: float = 1.1):
        """
        Update the replan threshold based on the inference delay stats.
        TODO: Adjust the replan threshold on the fly.
        """
        if self.compute_stats:
            self.replan_threshold = int(
                steps * tol
            )
            print(f"[SingleActionBuffer] Updating replan threshold to {self.replan_threshold}.")

    @property
    def is_empty(self) -> bool:
        return len(self.action_buffer) == 0

    @property
    def replanning_needed(self) -> bool:
        return len(self.action_buffer) <= self.replan_threshold

    def get_deployment_latency_stats(self) -> DeployLatencyStats:
        """
        Get the deployment latency stats.
        """
        return (
            self.deployment_latency_preset
            if not self.compute_stats
            else self.deployment_latency_stats.get_reduced_stats()
        )

    def update_action(
        self,
        action: np.ndarray,
    ):
        """
        Args:
            action: List[np.ndarray] | np.ndarray: (n_action_steps, action_dim)
            mode: str: "extend", "replace", "linear", "lipo"
        """
        if isinstance(action, np.ndarray):
            action: List[np.ndarray] = list(action)
        match self.update_mode:
            case ActionBufferMode.EXTEND:
                self._extend_action(action)
            case ActionBufferMode.REPLACE:
                self._replace_action(action)
            case ActionBufferMode.LIPO:
                self._lipo_fuse_action(action)
            case ActionBufferMode.LINEAR_INTERPOLATE:
                self._linear_fuse_action(action)
            case _:
                raise ValueError(f"Invalid update mode: {self.update_mode}")
        # Update the deployment latency stats.
        if self.compute_stats:
            if self.num_updates > 0 or not self.abort_first_stats:
                self.deployment_latency_stats.update_inference_delay(
                    self.inference_latency_in_steps
                )
        self.inference_latency_in_steps = 0  # No replanning sent yet.
        if self.update_replan_threshold and self.num_updates > 0:
            self.set_replan_threshold(
                self.deployment_latency_stats.inference_delay_in_steps
            )
        self.num_updates += 1

    def _extend_action(
        self,
        action: List[np.ndarray],
    ):
        """
        Args:
            action: List[np.ndarray] | np.ndarray: (n_action_steps, action_dim)
        """
        # Account for latency.
        self.action_buffer.extend(action[self.replan_threshold:])

    def _replace_action(
        self,
        action: List[np.ndarray],
    ):
        """
        Args:
            action: List[np.ndarray]: (n_action_steps, action_dim)
        """
        action_slice_start = min(self.replan_threshold, self.inference_latency_in_steps)
        self.action_buffer = deque(action[action_slice_start:])

    def _linear_fuse_action(
        self,
        action: List[np.ndarray],
    ):
        """
        Args:
            action: List[np.ndarray]: (n_action_steps, action_dim)
        """
        pass

    def _lipo_fuse_action(
        self,
        action: List[np.ndarray],
    ):
        """
        """
        pass

    def pop(self) -> Tuple[np.ndarray | None, bool]:
        """
        Returns:
            Tuple[np.ndarray | None, bool]: The action & whether the replanning is needed.
        """
        send_replan_trigger_this_step = self._check_replanning_status()
        if self.is_empty:
            return None, send_replan_trigger_this_step
        else:
            return self.action_buffer.popleft(), send_replan_trigger_this_step

    def _check_replanning_status(self):
        """
        Check if the action buffer is empty.
        Call in the pop method - Trigger.
        """
        # print(f"[SingleActionBuffer] DEBUG: inference_latency_in_steps: {self.inference_latency_in_steps}.")
        if self.inference_latency_in_steps > 0:
            # Means replanning sent yet no action is received.
            # No need to send again; accumulate the number of action steps waited.
            self.inference_latency_in_steps += 1
            send_replan_trigger_this_step = False
        else:
            # No replanning sent. determine by if replanning is needed.
            send_replan_trigger_this_step = self.replanning_needed

        # update the inference_interval_in_steps (s in RTC literature).
        # This is the number of steps between two replanning (measures the frequency of replanning).
        if send_replan_trigger_this_step:
            self.inference_latency_in_steps = 1  # Start to accumulate the number of action steps waited.
            # Update the deployment latency stats.
            if self.inference_interval_in_steps > 0 and self.compute_stats:
                if self.num_updates > 1 or not self.abort_first_stats:
                    self.deployment_latency_stats.update_inference_interval(
                        self.inference_interval_in_steps
                    )
            # reset the number of steps between two replanning.
            self.inference_interval_in_steps = 0
        else:
            # Accumulate the number of steps between two replanning.
            self.inference_interval_in_steps += 1
        # print(f"[SingleActionBuffer] DEBUG: send_replan_trigger_this_step: {send_replan_trigger_this_step}"
        #       f"inference_latency_in_steps: {self.inference_latency_in_steps}, "
        #       f"inference_interval_in_steps: {self.inference_interval_in_steps}"
        #       f"replanning_needed: {self.replanning_needed}.")
        return send_replan_trigger_this_step

    def reset(self):
        self.action_buffer.clear()
        self.inference_latency_in_steps = 0
        self.inference_interval_in_steps = 0


class MultiActionBuffer(ActionBuffer):
    """
    Compose buffers for different action types.
    """
    def __init__(
        self,
        action_keys: List[str],
        update_mode: ActionBufferMode,
        deployment_latency_preset: DeployLatencyStats,
        replan_threshold: int = 0,
        compute_stats: bool = False,
    ):
        """
        Args:
            action_keys: List[str]: Usually `RobotConfig.actions`
        """
        super().__init__()
        self.action_buffers: Dict[str, SingleActionBuffer] = {}
        for action_name in action_keys:
            self.action_buffers[action_name] = SingleActionBuffer(
                update_mode=update_mode,
                deployment_latency_preset=deployment_latency_preset,
                replan_threshold=replan_threshold,
                compute_stats=compute_stats,
            )
        self.action_keys = action_keys
        self.first_action_key = action_keys[0]

    @property
    def is_empty(self) -> bool:
        return self.action_buffers[self.first_action_key].is_empty

    @property
    def replanning_needed(self) -> bool:
        """
        We have an assumption here that all the action buffers are synced.
        Hence, we only need to check if the first action buffer is empty.
        """
        return self.action_buffers[self.first_action_key].replanning_needed

    def pop(self) -> Tuple[Dict[str, np.ndarray] | None, bool]:
        popped_actions = {}
        send_replanning_needed_list = []  # DEBUG
        for action_name, action_buffer in self.action_buffers.items():
            action, send_replan_trigger_this_step = action_buffer.pop()
            if action is not None:
                popped_actions[action_name] = action
            send_replanning_needed_list.append(send_replan_trigger_this_step)
        return popped_actions, send_replan_trigger_this_step

    def get_deployment_latency_stats(self) -> DeployLatencyStats:
        """
        Get the first action buffer's deployment latency stats.
        """
        return self.action_buffers[
            self.first_action_key
        ].get_deployment_latency_stats()

    def reset(self):
        for action_buffer in self.action_buffers.values():
            action_buffer.reset()

    def update_action(
        self,
        action: Dict[str, np.ndarray],
    ):
        """
        Args:
            action: Dict[str, np.ndarray]: (n_action_steps, action_dim)
        """
        for action_name, action in action.items():
            if action_name not in self.action_buffers:
                print(f"!!Action name {action_name} not found in action buffers.")
                continue
            self.action_buffers[action_name].update_action(action)
