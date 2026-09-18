"""
Author: Si-Yuan Huang
Date: 2024-12-06 01:24:38
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 14:11:20
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/scheduler/scheduling_flow_matching.py
Description:
    Flow Matching Scheduler with Optimal Transport.
    Implemented Euler and Adaptive sampling and Pi_zero's Beta sampling.
"""

from dataclasses import dataclass
from typing import Union
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput
import torch
import logging

# from diffusers.schedulers.scheduling_utils import SchedulerMixin
# from diffusers.configuration_utils import ConfigMixin, register_to_config

@dataclass
class FlowMatchingBetaDistSchedulerOutput(BaseOutput):
    """BaseOutput
    Output class for the scheduler's `step` function output.

    Args:
        prev_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            Computed sample `(x_{t-1})` of previous timestep. `prev_sample` should be used as next model input in the
            denoising loop.
        pred_original_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            The predicted denoised sample `(x_{0})` based on the model output from the current timestep.
            `pred_original_sample` can be used to preview progress or for guidance.
    """

    next_sample: torch.Tensor
    next_timestep: torch.Tensor = None
    # pred_original_sample: Optional[torch.Tensor] = None


class FlowMatchingBetaDistScheduler:

    def __init__(
        self,
        num_inference_steps: int = 10,
        alpha: float = 1.5,
        beta: float = 1.0,
        s: float = 0.999,
        input_perturb: float = 0.0,
        sampling_path: str = "euler",
        clip_sample: bool = False,
        clip_sample_range: float | None = None,
        path_reversed: bool = False,
    ):
        """
        Implementation of Flow Matching with Beta Sampling.
        Args:
            num_train_timesteps (int, optional): Number of training timesteps. Defaults to 10.
            clip_sample (bool, optional): Whether to clip the sample. Defaults to False.
            clip_sample_range (float, optional): Range of the clip. Defaults to 1.0.
            prediction_type (str, optional): Prediction type. Defaults to "velocity".
            alpha (float, optional): Alpha of the Beta distribution. Defaults to 1.5.
            beta (float, optional): Beta of the Beta distribution. Defaults to 1.0.
            s (float, optional): Cutoff point of timestep sampling. Defaults to 0.999.
            flow_sig_min (float, optional): Minimum flow sig. Defaults to 0.001.
            sampling_path (str, optional): Sampling path. Defaults to "euler".
        """
        self.beta_dist = torch.distributions.Beta(alpha, beta)
        self.num_inference_steps = num_inference_steps
        self.input_perturb = input_perturb
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range
        self.sampling_path = sampling_path
        self.s = s
        self.path_reversed = path_reversed

    def __len__(self):
        return self.num_inference_steps

    def sample_timesteps(
        self,
        bsz: int,
        device: Union[str, torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.FloatTensor:
        """Sample timesteps from the Beta distribution.

        Args:
            bsz (int): Batch size.

        Returns:
            torch.Tensor: Sampled continuous timesteps in [0, 1]. (bsz,)
        """
        samples = self.beta_dist.sample((bsz,))
        samples = self.s * (1 - samples)
        if self.path_reversed:
            samples = 1 - samples
        return samples.to(device, dtype=dtype)

    def add_noise(
        self,
        x_1: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add noise to the original samples.

        Args:
            x_1 (torch.FloatTensor): Original sample. (B, T, Da)
            noise (torch.FloatTensor): Noise sampled from Gaussian Distribution. (B, T, Da)
            timesteps (torch.IntTensor): Sampled timesteps. (B,)

        Returns:
            torch.FloatTensor: Noised sample. (B, T, Da)
        """
        if self.input_perturb > 0:
            noise = noise + self.input_perturb * torch.randn(
                noise.shape, device=noise.device
            )
        else:
            noise = noise
        if self.path_reversed:
            timesteps = 1.0 - timesteps
        timesteps_expanded = timesteps[:, None, None]
        x_t = (1 - timesteps_expanded) * noise + timesteps_expanded * x_1
        return x_t

    def get_target(
        self,
        x_1: torch.Tensor,
        noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Get the training target for the flow matching model.

        u_t = x_1 - epsilon
        """
        if not self.path_reversed:
            return x_1 - noise
        else:
            return noise - x_1

    def step(
        self,
        v_t: torch.FloatTensor,
        x_t: torch.FloatTensor,
        timesteps: torch.FloatTensor,
        dt: float | None = None,
    ) -> FlowMatchingBetaDistSchedulerOutput:
        """
        x_{t+1} = x_t + v_t * dt

        Args:
            v_t: Predicted velocity. (B, T, Da)
            x_t: Current sample. (B, T, Da)
            timesteps: Current timestep. (B,)
            dt: Stepping size. by default, 1.0 / num_inference_steps. (B,)
        """
        if dt is None:
            dt = 1.0 / self.num_inference_steps
        if self.clip_sample:
            v_t = torch.clamp(
                v_t,
                -self.clip_sample_range,
                self.clip_sample_range,
            )
        if not self.path_reversed:
            x_t_1 = x_t + v_t * dt
            next_timestep = timesteps + dt
        else:
            x_t_1 = x_t - v_t * dt
            next_timestep = timesteps - dt
        return FlowMatchingBetaDistSchedulerOutput(
            next_sample=x_t_1,
            next_timestep=next_timestep,
        )


@dataclass
class FlowMatchingSchedulerOutput(BaseOutput):
    """TODO: Deprecate this after refactoring.
    Output class for the scheduler's `step` function output.

    Args:
        prev_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            Computed sample `(x_{t-1})` of previous timestep. `prev_sample` should be used as next model input in the
            denoising loop.
        pred_original_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            The predicted denoised sample `(x_{0})` based on the model output from the current timestep.
            `pred_original_sample` can be used to preview progress or for guidance.
    """

    prev_sample: torch.Tensor
    next_t: torch.Tensor = None
    # pred_original_sample: Optional[torch.Tensor] = None


class FlowMatchingBetaScheduler(SchedulerMixin, ConfigMixin):

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 10,
        clip_sample: bool = False,
        clip_sample_range: float = 1.0,
        prediction_type: str = "velocity",
        alpha: float = 1.5,
        beta: float = 1.0,
        s: float = 0.999,
        flow_sig_min: float = 0.0,
        sampling_path: str = "euler",
        eta: float = 0.1,
        path_reversed: bool = False,
    ):
        """
        Implementation of Flow Matching with Beta Sampling proposed by Pi_zero.
        Ref: https://github.com/allenzren/open-pi-zero/blob/main/src/model/vla/pizero.py#L82

        By default, we assume that x_0 corresponds to the noise
        and x_1 corresponds to the original sample, while lerobot's implementation is the other way around.
        If path_reversed is True,
        we assume that x_0 corresponds to the original sample and x_1 corresponds to the noise.

        Args:
            num_train_timesteps (int, optional): Number of training timesteps. Defaults to 10.
            clip_sample (bool, optional): Whether to clip the sample. Defaults to False.
            clip_sample_range (float, optional): Range of the clip. Defaults to 1.0.
            prediction_type (str, optional): Prediction type. Defaults to "velocity".
            alpha (float, optional): Alpha of the Beta distribution. Defaults to 1.5.
            beta (float, optional): Beta of the Beta distribution. Defaults to 1.0.
            s (float, optional): Cutoff point of timestep sampling. Defaults to 0.999.
            flow_sig_min (float, optional): Minimum flow sig. Defaults to 0.001.
            sampling_path (str, optional): Sampling path. Defaults to "euler".
            eta (float, optional): Step size. Defaults to 0.1.
        """
        self.beta_dist = torch.distributions.Beta(alpha, beta)
        # setable values. Set before sampling.
        self.num_inference_steps = num_train_timesteps
        self.eta = eta
        self.path_reversed = path_reversed
        if self.path_reversed:
            logging.warning(
                f"FlowMatchingBetaScheduler initialized with path_reversed={self.path_reversed}. \
                    This is not desired if training from scratch."
            )
        # self.timesteps = None

    def set_timesteps(
        self, num_inference_steps: int, device: Union[str, torch.device] = None
    ):
        """
        TODO: This is just for compatibility with other schedulers like DDPM, actually meaningless.
        """
        self.num_inference_steps = num_inference_steps

    def __len__(self):
        return self.num_inference_steps

    def sample_timesteps(
        self,
        bsz: int,
        device: Union[str, torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.FloatTensor:
        """Sample timesteps from the Beta distribution.

        Args:
            bsz (int): Batch size.

        Returns:
            torch.Tensor: Sampled continuous timesteps in [0, 1]. (bsz,)
        """
        samples = self.beta_dist.sample((bsz,))
        samples = self.config.s * (1 - samples)
        if self.path_reversed:
            samples = 1 - samples
        return samples.to(device, dtype=dtype)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add noise to the original samples.

        Args:
            original_samples (torch.FloatTensor): Sampled from the target distribution. (B, T, Da)
            noise (torch.FloatTensor): Sampled from Gaussian Distribution. (B, T, Da)
            timesteps (torch.IntTensor): (B,)
                    x_0 is standard Gaussian. (B,) One timestep for each trajectory.

        Returns:
            torch.FloatTensor: Shifted sample. (B, T, Da)
        """
        if self.path_reversed:
            timesteps = 1.0 - timesteps
        noisy_samples = (
            1 - (1 - self.config.flow_sig_min) * timesteps[:, None, None]
        ) * noise + timesteps[:, None, None] * original_samples
        return noisy_samples

    def get_target(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor
    ) -> torch.Tensor:
        if self.path_reversed:
            return (1 - self.config.flow_sig_min) * noise - original_samples
        else:
            return original_samples - (1 - self.config.flow_sig_min) * noise

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: int | float,  # For compatibility with other schedulers.
        sample: torch.FloatTensor,
    ) -> FlowMatchingSchedulerOutput:
        """
        Euler Integration for Flow Matching sampling using fixed time step.
        """
        if self.config.clip_sample:
            model_output = torch.clamp(
                model_output,
                -self.config.clip_sample_range,
                self.config.clip_sample_range,
            )
        if not self.path_reversed:
            new_sample = sample + model_output * (1.0 / self.num_inference_steps)
        else:
            new_sample = sample - model_output * (1.0 / self.num_inference_steps)
        return FlowMatchingSchedulerOutput(prev_sample=new_sample)

    # def step_adaptive(
    #     self,
    #     model_output: torch.FloatTensor,
    #     current_t: torch.FloatTensor,
    #     sample: torch.FloatTensor,
    #     var_pred: torch.FloatTensor
    # ):
    #     """
    #     Single step of Adaptive Sampling Path.

    #     Args:
    #         model_output (torch.FloatTensor): Predicted velocity.
    #         sample (torch.FloatTensor): Current sample trajectory.
    #         current_t (torch.FloatTensor): Current timestep.
    #         sample_var (torch.FloatTensor): Variance of the sample.

    #     Returns:
    #         torch.Tensor: next sample
    #         torch.Tensor: next timestep
    #     """
    #     # Clipping stepping size
    #     # print("[FlowMatchingScheduler] current_t: ", current_t.shape)
    #     step_size = self.eta / var_pred.sqrt()
    #     step_size = torch.clamp(step_size, min=1.0/self.num_inference_steps)
    #     step_size = torch.min(step_size, 1 - current_t) # Ensures that the next timestep is within [0, 1]
    #     next_t = current_t + step_size
    #     step_size = step_size.unsqueeze(-1).unsqueeze(-1)
    #     # Update sample
    #     if self.config.clip_sample:
    #         model_output = torch.clamp(
    #             model_output,
    #             -self.config.clip_sample_range,
    #             self.config.clip_sample_range
    #         )
    #     sample = sample + step_size * model_output
    #     # if self.clip_sample:
    #     #     sample = torch.clamp(sample, -1., 1.)
    #     return FlowMatchingSchedulerOutput(prev_sample=sample, next_t=next_t)
