"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 12:06:31
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/adaflow_unet_timm_policy.py
Description: 1. TODO: Currently not working. Flow matching modeling with variance estimation and adaptive step size.
"""

from typing import Dict
import torch

# import torch.nn as nn
# import torch.nn.functional as F
import numpy as np
# from einops import rearrange, reduce

# from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
    FlowMatchingBetaScheduler,
)
from policy_learning.common.normalizer import LinearNormalizer
from policy_learning.base_policy import BasePolicy
from policy_learning.policy.modules.action_head.diffusion.unet.conditional_unet1d import (
    ConditionalUnet1DwithVarianceEstimation,
)

# from policy_learning.diffusion.model.mask_generator import LowdimMaskGenerator
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import (
    TimmObsEncoder,
)

# from policy_learning.common.pytorch_util import dict_apply


class AdaFlowUnetPolicy(BasePolicy):
    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: FlowMatchingBetaScheduler,
        obs_encoder: TimmObsEncoder,
        num_inference_steps=None,
        obs_as_global_cond=True,
        diffusion_step_embed_dim=256,
        down_dims=(256, 512, 1024),
        legacy_mode: bool = False,  # Support robomimic legacy mode.
        horizon=16,
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
        input_perturb=0.1,
        inpaint_fixed_action_prefix=False,
        train_diffusion_n_samples=1,
        t_emb_scale=100.0,
        var_fc_hidden_dim=512,
        # parameters passed to step
        **kwargs,
    ):
        super().__init__()

        # parse shapes
        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = horizon
        # get feature dim
        obs_feature_dim = np.prod(obs_encoder.feature_dim)

        # create diffusion model
        assert obs_as_global_cond
        input_dim = action_dim

        model = ConditionalUnet1DwithVarianceEstimation(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_feature_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
            var_fc_hidden_dim=var_fc_hidden_dim,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon  # used for training
        self.obs_as_global_cond = obs_as_global_cond
        self.input_perturb = input_perturb
        self.inpaint_fixed_action_prefix = inpaint_fixed_action_prefix
        self.train_diffusion_n_samples = int(train_diffusion_n_samples)
        self.legacy_mode = legacy_mode
        self.t_emb_scale = t_emb_scale
        self.freeze_rf = False  # Freeze Unet
        if legacy_mode:
            print("[AdaFlowUnetPolicy] WARNING: Using legacy batch format.")
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        print("[AdaFlowUnetPolicy] Global cond dim:", obs_feature_dim)
        print(
            "[AdaFlowUnetPolicy] Diffusion params: %e"
            % sum(p.numel() for p in self.model.parameters())
        )
        print(
            "[AdaFlowUnetPolicy] obs_encoder params: %e"
            % sum(p.numel() for p in self.obs_encoder.parameters())
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        local_cond=None,
        global_cond=None,
        generator=None,
        # keyword arguments to scheduler.step
        **kwargs,
    ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        bsz = trajectory.shape[0]
        current_t = torch.zeros(bsz, dtype=trajectory.dtype, device=trajectory.device)
        # TODO: simplify this
        valid_action = torch.zeros_like(trajectory)
        valid_action_found = torch.zeros(bsz).bool()
        num_steps_taken = torch.zeros(bsz)
        # timestep_single_step = torch.ones((bsz), dtype=trajectory.dtype, device=trajectory.device)

        for i in range(self.noise_scheduler.num_inference_steps):
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]
            # ...
            timestep = current_t
            # 2. predict model output
            model_output, log_sqrt_var_pred = model(
                trajectory,
                timestep,
                local_cond=local_cond,
                global_cond=global_cond,
                freeze_rf=self.freeze_rf,
            )
            var_pred = log_sqrt_var_pred.exp() ** 2
            # 3. compute previous image: x_t -> x_t-1
            step_result = scheduler.step_adaptive(
                model_output, timestep, trajectory, var_pred
            )
            trajectory = step_result.prev_sample
            current_t = step_result.next_t
            if current_t.max() >= 1:
                mask = (current_t >= 1).cpu() & (~valid_action_found)
                valid_action[mask] = trajectory[mask].detach().clone()
                valid_action_found[mask] = True
                num_steps_taken[mask] = i + 1

            if valid_action_found.all():
                break

        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        fixed_action_prefix: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: observation dictionary. Only include keys starts with "observation_".
        fixed_action_prefix: unnormalized action prefix
        result: must include "action" key
        """
        assert "past_action" not in obs_dict  # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]

        # condition through global feature
        global_cond = self.obs_encoder(nobs)

        # empty data for action
        cond_data = torch.zeros(
            size=(B, self.action_horizon, self.action_dim),
            device=self.device,
            dtype=self.dtype,
        )
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        if fixed_action_prefix is not None and self.inpaint_fixed_action_prefix:
            n_fixed_steps = fixed_action_prefix.shape[1]
            cond_data[:, :n_fixed_steps] = fixed_action_prefix
            cond_mask[:, :n_fixed_steps] = True
            cond_data = self.normalizer["action"].normalize(cond_data)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data,
            condition_mask=cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs,
        )

        # Caution: unnormalize prediction
        assert nsample.shape == (B, self.action_horizon, self.action_dim)
        action_pred = self.normalizer["action"].unnormalize(nsample)

        # TODO(siyuan): Duplicate action_pred.
        result = {"action": action_pred, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch: dict):
        # normalize all the inputs
        assert "valid_mask" not in batch
        # TODO(siyuan): Remove this after conversion.
        # TODO(siyuan): Check how to accommodate more action keys.
        if not self.legacy_mode:
            actions = batch.pop("action")
            nobs = self.normalizer.normalize(batch)
            nactions = self.normalizer["action"].normalize(actions)
        else:
            nobs = self.normalizer.normalize(batch["obs"])
            nactions = self.normalizer["action"].normalize(batch["action"])

        assert self.obs_as_global_cond
        global_cond = self.obs_encoder(nobs)

        # train on multiple diffusion samples per obs
        # if self.train_diffusion_n_samples != 1:
        #     # repeat obs features and actions multiple times along the batch dimension
        #     # each sample will later have a different noise sample, effecty training
        #     # more diffusion steps per each obs encoder forward pass
        #     global_cond = torch.repeat_interleave(global_cond,
        #         repeats=self.train_diffusion_n_samples, dim=0)
        #     nactions = torch.repeat_interleave(nactions,
        #         repeats=self.train_diffusion_n_samples, dim=0)

        trajectory = nactions
        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        # TODO: Check the use of this input perturbation.
        # input perturbation by adding additonal noise to alleviate exposure bias
        # reference: https://github.com/forever208/DDPM-IP
        if self.input_perturb > 0:
            noise_perturbed = noise + self.input_perturb * torch.randn(
                trajectory.shape, device=trajectory.device
            )
        else:
            noise_perturbed = noise

        # Sample a random timestep for each image

        timesteps = self.noise_scheduler.sample_timesteps(
            bsz=trajectory.shape[0], device=trajectory.device
        )  # In [0, 1]

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise_perturbed, timesteps
        )

        # Predict the noise residual
        v_pred, log_sqrt_var_pred = self.model(
            noisy_trajectory,
            timesteps * self.t_emb_scale,
            local_cond=None,
            global_cond=global_cond,
            freeze_rf=self.freeze_rf,
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "velocity":
            target = trajectory - (1 - self.noise_scheduler.config.flow_sig_min) * noise
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")
        error = (target - v_pred).pow(2).sum(dim=(-1, -2))
        if self.freeze_rf:
            error = error.detach()
        loss = 1 / (2.0 * torch.exp(2 * log_sqrt_var_pred)) * error + log_sqrt_var_pred
        loss = loss.mean()
        # loss = F.mse_loss(pred, target, reduction='none')
        # loss = loss.type(loss.dtype)
        # loss = reduce(loss, 'b ... -> b (...)', 'mean')
        # loss = loss.mean()
        return loss

    def forward(self, batch):
        return self.compute_loss(batch)
