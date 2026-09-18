"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-14 11:06:54
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/flow_unet_timm_policy_m.py
Description: 1. Flow matching modeling using euler integration.
modified verison for combine image and mask
"""

from typing import Dict
import torch
import torch.nn.functional as F
import numpy as np
from einops import reduce
from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
    FlowMatchingBetaScheduler,
)
from policy_learning.common.normalizer import LinearNormalizer
from policy_learning.base_policy import BasePolicy
from policy_learning.policy.modules.action_head.diffusion.unet.conditional_unet1d import (
    ConditionalUnet1D,
)
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder_m import (
    TimmObsEncoder,
)
from robot_common.constants import (
    ACTION,
)


class FlowUnetPolicy(BasePolicy):
    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: FlowMatchingBetaScheduler,
        obs_encoder: TimmObsEncoder,
        num_inference_steps=None,
        obs_as_global_cond=True,
        diffusion_step_embed_dim=256,
        down_dims=(256, 512, 1024),
        legacy_mode: bool = False,
        horizon=16,
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
        input_perturb=0.1,
        inpaint_fixed_action_prefix=False,
        train_diffusion_n_samples=1,
        t_emb_scale=100.0,
        # parameters passed to step
        **kwargs,
    ):
        super().__init__()

        # parse shapes
        action_shape = shape_meta[ACTION]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = horizon
        # get feature dim
        obs_feature_dim = np.prod(obs_encoder.feature_dim)

        # create diffusion model
        assert obs_as_global_cond
        input_dim = action_dim

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_feature_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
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
        if legacy_mode:
            print("[FlowUnetPolicy] WARNING: Using legacy batch format.")
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        # print("[FlowUnetPolicy] Global cond dim:", obs_feature_dim)
        # print("[FlowUnetPolicy] Diffusion params: %e" % sum(p.numel() for p in self.model.parameters()))
        # print("[FlowUnetPolicy] obs_encoder params: %e" % sum(p.numel() for p in self.obs_encoder.parameters()))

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
        timestep_single_step = torch.ones(
            (bsz), dtype=trajectory.dtype, device=trajectory.device
        )

        for t in range(self.noise_scheduler.num_inference_steps):
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]
            # ...
            timestep_scale = self.t_emb_scale / self.num_inference_steps * t
            timestep = timestep_single_step * timestep_scale
            # 2. predict model output
            model_output = model(
                trajectory, timestep, local_cond=local_cond, global_cond=global_cond
            )

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output,
                t,
                trajectory,
            ).prev_sample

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
        # Process image and mask if they exist
        if (
            "observation_images_head" in obs_dict
            and "observation_images_head_mask" in obs_dict
        ):
            image = obs_dict["observation_images_head"]  # [B, T, C, H, W]
            image_mask = obs_dict["observation_images_head_mask"]  # [B, T, C, H, W]

            # Combine image and mask along channel dimension
            combined_image = torch.cat([image, image_mask], dim=2)  # [B, T, 2*C, H, W]
            obs_dict["observation_images_head"] = combined_image
            # print(f"obs_dict['observation_images_d455'].shape: {obs_dict['observation_images_d455'].shape}")
            # Remove mask from obs_dict since it's now combined
            obs_dict.pop("observation_images_head_mask", None)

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
            cond_data = self.normalizer[ACTION].normalize(cond_data)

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
        action_pred = self.normalizer[ACTION].unnormalize(nsample)

        result = {"action": action_pred, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch: dict):
        # normalize all the inputs
        assert "valid_mask" not in batch
        if not self.legacy_mode:
            # for key in batch:
            #     print(f"key: {key}, shape: {batch[key].shape}")
            actions = batch.pop(ACTION)

            # Process image and image_mask
            image = batch["observation_images_head"]  # [B, T, C, H, W]
            image_mask = batch["observation_images_head_mask"]  # [B, T, C, H, W]

            # Get shape info
            B, T, C, H, W = image.shape
            # print(f"B: {B}, T: {T}, C: {C}, H: {H}, W: {W}")

            # Combine image and mask along channel dimension
            combined_image = torch.cat([image, image_mask], dim=2)  # [B, T, 2*C, H, W]

            # Update the batch with combined image
            batch["observation_images_head"] = combined_image
            # print(f"batch['observation_images_d455'].shape: {batch['observation_images_d455'].shape}")
            del batch["observation_images_head_mask"]

            nobs = self.normalizer.normalize(batch)
            nactions = self.normalizer[ACTION].normalize(actions)
        else:
            nobs = self.normalizer.normalize(batch["obs"])
            nactions = self.normalizer[ACTION].normalize(batch[ACTION])

        assert self.obs_as_global_cond
        global_cond = self.obs_encoder(nobs)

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
        pred = self.model(
            noisy_trajectory,
            timesteps * self.t_emb_scale,
            local_cond=None,
            global_cond=global_cond,
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "velocity":
            target = trajectory - (1 - self.noise_scheduler.config.flow_sig_min) * noise
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()

        return loss

    def forward(self, batch):
        return self.compute_loss(batch)
