"""
Author: Si-Yuan Huang
Date: 2025-02-01 02:47:22
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 12:06:33
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/flow_transformer_timm_policy.py
Description:

"""

from typing import Dict, Tuple
import torch
import torch.nn.functional as F
from einops import reduce
from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
    FlowMatchingBetaScheduler,
)
from policy_learning.common.normalizer import LinearNormalizer
from policy_learning.base_policy import BasePolicy
from policy_learning.policy.modules.action_head.diffusion.dp_transforemer.transformer_for_action_diffusion import (
    TransformerForActionDiffusion,
)
from policy_learning.policy.modules.observation_encoders.base_obs_encoder import (
    BaseObsEncoder,
)
from robot_common.constants import ACTION


class FlowTransformerPolicy(BasePolicy):
    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: FlowMatchingBetaScheduler,
        obs_encoder: BaseObsEncoder,
        num_inference_steps=None,
        legacy_mode: bool = False,
        horizon=16,
        input_perturb=0.1,
        # arch
        n_layer=7,
        n_head=8,
        n_emb=768,
        p_drop_attn=0.1,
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

        obs_shape = obs_encoder.feature_dim  # (1, n_token, n_emb)
        assert obs_shape[-1] == n_emb
        n_obs_tokens = obs_shape[-2]  # n_token

        model = TransformerForActionDiffusion(
            input_dim=action_dim,
            output_dim=action_dim,
            horizon=action_horizon,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            max_cond_tokens=n_obs_tokens + 1,  # +1 token for time
            p_drop_attn=p_drop_attn,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.action_dim = action_dim
        self.action_horizon = action_horizon  # used for training
        self.input_perturb = input_perturb
        self.legacy_mode = legacy_mode
        self.t_emb_scale = t_emb_scale
        if legacy_mode:
            print("[FlowTransformerPolicy] Using legacy batch format.")
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        print("[FlowTransformerPolicy] Observation shape:", obs_shape)
        print(
            "[FlowTransformerPolicy] Diffusion params: %e"
            % sum(p.numel() for p in self.model.parameters())
        )
        print(
            "[FlowTransformerPolicy] obs_encoder params: %e"
            % sum(p.numel() for p in self.obs_encoder.parameters())
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        cond=None,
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
            model_output = model(trajectory, timestep, cond=cond)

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
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert "past_action" not in obs_dict  # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]

        # process input
        obs_tokens = self.obs_encoder(nobs)  # (bsz, n_token, n_emb)

        # empty data for action
        cond_data = torch.zeros(
            size=(B, self.action_horizon, self.action_dim),
            device=self.device,
            dtype=self.dtype,
        )
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data,
            condition_mask=cond_mask,
            cond=obs_tokens,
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

    def get_optimizer(
        self,
        lr: float,
        weight_decay: float,
        obs_encoder_lr: float,
        obs_encoder_weight_decay: float,
        betas: Tuple[float, float],
    ) -> torch.optim.Optimizer:
        # Separate optimizer for model and obs_encoder
        # For fine-tuning encoders like ViT, we need a smaller learning rate.
        optim_groups = self.model.get_optim_groups(weight_decay=weight_decay)

        backbone_params = list()
        other_obs_params = list()
        for key, value in self.obs_encoder.named_parameters():
            if key.startswith("key_model_map"):
                backbone_params.append(value)
            else:
                other_obs_params.append(value)
        optim_groups.append(
            {
                "params": backbone_params,
                "weight_decay": obs_encoder_weight_decay,
                "lr": obs_encoder_lr,  # for fine tuning
            }
        )
        optim_groups.append(
            {"params": other_obs_params, "weight_decay": obs_encoder_weight_decay}
        )
        optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas)
        return optimizer

    def compute_loss(self, batch: dict):
        # normalize all the inputs
        # assert 'valid_mask' not in batch
        if not self.legacy_mode:
            actions = batch.pop(ACTION)
            nobs = self.normalizer.normalize(batch)
            nactions = self.normalizer[ACTION].normalize(actions)
        else:
            nobs = self.normalizer.normalize(batch["obs"])
            nactions = self.normalizer[ACTION].normalize(batch[ACTION])
        # process input
        obs_tokens = self.obs_encoder(nobs)  # (bsz, n_token, n_emb)

        trajectory = nactions
        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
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
            noisy_trajectory, timesteps * self.t_emb_scale, cond=obs_tokens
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


if __name__ == "__main__":
    pass
