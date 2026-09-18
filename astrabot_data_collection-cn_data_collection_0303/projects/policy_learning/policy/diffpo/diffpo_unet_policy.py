'''
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-05 14:37:56
FilePath: /rndcode/projects/policy_learning/policy/diffpo/diffpo_unet_policy.py
Description: Flow matching diffusion policy using U-Net model.

'''

import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import asdict
from typing import Dict
from robot_common.constants import ACTION
from policy_learning.policy.modules.action_head.diffusion.unet.conditional_unet1d import (
    ConditionalUnet1D,
)
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoder
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.diffpo_config import DiffPoUnetConfig
from robot_common.data_structs import ActionPredictionOutput
from robot_common.utils.utils_fn import format_big_number
from policy_learning.policy.common.utils import (
    get_device_from_parameters,
    get_dtype_from_parameters,
)
from einops import reduce

try:
    # For transformers 4.51.x
    from transformers.trainer import (
        ALL_LAYERNORM_LAYERS,
        get_parameter_names,
    )
except ImportError:
    # For transformers > 4.52.x
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
    from transformers.trainer_pt_utils import get_parameter_names


class DiffPoUnetModel(nn.Module):
    """
    Diffusion Policy model with U-Net architecture.
    """

    def __init__(self, shape_meta: dict, config: DiffPoUnetConfig):
        super().__init__()
        self.config = config
        config.obs_encoder.frozen = not config.tune_vision_encoder
        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta,
            n_obs_steps=config.n_obs_steps,
            **asdict(config.obs_encoder)
        )
        # parse shapes
        action_shape = shape_meta[ACTION]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = config.chunk_size
        # get feature dim
        obs_feature_dim = np.prod(self.obs_encoder.feature_dim)
        # create diffusion model
        assert config.obs_as_global_cond
        input_dim = action_dim

        self.unet_model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_feature_dim,
            diffusion_step_embed_dim=config.diffusion_step_embed_dim,
            down_dims=config.down_dims,
            kernel_size=config.kernel_size,
            n_groups=config.n_groups,
            cond_predict_scale=config.cond_predict_scale,
        )

        self.noise_scheduler = config.noise_scheduler.build()

        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon  # used for training

        # Logging
        diffusion_params = sum(p.numel() for p in self.unet_model.parameters())
        obs_encoder_params = sum(p.numel() for p in self.obs_encoder.parameters())
        total_params = diffusion_params + obs_encoder_params
        logging.info(
            f"[DiffPoUnetPolicy] Global cond dim: {obs_feature_dim}"
        )
        logging.info(
            f"Model Params: Diffusion {format_big_number(diffusion_params)}, obs_encoder {format_big_number(obs_encoder_params)}, total {format_big_number(total_params)}."
        )
        self.set_trainable_parameters(config.tune_vision_encoder)

    def set_trainable_parameters(
        self,
        tune_vision_encoder: bool,
    ):
        self.tune_vision_encoder = tune_vision_encoder

        if not tune_vision_encoder:
            # Disable only the gradient of the pretrained part of the vision encoder.
            self.obs_encoder.key_model_map.requires_grad_(False)
            logging.info("Vision encoder is frozen.")

        if not any(p.requires_grad for p in self.parameters()):
            logging.warning("No action head trainable parameters found!")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.config.tune_vision_encoder:
                self.obs_encoder.key_model_map.eval()

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data: torch.Tensor,
        condition_mask: torch.Tensor,
        global_cond: torch.Tensor,
        local_cond: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        # keyword arguments to scheduler.step
        **kwargs,
    ):
        """
        Global cond: observation features.

        Args:
            condition_data (_type_): _description_
            condition_mask (_type_): _description_
            local_cond (_type_, optional): _description_. Defaults to None.
            global_cond (_type_, optional): _description_. Defaults to None.
            generator (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        """
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        # set step values
        # scheduler.set_timesteps(self.num_inference_steps)

        bsz = trajectory.shape[0]
        timestep_single_step = torch.ones(
            (bsz), dtype=trajectory.dtype, device=trajectory.device
        )

        for t in range(self.noise_scheduler.num_inference_steps):
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]
            # ...
            timestep_scale = (
                self.config.t_emb_scale / self.noise_scheduler.num_inference_steps * t
            )
            timestep = timestep_single_step * timestep_scale
            # 2. predict model output
            model_output = self.unet_model(
                trajectory, timestep, local_cond=local_cond, global_cond=global_cond
            )
            # Integrate the model output to get the next trajectory.
            trajectory = self.noise_scheduler.step(
                model_output,
                t,
                trajectory,
            ).prev_sample
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(
        self,
        nobs: Dict[str, torch.Tensor],
        # fixed_action_prefix: torch.Tensor | None = None
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: observation dictionary. Only include keys starts with "observation_".
        fixed_action_prefix: unnormalized action prefix
        result: must include "action" key
        """
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)
        # normalize input
        # nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]

        # condition through global feature
        global_cond = self.obs_encoder(nobs)

        # empty data for action
        cond_data = torch.zeros(
            size=(B, self.action_horizon, self.action_dim), device=device, dtype=dtype
        )
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # if fixed_action_prefix is not None and self.inpaint_fixed_action_prefix:
        #     n_fixed_steps = fixed_action_prefix.shape[1]
        #     cond_data[:, :n_fixed_steps] = fixed_action_prefix
        #     cond_mask[:, :n_fixed_steps] = True
        #     cond_data = self.normalizer[ACTION].normalize(cond_data)

        # run sampling
        naction = self.conditional_sample(
            condition_data=cond_data,
            condition_mask=cond_mask,
            local_cond=None,
            global_cond=global_cond,
        )

        # Caution: unnormalize prediction
        assert naction.shape == (B, self.action_horizon, self.action_dim)
        # action_pred = self.normalizer[ACTION].unnormalize(nsample)
        return naction

    def compute_loss(self, nbatch: dict):
        # normalize all the inputs
        self.set_frozen_modules_to_eval_mode()
        nactions: torch.Tensor = nbatch.pop(ACTION)
        nobs = nbatch
        # nactions = self.normalizer[ACTION].normalize(actions)

        assert self.config.obs_as_global_cond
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

        x_1 = nactions
        # Sample noise that we'll add to the images
        noise = torch.randn(x_1.shape, device=x_1.device)
        # TODO: Check the use of this input perturbation.
        # input perturbation by adding additonal noise to alleviate exposure bias
        # reference: https://github.com/forever208/DDPM-IP
        if self.config.input_perturb > 0:
            noise_perturbed = noise + self.config.input_perturb * torch.randn(
                x_1.shape, device=x_1.device
            )
        else:
            noise_perturbed = noise

        # Sample a random timestep for each image
        timesteps = self.noise_scheduler.sample_timesteps(
            bsz=x_1.shape[0], device=x_1.device
        )  # In [0, 1]

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        x_t = self.noise_scheduler.add_noise(
            x_1, noise_perturbed, timesteps
        )

        # Predict the noise residual
        pred = self.unet_model(
            x_t,
            timesteps * self.config.t_emb_scale,
            local_cond=None,
            global_cond=global_cond,
        )

        target = self.noise_scheduler.get_target(
            x_1,
            noise
        )

        loss = F.mse_loss(pred, target, reduction="none")
        # loss = loss.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss


class DiffPoUnetPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using a U-Net model and flow matching modeling.
    Observation encoders created with timm.
    """

    config_class = DiffPoUnetConfig
    name = "diffpo_unet"

    def __init__(
        self,
        config: DiffPoUnetConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.diffpo_model = DiffPoUnetModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        # Initialize an action buffer here during deployment.
        self.queues = None

        logging.info(
            "Input features to policy: {}".format(
                ", ".join(config.input_features.keys())
            )
        )
        logging.info(
            "Output features from policy: {}".format(
                ", ".join(config.output_features.keys())
            )
        )

    def get_optim_params(self):
        """
        This long code is just for excluding the bias and layernorm parameters.
        and also for optionally using different learning rate for pretrained vision encoder.
        """
        decay_parameters = get_parameter_names(
            model=self.diffpo_model,
            forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [
            name for name in decay_parameters
            if "bias" not in name
        ]
        # # Simplest version
        # optimizer_grouped_parameters = [
        #     {
        #         "params": [
        #             p for n, p in self.diffpo_model.named_parameters()
        #             if n not in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": 0.0,
        #     },
        #     {
        #         "params": [
        #             p for n, p in self.diffpo_model.named_parameters()
        #             if n in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": self.config.optimizer_weight_decay,
        #     }
        # ]

        optim_no_decay_group = {
            "params": [
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" not in n and n not in decay_parameters and p.requires_grad
            ],
            "weight_decay": 0.0,
        }
        optim_decay_group = {
            "params": [
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" not in n and n in decay_parameters and p.requires_grad
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        if self.config.optimizer_vision_lr is not None:
            # Use different learning rate for pretrained part of vision tower parameters.
            vision_tower_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" in n and n in decay_parameters
            ]
            vision_tower_no_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" in n and n not in decay_parameters
            ]
            other_vision_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" not in n and n in decay_parameters
            ]
            other_vision_no_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" not in n and n not in decay_parameters
            ]

            # Additional non-pretrained vision tower parameters.
            optim_no_decay_group["params"].extend(other_vision_no_decay_params)
            optim_decay_group["params"].extend(other_vision_decay_params)

            # Pretrained vision tower parameters.
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
                {
                    "params": vision_tower_decay_params,
                    "weight_decay": self.config.optimizer_vision_weight_decay,
                    "lr": self.config.optimizer_vision_lr,
                },
                {
                    "params": vision_tower_no_decay_params,
                    "weight_decay": 0.0,
                    "lr": self.config.optimizer_vision_lr,
                },
            ]
        else:
            # Use uniform learning rate for all parameters.
            optim_no_decay_group["params"].extend([
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" in n and p.requires_grad and n not in decay_parameters
            ])
            optim_decay_group["params"].extend([
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" in n and p.requires_grad and n in decay_parameters
            ])
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
            ]

        return optimizer_grouped_parameters

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        """
        Run the batch through the model and compute the loss for training.
        """
        batch = self.normalizer.normalize(batch)
        loss = self.diffpo_model.compute_loss(batch)
        # no output_dict so returning None
        return loss, None

    # We have different design from lerobot's implementation.
    # Here select action is only responsible for poping action from buffer and triggers
    # prediction if queue is emptied.
    @torch.no_grad
    def predict_action(self, batch: dict[str, torch.Tensor]) -> ActionPredictionOutput:
        """
        For inference - prediction action from observation.
        """
        # print(f"Predict action batch before normalization: {batch[ACTION]}")
        batch = self.normalizer.normalize(batch)
        # print(f"Predict action batch after normalization: {batch[ACTION]}")
        naction = self.diffpo_model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        return ActionPredictionOutput(action=action)
