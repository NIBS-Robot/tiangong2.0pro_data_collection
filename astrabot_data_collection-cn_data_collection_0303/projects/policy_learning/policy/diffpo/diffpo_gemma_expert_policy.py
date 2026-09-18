"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 18:18:51
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/diffpo_unet_policy.py
Description:
1. Diffusion Policy with Gemma as denoising model.
TODO: This is not working for the time being.
"""

import torch
import logging
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from robot_common.constants import ACTION
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.diffpo_config import DiffPoGemmaExpertConfig
from robot_common.data_structs import ActionPredictionOutput
from torch import nn
# import numpy as np
import torch.nn.functional as F
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoder
from robot_common.data_structs import Dict
# from policy_learning.policy.common.utils import (
#     get_device_from_parameters,
#     get_dtype_from_parameters,
# )
from policy_learning.policy.modules.action_head.diffusion.gemma.gemma_expert_model import (
    GemmaActionExpertModel,
)
from robot_common.utils.utils_fn import format_big_number, get_safe_dtype
from einops import reduce
import math
from dataclasses import asdict


def create_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Computes sine-cosine positional embedding vectors for scalar positions.

    The default setting of min and max period is designed for time step in [0, 1] for flow matching.
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb



def make_att_2d_masks(
    pad_masks: torch.Tensor,
    att_masks: torch.Tensor
) -> torch.Tensor:
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    att_2d_masks = att_2d_masks & pad_2d_masks
    return att_2d_masks


class DiffPoGemmaExpertModel(nn.Module):
    """
    Diffusion Policy model with U-Net architecture.
    """

    def __init__(self, shape_meta: dict, config: DiffPoGemmaExpertConfig):
        super().__init__()
        self.config = config
        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta,
            n_obs_steps=config.n_obs_steps,
            **asdict(config.obs_encoder)
        )
        obs_feature_dim = self.obs_encoder.feature_dim[-1]

        self.action_head = GemmaActionExpertModel(config.gemma_expert)

        # The orginal pi0 structure uses MQA. The kv head and attn head are different.
        self.obs_k_proj = nn.Linear(
            obs_feature_dim,
            config.gemma_expert.num_key_value_heads * config.gemma_expert.head_dim,
            bias=config.gemma_expert.attention_bias,
        )
        self.obs_v_proj = nn.Linear(
            obs_feature_dim,
            config.gemma_expert.num_key_value_heads * config.gemma_expert.head_dim,
            bias=config.gemma_expert.attention_bias,
        )

        # Action Projection
        # self.action_dim = shape_meta[ACTION]["shape"][0]
        self.action_dim = config.output_features[ACTION]["shape"][0]  # TODO: Check if this is correct.
        self.action_in_proj = nn.Linear(
            self.action_dim, config.gemma_expert.hidden_size
        )
        self.action_time_mlp_in = nn.Linear(
            config.gemma_expert.hidden_size * 2, config.gemma_expert.hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            config.gemma_expert.hidden_size, config.gemma_expert.hidden_size
        )
        self.action_out_proj = nn.Linear(
            config.gemma_expert.hidden_size, self.action_dim
        )

        # 5) Flow matching scheduler
        self.noise_scheduler = config.noise_scheduler.build()

        # Logging
        diffusion_params = sum(p.numel() for p in self.action_head.parameters())
        obs_encoder_params = sum(p.numel() for p in self.obs_encoder.parameters())
        total_params = diffusion_params + obs_encoder_params
        logging.info(f"Gemma Expert Model Params: {format_big_number(diffusion_params)}.")
        logging.info(f"Obs Encoder Params: {format_big_number(obs_encoder_params)}.")
        logging.info(f"Total Params: {format_big_number(total_params)}.")

    def embed_obsvervation(
        self, 
        nobs: Dict[str, torch.Tensor],
        batch_size: int,
        device: torch.device
    ):
        # 1. observation preprocessing
        obs_feat = self.obs_encoder(nobs)  # [B, D] or [B, L, D]

        if len(obs_feat.shape) == 2:
            obs_feat = obs_feat.unsqueeze(1)  # convert to (B, 1, D)
        # logging.info(f"Obs feat shape: {obs_feat.shape}")
        num_obs_embeds = obs_feat.shape[1]
        obs_k = self.obs_k_proj(obs_feat)
        obs_v = self.obs_v_proj(obs_feat)
        project_shape = (batch_size, num_obs_embeds, self.config.gemma_expert.num_key_value_heads, self.config.gemma_expert.head_dim)
        obs_kv_cache = {
            "key_states": obs_k.view(*project_shape),
            "value_states": obs_v.view(*project_shape),
        }

        obs_pad_masks = torch.ones(
            batch_size, num_obs_embeds, device=device, dtype=torch.bool
        )  # All embeds are valid
        obs_attn_masks = torch.zeros(
            batch_size, num_obs_embeds, device=device, dtype=torch.bool
        )  # [[0, 0, 0, ...], ...] attend to each other
        return obs_kv_cache, obs_pad_masks, obs_attn_masks

    def embed_action_time(
        self,
        nactions: torch.Tensor,
        timesteps: torch.Tensor,
        batch_size: int,
        device: torch.device | str,
    ):
        action_emb = self.action_in_proj(nactions)
        time_emb = create_sinusoidal_pos_embedding(
            timesteps,
            self.config.gemma_expert.hidden_size,
            min_period=4e-3,
            max_period=4.0,
            device=device,
        ).to(dtype=action_emb.dtype)
        time_emb = time_emb.unsqueeze(1).expand(batch_size, self.config.chunk_size, -1)
        action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)  # [B, chunk_size, hidden_size]

        action_time_pad_masks = torch.ones(
            batch_size, self.config.chunk_size, device=device, dtype=torch.bool
        )  # All embeds are valid
        action_time_attn_mask = torch.zeros(
            batch_size, self.config.chunk_size, device=device, dtype=nactions.dtype
        )
        action_time_attn_mask[:, 0] = 1  # [[1, 0, 0, ...], ...] Forms and block causal attention.
        # action_time_attn_2d_masks = make_att_2d_masks(action_time_pad_masks, action_time_attn_mask)
        return action_time_emb, action_time_pad_masks, action_time_attn_mask
        

    def predict_action(
        self,
        nobs: Dict[str, torch.Tensor],
        # fixed_action_prefix: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        obs_dict: observation dictionary. Only include keys starts with "observation_".
        fixed_action_prefix: unnormalized action prefix
        result: must include "action" key
        """
        device = nobs[next(iter(nobs))].device
        B = nobs[next(iter(nobs))].shape[0]
        obs_kv_cache, obs_pad_masks, _ = self.embed_obsvervation(
            nobs, B, device
        )

        action_shape = (B, self.config.chunk_size, self.action_dim)
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=action_shape,
            dtype=torch.float32,
            device=device,
        )

        x_t = noise
        dt = 1.0 / self.noise_scheduler.num_inference_steps

        for step in range(self.noise_scheduler.num_inference_steps):
            # Following x_0 - noise, x_1 - x_1.
            time_expanded = torch.ones(B, device=device) * step * dt
            v_t = self.denoise_step(
                x_t=x_t,
                timesteps=time_expanded,
                obs_kv_cache=obs_kv_cache,
                obs_pad_masks=obs_pad_masks,
                batch_size=B,
                device=device
            )
            x_t = self.noise_scheduler.step(
                v_t,
                time_expanded,
                x_t,
            ).prev_sample
        return x_t
        

    def compute_loss(self, nbatch: Dict[str, torch.Tensor]):
        device = nbatch[next(iter(nbatch))].device
        nactions = nbatch.pop(ACTION)
        nobs = nbatch
        B = nactions.shape[0]

        obs_kv_cache, obs_pad_masks, _ = self.embed_obsvervation(
            nobs, B, device
        )

        # 2. Prepare flow matching training data
        x_1 = nactions
        noise = torch.randn(x_1.shape, device=x_1.device)
        if self.config.input_perturb > 0:
            noise_perturbed = noise + self.config.input_perturb * torch.randn(
                x_1.shape, device=x_1.device
            )
        else:
            noise_perturbed = noise

        timesteps = self.noise_scheduler.sample_timesteps(bsz=B, device=device)
        x_t = self.noise_scheduler.add_noise(
            x_1, noise_perturbed, timesteps
        )
        u_t = self.noise_scheduler.get_target(x_1, noise)

        v_t = self.denoise_step(
            x_t=x_t,
            timesteps=timesteps,
            obs_kv_cache=obs_kv_cache,
            obs_pad_masks=obs_pad_masks,
            batch_size=B,
            device=device
        )  # [B, chunk_size, action_dim]

        loss = F.mse_loss(v_t, u_t, reduction="none")
        loss = loss.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss

    def denoise_step(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        obs_kv_cache: Dict[str, torch.Tensor],
        obs_pad_masks: torch.Tensor,
        batch_size: int,
        device: torch.device | str,
    ):
        action_time_emb, action_time_pad_masks, action_time_attn_mask = self.embed_action_time(
            x_t, timesteps, batch_size, device
        )
        action_time_attn_2d_masks = make_att_2d_masks(action_time_pad_masks, action_time_attn_mask)  # [B, chunk_size, chunk_size]
        num_obs_embeds = obs_pad_masks.shape[1]
        obs_pad_2d_masks = obs_pad_masks[:, None, :].expand(batch_size, self.config.chunk_size, num_obs_embeds)  # [B, chunk_size, num_obs_embeds]
        full_attn_mask = torch.cat([obs_pad_2d_masks, action_time_attn_2d_masks], dim=2)  # [B, chunk_size, chunk_size + num_obs_embeds]

        # Prepare position ids
        full_pad_masks = torch.cat([obs_pad_masks, action_time_pad_masks], dim=1)  # [B, chunk_size + num_obs_embeds]
        position_ids = torch.cumsum(full_pad_masks, dim=1) - 1  # [B, num_obs_embeds + chunk_size] [0, 1, 2, ...]
        q_position_ids = position_ids[:, -self.config.chunk_size:]  # [B, chunk_size]

        expert_output = self.action_head.forward(
            input_embeds=action_time_emb,
            attention_mask=full_attn_mask,
            position_ids=position_ids,
            q_position_ids=q_position_ids,
            uniform_kv_cache=obs_kv_cache,
        )
        # If dtype of expert ouput does not match the dtype of action_out_proj,
        # we need to cast the dtype of expert_output to the dtype of action_out_proj.
        if expert_output.dtype != self.action_out_proj.weight.dtype:
            expert_output = expert_output.to(dtype=self.action_out_proj.weight.dtype)
        v_t = self.action_out_proj(expert_output)
        return v_t


class DiffPoGemmaExpertPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using a U-Net model and flow matching modeling.
    Observation encoders created with timm.
    """

    config_class = DiffPoGemmaExpertConfig
    name = "diffpo_gemma_expert"

    def __init__(
        self,
        config: DiffPoGemmaExpertConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.diffpo_model = DiffPoGemmaExpertModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        # Initialize an action buffer here during deployment.
        # self.queues = None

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
        # The normalizer is excluded from the optimizer.
        return self.diffpo_model.parameters()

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
