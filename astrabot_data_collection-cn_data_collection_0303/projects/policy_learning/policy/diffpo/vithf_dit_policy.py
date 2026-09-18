"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 18:18:51
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/diffpo_unet_policy.py
Description:
1. Flow matching Diffusion policy with ActionDiT as action head.
"""

import copy
import torch
from torch import Tensor
import logging
import torch.nn as nn

# from typing import Dict, Any, List, Set
from einops import rearrange

try:
    # For transformers 4.51.x
    from transformers.trainer import (
        ALL_LAYERNORM_LAYERS,
        get_parameter_names,
    )
except ImportError:
    # For transformers >= 4.52.x
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
    from transformers.trainer_pt_utils import get_parameter_names
from robot_common.constants import ACTION

# from torch.nn import functional as F
# from robot_common.constants import OBS_STATE_PREFIX
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.dit_policy_config import DiffPoViTDiTConfig
from policy_learning.policy.modules.observation_encoders.vit_hf import ViTHF
from policy_learning.policy.modules.action_head.diffusion.dit.state_action_dit import (
    StateActionDiT,
)


class DiffPoViTDiTModel(nn.Module):
    def __init__(self, config: DiffPoViTDiTConfig):
        super().__init__()
        self.config = config
        self.visual_encoders: nn.ModuleDict[str, ViTHF] = self._make_encoders_groups()
        self.action_head: StateActionDiT = (
            self.config.action_head.build()
        )  # ACTION HEAD
        # self.encoder_groups: List[Set[str]] = self._make_encoder_groups()

    def _make_encoders_groups(self):
        model_mapping = {}
        vit = self.config.obs_encoder.build()
        if self.config.share_obs_encoder:
            # share the same encoder for all the visual features.
            for feature_key in self.config.visual_features.keys():
                model_mapping[feature_key] = vit
        else:
            if self.config.obs_encoder_group is None:
                # use different encoders for each visual feature.
                for feature_key in self.config.visual_features.keys():
                    model_mapping[feature_key] = copy.deepcopy(vit)
            else:
                # use different encoders for each group of visual features.
                for group in self.config.obs_encoder_group:
                    this_vit_copy = copy.deepcopy(vit)
                    for feature_key in group:
                        model_mapping[feature_key] = this_vit_copy
        # Sanity check: all the visual features must be mapped to a vit encoder.
        assert len(model_mapping) == len(self.config.visual_features), (
            "All the visual features must be mapped to a vit encoder, missing features: {}".format(
                set(self.config.visual_features.keys()) - set(model_mapping.keys())
            )
        )
        return nn.ModuleDict(model_mapping)

    def init_weights(self):
        for vit in self.visual_encoders.values():
            if hasattr(vit, "init_weights"):
                vit.init_weights()
        if hasattr(self.action_head, "init_weights"):
            self.action_head.init_weights()

    def encode_vision_features(
        self, nbatch: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        embedding_list = []  # N modalities x (B, emb, dim)
        attn_mask_list = []  # N modalities x (B, emb)
        B, T = nbatch[next(iter(self.config.visual_features.keys()))].shape[:2]
        for feature_key in self.config.visual_features.keys():
            aggragated_images = rearrange(
                nbatch[feature_key], "b t c h w -> (b t) c h w"
            )  # (B, T, c, h, w) -> (B*T, c, h, w)
            feature_embs = self.visual_encoders[feature_key](
                aggragated_images
            )  # (B*T, n_emb, dim)
            n_emb = feature_embs.shape[1]
            feature_embs = rearrange(
                feature_embs, "(b t) n d -> b (t n) d", b=B, t=T
            )  # (B, T*n_emb, dim)
            embedding_list.append(feature_embs)
            # Construct the attention mask.
            if f"padding_mask_{feature_key}" in nbatch:
                this_attn_mask = ~nbatch[f"padding_mask_{feature_key}"].bool()  # (B, T)
                this_attn_mask = this_attn_mask.repeat_interleave(
                    n_emb, dim=1
                )  # (B, n_emb*T)
            else:
                this_attn_mask = torch.ones(
                    B,
                    feature_embs.shape[1],
                    dtype=torch.bool,
                    device=feature_embs.device,
                )  # (Bsz, emb)
            attn_mask_list.append(this_attn_mask)
        embedding_list = torch.cat(embedding_list, dim=1)  # (B, n_views*T*n_emb, dim)
        attn_mask_list = torch.cat(attn_mask_list, dim=1)  # (B, n_views*T*n_emb)
        return embedding_list, attn_mask_list

    def forward(
        self, nbatch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        # Get the image observations from the batch.
        visual_embeddings, visual_attn_mask = self.encode_vision_features(nbatch)
        loss, _ = self.action_head(
            nbatch,  # Pass in the low dim states.
            encoder_hidden_states=visual_embeddings,
            encoder_attention_mask=visual_attn_mask,
        )
        return loss

    def predict_action(
        self,
        nbatch: dict[str, Tensor],
    ) -> torch.Tensor:
        visual_embeddings, visual_attn_mask = self.encode_vision_features(nbatch)
        nactions = self.action_head.predict_action(
            nbatch,
            encoder_hidden_states=visual_embeddings,
            encoder_attention_mask=visual_attn_mask,
            chunk_size=self.config.chunk_size,
            action_dim=self.config.action_dim,
        )
        return nactions


class DiffPoViTDiTPolicy(PreTrainedPolicy):
    """
    Diffusion Policy with a ViT loading from HuggingFace and a DiT action head.
    """

    config_class = DiffPoViTDiTConfig
    name = "diffpo_vit_dit"

    def __init__(
        self,
        config: DiffPoViTDiTConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.model = DiffPoViTDiTModel(config)

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        obs_encoder_params = sum(
            p.numel() for p in self.model.visual_encoders.parameters()
        )
        dit_params = sum(p.numel() for p in self.model.action_head.parameters())
        logging.info(f"Total parameters: {obs_encoder_params + dit_params}")
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"ActionDiT action head parameters: {dit_params}")

    def get_optim_params(self):
        """
        This long code is just for excluding the bias and layernorm parameters.
        and also for optionally using different learning rate for pretrained vision encoder.
        """
        decay_parameters = get_parameter_names(
            model=self.model, forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        # Prepare the parameters outside of the vit encoders.
        optim_no_decay_group = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "visual_encoders" not in n
                and n not in decay_parameters
                and p.requires_grad
            ],
            "weight_decay": 0.0,
        }
        optim_decay_group = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "visual_encoders" not in n
                and n in decay_parameters
                and p.requires_grad
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        if self.config.optimizer_vision_lr is not None:
            # Use different learning rate for pretrained part of vision tower parameters.
            vision_tower_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "visual_encoders" in n
                and n in decay_parameters
                and "vit_vision_tower" in n
            ]
            vision_tower_no_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "visual_encoders" in n
                and n not in decay_parameters
                and "vit_vision_tower" in n
            ]
            # Feature projection layer parameters.
            other_vision_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "visual_encoders" in n
                and n in decay_parameters
                and "vit_vision_tower" not in n
            ]
            other_vision_no_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "visual_encoders" in n
                and n not in decay_parameters
                and "vit_vision_tower" not in n
            ]

            # Add the non-pretrained vision tower parameters, which are used for feature projection.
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
            optim_no_decay_group["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "visual_encoders" in n
                    and p.requires_grad
                    and n not in decay_parameters
                ]
            )
            optim_decay_group["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "visual_encoders" in n
                    and p.requires_grad
                    and n in decay_parameters
                ]
            )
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
        loss = self.model(batch)
        # no output_dict so returning None
        return loss, None

    @torch.no_grad
    def predict_action(self, batch: dict[str, torch.Tensor]) -> ActionPredictionOutput:
        """
        For inference - prediction action from observation.
        """
        # print(f"Predict action batch before normalization: {batch[ACTION]}")
        batch = self.normalizer.normalize(batch)
        # print(f"Predict action batch after normalization: {batch[ACTION]}")
        naction = self.model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        return ActionPredictionOutput(action=action)
