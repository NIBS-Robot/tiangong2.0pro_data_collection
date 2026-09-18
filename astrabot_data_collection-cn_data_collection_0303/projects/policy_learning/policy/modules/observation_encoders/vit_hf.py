'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-18 12:03:30
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-27 00:41:59
FilePath: /rndcode/projects/policy_learning/policy/modules/observation_encoders/vit_hf.py
Description:

This requires the latest transformers >= 4.56.0.dev0
pip install -U transformers@git+https://github.com/huggingface/transformers.git protobuf
'''

import torch
import torch.nn as nn
from typing import List
from dataclasses import dataclass
from transformers import AutoConfig, AutoModel, ViTMAEModel, ViTMAEConfig
from policy_learning.policy.modules.module_config import ModuleConfig
# from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel


OUTPUT_DIM_MAPPING = {
    "google/vit-base-patch16-224": 768,
    "facebook/dinov3-vitb16-pretrain-lvd1689m": 768,
    "facebook/dinov3-vitl16-pretrain-lvd1689m": 1024,
}


@ModuleConfig.register_subclass("vit_hf")
@dataclass
class ViTHFConfig(ModuleConfig):
    model_type: str = "google/vit-base-patch16-224"
    output_projection_dim: int | None = None
    tune_vision_encoder: bool = True
    tune_projection_layer: bool = True
    select_layer: int = -1
    select_token: List[int] | None = None
    model_dtype: str | None = None

    def __post_init__(self):
        self.output_dim = OUTPUT_DIM_MAPPING[self.model_type]

    def build(self, **kwargs) -> "ViTHF":
        if kwargs:
            self._update_config(**kwargs)
        return ViTHF(self)


class ViTHF(nn.Module):
    def __init__(self, config: ViTHFConfig):
        super().__init__()
        self.config = config
        vision_tower_config = AutoConfig.from_pretrained(config.model_type)
        self.vit_vision_tower = AutoModel.from_config(vision_tower_config)
        if "dinov3" in config.model_type:
            self.vit_vision_tower.embeddings.mask_token = None  # TODO: Temp for fixing distributed training.
        if self.config.output_projection_dim is not None:
            self.feature_projection_layer = nn.Linear(
                self.config.output_dim,
                self.config.output_projection_dim,
            )
        else:
            self.feature_projection_layer = None
        self.set_trainable_parameters()

    def init_weights(self):
        # Initialize the feature projection layer, not the vit model.
        if self.feature_projection_layer is not None:
            nn.init.xavier_uniform_(self.feature_projection_layer.weight)
            nn.init.zeros_(self.feature_projection_layer.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.config.tune_vision_encoder:
            self.vit_vision_tower.eval()
        if (
            self.feature_projection_layer is not None
            and not self.config.tune_projection_layer
        ):
            self.feature_projection_layer.eval()
        return self

    def set_trainable_parameters(self):
        for param in self.vit_vision_tower.parameters():
            param.requires_grad = self.config.tune_vision_encoder

        if self.feature_projection_layer is not None:
            for param in self.feature_projection_layer.parameters():
                param.requires_grad = self.config.tune_projection_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.vit_vision_tower(x).last_hidden_state  
        # select layer and tokens
        if self.config.select_token is not None:
            # We may select cls token, registry token, by explicitly specifying the token indices.
            embeddings = embeddings.last_hidden_state[:, self.config.select_token, :]
        if self.feature_projection_layer is not None:
            embeddings = self.feature_projection_layer(embeddings)
        return embeddings


@ModuleConfig.register_subclass("vit_mae")
@dataclass
class ViTMAEEncoderConfig(ModuleConfig):
    model_id: str | None = None
    output_projection_dim: int | None = None
    tune_vision_encoder: bool = False
    tune_projection_layer: bool = True
    # select_layer: int = -1
    select_token: List[int] | None = None
    model_dtype: str | None = None

    # def __post_init__(self):
    #     self.output_dim = OUTPUT_DIM_MAPPING[self.model_type]

    def build(self, **kwargs) -> "ViTMAEEncoder":
        if kwargs:
            self._update_config(**kwargs)
        return ViTMAEEncoder(self)


class ViTMAEEncoder(nn.Module):
    """
    Wraps the ViT-MAE encoder for feature extraction.

    Args:
        checkpoint_path: Hugging Face id or local path to a
            ViTMAEForPreTraining checkpoint.
        config: Optional config override. If None, uses checkpoint config.
    """

    def __init__(
        self,
        config: ViTMAEEncoderConfig,
    ) -> None:
        super().__init__()
        self.config = config
        vision_tower_config = ViTMAEConfig.from_pretrained(config.model_id)
        vision_tower_config.mask_ratio = 0.0
        # Keep only the ViT backbone (embeddings + encoder)
        self.vit_vision_tower = ViTMAEModel(vision_tower_config)
        self.output_dim = self.vit_vision_tower.config.hidden_size
        if self.config.output_projection_dim is not None:
            self.feature_projection_layer = nn.Linear(
                self.output_dim,
                self.config.output_projection_dim,
            )
        else:
            self.feature_projection_layer = None
        self.set_trainable_parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.config.tune_vision_encoder:
            self.vit_vision_tower.eval()
        if (
            self.feature_projection_layer is not None
            and not self.config.tune_projection_layer
        ):
            self.feature_projection_layer.eval()
        return self

    def set_trainable_parameters(self):
        for param in self.vit_vision_tower.parameters():
            param.requires_grad = self.config.tune_vision_encoder

        if self.feature_projection_layer is not None:
            for param in self.feature_projection_layer.parameters():
                param.requires_grad = self.config.tune_projection_layer

    def init_weights(self):
        # Initialize the feature projection layer, not the vit model.
        if self.feature_projection_layer is not None:
            nn.init.xavier_uniform_(self.feature_projection_layer.weight)
            nn.init.zeros_(self.feature_projection_layer.bias)

    def forward(
        self,
        images: torch.Tensor,
        return_patch_embeddings: bool = False,
    ):
        output = self.vit_vision_tower(images).last_hidden_state
        if self.config.select_token is not None:
            output = output[:, self.config.select_token, :]
        if self.config.output_projection_dim is not None:
            output = self.feature_projection_layer(output)
        return output