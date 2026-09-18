"""
Author: Junhao Tu
Date: 2025-08-27
LastEditors: Junhao Tu junhao.tu@astrabot.com
LastEditTime: 2025-08-27 10:00:00
FilePath: /rndcode/projects/policy_learning/policy/modules/observation_encoders/clip_encoders.py
Description: CLIP Vision and Text Encoders for LBM Policy
"""

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPTextModel
from typing import Optional
import logging
from dataclasses import dataclass
from policy_learning.policy.modules.module_config import ModuleConfig


@ModuleConfig.register_subclass("clip_hf_vision_encoder")
@dataclass
class CLIPVisionEncoderConfig(ModuleConfig):
    """Configuration for CLIP Vision Encoder"""

    model_name: str = "openai/clip-vit-base-patch16"  # CLIP-ViT-B/16
    tune_vision_encoder: bool = True
    extract_cls_token: bool = True
    output_projection_dim: int | None = None

    def build(self, **kwargs) -> "CLIPVisionEncoder":
        if kwargs:
            self._update_config(**kwargs)
        return CLIPVisionEncoder(self)


@ModuleConfig.register_subclass("clip_hf_text_encoder")
@dataclass
class CLIPTextEncoderConfig(ModuleConfig):
    """Configuration for CLIP Text Encoder"""

    model_name: str = "openai/clip-vit-base-patch32"  # CLIP-ViT-B/32
    tune_text_encoder: bool = False  # Frozen
    tune_projection_layer: bool = True
    output_projection_dim: int = 768  # Project to 768 dim
    extract_eos_token: bool = True

    def build(self, **kwargs) -> "CLIPTextEncoder":
        if kwargs:
            self._update_config(**kwargs)
        return CLIPTextEncoder(self)


class CLIPVisionEncoder(nn.Module):
    """CLIP Vision Encoder for extracting visual features from images"""

    def __init__(self, config: CLIPVisionEncoderConfig):
        super().__init__()
        self.config = config

        # Load CLIP vision model
        self.clip_vision_model = CLIPVisionModel.from_pretrained(config.model_name)

        # Optional projection layer
        if config.output_projection_dim is not None:
            self.projection_layer = nn.Linear(
                self.clip_vision_model.config.hidden_size, config.output_projection_dim
            )
        else:
            self.projection_layer = None

        # Set trainable parameters
        self.set_trainable_parameters()

        logging.info(f"Initialized CLIP Vision Encoder with model: {config.model_name}")
        logging.info(f"Vision hidden size: {self.clip_vision_model.config.hidden_size}")
        logging.info(f"Extract CLS token: {config.extract_cls_token}")

    def set_trainable_parameters(self):
        """Set which parameters are trainable based on config"""
        for param in self.clip_vision_model.parameters():
            param.requires_grad = self.config.tune_vision_encoder

        if self.projection_layer is not None:
            for param in self.projection_layer.parameters():
                param.requires_grad = True  # Projection layer is always trainable

    def train(self, mode: bool = True):
        """Override train mode to handle frozen components"""
        super().train(mode)
        if not self.config.tune_vision_encoder:
            self.clip_vision_model.eval()
        return self

    def init_weights(self):
        """Initialize projection layer weights"""
        if self.projection_layer is not None:
            nn.init.xavier_uniform_(self.projection_layer.weight)
            nn.init.zeros_(self.projection_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CLIP vision encoder

        Args:
            x: Input images of shape (B, C, H, W)

        Returns:
            Visual features of shape (B, hidden_dim) if extract_cls_token=True
            or (B, num_patches + 1, hidden_dim) if extract_cls_token=False
        """
        # Get CLIP vision features
        vision_outputs = self.clip_vision_model(x)

        if self.config.extract_cls_token:
            # Extract CLS token (first token)
            features = vision_outputs.pooler_output  # (B, hidden_dim)
        else:
            # Return all tokens including CLS
            features = (
                vision_outputs.last_hidden_state
            )  # (B, num_patches + 1, hidden_dim)

        # Apply projection if configured
        if self.projection_layer is not None:
            features = self.projection_layer(features)

        return features


class CLIPTextEncoder(nn.Module):
    """CLIP Text Encoder for extracting language features from instructions"""

    def __init__(self, config: CLIPTextEncoderConfig):
        super().__init__()
        self.config = config

        # Load CLIP text model
        self.clip_text_model = CLIPTextModel.from_pretrained(config.model_name)

        # Always add projection layer for text encoder
        self.projection_layer = nn.Linear(
            self.clip_text_model.config.hidden_size, config.output_projection_dim
        )

        # Set trainable parameters
        self.set_trainable_parameters()

        logging.info(f"Initialized CLIP Text Encoder with model: {config.model_name}")
        logging.info(f"Text hidden size: {self.clip_text_model.config.hidden_size}")
        logging.info(f"Output projection dim: {config.output_projection_dim}")
        logging.info(f"Extract EOS token: {config.extract_eos_token}")

    def set_trainable_parameters(self):
        """Set which parameters are trainable based on config"""
        # Text encoder backbone - frozen or tunable based on config
        for param in self.clip_text_model.parameters():
            param.requires_grad = self.config.tune_text_encoder

        # Projection layer - always tunable
        for param in self.projection_layer.parameters():
            param.requires_grad = self.config.tune_projection_layer

    def train(self, mode: bool = True):
        """Override train mode to handle frozen components"""
        super().train(mode)
        if not self.config.tune_text_encoder:
            self.clip_text_model.eval()
        if not self.config.tune_projection_layer:
            self.projection_layer.eval()
        return self

    def init_weights(self):
        """Initialize projection layer weights"""
        nn.init.xavier_uniform_(self.projection_layer.weight)
        nn.init.zeros_(self.projection_layer.bias)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through CLIP text encoder

        Args:
            input_ids: Token IDs of shape (B, seq_len)
            attention_mask: Attention mask of shape (B, seq_len)

        Returns:
            Text features of shape (B, output_projection_dim)
        """
        # Get CLIP text features
        text_outputs = self.clip_text_model(
            input_ids=input_ids, attention_mask=attention_mask
        )

        if self.config.extract_eos_token:
            # Extract pooled output (EOS token representation)
            features = text_outputs.pooler_output  # (B, hidden_dim)
        else:
            # Use last hidden state CLS token
            features = text_outputs.last_hidden_state[:, 0]  # (B, hidden_dim)

        # Apply projection layer
        features = self.projection_layer(features)

        return features
