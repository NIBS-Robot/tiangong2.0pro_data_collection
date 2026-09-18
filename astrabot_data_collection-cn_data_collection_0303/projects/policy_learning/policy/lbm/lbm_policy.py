"""
Author: Junhao Tu
Date: 2025-08-27
LastEditors: Junhao Tu junhao.tu@astrabot.com
LastEditTime: 2025-08-27 10:00:00
FilePath: /rndcode/projects/policy_learning/policy/lbm/lbm_policy.py
Description: LBM (Large Behavior Model) Policy Implementation
 1. Based on vithf_dit_policy.py but with CLIP encoders and specialized DiT
"""

import copy
import torch
from torch import Tensor
import logging
import torch.nn as nn
from einops import rearrange
from transformers import CLIPProcessor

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

from robot_common.constants import ACTION, PROMPT_PREFIX
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.lbm.lbm_policy_config import LBMPolicyConfig
from policy_learning.policy.modules.observation_encoders.clip_encoders import (
    CLIPVisionEncoder,
    CLIPTextEncoder,
)
from policy_learning.policy.modules.action_head.diffusion.dit.lbm_dit import (
    LBMActionHead,
)


class LBMModel(nn.Module):
    """LBM Model with CLIP encoders and DiT action head"""

    def __init__(self, config: LBMPolicyConfig):
        super().__init__()
        self.config = config

        # Initialize CLIP processors for text tokenization
        self.clip_processor = CLIPProcessor.from_pretrained(
            config.text_encoder.model_name, use_fast=True
        )

        # Visual encoders (CLIP-ViT-B/16)
        self.visual_encoders: nn.ModuleDict[str, CLIPVisionEncoder] = (
            self._make_visual_encoders()
        )

        # Text encoder (CLIP-ViT-B/32)
        self.text_encoder: CLIPTextEncoder = config.text_encoder.build()

        # Action head (LBM DiT) - with correct conditioning dimension
        self.action_head: LBMActionHead = config.action_head.build()

        logging.info("Initialized LBM Model")
        logging.info(f"Visual encoders: {len(self.visual_encoders)}")
        logging.info(f"Share visual encoder: {config.share_obs_encoder}")

    def _make_visual_encoders(self):
        """Create visual encoders based on configuration"""
        model_mapping = {}
        clip_vision_encoder = self.config.vision_encoder.build()

        if self.config.share_obs_encoder:
            # Share the same encoder for all visual features
            for feature_key in self.config.visual_features.keys():
                model_mapping[feature_key] = clip_vision_encoder
        else:
            if self.config.obs_encoder_group is None:
                # Use different encoders for each visual feature
                for feature_key in self.config.visual_features.keys():
                    model_mapping[feature_key] = copy.deepcopy(clip_vision_encoder)
            else:
                # Use different encoders for each group of visual features
                for group in self.config.obs_encoder_group:
                    this_encoder_copy = copy.deepcopy(clip_vision_encoder)
                    for feature_key in group:
                        model_mapping[feature_key] = this_encoder_copy

        # Sanity check
        assert len(model_mapping) == len(self.config.visual_features), (
            f"All visual features must be mapped to an encoder. Missing: {set(self.config.visual_features.keys()) - set(model_mapping.keys())}"
        )

        return nn.ModuleDict(model_mapping)

    def init_weights(self):
        """Initialize model weights"""
        for encoder in self.visual_encoders.values():
            if hasattr(encoder, "init_weights"):
                encoder.init_weights()

        if hasattr(self.text_encoder, "init_weights"):
            self.text_encoder.init_weights()

        if hasattr(self.action_head, "init_weights"):
            self.action_head.init_weights()

    def encode_visual_features(self, nbatch: dict[str, Tensor]) -> Tensor:
        """
        Encode visual features using CLIP vision encoders

        Args:
            nbatch: Batch dictionary containing visual features

        Returns:
            visual_features: Concatenated visual features of shape (B, n_views, feature_dim)
        """
        visual_features_list = []
        B, T = nbatch[next(iter(self.config.visual_features.keys()))].shape[:2]

        for feature_key in self.config.visual_features.keys():
            # Aggregate images across time: (B, T, C, H, W) -> (B*T, C, H, W)
            aggregated_images = rearrange(
                nbatch[feature_key], "b t c h w -> (b t) c h w"
            )

            # Extract CLIP features (CLS token)
            clip_features = self.visual_encoders[feature_key](
                aggregated_images
            )  # (B*T, feature_dim)

            # Reshape back: (B*T, feature_dim) -> (B, T, feature_dim)
            clip_features = rearrange(clip_features, "(b t) d -> b t d", b=B, t=T)

            visual_features_list.append(clip_features)

        # Concatenate features from all views: (B, T, n_views * feature_dim)
        visual_features = torch.cat(visual_features_list, dim=-1)

        return visual_features

    def encode_text_features(self, language_instructions: list[str]) -> Tensor:
        """
        Encode language instructions using CLIP text encoder

        Args:
            language_instructions: List of language instructions

        Returns:
            text_features: Text features of shape (B, text_feature_dim)
        """
        # Tokenize text
        text_inputs = self.clip_processor.tokenizer(
            language_instructions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,  # CLIP's max sequence length
        )

        # Move to device
        device = next(self.text_encoder.parameters()).device
        input_ids = text_inputs["input_ids"].to(device)
        attention_mask = text_inputs["attention_mask"].to(device)

        # Extract text features
        text_features = self.text_encoder(input_ids, attention_mask)

        return text_features

    def create_observation_conditioning(
        self, visual_features: Tensor, text_features: Tensor, proprioception: Tensor
    ) -> Tensor:
        """
        Create observation conditioning by concatenating features from n_obs_steps consecutive timesteps

        Args:
            visual_features: Visual features of shape (B, T, visual_dim)
            text_features: Text features of shape (B, text_dim)
            proprioception: Proprioception features of shape (B, T, proprio_dim)

        Returns:
            obs_conditioning: Concatenated conditioning of shape (B, conditioning_dim)
            Format: [vis_t1, vis_t2, ..., vis_tn, text, proprio_t1, proprio_t2, ..., proprio_tn]
        """
        B, T = visual_features.shape[:2]
        n_obs_steps = self.config.n_obs_steps

        # Extract last n_obs_steps timesteps
        if T >= n_obs_steps:
            # Take the last n_obs_steps timesteps
            visual_steps = [
                visual_features[:, -(n_obs_steps - i)] for i in range(n_obs_steps)
            ]
            proprio_steps = [
                proprioception[:, -(n_obs_steps - i)] for i in range(n_obs_steps)
            ]
        else:
            # If not enough timesteps, repeat the last available timestep
            visual_steps = [visual_features[:, -1]] * n_obs_steps
            proprio_steps = [proprioception[:, -1]] * n_obs_steps

        # Handle text features - ensure proper batch dimension
        if text_features.dim() == 1:
            # If text_features is (text_dim,), expand to (B, text_dim)
            text_batch = text_features.unsqueeze(0).expand(B, -1)
        elif text_features.shape[0] == 1 and B > 1:
            # If text_features is (1, text_dim), expand to (B, text_dim)
            text_batch = text_features.expand(B, -1)
        elif text_features.shape[0] == B:
            # Already correct batch size
            text_batch = text_features
        else:
            # Fallback: assume text is the same for all batch items
            text_batch = text_features.expand(B, -1)

        # Concatenate in the order: [vis_1, ..., vis_n, text, proprio_1, ..., proprio_n]
        obs_conditioning = torch.cat(
            [
                *visual_steps,  # All visual timesteps
                text_batch,  # Text features (shared across timesteps)
                *proprio_steps,  # All proprioception timesteps
            ],
            dim=-1,
        )

        return obs_conditioning

    def _validate_conditioning_dim(self, obs_conditioning: Tensor):
        """Validate that conditioning dimension matches expected size"""
        actual_conditioning_dim = obs_conditioning.shape[-1]
        expected_conditioning_dim = self.config.calculate_conditioning_dim()

        if actual_conditioning_dim != expected_conditioning_dim:
            raise ValueError(
                f"Conditioning dimension mismatch: expected {expected_conditioning_dim}, "
                f"got {actual_conditioning_dim}. Please check your visual_features configuration."
            )

        logging.info(f"Conditioning dimension validated: {actual_conditioning_dim}")

    def forward(
        self, nbatch: dict[str, Tensor], language_instructions: list[str]
    ) -> Tensor:
        """
        Forward pass for training

        Args:
            nbatch: Batch dictionary containing observations and actions
            language_instructions: List of language instructions

        Returns:
            loss: Training loss
        """
        # Encode visual features
        visual_features = self.encode_visual_features(nbatch)

        # Encode text features
        text_features = self.encode_text_features(language_instructions)

        # Get proprioception (EE-Pose, etc.)
        proprioception = nbatch["observation_states"]

        # Create observation conditioning
        obs_conditioning = self.create_observation_conditioning(
            visual_features, text_features, proprioception
        )

        # Validate conditioning dimension (only in debug mode)
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            self._validate_conditioning_dim(obs_conditioning)

        # Forward through action head
        loss, _ = self.action_head(nbatch, obs_conditioning)

        return loss

    def predict_action(
        self, nbatch: dict[str, Tensor], language_instructions: list[str]
    ) -> Tensor:
        """
        Predict actions during inference

        Args:
            nbatch: Batch dictionary containing observations
            language_instructions: List of language instructions

        Returns:
            actions: Predicted actions of shape (B, chunk_size, action_dim)
        """
        # Encode features
        visual_features = self.encode_visual_features(nbatch)
        text_features = self.encode_text_features(language_instructions)

        # Get proprioception
        proprioception = nbatch["observation_states"]
        print(proprioception.shape)
        # Create observation conditioning
        obs_conditioning = self.create_observation_conditioning(
            visual_features, text_features, proprioception
        )

        # Validate conditioning dimension (only in debug mode)
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            self._validate_conditioning_dim(obs_conditioning)

        # Predict actions
        actions = self.action_head.predict_action(
            obs_conditioning=obs_conditioning,
            chunk_size=self.config.chunk_size,
            action_dim=self.config.max_action_dim,
        )

        return actions


class LBMPolicy(PreTrainedPolicy):
    """
    LBM (Latent Diffusion-based Behavior Model) Policy
    Uses CLIP encoders and DiT with adaLN conditioning
    """

    config_class = LBMPolicyConfig
    name = "lbm_policy"

    def __init__(
        self,
        config: LBMPolicyConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # Initialize model
        self.model = LBMModel(config)

        # Initialize normalizer
        self.normalizer = LinearNormalizer()

        # Log parameter counts
        vision_params = sum(p.numel() for p in self.model.visual_encoders.parameters())
        text_params = sum(p.numel() for p in self.model.text_encoder.parameters())
        action_head_params = sum(p.numel() for p in self.model.action_head.parameters())
        total_params = vision_params + text_params + action_head_params

        logging.info(f"LBM Policy initialized with {total_params:,} total parameters")
        logging.info(f"  Vision encoders: {vision_params:,} parameters")
        logging.info(f"  Text encoder: {text_params:,} parameters")
        logging.info(f"  Action head (DiT): {action_head_params:,} parameters")

    def get_optim_params(self):
        """
        Get optimizer parameter groups with different learning rates
        """

        decay_parameters = get_parameter_names(
            model=self.model, forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        # Main model parameters (excluding vision encoders and text encoder)
        main_no_decay = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "visual_encoders" not in n
                and "text_encoder" not in n
                and n not in decay_parameters
                and p.requires_grad
            ],
            "weight_decay": 0.0,
        }
        main_decay = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "visual_encoders" not in n
                and "text_encoder" not in n
                and n in decay_parameters
                and p.requires_grad
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        # Vision encoder parameters (with different learning rate)
        if self.config.optimizer_vision_lr is not None:
            vision_decay = {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad
                    and "visual_encoders" in n
                    and n in decay_parameters
                ],
                "weight_decay": self.config.optimizer_vision_weight_decay,
                "lr": self.config.optimizer_vision_lr,
            }
            vision_no_decay = {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad
                    and "visual_encoders" in n
                    and n not in decay_parameters
                ],
                "weight_decay": 0.0,
                "lr": self.config.optimizer_vision_lr,
            }

            # Text encoder projection layer parameters (clip_text_model is frozen)
            text_projection_params = {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad and "text_encoder.projection_layer" in n
                ],
                "weight_decay": self.config.optimizer_weight_decay,
            }

            optimizer_grouped_parameters = [
                main_no_decay,
                main_decay,
                vision_decay,
                vision_no_decay,
                text_projection_params,
            ]
        else:
            # Uniform learning rate - add vision and text parameters to main groups
            main_no_decay["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "visual_encoders" in n
                    and p.requires_grad
                    and n not in decay_parameters
                ]
            )
            main_decay["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "visual_encoders" in n
                    and p.requires_grad
                    and n in decay_parameters
                ]
            )

            # Add text encoder projection layer parameters (clip_text_model is frozen)
            main_decay["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "text_encoder.projection_layer" in n and p.requires_grad
                ]
            )

            optimizer_grouped_parameters = [
                main_no_decay,
                main_decay,
            ]

        return optimizer_grouped_parameters

    def _extract_language_instructions(
        self, batch: dict[str, torch.Tensor]
    ) -> list[str]:
        """
        Extract language instructions from batch dictionary

        Args:
            batch: Batch dictionary that may contain language instructions

        Returns:
            language_instructions: List of language instruction strings

        Raises:
            ValueError: If no language instructions found and no fallback available
        """
        language_instructions = None

        # Try different possible keys for language instructions
        possible_keys = [PROMPT_PREFIX, "language_instruction", "instruction", "task"]

        for key in possible_keys:
            if key in batch:
                language_instructions = batch.pop(key)
                logging.debug(f"Found language instructions under key: '{key}'")
                break

        if language_instructions is None:
            raise ValueError(
                f"No language instructions found in batch. "
                f"Expected one of: {possible_keys}. "
                f"Available keys: {list(batch.keys())}"
            )

        # Convert to list of strings if needed
        if isinstance(language_instructions, torch.Tensor):
            if language_instructions.dtype == torch.long:
                # If it's token IDs, we can't convert directly - this suggests preprocessing issue
                raise ValueError(
                    "Language instructions are token IDs (torch.long). "
                    "Expected text strings. Please check data preprocessing."
                )
            else:
                # Convert tensor to list of strings
                language_instructions = [
                    str(inst.item() if inst.numel() == 1 else inst)
                    for inst in language_instructions
                ]
        elif isinstance(language_instructions, (list, tuple)):
            # Ensure all elements are strings
            language_instructions = [str(inst) for inst in language_instructions]
        elif isinstance(language_instructions, str):
            # Single string - assume same for all batch items
            batch_size = next(iter(batch.values())).shape[0]
            language_instructions = [language_instructions] * batch_size
        else:
            raise ValueError(
                f"Unsupported language instruction format: {type(language_instructions)}. "
                f"Expected list, tensor, or string."
            )

        # Validate batch size consistency
        expected_batch_size = next(iter(batch.values())).shape[0]
        if len(language_instructions) != expected_batch_size:
            raise ValueError(
                f"Language instructions batch size ({len(language_instructions)}) "
                f"doesn't match expected batch size ({expected_batch_size})"
            )

        # Validate that instructions are not empty
        if any(not inst.strip() for inst in language_instructions):
            logging.warning("Some language instructions are empty or whitespace-only")

        return language_instructions

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        """
        Forward pass for training

        Args:
            batch: Batch dictionary containing observations, actions, and language instructions

        Returns:
            loss: Training loss
            output_dict: None (not used)
        """
        # Extract language instructions using proper validation
        language_instructions = self._extract_language_instructions(batch)

        # Normalize batch
        batch = self.normalizer.normalize(batch)

        # Forward through model
        loss = self.model(batch, language_instructions)

        return loss, None

    @torch.no_grad
    def predict_action(self, batch: dict[str, torch.Tensor]) -> ActionPredictionOutput:
        """
        Predict actions for inference

        Args:
            batch: Batch dictionary containing observations and language instructions

        Returns:
            ActionPredictionOutput containing predicted actions
        """
        # Extract language instructions using proper validation
        language_instructions = self._extract_language_instructions(batch)

        # Normalize batch
        batch = self.normalizer.normalize(batch)

        # Predict actions
        naction = self.model.predict_action(batch, language_instructions)

        # Unnormalize actions
        action = self.normalizer[ACTION].unnormalize(naction)

        return ActionPredictionOutput(action=action)
