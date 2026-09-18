"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-22 16:53:49
FilePath: /policy_learning/src/policy_learning/policy/diffpo_value/vit_dit_value_config.py
Description:
1. Flow matching Diffusion policy with ActionDiT as action head.
"""

from typing import List, Dict
from dataclasses import dataclass, field
from robot_common.data_types import ActionType
from robot_common.data_types import FeatureType
from robot_common.data_types import NormalizationMode
from policy_learning.training.optim import AdamWConfig
# from policy_learning.policy.modules import ModuleConfig
from policy_learning.policy.common.policy_configs import (
    PreTrainedConfig,
    PolicyFeatureMeta,
)
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)
from policy_learning.policy.diffpo_value.timm_obs_encoder import TimmObsEncoderConfig
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiTConfig
# from policy_learning.policy.modules.action_head.diffusion.dit.state_action_dit import StateActionDiTConfig


@PreTrainedConfig.register_subclass("diffpo_dit:value")
@dataclass
class DiffPoDiTValueConfig(PreTrainedConfig):
    """
    Diffusion Policy with ActionDiT as diffusion backbone with progress value prediction.
    """
    chunk_size: int = 32
    n_obs_steps: int = 1
    n_action_steps: int = 32
    freq: float = 15.0

    # If using relative action or not.
    use_relative_action: bool = True

    # Task progress prediction settings
    value_mode: str = "progress"  # ["progress", "stage"]
    supervised_value_steps: str = "current"  # ["current", "all"]

    # Empty dicts for input and output features, need to be set in the factory.
    # {FeatureType: {key: shape, ...}, ...}
    input_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    output_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: Dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.Q99,
            ActionType.POSE_GRIPPER: NormalizationMode.Q99,
        }
    )

    # Noise scheduler config:
    noise_scheduler: SchedulerConfig = field(
        default_factory=FmBetaSchedulerConfig
    )

    # The siglip variant of the obs encoder.
    obs_encoder: TimmObsEncoderConfig = field(
        default_factory=lambda: TimmObsEncoderConfig(
            model_name='vit_base_patch16_siglip_224',
            pretrained=True,
            # frozen=False, set in the model as per tune_vision_encoder.
            vision_aggregation='all_tokens',  # "cls" or "all_tokens" or "transformer"
            feature_aggregation='token',
            share_rgb_model=True,
            # n_emb=768,  # n_emb is set as input_embedding_dim.
            feature_projection=False,
            encode_image_only=True  # We place the state encoder outside.
        )
    )

    tune_projector: bool = True
    tune_diffusion_model: bool = True
    tune_vision_encoder: bool = True

    input_embedding_dim: int = 768  # Must be attention_head_dim * num_attention_heads. was 1536
    hidden_size: int = 1024  # hidden size of the linear encoders.
    max_state_dim: int | None = None  # The maximum state dimension.
    add_pos_embed: bool = True
    add_vision_pos_embed: bool = False
    max_seq_len: int = 1024  # The maximum sequence length from input
    max_vision_seq_len: int = 1568  # The maximum sequence length from vision input
    num_timestep_buckets: int = 1000

    # Gemma as denoising model.
    action_head: ActionDiTConfig = field(
        default_factory=lambda: ActionDiTConfig(
            attention_head_dim=48,
            dropout=0.1,  # Is this too large a dropout?
            final_dropout=True,
            interleave_self_attention=True,
            norm_type="ada_norm",
            num_attention_heads=16,  # was 32
            num_layers=24,
            output_dim=1024,
            positional_embeddings=None
        )
    )
    input_perturb: float = 0.0

    # Optimizer config:
    optimizer_lr: float = 1.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    # optionally use different learning rate for pretrained vision encoder.
    # This helps to prevent the pretrained vision encoder from being destroyed.
    optimizer_vision_lr: float | None = 1.0e-5
    optimizer_vision_weight_decay: float | None = 1e-6

    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    use_amp: bool = False

    def __post_init__(self):
        super().__post_init__()
        # if self.n_action_steps > self.chunk_size:
        #     raise ValueError(
        #         f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
        #         f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
        #     )
        if self.input_embedding_dim != self.action_head.num_attention_heads * self.action_head.attention_head_dim:
            raise ValueError(
                f"The input embedding dimension must be equal to the product of the number of attention heads and the attention head dimension."
                f"Got {self.input_embedding_dim} and {self.action_head.num_attention_heads} * {self.action_head.attention_head_dim}."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
        )

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig | None:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )

    def validate_features(self) -> None:
        # Feature validation.
        if len(self.visual_features) == 0 and len(self.state_features) == 0:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")
        # 1. Check that all input images have the same shape.
        first_image_key, first_image_ft = next(iter(self.visual_features.items()))
        for key, image_ft in self.visual_features.items():
            if image_ft != first_image_ft:
                raise ValueError(
                    f"`{key}` with shape {image_ft} does not match `{first_image_key}` with shape {first_image_ft}, \
                        but we expect all image shapes to match."
                )
        return

    @property
    def observation_delta_indices(self) -> List[int]:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

    @property
    def action_delta_indices(self) -> List[int]:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))
