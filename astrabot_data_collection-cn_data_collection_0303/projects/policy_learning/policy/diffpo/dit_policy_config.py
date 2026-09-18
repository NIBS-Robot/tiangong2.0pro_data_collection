"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-18 15:30:00
FilePath: /rndcode/projects/policy_learning/policy/diffpo/dit_policy_config.py
Description:
1. Flow matching Diffusion policy with ActionDiT as action head.
"""

from typing import List, Set, Dict
from dataclasses import dataclass, field
from robot_common.data_types import ActionType
from robot_common.data_types import FeatureType
from robot_common.data_types import NormalizationMode
from policy_learning.training.optim import AdamWConfig
from policy_learning.policy.modules import ModuleConfig
# from policy_learning.policy.modules.language import LlamaEncoderConfig
from policy_learning.policy.common.policy_configs import (
    PreTrainedConfig,
    PolicyFeatureMeta,
)
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.observation_encoders.vit_hf import ViTHFConfig
from policy_learning.policy.modules.observation_encoders.vit_hf import ViTMAEEncoderConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoderConfig
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiTConfig
from policy_learning.policy.modules.action_head.diffusion.dit.state_action_dit import StateActionDiTConfig


@PreTrainedConfig.register_subclass("diffpo_dit")
@dataclass
class DiffPoDiTConfig(PreTrainedConfig):
    """
    Diffusion Policy with ActionDiT as diffusion backbone.
    """
    chunk_size: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 16
    freq: float = 15.0

    # If using relative action or not.
    use_relative_action: bool = True

    # Empty dicts for input and output features, need to be set in the factory.
    # {FeatureType: {key: shape, ...}, ...}
    input_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    output_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: Dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.MIN_MAX,
            ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
        }
    )

    # Noise scheduler config:
    noise_scheduler: SchedulerConfig = field(
        default_factory=FmBetaSchedulerConfig
    )

    # # Vision backbone configs:
    # obs_encoder: TimmObsEncoderConfig = field(
    #     default_factory=lambda: TimmObsEncoderConfig(
    #         model_name="resnet34",
    #         pretrained=False,
    #         use_group_norm=True,
    #         vision_aggregation="attention_pool_2d",
    #         feature_aggregation="all",
    #         downsample_ratio=16,
    #         share_rgb_model=False,
    #         feature_projection=False,
    #         lowdim_embed_dims=(128, 32) 
    #     )
    # )

    # The siglip variant of the obs encoder.
    obs_encoder: TimmObsEncoderConfig = field(
        default_factory=lambda: TimmObsEncoderConfig(
            model_name='vit_base_patch16_siglip_224',
            pretrained=True,
            # frozen=False, set in the model as per tune_vision_encoder.
            vision_aggregation='all_tokens',  # "cls" or "all_tokens"
            feature_aggregation='token',
            share_rgb_model=True,
            # n_emb=768,  # n_emb is set as input_embedding_dim.
            feature_projection=True,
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
    max_seq_len: int = 1024  # The maximum sequence length from input
    num_timestep_buckets: int = 1000

    # Gemma as denoising model.
    action_head: ActionDiTConfig = field(
        default_factory=lambda: ActionDiTConfig(
            attention_head_dim=48,
            dropout=0.2,  # Is this too large a dropout?
            final_dropout=True,
            interleave_self_attention=True,
            norm_type="ada_norm",
            num_attention_heads=16,  # was 32
            num_layers=16,
            output_dim=1024,
            positional_embeddings=None
        )
    )

    input_perturb: float = 0.1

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
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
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


@PreTrainedConfig.register_subclass("diffpo_dit_flag")
@dataclass
class DiffPoDiTFlagConfig(PreTrainedConfig):
    """
    Diffusion Policy with ActionDiT as diffusion backbone.
    """
    chunk_size: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 16
    freq: float = 15.0

    # If using relative action or not.
    use_relative_action: bool = True

    # Empty dicts for input and output features, need to be set in the factory.
    # {FeatureType: {key: shape, ...}, ...}
    input_features: dict = field(default_factory=dict)
    output_features: dict = field(default_factory=dict)

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: dict[str, NormalizationMode] = field(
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
            vision_aggregation='all_tokens',  # "cls" or "all_tokens"
            feature_aggregation='token',
            share_rgb_model=True,
            # n_emb=768,  # n_emb is set as input_embedding_dim.
            feature_projection=True,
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
    max_seq_len: int = 1024  # The maximum sequence length from input
    num_timestep_buckets: int = 1000

    # Gemma as denoising model.
    action_head: ActionDiTConfig = field(
        default_factory=lambda: ActionDiTConfig(
            attention_head_dim=48,
            dropout=0.2,  # Is this too large a dropout?
            final_dropout=True,
            interleave_self_attention=True,
            norm_type="ada_norm",
            num_attention_heads=16,  # was 32
            num_layers=16,
            output_dim=1024,
            positional_embeddings=None
        )
    )

    input_perturb: float = 0.1

    # Optimizer config:
    optimizer_lr: float = 3.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    # optionally use different learning rate for pretrained vision encoder.
    # This helps to prevent the pretrained vision encoder from being destroyed.
    optimizer_vision_lr: float | None = 3.0e-5
    optimizer_vision_weight_decay: float | None = 1e-6

    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500
    
    # task state progress loss add threshold
    task_state_loss_threshold: float = 0.075

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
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
    def observation_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

    @property
    def action_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))


@PreTrainedConfig.register_subclass("diffpo_vit_dit")
@dataclass
class DiffPoViTDiTConfig(PreTrainedConfig):
    """
    TODO: This is a experimental implementation getting rid of the timm obs encoder.
    """
    chunk_size: int = 50
    n_obs_steps: int = 2
    n_action_steps: int = 50
    freq: float = 15.0

    # If using relative action or not.
    use_relative_action: bool = True

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MEAN_STD,
            FeatureType.STATE: NormalizationMode.MIN_MAX,
            ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
        }
    )

    # Specify which of the observations will share the same encoder.
    # If None and share_obs_encoder is True, all the observation will use the same encoder.
    # If None and share_obs_encoder is False, each observation will use a different encoder.
    share_obs_encoder: bool = True
    obs_encoder_group: List[Set[str]] | None = None

    # Noise scheduler config:
    noise_scheduler: SchedulerConfig = field(
        default_factory=FmBetaSchedulerConfig
    )

    # The siglip variant of the obs encoder.
    obs_encoder: ViTHFConfig = field(
        default_factory=lambda: ViTHFConfig(
            model_type="facebook/dinov3-vitb16-pretrain-lvd1689m",
            tune_vision_encoder=True,
            tune_projection_layer=True,
            output_projection_dim=768,  # No projection.
        )
    )

    action_head: ModuleConfig = field(
        default_factory=lambda: StateActionDiTConfig(
            dit=ActionDiTConfig(
                attention_head_dim=48,  # Match 1 = attention_head_dim * num_attention_heads
                dropout=0.2,
                final_dropout=True,
                interleave_self_attention=True,
                norm_type="ada_norm",
                num_attention_heads=16,  # Match 1 = attention_head_dim * num_attention_heads
                num_layers=16,
                output_dim=1024,
                positional_embeddings=None
            ),
            input_hidden_size=768,  # Match 1
            state_action_hidden_size=1024,
            num_timestep_buckets=1000,
            max_state_dim=34,
            max_action_dim=20,
            max_chunk_size=50,  # For positional encoding.
        )
    )

    input_perturb: float = 0.1

    # Optimizer config:
    optimizer_lr: float = 3.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    # optionally use different learning rate for pretrained vision encoder.
    # This helps to prevent the pretrained vision encoder from being destroyed.
    optimizer_vision_lr: float | None = 3.0e-5
    optimizer_vision_weight_decay: float | None = 1e-6

    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        # The share_obs_encoder and obs_encoder_group are mutually exclusive.
        if self.share_obs_encoder and self.obs_encoder_group is not None:
            raise ValueError(
                "The share_obs_encoder and obs_encoder_group are mutually exclusive."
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
    def observation_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

    @property
    def action_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))


@PreTrainedConfig.register_subclass("diffpo_vitmae_dit")
@dataclass
class DiffPoViTMAEDiTConfig(PreTrainedConfig):
    """
    TODO: This is a experimental implementation getting rid of the timm obs encoder.
    """
    chunk_size: int = 50
    n_obs_steps: int = 2
    n_action_steps: int = 50
    freq: float = 15.0

    # If using relative action or not.
    use_relative_action: bool = True

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MEAN_STD,
            FeatureType.STATE: NormalizationMode.MIN_MAX,
            ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
        }
    )

    # Specify which of the observations will share the same encoder.
    # If None and share_obs_encoder is True, all the observation will use the same encoder.
    # If None and share_obs_encoder is False, each observation will use a different encoder.
    share_obs_encoder: bool = True
    obs_encoder_group: List[Set[str]] | None = None

    # Noise scheduler config:
    noise_scheduler: SchedulerConfig = field(
        default_factory=FmBetaSchedulerConfig
    )

    # The siglip variant of the obs encoder.
    obs_encoder: ViTMAEEncoderConfig = field(
        default_factory=lambda: ViTMAEEncoderConfig(
            model_id=None,
            tune_vision_encoder=False,
            tune_projection_layer=True,
            output_projection_dim=768,  # No projection.
        )
    )

    action_head: ModuleConfig = field(
        default_factory=lambda: StateActionDiTConfig(
            dit=ActionDiTConfig(
                attention_head_dim=48,  # Match 1 = attention_head_dim * num_attention_heads
                dropout=0.2,
                final_dropout=True,
                interleave_self_attention=True,
                norm_type="ada_norm",
                num_attention_heads=16,  # Match 1 = attention_head_dim * num_attention_heads
                num_layers=16,
                output_dim=1024,
                positional_embeddings=None
            ),
            input_hidden_size=768,  # Match 1
            state_action_hidden_size=1024,
            num_timestep_buckets=1000,
            max_state_dim=34,
            max_action_dim=20,
            max_chunk_size=50,  # For positional encoding.
        )
    )

    input_perturb: float = 0.1

    # Optimizer config:
    optimizer_lr: float = 3.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    # optionally use different learning rate for pretrained vision encoder.
    # This helps to prevent the pretrained vision encoder from being destroyed.
    optimizer_vision_lr: float | None = 3.0e-5
    optimizer_vision_weight_decay: float | None = 1e-6

    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        # The share_obs_encoder and obs_encoder_group are mutually exclusive.
        if self.share_obs_encoder and self.obs_encoder_group is not None:
            raise ValueError(
                "The share_obs_encoder and obs_encoder_group are mutually exclusive."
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
    def observation_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

    @property
    def action_delta_indices(self) -> list:
        # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))


# @PreTrainedConfig.register_subclass("vit_lang_dit")
# @dataclass
# class VitLanguageDiTConfig(PreTrainedConfig):
#     """
#     Diffusion Policy with ActionDiT as diffusion backbone.
#     """
#     chunk_size: int = 32
#     n_obs_steps: int = 1
#     n_action_steps: int = 16
#     freq: float = 15.0

#     # If using relative action or not.
#     use_relative_action: bool = True

#     # Empty dicts for input and output features, need to be set in the factory.
#     # {FeatureType: {key: shape, ...}, ...}
#     input_features: dict = field(default_factory=dict)
#     output_features: dict = field(default_factory=dict)

#     # Normalization mapping: TODO: Not detailed enough.
#     normalization_mapping: dict[str, NormalizationMode] = field(
#         default_factory=lambda: {
#             FeatureType.VISUAL: NormalizationMode.MIN_MAX,
#             FeatureType.STATE: NormalizationMode.Q99,
#             ActionType.POSE_GRIPPER: NormalizationMode.Q99,
#         }
#     )

#     # Whether to use long horizon training.
#     # long_horizon_training: bool = True  # TODO: Moved to train config.

#     # Noise scheduler config:
#     noise_scheduler: SchedulerConfig = field(
#         default_factory=FmBetaSchedulerConfig
#     )

#     # # Vision backbone configs:
#     # obs_encoder: TimmObsEncoderConfig = field(
#     #     default_factory=lambda: TimmObsEncoderConfig(
#     #         model_name="resnet34",
#     #         pretrained=False,
#     #         use_group_norm=True,
#     #         vision_aggregation="attention_pool_2d",
#     #         feature_aggregation="all",
#     #         downsample_ratio=16,
#     #         share_rgb_model=False,
#     #         feature_projection=False,
#     #         lowdim_embed_dims=(128, 32) 
#     #     )
#     # )

#     # The siglip variant of the obs encoder.
#     obs_encoder: TimmObsEncoderConfig = field(
#         default_factory=lambda: TimmObsEncoderConfig(
#             model_name='vit_base_patch16_siglip_224',
#             pretrained=True,
#             # frozen=False, set in the model as per tune_vision_encoder.
#             vision_aggregation='all_tokens',  # "cls" or "all_tokens"
#             feature_aggregation='token',
#             share_rgb_model=True,
#             feature_projection=True,
#             encode_image_only=True  # We place the state encoder outside.
#         )
#     )
#     # language model.
#     language_encoder: ModuleConfig = field(
#         default_factory=lambda: LlamaEncoderConfig(
#             model_name="meta-llama/Llama-3.2-1B",
#             output_projection_dim=1536,
#             model_dtype="float32",
#             tokenizer_max_length=128,
#             cache_dir=None
#         )
#     )
#     input_embedding_dim: int = 1536  # Must be attention_head_dim * num_attention_heads.

#     lang_pos_embed_max_length: int = 128
#     image_pos_embed_max_length: int = 1500
#     add_vision_lang_pos_embed: bool = True  # Not quite working.
#     interleave_inject_language: bool = True

#     tune_projector: bool = True
#     tune_diffusion_model: bool = True
#     tune_vision_encoder: bool = True
#     tune_llm: bool = False

#     hidden_size: int = 1024  # hidden size of the linear encoders.
#     max_state_dim: int | None = None  # The maximum state dimension.
#     add_pos_embed: bool = True
#     max_seq_len: int = 1024  # The maximum sequence length from input
#     num_timestep_buckets: int = 1000

#     # Gemma as denoising model.
#     action_head: ActionDiTConfig = field(
#         default_factory=lambda: ActionDiTConfig(
#             attention_head_dim=48,
#             dropout=0.2,
#             final_dropout=True,
#             interleave_self_attention=True,
#             norm_type="ada_norm",
#             num_attention_heads=32,  # was 32
#             num_layers=16,
#             output_dim=1024,
#             positional_embeddings=None
#         )
#     )

#     input_perturb: float = 0.0

#     # Optimizer config:
#     optimizer_lr: float = 1.0e-4
#     optimizer_betas: tuple[float, float] = (0.9, 0.95)
#     optimizer_eps: float = 1e-8
#     optimizer_weight_decay: float = 1e-6

#     # optionally use different learning rate for pretrained vision encoder.
#     # This helps to prevent the pretrained vision encoder from being destroyed.
#     optimizer_vision_lr: float | None = 1.0e-5
#     optimizer_vision_weight_decay: float | None = 1e-6

#     # Scheduler config:
#     scheduler_name: str = "cosine"
#     scheduler_warmup_steps: int = 500

#     def __post_init__(self):
#         super().__post_init__()
#         self.language_encoder.tune_llm = self.tune_llm

#         if self.n_action_steps > self.chunk_size:
#             raise ValueError(
#                 f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
#                 f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
#             )
#         if self.input_embedding_dim != self.action_head.num_attention_heads * self.action_head.attention_head_dim:
#             raise ValueError(
#                 f"The input embedding dimension must be equal to the product of the number of attention heads and the attention head dimension."
#                 f"Got {self.input_embedding_dim} and {self.action_head.num_attention_heads} * {self.action_head.attention_head_dim}."
#             )

#     def get_optimizer_preset(self) -> AdamWConfig:
#         return AdamWConfig(
#             lr=self.optimizer_lr,
#             weight_decay=self.optimizer_weight_decay,
#             betas=self.optimizer_betas,
#             eps=self.optimizer_eps,
#         )

#     def get_scheduler_preset(self) -> DiffuserSchedulerConfig | None:
#         return DiffuserSchedulerConfig(
#             name=self.scheduler_name,
#             num_warmup_steps=self.scheduler_warmup_steps,
#         )

#     def validate_features(self) -> None:
#         # Feature validation.
#         if len(self.visual_features) == 0 and len(self.state_features) == 0:
#             raise ValueError("You must provide at least one image or the environment state among the inputs.")
#         # 1. Check that all input images have the same shape.
#         first_image_key, first_image_ft = next(iter(self.visual_features.items()))
#         for key, image_ft in self.visual_features.items():
#             if image_ft != first_image_ft:
#                 raise ValueError(
#                     f"`{key}` with shape {image_ft} does not match `{first_image_key}` with shape {first_image_ft}, \
#                         but we expect all image shapes to match."
#                 )
#         return

#     @property
#     def observation_delta_indices(self) -> list:
#         # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
#         return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

#     @property
#     def action_delta_indices(self) -> list:
#         # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
#         return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))


# @PreTrainedConfig.register_subclass("diffpo_dit_mask")
# @dataclass
# class DiffPoDiTMaskConfig(PreTrainedConfig):
#     """
#     Diffusion Policy with ActionDiT as diffusion backbone, enhanced with target mask support.
#     """
#     chunk_size: int = 32
#     n_obs_steps: int = 2
#     n_action_steps: int = 16
#     freq: float = 15.0

#     # If using relative action or not.
#     use_relative_action: bool = True

#     # Empty dicts for input and output features, need to be set in the factory.
#     # {FeatureType: {key: shape, ...}, ...}
#     input_features: dict = field(default_factory=dict)
#     output_features: dict = field(default_factory=dict)

#     # Normalization mapping: TODO: Not detailed enough.
#     normalization_mapping: dict[str, NormalizationMode] = field(
#         default_factory=lambda: {
#             FeatureType.VISUAL: NormalizationMode.MIN_MAX,
#             FeatureType.STATE: NormalizationMode.Q99,
#             ActionType.POSE_GRIPPER: NormalizationMode.Q99,
#         }
#     )

#     # Whether to use long horizon training.
#     # long_horizon_training: bool = True  # TODO: Moved to train config.

#     # Noise scheduler config:
#     noise_scheduler: SchedulerConfig = field(
#         default_factory=FmBetaSchedulerConfig
#     )

#     # The siglip variant of the obs encoder.
#     obs_encoder: TimmObsEncoderConfig = field(
#         default_factory=lambda: TimmObsEncoderConfig(
#             model_name='vit_base_patch16_siglip_224',
#             pretrained=True,
#             # frozen=False, set in the model as per tune_vision_encoder.
#             vision_aggregation='all_tokens',  # "cls" or "all_tokens"
#             feature_aggregation='token',
#             share_rgb_model=True,
#             # n_emb=768,  # n_emb is set as input_embedding_dim.
#             feature_projection=True,
#             encode_image_only=True  # We place the state encoder outside.
#         )
#     )

#     # Mask-related configurations
#     use_target_mask: bool = True
#     target_token_method: str = "cross_attention"  # "enhanced_visual", "cross_attention", "separate", "guided_attention", "hierarchical"
#     num_target_tokens: int = 4  # Number of target tokens when using separate/guided methods
#     target_mask_fusion_weight: float = 0.3  # Weight for mask fusion in enhanced_visual method
#     target_mask_channel_name: str = "observation_images_right_eye_masks"  # Expected key name in input data
    
#     # Enhanced mask processing
#     use_soft_mask: bool = True  # Whether to use soft attention masks
#     mask_gaussian_sigma: float = 20.0  # Gaussian smoothing for mask
#     mask_threshold: float = 0.5  # Threshold for binary mask conversion

#     tune_projector: bool = True
#     tune_diffusion_model: bool = True
#     tune_vision_encoder: bool = True

#     input_embedding_dim: int = 768  # Must be attention_head_dim * num_attention_heads. was 1536
#     hidden_size: int = 1024  # hidden size of the linear encoders.
#     max_state_dim: int | None = None  # The maximum state dimension.
#     add_pos_embed: bool = True
#     max_seq_len: int = 1024  # The maximum sequence length from input
#     num_timestep_buckets: int = 1000

#     # Gemma as denoising model.
#     action_head: ActionDiTConfig = field(
#         default_factory=lambda: ActionDiTConfig(
#             attention_head_dim=48,
#             dropout=0.2,  # Is this too large a dropout?
#             final_dropout=True,
#             interleave_self_attention=True,
#             norm_type="ada_norm",
#             num_attention_heads=16,  # was 32
#             num_layers=16,
#             output_dim=1024,
#             positional_embeddings=None
#         )
#     )

#     input_perturb: float = 0.1

#     # Optimizer config:
#     optimizer_lr: float = 3.0e-4
#     optimizer_betas: tuple[float, float] = (0.9, 0.95)
#     optimizer_eps: float = 1e-8
#     optimizer_weight_decay: float = 1e-6

#     # optionally use different learning rate for pretrained vision encoder.
#     # This helps to prevent the pretrained vision encoder from being destroyed.
#     optimizer_vision_lr: float | None = 3.0e-5
#     optimizer_vision_weight_decay: float | None = 1e-6

#     # Scheduler config:
#     scheduler_name: str = "cosine"
#     scheduler_warmup_steps: int = 500

#     def __post_init__(self):
#         super().__post_init__()
#         if self.n_action_steps > self.chunk_size:
#             raise ValueError(
#                 f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
#                 f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
#             )
#         if self.input_embedding_dim != self.action_head.num_attention_heads * self.action_head.attention_head_dim:
#             raise ValueError(
#                 f"The input embedding dimension must be equal to the product of the number of attention heads and the attention head dimension."
#                 f"Got {self.input_embedding_dim} and {self.action_head.num_attention_heads} * {self.action_head.attention_head_dim}."
#             )
        
#         # Validate mask-related configurations
#         if self.use_target_mask:
#             valid_methods = ["enhanced_visual", "cross_attention", "separate", "guided_attention", "hierarchical"]
#             if self.target_token_method not in valid_methods:
#                 raise ValueError(f"target_token_method must be one of {valid_methods}, got {self.target_token_method}")
            
#             if self.target_mask_fusion_weight < 0 or self.target_mask_fusion_weight > 1:
#                 raise ValueError(f"target_mask_fusion_weight must be between 0 and 1, got {self.target_mask_fusion_weight}")

#     def get_optimizer_preset(self) -> AdamWConfig:
#         return AdamWConfig(
#             lr=self.optimizer_lr,
#             weight_decay=self.optimizer_weight_decay,
#             betas=self.optimizer_betas,
#             eps=self.optimizer_eps,
#         )

#     def get_scheduler_preset(self) -> DiffuserSchedulerConfig | None:
#         return DiffuserSchedulerConfig(
#             name=self.scheduler_name,
#             num_warmup_steps=self.scheduler_warmup_steps,
#         )

#     def validate_features(self) -> None:
#         # Feature validation.
#         if len(self.visual_features) == 0 and len(self.state_features) == 0:
#             raise ValueError("You must provide at least one image or the environment state among the inputs.")
#         # 1. Check that all input images have the same shape.
#         first_image_key, first_image_ft = next(iter(self.visual_features.items()))
#         for key, image_ft in self.visual_features.items():
#             if image_ft != first_image_ft:
#                 raise ValueError(
#                     f"`{key}` with shape {image_ft} does not match `{first_image_key}` with shape {first_image_ft}, \
#                         but we expect all image shapes to match."
#                 )
#         return

#     @property
#     def observation_delta_indices(self) -> list:
#         # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
#         return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

#     @property
#     def action_delta_indices(self) -> list:
#         # This needs to be scaled by dataset.fps / policy.fps to get the correct delta indices.
#         return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))