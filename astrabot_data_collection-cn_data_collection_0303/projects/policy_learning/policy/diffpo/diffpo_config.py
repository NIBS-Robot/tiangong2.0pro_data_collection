"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 13:12:24
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 10:36:41
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/diffpo_config.py
Description:

"""
from typing import Optional
from robot_common.data_types import ActionType
from dataclasses import dataclass, field
from policy_learning.training.optim import AdamWConfig
from robot_common.data_types import FeatureType, NormalizationMode
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoderConfig


@PreTrainedConfig.register_subclass("diffpo_unet")
@dataclass
class DiffPoUnetConfig(PreTrainedConfig):
    """
    Configuration for Diffusion Policy.
    Adapted from: config/train_flowpo_unet.yaml
    """

    # Training sampling parameters.
    chunk_size: int = 16
    n_obs_steps: int = 2
    n_action_steps: int = 8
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

    # Vision backbone configs:
    obs_encoder: TimmObsEncoderConfig = field(
        default_factory=lambda: TimmObsEncoderConfig(
            model_name="resnet34",
            pretrained=False,
            use_group_norm=True,
            vision_aggregation="attention_pool_2d",
            feature_aggregation="all",
            downsample_ratio=16,
            share_rgb_model=False,
            feature_projection=False,
            lowdim_embed_dims=(256, 128),
            lowdim_activation_fn='silu',
            lowdim_out_activation=False,
        )
    )
    # obs_encoder: TimmObsEncoderConfig = field(
    #     default_factory=lambda: TimmObsEncoderConfig(
    #         model_name='vit_base_patch16_siglip_224',
    #         pretrained=True,
    #         # frozen=False, set in the model as per tune_vision_encoder.
    #         vision_aggregation='cls',
    #         n_emb=128,
    #         feature_aggregation='all',
    #         share_rgb_model=False,
    #         # n_emb=768,  # n_emb is set as input_embedding_dim.
    #         feature_projection=True,
    #         lowdim_embed_dims=(128,),  # with feature projection, will actually be (128, 768)
    #         lowdim_activation_fn='silu',
    #         lowdim_out_activation=False,
    #     )
    # )
    tune_vision_encoder: bool = True

    # Diffusion backbone configs:
    # TODO: Add a config for the diffusion Unet model.
    t_emb_scale: float = 100.0
    # num_inference_steps: int = 10
    obs_as_global_cond: bool = True
    diffusion_step_embed_dim: int = 128
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    cond_predict_scale: bool = True
    input_perturb: float = 0.1
    inpaint_fixed_action_prefix: bool = False
    train_diffusion_n_samples: int = 1

    # Optimizer config:
    optimizer_lr: float = 3.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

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
            raise ValueError(
                "You must provide at least one image or the environment state among the inputs."
            )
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

    # @property
    # def reward_delta_indices(self) -> None:
    #     return None
    

@PreTrainedConfig.register_subclass("diffpo_gemma")
@dataclass
class DiffPoGemmaConfig(PreTrainedConfig):
    """
    Configuration for Diffusion Policy.
    Adapted from: config/train_flowpo_unet.yaml
    TODO: This is not working for the time being.
    """
    # Training sampling parameters.
    chunk_size: int = 16
    n_obs_steps: int = 2
    n_action_steps: int = 8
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

    # Vision backbone configs:
    vision_backbone: str = "resnet34"
    pretrained: bool = False
    use_group_norm: bool = True
    vision_aggregation: str = "attention_pool_2d"
    feature_aggregation: str = "all"
    downsample_ratio: int = 16
    share_rgb_model: bool = False
    feature_projection: bool = False
    image_embed_dims: Optional[int] = None
    lowdim_embed_dims: tuple[int, ...] = (128, 32)  # Map states to 32 dims thru a 2-layer MLP.

    # Diffusion backbone configs:
    t_emb_scale: float = 100.0
    # num_inference_steps: int = 10
    obs_as_global_cond: bool = True
    diffusion_step_embed_dim: int = 128
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    cond_predict_scale: bool = True
    input_perturb: float = 0.1
    inpaint_fixed_action_prefix: bool = False
    train_diffusion_n_samples: int = 1

    # Optimizer config:
    optimizer_lr: float = 3.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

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


# @PreTrainedConfig.register_subclass("diffpo_gemma_expert")
# @dataclass
# class DiffPoGemmaExpertConfig(PreTrainedConfig):
#     """
#     Configuration for Diffusion Policy.
#     Adapted from: config/train_flowpo_unet.yaml
#     TODO: This is not working for the time being.
#     """
#     chunk_size: int = 16
#     n_obs_steps: int = 2
#     n_action_steps: int = 8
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

#     # Noise scheduler config:
#     noise_scheduler: SchedulerConfig = field(
#         default_factory=FmBetaSchedulerConfig
#     )

#     # Vision backbone configs:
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
#     # # The siglip variant of the obs encoder.
#     obs_encoder: TimmObsEncoderConfig = field(
#         default_factory=lambda: TimmObsEncoderConfig(
#             model_name='vit_base_patch16_siglip_224',
#             pretrained=True,
#             frozen=False,
#             vision_aggregation='cls',  # "cls" or "all"
#             feature_aggregation='token',  # all, tokens, features
#             share_rgb_model=True,
#             n_emb=768,
#             feature_projection=True,
#             lowdim_embed_dims=(128,),  # with feature projection, will actually be (128, 768)
#             lowdim_activation_fn='silu',
#             lowdim_out_activation=True,
#         )
#     )

#     # Gemma as denoising model.
#     gemma_expert: GemmaExpertConfig = field(
#         default_factory=lambda: GemmaExpertConfig
#     )

#     # 
#     input_perturb: float = 0.1

#     # Optimizer config:
#     optimizer_lr: float = 3.0e-4
#     optimizer_betas: tuple[float, float] = (0.9, 0.95)
#     optimizer_eps: float = 1e-8
#     optimizer_weight_decay: float = 1e-6

#     # Vision optimizer config
#     # When using pretrained vision encoder,
#     # a smaller learning may be better in order not to destroy the pre-trained weights.
#     optimizer_vision_lr: float | None = None
#     optimizer_vision_weight_decay: float | None = None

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


if __name__ == "__main__":
    cfg = DiffPoUnetConfig()
    print(cfg)
