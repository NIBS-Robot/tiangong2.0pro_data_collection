'''
Author: Si-Yuan Huang
Date: 2025-04-09 12:33:38
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-18 15:25:00
FilePath: /rndcode/projects/policy_learning/policy/vla_encdec/vla_encdec_configs.py
Description: This file provides a general config interface for encoder-decoder style VLA models.

The model consists of:

1. Encoders:
    - Vision-language encoder
    - Force / tactile encoder
    - Point cloud encoder
    - Audio encoder
    - ...
2. Decoders:
    - DiT flow matching action head
    - ...
    
'''

from dataclasses import dataclass, field
from policy_learning.training.optim.optim_configs import AdamWConfig
from robot_common.data_types import (
    FeatureType,
    NormalizationMode,
    ActionType,
)
from typing import Dict
from policy_learning.policy.modules.module_config import ModuleConfig
from policy_learning.policy.modules.vlm import PaliGemmaBackboneConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.policy.modules.observation_encoders.vit_hf import ViTHFConfig
from policy_learning.training.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiTConfig
from policy_learning.policy.modules.action_head.diffusion.dit.state_action_dit import StateActionDiTConfig


@PreTrainedConfig.register_subclass("paligemma_dit")
@dataclass
class PaliGemmaDiTConfig(PreTrainedConfig):
    """
    PaliGemma (2.7B) + ActionDiT action head (500M).

    CUDA_VISIBLE_DEVICES=1,2,6,7 accelerate launch --num_processes=4 robot_learning/script/train_accelerate.py \
    --steps=800000 \
    --dataset.video_backend=decord \
    --ema.use_ema=true \
    --dataset.root=data/unstack_and_place_0422 \
    --dataset.load_additional_info=true \
    --dataset.load_prompt_keys=true \
    --dataloader.collate_fn=prompts_as_list \
    --policy.type=paligemma_dit \
    --policy.use_relative_action=true \
    --robot_setup.type=xarm_mobile_dual \
    --wandb.project=pali_dit \
    --job_name=pali_unstack600_acc \
    --dataloader.batch_size=4 \
    --dataloader.num_workers=16
    """
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 32
    n_action_steps: int = 32

    # Normalization mapping for each feature type.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.Q99,
            ActionType.POSE_GRIPPER: NormalizationMode.Q99,
        }
    )

    # Encoders for each modality.
    encoders: Dict[FeatureType, ModuleConfig] = field(
        default_factory=lambda: {
            FeatureType.VISUAL_LANGUAGE: PaliGemmaBackboneConfig(
                model_type="google/paligemma2-3b-pt-224",
                output_projection_dim=1536,  # Match 1
                tune_llm=True,
                tune_vision_encoder=True,
                select_layer=-1,
                model_dtype="bfloat16",
            )
        }
    )

    action_head: ModuleConfig = field(
        default_factory=lambda: StateActionDiTConfig(
            dit=ActionDiTConfig(
                attention_head_dim=48,  # Match 1 = attention_head_dim * num_attention_heads
                dropout=0.2,
                final_dropout=True,
                interleave_self_attention=True,
                norm_type="ada_norm",
                num_attention_heads=32,  # Match 1 = attention_head_dim * num_attention_heads
                num_layers=16,
                output_dim=1024,
                positional_embeddings=None
            ),
            input_hidden_size=1536,  # Match 1
            state_action_hidden_size=1024,
            num_timestep_buckets=1000,
            max_state_dim=34,
            max_action_dim=20,
            max_chunk_size=50,  # For positional encoding.
        )
    )

    optimizer_lr: float = 5.0e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    optimizer_vlm_lr: float | None = None
    optimizer_vlm_weight_decay: float | None = None

    # LR Scheduler
    # scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 1000
    scheduler_decay_lr: float = 2.5e-6
    scheduler_decay_steps: int = 6000000  # TODO: This doesn't make sense now.

    use_amp: bool = False

    def validate_features(self):
        # assert self.max_action_dim is None or self.max_action_dim >= self.action_dim, \
        #     f"Action dimension {self.action_dim} is greater than max action dimension {self.max_action_dim}"
        # assert OBS_STATE_PREFIX in self.input_features, \
        #     f"{OBS_STATE_PREFIX=} is not in the input features. Pack your state in the data config."
        # assert self.max_state_dim is None or self.max_state_dim >= self.input_features[OBS_STATE_PREFIX]["shape"][-1], \
        #     f"State dimension {self.input_features[OBS_STATE_PREFIX]['shape'][-1]} is greater than max state dimension {self.max_state_dim}"
        # # TODO(lerobot): Validate device and amp? in all policy configs?
        """Input validation (not exhaustive)."""
        for feature_type, encoder in self.encoders.items():
            assert self.action_head.input_hidden_size == encoder.output_projection_dim, \
                f"Action head input hidden size {self.action_head.input_hidden_size} does not match encoder output projection dim {encoder.output_projection_dim} in {feature_type}."

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )
        return True

    def __post_init__(self):
        super().__post_init__()

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.n_action_steps))
        return list(range(self.chunk_size))


# @PreTrainedConfig.register_subclass("dino_dit")
# @dataclass
# class DinoV3DiTConfig(PreTrainedConfig):
#     """
#     DinoV3 + State-ActionDiT action head.
#     """
#     n_obs_steps: int = 1
#     chunk_size: int = 32
#     n_action_steps: int = 32

#     # Normalization mapping for each feature type.
#     normalization_mapping: dict[str, NormalizationMode] = field(
#         default_factory=lambda: {
#             FeatureType.VISUAL: NormalizationMode.MEAN_STD,  # DINO uses imagenet stats.
#             FeatureType.STATE: NormalizationMode.MIN_MAX,
#             ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
#         }
#     )

#     # Encoders for each modality;
#     # TODO: but what if we want to use different encoders
#     # for different keys in the same modality?
#     # For example, the wrist cameras can share the same encoder.
#     encoders: Dict[FeatureType, ModuleConfig] = field(
#         default_factory=lambda: {
#             FeatureType.VISUAL: ViTHFConfig(
#                 model_type="facebook/dinov3-vitb16-pretrain-lvd1689m",
#                 tune_vision_encoder=True,
#                 tune_projection_layer=True,
#                 output_projection_dim=None,  # No projection.
#             )
#         }
#     )

#     action_head: ModuleConfig = field(
#         default_factory=lambda: StateActionDiTConfig(
#             dit=ActionDiTConfig(
#                 attention_head_dim=48,  # Match 1 = attention_head_dim * num_attention_heads
#                 dropout=0.2,
#                 final_dropout=True,
#                 interleave_self_attention=True,
#                 norm_type="ada_norm",
#                 num_attention_heads=16,  # Match 1 = attention_head_dim * num_attention_heads
#                 num_layers=16,
#                 output_dim=1024,
#                 positional_embeddings=None
#             ),
#             input_hidden_size=768,  # Match 1
#             state_action_hidden_size=1024,
#             num_timestep_buckets=1000,
#             max_state_dim=34,
#             max_action_dim=20,
#             max_chunk_size=50,  # For positional encoding.
#         )
#     )

#     optimizer_lr: float = 3.0e-4
#     optimizer_betas: tuple[float, float] = (0.9, 0.95)
#     optimizer_eps: float = 1e-8
#     optimizer_weight_decay: float = 2.5e-6

#     optimizer_vlm_lr: float | None = 3.0e-5
#     optimizer_vlm_weight_decay: float | None = 2.5e-6

#     # LR Scheduler
#     # scheduler_name: str = "cosine"
#     scheduler_warmup_steps: int = 1000
#     scheduler_decay_lr: float = 2.5e-6
#     scheduler_decay_steps: int = 200_000

#     use_amp: bool = False