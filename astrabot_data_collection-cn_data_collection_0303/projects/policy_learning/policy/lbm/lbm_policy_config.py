"""
Author: Junhao Tu
Date: 2025-08-27
LastEditors: Junhao Tu junhao.tu@astrabot.com
LastEditTime: 2025-08-27 10:00:00
FilePath: /rndcode/projects/policy_learning/policy/lbm/lbm_policy_config.py
Description: LBM (Latent Diffusion-based Behavior Model) Policy Configuration
"""

from typing import List, Set
from dataclasses import dataclass, field
from robot_common.data_types import ActionType
from robot_common.data_types import FeatureType
from robot_common.data_types import NormalizationMode
from policy_learning.training.optim import AdamWConfig
from policy_learning.policy.modules import ModuleConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)
from policy_learning.policy.modules.action_head.diffusion.dit.lbm_dit import (
    LBMActionHeadConfig,
)
from policy_learning.policy.modules.observation_encoders.clip_encoders import (
    CLIPVisionEncoderConfig,
    CLIPTextEncoderConfig,
)


@PreTrainedConfig.register_subclass("lbm_policy")
@dataclass
class LBMPolicyConfig(PreTrainedConfig):
    """
    LBM (Latent Diffusion-based Behavior Model) Policy Configuration
    """

    chunk_size: int = 16
    n_obs_steps: int = 2  # Use 2 consecutive observation timesteps
    n_action_steps: int = 8
    freq: float = 10.0

    # Action configuration
    use_relative_action: bool = True
    max_action_dim: int = 20  # Bimanual: 20 DOF

    # Normalization mapping
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MEAN_STD,
            FeatureType.STATE: NormalizationMode.MIN_MAX,
            ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
        }
    )

    # Encoder sharing configuration
    # If None and share_obs_encoder is True, all the observation will use the same encoder.
    # If None and share_obs_encoder is False, each observation will use a different encoder.
    share_obs_encoder: bool = True  # All cameras share the same visual encoder
    obs_encoder_group: List[Set[str]] | None = None

    # Noise scheduler config
    noise_scheduler: SchedulerConfig = field(default_factory=FmBetaSchedulerConfig)

    # Vision encoder (CLIP-ViT-B/16)
    vision_encoder: ModuleConfig = field(
        default_factory=lambda: CLIPVisionEncoderConfig(
            model_name="openai/clip-vit-base-patch16",
            tune_vision_encoder=True,
            extract_cls_token=True,
            output_projection_dim=None,  # Keep original 768 dim
        )
    )

    # Text encoder (CLIP-ViT-B/32)
    text_encoder: ModuleConfig = field(
        default_factory=lambda: CLIPTextEncoderConfig(
            model_name="openai/clip-vit-base-patch32",
            tune_text_encoder=False,  # Frozen
            tune_projection_layer=True,
            output_projection_dim=768,
            extract_eos_token=True,
        )
    )

    # LBM DiT action head
    action_head: ModuleConfig = field(
        default_factory=lambda: LBMActionHeadConfig(
            num_layers=16,
            hidden_size=768,
            num_attention_heads=16,
            dropout=0.1,
            final_dropout=True,
            max_timestep_buckets=1000,
            conditioning_dim=None,  # Will be calculated dynamically
            max_state_dim=34,
            max_action_dim=20,
            max_chunk_size=16,
        )
    )

    # Proprioception (EE-Pose etc.) dimension
    proprioception_dim: int = 34  # Max state dimension

    # Optimizer config
    optimizer_lr: float = 1.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    # Vision encoder gets different learning rate (for finetuning)
    optimizer_vision_lr: float | None = 1.0e-4
    optimizer_vision_weight_decay: float | None = 1e-6

    # Scheduler config
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )

        # Validate encoder sharing configuration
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

    def calculate_conditioning_dim(self) -> int:
        """Calculate the correct conditioning dimension based on encoder configurations

        New organization: [vis_t1, vis_t2, ..., vis_tn, text, proprio_t1, proprio_t2, ..., proprio_tn]
        """
        # Visual features dimension per timestep: num_cameras * vision_encoder_output_dim
        # CLIP-ViT-B/16 default hidden_size is 768
        vision_output_dim = (
            self.vision_encoder.output_projection_dim or 768
        )  # CLIP-ViT-B/16 default
        visual_dim_per_timestep = len(self.visual_features) * vision_output_dim

        # Text features dimension (shared across timesteps)
        text_dim = self.text_encoder.output_projection_dim  # 768

        # Proprioception dimension per timestep
        proprio_dim_per_timestep = self.proprioception_dim  # 34

        # Total conditioning dimension:
        # visual_features * n_obs_steps + text_features + proprioception * n_obs_steps
        conditioning_dim = (
            visual_dim_per_timestep
            * self.n_obs_steps  # Visual features for all timesteps
            + text_dim  # Text features (shared)
            + proprio_dim_per_timestep
            * self.n_obs_steps  # Proprioception for all timesteps
        )

        return conditioning_dim

    def validate_features(self) -> None:
        """Feature validation and conditioning dimension calculation"""
        if len(self.visual_features) == 0 and len(self.state_features) == 0:
            raise ValueError(
                "You must provide at least one image or the environment state among the inputs."
            )

        # Check that all input images have the same shape
        if len(self.visual_features) > 0:
            first_image_key, first_image_ft = next(iter(self.visual_features.items()))
            for key, image_ft in self.visual_features.items():
                if image_ft != first_image_ft:
                    raise ValueError(
                        f"`{key}` with shape {image_ft} does not match `{first_image_key}` with shape {first_image_ft}, "
                        f"but we expect all image shapes to match."
                    )

        # Update action head conditioning dimension
        correct_conditioning_dim = self.calculate_conditioning_dim()
        # Ensure action_head is LBMActionHeadConfig and set conditioning_dim
        if isinstance(self.action_head, LBMActionHeadConfig):
            self.action_head.conditioning_dim = correct_conditioning_dim

        return

    @property
    def observation_delta_indices(self) -> list:
        """Observation delta indices for temporal context"""
        return list(range(1 - self.n_obs_steps, 1))  # [1-n_obs_steps, ..., 0]

    @property
    def action_delta_indices(self) -> list:
        """Action delta indices for prediction horizon"""
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.chunk_size))
