'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-24 12:09:13
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 21:01:17
FilePath: /rndcode/projects/policy_learning/policy/smolvla/smolvla_config.py
Description: Configuration for SmolVLA policy.

'''
# from typing import Optional
from robot_common.data_transform_fn import (
    DataTransformConfig,
    ImagePaddingResize,
    DictModalityTransform,
)
from robot_common.data_types import ActionType
from dataclasses import dataclass, field
from robot_common.constants import OBS_IMAGE_PREFIX
from robot_common.data_structs import PolicyFeatureMeta
from policy_learning.training.optim import AdamWConfig
from robot_common.data_types import FeatureType, NormalizationMode
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.training.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from robot_common.data_transform_fn import OverrideDataTransformConfig


@PreTrainedConfig.register_subclass("smolvla")
@dataclass
class SmolVLAConfig(PreTrainedConfig):
    """
    Configuration for SmolVLA policy.
    """

    # Training sampling parameters.
    chunk_size: int = 50
    n_action_steps: int = 50
    n_obs_steps: int = 1

    # Normalization mapping for each feature type.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.Q99,
            ActionType.POSE_GRIPPER: NormalizationMode.MIN_MAX,
        }
    )

    # By default, it was 32 for state and 32 for action.
    # We changed it to 34 and 20 respectively for our settings.
    max_state_dim: int = 34
    max_action_dim: int = 20

    # Image preprocessing
    data_transform_override: DataTransformConfig = field(
        default_factory=lambda: OverrideDataTransformConfig(
            dataset_postprocessor=DictModalityTransform(
                transform_fn={
                    OBS_IMAGE_PREFIX: [
                        ImagePaddingResize(
                            target_shape=(512, 512),
                            pad_value=0,
                            pad_mode="bottom",
                        )
                    ],
                }
            ),
        )
    )

    # Add empty images. Used by smolvla_aloha_sim which adds the empty
    # left and right wrist cameras in addition to the top camera.
    # TODO(smolvla): Think of how to handle our case with a mixture of datasets.
    empty_cameras: int = 0

    # Tokenizer
    tokenizer_max_length: int = 48

    # Decoding
    num_steps: int = 10

    # Attention utils
    use_cache: bool = True

    # Finetuning settings
    freeze_vision_encoder: bool = False
    train_expert_only: bool = False
    train_state_proj: bool = True

    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10

    scheduler_warmup_steps: int = 1_00
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 2.5e-6

    # Pretrained VLM model checkpoint if initialzing VLA from pretrained VLM.
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Select the VLM backbone.
    # load_vlm_weights: bool = False  # Set to True in case of training the expert from scratch. True when init from pretrained SmolVLA weights

    add_image_special_tokens: bool = False  # Whether to use special image tokens around image features.

    attention_mode: str = "cross_attn"

    prefix_length: int = -1

    pad_language_to: str = "longest"  # "max_length"

    num_expert_layers: int = -1  # Less or equal to 0 is the default where the action expert has the same number of layers of VLM. Otherwise the expert have less layers.
    num_vlm_layers: int = 16  # Number of layers used in the VLM (first num_vlm_layers layers)
    self_attn_every_n_layers: int = 2  # Interleave SA layers each self_attn_every_n_layers
    expert_width_multiplier: float = 0.75  # The action expert hidden size (wrt to the VLM)

    min_period: float = 4e-3  # sensitivity range for the timestep used in sine-cosine positional encoding
    max_period: float = 4.0

    vlm_dtype: str = "bf16"  # Can be None(preserves the original dtype) or "bf16" or "fp16" or "fp32"

    use_amp: bool = False
    # mixed_precision: str | None = "bf16"

    def __post_init__(self):
        super().__post_init__()

        """Input validation (not exhaustive)."""
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        # if self.use_delta_joint_actions_aloha:
        #     raise NotImplementedError(
        #         "`use_delta_joint_actions_aloha` is used by smolvla for aloha real models. It is not ported yet in LeRobot."
        #     )

    def validate_features(self) -> None:
        # TODO: See how to handle this.
        for i in range(self.empty_cameras):
            key = f"observation.images.empty_camera_{i}"
            empty_camera = PolicyFeatureMeta(
                shape=(3, 224, 224),
                # In our case, the image will have been resized to (224, 224)
                # shape=(3, 480, 640),
                dtype=FeatureType.VISUAL,
            )
            self.input_features[key] = empty_camera

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))
