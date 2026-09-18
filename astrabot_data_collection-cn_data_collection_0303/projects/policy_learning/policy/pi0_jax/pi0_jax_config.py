'''
Author: Jihai Zhao
Date: 2025-04-29 10:03:12
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-05-27 11:05:43
FilePath: /code/projects/robot_learning/robot_learning/policy/pi0_jax/pi0_jax_config.py
Description: PI0-JAX policy configuration
'''
from dataclasses import dataclass, field
from robot_common.constants import OBS_IMAGE_PREFIX
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from robot_common.data_types import FeatureType
from robot_common.data_types import NormalizationMode
from robot_common.data_types import ActionType
from robot_common.data_structs import PolicyFeatureMeta
import policy_learning.policy.pi0_jax.models.gemma as _gemma
import policy_learning.policy.pi0_jax.training.optimizer as _optimizer

@PreTrainedConfig.register_subclass("pi0_jax")
@dataclass
class Pi0JaxConfig(PreTrainedConfig):
    """Configuration for the Pi0Jax policy."""
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50
    freq: float = 30.0

    input_perturb: float = 0.0

    # Model specific defaults.
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48
    use_relative_action: bool = True

    # Image keys configuration
    image_keys: list[str] = field(default_factory=lambda: ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"])
    # Empty dicts for input and output features, need to be set in the factory.
    # {FeatureType: {key: shape, ...}, ...}
    input_features: dict = field(default_factory=dict)
    output_features: dict = field(default_factory=dict)

    ema_decay: float | None = 0.99

    # Whether to use long horizon training.
    # long_horizon_training: bool = True  # TODO: Moved to train config.

    # Normalization mapping: TODO: Not detailed enough.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.Q99,
            ActionType.POSE_GRIPPER: NormalizationMode.Q99,
        }
    )

    def validate_features(self) -> None:
        # TODO(lerobot): implement value error
        # if not self.image_features and not self.env_state_feature:
        #     raise ValueError("You must provide at least one image or the environment state among the inputs.")

        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGE_PREFIX}_empty_{i}"
            empty_camera = PolicyFeatureMeta(
                dtype=FeatureType.VISUAL,
                shape=(3, 224, 224),
            )
            self.input_features[key] = empty_camera

    def get_optimizer_preset(self) -> _optimizer.OptimizerConfig:
        # Return an actual instance, not a field
        return _optimizer.AdamW()

    def get_scheduler_preset(self) -> _optimizer.LRScheduleConfig:
        # Return an actual instance, not a field
        return _optimizer.CosineDecaySchedule()

    @property
    def observation_delta_indices(self) -> None:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.n_action_steps))
        return list(range(self.chunk_size))