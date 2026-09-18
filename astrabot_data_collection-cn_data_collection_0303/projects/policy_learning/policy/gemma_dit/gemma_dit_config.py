'''
Author: Si-Yuan Huang
Date: 2025-04-09 12:33:38
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-11 06:51:09
FilePath: /code/policy_learning_pipline/robot_learning/policy/gemma_dit/gemma_dit_config.py
Description: PaliGemma-DiT Policy Config

CUDA_VISIBLE_DEVICES=7 python robot_learning/script/train_ema.py\
    --steps=200000\
    --ema.use_ema=true \
    --dataset.video_backend=decord \
    --dataset.root="/scratch/hsy/code/policy_learning_pipline/data/xarm_dual/poursweep_1250"\
    --dataset.load_prompt_keys true \
    --policy.type=gemma_dit \
    --policy.use_relative_action=true \
    --robot_setup.type="xarm_dual" \
    --task.data_transform.type="xarm_dual_gr00t"\
    --wandb.project="gemma_dit"\
    --job_name="gemma_dit_train"\
    --dataloader.batch_size=32\
    --dataloader.num_workers=16
'''

from dataclasses import dataclass, field
from policy_learning.training.optim.optim_configs import AdamWConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from robot_common.data_types import (
    FeatureType,
    NormalizationMode,
    ActionType,
)
# from policy_learning.policy.modules.vlm.eagle.eagle_backbone import EagleBackboneConfig
from robot_common.constants import OBS_STATE_PREFIX
# from policy_learning.gr00t.model.action_head import ActionHeadConfig
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiTConfig
from policy_learning.policy.modules.vlm import PaliGemmaBackboneConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)



@PreTrainedConfig.register_subclass("gemma_dit")
@dataclass
class GemmaDiTConfig(PreTrainedConfig):
    """
    PaliGemma (2B) + ActionDiT action head (500M).
    """
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 32
    n_action_steps: int = 32

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.MIN_MAX,
            ActionType.POSE_GRIPPER: NormalizationMode.Q99,
        }
    )

    # Noise scheduler
    noise_scheduler: SchedulerConfig = field(
        default_factory=FmBetaSchedulerConfig
    )
    input_perturb: float = 0.0

    # PaliGemma (2B)
    vlm_model: PaliGemmaBackboneConfig = field(
        default_factory=lambda: PaliGemmaBackboneConfig(
            tune_vision_encoder=True,
            tune_llm=False,
            attention_implementation="eager",
            language_tokenizer="google/paligemma-3b-pt-224",
            tokenizer_max_length=48,
        )
    )

    input_embedding_dim: int = 1536  # If the VLM embedding dim is not equal to the input embedding dim, will project.
    state_action_hidden_size: int = 1024
    num_timestep_buckets: int = 1000
    max_state_dim: int | None = None  # The maximum state dimension.
    max_action_dim: int | None = None  # The maximum action dimension.

    #  DiT action head (500M)
    action_head: ActionDiTConfig = field(
        default_factory=lambda: ActionDiTConfig(
            attention_head_dim=48,
            dropout=0.2,
            final_dropout=True,
            interleave_self_attention=True,
            norm_type="ada_norm",
            num_attention_heads=32,
            num_layers=16,
            output_dim=1024,
            positional_embeddings=None
        )
    )

    # hidden size of the input embedding to the action head.
    # This differs from action head hidden size.
    hidden_size: int = 2048

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10

    optimizer_vlm_lr: float | None = 1e-5
    optimizer_vlm_weight_decay: float | None = 1e-6

    # LR Scheduler
    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 1000

    use_amp: bool = False

    def validate_features(self):
        assert self.max_action_dim is None or self.max_action_dim >= self.action_dim, \
            f"Action dimension {self.action_dim} is greater than max action dimension {self.max_action_dim}"
        assert OBS_STATE_PREFIX in self.input_features, \
            f"{OBS_STATE_PREFIX=} is not in the input features. Pack your state in the data config."
        assert self.max_state_dim is None or self.max_state_dim >= self.input_features[OBS_STATE_PREFIX]["shape"][-1], \
            f"State dimension {self.input_features[OBS_STATE_PREFIX]['shape'][-1]} is greater than max state dimension {self.max_state_dim}"
        # TODO(lerobot): Validate device and amp? in all policy configs?
        """Input validation (not exhaustive)."""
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

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig | None:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.n_action_steps))
        return list(range(self.chunk_size))
