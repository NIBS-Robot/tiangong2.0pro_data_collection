'''
Author: Si-Yuan Huang
Date: 2025-03-31 09:39:29
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:26:36
FilePath: /code_new/projects/policy_learning/policy/gr00t/gr00t_config.py
Description: GR00T policy config.

Train on xarm dual datasets:

CUDA_VISIBLE_DEVICES=4 python robot_learning/script/train_ema.py\
    --steps=200000\
    --ema.use_ema=true \
    --dataset.video_backend=decord \
    --dataset.root="/scratch/hsy/code/policy_learning_pipline/data/xarm_mobile_dual/unstack_400"\
    --dataset.normalize_images false \
    --dataset.load_prompt_keys true \
    --dataloader.collate_fn.type=gr00t_default\
    --policy.path=/scratch/hsy/code/policy_learning_pipline/data/gr00t_converted \
    --policy.use_relative_action=true \
    --robot_setup.type="xarm_dual" \
    --task.data_transform.type="xarm_dual_gr00t"\
    --wandb.project="gr00t_pasta"\
    --job_name="gr00t_c16_unstack"\
    --dataloader.batch_size=32\
    --dataloader.num_workers=16
'''

from dataclasses import dataclass, field
from policy_learning.training.optim.optim_configs import AdamWConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from robot_common.data_types import FeatureType, NormalizationMode
from policy_learning.policy.modules.vlm.eagle.eagle_backbone import EagleBackboneConfig
from robot_common.data_types import ActionType
from policy_learning.policy.gr00t.model.action_head import ActionHeadConfig
from policy_learning.training.optim.schedulers import DiffuserSchedulerConfig
from policy_learning.policy.modules.module_config import ModuleConfig


@PreTrainedConfig.register_subclass("gr00t_n1")
@dataclass
class GR00TN1Config(PreTrainedConfig):
    """
    Eagle 2 (2B) + ActionDiT action head (500M).
    """
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 32
    n_action_steps: int = 32

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            FeatureType.VISUAL: NormalizationMode.MIN_MAX,
            FeatureType.STATE: NormalizationMode.Q99,
            ActionType.POSE_GRIPPER: NormalizationMode.Q99,
        }
    )

    # TODO: use a dataclass for this.
    backbone_cfg: ModuleConfig = field(
        default_factory=EagleBackboneConfig
    )

    embodiment_tag_mapping: dict[str, int] = field(
        default_factory=lambda: {
            "gr1": 24,
            "new_embodiment": 31,
        }
    )

    action_head_cfg: ActionHeadConfig = field(
        default_factory=ActionHeadConfig,
    )

    # hidden size of the input embedding to the action head.
    # This differs from action head hidden size.
    hidden_size: int = 1536

    # compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})
    embodiment_tag: str = field(default="new_embodiment", metadata={"help": "Embodiment tag."})

    #  TODO: Tune this optimizer presets
    optimizer_lr: float = 2e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10

    optimizer_vlm_lr: float | None = 2e-5
    optimizer_vlm_weight_decay: float | None = 1e-6

    # LR Scheduler
    # Scheduler config:
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 1000

    use_amp: bool = False

    def validate_features(self):
        """
        TODO: Implement this.
        """
        return True

    def __post_init__(self):
        super().__post_init__()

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
