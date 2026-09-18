"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:01:37
FilePath: /code/policy_learning_pipline/robot_learning/training/train_configs.py
Description: Training config for policy learning.
"""

import datetime as dt
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Type

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from termcolor import colored
from simulation.env_configs import EnvRunnerConfig
from policy_learning.training.optim import OptimizerConfig
from policy_learning.training.optim.schedulers import LRSchedulerConfig
from policy_learning.policy.common.hub import HubMixin
from policy_learning.config import parser
from policy_learning.policy.common.pretrained_policy import PreTrainedConfig
from robot_common.dataset.dataset_configs import (
    BaseDatasetConfig,
    TrainLeRobotDatasetConfig,
)
from robot_common.robot_setups import RobotSetupConfig
from robot_common.constants import OUTPUT_DIR


# The file to save the train config.
TRAIN_CONFIG_NAME = "train_config.json"


@dataclass
class WandBConfig:
    enable: bool = True
    # Set to true to disable saving an artifact despite training.save_checkpoint=True
    disable_artifact: bool = True
    project: str = "diffpo_debug"
    entity: str | None = None
    notes: str | None = None
    run_id: str | None = None


@dataclass(frozen=True)
class EvalConfig:
    n_episodes: int = 50
    # `batch_size` specifies the number of environments to use in a gym.vector.VectorEnv.
    batch_size: int = 50
    # `use_async_envs` specifies whether to use asynchronous environments (multiprocessing).
    use_async_envs: bool = False

    def __post_init__(self):
        if self.batch_size > self.n_episodes:
            raise ValueError(
                "The eval batch size is greater than the number of eval episodes "
                f"({self.batch_size} > {self.n_episodes}). As a result, {self.batch_size} "
                f"eval environments will be instantiated, but only {self.n_episodes} will be used. "
                "This might significantly slow down evaluation. To fix this, you should update your command "
                f"to increase the number of episodes to match the batch size (e.g. `eval.n_episodes={self.batch_size}`), "
                f"or lower the batch size (e.g. `eval.batch_size={self.n_episodes}`)."
            )


# @dataclass(frozen=True)
@dataclass
class DataloaderConfig:
    """
    The `batch size` for each process.

    If `global_batch_size` is set and using distributed training,
    the batch size for each process will be
    `global_batch_size` / `world_size` and override `batch_size`.
    """
    batch_size: int | None = None
    global_batch_size: int | None = None
    num_workers: int = 8
    shuffle: bool = True
    pin_memory: bool = True
    persistent_workers: bool = True
    collate_fn: str | None = None


# @dataclass(frozen=True)
# class EMAConfig:
#     use_ema: bool = True
#     update_after_step: int = 0
#     inv_gamma: float = 1.0
#     power: float = 0.75
#     min_value: float = 0.0
#     max_value: float = 0.9999


# @dataclass(frozen=True)
@dataclass
class EMAConfig:
    use_ema: bool = True
    decay: float = 0.99
    device: str | None = None
    update_every: int = 1
    start_after: int = 0
    dtype: str | None = None


@dataclass(frozen=True)
class MongoConfig:
    host: str = "localhost"
    port: int = 27017
    db: str = "ray_jobs_db"
    collection: str = "jobs"


@dataclass(frozen=True)
class RayJobConfig:
    username: str | None = None
    email: str | None = None
    submission_id: str | None = None
    description: str | None = None
    num_gpus: int | None = None
    num_cpus: int | None = None
    synced_files: list[str] | None = None
    num_workers: int | None = None
    num_gpus_per_worker: int | None = None
    num_cpus_per_worker: int | None = None
    accelerator_type: str | None = None


@dataclass(frozen=True)
class DataSyncConfig:
    local_dir: str | None = None
    nfs_dir: str | None = None
    obj_storage_ssh: str | None = None
    obj_storage_data: str | None = None
    sync_interval: int | None = None
    profile_name: str | None = None


@dataclass
class FSDPConfig:
    """Configuration for PyTorch FSDP via Accelerate.
    
    - sharding_strategy: How model states are partitioned across ranks.
        - FULL_SHARD: shard params, grads, optimizer states (ZeRO-3). Lowest VRAM; highest comms.
        - SHARD_GRAD_OP: shard grads+opt states only (ZeRO-2). Good balance.
        - NO_SHARD: replicate everything (like DDP). Easiest; most VRAM.
        - HYBRID_SHARD: shard within node, replicate across nodes. Good for multi-node.
        - HYBRID_SHARD_ZERO2: hybrid ZeRO-2 variant;
            may appear as private enum in some torch versions.
            Prefer HYBRID_SHARD if your torch doesn't expose it.
        - Example:
            - Single-node, huge model, tight VRAM: FULL_SHARD
            - Multi-node, limited interconnect: HYBRID_SHARD
            - Debugging or simplest baseline: NO_SHARD
    - backward_prefetch: Overlap communication with backward compute.
        - BACKWARD_PRE: prefetch next layer's params before its backward. More overlap, slightly higher memory.
        - BACKWARD_POST: prefetch after a layer's backward. Lower memory, slightly less overlap.
        - NONE: disable prefetch. Simplest; can increase stalls.
        - Example:
            - Tall transformer blocks with stable memory: BACKWARD_PRE
            - Memory-constrained runs: BACKWARD_POST
    - cpu_offload (bool): Offload params/grads to CPU when not used.
        - Saves GPU memory; adds PCIe/NVLink traffic and can slow steps.
        - Example: 24 GB GPUs with a 13B-param model → set true to fit, expect lower throughput.
    - use_orig_params (bool): Keep and operate on original parameter objects.
        - Helps with standard optimizer flows and name-based param groups; generally recommended true.
        - Example: if you group parameters by name (e.g., different weight decay), keep true so groups still match your model structure.
    - sync_module_states (bool): Broadcast parameters from rank 0 at FSDP construction.
        - Ensures identical model init across ranks when you initialize separately on each process.
        - Example: random init on all ranks → set true to avoid desync.
    - limit_all_gathers (bool): Throttle all-gather usage to reduce peak memory.
        - Can mitigate OOM spikes at the cost of some slowdown.
        - Example: intermittent OOMs during attention blocks → set true.
    - auto_wrap_policy: Function that decides which submodules to wrap with FSDP.
        - In your code, "size" uses size_based_auto_wrap_policy(min_num_params=cfg.fsdp.min_params).
        - Larger min_params wraps only big blocks (e.g., transformer blocks). Too small can over-fragment and slow down.
        - Example:
            - Transformer model: auto_wrap_policy="size" and min_params=20_000_000 to wrap each block cleanly.
            - Small models: leave None (wrap top-level only).
    """
    enable: bool = False
    fsdp_version: int = 1
    sharding_strategy: str | bool = "FULL_SHARD"
    # state_dict_type: str = "FULL"
    backward_prefetch: str | None = "BACKWARD_POST"
    cpu_offload: bool = False
    use_orig_params: bool = True
    sync_module_states: bool = True
    limit_all_gathers: bool = False
    auto_wrap_policy: str | None = "size_based_wrap"  # "size_based_wrap" or "transformer_based_wrap"
    min_params: int = 10_000_000
    activation_checkpointing: bool = False


@dataclass
class TrainPipelineConfig(HubMixin):

    dataset: BaseDatasetConfig = field(default_factory=TrainLeRobotDatasetConfig)
    """
    Training dataset config.
    """

    robot_setup: RobotSetupConfig | None = None
    """
    Robot setup config.
    """

    env: EnvRunnerConfig | None = None
    """
    Reserved for simulators.
    """

    policy: PreTrainedConfig | None = None
    """
    Policy config.
    """

    torch_compile: bool = False
    """
    Whether to use torch.compile to speed up the policy.
    """

    output_dir: Path | None = None
    """
    Set `dir` to where you would like to save all of the run outputs. If you run another training session
    with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    """

    job_name: str | None = None
    """
    Wandb job name.
    """
    
    resume: bool = False
    """
    Set `resume` to true to resume a previous run. In order for this to work, you will need to make sure
    `dir` is the directory of an existing run with at least one checkpoint in it.
    Note that when resuming a run, the default behavior is to use the configuration from the checkpoint,
    regardless of what's provided with the training command at the time of resumption.
    """

    reset_normalizer: bool = False  # TODO: This is not used.
    """
    Whether to reset the normalizer.
    """

    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 42

    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)

    long_horizon_training: bool = False

    # EMA decay rate (0 to disable EMA)
    # FSDP configuration
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)

    gradient_accumulate_every: int = 1

    debug: bool = False
    steps: int = 100_000
    log_freq: int = 1000
    eval_freq: int = 1000
    resample_freq: int = 10_000
    save_checkpoint: bool = True
    max_saved_checkpoints: int = 10
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    save_freq: int = 10_000
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None

    evaluation: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)

    mongo: MongoConfig = field(default_factory=MongoConfig)

    # Ray Job Submission
    ray_job: RayJobConfig = field(default_factory=RayJobConfig)

    data_sync: DataSyncConfig = field(default_factory=DataSyncConfig)

    def __post_init__(self):
        self.checkpoint_path = None

        if self.debug:
            logging.warning(
                colored(
                    "Debug mode is enabled. Overriding training config with: "
                    f"steps={self.steps}, eval_freq={self.eval_freq} "
                    f"log_freq={self.log_freq}, "
                    f"save_freq={self.save_freq}, wandb.enable={self.wandb.enable}, "
                    f"job_name={self.job_name}",
                    "yellow",
                    attrs=["bold"],
                )
            )
            self.steps = 20
            self.eval_freq = 20
            # self.rollout_every = 20
            self.log_freq = 10
            self.save_freq = 20
            self.wandb.enable = False
            self.job_name = (
                "debug" if self.job_name is None else self.job_name + "_debug"
            )

    def validate(self, parse_args: bool = True):
        if parse_args:
            # This is for backward compatibility for training with cli args.
            # HACK: We parse again the cli args here to get the pretrained paths if there was some.
            # Get the "policy.path" from the cli args.
            policy_path = parser.get_path_arg("policy")

            # Policy path and self self.resume are mutually exclusive.
            assert not (policy_path and self.resume), (
                "Policy path and resume are mutually exclusive."
            )

            if policy_path:
                # Only load the policy config
                cli_overrides: Dict[str, Any] = parser.get_cli_overrides("policy")
                # policy_config_cls = PreTrainedConfig.get_choice_class()
                self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
                self.policy.pretrained_path = policy_path
                # for k, v in cli_overrides.items():
                #     setattr(self.policy, k, v)
            elif self.resume:
                # The entire train config is already loaded, we just need to get the checkpoint dir
                config_path = parser.parse_arg("config_path")  # To train config.
                if not config_path:
                    raise ValueError(
                        f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
                    )
                policy_path = Path(config_path).parent
                self.policy.pretrained_path = policy_path
                self.checkpoint_path = policy_path.parent  # For loading the training stats.

        # data transform config override, if exists in policy config
        if self.policy.data_transform_override is not None:
            self.robot_setup.data_transform.update(self.policy.data_transform_override)
            logging.info(
                f"data transform overriden by policy: {self.policy.data_transform_override}"
            )

        if (
            not self.resume
            and isinstance(self.output_dir, Path)
            and self.output_dir.is_dir()
        ):
            raise FileExistsError(
                f"Output directory {self.output_dir} alreay exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path(f"{OUTPUT_DIR}/train") / train_dir

        if not self.use_policy_training_preset and (
            self.optimizer is None or self.scheduler is None
        ):
            raise ValueError(
                "Optimizer and Scheduler must be set when the policy presets are not used."
            )
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = self.policy.get_optimizer_preset()
            self.scheduler = self.policy.get_scheduler_preset()
        # If resume, this will be loaded from the checkpoint.

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]

    def to_dict(self) -> dict:
        return draccus.encode(self)

    def _save_pretrained(self, save_directory: Path) -> None:
        with (
            open(save_directory / TRAIN_CONFIG_NAME, "w") as f,
            draccus.config_type("json"),
        ):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: Type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                print(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            logging.info(
                f"[TrainPipelineConfig] {model_id} is not a directory or file, downloading {TRAIN_CONFIG_NAME} from {model_id}."
            )
            try:
                config_file = hf_hub_download(
                    repo_id=model_id,
                    filename=TRAIN_CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                ) from e

        cli_args = kwargs.pop("cli_args", [])
        cfg = draccus.parse(cls, config_file, args=cli_args)

        return cfg
