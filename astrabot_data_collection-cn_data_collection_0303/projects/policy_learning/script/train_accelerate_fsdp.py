'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-12 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 23:32:07
FilePath: /rndcode/projects/policy_learning/script/train_accelerate_fsdp.py
Description: Distributed training with Accelerate.
'''

import time
import copy
import torch
import logging
import accelerate
from accelerate.utils import FullyShardedDataParallelPlugin
from tqdm import tqdm
from typing import Any
from termcolor import colored
from torch.optim import Optimizer
from contextlib import nullcontext
from torch.utils.data import DataLoader
from policy_learning.config import parser
from robot_common.utils.utils_fn import (
    init_logging,
    format_big_number,
)
from robot_common.utils.train_utils import (
    CheckpointManager,
    load_training_state,
)
from torch.optim.lr_scheduler import LRScheduler
from robot_common.utils.wandb_utils import WandBLogger
from robot_common.utils.pytorch_util import optimizer_to
from robot_common.dataset.dataset_utils.utils import cycle
from policy_learning.policy.factory import make_training_policy
from policy_learning.dataset.factory import make_training_dataset
from policy_learning.script.eval import eval_on_sampled_trajectory
from policy_learning.training.train_configs import TrainPipelineConfig
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker
from policy_learning.policy.modules.ema.ema_model import EMAAveragedModel
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.training.optim.factory import make_optimizer_and_scheduler


def step_training(
    policy: PreTrainedPolicy,
    step: int,
    batch: dict[str, torch.Tensor | Any],
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: accelerate.Accelerator,
    train_metrics: MetricsTracker | None = None,
    lr_scheduler: LRScheduler | None = None,
    use_amp: bool = False,
    ema: EMAAveragedModel | None = None,
) -> tuple[MetricsTracker, dict]:
    start_time = time.perf_counter()
    policy.train()

    # No need to move batch to device with Accelerate, it's handled automatically
    with accelerator.autocast() if use_amp else nullcontext():
        loss, output_dict = policy.forward(batch)

    # Accelerate handles backward automatically with the correct scaling
    accelerator.backward(loss)

    if accelerator.sync_gradients:
        grad_norm = accelerator.clip_grad_norm_(
            policy.parameters(),
            grad_clip_norm,
        )

        optimizer.step()
        optimizer.zero_grad()

        # Step through pytorch scheduler
        if lr_scheduler is not None:
            lr_scheduler.step()

        # Update EMA model (only on main process)
        if ema is not None:
            ema.step(accelerator.unwrap_model(policy))

        if train_metrics is not None:
            train_metrics.loss = loss.detach().item()
            train_metrics.global_step = step
            train_metrics.lr = optimizer.param_groups[0]["lr"]
            train_metrics.grad_norm = (
                grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
            )
            train_metrics.update_s = time.perf_counter() - start_time
            train_metrics.step()

    return train_metrics, output_dict


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    cfg.validate()

    # Set up proper device mapping BEFORE initializing Accelerator
    # This prevents the NCCL warning about unknown device mapping and causing a hang.
    # if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
    #     local_rank = int(os.environ["LOCAL_RANK"])
    #     torch.cuda.set_device(local_rank)
    #     logging.info(f"Set CUDA device to {local_rank} for LOCAL_RANK {local_rank}")

    # Initialize Accelerator (optionally with FSDP plugin)
    fsdp_plugin = None
    if getattr(cfg, "fsdp", None) and cfg.fsdp.enable:
        # Map string configs to torch/accelerate enums lazily to avoid hard deps at import time
        from torch.distributed.fsdp import (
            BackwardPrefetch,
            ShardingStrategy,
        )
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        sharding_map = {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
            "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
            "HYBRID_SHARD_ZERO2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        }
        backward_prefetch_map = {
            None: None,
            "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
            "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
            "NONE": None,
        }

        # auto_wrap_policy = None
        # if cfg.fsdp.auto_wrap_policy == "size":
        #     auto_wrap_policy = size_based_auto_wrap_policy(
        #         min_num_params=cfg.fsdp.min_params
        #     )

        fsdp_plugin = FullyShardedDataParallelPlugin(
            sharding_strategy=sharding_map.get(cfg.fsdp.sharding_strategy, ShardingStrategy.FULL_SHARD),
            backward_prefetch=backward_prefetch_map.get(cfg.fsdp.backward_prefetch, BackwardPrefetch.BACKWARD_POST),
            cpu_offload=cfg.fsdp.cpu_offload,
            use_orig_params=cfg.fsdp.use_orig_params,
            sync_module_states=cfg.fsdp.sync_module_states,
            limit_all_gathers=cfg.fsdp.limit_all_gathers,
            auto_wrap_policy=cfg.fsdp.auto_wrap_policy,
        )

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulate_every,
        log_with="wandb" if cfg.wandb.enable and cfg.wandb.project else None,
        device_placement=True,
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16" if cfg.policy.use_amp else "no",
        fsdp_plugin=fsdp_plugin,
    )

    # Make the dataset:
    dataset = make_training_dataset(cfg)

    if cfg.seed is not None:
        accelerate.utils.set_seed(cfg.seed)

    # With Accelerate, we get the device from accelerator
    device = accelerator.device

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True  # Important for performance.

    if accelerator.is_main_process:
        # EMA model is only initialized on the main process, if use_ema is True.
        policy, ema = make_training_policy(
            cfg=cfg.policy,
            device=device,
            dataset_stats=dataset.stats,
            robot_setup=cfg.robot_setup,
            use_compile=cfg.torch_compile,
            use_ema=cfg.ema.use_ema,
            resume=cfg.resume,  # If resuming from checkpoint, load pretrained EMA model.
            ema_config=cfg.ema,
            reset_normalizer=cfg.reset_normalizer,
        )
        checkpoint_manager = CheckpointManager(
            total_steps=cfg.steps,
            output_dir=cfg.output_dir,
            max_saved_checkpoints=cfg.max_saved_checkpoints,
            use_ema=cfg.ema.use_ema,
        )
    else:
        policy, ema = make_training_policy(
            cfg=cfg.policy,
            device=device,
            dataset_stats=dataset.stats,
            robot_setup=cfg.robot_setup,
            use_compile=cfg.torch_compile,
            use_ema=False,
            reset_normalizer=cfg.reset_normalizer,
        )
    for name, param in policy.named_parameters():
        print(f"{name} {param.dtype}")

    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer = optimizer_to(optimizer, device)
    # grad_scaler = GradScaler(device, enabled=cfg.policy.use_amp)

    step = 0  # Global step
    if cfg.resume:
        # If resuming from checkpoint, load all the training state
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )
        optimizer = optimizer_to(optimizer, device)
        if accelerator.is_main_process:
            logging.info(
                colored(
                    f"Resuming from checkpoint: {cfg.checkpoint_path} at step {step}.",
                    "magenta",
                    attrs=["bold"],
                )
            )
            logging.info(
                colored(
                    f"Optimizer: lr @ {optimizer.param_groups[0]['lr']}.",
                    "magenta",
                )
            )
            logging.info(
                colored(
                    f"LR scheduler: Step @ {lr_scheduler.last_epoch}, last_lr @ {lr_scheduler.get_last_lr()[0]}.",
                    "magenta",
                )
            )

    if accelerator.is_main_process:
        num_learnable_params = sum(
            p.numel() for p in policy.parameters() if p.requires_grad
        )
        num_total_params = sum(p.numel() for p in policy.parameters())
        logging.info(f"Total steps {cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"Training for {cfg.steps-step} ({format_big_number(cfg.steps-step)}) steps")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        logging.info(
            f"{num_learnable_params=} ({format_big_number(num_learnable_params)})"
        )
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")
        # Output the VRAM usage of the policy
        if device.type == "cuda":
            logging.info(
                f"VRAM usage of the policy: {torch.cuda.memory_allocated() / 1024**3} GiB."
            )

    # Cache video frames to speed up sampling on the main process
    if accelerator.is_main_process:
        dataset.cache_video()
    accelerator.wait_for_everyone()

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        num_workers=cfg.dataloader.num_workers,
        batch_size=cfg.dataloader.batch_size,
        shuffle=cfg.dataloader.shuffle,
        sampler=None,  # TODO: Add sampler.
        pin_memory=device.type != "cpu",
        drop_last=False,
        persistent_workers=cfg.dataloader.persistent_workers,
        collate_fn=cfg.dataloader.collate_fn,
    )
    # Prepare with accelerator - this handles the data parallel distribution
    policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        policy, optimizer, dataloader, lr_scheduler
    )

    dl_iter = cycle(dataloader)
    model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor

    # Logging for training metrics.
    train_tracker = None
    wandb_logger = None
    if accelerator.is_main_process:
        # wandb_logger = WandBLogger.init_accelerate(accelerator, wandb_kwargs)
        wandb_logger = WandBLogger(cfg)
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
        main_process_num_frames = len(dataloader) * cfg.dataloader.batch_size
        main_process_num_episodes = int(
            dataset.num_episodes * (main_process_num_frames / dataset.num_frames)
        )
        # logging.info(f"Number of epochs per epoch in main process: {main_process_num_episodes}")
        # logging.info(f"Number of frames per epoch in main process: {main_process_num_frames}")
        train_tracker = MetricsTracker(
            batch_size=cfg.dataloader.batch_size,
            num_frames=main_process_num_frames,
            num_episodes=main_process_num_episodes,
            metrics=train_metrics,
            initial_step=step,
        )

    # Sample a batch for rollout test.
    resample_freq = cfg.resample_freq
    sampled_batch = None

    last_log_step = -1
    last_save_step = -1
    last_eval_step = -1

    # Use tqdm only on main process
    if accelerator.is_main_process:
        pbar = tqdm(
            range(step, cfg.steps), desc="Training", total=cfg.steps, initial=step, leave=False
        )
    else:
        pbar = range(step, cfg.steps)

    for _ in pbar:
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if train_tracker is not None:
            train_tracker.dataloading_s = time.perf_counter() - start_time

        # Resample a batch for rollout test - only on main process
        if accelerator.is_main_process and (
            sampled_batch is None or step % resample_freq == 0
        ):
            sampled_batch = {}
            # Sample a single batch for rollout test.
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    sampled_batch[key] = value[[-1]].clone()
                elif isinstance(value, list):
                    sampled_batch[key] = [copy.deepcopy(value[-1])]

        batch = model_preprocessor(batch)

        with accelerator.accumulate(policy):
            train_tracker, output_dict = step_training(
                train_metrics=train_tracker,
                policy=policy,
                step=step,
                batch=batch,
                optimizer=optimizer,
                grad_clip_norm=cfg.optimizer.grad_clip_norm,
                accelerator=accelerator,
                lr_scheduler=lr_scheduler,
                use_amp=cfg.policy.use_amp,
                ema=ema,
            )

        # Log, save, and eval flags
        if accelerator.is_main_process:
            is_log_step = (
                cfg.log_freq > 0
                and train_tracker.steps > 0
                and train_tracker.steps % cfg.log_freq == 0
                # Avoid duplicated if using gradient accumulation.
                and last_log_step != train_tracker.steps
            )
            is_saving_step = (
                train_tracker.steps > 0
                and (
                    train_tracker.steps % cfg.save_freq == 0
                    or step + 1 == cfg.steps
                )
                and last_save_step != train_tracker.steps
            )
            is_eval_step = (
                cfg.eval_freq > 0
                and train_tracker.steps % cfg.eval_freq == 0
                and last_eval_step != train_tracker.steps
            )
            step += 1

            if is_log_step:
                last_log_step = train_tracker.steps
                if isinstance(pbar, tqdm):
                    pbar.set_postfix(train_tracker.to_dict())

                # Log with accelerator
                log_dict = train_tracker.to_dict()
                if output_dict:
                    for k, v in output_dict.items():
                        if isinstance(v, torch.Tensor):
                            output_dict[k] = v.item()
                    log_dict.update(output_dict)
                wandb_logger.log_dict(log_dict, step)
                train_tracker.reset_averages()

            if cfg.save_checkpoint and is_saving_step and accelerator.is_main_process:
                last_save_step = train_tracker.steps
                # Unwrap the model to save
                unwrapped_model = accelerator.unwrap_model(policy)
                checkpoint_manager.save_checkpoint(
                    step=step,
                    cfg=cfg,
                    policy=unwrapped_model,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    ema_model=ema.model if ema is not None else None,
                )
                # if wandb_logger:
                #     wandb_logger.log_policy(checkpoint_dir)

            if is_eval_step and accelerator.is_main_process:
                last_eval_step = train_tracker.steps

                # Get model for evaluation
                if ema is not None:
                    eval_model = ema.model
                else:
                    eval_model = accelerator.unwrap_model(policy)

                eval_model.eval()
                eval_batch = model_preprocessor(copy.deepcopy(sampled_batch))

                with (
                    torch.no_grad(),
                    accelerator.autocast() if cfg.policy.use_amp else nullcontext(),
                ):
                    eval_on_sampled_trajectory(
                        step=step,
                        policy=eval_model,
                        sampled_batch=eval_batch,
                        device=device,
                        output_dir=cfg.output_dir / "eval",
                        wandb_logger=wandb_logger,
                        plot_trajectory="2d",
                    )
        else:
            step += 1

    # Make sure all processes have completed
    accelerator.wait_for_everyone()

    # End wandb run
    # if accelerator.is_main_process:
    accelerator.end_training()


if __name__ == "__main__":
    init_logging()
    try:
        main()
    finally:
        # Properly clean up distributed environment to prevent resource leak warnings
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
