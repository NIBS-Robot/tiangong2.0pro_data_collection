"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-07 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train.py
Description: Training script with EMA support

Usage:

pi0:

pip install deepspeed

deepspeed --include=localhost:3,5,7 robot_learning/script/train_ema_deepspeed.py \
    --deepspeed.enabled=True \
    --deepspeed.config=/scratch/wty/code/policy_learning_pipline/robot_learning/config/ds/ds_config.json \
    --dataset.root="/scratch/wty/code/coffee_5" \
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size="[240,320]" \
    --dataset.load_prompt_keys=true \
    --policy.path="/scratch/wty/lerobot/ckpts/pi0" \
    --policy.use_relative_action=true \
    --policy.freq=15 \
    --robot_setup.type="xarm_wsg" \
    --job_name="xarm_coffee_800_reverse" \
    --dataloader.batch_size=16 \
    --dataloader.num_workers=8
"""

import os
import torch
from torch.optim import Optimizer
from torch.amp import GradScaler
from tqdm import tqdm
import time
import copy

# from pprint import pformat
from contextlib import nullcontext
from typing import Any
from termcolor import colored
from robot_common.utils.pytorch_util import dict_apply, optimizer_to
import logging

from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.dataset.factory import make_training_dataset
from robot_common.utils.wandb_utils import WandBLogger
from robot_common.utils.random_utils import set_seed
from policy_learning.policy.factory import make_policy
from policy_learning.training.optim.factory import make_optimizer_and_scheduler
from robot_learning.config import parser
from robot_common.utils.utils_fn import (
    format_big_number,
    get_safe_torch_device,
    # has_method,
    init_logging,
)
from policy_learning.policy.common.utils import get_device_from_parameters
from robot_common.utils.train_utils import (
    get_step_checkpoint_dir,
    # get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from robot_common.dataset.dataset_utils.utils import cycle
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker
from robot_learning.script.eval import eval_policy_trajectory_plot
from policy_learning.policy.modules.ema.ema_model import EMAModel

# -----------------------------
# Added for DeepSpeed integration
# -----------------------------
import deepspeed


def step_training(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: dict[str, torch.Tensor | Any],
    optimizer: Optimizer,
    grad_clip_norm: float,
    grad_scaler: GradScaler,
    lr_scheduler=None,
    use_amp: bool = False,
    lock=None,
    ema: EMAModel | None = None,
    deepspeed_engine=None,
) -> tuple[MetricsTracker, dict]:
    """
    Perform one training step.
    If deepspeed_engine is provided (non-None), we use DeepSpeed's
    backward/step calls. Otherwise, we do standard PyTorch training with amp.
    """
    start_time = time.perf_counter()
    device = get_device_from_parameters(policy)
    policy.train()

    if deepspeed_engine is not None:
        # -----------------------------
        # DeepSpeed-based forward/backward
        # -----------------------------
        with torch.autocast(device_type=device.type) if use_amp else nullcontext():
            loss, output_dict = deepspeed_engine(batch)  # forward pass using DS engine
        deepspeed_engine.backward(loss)

        # Clip gradient norm if needed (DeepSpeed also supports built-in clip, but we do it here to preserve structure)
        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                deepspeed_engine.module.parameters(),
                grad_clip_norm,
                error_if_nonfinite=False,
            )

        deepspeed_engine.step()
        # Because DS is managing optimizer and scaler,
        # we skip the explicit grad_scaler steps to avoid duplication.

        # Manually update EMA with the *model* inside engine
        if ema is not None:
            ema.step(deepspeed_engine.module)

        # We track the gradient norm from DS.
        # DS doesn't expose it directly; we approximate:
        grad_norm = 0.0
        for p in deepspeed_engine.module.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm**0.5

        # We also track the learning rate from the first param group
        current_lr = deepspeed_engine.optimizer.param_groups[0]["lr"]

    else:
        # -----------------------------
        # Original PyTorch-based forward/backward
        # -----------------------------
        with torch.autocast(device_type=device.type) if use_amp else nullcontext():
            loss, output_dict = policy.forward(batch)
        grad_scaler.scale(loss).backward()

        # Unscale the gradient prior to clipping
        grad_scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            grad_clip_norm,
            error_if_nonfinite=False,
        )

        # Perform the step with grad_scaler
        with lock if lock is not None else nullcontext():
            grad_scaler.step(optimizer)
        grad_scaler.update()
        optimizer.zero_grad()

        if lr_scheduler is not None:
            lr_scheduler.step()

        if ema is not None:
            ema.step(policy)

        # The current_lr from the first optimizer param group
        current_lr = optimizer.param_groups[0]["lr"]

    train_metrics.loss = loss.item()
    train_metrics.grad_norm = (
        grad_norm if isinstance(grad_norm, float) else grad_norm.item()
    )
    train_metrics.lr = current_lr
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    """
    Main training function. We now optionally use DeepSpeed if `cfg.deepspeed.enabled` is True.
    """
    # print("HOSTNAME =", socket.gethostname())
    # print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    # print("LOCAL_RANK =", os.environ.get("LOCAL_RANK"))
    # print("RANK =", os.environ.get("RANK"))

    # print("torch.cuda.device_count() =", torch.cuda.device_count())
    # for i in range(torch.cuda.device_count()):
    #     print(f" - Device {i} name: {torch.cuda.get_device_name(i)}")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    print("LOCAL_RANK =", local_rank)
    print(
        "Now using device:",
        torch.cuda.current_device(),
        torch.cuda.get_device_name(torch.cuda.current_device()),
    )

    # Make the dataset:
    cfg.validate()

    if cfg.wandb.enable and cfg.wandb.project:
        wandb_logger = WandBLogger(cfg)
        logging.info(colored("Logs will be saved to wandb.", "green", attrs=["bold"]))
    else:
        wandb_logger = None
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    logging.info("Creating training dataset")
    dataset = make_training_dataset(cfg)
    dataset.cache_video()

    if cfg.seed is not None:
        set_seed(cfg.seed)

    device = get_safe_torch_device(cfg.policy.device, log=True)
    logging.info(f"Using device: {device}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("[Train] Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        env_cfg=None,
        use_compile=cfg.torch_compile,
    )
    # Create EMA model
    ema: EMAModel | None = None
    if cfg.ema.use_ema:
        logging.info("[Train] Creating EMA model")
        ema = EMAModel(
            model=copy.deepcopy(policy),
            update_after_step=cfg.ema.update_after_step,
            inv_gamma=cfg.ema.inv_gamma,
            power=cfg.ema.power,
            min_value=cfg.ema.min_value,
            max_value=cfg.ema.max_value,
        )

    logging.info("[Train] Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer = optimizer_to(optimizer, device)
    grad_scaler = GradScaler(device, enabled=cfg.policy.use_amp)

    step = 0  # number of policy updates
    if cfg.resume:
        logging.info(f"Resuming from checkpoint: {cfg.checkpoint_path}")
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )

    num_learnable_params = sum(
        p.numel() for p in policy.parameters() if p.requires_grad
    )
    num_total_params = sum(p.numel() for p in policy.parameters())

    logging.info(
        colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}"
    )
    logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    logging.info(f"{dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.dataloader.num_workers,
        batch_size=cfg.dataloader.batch_size,
        shuffle=cfg.dataloader.shuffle,
        sampler=None,
        pin_memory=device.type != "cpu",
        drop_last=False,
        persistent_workers=cfg.dataloader.persistent_workers,
    )
    dl_iter = cycle(dataloader)
    model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    train_tracker = MetricsTracker(
        cfg.dataloader.batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
    )

    # Sample a batch for rollout test.
    resample_freq = cfg.resample_freq
    sampled_batch = None

    policy.train()

    # -----------------------------
    # DeepSpeed: optional initialization
    # (we add a new attribute cfg.deepspeed.enabled or similar logic)
    # If you run with `deepspeed train.py --deepspeed ...`, set this to True.
    # You also need a ds_config.json with your model parallel or zero optimization settings.
    # -----------------------------
    deepspeed_engine = None
    if hasattr(cfg, "deepspeed") and getattr(cfg.deepspeed, "enabled", False):
        # If there's a path to DeepSpeed config, parse it here
        ds_config_path = getattr(cfg.deepspeed, "config", None)
        logging.info(
            colored("DeepSpeed is enabled. Initializing...", "blue", attrs=["bold"])
        )

        # Initialize distributed if not done
        deepspeed.init_distributed()

        # NOTE: we pass in our existing optimizer & lr_scheduler if we want DS to manage them.
        # This allows us to keep the same optimizer logic while letting DS do parallelization.
        deepspeed_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
            model=policy,
            model_parameters=policy.parameters(),
            config=ds_config_path,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
        )
        # print("deepspeed.distributed.get_rank() =", deepspeed.comm.get_rank())
        # print("deepspeed.distributed.get_world_size() =", deepspeed.comm.get_world_size())
        # From this point, 'deepspeed_engine' acts like the model+optimizer for training.
        # For inference (eval) or EMA updates, we can access the underlying model via
        # deepspeed_engine.module

    pbar = tqdm(range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False)
    logging.info("Training starts.")
    for _ in pbar:
        start_time = time.perf_counter()
        batch = next(dl_iter)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        batch = model_preprocessor(batch)
        # Resample a batch for rollout test.
        if sampled_batch is None or step % resample_freq == 0:
            sampled_batch = copy.deepcopy(batch)

        batch = dict_apply(
            batch,
            lambda x: x.to(device, non_blocking=True)
            if isinstance(x, torch.Tensor)
            else x,
        )

        # -----------------------------
        # Perform one step of training (either PyTorch or DeepSpeed)
        # -----------------------------
        train_tracker, output_dict = step_training(
            train_tracker,
            policy=(deepspeed_engine.module if deepspeed_engine else policy),
            batch=batch,
            optimizer=optimizer,
            grad_clip_norm=cfg.optimizer.grad_clip_norm,
            grad_scaler=grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
            ema=ema,
            deepspeed_engine=deepspeed_engine,
        )

        step += 1
        train_tracker.step()

        # Logging, saving, and evaluation
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_eval_step = cfg.eval_freq > 0 and step % cfg.eval_freq == 0

        if is_log_step:
            pbar.set_postfix(train_tracker.to_dict())
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            if ema is not None:
                # When using EMA, we generally save the EMA model
                # (it typically gives better performance than the raw model)
                if deepspeed_engine is not None:
                    save_checkpoint(
                        checkpoint_dir,
                        step,
                        cfg,
                        ema.averaged_model,
                        deepspeed_engine.optimizer,
                        lr_scheduler,
                    )
                else:
                    save_checkpoint(
                        checkpoint_dir,
                        step,
                        cfg,
                        ema.averaged_model,
                        optimizer,
                        lr_scheduler,
                    )
            else:
                # If no EMA, just save the current model
                if deepspeed_engine is not None:
                    save_checkpoint(
                        checkpoint_dir,
                        step,
                        cfg,
                        deepspeed_engine.module,
                        deepspeed_engine.optimizer,
                        lr_scheduler,
                    )
                else:
                    save_checkpoint(
                        checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler
                    )
            update_last_checkpoint(checkpoint_dir)
            if wandb_logger:
                wandb_logger.log_policy(checkpoint_dir)

        if is_eval_step:
            # Evaluate with the EMA model if available, else the current model
            eval_model = (
                ema.averaged_model
                if ema is not None
                else (deepspeed_engine.module if deepspeed_engine else policy)
            )
            eval_model.eval()
            with (
                torch.no_grad(),
                torch.autocast(device_type=device.type)
                if cfg.policy.use_amp
                else nullcontext(),
            ):
                eval_policy_trajectory_plot(
                    step=step,
                    policy=eval_model,
                    sampled_batch=sampled_batch,
                    device=device,
                    output_dir=cfg.output_dir / "eval",
                    wandb_logger=wandb_logger,
                )
            eval_model.train()


if __name__ == "__main__":
    init_logging()
    main()
