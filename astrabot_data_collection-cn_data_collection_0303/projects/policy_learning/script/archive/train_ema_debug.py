"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-07 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train.py
Description: TODO: Debugging training pipeline without gradscaler and amp.
"""

import os
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

# from torch.amp import GradScaler
from tqdm import tqdm
import time
import copy

# from pprint import pformat
from contextlib import nullcontext
from typing import Any
from termcolor import colored
from robot_common.utils.pytorch_util import dict_apply, optimizer_to
import logging
# from robot_common.utils.utils_fn import init_logging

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

# from policy_learning.policy.common.utils import get_device_from_parameters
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


def step_training(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: dict[str, torch.Tensor | Any],
    optimizer: Optimizer,
    # grad_clip_norm: float,
    # grad_scaler: GradScaler,
    device: torch.device,
    lr_scheduler: LRScheduler | None = None,
    # use_amp: bool = False,
    # lock = None,
    ema: EMAModel | None = None,
) -> tuple[MetricsTracker, dict]:
    batch = dict_apply(
        batch,
        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
    )
    start_time = time.perf_counter()
    policy.train()
    # with torch.autocast(device_type=device.type) if use_amp else nullcontext():
    loss, output_dict = policy.forward(batch)
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    # Step through pytorch scheduler at every batch instead of epoch
    if lr_scheduler is not None:
        lr_scheduler.step()

    # Update EMA model
    if ema is not None:
        ema.step(policy)

    train_metrics.loss = loss.item()
    # train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    # Make the dataset:
    cfg.validate()

    # make output dir
    os.makedirs(cfg.output_dir, exist_ok=True)

    if cfg.wandb.enable and cfg.wandb.project:
        wandb_logger = WandBLogger(cfg)

        logging.info(
            colored(
                f"Logs will be saved to wandb id {cfg.wandb.run_id}.",
                "green",
                attrs=["bold"],
            )
        )
    else:
        wandb_logger = None
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    # Make the dataset:
    logging.info("Creating training dataset")
    dataset = make_training_dataset(cfg)
    dataset.cache_video()

    if cfg.seed is not None:
        set_seed(cfg.seed)

    device = get_safe_torch_device(cfg.policy.device, log=True)
    logging.info(f"Using training device: {device}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        # env_cfg=None,
        use_compile=cfg.torch_compile,
    )
    # Create EMA model
    ema: EMAModel | None = None
    if cfg.ema.use_ema:
        logging.info("[Train] Creating EMA model.")
        ema_model = copy.deepcopy(policy)
        ema = EMAModel(
            model=ema_model,
            update_after_step=cfg.ema.update_after_step,
            inv_gamma=cfg.ema.inv_gamma,
            power=cfg.ema.power,
            min_value=cfg.ema.min_value,
            max_value=cfg.ema.max_value,
        )

    logging.info("[Train] Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer = optimizer_to(optimizer, device)
    # grad_scaler = GradScaler(device, enabled=cfg.policy.use_amp)

    logging.info(f"Optimizer: {cfg.optimizer}")
    logging.info(f"Scheduler: {cfg.scheduler}")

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
        sampler=None,  # TODO: Add sampler.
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

    pbar = tqdm(range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False)
    for _ in pbar:
        start_time = time.perf_counter()
        batch = next(dl_iter)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        # Resample a batch for rollout test.
        if sampled_batch is None or step % resample_freq == 0:
            sampled_batch = copy.deepcopy(batch)
        # for key, value in policy.normalizer.params_dict.items():
        #     print(key, value["offset"], value["scale"])
        batch = model_preprocessor(batch)
        train_tracker, output_dict = step_training(
            train_tracker,
            policy,
            batch,
            optimizer,
            # cfg.optimizer.grad_clip_norm,
            # grad_scaler=grad_scaler,
            device=device,
            lr_scheduler=lr_scheduler,
            # use_amp=cfg.policy.use_amp,
            ema=ema,
        )

        step += 1
        train_tracker.step()

        # Log, save, and eval flags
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
                # When using EMA, save both the policy and the EMA model.
                checkpoint_dir_ema = get_step_checkpoint_dir(
                    cfg.output_dir, cfg.steps, step, ema=True
                )
                save_checkpoint(
                    checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler
                )
                save_checkpoint(
                    checkpoint_dir_ema, step, cfg, ema_model, optimizer, lr_scheduler
                )
            else:
                save_checkpoint(
                    checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler
                )
            update_last_checkpoint(checkpoint_dir)
            if wandb_logger:
                wandb_logger.log_policy(checkpoint_dir)

        if is_eval_step:
            eval_model = ema_model if ema is not None else policy
            eval_model.eval()
            # sampled_batch_processed = model_preprocessor(sampled_batch, eval_mode=True)
            eval_batch = model_preprocessor(copy.deepcopy(sampled_batch))
            with (
                torch.no_grad(),
                (
                    torch.autocast(device_type=device.type)
                    if cfg.policy.use_amp
                    else nullcontext()
                ),
            ):
                eval_policy_trajectory_plot(
                    step=step,
                    policy=eval_model,
                    sampled_batch=eval_batch,
                    device=device,
                    output_dir=cfg.output_dir / "eval",
                    wandb_logger=wandb_logger,
                )


if __name__ == "__main__":
    init_logging()
    main()
