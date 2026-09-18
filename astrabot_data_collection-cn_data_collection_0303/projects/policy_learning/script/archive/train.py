"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-07 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train.py
Description:

1. Train

python policy_learning_pipline/robot_learning/script/train.py \
    --dataset.root="./data/test_set" \
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size=[240,320] \
    --policy.type="diffpo_unet" \
    --robot_setup.type="xarm_wsg"


python robot_learning/script/train.py \
    --dataset.root="/data/siyuan/pi0/code/policy_learning_pipline/data/coffee_5" \
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size=[240,320] \
    --policy.path="/data/hsy/h" \
    --policy.type="pi0" \
    --robot_setup.type="xarm_wsg"
"""

import torch
from torch.optim import Optimizer
from torch.amp import GradScaler
from tqdm import tqdm
import time
import copy
from contextlib import nullcontext
from typing import Any
from termcolor import colored
from robot_common.utils.pytorch_util import dict_apply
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
    init_logging,
)
from policy_learning.policy.common.utils import get_device_from_parameters
from robot_common.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from robot_common.dataset.dataset_utils.utils import cycle
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker
from robot_learning.script.eval import eval_policy_trajectory_plot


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
) -> tuple[MetricsTracker, dict]:
    start_time = time.perf_counter()
    device = get_device_from_parameters(policy)
    policy.train()
    with torch.autocast(device_type=device.type) if use_amp else nullcontext():
        loss, output_dict = policy.forward(batch)
        # TODO(rcadene): policy.unnormalize_outputs(out_dict)
    grad_scaler.scale(loss).backward()

    # Unscale the gradient of the optimizer's assigned params in-place **prior to gradient clipping**.
    grad_scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(),
        grad_clip_norm,
        error_if_nonfinite=False,
    )

    # Optimizer's gradients are already unscaled, so scaler.step does not unscale them,
    # although it still skips optimizer.step() if the gradients contain infs or NaNs.
    with lock if lock is not None else nullcontext():
        grad_scaler.step(optimizer)
    # Updates the scale for next iteration.
    grad_scaler.update()
    optimizer.zero_grad()
    # Step through pytorch scheduler at every batch instead of epoch
    if lr_scheduler is not None:
        lr_scheduler.step()

    # if has_method(policy, "update"):
    #     # To possibly update an internal buffer
    #     # (for instance an Exponential Moving Average like in TDMPC).
    #     policy.update()

    train_metrics.loss = loss.item()
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    # Make the dataset:
    cfg.validate()
    # logging.info(pformat(cfg.to_dict()))

    if cfg.wandb.enable and cfg.wandb.project:
        wandb_logger = WandBLogger(cfg)
        logging.info(colored("Logs will be saved to wandb.", "green", attrs=["bold"]))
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
    logging.info(f"Using device: {device}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("[Train] Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        # env_cfg=None,  # TODO: reserved for simulators.
        use_compile=cfg.torch_compile,
    )

    logging.info("[Train] Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    grad_scaler = GradScaler(device, enabled=cfg.policy.use_amp)
    # Make a dummy batch
    # dummy_batch = dataset[0]
    # for key, value in dummy_batch.items():
    #     try:
    #         logging.info(f"{key}: {value.shape}")
    #     except:
    #         logging.info(f"{key}: {value}")
    step = 0  # number of policy updates (forward + backward + optim)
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
    # if cfg.env is not None:
    #     logging.info(f"{cfg.env.task=}")
    logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    logging.info(f"{dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # Make the dataloader:
    # dataloader = torch.utils.data.DataLoader(
    #     dataset,
    #     batch_size=cfg.dataloader.batch_size,
    #     shuffle=cfg.dataloader.shuffle,
    #     num_workers=cfg.dataloader.num_workers,
    #     pin_memory=cfg.dataloader.pin_memory,
    # )
    # # Make the policy:
    # policy = make_policy(cfg)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.dataloader.num_workers,
        batch_size=cfg.dataloader.batch_size,
        shuffle=cfg.dataloader.shuffle,
        sampler=None,
        pin_memory=device.type != "cpu",
        drop_last=False,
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
    logging.info("Training starts.")
    pbar = tqdm(range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False)
    resample_freq = cfg.resample_freq
    sampled_batch = None

    policy.train()
    for _ in pbar:
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if sampled_batch is None or step % resample_freq == 0:
            sampled_batch = copy.deepcopy(batch)
        batch = model_preprocessor(batch)  # TODO: move inside the policy class.
        train_tracker.dataloading_s = time.perf_counter() - start_time
        batch = dict_apply(
            batch,
            lambda x: (
                x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x
            ),
        )
        train_tracker, output_dict = step_training(
            train_tracker,
            policy,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            grad_scaler=grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
        )

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_eval_step = cfg.eval_freq > 0 and step % cfg.eval_freq == 0

        if is_log_step:
            pbar.set_postfix(str(train_tracker))
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            save_checkpoint(checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler)
            update_last_checkpoint(checkpoint_dir)
            if wandb_logger:
                wandb_logger.log_policy(checkpoint_dir)

        if is_eval_step:
            policy.eval()
            # step_id = get_step_identifier(step, cfg.steps)
            logging.info(f"Eval policy at step {step}")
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
                    policy=policy,
                    sampled_batch=sampled_batch,
                    device=device,
                    output_dir=cfg.output_dir / "eval",
                    wandb_logger=wandb_logger,
                )
            policy.train()
            # eval_metrics = {
            #     "avg_sum_reward": AverageMeter("∑rwrd", ":.3f"),
            #     "pc_success": AverageMeter("success", ":.1f"),
            #     "eval_s": AverageMeter("eval_s", ":.3f"),
            # }
            # eval_tracker = MetricsTracker(
            #     cfg.batch_size, dataset.num_frames, dataset.num_episodes, eval_metrics, initial_step=step
            # )
            # eval_tracker.eval_s = eval_info["aggregated"].pop("eval_s")
            # eval_tracker.avg_sum_reward = eval_info["aggregated"].pop("avg_sum_reward")
            # eval_tracker.pc_success = eval_info["aggregated"].pop("pc_success")
            # logging.info(eval_tracker)
            # if wandb_logger:
            #     wandb_log_dict = {**eval_tracker.to_dict(), **eval_info}
            #     wandb_logger.log_dict(wandb_log_dict, step, mode="eval")
            #     wandb_logger.log_video(eval_info["video_paths"][0], step, mode="eval")


if __name__ == "__main__":
    init_logging()
    main()
