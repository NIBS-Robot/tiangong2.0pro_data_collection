"""
Author: junhao.tu
Date: 2025-06-07 13:50:06
LastEditors: junhao.tu
LastEditTime: 2025-06-16 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train.py
Description: Training script with EMA support with simulation data

# H100 server:
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=0\
    uv run python script/train_ema_sim.py \
    --steps 160 \
    --dataset.type=lerobot \
    --dataset.video_backend=decord \
    --dataset.root=/home/jinhong/NAS/datasets/simulation_datasets/robomimic/test \
    --dataset.load_additional_info true \
    --dataset.load_prompt_keys false \
    --policy.type=diffpo_dit --policy.freq=10\
    --robot_setup.type=mimic_singlearm \
    --wandb.project=test_sim \
    --job_name=vit_lang_dit \
    --dataloader.batch_size=10 \
    --dataloader.num_workers=4 \
    --save_freq=160 \
    --env.type=mimic

# 4090 server:
CUDA_VISIBLE_DEVICES=1\
    python script/train_ema_sim.py \
    --steps 90000 \
    --dataset.type=lerobot \
    --dataset.video_backend=decord \
    --dataset.root=/home/house3/nas/datasets/simulation_datasets/robomimic/square/mh/lerobot_v141 \
    --dataset.load_additional_info true \
    --dataset.load_prompt_keys false \
    --policy.type=diffpo_dit --policy.freq=10\
    --robot_setup.type=mimic_singlearm \
    --wandb.project=test_sim \
    --job_name=vit_lang_dit \
    --dataloader.batch_size=10 \
    --dataloader.num_workers=4 \
    --save_freq=2000 \
    --env.type=mimic

# 5090 server is not available due to nvidia driver issue.
"""

import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.amp import GradScaler
from tqdm import tqdm
import time
import copy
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
    init_logging,
)

from robot_common.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from robot_common.dataset.dataset_utils.utils import cycle
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker

# from robot_learning.script.eval import eval_policy_trajectory_plot
# from policy_learning.policy.modules.ema.ema_model import EMAModel
from policy_learning.policy.modules.ema.ema_model import EMAAveragedModel

# from policy_learning.training.collate.dataset_collate_fn import BaseCollator
# from safetensors.torch import save_model
from robot_learning.simulation.env.robomimic.robomimic_image_runner import (
    RobomimicImageRunner,
)
from robot_learning.simulation.env.robomimic.utils.utils import get_sim_meta


def step_training(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    step: int,
    batch: dict[str, torch.Tensor | Any],
    optimizer: Optimizer,
    grad_clip_norm: float,
    grad_scaler: GradScaler,
    device: torch.device,
    lr_scheduler: LRScheduler | None = None,
    use_amp: bool = False,
    lock=None,
    ema: EMAAveragedModel | None = None,
    gradient_accumulate_every: int = 1,
) -> tuple[MetricsTracker, dict]:
    batch = dict_apply(
        batch,
        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
    )
    start_time = time.perf_counter()
    policy.train()
    with torch.autocast(device_type=device.type) if use_amp else nullcontext():
        loss, output_dict = policy.forward(batch)
        loss = loss / gradient_accumulate_every
    grad_scaler.scale(loss).backward()

    # Gradient accumulation to compensate for small batch size.
    if (step + 1) % gradient_accumulate_every == 0:
        # Unscale the gradient of the optimizer's
        # assigned params in-place **prior to gradient clipping**.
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

        # Update EMA model
        if ema is not None:
            ema.step(policy)

        train_metrics.loss = loss.detach().item()
        train_metrics.global_step = step
        train_metrics.grad_norm = grad_norm.item()
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - start_time
        train_metrics.step()
    else:
        train_metrics.loss = loss.item()
        train_metrics.global_step = step
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - start_time

    return train_metrics, output_dict


@parser.wrap()
def main(cfg: TrainPipelineConfig):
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

    if cfg.seed is not None:
        set_seed(cfg.seed)

    device = get_safe_torch_device(cfg.policy.device, log=True)
    logging.info(f"Using device: {device}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("[Train] Creating policy.")
    logging.info(f"Policy config: {cfg.policy}")
    # ...
    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        # env_cfg=None,
        use_compile=cfg.torch_compile,
    )

    # Create output directory if it doesn't exist
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Create EMA model
    ema: EMAAveragedModel | None = None
    if cfg.ema.use_ema:
        if cfg.resume:
            # TODO: Implement resuming from checkpoint with EMA.
            raise NotImplementedError(
                "Resuming from checkpoint with EMA is not supported."
            )
        else:
            logging.info("[Train] Creating EMA model.")
            # ema_model: PreTrainedPolicy = copy.deepcopy(policy)
            # ema = EMAAveragedModel(
            #     model=ema_model,
            #     update_after_step=cfg.ema.update_after_step,
            #     inv_gamma=cfg.ema.inv_gamma,
            #     power=cfg.ema.power,
            #     min_value=cfg.ema.min_value,
            #     max_value=cfg.ema.max_value,
            # )
            ema = EMAAveragedModel(
                model=policy,
                decay=cfg.ema.decay,
                device=cfg.ema.device,
                update_every=cfg.ema.update_every,
                start_after=cfg.ema.start_after,
                dtype=cfg.ema.dtype,
            )

    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer = optimizer_to(optimizer, device)
    grad_scaler = GradScaler(device, enabled=cfg.policy.use_amp)
    logging.info(f"{cfg.policy.use_amp=}")
    logging.info(f"Optimizer: {cfg.optimizer}")
    logging.info(f"Scheduler: {cfg.scheduler}")

    # Create RobomimicImageRunner for rollout
    shape_meta, env_meta, _ = get_sim_meta(cfg.dataset.root)
    runner = RobomimicImageRunner(
        output_dir=cfg.output_dir,
        dataset_path=cfg.dataset.root,
        env_meta=env_meta,
        shape_meta=shape_meta,
        n_obs_steps=cfg.env.n_obs_steps,
        n_action_steps=cfg.env.n_action_steps,
        n_train=cfg.env.n_train,
        n_train_vis=cfg.env.n_train_vis,
        n_test=cfg.env.n_test,
        n_test_vis=cfg.env.n_test_vis,
        max_steps=cfg.env.max_steps,
        render_obs_key=cfg.env.render_obs_key,
        fps=cfg.env.fps,
        crf=cfg.env.crf,
        abs_action=cfg.env.abs_action,
    )
    # logging.info(f"Runner type: {cfg.env.type}")

    step = 0  # Global step
    if cfg.resume:
        # If resuming from checkpoint, load all the training state.
        logging.info(f"Resuming from checkpoint: {cfg.checkpoint_path}")
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )

    num_learnable_params = sum(
        p.numel() for p in policy.parameters() if p.requires_grad
    )
    num_total_params = sum(p.numel() for p in policy.parameters())

    logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    logging.info(f"Training for {cfg.steps // cfg.gradient_accumulate_every} steps")
    logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    logging.info(f"{dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")
    logging.info(
        f"VRAM usage of the policy: {torch.cuda.memory_allocated() / 1024**3} GiB."
    )

    # Cache video frames to speed up sampling.
    # Caching itself takes time, so we do it after loading the model.
    dataset.cache_video()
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

    last_log_step = -1
    last_save_step = -1
    last_rollout_step = -1

    pbar = tqdm(range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False)
    for _ in pbar:
        start_time = time.perf_counter()
        batch = next(dl_iter)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        # logging.info(f"Raw batch from dataloader:")
        # for key, value in batch.items():
        #     try:
        #         logging.info(f"key: {key}, value shape: {value.shape}")
        #     except:
        #         logging.info(f"key: {key}, value type: {type(value)}")
        # Resample a batch for rollout test.

        if sampled_batch is None or step % resample_freq == 0:
            sampled_batch = {}
            # Sample a single batch for rollout test.
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    sampled_batch[key] = value[[-1]].clone()
                elif isinstance(value, list):
                    sampled_batch[key] = [copy.deepcopy(value[-1])]

        batch = model_preprocessor(batch)

        # logging.info(f"Processed batch:")
        # for key, value in batch.items():
        #     try:
        #         logging.info(f"key: {key}, value shape: {value.shape}")
        #     except:
        #         logging.info(f"key: {key}, value type: {type(value)}")

        train_tracker, output_dict = step_training(
            train_metrics=train_tracker,
            policy=policy,
            step=step,
            batch=batch,
            optimizer=optimizer,
            grad_clip_norm=cfg.optimizer.grad_clip_norm,
            grad_scaler=grad_scaler,
            device=device,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
            ema=ema,
            gradient_accumulate_every=cfg.gradient_accumulate_every,
        )

        # Log, save, and rollout flags
        is_log_step = (
            cfg.log_freq > 0 and (train_tracker.steps + 1) % cfg.log_freq == 0
        ) and last_log_step != train_tracker.steps
        is_saving_step = (
            (train_tracker.steps + 1) % cfg.save_freq == 0 or (step + 1) == cfg.steps
        ) and last_save_step != train_tracker.steps
        is_rollout_step = (
            cfg.env.rollout_every > 0
            and (train_tracker.steps + 1) % cfg.env.rollout_every == 0
        ) and last_rollout_step != train_tracker.steps
        step += 1

        # Log
        if is_log_step:
            last_log_step = train_tracker.steps
            pbar.set_postfix(train_tracker.to_dict())
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        # Checkpoint Saving
        if cfg.save_checkpoint and is_saving_step:
            last_save_step = train_tracker.steps
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            if ema is not None:
                save_checkpoint(
                    checkpoint_dir,
                    step,
                    cfg,
                    policy,
                    optimizer,
                    lr_scheduler,
                    ema.model,
                )
            else:
                save_checkpoint(
                    checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler
                )
            update_last_checkpoint(checkpoint_dir)
            if wandb_logger:
                wandb_logger.log_policy(checkpoint_dir)

        # Online Rollout
        if is_rollout_step:
            last_rollout_step = train_tracker.steps
            if ema is not None:
                rollout_model = ema.model
            else:
                rollout_model = policy
            rollout_model.eval()
            # rollout_batch = model_preprocessor(copy.deepcopy(sampled_batch))

            with (
                torch.no_grad(),
                (
                    torch.autocast(device_type=device.type)
                    if cfg.policy.use_amp
                    else nullcontext()
                ),
            ):
                # Run rollout and get results
                rollout_results = runner.run(policy=rollout_model)
                # Log rollout results to wandb
                wandb_logger.log_rollout(rollout_results, step)


if __name__ == "__main__":
    init_logging()
    main()
