"""
Author: junhao.tu
Date: 2025-06-05 21:29:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-21 18:27:03
FilePath: /code/projects/robot_learning/robot_learning/script/train_accelerate_sim.py
Description: Training script with Accelerate with simulation data

# H100 server:
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 \
script/train_accelerate_sim.py \
--steps=2000 \
--dataset.video_backend=decord \
--ema.use_ema=true \
--dataset.type=lerobot \
--dataset.root=/home/jinhong/NAS/datasets/simulation_datasets/robomimic/test \
--dataset.load_additional_info=true \
--dataset.load_prompt_keys=false \
--policy.type=diffpo_dit \
--policy.freq=10 \
--policy.use_relative_action=true \
--robot_setup.type=mimic_singlearm \
--wandb.project=test_sim \
--job_name=vit_lang_dit_acc \
--dataloader.batch_size=10 \
--dataloader.num_workers=4 \
--dataloader.collate_fn=variable_length \
--save_freq=100 \
--env.type=mimic

# 4090 server:
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 \
script/train_accelerate_sim.py \
--steps=60000 \
--dataset.video_backend=decord \
--ema.use_ema=true \
--dataset.type=lerobot \
--dataset.root=/home/jinhong/NAS/datasets/simulation_datasets/robomimic/test/merge_test/ \
--dataset.load_additional_info=true \
--dataset.load_prompt_keys=false \
--policy.type=diffpo_dit \
--policy.freq=10 \
--policy.use_relative_action=true \
--robot_setup.type=mimic_singlearm \
--wandb.project=test_sim \
--job_name=vit_lang_dit_acc \
--dataloader.batch_size=10 \
--dataloader.num_workers=2 \
--save_freq=1000 \
--env.type=mimic

# 5090 server is not available due to nvidia driver issue.
"""

# import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

# from torch.amp import GradScaler
from tqdm import tqdm
import time
import copy
from contextlib import nullcontext
from typing import Any

# from termcolor import colored
from robot_common.utils.pytorch_util import optimizer_to
import logging
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.dataset.factory import make_training_dataset
from robot_common.utils.wandb_utils import WandBLogger

# from robot_common.utils.random_utils import set_seed
from policy_learning.policy.factory import make_policy
from policy_learning.training.optim.factory import make_optimizer_and_scheduler
from policy_learning.config import parser
from robot_common.utils.utils_fn import (
    format_big_number,
    init_logging,
)
from robot_common.utils.train_utils import (
    CheckpointManager,
    load_training_state,
)
from robot_common.dataset.dataset_utils.utils import cycle
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker

# from robot_learning.script.eval import eval_on_sampled_trajectory
from policy_learning.policy.modules.ema.ema_model import EMAAveragedModel
import accelerate
from accelerate import Accelerator
from simulation.robomimic.robomimic_image_runner import RobomimicImageRunner
from simulation.robomimic.dataset.utils import get_sim_meta
from simulation.robomimic.configs import MimicSingleArmTaskConfig
from simulation.robomimic.configs import MimicSingleArmDataConfig


def step_training(
    policy: PreTrainedPolicy,
    step: int,
    batch: dict[str, torch.Tensor | Any],
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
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

    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulate_every,
        log_with="wandb" if cfg.wandb.enable and cfg.wandb.project else None,
        device_placement=True,  # Explicitly enable device placement
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16"
        if cfg.policy.use_amp
        else "no",  # Explicitly set mixed precision
    )

    # Make the dataset:
    dataset = make_training_dataset(cfg)

    if cfg.seed is not None:
        accelerate.utils.set_seed(cfg.seed)

    # With Accelerate, we get the device from accelerator
    device = accelerator.device
    logging.info(f"Training process using device: {device}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Create policy
    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        use_compile=cfg.torch_compile,
    )

    # Create EMA model (only on main process)
    ema: EMAAveragedModel | None = None
    if cfg.ema.use_ema and accelerator.is_main_process:
        if cfg.resume:
            # TODO: Implement resuming from checkpoint with EMA.
            raise NotImplementedError(
                "Resuming from checkpoint with EMA is not supported."
            )
        else:
            if accelerator.is_main_process:
                logging.info("Using Exponential Moving Average (EMA) model.")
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

    checkpoint_manager = CheckpointManager(
        total_steps=cfg.steps,
        output_dir=cfg.output_dir,
        max_saved_checkpoints=cfg.max_saved_checkpoints,
        use_ema=cfg.ema.use_ema,
    )

    # Create RobomimicImageRunner for rollout only at the main process
    if accelerator.is_main_process:
        runners = []
        shape_meta, env_meta, task_runners = get_sim_meta(cfg.dataset.root)

        # init a runner for each task
        for runner_task_name in task_runners:
            runner_env_meta = copy.deepcopy(env_meta)
            runner_env_meta["env_name"] = runner_task_name

            logging.info(f"Setting up runner for task {runner_task_name}")
            runner = RobomimicImageRunner(
                output_dir=cfg.output_dir,
                dataset_path=cfg.dataset.root,
                env_meta=runner_env_meta,
                shape_meta=shape_meta,
                data_cfg=MimicSingleArmDataConfig(),
                task_cfg=MimicSingleArmTaskConfig(),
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
                device_num=cfg.env.device_num,
            )
            runners.append(runner)
            logging.info(f"Initialized runner for task {runner_task_name}")
        logging.info(f"Initialized {len(runners)} runners for simulation")

    step = 0  # Global step
    if cfg.resume:
        # If resuming from checkpoint, load all the training state.
        if accelerator.is_main_process:
            logging.info(f"Resuming from checkpoint: {cfg.checkpoint_path}")
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )

    num_learnable_params = sum(
        p.numel() for p in policy.parameters() if p.requires_grad
    )
    num_total_params = sum(p.numel() for p in policy.parameters())

    if accelerator.is_main_process:
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"Training for {cfg.steps} steps")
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
    # if accelerator.is_main_process:
    #     logging.info(f"Using collate function: {cfg.dataloader.collate_fn}")
    #     if cfg.dataloader.collate_fn is not None:
    #         logging.info(f"Collate function type: {type(cfg.dataloader.collate_fn)}")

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
    last_rollout_step = -1

    # Use tqdm only on main process
    if accelerator.is_main_process:
        pbar = tqdm(
            range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False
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

        # Log, save, and rollout flags
        if accelerator.is_main_process:
            is_log_step = (
                cfg.log_freq > 0 and (train_tracker.steps + 1) % cfg.log_freq == 0
            ) and last_log_step != train_tracker.steps
            is_saving_step = (
                (train_tracker.steps + 1) % cfg.save_freq == 0
                or (step + 1) == cfg.steps
            ) and last_save_step != train_tracker.steps
            is_rollout_step = (
                cfg.env.rollout_every > 0
                and (train_tracker.steps + 1) % cfg.env.rollout_every == 0
            ) and last_rollout_step != train_tracker.steps
            step += 1

            # Log
            if is_log_step:
                last_log_step = train_tracker.steps
                if isinstance(pbar, tqdm):
                    pbar.set_postfix(train_tracker.to_dict())

                # Log with accelerator
                log_dict = train_tracker.to_dict()
                if output_dict:
                    log_dict.update(output_dict)
                wandb_logger.log_dict(log_dict, step)
                train_tracker.reset_averages()

            # Online Rollout
            if is_rollout_step:
                last_rollout_step = train_tracker.steps
                if ema is not None:
                    rollout_model = ema.model
                else:
                    rollout_model = accelerator.unwrap_model(policy)

                rollout_model.eval()

                with (
                    torch.no_grad(),
                    (
                        torch.autocast(device_type=device.type)
                        if cfg.policy.use_amp
                        else nullcontext()
                    ),
                ):
                    # Use parallel rollout instead of sequential
                    logging.info(f"Starting parallel rollout for {len(runners)} tasks")
                    all_rollout_results = RobomimicImageRunner.run_parallel_rollout(
                        runners=runners,
                        policy=rollout_model,
                        max_workers=getattr(cfg.env, "parallel_workers", None),
                        use_process_pool=getattr(
                            cfg.env, "use_process_pool", False
                        ),  # Default to False to avoid pickling issues
                    )

                    # Log results for each task
                    for env_name, rollout_results in all_rollout_results.items():
                        logging.info(f"Logging rollout results for task {env_name}")
                        wandb_logger.log_rollout(rollout_results, step, env_name)

            # Checkpoint Saving
            if cfg.save_checkpoint and is_saving_step:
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

    # Make sure all processes have completed
    accelerator.wait_for_everyone()

    # End wandb run
    accelerator.end_training()


if __name__ == "__main__":
    init_logging()
    try:
        main()
    finally:
        # Properly clean up distributed environment to prevent resource leak warnings
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
