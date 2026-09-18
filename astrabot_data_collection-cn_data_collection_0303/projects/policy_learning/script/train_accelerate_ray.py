"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-12 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train_accelerate.py
Description: Training script with Accelerate data parallelism support


CUDA_VISIBLE_DEVICES=1,2,6 accelerate launch --num_processes=3 robot_learning/script/train_accelerate.py \
--steps=2000000 \
--dataset.video_backend=decord \
--ema.use_ema=true \
--dataset.root=/scratch/hsy/code/projects/robot_learning/data/unstack_and_place_0422 \
--dataset.load_additional_info=true \
--dataset.load_prompt_keys=true \
--dataloader.collate_fn=prompts_as_list \
--policy.path=outputs/train/2025-04-27/10-14-34_pali_unstack600_ema_grad1/checkpoints/0124999/pretrained_model_ema/ \
--policy.use_relative_action=true \
--robot_setup.type=xarm_mobile_dual \
--wandb.project=pali_dit \
--job_name=pali_unstack600_ema_grad1_acc \
--dataloader.batch_size=4 \
--dataloader.num_workers=16
"""

from policy_learning.config import parser
from robot_common.utils.utils_fn import init_logging
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.dataset.factory import make_training_dataset
from robot_common.utils.mongo_util import JobStatus, RayJobsMongoClient
from robot_common.dataset.dataset_utils.utils import load_ray_data_from_s3, get_s3_filesystem
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig, RunConfig
import signal
import os

def train_func(config):
    # Import all modules inside the function to avoid serialization issues
    import torch
    from tempfile import TemporaryDirectory
    from torch.utils.data import DataLoader
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler
    from tqdm import tqdm
    from termcolor import colored
    import time
    import copy
    from contextlib import nullcontext
    from typing import Any
    from robot_common.utils.pytorch_util import optimizer_to
    import logging
    from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
    from robot_common.utils.wandb_utils import WandBLogger
    from policy_learning.policy.factory import make_training_policy
    from policy_learning.training.optim.factory import make_optimizer_and_scheduler
    from robot_common.utils.utils_fn import format_big_number
    from robot_common.utils.train_utils import CheckpointManager, load_training_state
    from robot_common.dataset.dataset_utils.utils import cycle
    from robot_common.utils.logging_utils import AverageMeter, MetricsTracker
    from policy_learning.script.eval import eval_on_sampled_trajectory
    from policy_learning.policy.modules.ema.ema_model import EMAAveragedModel
    from robot_common.dataset.dataset_utils.utils import get_s3_filesystem
    import accelerate
    from accelerate import Accelerator
    import ray
    import ray.train
    from ray.train.torch import get_device
    
    init_logging()
    cfg = config["cfg"]
    meta_dict = config["meta"]
    episodes = ray.train.get_dataset_shard("train")

    # Log Ray Train Context
    ctx = ray.train.get_context()
    logging.info(f"Ray World Size: {ctx.get_world_size()}")
    logging.info(f"Ray Rank: {ctx.get_world_rank()}")
    logging.info(f"Ray Local Rank: {ctx.get_local_rank()}")
    logging.info(f"Ray Local World Size: {ctx.get_local_world_size()}")

    logging.info(f" ENV: MASTER_ADDR: {os.environ.get('MASTER_ADDR')}")
    logging.info(f" ENV: MASTER_PORT: {os.environ.get('MASTER_PORT')}")
    logging.info(f" ENV: WORLD_SIZE: {os.environ.get('WORLD_SIZE')}")
    logging.info(f" ENV: RANK: {os.environ.get('RANK')}")
    logging.info(f" ENV: LOCAL_RANK: {os.environ.get('LOCAL_RANK')}")


    episode_list = []
    for row in episodes.iter_rows():
        episode_list.append(row["episode_index"])

    logging.info(f"Number of episodes: {len(episode_list)}")
    logging.info(f"Episodes: {episode_list}")

    _, s3_fsspec = get_s3_filesystem(cfg.data_sync.profile_name)

    
    # Update the root to the nfs directory
    dataset = make_training_dataset(cfg, meta_dict=meta_dict, filesystem=s3_fsspec, episodes=episode_list)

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

    # Set up proper device mapping BEFORE initializing Accelerator
    # This prevents the NCCL warning about unknown device mapping and causing a hang.
    if torch.cuda.is_available():
        device = get_device()
        logging.info(f"Ray Train device: {device}")
        logging.info(f"Torch CUDA device: {torch.cuda.current_device()}")
        torch.cuda.set_device(device)


    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulate_every,
        log_with="wandb" if cfg.wandb.enable and cfg.wandb.project else None,
        device_placement=True,  # Explicitly enable device placement
        mixed_precision="bf16"
        if cfg.policy.use_amp
        else "no",  # Explicitly set mixed precision
    )

    if cfg.seed is not None:
        accelerate.utils.set_seed(cfg.seed)

    # With Accelerate, we get the device from accelerator
    device = accelerator.device
    logging.info(f"Training process using device: {device}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Create policy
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

    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer = optimizer_to(optimizer, device)
    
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
    last_eval_step = -1

    wandb_logger = None
    # Use tqdm only on main process
    if accelerator.is_main_process:
        pbar = tqdm(
            range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False
        )
    else:
        pbar = range(step, cfg.steps)


    with TemporaryDirectory() as temp_dir:
        checkpoint_manager = CheckpointManager(
            total_steps=cfg.steps,
            output_dir=f"{temp_dir}",
            max_saved_checkpoints=cfg.max_saved_checkpoints,
            use_ema=cfg.ema.use_ema,
        )

        if accelerator.is_main_process:
            wandb_logger = WandBLogger(cfg, output_dir=f"{temp_dir}")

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

            is_log_step = (
                cfg.log_freq > 0 and (train_tracker.steps + 1) % cfg.log_freq == 0
            ) and last_log_step != train_tracker.steps
            is_saving_step = (
                (train_tracker.steps + 1) % cfg.save_freq == 0
                or (step + 1) == cfg.steps
            ) and last_save_step != train_tracker.steps
            is_eval_step = (
                cfg.eval_freq > 0 and (train_tracker.steps + 1) % cfg.eval_freq == 0
            ) and last_eval_step != train_tracker.steps
            step += 1
            # Log, save, and eval flags
            if accelerator.is_main_process:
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
            
            if cfg.save_checkpoint and is_saving_step:
                if accelerator.is_main_process:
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
                    # Use Ray Train to save local checkpoints to cloud
                    checkpoint = ray.train.Checkpoint.from_directory(f"{temp_dir}")
                    metrics = train_tracker.to_dict()
                else:
                    checkpoint = None
                    metrics = {}
                
                ray.train.report(metrics=metrics, checkpoint=checkpoint)

    # Make sure all processes have completed
    accelerator.wait_for_everyone()

    # Remove this line, Ray train will handle cleanup
    # accelerator.end_training()       
        

@parser.wrap()
def main(cfg: TrainPipelineConfig):    
    try:
        cfg = TrainPipelineConfig(**cfg) if isinstance(cfg, dict) else cfg
        cfg.validate()

        # Connect to MongoDB
        client = RayJobsMongoClient(cfg.mongo)
        client.insert_job(cfg, __file__)
        print(f"✅ Job submission information inserted into MongoDB")

        # Register signal handler for job cancellation
        def signal_handler(signum, frame):
            try:
                client.update_job_status(cfg.ray_job.submission_id, JobStatus.STOPPED)
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                raise e

        signal.signal(signal.SIGTERM, signal_handler)

        num_gpus_per_worker = getattr(cfg.ray_job, "num_gpus_per_worker", 1)
        num_cpus_per_worker = getattr(cfg.ray_job, "num_cpus_per_worker", 1)

        # Create scaling config
        scaling_config = ScalingConfig(
            num_workers=cfg.ray_job.num_workers,
            use_gpu=True,
            resources_per_worker={
                "GPU": num_gpus_per_worker,
                "CPU": num_cpus_per_worker
            },
            accelerator_type=cfg.ray_job.accelerator_type,
        )
        
        # Read metadata from cloud storage
        fs, _ = get_s3_filesystem(cfg.data_sync.profile_name)
        episodes, meta = load_ray_data_from_s3(
            cfg.dataset.root, 
            cfg.data_sync.obj_storage_data, 
            cfg.data_sync.nfs_dir, 
            filesystem=fs
        )
        
        # Add Draccus config to metadata
        config = {
            "cfg": cfg,
            "meta": meta,
        }

        trainer = TorchTrainer(
            train_func,
            train_loop_config=config,
            datasets={
                "train": episodes,
            },
            scaling_config=scaling_config,
            run_config=RunConfig(
                name=cfg.ray_job.submission_id,
                storage_path=f"{cfg.data_sync.obj_storage_data}/ray_outputs/",
                storage_filesystem=fs
            )
        )

        result = trainer.fit()
        print(result)
        client.update_job_status(cfg.ray_job.submission_id, JobStatus.COMPLETED)
        
    except Exception as e:
        client.update_job_status(cfg.ray_job.submission_id, JobStatus.FAILED, str(e))
        print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
