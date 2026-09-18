'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-12 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-09-08 10:32:14
FilePath: /rndcode/projects/policy_learning/training/trainers.py
Description: Distributed training with Accelerate.
'''

import time
import copy
import torch
import draccus
import logging
import accelerate
from tqdm import tqdm
from typing import Any, Dict
from termcolor import colored
from contextlib import nullcontext
from torch.utils.data import DataLoader
from robot_common.utils.utils_fn import (
    format_big_number,
)
from robot_common.utils.train_utils import (
    CheckpointManager,
    load_training_state,
)
from policy_learning.training.train_configs import (
    FSDPConfig,
    TrainPipelineConfig,
)
from robot_common.utils.wandb_utils import WandBLogger
from robot_common.utils.pytorch_util import optimizer_to
from robot_common.dataset.dataset_utils.utils import cycle
from policy_learning.policy.factory import make_training_policy
from policy_learning.dataset.factory import make_training_dataset
from policy_learning.script.eval import eval_on_sampled_trajectory
from robot_common.utils.logging_utils import AverageMeter, MetricsTracker
from policy_learning.training.optim.factory import make_optimizer_and_scheduler
from policy_learning.training.collate.dataset_collate_fn import get_collator_by_name


class AccelerateTrainer:
    """
    A trainer class that wraps the policy training process with Accelerate.
    """

    def __init__(self, cfg: TrainPipelineConfig):
        self.use_amp = cfg.policy.use_amp

        self.accelerator = accelerate.Accelerator(
            gradient_accumulation_steps=cfg.gradient_accumulate_every,
            log_with="wandb" if cfg.wandb.enable and cfg.wandb.project else None,
            device_placement=True,  # Explicitly enable device placement
            # A fix to the stepping logic as accelerate might make this thread-unsafe.
            step_scheduler_with_optimizer=False,
            mixed_precision=cfg.policy.mixed_precision if self.use_amp else "no",
            fsdp_plugin=self.make_fsdp_plugin(cfg.fsdp),
        )

        dataset = make_training_dataset(cfg)
        if cfg.seed is not None:
            accelerate.utils.set_seed(cfg.seed)

        self.device = self.accelerator.device
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True  # Important for performance.

        if self.accelerator.is_main_process:
            # EMA model is only initialized on the main process, if use_ema is True.
            self.policy, self.ema = make_training_policy(
                cfg=cfg.policy,
                device=self.device,
                dataset_stats=dataset.stats,
                robot_setup=cfg.robot_setup,
                use_compile=cfg.torch_compile and not cfg.fsdp.enable,
                use_ema=cfg.ema.use_ema,
                resume=cfg.resume,  # If resuming from checkpoint, load pretrained EMA model.
                ema_config=cfg.ema,
                reset_normalizer=cfg.reset_normalizer,
            )
            self.checkpoint_manager = CheckpointManager(
                total_steps=cfg.steps,
                output_dir=cfg.output_dir,
                max_saved_checkpoints=cfg.max_saved_checkpoints,
                use_ema=cfg.ema.use_ema,
            )
        else:
            self.policy, self.ema = make_training_policy(
                cfg=cfg.policy,
                device=self.device,
                dataset_stats=dataset.stats,
                robot_setup=cfg.robot_setup,
                use_compile=cfg.torch_compile and not cfg.fsdp.enable,
                use_ema=False,
                reset_normalizer=cfg.reset_normalizer,
            )

        self.optimizer, self.lr_scheduler = make_optimizer_and_scheduler(cfg, self.policy)
        self.optimizer = optimizer_to(self.optimizer, self.device)
        
        self.cfg = cfg
        self.step = 0  # Global step
        if cfg.resume:
            self.step, self.optimizer, self.lr_scheduler = load_training_state(
                cfg.checkpoint_path, self.optimizer, self.lr_scheduler
            )
            self.optimizer = optimizer_to(self.optimizer, self.device)
            if self.accelerator.is_main_process:
                logging.info(
                    colored(
                        f"Resuming from checkpoint: {cfg.checkpoint_path} at step {self.step}.",
                        "magenta",
                        attrs=["bold"],
                    )
                )
                logging.info(
                    colored(
                        f"Optimizer: lr @ {self.optimizer.param_groups[0]['lr']}.",
                        "magenta",
                    )
                )
                logging.info(
                    colored(
                        f"LR scheduler: Step @ {self.lr_scheduler.last_epoch}, "
                        f"last_lr @ {self.lr_scheduler.get_last_lr()[0]}.",
                        "magenta",
                    )
                )
        if self.accelerator.is_main_process:
            num_learnable_params = sum(
                p.numel() for p in self.policy.parameters() if p.requires_grad
            )
            num_total_params = sum(p.numel() for p in self.policy.parameters())
            logging.info(f"Total steps {cfg.steps=} ({format_big_number(cfg.steps)})")
            logging.info(f"Training for {cfg.steps-self.step} ({format_big_number(cfg.steps-self.step)}) steps")
            logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
            logging.info(f"{dataset.num_episodes=}")
            logging.info(
                f"{num_learnable_params=} ({format_big_number(num_learnable_params)})"
            )
            logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")
            # Output the VRAM usage of the policy
            if self.device.type == "cuda":
                logging.info(
                    f"VRAM usage of the policy: {torch.cuda.memory_allocated() / 1024**3} GiB."
                )
        if self.accelerator.is_main_process:
            dataset.cache_video()
        self.accelerator.wait_for_everyone()

        # Get world size to calculate the local batch size
        if cfg.dataloader.global_batch_size is not None:
            world_size = self.accelerator.num_processes
            local_batch_size = cfg.dataloader.global_batch_size // world_size
            logging.info(f"Local batch size: {local_batch_size} (global batch size: {cfg.dataloader.global_batch_size} / {world_size})")
        elif cfg.dataloader.batch_size is not None:
            local_batch_size = cfg.dataloader.batch_size
            logging.info(f"Local batch size: {local_batch_size}")
        else:
            raise ValueError("Either global_batch_size or batch_size must be set.")

        self.dataloader = DataLoader(
            dataset,
            num_workers=cfg.dataloader.num_workers,
            batch_size=local_batch_size,
            shuffle=cfg.dataloader.shuffle,
            sampler=None,  # TODO: Add sampler.
            pin_memory=self.device.type != "cpu",
            drop_last=False,
            persistent_workers=cfg.dataloader.persistent_workers,
            collate_fn=get_collator_by_name(cfg.dataloader.collate_fn),
        )
        self.policy, self.optimizer, self.dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.policy, self.optimizer, self.dataloader, self.lr_scheduler
        )
        self.dl_iter = cycle(self.dataloader)
        self.model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor
        
        # Logging for training metrics.
        self.train_tracker = None
        self.wandb_logger = None
        if self.accelerator.is_main_process:
            # wandb_logger = WandBLogger.init_accelerate(accelerator, wandb_kwargs)
            self.wandb_logger = WandBLogger(cfg)
            train_metrics = {
                "loss": AverageMeter("loss", ":.3f"),
                "grad_norm": AverageMeter("grdn", ":.3f"),
                "lr": AverageMeter("lr", ":0.1e"),
                "update_s": AverageMeter("updt_s", ":.3f"),
                "dataloading_s": AverageMeter("data_s", ":.3f"),
            }
            main_process_num_frames = len(self.dataloader) * local_batch_size
            main_process_num_episodes = int(
                dataset.num_episodes * (main_process_num_frames / dataset.num_frames)
            )
            # logging.info(f"Number of epochs per epoch in main process: {main_process_num_episodes}")
            # logging.info(f"Number of frames per epoch in main process: {main_process_num_frames}")
            self.train_tracker = MetricsTracker(
                batch_size=local_batch_size,
                num_frames=main_process_num_frames,
                num_episodes=main_process_num_episodes,
                metrics=train_metrics,
                initial_step=self.step,
            )
        self.resample_freq = cfg.resample_freq
        self.sampled_batch = None
        self.last_log_step = -1
        self.last_save_step = -1
        self.last_eval_step = -1

        # Print the train cfg.
        if self.accelerator.is_main_process:
            logging.info(
                colored(draccus.dump(cfg, indent=4), "blue", attrs=["bold"])
            )
        

    def make_fsdp_plugin(
        self,
        fsdp_cfg: FSDPConfig,
        policy_overrides: Dict[str, Any] = {},  # TODO
    ):
        # TODO: This is not quite working with ema.
        if not fsdp_cfg.enable:
            return None
        # from torch.distributed.fsdp import (
        #     BackwardPrefetch,
        #     ShardingStrategy,
        # )
        from accelerate.utils import FullyShardedDataParallelPlugin
        # from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        # auto_wrap_policy = None
        # if cfg.fsdp.auto_wrap_policy == "size":
        #     auto_wrap_policy = size_based_auto_wrap_policy(
        #         min_num_params=cfg.fsdp.min_params
        #     )

        fsdp_plugin = FullyShardedDataParallelPlugin(
            fsdp_version=fsdp_cfg.fsdp_version,
            reshard_after_forward=fsdp_cfg.sharding_strategy,
            backward_prefetch=fsdp_cfg.backward_prefetch,
            cpu_offload=fsdp_cfg.cpu_offload,
            use_orig_params=fsdp_cfg.use_orig_params,
            sync_module_states=fsdp_cfg.sync_module_states,
            limit_all_gathers=fsdp_cfg.limit_all_gathers,
            auto_wrap_policy=fsdp_cfg.auto_wrap_policy,
        )
        logging.info(colored(f"Using FSDP plugin: {fsdp_plugin}", "blue", attrs=["bold"]))
        return fsdp_plugin

    def step_training(
        self,
        # policy: PreTrainedPolicy,
        # step: int,
        batch: Dict[str, torch.Tensor | Any],
        # optimizer: Optimizer,
        # grad_clip_norm: float,
        # accelerator: accelerate.Accelerator,
        # train_metrics: MetricsTracker | None = None,
        # lr_scheduler: LRScheduler | None = None,
        # use_amp: bool = False,
        # ema: EMAAveragedModel | None = None,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        self.policy.train()

        # No need to move batch to device with Accelerate, it's handled automatically
        with self.accelerator.autocast() if self.use_amp else nullcontext():
            loss, output_dict = self.policy.forward(batch)

        # Accelerate handles backward automatically with the correct scaling
        self.accelerator.backward(loss)

        if self.accelerator.sync_gradients:
            grad_norm = self.accelerator.clip_grad_norm_(
                self.policy.parameters(),
                self.cfg.optimizer.grad_clip_norm,
            )

            self.optimizer.step()
            self.optimizer.zero_grad()

            # Step through pytorch scheduler
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            # Update EMA model (only on main process)
            if self.ema is not None:
                self.ema.step(self.accelerator.unwrap_model(self.policy))

            if self.train_tracker is not None:
                self.train_tracker.loss = loss.detach().item()
                self.train_tracker.global_step = self.step
                self.train_tracker.lr = self.optimizer.param_groups[0]["lr"]
                self.train_tracker.grad_norm = (
                    grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
                )
                self.train_tracker.update_s = time.perf_counter() - start_time
                self.train_tracker.step()

        return output_dict

    def train(self):
        if self.accelerator.is_main_process:
            self.pbar = tqdm(
                range(self.step, self.cfg.steps), 
                desc="Training", 
                total=self.cfg.steps, 
                leave=False
            )
        else:
            self.pbar = range(self.step, self.cfg.steps)
        for _ in self.pbar:
            start_time = time.perf_counter()
            batch = next(self.dl_iter)

            if self.train_tracker is not None:
                self.train_tracker.dataloading_s = time.perf_counter() - start_time
            
            if self.accelerator.is_main_process and (
                self.sampled_batch is None or self.step % self.resample_freq == 0
            ):
                self.sampled_batch = {}
                # Sample a single batch for rollout test.
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        self.sampled_batch[key] = value[[-1]].clone()
                    elif isinstance(value, list):
                        self.sampled_batch[key] = [copy.deepcopy(value[-1])]
            
            batch = self.model_preprocessor(batch)
            with self.accelerator.accumulate(self.policy):
                output_metadata = self.step_training(batch)
            if not self.accelerator.is_main_process:
                self.step += 1
                continue

            is_log_step = (
                self.cfg.log_freq > 0
                and self.train_tracker.steps > 0
                and self.train_tracker.steps % self.cfg.log_freq == 0
                # Avoid duplicated if using gradient accumulation.
                and self.last_log_step != self.train_tracker.steps
            )
            is_saving_step = (
                self.train_tracker.steps > 0
                and (
                    self.train_tracker.steps % self.cfg.save_freq == 0
                    or self.step + 1 == self.cfg.steps
                )
                and self.last_save_step != self.train_tracker.steps
            )
            is_eval_step = (
                self.cfg.eval_freq > 0
                and self.train_tracker.steps % self.cfg.eval_freq == 0
                and self.last_eval_step != self.train_tracker.steps
            )
            self.step += 1

            if is_log_step:
                self.last_log_step = self.train_tracker.steps
                self.log_step(output_metadata)
            if is_saving_step:
                self.last_save_step = self.train_tracker.steps
                self.save_step()
            if is_eval_step:
                self.last_eval_step = self.train_tracker.steps
                self.eval_step()

        self.accelerator.wait_for_everyone()
        self.accelerator.end_training()

    def log_step(self, output_metadata: Dict[str, Any] | None = None):
        if isinstance(self.pbar, tqdm):
            self.pbar.set_postfix(self.train_tracker.to_dict())

        # Log with accelerator
        log_dict = self.train_tracker.to_dict()
        if output_metadata:
            for k, v in output_metadata.items():
                if isinstance(v, torch.Tensor):
                    output_metadata[k] = v.item()
            log_dict.update(output_metadata)
        self.wandb_logger.log_dict(log_dict, self.step)
        self.train_tracker.reset_averages()

    def save_step(self):
        unwrapped_model = self.accelerator.unwrap_model(self.policy)
        self.checkpoint_manager.save_checkpoint(
            step=self.step,
            cfg=self.cfg,
            policy=unwrapped_model,
            optimizer=self.optimizer,
            scheduler=self.lr_scheduler,
            ema_model=self.ema.model if self.ema is not None else None,
        )

    def eval_step(self):
        if self.ema is not None:
            eval_model = self.ema.model
        else:
            eval_model = self.accelerator.unwrap_model(self.policy)

        eval_model.eval()
        eval_batch = self.model_preprocessor(
            copy.deepcopy(
                self.sampled_batch
            )
        )

        with (
            torch.no_grad(),
            self.accelerator.autocast() if self.use_amp else nullcontext(),
        ):
            eval_on_sampled_trajectory(
                step=self.step,
                policy=eval_model,
                sampled_batch=eval_batch,
                device=self.device,
                output_dir=self.cfg.output_dir / "eval",
                wandb_logger=self.wandb_logger,
                plot_trajectory="2d",
            )
