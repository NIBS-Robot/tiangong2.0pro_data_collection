"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-07 13:50:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 01:02:04
FilePath: /code/policy_learning_pipline/robot_learning/script/train.py
Description: Training script with EMA support
"""

import os
import torch
from tqdm import tqdm
from contextlib import nullcontext
import logging
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.dataset.factory import make_training_dataset
from robot_common.utils.random_utils import set_seed
from policy_learning.policy.factory import make_policy
from robot_learning.config import parser
from robot_common.utils.utils_fn import (
    get_safe_torch_device,
    init_logging,
)
from robot_common.dataset.dataset_utils.utils import cycle
from robot_learning.script.eval import eval_on_sampled_trajectory


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    # Make the dataset:
    cfg.validate()
    # cfg.dataset.video_backend = "opencv"

    # make output dir
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Make the dataset:
    logging.info("Creating dataset")
    dataset = make_training_dataset(cfg)

    if cfg.seed is not None:
        set_seed(cfg.seed)

    device = get_safe_torch_device(cfg.policy.device, log=True)

    policy = make_policy(
        cfg=cfg.policy,
        device=device,
        ds_meta=dataset.meta,
        task_cfg=cfg.robot_setup,
        # env_cfg=None,
        use_compile=cfg.torch_compile,
    )
    policy.config.num_inference_steps = 50
    logging.info(f"Policy: {policy.config.num_inference_steps=}")

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        sampler=None,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )

    dl_iter = cycle(dataloader)

    # num_total_params = sum(p.numel() for p in policy.parameters())

    # logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    # logging.info(f"Training for {cfg.steps // cfg.gradient_accumulate_every} steps")
    # logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    # logging.info(f"{dataset.num_episodes=}")
    # logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor

    step = 0
    dataset.cache_video()
    pbar = tqdm(range(step, cfg.steps), desc="Training", total=cfg.steps, leave=False)
    for _ in pbar:
        batch = next(dl_iter)
        policy.eval()
        eval_batch = model_preprocessor(batch)
        with (
            torch.no_grad(),
            (
                torch.autocast(device_type=device.type)
                if cfg.policy.use_amp
                else nullcontext()
            ),
        ):
            eval_on_sampled_trajectory(
                step=step,
                policy=policy,
                sampled_batch=eval_batch,
                device=device,
                output_dir=cfg.output_dir / "eval",
                wandb_logger=None,
            )
        step += 1


if __name__ == "__main__":
    init_logging()
    main()
