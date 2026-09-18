'''
Author: Lerobot
Date: 2025-02-14 04:30:50
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-25 12:21:08
FilePath: /rndcode/projects/policy_learning/training/optim/factory.py
Description: 
ChangeLog: 

'''

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.training.train_configs import TrainPipelineConfig


def make_optimizer_and_scheduler(
    cfg: TrainPipelineConfig, policy: PreTrainedPolicy
) -> tuple[Optimizer, LRScheduler | None]:
    """Generates the optimizer and scheduler based on configs.

    Args:
        cfg (TrainPipelineConfig): The training config that contains optimizer and scheduler configs
        policy (PreTrainedPolicy): The policy config from which parameters and presets must be taken from.

    Returns:
        tuple[Optimizer, LRScheduler | None]: The couple (Optimizer, Scheduler). Scheduler can be `None`.
    """
    params = (
        policy.get_optim_params()
        if cfg.use_policy_training_preset
        else policy.parameters()
    )
    optimizer = cfg.optimizer.build(params)
    lr_scheduler = (
        cfg.scheduler.build(
            optimizer=optimizer,
            # TODO: check if this is correct for multi-GPU training
            num_training_steps=cfg.steps // cfg.gradient_accumulate_every,
        )
        if cfg.scheduler is not None
        else None
    )
    return optimizer, lr_scheduler
