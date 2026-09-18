'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 13:57:53
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-16 23:38:48
FilePath: /code/projects/robot_learning/robot_learning/policy/modules/action_head/diffusion/scheduler/configs.py
Description: A collection of scheduler configs for diffusion models.
'''

from dataclasses import dataclass, asdict
import draccus
from abc import ABC, abstractmethod
from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
    FlowMatchingBetaDistScheduler,
)


@dataclass
class SchedulerConfig(draccus.ChoiceRegistry, ABC):
    """
    Configuration for the scheduler.
    """
    @abstractmethod
    def build(self) -> FlowMatchingBetaDistScheduler:
        raise NotImplementedError("Subclasses must implement this method.")


@SchedulerConfig.register_subclass("flow_matching_beta")
@dataclass
class FlowMatchingBetaDistSchedulerConfig(SchedulerConfig):
    """
    Configuration for the flow matching scheduler.
    """
    num_inference_steps: int = 10
    alpha: float = 1.5
    beta: float = 1.0
    s: float = 0.999
    input_perturb: float = 0.0
    sampling_path: str = "euler"
    clip_sample: bool = False
    clip_sample_range: float | None = None
    path_reversed: bool = False  # This is only for pi0, which uses a annoying reversed direction.

    def build(self):
        scheduler_cls = get_scheduler_class(self)
        return scheduler_cls(**self.__dict__)


@SchedulerConfig.register_subclass("fm_beta")
@dataclass
class FmBetaSchedulerConfig(SchedulerConfig):
    """
    TODO: Deprecate this.
    This has been replaced by FlowMatchingBetaDistSchedulerConfig for too many redundant methods.

    Configuration for the flow matching scheduler.
    """
    num_train_timesteps: int = 10  # TODO: This is not used, just for compatibility
    alpha: float = 1.5
    beta: float = 1.0
    s: float = 0.999
    clip_sample: bool = False
    clip_sample_range: float = 1.0
    flow_sig_min: float = 0.0
    num_inference_steps: int = 10
    prediction_type: str = "velocity"
    path_reversed: bool = False

    def build(self):
        kwargs = asdict(self)
        scheduler_cls = get_scheduler_class(self)
        num_inference_steps = kwargs.pop("num_inference_steps")
        scheduler = scheduler_cls(**kwargs)
        scheduler.set_timesteps(num_inference_steps)
        return scheduler


# @SchedulerConfig.register_subclass("ddpm")
# @dataclass
# class DDPMSchedulerConfig(SchedulerConfig):
#     """
#     Configuration for the DDPM scheduler.
#     TODO: This is not used now.
#     """

#     num_train_timesteps: int = 100
#     num_inference_steps: int = 100


# @SchedulerConfig.register_subclass("ddim")
# @dataclass
# class DDIMSchedulerConfig(SchedulerConfig):
#     """
#     Configuration for the DDIM scheduler.
#     TODO: This is not used now.
#     """

#     num_train_timesteps: int = 100
#     num_inference_steps: int = 16


def get_scheduler_class(cfg: SchedulerConfig) -> type:
    if isinstance(cfg, FlowMatchingBetaDistSchedulerConfig):
        from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
            FlowMatchingBetaDistScheduler,
        )
        return FlowMatchingBetaDistScheduler
    # elif isinstance(cfg, DDPMSchedulerConfig):
    #     from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    #     return DDPMScheduler
    # elif isinstance(cfg, DDIMSchedulerConfig):
    #     from diffusers.schedulers.scheduling_ddim import DDIMScheduler

    #     return DDIMScheduler
    elif isinstance(cfg, FmBetaSchedulerConfig):
        # TODO: Deprecate this.
        from policy_learning.policy.modules.action_head.diffusion.scheduler.scheduling_flow_matching import (
            FlowMatchingBetaScheduler,
        )
        return FlowMatchingBetaScheduler
    else:
        raise ValueError(f"Unsupported scheduler config: {cfg}")


# def make_noise_scheduler(cfg: SchedulerConfig):
#     # _target_ = cfg.pop("_target_")
#     # Convert all attributes to kwargs
#     kwargs = asdict(cfg)
#     num_inference_steps = kwargs.pop("num_inference_steps")
#     target_class = get_scheduler_class(cfg)
#     scheduler = target_class(**kwargs)
#     scheduler.set_timesteps(num_inference_steps)
#     return scheduler
