'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-20 13:18:29
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-05-02 13:29:34
FilePath: /code/projects/robot_learning/robot_learning/policy/modules/ema/ema_model.py
Description: EMA average model implementations.

'''
# import copy
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from typing import Optional
import copy


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class EMAAveragedModel:
    """
    EMA average model: model = model * decay + new_model * (1 - decay)
    Prefer using this class instead of EMAModel.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.99,
        device: Optional[str | torch.device] = None,
        update_every: int = 1,
        start_after: int = 0,
        dtype: Optional[torch.dtype | str] = None,
    ) -> None:
        assert 0.0 < decay < 1.0, "decay must be in (0, 1)"

        self.decay = decay
        self.update_every = update_every
        self.start_after = start_after

        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)

        # Move / cast once – keeps VRAM low if device="cpu" or dtype=bf16/fp16
        # if device is not None:
        #     self.model.to(device)
        # device = next(self.model.parameters()).device
        # self.device = device
        if dtype is not None:
            if isinstance(dtype, str):
                dtype = DTYPE_MAP[dtype]
            for p in self.model.parameters():
                p.data = p.data.to(dtype)
            for b in self.model.buffers():
                if torch.is_floating_point(b):
                    b.data = b.data.to(dtype)

    # @classmethod
    # def from_pretrained(cls, ckpt: dict[str, torch.Tensor]) -> "EMAAveragedModel":
    #     """Load EMA model from checkpoint."""
    #     ema = cls(model)
    #     ema.model.load_state_dict(ckpt)
    #     return ema

    @torch.no_grad()
    def step(self, model: torch.nn.Module, step: int | None = None) -> None:
        """Update EMA parameters inplace.

        Args:
            model (torch.nn.Module):
                Source model whose weights are tracked.
            step (int, optional):
                Current optimisation step. If provided, obeys `start_after` and
                `update_every` throttling.
        """
        if step is not None:
            if step < self.start_after or step % self.update_every:
                return

        one_minus_decay = 1.0 - self.decay
        # src_state = model.state_dict()
        # model = model.to(device=self.device)

        for module, ema_module in zip(
            model.modules(), self.model.modules()
        ):
            for param, ema_param in zip(
                module.parameters(recurse=False), ema_module.parameters(recurse=False)
            ):
                if not torch.is_floating_point(param):  # ints / bools – just copy
                    ema_param.copy_(param)
                elif isinstance(module, _BatchNorm):
                    # skip batchnorms
                    ema_param.copy_(param.to(dtype=ema_param.dtype).data)
                elif not param.requires_grad:
                    ema_param.copy_(param.to(dtype=ema_param.dtype).data)
                else:
                    ema_param.mul_(self.decay)
                    ema_param.add_(
                        param.data.to(dtype=ema_param.dtype), alpha=one_minus_decay
                    )

    def to(self, *args, **kwargs):
        """Move EMA weights to given device / dtype."""
        self.model.to(*args, **kwargs)
        return self

    def state_dict(self):
        """Return state‑dict of the shadow model (for checkpointing)."""
        return self.model.state_dict()

    # def load_state_dict(self, ckpt: dict[str, torch.Tensor]):
    #     self.ema.load_state_dict(ckpt["ema"])
    #     self.decay = ckpt["decay"]
    #     self._ema_state = dict(self.ema.state_dict())

    @classmethod
    def from_pretrained(cls):
        # TODO: For resuming training from a checkpoint.
        return

    def copy_to(self, model: torch.nn.Module):
        """Overwrite *model* parameters with the EMA weights (for eval)."""
        model.load_state_dict(self.model.state_dict())

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class EMAModel:
    """
    Exponential Moving Average of models weights

    @crowsonkb's notes on EMA Warmup:
            If gamma=1 and power=1, implements a simple average. gamma=1, power=2/3 are good values for models you plan
            to train for a million or more steps (reaches decay factor 0.999 at 31.6K steps, 0.9999 at 1M steps),
            gamma=1, power=3/4 for models you plan to train for less (reaches decay factor 0.999 at 10K steps, 0.9999
            at 215.4k steps).
    """

    def __init__(
        self,
        model,
        update_after_step=0,
        inv_gamma=1.0,
        power=2 / 3,
        min_value=0.0,
        max_value=0.9999,
    ):
        """

        Args:
            inv_gamma (float): Inverse multiplicative factor of EMA warmup. Default: 1.
            power (float): Exponential factor of EMA warmup. Default: 2/3.
            min_value (float): The minimum EMA decay rate. Default: 0.
        """

        self.averaged_model = model
        self.averaged_model.eval()
        self.averaged_model.requires_grad_(False)

        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value
        self.max_value = max_value

        self.decay = 0.0
        self.optimization_step = 0

    def get_decay(self, optimization_step):
        """
        Compute the decay factor for the exponential moving average.
        """
        step = max(0, optimization_step - self.update_after_step - 1)
        value = 1 - (1 + step / self.inv_gamma) ** -self.power

        if step <= 0:
            return 0.0

        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def step(self, new_model):
        self.decay = self.get_decay(self.optimization_step)

        # old_all_dataptrs = set()
        # for param in new_model.parameters():
        #     data_ptr = param.data_ptr()
        #     if data_ptr != 0:
        #         old_all_dataptrs.add(data_ptr)

        # all_dataptrs = set()
        for module, ema_module in zip(
            new_model.modules(), self.averaged_model.modules()
        ):
            for param, ema_param in zip(
                module.parameters(recurse=False), ema_module.parameters(recurse=False)
            ):
                # iterative over immediate parameters only.
                if isinstance(param, dict):
                    raise RuntimeError("Dict parameter not supported")

                # data_ptr = param.data_ptr()
                # if data_ptr != 0:
                #     all_dataptrs.add(data_ptr)

                if isinstance(module, _BatchNorm):
                    # skip batchnorms
                    ema_param.copy_(param.to(dtype=ema_param.dtype).data)
                elif not param.requires_grad:
                    ema_param.copy_(param.to(dtype=ema_param.dtype).data)
                else:
                    ema_param.mul_(self.decay)
                    ema_param.add_(
                        param.data.to(dtype=ema_param.dtype), alpha=1 - self.decay
                    )

        # verify that iterating over module and then parameters is identical to parameters recursively.
        # assert old_all_dataptrs == all_dataptrs
        self.optimization_step += 1
