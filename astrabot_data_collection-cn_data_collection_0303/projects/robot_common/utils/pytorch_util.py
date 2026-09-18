"""
Author: Si-Yuan Huang
Date: 2025-01-15 08:27:59
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 10:02:38
FilePath: /code/policy_learning_pipline/robot_learning/utils/pytorch_util.py
Description:

"""

from typing import Dict, Callable, List
import collections
import torch
import torch.nn as nn
from torch.optim.optimizer import Optimizer
from functools import reduce
import operator
from typing import Any


def dict_extend(
    x: Dict[str, torch.Tensor], y: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    Extend a dictionary with another dictionary.
    """
    return {**x, **y}


def dict_getattr_nested(x: Dict[str, torch.Tensor], keys: List[str]) -> Any:
    """
    Get a value from a dictionary using a nested key.
    """
    return reduce(operator.getitem, keys, x)


def dict_apply(
    x: Dict[str, torch.Tensor], func: Callable[[torch.Tensor], torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    Apply a function to all values in a dictionary.
    """
    result = dict()
    for key, value in x.items():
        if isinstance(value, dict):
            result[key] = dict_apply(value, func)
        else:
            result[key] = func(value)
    return result


def pad_remaining_dims(x, target):
    """
    Pad the remaining dimensions of x to match the shape of target.
    """
    assert x.shape == target.shape[: len(x.shape)]
    return x.reshape(x.shape + (1,) * (len(target.shape) - len(x.shape)))


def dict_apply_split(
    x: Dict[str, torch.Tensor],
    split_func: Callable[[torch.Tensor], Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Apply a function to all values in a dictionary and return a dictionary of results.
    """
    results = collections.defaultdict(dict)
    for key, value in x.items():
        result = split_func(value)
        for k, v in result.items():
            results[k][key] = v
    return results


def find_list_differences(list1: list, list2: list) -> tuple[list, list]:
    """Find elements that are unique to each list.

    Args:
        list1: First list
        list2: Second list

    Returns:
        tuple[list, list]: A tuple containing:
            - Elements in list1 that are not in list2
            - Elements in list2 that are not in list1

    Example:
        >>> find_list_differences([1,2,3], [2,3,4])
        ([1], [4])
    """
    set1 = set(list1)
    set2 = set(list2)
    return list(set1 - set2), list(set2 - set1)


def dict_apply_reduce(
    x: List[Dict[str, torch.Tensor]],
    reduce_func: Callable[[List[torch.Tensor]], torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Can be used to concatenate a list of dictionaries.
    """
    result = dict()
    for key in x[0].keys():
        result[key] = reduce_func([x_[key] for x_ in x])
    return result


def replace_submodules(
    root_module: nn.Module,
    predicate: Callable[[nn.Module], bool],
    func: Callable[[nn.Module], nn.Module],
) -> nn.Module:
    """
    predicate: Return true if the module is to be replaced.
    func: Return new module to use.
    """
    if predicate(root_module):
        return func(root_module)

    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    for *parent, k in bn_list:
        parent_module = root_module
        if len(parent) > 0:
            parent_module = root_module.get_submodule(".".join(parent))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    # verify that all BN are replaced
    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    assert len(bn_list) == 0
    return root_module


def optimizer_to(optimizer: Optimizer, device: torch.device) -> Optimizer:
    """
    Move all tensors in the optimizer state to a specific device.
    """
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device)
    return optimizer
