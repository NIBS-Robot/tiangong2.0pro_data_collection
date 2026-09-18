'''
Author: Si-Yuan Huang
Date: 2025-04-07 03:41:25
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-09-05 16:28:28
FilePath: /rndcode/projects/policy_learning/training/collate/dataset_collate_fn.py
Description: 

'''
import abc
from dataclasses import dataclass
from typing import Dict, List, Any
from torch.utils.data import default_collate
from robot_common.constants import PROMPT_PREFIX


@dataclass(frozen=True)
class BaseCollator(abc.ABC):

    @abc.abstractmethod
    def __call__(self, batch):
        raise NotImplementedError("Subclass must implement this method.")


# @BaseCollator.register_subclass("default")
@dataclass(frozen=True)
class DefaultCollator(BaseCollator):
    def __call__(self, batch):
        return default_collate(batch)


# @BaseCollator.register_subclass("prompts_as_list")
@dataclass(frozen=True)
class PromptAsListCollator(BaseCollator):
    def __call__(self, batch: List[Dict[str, Any]]):

        prompts = [d.pop(PROMPT_PREFIX) for d in batch if PROMPT_PREFIX in d]
        processed_batch = default_collate(batch)
        if len(prompts) > 0:
            processed_batch[PROMPT_PREFIX] = prompts
        # for key, value in processed_batch.items():
        #     try:
        #         logging.info(f"Key: {key}, Value: {value.shape}")
        #     except:
        #         logging.info(f"Key: {key}, Value: {value}")
        return processed_batch


# @BaseCollator.register_subclass("skill_id_as_list")
@dataclass(frozen=True)
class SkillIdAsListCollator(BaseCollator):
    def __call__(self, batch: List[Dict[str, Any]]):
        skill_id = [d.pop("skill_id") for d in batch]
        task_id = [d.pop("task_id") for d in batch]
        processed_batch = default_collate(batch)
        processed_batch["skill_id"] = skill_id
        processed_batch["task_id"] = task_id
        return processed_batch


# @BaseCollator.register_subclass("gr00t_default")
# @dataclass(frozen=True)
# class GR00TDefaultCollator(BaseCollator):
#     """
#     The GR00T VLM preprocessor will output input_ids and attention_mask
#     with potentially different lengths, hence need to make them lists instead of tensors.
#     """

#     def __call__(self, batch: List[Dict[str, Any]]):
#         # elem = batch[0]

#         input_ids = [d.pop("input_ids") for d in batch]
#         attention_mask = [d.pop("attention_mask") for d in batch]
#         batch = default_collate(batch)
#         batch["input_ids"] = input_ids
#         batch["attention_mask"] = attention_mask
#         return batch



COLLATOR_CLASS_REGISTRY = {
    "default": DefaultCollator,
    "prompts_as_list": PromptAsListCollator,
    "skill_id_as_list": SkillIdAsListCollator,
}

def get_collator_by_name(name: str | None = None):
    if name is None:
        return None
    if name not in COLLATOR_CLASS_REGISTRY:
        raise ValueError(f"Invalid collator name: {name}, valid names: {list(COLLATOR_CLASS_REGISTRY.keys())}")
    return COLLATOR_CLASS_REGISTRY[name]()
    
