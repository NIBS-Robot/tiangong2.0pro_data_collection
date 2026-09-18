'''
Author: Si-Yuan Huang
Date: 2025-01-15 08:27:59
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-10 06:42:59
FilePath: /code/projects/robot_learning/robot_learning/policy/base_policy.py
Description:
TODO: Deprecate this file.
'''

from typing import Dict
import torch
from policy_learning.policy.common.module_attr_mixin import ModuleAttrMixin
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer


class BasePolicy(ModuleAttrMixin):

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict:
            {str: (B, To, *) for each modality}
        return: {"action": (B, Ta, Da)} unnormalized action
        """
        raise NotImplementedError()

    def reset(self):
        # reset state for stateful policies
        pass

    # ========== training ===========
    # no standard training interface except setting normalizer
    def set_normalizer(
        self,
        normalizer: LinearNormalizer
    ):
        # Load normalizer from dataset for data normalization and unnormalization.
        raise NotImplementedError()

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # Compute loss given batch for training.
        raise NotImplementedError()
