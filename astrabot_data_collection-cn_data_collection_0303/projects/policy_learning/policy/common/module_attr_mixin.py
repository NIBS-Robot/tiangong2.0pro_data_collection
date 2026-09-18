"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-11 11:05:13
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 16:49:21
FilePath: /code/policy_learning_pipline/robot_learning/policy/common/module_attr_mixin.py
Description:

"""

import torch.nn as nn


class ModuleAttrMixin(nn.Module):
    def __init__(self):
        super().__init__()
        # self._dummy_variable = nn.Parameter()

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
