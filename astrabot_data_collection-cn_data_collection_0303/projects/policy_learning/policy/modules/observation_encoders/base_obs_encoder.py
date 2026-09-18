'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-17 15:50:36
LastEditors: Si-Yuan Huang
LastEditTime: 2025-01-24 16:02:46
FilePath: /code/policy_learning_pipline/robot_learning/policy/observation/base_obs_encoder.py
Description:

'''

from policy_learning.policy.common.module_attr_mixin import ModuleAttrMixin


class BaseObsEncoder(ModuleAttrMixin):
    def __init__(self):
        super().__init__()

    @property
    def feature_dim(self):
        # Output deature dimension.
        raise NotImplementedError

    def forward(self, obs):
        raise NotImplementedError
