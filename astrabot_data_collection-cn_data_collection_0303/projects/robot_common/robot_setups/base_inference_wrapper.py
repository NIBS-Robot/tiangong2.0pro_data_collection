"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-30 20:49:56
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-14 13:36:21
FilePath: /code/policy_learning_pipline/robot_learning/robot/base_inference_wrapper.py
Description:  TODO: Deprecate this.
"""

import torch
from typing import Dict
import numpy as np


class BaseInferenceWrapper:
    # def __init__(self, ckpt_path: str, device: str):
    #     #TODO: implement this.
    #     raise NotImplementedError()

    def load_model(self, ckpt_path: str):
        # TODO: implement this.
        raise NotImplementedError()

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> np.ndarray:
        # TODO: implement this.
        raise NotImplementedError()

    def _preprocess_obs(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # TODO: implement this.
        raise NotImplementedError()


# TODO: Future refactor:
class BaseInferenceWrapperRefactor:
    def __init__(self, data_config: Dict):
        # TODO: Load data processor and model processor from data_config.
        # Obs_dict: raw sensor data
        # -> sensor_preprocessor -> (dataset saving)
        # -> model_preprocessor
        # -> model
        # -> action_pred
        # -> _action_postprocessor -> Robot action
        self._sensor_preprocessor = ...
        self._model_preprocessor = ...
        self._action_postprocessor = ...
        raise NotImplementedError()

    def load_model(self, ckpt_path: str):
        # TODO: implement this.
        raise NotImplementedError()

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> np.ndarray:
        # TODO: implement this.
        raise NotImplementedError()

    def _preprocess_obs(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # TODO: implement this.
        raise NotImplementedError()
