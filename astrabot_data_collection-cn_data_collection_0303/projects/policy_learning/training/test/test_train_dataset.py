'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-28 16:30:10
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-28 16:30:20
FilePath: /code/policy_learning_pipline/robot_learning/training/test/test_train_dataset.py
Description: 

'''
from policy_learning.dataset.factory import make_training_dataset
from policy_learning.training.train_configs import TrainPipelineConfig


def test_train_dataset():
    cfg = TrainPipelineConfig()
    cfg.dataset = make_training_dataset(cfg)