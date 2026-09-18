'''
Author: Adapted from lerobot's implementation.
Date: 2025-03-11 11:59:14
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 16:04:36
FilePath: /code/policy_learning_pipline/robot_learning/policy/pi0/model/action_expert.py
Description: 

'''
from torch import nn
from transformers import (
    GemmaForCausalLM,
    AutoConfig
)


class GemmaExpertModel(nn.Module):
    """
    A simple wrapper around GemmaForCausalLM
    that removes the embed_tokens and is used as the 'expert' branch.
    """

    def __init__(self, gemma_expert_config: AutoConfig):
        super().__init__()
        self.model = GemmaForCausalLM(gemma_expert_config)
        # Remove unused embed_tokens
        self.model.model.embed_tokens = None
