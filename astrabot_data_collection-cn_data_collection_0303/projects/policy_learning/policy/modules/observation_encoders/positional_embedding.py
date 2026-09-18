'''
Author: Si-Yuan Huang
Date: 2025-03-31 09:39:29
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-03 04:11:21
FilePath: /policy_learning_pipline/robot_learning/policy/modules/observation_encoders/positional_embedding.py
Description: TODO: aggregate all the positional embedding functions in the code base.

'''


import math
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb
