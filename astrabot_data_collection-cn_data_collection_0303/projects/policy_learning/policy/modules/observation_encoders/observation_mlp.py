'''
Author: XLab-wls
Date: 2025-07-14 09:50:00
LastEditors: XLab-wls
LastEditTime: 2025-08-01 19:30:00
FilePath: /robot_packages/projects/policy_learning/policy/modules/observation_encoders/observation_encoders/observation_mlp.py
Description: ImageFeature encoder and observation_state encoder for task progress flag. 
'''

import torch
from torch import Tensor, nn
from typing import Callable, Optional

class StateEncoderMlp(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        output_dim = output_dim or input_dim
        hidden_dim = hidden_dim or input_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ImageFeatureEncoderMlp(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: Optional[int] = None,
        hidden_dim2: Optional[int] = None,
        output_dim: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        output_dim = output_dim or input_dim
        hidden_dim1 = hidden_dim1 or input_dim
        hidden_dim2 = hidden_dim2 or input_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.norm1 = norm_layer(hidden_dim1)
        self.act1 = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.norm2 = norm_layer(hidden_dim2)
        self.act2 = act_layer()
        self.drop2 = nn.Dropout(drop)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.act2(x)
        x = self.drop2(x)
        x = self.fc3(x)
        return x
    
  
class MultiviewAttention(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.fusion_layer = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 2),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, chest_feat, head_feat):
        concat_feat = torch.cat([chest_feat, head_feat], dim=-1)
        # computer weights
        weights = self.fusion_layer(concat_feat)  # [B, 2]
        w_chest, w_head = 2.0*weights[:, 0], 2.0*weights[:, 1]
        # cross attention
        chest_enhanced = w_chest.unsqueeze(-1) * chest_feat
        head_enhanced = w_head.unsqueeze(-1) * head_feat
        
        return torch.cat([chest_enhanced, head_enhanced], dim=-1)
  
    
class AttentionGate(nn.Module):
    def __init__(self, primary_dim, secondary_dim):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(primary_dim, secondary_dim),
            nn.Sigmoid()
        )
    
    def forward(self, primary, secondary):
        """primary: main feature (image feature)
           secondary: secondary feature (state feature)
        """
        attn_weights = self.attention_net(primary)
        gated_secondary = attn_weights * secondary
        return torch.cat([primary, gated_secondary], dim=-1)