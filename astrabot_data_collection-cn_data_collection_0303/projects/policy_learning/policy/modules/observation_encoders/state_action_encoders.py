'''
Author: Si-Yuan Huang
Date: 2025-04-02 05:48:13
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:32:17
FilePath: /code_new/projects/policy_learning/policy/modules/observation_encoders/state_action_encoders.py
Description: Encoders for single embodiment actions and states.

'''
import torch
import torch.nn.functional as F
from torch import nn
from typing import Tuple
from policy_learning.policy.modules.observation_encoders.base_obs_encoder import BaseObsEncoder


def swish(x):
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Produces a sinusoidal encoding of shape (B, T, w)
    given timesteps of shape (B, T).


    TODO: This might not be a good idea - involve time step binning.
    Pi0's way of sinusoidal encoding is configurable and supports arbitrary continuous time steps.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        timesteps = timesteps.float()
        device = timesteps.device
        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()
        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)
        return enc


class SingleEmbodimentLinear(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class SingleEmbodimentMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = SingleEmbodimentLinear(input_dim, hidden_dim)
        self.layer2 = SingleEmbodimentLinear(hidden_dim, output_dim)

    def forward(self, x):
        # TODO(gr00t): Add alternative activation function
        hidden = F.relu(self.layer1(x))
        return self.layer2(hidden)


class ActionEncoder(nn.Module):
    """
    Encoder that fuses the action and the time step embeddings into a single embedding.
    """
    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        self.W1 = SingleEmbodimentLinear(action_dim, hidden_size)
        self.W2 = SingleEmbodimentLinear(2 * hidden_size, hidden_size)
        self.W3 = SingleEmbodimentLinear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(
        self,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = actions.shape
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )
        a_emb = self.W1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x))
        x = self.W3(x)
        return x


class StateMlpEncoder(BaseObsEncoder):
    def __init__(
        self,
        input_shape: int,
        lowdim_embed_dims: Tuple[int, ...],
        activation: str = "relu",
        out_activation: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.input_shape = input_shape
        # in_dim = obs_key_shapes[key][0]  # input dimension from shape meta
        in_dim = input_shape
        layers = []

        if activation == "silu":
            activation_fn = nn.SiLU
        elif activation == "relu":
            activation_fn = nn.ReLU
        else:
            raise ValueError(f"Activation function {activation} not supported")

        if lowdim_embed_dims is not None:
            layers.extend([nn.Linear(in_dim, lowdim_embed_dims[0])])
            for i in range(len(lowdim_embed_dims) - 1):
                layers.extend(
                    [
                        activation_fn(),
                        nn.Linear(
                            lowdim_embed_dims[i],
                            lowdim_embed_dims[i + 1],
                        ),
                    ]
                )
            self.out_dim = lowdim_embed_dims[-1]
        else:
            layers = [nn.Identity()]
            self.out_dim = in_dim
        self.mlp = nn.Sequential(*layers)
        if out_activation:
            self.out_layer = activation_fn()
        else:
            self.out_layer = nn.Identity()

    def forward(self, x):
        return self.out_layer(self.mlp(x))

    @property
    def feature_dim(self):
        return self.out_dim
