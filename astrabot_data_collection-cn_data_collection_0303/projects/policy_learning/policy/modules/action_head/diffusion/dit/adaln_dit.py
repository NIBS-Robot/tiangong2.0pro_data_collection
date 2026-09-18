"""
Author: Junhao Tu
Date: 2025-01-22
LastEditors: Junhao Tu junhao.tu@astrabot.com
LastEditTime: 2025-01-22 10:00:00
FilePath: /rndcode/projects/policy_learning/policy/modules/action_head/diffusion/dit/adaln_dit.py
Description: AdaLN DiT using diffusers library but with LBM optimizations
"""

import torch
import torch.nn as nn
from diffusers.models.embeddings import Timesteps, TimestepEmbedding
from diffusers.models.attention import FeedForward, Attention


class TimestepEmbedder(nn.Module):
    """
    Timestep embedding using diffusers components but following LBM paper requirements:
    - Sinusoidal positional embedding followed by a two-layer MLP
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Use diffusers Timesteps for sinusoidal positional embedding
        self.time_proj = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1
        )

        # Using diffusers TimestepEmbedding for two-layer MLP
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256,
            time_embed_dim=embedding_dim,
            act_fn="silu",
            out_dim=embedding_dim,
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for timestep embedding strictly following LBM paper

        Args:
            timesteps: Timestep values of shape (B,)

        Returns:
            Timestep embeddings of shape (B, embedding_dim)
        """
        # Step 1: Generate sinusoidal positional embeddings (using diffusers)
        timesteps_proj = self.time_proj(timesteps)  # (B, 256)

        # Step 2: Apply two-layer MLP (strictly following LBM paper)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (B, hidden_dim)

        return timesteps_emb


class AdaLNModulation(nn.Module):
    """
    Adaptive Layer Normalization modulation for conditioning

    This implementation follows the DiT paper's AdaLN-Zero approach:
    - Uses conditioning input to compute adaptive scale and shift parameters
    - Supports optional gating (alpha) parameter for enhanced control
    - Standard DiT uses: LayerNorm(x) * (1 + scale) + shift

    Args:
        conditioning_dim: Dimension of conditioning input
        hidden_size: Hidden dimension size
        use_alpha: Whether to include gating parameter (optional, not in original DiT)
    """

    def __init__(self, conditioning_dim: int, hidden_size: int, use_alpha: bool = True):
        super().__init__()
        self.beta = nn.Linear(conditioning_dim, hidden_size)  # shift parameter
        self.eta = nn.Linear(conditioning_dim, hidden_size)  # scale parameter
        self.alpha = (
            nn.Linear(conditioning_dim, hidden_size) if use_alpha else None
        )  # gate parameter (optional)
        self.silu = nn.SiLU()
        self.init_weights()

    def init_weights(self):
        """
        Initialize weights following AdaLN-Zero:
        - Scale parameters init to 1 (identity)
        - Shift parameters init to 0 (no shift)
        This ensures each block starts as identity function
        """
        # Initialize the shifts as zero
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

        # Initialize the scales as identity (bias=1, weight=0)
        nn.init.zeros_(self.eta.weight)
        nn.init.ones_(self.eta.bias)

        # Initialize gates as identity if present
        if self.alpha is not None:
            nn.init.zeros_(self.alpha.weight)
            nn.init.ones_(self.alpha.bias)

    def forward(
        self, conditioning: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            conditioning: Conditioning input of shape (B, conditioning_dim)
        Returns:
            beta (shift), eta (scale), alpha (gate): All of shape (B, hidden_size)
        """
        conditioning = self.silu(conditioning)
        beta = self.beta(conditioning)  # shift
        eta = self.eta(conditioning)  # scale
        alpha = self.alpha(conditioning) if self.alpha is not None else None  # gate
        return beta, eta, alpha


class AdaLNDiTBlock(nn.Module):
    """Single DiT block with adaLN conditioning"""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        conditioning_dim: int,
        dropout: float = 0.1,
        final_dropout: bool = False,
        activation_fn: str = "gelu-approximate",
        ffn_bias: bool = True,
        attention_bias: bool = True,
        upcast_attention: bool = False,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads

        # Self-attention
        self.attn1 = Attention(
            query_dim=hidden_size,
            heads=num_attention_heads,
            dim_head=hidden_size // num_attention_heads,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=None,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # Feed-forward network
        self.ffn = FeedForward(
            dim=hidden_size,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            bias=ffn_bias,
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)

        # AdaLN modulation
        self.adaln1 = AdaLNModulation(conditioning_dim, hidden_size)
        self.adaln2 = AdaLNModulation(conditioning_dim, hidden_size)

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, seq_len, hidden_size)
            conditioning: Conditioning tensor of shape (B, conditioning_dim)
        Returns:
            Output tensor of shape (B, seq_len, hidden_size)
        """
        # First sub-layer: self-attention with adaLN
        beta1, eta1, alpha1 = self.adaln1(conditioning)
        x_norm1 = self.norm1(x)
        x_norm1 = x_norm1 * (1 + eta1.unsqueeze(1)) + beta1.unsqueeze(
            1
        )  # Scale and shift

        attn_output = self.attn1(x_norm1)  # Fix: was self.self_attn, now self.attn1
        if alpha1 is not None:
            attn_output = attn_output * alpha1.unsqueeze(1)  # Scale
        x = x + attn_output

        # Second sub-layer: FFN with adaLN
        beta2, eta2, alpha2 = self.adaln2(conditioning)
        x_norm2 = self.norm2(x)
        x_norm2 = x_norm2 * (1 + eta2.unsqueeze(1)) + beta2.unsqueeze(
            1
        )  # Scale and shift

        ffn_output = self.ffn(x_norm2)
        if alpha2 is not None:
            ffn_output = ffn_output * alpha2.unsqueeze(1)  # Scale
        x = x + ffn_output

        return x


class AdaLNDiT(nn.Module):
    """Diffusion Transformer with adaLN conditioning"""

    def __init__(
        self,
        conditioning_dim: int,  # Must be provided, calculated from config
        num_layers: int = 16,
        hidden_size: int = 768,
        num_attention_heads: int = 16,
        dropout: float = 0.1,
        final_dropout: bool = True,
        max_timestep_buckets: int = 1000,
        activation_fn: str = "gelu-approximate",
        ffn_bias: bool = True,
        attention_bias: bool = True,
        upcast_attention: bool = False,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.conditioning_dim = conditioning_dim

        # Timestep embedding
        self.timestep_embedder = TimestepEmbedder(embedding_dim=hidden_size)

        # Combined conditioning dimension includes timestep embedding
        self.combined_conditioning_dim = conditioning_dim + hidden_size

        # DiT blocks
        self.blocks = nn.ModuleList(
            [
                AdaLNDiTBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    conditioning_dim=self.combined_conditioning_dim,
                    dropout=dropout,
                    final_dropout=final_dropout,
                    activation_fn=activation_fn,
                    ffn_bias=ffn_bias,
                    attention_bias=attention_bias,
                    upcast_attention=upcast_attention,
                    attention_out_bias=attention_out_bias,
                )
                for _ in range(num_layers)
            ]
        )

        # Final layer norm
        self.norm_out = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        # Final adaLN layer norm
        self.final_adaln = AdaLNModulation(
            self.combined_conditioning_dim, hidden_size, use_alpha=False
        )
        # Final projection
        self.proj_out = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        obs_conditioning: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through DiT with adaLN conditioning

        Args:
            hidden_states: Input hidden states of shape (B, seq_len, hidden_size)
            timestep: Diffusion timesteps of shape (B,)
            obs_conditioning: Observation conditioning of shape (B, conditioning_dim)

        Returns:
            Output hidden states of shape (B, seq_len, hidden_size)
        """
        # B = hidden_states.shape[0]

        # Embed timestep
        timestep_emb = self.timestep_embedder(timestep)  # (B, hidden_size)

        # Combine timestep and observation conditioning
        combined_conditioning = torch.cat(
            [obs_conditioning, timestep_emb], dim=-1
        )  # (B, conditioning_dim + hidden_size)

        # Apply DiT blocks
        x = hidden_states
        for block in self.blocks:
            x = block(x, combined_conditioning)

        # Output processing (as the final layer of DiT)
        x = self.norm_out(x)
        beta_final, eta_final, _ = self.final_adaln(combined_conditioning)
        x = x * (1 + eta_final.unsqueeze(1)) + beta_final.unsqueeze(1)
        x = self.proj_out(x)

        return x
