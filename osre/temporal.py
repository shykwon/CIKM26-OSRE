"""Per-variate temporal path: (B, N, L, D) -> (B, N, L, D)."""

import torch
import torch.nn as nn
from typing import Tuple


class MultiKernelConv1DBlock(nn.Module):
    def __init__(self, d_model: int, kernels: Tuple[int, ...] = (1, 3, 5),
                 dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, k, padding=k // 2)
            for k in kernels
        ])
        self.proj = nn.Linear(d_model * len(kernels), d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x_t = x.transpose(1, 2)
        outs = [conv(x_t).transpose(1, 2) for conv in self.convs]
        x = self.proj(torch.cat(outs, dim=-1))
        x = self.dropout(self.act(x))
        return residual + x


class Conv1DTemporalPath(nn.Module):
    def __init__(self, d_model: int = 128, n_layers: int = 1,
                 kernels: Tuple[int, ...] = (1, 3, 5),
                 dropout: float = 0.1, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([
            MultiKernelConv1DBlock(d_model, kernels, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, D = x.shape
        x = x.view(B * N, L, D)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x).view(B, N, L, D)


TEMPORAL_REGISTRY = {
    "conv1d": Conv1DTemporalPath,
}


def create_temporal_path(temporal_type: str = "conv1d", **kwargs) -> nn.Module:
    if temporal_type not in TEMPORAL_REGISTRY:
        raise ValueError(
            f"Unknown temporal type '{temporal_type}'. "
            f"Choose from: {list(TEMPORAL_REGISTRY.keys())}"
        )
    return TEMPORAL_REGISTRY[temporal_type](**kwargs)
