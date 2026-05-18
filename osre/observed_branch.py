"""Observed Variable Branch: unified-attention enrichment of patch embeddings."""

import torch
import torch.nn as nn
from typing import Optional


class ObservedVariableBranch(nn.Module):

    def __init__(
        self,
        num_variates: int,
        num_patches: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
        share_var_id_embed: Optional[nn.Embedding] = None,
    ):
        super().__init__()
        self.num_variates = num_variates
        self.num_patches = num_patches
        self.d_model = d_model

        self.var_id_embed = share_var_id_embed or nn.Embedding(num_variates, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h_patches_obs: torch.Tensor,
        obs_indices: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N_prime, L, D = h_patches_obs.shape

        if obs_indices.dim() == 1:
            obs_indices = obs_indices.unsqueeze(0).expand(B, -1)

        var_id_emb = self.var_id_embed(obs_indices).unsqueeze(2).expand(-1, -1, L, -1)
        h_with_var = h_patches_obs + var_id_emb

        tokens = h_with_var.reshape(B, N_prime * L, D)

        if padding_mask is not None and padding_mask.any():
            patch_padding = padding_mask.unsqueeze(-1).expand(-1, -1, L).reshape(B, N_prime * L)
        else:
            patch_padding = None

        out = self.norm(self.encoder(tokens, src_key_padding_mask=patch_padding))
        return out.reshape(B, N_prime, L, D)
