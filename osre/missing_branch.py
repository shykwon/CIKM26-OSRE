"""Missing Variable Branch: identification tokens for missing variables."""

import torch
import torch.nn as nn
from typing import Optional


class MissingVariableBranch(nn.Module):

    def __init__(
        self,
        num_variates: int,
        num_patches: int,
        d_model: int = 128,
        n_heads: int = 8,
        dropout: float = 0.1,
        share_var_id_embed: Optional[nn.Embedding] = None,
        share_patch_pos_embed: Optional[nn.Parameter] = None,
    ):
        super().__init__()
        self.num_variates = num_variates
        self.num_patches = num_patches
        self.d_model = d_model

        self.var_id_embed = share_var_id_embed or nn.Embedding(num_variates, d_model)
        self.patch_pos_embed = share_patch_pos_embed

        self.mask_embed = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        nn.init.normal_(self.mask_embed, std=0.02)

    def forward(
        self,
        h_patches: torch.Tensor,
        tokens_obs_patches: torch.Tensor,
        obs_indices: torch.Tensor,
        miss_indices: torch.Tensor,
        obs_padding_mask: Optional[torch.Tensor] = None,
        miss_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, L, D = h_patches.shape
        device = h_patches.device
        _dtype = h_patches.dtype

        if obs_indices.dim() == 1:
            obs_indices = obs_indices.unsqueeze(0).expand(B, -1)
        if miss_indices.dim() == 1:
            miss_indices = miss_indices.unsqueeze(0).expand(B, -1)

        N_prime_max = obs_indices.shape[1]
        M_max = miss_indices.shape[1]

        _no_obs_pad = obs_padding_mask is None or not obs_padding_mask.any().item()
        _no_miss_pad = miss_padding_mask is None or not miss_padding_mask.any().item()

        if N_prime_max == N and M_max == 0 and _no_obs_pad:
            obs_flat = tokens_obs_patches.reshape(B, N * L, D)
            obs_out = h_patches.reshape(B, N * L, D) + obs_flat
            return obs_out.reshape(B, N, L, D)

        E_restored = torch.zeros(B, N, L, D, device=device, dtype=_dtype)

        if N_prime_max > 0:
            idx_4d = obs_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, D)
            h_obs_patches = torch.gather(h_patches, 1, idx_4d)

            obs_flat = tokens_obs_patches.reshape(B, N_prime_max * L, D)
            obs_out = (h_obs_patches.reshape(B, N_prime_max * L, D) + obs_flat).reshape(B, N_prime_max, L, D)

            if _no_obs_pad:
                idx_scatter = obs_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, D)
                E_restored.scatter_(1, idx_scatter, obs_out.to(_dtype))
            else:
                for b in range(B):
                    valid = ~obs_padding_mask[b]
                    E_restored[b, obs_indices[b][valid]] = obs_out[b][valid].to(_dtype)

        if M_max > 0:
            patch_pos = self.patch_pos_embed[:L].unsqueeze(0).unsqueeze(0)
            v_miss = self.var_id_embed(miss_indices).unsqueeze(2).expand(-1, -1, L, -1)
            miss_out = self.mask_embed.expand(B, M_max, L, -1) + patch_pos + v_miss

            if _no_miss_pad:
                idx_scatter = miss_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, D)
                E_restored.scatter_(1, idx_scatter, miss_out.to(_dtype))
            else:
                for b in range(B):
                    valid = ~miss_padding_mask[b]
                    E_restored[b, miss_indices[b][valid]] = miss_out[b][valid].to(_dtype)

        return E_restored
