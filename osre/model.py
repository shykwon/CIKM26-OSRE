"""OSRE: observed + missing branches feeding a forecasting backbone."""

import sys
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn

from .patch_tokenizer import PatchTokenizer
from .temporal import create_temporal_path
from .observed_branch import ObservedVariableBranch
from .missing_branch import MissingVariableBranch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baseline.forecasters.net import gtnet
from baseline.forecasters.ASTGCN import make_ASTGCN
from baseline.forecasters.MSTGCN import make_MSTGCN
from baseline.forecasters.TGCN import TGCN as TGCNNet
import numpy as np


class OSREModel(nn.Module):

    def __init__(
        self,
        num_variates: int,
        seq_len: int = 12,
        pred_len: int = 12,
        d_model: int = 128,
        n_heads: int = 8,
        n_encoder_layers: int = 2,
        patch_len: int = 4,
        stride: int = 2,
        dropout: float = 0.1,
        temporal_config: Optional[Dict[str, Any]] = None,
        head_type: str = 'mtgnn',           # mtgnn | astgcn | mstgcn | tgcn
        adj: Optional['np.ndarray'] = None,  # required for non-mtgnn heads
        # MTGNN hyperparameters
        gcn_depth: int = 2,
        subgraph_size: int = 20,
        node_dim: int = 40,
        conv_channels: int = 32,
        residual_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        n_layers_head: int = 3,
        propalpha: float = 0.05,
        tanhalpha: float = 3.0,
        dilation_exponential: int = 1,
        head_dropout: float = 0.3,
        # ASTGCN/MSTGCN hyperparameters
        nb_block: int = 2,
        K: int = 3,
        nb_chev_filter: int = 64,
        nb_time_filter: int = 64,
        time_strides: int = 1,
        # TGCN hyperparameters
        tgcn_hidden: int = 128,
    ):
        super().__init__()
        self.num_variates = num_variates
        self.seq_len = seq_len
        self.d_model = d_model

        self.patch_tokenizer = PatchTokenizer(
            patch_len=patch_len, stride=stride,
            d_model=d_model, dropout=dropout,
        )
        num_patches = self.patch_tokenizer.get_num_patches(seq_len)
        self.num_patches = num_patches
        # Eager-init position embedding so the Missing Variable Branch can share it
        self.patch_tokenizer._init_position_embedding(num_patches, torch.device('cpu'))

        temporal_config = temporal_config or {}
        temporal_type = temporal_config.get("type", "conv1d")
        self.temporal_path = create_temporal_path(
            temporal_type=temporal_type,
            d_model=d_model,
            n_layers=temporal_config.get("n_layers", 1),
            d_state=temporal_config.get("d_state", 16),
            d_conv=temporal_config.get("d_conv", 4),
            expand=temporal_config.get("expand", 2),
            n_heads=temporal_config.get("n_heads", 4),
            kernels=tuple(temporal_config.get("kernels", [1, 3, 5])),
            dropout=dropout,
        )

        # Variable identifiers V ∈ R^(N×D), shared across the two branches
        self.var_id_embed = nn.Embedding(num_variates, d_model)
        nn.init.normal_(self.var_id_embed.weight, std=0.02)

        self.observed_branch = ObservedVariableBranch(
            num_variates=num_variates, num_patches=num_patches,
            d_model=d_model, n_heads=n_heads, n_layers=n_encoder_layers,
            dropout=dropout,
            share_var_id_embed=self.var_id_embed,
        )

        self.missing_branch = MissingVariableBranch(
            num_variates=num_variates, num_patches=num_patches,
            d_model=d_model, n_heads=n_heads, dropout=dropout,
            share_var_id_embed=self.var_id_embed,
            share_patch_pos_embed=self.patch_tokenizer.position_embedding,
        )

        head_in_dim = d_model
        head_seq_length = num_patches

        self.head_type = head_type
        if head_type == 'mtgnn':
            self.head = gtnet(
                gcn_true=True, buildA_true=True, gcn_depth=gcn_depth,
                num_nodes=num_variates,
                device=torch.device('cpu'),
                predefined_A=None, static_feat=None, dropout=head_dropout,
                subgraph_size=min(subgraph_size, num_variates),
                node_dim=node_dim,
                dilation_exponential=dilation_exponential,
                conv_channels=conv_channels,
                residual_channels=residual_channels,
                skip_channels=skip_channels,
                end_channels=end_channels,
                seq_length=head_seq_length,
                in_dim=head_in_dim,
                out_dim=pred_len,
                layers=n_layers_head,
                propalpha=propalpha,
                tanhalpha=tanhalpha,
                layer_norm_affline=True,
            )
        elif head_type in ('astgcn', 'mstgcn'):
            assert adj is not None, f"{head_type} requires --adj_from to extract adj"
            adj_np = np.asarray(adj, dtype=np.float32)
            factory = make_ASTGCN if head_type == 'astgcn' else make_MSTGCN
            kwargs = dict(
                DEVICE=torch.device('cpu'),
                nb_block=nb_block, in_channels=head_in_dim, K=K,
                nb_chev_filter=nb_chev_filter, nb_time_filter=nb_time_filter,
                time_strides=time_strides, adj_mx=adj_np,
                num_for_predict=pred_len, len_input=head_seq_length,
            )
            if head_type == 'astgcn':
                kwargs['num_of_vertices'] = num_variates
            self.head = factory(**kwargs)
        elif head_type == 'tgcn':
            assert adj is not None, "tgcn requires --adj_from to extract adj"
            adj_np = np.asarray(adj, dtype=np.float32)
            # TGCN expects single-channel input → project D→1
            self._tgcn_proj = nn.Linear(d_model, 1)
            self.head = TGCNNet(pre_len=pred_len, adj=adj_np, hidden_dim=tgcn_hidden)
        else:
            raise ValueError(f"unknown head_type {head_type!r}")

    def _ensure_device(self, device):
        # gtnet/ASTGCN/MSTGCN hold non-buffer tensors that .to(...) doesn't migrate.
        if self.head_type == 'mtgnn':
            if self.head.idx.device != device:
                self.head.idx = torch.arange(self.num_variates, device=device)
            if self.head.gc.device != device:
                self.head.gc.device = device
        elif self.head_type in ('astgcn', 'mstgcn'):
            for block in self.head.BlockList:
                cc = getattr(block, 'cheb_conv_SAt', None) or getattr(block, 'cheb_conv', None)
                if cc is not None and cc.cheb_polynomials[0].device != device:
                    cc.cheb_polynomials = [p.to(device) for p in cc.cheb_polynomials]
                    cc.DEVICE = device

    def _build_padded_indices(self, obs_mask: torch.Tensor):
        B, N = obs_mask.shape
        device = obs_mask.device
        n_obs = obs_mask.sum(dim=1)
        N_prime_max = int(n_obs.max().item())
        M_max = int((N - n_obs).max().item())
        uniform = (n_obs.min().item() == N_prime_max)

        if uniform and N_prime_max == N:
            obs_idx = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
            obs_pad = torch.zeros(B, N, dtype=torch.bool, device=device)
            miss_idx = torch.empty(B, 0, dtype=torch.long, device=device)
            miss_pad = torch.empty(B, 0, dtype=torch.bool, device=device)
            return obs_idx, obs_pad, miss_idx, miss_pad, N_prime_max, M_max

        obs_idx = torch.zeros(B, N_prime_max, dtype=torch.long, device=device)
        obs_pad = torch.ones(B, N_prime_max, dtype=torch.bool, device=device)
        if M_max > 0:
            miss_idx = torch.zeros(B, M_max, dtype=torch.long, device=device)
            miss_pad = torch.ones(B, M_max, dtype=torch.bool, device=device)
        else:
            miss_idx = torch.empty(B, 0, dtype=torch.long, device=device)
            miss_pad = torch.empty(B, 0, dtype=torch.bool, device=device)

        for b in range(B):
            oi = obs_mask[b].nonzero(as_tuple=True)[0]
            mi = (~obs_mask[b]).nonzero(as_tuple=True)[0]
            obs_idx[b, :len(oi)] = oi
            obs_pad[b, :len(oi)] = False
            if len(mi) > 0 and M_max > 0:
                miss_idx[b, :len(mi)] = mi
                miss_pad[b, :len(mi)] = False
        return obs_idx, obs_pad, miss_idx, miss_pad, N_prime_max, M_max

    def forward(self, x: torch.Tensor, idx=None, args=None) -> torch.Tensor:
        B, in_dim, N, T = x.shape
        device = x.device
        L = self.num_patches
        D = self.d_model

        x_full = x[:, 0, :, :]

        obs_mask = None
        if args is not None and hasattr(args, 'obs_mask'):
            obs_mask = args.obs_mask
        if obs_mask is None:
            obs_mask = torch.ones(B, N, dtype=torch.bool, device=device)

        if not obs_mask.all():
            x_full = x_full.clone()
            x_full[~obs_mask.unsqueeze(-1).expand_as(x_full)] = 0.0

        h_patched = self.temporal_path(self.patch_tokenizer(x_full))

        obs_idx, obs_pad, miss_idx, miss_pad, N_prime_max, M_max = \
            self._build_padded_indices(obs_mask)

        if N_prime_max == N and not obs_pad.any():
            h_obs_patches = h_patched
        else:
            idx_4d = obs_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, D)
            h_obs_patches = torch.gather(h_patched, 1, idx_4d)

        h_prime_obs = self.observed_branch(
            h_obs_patches, obs_idx, padding_mask=obs_pad,
        )

        H_tilde = self.missing_branch(
            h_patches=h_patched,
            tokens_obs_patches=h_prime_obs,
            obs_indices=obs_idx,
            miss_indices=miss_idx,
            obs_padding_mask=obs_pad,
            miss_padding_mask=miss_pad,
        )

        if self.head_type == 'tgcn':
            proj = self._tgcn_proj(H_tilde).squeeze(-1)
            head_input = proj.unsqueeze(1)
        else:
            head_input = H_tilde.permute(0, 3, 1, 2)

        self._ensure_device(head_input.device)
        return self.head(head_input, args=args, idx=idx)
