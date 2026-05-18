"""OSRE training script."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baseline.util import load_dataset, masked_mae
from osre.model import OSREModel


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Stop when val metric does not improve for `patience` epochs."""
    def __init__(self, patience: int = 15):
        self.patience = patience
        self.best = float("inf")
        self.best_epoch = 0
        self.bad = 0

    def step(self, value: float, epoch: int) -> bool:
        if value < self.best:
            self.best = value
            self.best_epoch = epoch
            self.bad = 0
            return False
        self.bad += 1
        return self.bad >= self.patience


def sample_obs_mask(B: int, N: int, mask_ratio: float, device) -> torch.Tensor:
    """Sensor dropout: per-sample random observation mask.

    `mask_ratio` is the sensor dropout rate (fraction of variates dropped).
    Returns [B, N] bool, True = observed (kept), False = dropped (zero-filled).
    """
    if mask_ratio <= 0.0:
        return torch.ones(B, N, dtype=torch.bool, device=device)
    n_miss = max(1, min(int(N * mask_ratio), N - 1))
    rand = torch.rand(B, N, device=device)
    miss_positions = rand.sort(dim=1).indices[:, :n_miss]
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    mask.scatter_(1, miss_positions, False)
    return mask


def mask_ratio_at(epoch: int, warmup_epochs: int, ramp_epochs: int,
                  max_mask_ratio: float) -> float:
    """Sensor dropout curriculum: warmup (rate=0) → linear ramp → constant max."""
    if epoch <= warmup_epochs:
        return 0.0
    if epoch <= warmup_epochs + ramp_epochs:
        frac = (epoch - warmup_epochs) / max(ramp_epochs, 1)
        return max_mask_ratio * frac
    return max_mask_ratio


def _extract_adj_from_mtgnn(mtgnn_dir, num_nodes, args, device):
    """Load best_model.pt of a trained MTGNN ckpt and return its learned adj.

    Detects ckpt type by state_dict key prefix:
      * Backbone-only ckpt (`train_backbone_only.py` output): keys like
        `gc.emb1.weight` → load directly into a bare gtnet.
      * OSREModel ckpt (`train.py` default): keys like `head.gc.emb1.weight`
        → load into a OSREModel, take `tmp.head.gc.fullA(idx)`.
    """
    import json
    import numpy as np
    ckpt_path = Path(mtgnn_dir) / 'best_model.pt'
    args_json = Path(mtgnn_dir) / 'args.json'
    assert ckpt_path.exists(), f"missing {ckpt_path}"
    assert args_json.exists(), f"missing {args_json}"
    saved = json.loads(args_json.read_text())
    state = torch.load(ckpt_path, map_location='cpu')
    sd = state['state_dict']

    is_backbone_only = (
        any(k.startswith('gc.') for k in sd)
        and not any(k.startswith('head.') for k in sd)
    )

    if is_backbone_only:
        from baseline.forecasters.net import gtnet
        tmp = gtnet(
            gcn_true=True, buildA_true=True,
            gcn_depth=saved.get('gcn_depth', 2),
            num_nodes=num_nodes,
            device=torch.device('cpu'),
            predefined_A=None, static_feat=None,
            dropout=saved.get('dropout', 0.3),
            subgraph_size=min(saved.get('subgraph_size', 20), num_nodes),
            node_dim=saved.get('node_dim', 40),
            dilation_exponential=saved.get('dilation_exponential', 1),
            conv_channels=saved.get('conv_channels', 32),
            residual_channels=saved.get('residual_channels', 32),
            skip_channels=saved.get('skip_channels', 64),
            end_channels=saved.get('end_channels', 128),
            seq_length=12, in_dim=1, out_dim=12,
            layers=saved.get('layers', 3),
            propalpha=saved.get('propalpha', 0.05),
            tanhalpha=saved.get('tanhalpha', 3.0),
            layer_norm_affline=True,
        )
        missing, unexpected = tmp.load_state_dict(sd, strict=False)
        assert not unexpected, f'unexpected keys when loading backbone-only ckpt: {unexpected[:5]}'
        tmp.eval()
        with torch.no_grad():
            adj = tmp.gc.fullA(torch.arange(num_nodes))
        return adj.detach().cpu().numpy().astype('float32')

    # OSREModel ckpt
    tmp = OSREModel(
        num_variates=num_nodes,
        seq_len=12,
        pred_len=12,
        d_model=saved.get('d_model', 128),
        n_heads=saved.get('n_heads', 8),
        n_encoder_layers=saved.get('n_encoder_layers', 2),
        patch_len=saved.get('patch_len', 4),
        stride=saved.get('stride', 2),
        dropout=saved.get('dropout', 0.1),
        temporal_config={"type": "conv1d", "n_layers": 1, "kernels": [1, 3, 5]},
        head_type='mtgnn',
        adj=None,
        gcn_depth=saved.get('gcn_depth', 2),
        subgraph_size=saved.get('subgraph_size', 20),
        node_dim=saved.get('node_dim', 40),
        conv_channels=saved.get('conv_channels', 32),
        residual_channels=saved.get('residual_channels', 32),
        skip_channels=saved.get('skip_channels', 64),
        end_channels=saved.get('end_channels', 128),
        n_layers_head=saved.get('head_layers', 3),
        propalpha=saved.get('propalpha', 0.05),
        tanhalpha=saved.get('tanhalpha', 3.0),
        head_dropout=saved.get('head_dropout', 0.3),
    )
    tmp.load_state_dict(sd, strict=False)
    tmp.eval()
    with torch.no_grad():
        adj = tmp.head.gc.fullA(torch.arange(num_nodes))
    return adj.detach().cpu().numpy().astype('float32')


def _forward_predict(model, x_norm: torch.Tensor, obs_mask: torch.Tensor,
                     scaler, args) -> torch.Tensor:
    B, T_in, N, _ = x_norm.shape
    miss_3d = (~obs_mask).unsqueeze(1).expand(-1, T_in, -1)
    x_masked = x_norm.clone()
    x_masked[..., 0] = torch.where(miss_3d,
                                    torch.zeros_like(x_masked[..., 0]),
                                    x_masked[..., 0])
    x_in = x_masked.permute(0, 3, 2, 1)
    out = model(x_in, args=args)
    out = out.transpose(1, 3)
    predict = scaler.inverse_transform(out)
    return predict[:, 0, :, :]


def train_one_epoch(model, data, optimizer, scaler, mask_ratio,
                    device, args, clip_norm: float = 5.0) -> float:
    model.train()
    loader = data['train_loader']
    loader.shuffle()
    total, n_batches = 0.0, 0
    for x_t, y_t in loader.get_iterator():
        x = x_t.to(device, non_blocking=True)
        y = y_t[..., 0].to(device, non_blocking=True).transpose(1, 2)
        B, _, N, _ = x.shape

        obs_mask = sample_obs_mask(B, N, mask_ratio, device)
        predict = _forward_predict(model, x, obs_mask, scaler, args)

        if args.miss_loss_weight > 0 and mask_ratio > 0:
            err = (predict - y).abs()
            nv = (y != 0.0).float()
            obs_3d = obs_mask.unsqueeze(-1).expand_as(predict).float()
            obs_f = obs_3d * nv
            miss_f = (1.0 - obs_3d) * nv
            L_obs = (err * obs_f).sum() / obs_f.sum().clamp(min=1.0)
            L_miss = (err * miss_f).sum() / miss_f.sum().clamp(min=1.0)
            loss = L_obs + args.miss_loss_weight * L_miss
        else:
            loss, _ = masked_mae(predict, y, 0.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()

        total += loss.item()
        n_batches += 1
    return total / max(n_batches, 1)


def _split_metrics(pred: torch.Tensor, real: torch.Tensor,
                   obs_mask: torch.Tensor, null_val: float = 0.0) -> dict:
    """Per-horizon abs/sq error sums and counts on obs/miss/all subsets.

    Caller accumulates across batches and calls _per_horizon_metrics or
    _finalize_metrics. ``null_val`` is the sentinel for missing labels and is
    excluded from every subset.
    """
    nonnull = (real != null_val).float()
    err_abs = (pred - real).abs()
    err_sq  = (pred - real).pow(2)

    obs_3d  = obs_mask.unsqueeze(-1).expand_as(real).float()
    miss_3d = (1.0 - obs_3d)

    out = {}
    for name, w in (('obs', obs_3d * nonnull),
                    ('miss', miss_3d * nonnull),
                    ('all', nonnull)):
        out[f'{name}_abs_h']   = (err_abs * w).sum(dim=(0, 1))
        out[f'{name}_sq_h']    = (err_sq  * w).sum(dim=(0, 1))
        out[f'{name}_count_h'] = w.sum(dim=(0, 1))
    return out


def _per_horizon_metrics(accum: dict) -> dict:
    """Per-horizon MAE/RMSE for obs/miss/all subsets. Returns length-T lists."""
    out = {}
    for name in ('obs', 'miss', 'all'):
        cnt_h = accum[f'{name}_count_h'].clamp(min=1.0)
        out[f'{name}_mae']  = (accum[f'{name}_abs_h'] / cnt_h).cpu().tolist()
        out[f'{name}_rmse'] = (accum[f'{name}_sq_h'] / cnt_h).sqrt().cpu().tolist()
    return out


def _finalize_metrics(accum: dict) -> dict:
    """Per-horizon MAE/RMSE then mean over horizons. Returns Python floats."""
    out = {}
    for name in ('obs', 'miss', 'all'):
        cnt_h = accum[f'{name}_count_h'].clamp(min=1.0)
        mae_per_h  = accum[f'{name}_abs_h'] / cnt_h
        rmse_per_h = (accum[f'{name}_sq_h'] / cnt_h).sqrt()
        out[f'{name}_mae']  = mae_per_h.mean().item()
        out[f'{name}_rmse'] = rmse_per_h.mean().item()
    return out


def evaluate(model, data, scaler, mask_ratio, device, args,
             split: str = 'val', deterministic_seed: int = None) -> dict:
    """Eval with random per-batch mask (fixed seed). Returns scalar MAE/RMSE."""
    model.eval()
    loader = data[f'{split}_loader']
    n_orig = data[f'x_{split}'].shape[0]   # drop loader's last-sample padding
    processed = 0
    accum: dict = {}
    if deterministic_seed is not None:
        rng_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        torch.manual_seed(deterministic_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(deterministic_seed)
    with torch.no_grad():
        for x_t, y_t in loader.get_iterator():
            if processed >= n_orig:
                break
            if processed + x_t.shape[0] > n_orig:
                keep = n_orig - processed
                x_t = x_t[:keep]
                y_t = y_t[:keep]
            processed += x_t.shape[0]
            x = x_t.to(device, non_blocking=True)
            y = y_t[..., 0].to(device, non_blocking=True).transpose(1, 2)
            B, _, N, _ = x.shape
            obs_mask = sample_obs_mask(B, N, mask_ratio, device)
            predict = _forward_predict(model, x, obs_mask, scaler, args)
            m = _split_metrics(predict, y, obs_mask, null_val=0.0)
            for k, v in m.items():
                if k not in accum:
                    accum[k] = v.detach().clone()
                else:
                    accum[k] += v.detach()
    if deterministic_seed is not None:
        torch.random.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)
    return _finalize_metrics(accum)


# Args

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, required=True,
                   help='dir containing train.npz / val.npz / test.npz')
    p.add_argument('--dataset', type=str, default='solar')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--clip_norm', type=float, default=5.0)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--miss_loss_weight', type=float, default=0.0)
    p.add_argument('--max_mask_ratio', type=float, default=0.85)
    p.add_argument('--warmup_epochs', type=int, default=10)
    p.add_argument('--ramp_epochs', type=int, default=5)
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--n_encoder_layers', type=int, default=2)
    p.add_argument('--patch_len', type=int, default=4)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--head_type', type=str, default='mtgnn',
                   choices=['mtgnn', 'astgcn', 'mstgcn', 'tgcn'])
    p.add_argument('--adj_from', type=str, default=None,
                   help='trained MTGNN ckpt dir for non-mtgnn heads')
    p.add_argument('--nb_block', type=int, default=2)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--nb_chev_filter', type=int, default=64)
    p.add_argument('--nb_time_filter', type=int, default=64)
    p.add_argument('--time_strides', type=int, default=1)
    p.add_argument('--tgcn_hidden', type=int, default=128)
    p.add_argument('--gcn_depth', type=int, default=2)
    p.add_argument('--subgraph_size', type=int, default=20)
    p.add_argument('--node_dim', type=int, default=40)
    p.add_argument('--conv_channels', type=int, default=32)
    p.add_argument('--residual_channels', type=int, default=32)
    p.add_argument('--skip_channels', type=int, default=64)
    p.add_argument('--end_channels', type=int, default=128)
    p.add_argument('--head_layers', type=int, default=3)
    p.add_argument('--propalpha', type=float, default=0.05)
    p.add_argument('--tanhalpha', type=float, default=3.0)
    p.add_argument('--head_dropout', type=float, default=0.3)
    p.add_argument('--log_dir', type=str, default='logs')
    p.add_argument('--adj_identity_train_test', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    data = load_dataset(args, args.data_dir, args.batch_size,
                        valid_batch_size=args.batch_size,
                        test_batch_size=args.batch_size)
    in_dim = data['x_train'].shape[-1]
    num_nodes = data['total_num_nodes']
    seq_len = data['x_train'].shape[1]
    pred_len = data['y_train'].shape[1]
    print(f'  in_dim={in_dim}  N={num_nodes}  seq_len={seq_len}  pred_len={pred_len}')

    adj_for_head = None
    if args.head_type != 'mtgnn':
        assert args.adj_from is not None, '--adj_from is required for non-mtgnn heads'
        adj_for_head = _extract_adj_from_mtgnn(
            Path(args.adj_from), num_nodes, args=args, device=device,
        )
        print(f"  extracted adj from {args.adj_from}: shape={adj_for_head.shape}, "
              f"density={(adj_for_head>0).mean():.3f}")

    model = OSREModel(
        num_variates=num_nodes,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        patch_len=args.patch_len,
        stride=args.stride,
        dropout=args.dropout,
        temporal_config={"type": "conv1d", "n_layers": 1, "kernels": [1, 3, 5]},
        head_type=args.head_type,
        adj=adj_for_head,
        gcn_depth=args.gcn_depth,
        subgraph_size=args.subgraph_size,
        node_dim=args.node_dim,
        conv_channels=args.conv_channels,
        residual_channels=args.residual_channels,
        skip_channels=args.skip_channels,
        end_channels=args.end_channels,
        n_layers_head=args.head_layers,
        propalpha=args.propalpha,
        tanhalpha=args.tanhalpha,
        head_dropout=args.head_dropout,
        nb_block=args.nb_block, K=args.K,
        nb_chev_filter=args.nb_chev_filter,
        nb_time_filter=args.nb_time_filter,
        time_strides=args.time_strides,
        tgcn_hidden=args.tgcn_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  model params: {n_params:,} ({n_params/1e6:.2f}M)')

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=args.lr, weight_decay=args.weight_decay)
    early = EarlyStopping(patience=args.patience)

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    head_tag = args.head_type
    log_dir = Path(args.log_dir) / f'osre_{args.dataset}_{head_tag}_s{args.seed}_{timestamp}'
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / 'args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f'Log dir: {log_dir}')

    best_val_obs = float('inf')
    train_log = []
    for epoch in range(1, args.epochs + 1):
        mr = mask_ratio_at(epoch, args.warmup_epochs, args.ramp_epochs,
                           args.max_mask_ratio)
        t0 = time.time()
        train_loss = train_one_epoch(model, data, optimizer, data['scaler'],
                                     mr, device, args, args.clip_norm)
        val_miss = evaluate(model, data, data['scaler'], args.max_mask_ratio,
                            device, args, split='val', deterministic_seed=7777)
        dt = time.time() - t0
        print(f'  epoch {epoch:3d} | mr={mr:.2f} | train={train_loss:.4f} | '
              f'miss_obs={val_miss["obs_mae"]:.4f} | '
              f'miss_miss={val_miss["miss_mae"]:.4f} | '
              f'miss_all={val_miss["all_mae"]:.4f} | {dt:.0f}s')

        train_log.append({
            'epoch': epoch, 'mask_ratio': mr, 'train_loss': train_loss,
            'val_miss': val_miss,
        })

        if val_miss['obs_mae'] < best_val_obs:
            best_val_obs = val_miss['obs_mae']
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                         'val_miss_obs_mae': best_val_obs},
                       log_dir / 'best_model.pt')
            print(f'    ** Best val_miss Obs-MAE = {best_val_obs:.4f}')

        if early.step(val_miss['obs_mae'], epoch):
            print(f'  Early stopping at epoch {epoch} '
                  f'(best epoch {early.best_epoch})')
            break

    print(f'\nFinal test evaluation @ mask_ratio={args.max_mask_ratio:.2f}')
    ckpt = torch.load(log_dir / 'best_model.pt', map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    test_metrics = evaluate(model, data, data['scaler'], args.max_mask_ratio,
                            device, args, split='test', deterministic_seed=9999)
    print('  test (mr={:.2f}):'.format(args.max_mask_ratio))
    print(f'    Obs : MAE={test_metrics["obs_mae"]:.4f}  RMSE={test_metrics["obs_rmse"]:.4f}')
    print(f'    Miss: MAE={test_metrics["miss_mae"]:.4f}  RMSE={test_metrics["miss_rmse"]:.4f}')
    print(f'    All : MAE={test_metrics["all_mae"]:.4f}  RMSE={test_metrics["all_rmse"]:.4f}')

    with open(log_dir / 'train_log.json', 'w') as f:
        json.dump({'log': train_log, 'test': test_metrics,
                   'best_epoch': early.best_epoch}, f, indent=2)
    print(f'\nSaved to {log_dir}')


if __name__ == '__main__':
    main()
