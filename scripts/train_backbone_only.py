"""Backbone-only baseline training with sensor dropout."""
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
from baseline.forecasters.net import gtnet
from baseline.forecasters.ASTGCN import make_ASTGCN
from baseline.forecasters.MSTGCN import make_MSTGCN
from baseline.forecasters.TGCN import TGCN

from scripts.train import (
    set_seed, EarlyStopping, sample_obs_mask, mask_ratio_at,
    _split_metrics, _finalize_metrics, _extract_adj_from_mtgnn,
)


def build_backbone(head_type, num_nodes, seq_len, pred_len, args, adj_np, device):
    """Instantiate a single backbone forecaster ([B, 1, N, T_in] → [B, T_out, N, 1])."""
    if head_type == 'mtgnn':
        model = gtnet(
            gcn_true=True, buildA_true=True, gcn_depth=args.gcn_depth,
            num_nodes=num_nodes, device=device,
            predefined_A=None, static_feat=None, dropout=args.dropout,
            subgraph_size=min(args.subgraph_size, num_nodes),
            node_dim=args.node_dim,
            dilation_exponential=args.dilation_exponential,
            conv_channels=args.conv_channels,
            residual_channels=args.residual_channels,
            skip_channels=args.skip_channels,
            end_channels=args.end_channels,
            seq_length=seq_len, in_dim=1, out_dim=pred_len,
            layers=args.layers, propalpha=args.propalpha,
            tanhalpha=args.tanhalpha, layer_norm_affline=True,
        )
        return model

    assert adj_np is not None, f'{head_type} requires --adj_from'
    if head_type == 'astgcn':
        return make_ASTGCN(
            DEVICE=device, nb_block=args.nb_block, in_channels=1, K=args.K,
            nb_chev_filter=args.nb_chev_filter, nb_time_filter=args.nb_time_filter,
            time_strides=args.time_strides, adj_mx=np.asarray(adj_np, dtype=np.float32),
            num_for_predict=pred_len, len_input=seq_len, num_of_vertices=num_nodes,
        )
    if head_type == 'mstgcn':
        return make_MSTGCN(
            DEVICE=device, nb_block=args.nb_block, in_channels=1, K=args.K,
            nb_chev_filter=args.nb_chev_filter, nb_time_filter=args.nb_time_filter,
            time_strides=args.time_strides, adj_mx=np.asarray(adj_np, dtype=np.float32),
            num_for_predict=pred_len, len_input=seq_len,
        )
    if head_type == 'tgcn':
        return TGCN(pred_len, np.asarray(adj_np, dtype=np.float32), args.tgcn_hidden)
    raise ValueError(f'unknown head_type: {head_type}')


def _forward_predict(model, x_norm: torch.Tensor, obs_mask: torch.Tensor,
                     scaler, args, num_nodes: int, idx) -> torch.Tensor:
    B, T_in, N, _ = x_norm.shape
    miss_3d = (~obs_mask).unsqueeze(1).expand(-1, T_in, -1)
    x_masked = x_norm.clone()
    x_masked[..., 0] = torch.where(miss_3d,
                                    torch.zeros_like(x_masked[..., 0]),
                                    x_masked[..., 0])
    x_in = x_masked.permute(0, 3, 2, 1)
    out = model(x_in, idx=idx, args=args)
    out = out.transpose(1, 3)
    predict = scaler.inverse_transform(out)
    return predict[:, 0, :, :]


def train_one_epoch(model, data, optimizer, scaler, mask_ratio,
                    device, args, idx, clip_norm: float = 5.0) -> float:
    model.train()
    loader = data['train_loader']
    loader.shuffle()
    total, n_batches = 0.0, 0
    for x_t, y_t in loader.get_iterator():
        x = x_t.to(device, non_blocking=True)
        y = y_t[..., 0].to(device, non_blocking=True).transpose(1, 2)
        B, _, N, _ = x.shape

        obs_mask = sample_obs_mask(B, N, mask_ratio, device)
        predict = _forward_predict(model, x, obs_mask, scaler, args,
                                   num_nodes=N, idx=idx)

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


def evaluate(model, data, scaler, mask_ratio, device, args, idx,
             split: str = 'val', deterministic_seed: int = None) -> dict:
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
            predict = _forward_predict(model, x, obs_mask, scaler, args,
                                       num_nodes=N, idx=idx)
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, required=True)
    p.add_argument('--dataset', type=str, default='solar')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--clip_norm', type=float, default=5.0)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--mask_mode', type=str, default='warmup',
                   choices=['fixed', 'warmup'])
    p.add_argument('--max_mask_ratio', type=float, default=0.85)
    p.add_argument('--warmup_epochs', type=int, default=10)
    p.add_argument('--ramp_epochs', type=int, default=5)
    p.add_argument('--miss_loss_weight', type=float, default=0.0)
    p.add_argument('--head_type', type=str, default='mtgnn',
                   choices=['mtgnn', 'astgcn', 'mstgcn', 'tgcn'])
    p.add_argument('--adj_from', type=str, default=None,
                   help='trained MTGNN run dir for non-mtgnn heads')
    p.add_argument('--gcn_depth', type=int, default=2)
    p.add_argument('--subgraph_size', type=int, default=20)
    p.add_argument('--node_dim', type=int, default=40)
    p.add_argument('--conv_channels', type=int, default=32)
    p.add_argument('--residual_channels', type=int, default=32)
    p.add_argument('--skip_channels', type=int, default=64)
    p.add_argument('--end_channels', type=int, default=128)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--propalpha', type=float, default=0.05)
    p.add_argument('--tanhalpha', type=float, default=3.0)
    p.add_argument('--dilation_exponential', type=int, default=1)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--nb_block', type=int, default=2)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--nb_chev_filter', type=int, default=64)
    p.add_argument('--nb_time_filter', type=int, default=64)
    p.add_argument('--time_strides', type=int, default=1)
    p.add_argument('--tgcn_hidden', type=int, default=128)
    p.add_argument('--log_dir', type=str, default='logs')
    p.add_argument('--adj_identity_train_test', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    mode_tag = args.mask_mode
    mr_tag = f'mr{int(round(args.max_mask_ratio * 100)):02d}'
    run_key = (f'backbone_{args.dataset}_{args.head_type}_'
               f'{mode_tag}_{mr_tag}_s{args.seed}')
    log_root = Path(args.log_dir)
    log_root.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args, args.data_dir, args.batch_size,
                        valid_batch_size=args.batch_size,
                        test_batch_size=args.batch_size)
    in_dim = data['x_train'].shape[-1]
    num_nodes = data['total_num_nodes']
    seq_len = data['x_train'].shape[1]
    pred_len = data['y_train'].shape[1]
    print(f'  in_dim={in_dim}  N={num_nodes}  seq_len={seq_len}  pred_len={pred_len}')

    adj_np = None
    if args.head_type != 'mtgnn':
        assert args.adj_from is not None, '--adj_from required for non-mtgnn heads'
        adj_np = _extract_adj_from_mtgnn(Path(args.adj_from), num_nodes, args, device)
        print(f'  extracted adj from {args.adj_from}: shape={adj_np.shape}, '
              f'min={float(adj_np.min()):.4f}, max={float(adj_np.max()):.4f}')

    model = build_backbone(args.head_type, num_nodes, seq_len, pred_len,
                           args, adj_np, device).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  model: {args.head_type}  params: {n_params:,} ({n_params/1e6:.2f}M)')

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=args.lr, weight_decay=args.weight_decay)
    early = EarlyStopping(patience=args.patience)

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_dir = log_root / f'{run_key}_{timestamp}'
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / 'args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f'Log dir: {log_dir}')
    print(f'Sensor dropout schedule: {mode_tag}, max_rate={args.max_mask_ratio}, '
          f'warmup={args.warmup_epochs}, ramp={args.ramp_epochs}')

    idx = torch.arange(num_nodes, device=device)

    best_val_obs = float('inf')
    train_log = []
    for epoch in range(1, args.epochs + 1):
        if args.mask_mode == 'fixed':
            mr = args.max_mask_ratio
        else:
            mr = mask_ratio_at(epoch, args.warmup_epochs, args.ramp_epochs,
                               args.max_mask_ratio)

        t0 = time.time()
        train_loss = train_one_epoch(model, data, optimizer, data['scaler'],
                                     mr, device, args, idx, args.clip_norm)
        val_miss = evaluate(model, data, data['scaler'], args.max_mask_ratio,
                            device, args, idx, split='val',
                            deterministic_seed=7777)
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
                            device, args, idx, split='test',
                            deterministic_seed=9999)
    print(f'  test (mr={args.max_mask_ratio:.2f}):')
    print(f'    Obs : MAE={test_metrics["obs_mae"]:.4f}  '
          f'RMSE={test_metrics["obs_rmse"]:.4f}')
    print(f'    Miss: MAE={test_metrics["miss_mae"]:.4f}  '
          f'RMSE={test_metrics["miss_rmse"]:.4f}')
    print(f'    All : MAE={test_metrics["all_mae"]:.4f}  '
          f'RMSE={test_metrics["all_rmse"]:.4f}')

    with open(log_dir / 'train_log.json', 'w') as f:
        json.dump({'log': train_log, 'test': test_metrics,
                   'best_epoch': early.best_epoch}, f, indent=2)
    print(f'\nSaved to {log_dir}')


if __name__ == '__main__':
    main()
