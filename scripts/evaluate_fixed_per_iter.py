"""Fixed-per-iter 100-mask evaluation."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baseline.util import load_dataset
from osre.model import OSREModel
from scripts.train import (
    sample_obs_mask, _forward_predict, _split_metrics,
    _per_horizon_metrics, _extract_adj_from_mtgnn,
)
from scripts.train_backbone_only import (
    build_backbone, _forward_predict as _forward_predict_backbone,
)


def build_model_from_args(saved_args, num_nodes, seq_len, pred_len, args, device):
    """Re-build OSREModel from saved args.json. If non-mtgnn head, also extract adj."""
    head_type = saved_args.get('head_type', 'mtgnn')
    adj_for_head = None
    if head_type != 'mtgnn':
        adj_from = saved_args.get('adj_from')
        assert adj_from, f"saved args missing adj_from for {head_type}"
        adj_for_head = _extract_adj_from_mtgnn(
            Path(adj_from), num_nodes, args=args, device=device,
        )
    model = OSREModel(
        num_variates=num_nodes,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=saved_args.get('d_model', 128),
        n_heads=saved_args.get('n_heads', 8),
        n_encoder_layers=saved_args.get('n_encoder_layers', 2),
        patch_len=saved_args.get('patch_len', 4),
        stride=saved_args.get('stride', 2),
        dropout=saved_args.get('dropout', 0.1),
        temporal_config={"type": "conv1d", "n_layers": 1, "kernels": [1, 3, 5]},
        head_type=head_type,
        adj=adj_for_head,
        gcn_depth=saved_args.get('gcn_depth', 2),
        subgraph_size=saved_args.get('subgraph_size', 20),
        node_dim=saved_args.get('node_dim', 40),
        conv_channels=saved_args.get('conv_channels', 32),
        residual_channels=saved_args.get('residual_channels', 32),
        skip_channels=saved_args.get('skip_channels', 64),
        end_channels=saved_args.get('end_channels', 128),
        n_layers_head=saved_args.get('head_layers', 3),
        propalpha=saved_args.get('propalpha', 0.05),
        tanhalpha=saved_args.get('tanhalpha', 3.0),
        head_dropout=saved_args.get('head_dropout', 0.3),
        nb_block=saved_args.get('nb_block', 2),
        K=saved_args.get('K', 3),
        nb_chev_filter=saved_args.get('nb_chev_filter', 64),
        nb_time_filter=saved_args.get('nb_time_filter', 64),
        time_strides=saved_args.get('time_strides', 1),
        tgcn_hidden=saved_args.get('tgcn_hidden', 128),
    ).to(device)
    return model


def evaluate_once_fixed_mask(model, data, scaler, mask_ratio, mask_seed,
                              device, args, predict_fn=None):
    """One iter: sample ONE mask, apply uniformly to all test windows."""
    model.eval()
    loader = data['test_loader']
    n_orig = data['x_test'].shape[0]
    N = data['total_num_nodes']
    processed = 0
    accum: dict = {}

    rng_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    torch.manual_seed(mask_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(mask_seed)

    fixed_mask = sample_obs_mask(1, N, mask_ratio, device)[0]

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
            B, _, _, _ = x.shape
            obs_mask = fixed_mask.unsqueeze(0).expand(B, -1).contiguous()
            predict = (predict_fn(model, x, obs_mask, scaler, args)
                       if predict_fn is not None
                       else _forward_predict(model, x, obs_mask, scaler, args))
            m = _split_metrics(predict, y, obs_mask, null_val=0.0)
            for k, v in m.items():
                if k not in accum:
                    accum[k] = v.detach().clone()
                else:
                    accum[k] += v.detach()
    torch.random.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)
    return _per_horizon_metrics(accum)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('exp_dir', type=str)
    p.add_argument('--missing_rate', type=float, default=0.85)
    p.add_argument('--n_samples', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=256)
    args_eval = p.parse_args()

    exp_dir = Path(args_eval.exp_dir)
    saved_args = json.loads((exp_dir / 'args.json').read_text())
    print(f'Exp dir: {exp_dir}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    args = SimpleNamespace(adj_identity_train_test=False)
    data = load_dataset(args, saved_args['data_dir'], args_eval.batch_size,
                        valid_batch_size=args_eval.batch_size,
                        test_batch_size=args_eval.batch_size)
    num_nodes = data['total_num_nodes']
    seq_len = data['x_train'].shape[1]
    pred_len = data['y_train'].shape[1]

    is_backbone = 'mask_mode' in saved_args
    if is_backbone:
        bb_args = SimpleNamespace(**saved_args)
        for k, default in (('adj_identity_train_test', False),
                            ('dilation_exponential', 1), ('layers', 3)):
            if not hasattr(bb_args, k):
                setattr(bb_args, k, default)
        head_type = saved_args.get('head_type', 'mtgnn')
        adj_np = None
        if head_type != 'mtgnn':
            adj_from = Path(saved_args['adj_from'])
            if not (adj_from / 'best_model.pt').exists():
                local = ROOT / 'logs' / adj_from.name
                if (local / 'best_model.pt').exists():
                    adj_from = local
            adj_np = _extract_adj_from_mtgnn(adj_from, num_nodes,
                                              args=bb_args, device=device)
        model = build_backbone(head_type, num_nodes, seq_len, pred_len,
                                bb_args, adj_np, device).to(device)
        node_idx = torch.arange(num_nodes, device=device)
        def predict_fn(m, x, om, sc, ag):
            return _forward_predict_backbone(m, x, om, sc, ag,
                                              num_nodes=num_nodes, idx=node_idx)
        print(f'  built backbone-only model: head_type={head_type}')
    else:
        model = build_model_from_args(saved_args, num_nodes, seq_len, pred_len,
                                       args, device)
        predict_fn = None
        print(f'  built OSREModel')

    state = torch.load(exp_dir / 'best_model.pt', map_location=device)
    missing, unexpected = model.load_state_dict(state['state_dict'], strict=False)
    print(f"  loaded best_model.pt (epoch={state.get('epoch')})")

    print(f'\nFixed-per-iter eval @ mr={args_eval.missing_rate}, '
          f'n={args_eval.n_samples}')
    t0 = time.time()
    base_keys = ('obs_mae', 'obs_rmse', 'miss_mae', 'miss_rmse',
                 'all_mae', 'all_rmse')
    per_iter = {k: [] for k in base_keys}
    for i in range(args_eval.n_samples):
        m = evaluate_once_fixed_mask(model, data, data['scaler'],
                                      args_eval.missing_rate,
                                      mask_seed=i, device=device, args=args,
                                      predict_fn=predict_fn)
        for k in base_keys:
            per_iter[k].append(m[k])
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (args_eval.n_samples - i - 1)
            obs_mae_now = float(np.asarray(m['obs_mae']).mean())
            print(f"  [{i+1:3d}/{args_eval.n_samples}]  "
                  f"obs_mae={obs_mae_now:.4f}  "
                  f"({elapsed:.0f}s, ETA {eta:.0f}s)")
    total_t = time.time() - t0

    summary = {
        'exp_dir': str(exp_dir),
        'missing_rate': args_eval.missing_rate,
        'n_samples': args_eval.n_samples,
        'mask_protocol': 'fixed_per_iter',
        'total_time_sec': total_t,
    }
    for k in base_keys:
        arr = np.asarray(per_iter[k], dtype=np.float64)
        summary[f'{k}_mean'] = float(arr.mean())
        summary[f'{k}_std']  = float(arr.std(axis=0, ddof=0).mean())
        summary[f'all_{k}']  = per_iter[k]

    out = (exp_dir / f'eval_{args_eval.n_samples}samples_'
           f'mr{args_eval.missing_rate}_fixed_per_iter.json')
    out.write_text(json.dumps(summary, indent=2))
    print('\nResults (fixed-per-iter):')
    for k in base_keys:
        m, s = summary[f'{k}_mean'], summary[f'{k}_std']
        print(f"  {k:10s}: {m:.4f} ({s:.4f})")
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
