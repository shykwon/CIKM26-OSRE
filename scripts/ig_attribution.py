"""Integrated Gradients attribution for OSRE and backbone-only ckpts."""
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
from scripts.train_backbone_only import build_backbone
from scripts.evaluate_fixed_per_iter import build_model_from_args
from scripts.train import _extract_adj_from_mtgnn


def integrated_gradients(forward_scalar, x_target, x_baseline, n_steps):
    """Manual IG. ``forward_scalar(x)`` must take x with the same shape as
    x_target/x_baseline and return a scalar tensor (the quantity to attribute)."""
    device = x_target.device
    alphas = torch.linspace(0.0, 1.0, n_steps + 1, device=device)[:-1] + 0.5 / n_steps
    grads_sum = torch.zeros_like(x_target)
    delta = (x_target - x_baseline)
    for a in alphas:
        x_alpha = (x_baseline + a * delta).detach().requires_grad_(True)
        s = forward_scalar(x_alpha)
        g = torch.autograd.grad(s, x_alpha, retain_graph=False, create_graph=False)[0]
        grads_sum = grads_sum + g.detach()
    avg_grad = grads_sum / n_steps
    return delta * avg_grad


def build_target_input(x_norm, obs_mask):
    """Apply the same masking as the training forward path; return [B, in_dim, N, T_in]."""
    B, T_in, N, _ = x_norm.shape
    miss_3d = (~obs_mask).unsqueeze(1).expand(-1, T_in, -1)
    x_masked = x_norm.clone()
    x_masked[..., 0] = torch.where(miss_3d,
                                    torch.zeros_like(x_masked[..., 0]),
                                    x_masked[..., 0])
    return x_masked.permute(0, 3, 2, 1).contiguous()


def make_forward_scalar(model, idx_arange, scaler, args, obs_mask, target_split):
    """Return a closure mapping x_in [B, in_dim, N, T_in] → raw-scale scalar."""
    def fn(x_in):
        out = model(x_in, idx=idx_arange, args=args)
        out = out.transpose(1, 3)
        out_raw = scaler.inverse_transform(out)[:, 0, :, :]
        if target_split == 'all':
            return out_raw.sum()
        if target_split == 'miss':
            mask3 = (~obs_mask).unsqueeze(-1).expand_as(out_raw).float()
            return (out_raw * mask3).sum()
        if target_split == 'obs':
            mask3 = obs_mask.unsqueeze(-1).expand_as(out_raw).float()
            return (out_raw * mask3).sum()
        raise ValueError(target_split)
    return fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument('exp_dir', type=str,
                   help='backbone run dir (must contain args.json + best_model.pt)')
    p.add_argument('--missing_rate', type=float, default=0.85)
    p.add_argument('--n_samples', type=int, default=30,
                   help='Number of test windows to attribute')
    p.add_argument('--n_steps', type=int, default=50,
                   help='IG path interpolation steps')
    p.add_argument('--baseline', type=str, default='zeros',
                   choices=['zeros', 'full_obs'])
    p.add_argument('--target_split', type=str, default='miss',
                   choices=['all', 'miss', 'obs'])
    p.add_argument('--mask_seed', type=int, default=0,
                   help='Numpy seed for the (per-run) fixed observation mask')
    p.add_argument('--sample_seed', type=int, default=0,
                   help='Numpy seed for picking which test windows to attribute')
    p.add_argument('--batch_size', type=int, default=32,
                   help='Test batches → use the first batch only for speed')
    p.add_argument('--cpu', action='store_true')
    args_ig = p.parse_args()

    exp_dir = Path(args_ig.exp_dir)
    saved_args = json.loads((exp_dir / 'args.json').read_text())
    is_backbone = 'mask_mode' in saved_args   # backbone-only ckpt marker

    device = torch.device('cpu' if args_ig.cpu else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'Device: {device}')
    print(f'Exp dir: {exp_dir}')
    print(f'  ckpt_type={"backbone" if is_backbone else "osre"}  '
          f'head_type={saved_args.get("head_type","mtgnn")}  '
          f'baseline={args_ig.baseline}  '
          f'target_split={args_ig.target_split}  n_samples={args_ig.n_samples}')

    # Data
    dummy_args = SimpleNamespace(adj_identity_train_test=False)
    data = load_dataset(dummy_args, saved_args['data_dir'], args_ig.batch_size,
                        valid_batch_size=args_ig.batch_size,
                        test_batch_size=args_ig.batch_size)
    num_nodes = data['total_num_nodes']
    seq_len = data['x_train'].shape[1]
    pred_len = data['y_train'].shape[1]
    scaler = data['scaler']

    # Model
    bb_args = SimpleNamespace(**saved_args)
    for k, default in (('adj_identity_train_test', False),
                        ('dilation_exponential', 1), ('layers', 3)):
        if not hasattr(bb_args, k):
            setattr(bb_args, k, default)
    head_type = saved_args.get('head_type', 'mtgnn')
    if is_backbone:
        adj_np = None
        if head_type != 'mtgnn':
            adj_from = Path(saved_args['adj_from'])
            if not (adj_from / 'best_model.pt').exists():
                local = Path(__file__).resolve().parent.parent / 'logs' / adj_from.name
                if (local / 'best_model.pt').exists():
                    adj_from = local
            adj_np = _extract_adj_from_mtgnn(adj_from, num_nodes,
                                              args=bb_args, device=device)
        model = build_backbone(head_type, num_nodes, seq_len, pred_len,
                                bb_args, adj_np, device).to(device).eval()
    else:
        model = build_model_from_args(saved_args, num_nodes, seq_len, pred_len,
                                       bb_args, device).eval()
    state = torch.load(exp_dir / 'best_model.pt', map_location=device)
    missing, unexpected = model.load_state_dict(state['state_dict'], strict=False)
    if len(missing) > 50 or len(unexpected) > 50:
        raise RuntimeError(f'state_dict mismatch too large: '
                           f'missing={len(missing)} unexpected={len(unexpected)}')
    print(f'  loaded best_model.pt (epoch={state.get("epoch")})  '
          f'missing={len(missing)} unexpected={len(unexpected)}')

    # One fixed observation mask per run.
    rng = np.random.RandomState(args_ig.mask_seed)
    n_observed = max(1, int(round(num_nodes * (1.0 - args_ig.missing_rate))))
    observed_idx = np.sort(rng.choice(num_nodes, size=n_observed, replace=False))
    fixed_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    fixed_mask[torch.from_numpy(observed_idx)] = True
    print(f'  obs idx (n={n_observed}/{num_nodes}): {observed_idx.tolist()[:10]}'
          f'{"..." if len(observed_idx) > 10 else ""}')

    x_test = data['x_test']
    n_test = x_test.shape[0]
    samp_rng = np.random.RandomState(args_ig.sample_seed)
    sample_idx = np.sort(samp_rng.choice(n_test, size=args_ig.n_samples, replace=False))
    print(f'  sampled {args_ig.n_samples}/{n_test} test windows '
          f'(seed={args_ig.sample_seed})')

    idx_arange = torch.arange(num_nodes, device=device)

    abs_sum_obs = 0.0; abs_sum_miss = 0.0
    obs_cell_count = 0; miss_cell_count = 0
    per_sample = []
    per_variate_abs_obs = np.zeros(num_nodes)
    per_variate_count_obs = np.zeros(num_nodes)
    per_variate_abs_miss = np.zeros(num_nodes)
    per_variate_count_miss = np.zeros(num_nodes)

    obs_mask_np = fixed_mask.cpu().numpy()
    t0 = time.time()
    for si, ti in enumerate(sample_idx):
        x_one = torch.from_numpy(x_test[ti:ti+1]).float().to(device)
        obs_mask_b = fixed_mask.unsqueeze(0)

        x_in_target = build_target_input(x_one, obs_mask_b)
        if args_ig.baseline == 'zeros':
            x_in_baseline = torch.zeros_like(x_in_target)
        elif args_ig.baseline == 'full_obs':
            x_in_baseline = x_one.permute(0, 3, 2, 1).contiguous()
        else:
            raise ValueError(args_ig.baseline)

        forward_scalar = make_forward_scalar(model, idx_arange, scaler, bb_args,
                                              obs_mask_b, args_ig.target_split)
        attr = integrated_gradients(forward_scalar, x_in_target, x_in_baseline,
                                    n_steps=args_ig.n_steps)
        attr_per_var = attr.abs().sum(dim=(0, 1, 3)).detach().cpu().numpy()
        for v in range(num_nodes):
            if obs_mask_np[v]:
                per_variate_abs_obs[v] += float(attr_per_var[v])
                per_variate_count_obs[v] += 1.0
            else:
                per_variate_abs_miss[v] += float(attr_per_var[v])
                per_variate_count_miss[v] += 1.0
        cells_per_var = attr.shape[1] * attr.shape[3]
        obs_attr = float(attr_per_var[obs_mask_np].sum())
        miss_attr = float(attr_per_var[~obs_mask_np].sum())
        n_obs_cells = int(obs_mask_np.sum()) * cells_per_var
        n_miss_cells = int((~obs_mask_np).sum()) * cells_per_var
        abs_sum_obs += obs_attr; obs_cell_count += n_obs_cells
        abs_sum_miss += miss_attr; miss_cell_count += n_miss_cells
        per_sample.append({
            'sample_idx': int(ti),
            'obs_avg_abs_attr': obs_attr / max(n_obs_cells, 1),
            'miss_avg_abs_attr': miss_attr / max(n_miss_cells, 1),
        })
        if (si + 1) % 5 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (si + 1) * (args_ig.n_samples - si - 1)
            print(f'  [{si+1:3d}/{args_ig.n_samples}]  '
                  f'obs avg |attr|={obs_attr/max(n_obs_cells,1):.4f}  '
                  f'miss avg |attr|={miss_attr/max(n_miss_cells,1):.4f}  '
                  f'({elapsed:.0f}s, ETA {eta:.0f}s)')

    obs_mean = abs_sum_obs / max(obs_cell_count, 1)
    miss_mean = abs_sum_miss / max(miss_cell_count, 1)

    pv_obs = np.divide(per_variate_abs_obs, np.maximum(per_variate_count_obs, 1.0))
    pv_miss = np.divide(per_variate_abs_miss, np.maximum(per_variate_count_miss, 1.0))

    out = {
        'exp_dir': str(exp_dir),
        'baseline': args_ig.baseline,
        'target_split': args_ig.target_split,
        'missing_rate': args_ig.missing_rate,
        'n_samples': args_ig.n_samples,
        'n_steps': args_ig.n_steps,
        'mask_seed': args_ig.mask_seed,
        'sample_seed': args_ig.sample_seed,
        'observed_idx': observed_idx.tolist(),
        'obs_avg_abs_attr_mean': obs_mean,
        'miss_avg_abs_attr_mean': miss_mean,
        'ratio_miss_over_obs': (miss_mean / obs_mean) if obs_mean > 0 else None,
        'per_variate_avg_abs_attr_observed': pv_obs.tolist(),
        'per_variate_avg_abs_attr_missing': pv_miss.tolist(),
        'per_sample': per_sample,
        'total_time_sec': time.time() - t0,
    }
    mr_tag = f'mr{int(round(args_ig.missing_rate * 100)):02d}'
    out_path = (exp_dir /
                f'ig_{args_ig.baseline}_target{args_ig.target_split}_'
                f'{mr_tag}_n{args_ig.n_samples}samples_seed{args_ig.mask_seed}.json')
    out_path.write_text(json.dumps(out, indent=2))
    print(f'\nSummary  (baseline={args_ig.baseline}, target={args_ig.target_split}):')
    print(f'  Observed cells  avg |attr| = {obs_mean:.4f}  (n_cells={obs_cell_count})')
    print(f'  Missing cells   avg |attr| = {miss_mean:.4f}  (n_cells={miss_cell_count})')
    if obs_mean > 0:
        print(f'  ratio miss/obs = {miss_mean/obs_mean:.4f}  '
              f'(< 1 ⇒ attribution concentrated on OBSERVED cells)')
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
