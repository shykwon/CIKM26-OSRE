# Copyright 2022 Google LLC
# Copyright (c) 2020 Zonghan Wu

# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
#
# Modifications Copyright 2026 Anonymous Authors (Apache License 2.0)
# Modified from: https://github.com/liangrc800/vida-vsf (VIDA/util.py)
# Changes: removed 16 unused utility functions and dead imports.
# See LICENSE in repository root for the full modification list.

"""Data loading + graph utilities for the GTS-family backbones."""
import os

import numpy as np
import torch
from scipy.sparse.linalg import eigs


class _XYDataset(torch.utils.data.Dataset):
    """Holds tensorized (xs, ys); workers fetch by index."""
    def __init__(self, xs, ys):
        self.x = torch.from_numpy(xs).float()
        self.y = torch.from_numpy(ys).float()

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class DataLoaderM(object):
    """Multi-worker DataLoader with the original numpy-loader API.

    Yields ``(x, y)`` torch tensors (float32, CPU, pinned). Callers should
    use ``x.to(device, non_blocking=True)`` instead of the old
    ``torch.from_numpy(x_np).float().to(device)``.

    .shuffle() is a no-op kept for backward compatibility — pass
    ``shuffle=True`` at construction (RandomSampler reshuffles per-iter).
    """

    def __init__(self, xs, ys, batch_size, pad_with_last_sample=True,
                 shuffle=False, num_workers=2, pin_memory=True):
        self.num_nodes = xs.shape[2]
        self.batch_size = batch_size
        if pad_with_last_sample:
            num_padding = (batch_size - (len(xs) % batch_size)) % batch_size
            if num_padding > 0:
                xs = np.concatenate(
                    [xs, np.repeat(xs[-1:], num_padding, axis=0)], axis=0)
                ys = np.concatenate(
                    [ys, np.repeat(ys[-1:], num_padding, axis=0)], axis=0)
        self.size = len(xs)
        self.num_batch = int(self.size // self.batch_size)

        self._loader = torch.utils.data.DataLoader(
            _XYDataset(xs, ys),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
            drop_last=False,
        )

    def shuffle(self):
        # No-op: shuffling handled by RandomSampler when shuffle=True.
        pass

    def get_iterator(self):
        return iter(self._loader)


class StandardScaler():
    """Standard the input"""
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    def transform(self, data):
        return (data - self.mean) / self.std
    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def load_dataset(args, dataset_dir, batch_size, valid_batch_size=None, test_batch_size=None):
    data = {}
    total_num_nodes = None
    for category in ['train', 'val', 'test']:
        cat_data = np.load(os.path.join(dataset_dir, category + '.npz'))
        data['x_' + category] = cat_data['x']
        data['y_' + category] = cat_data['y']

        print("Shape of ", category, " input = ", data['x_' + category].shape)

        total_num_nodes = data['x_' + category].shape[2]
        data['total_num_nodes'] = total_num_nodes

    # Channel unification: this codebase uses only ch0 (the time-series).
    # backbone-only build hardcodes in_dim=1 and OSREModel does x[:, 0, :, :],
    # so any extra channels (e.g. METR-LA's time-of-day at ch1) would silently
    # propagate or break shape. Drop them here to make all datasets uniform.
    in_dim_data = data['x_train'].shape[-1]
    if in_dim_data > 1:
        print(f"  [load_dataset] dropping {in_dim_data - 1} extra channel(s); "
              f"keeping ch0 only → shape (..., 1)")
        for category in ['train', 'val', 'test']:
            data['x_' + category] = data['x_' + category][..., :1]
            data['y_' + category] = data['y_' + category][..., :1]

    scaler = StandardScaler(mean=data['x_train'][..., 0].mean(), std=data['x_train'][..., 0].std())
    for category in ['train', 'val', 'test']:
        data['x_' + category][..., 0] = scaler.transform(data['x_' + category][..., 0])

    data['train_loader'] = DataLoaderM(data['x_train'], data['y_train'],
                                       batch_size, shuffle=True)
    data['val_loader'] = DataLoaderM(data['x_val'], data['y_val'],
                                     valid_batch_size, shuffle=False)
    data['test_loader'] = DataLoaderM(data['x_test'], data['y_test'],
                                      test_batch_size, shuffle=False)
    data['scaler'] = scaler
    return data


def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss), torch.mean(loss, dim=1)


def scaled_Laplacian(W):
    """Compute scaled graph Laplacian \\tilde{L} = 2 L / lambda_max - I.

    W: np.ndarray, shape (N, N) — adjacency matrix.
    Returns scaled Laplacian, same shape. Used by ASTGCN/MSTGCN backbones.
    """
    assert W.shape[0] == W.shape[1]
    n_iter = W.shape[0]
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    lambda_max = eigs(L, k=1, which='LR', maxiter=n_iter * 100000)[0].real
    return (2 * L) / lambda_max - np.identity(W.shape[0])


def cheb_polynomial(L_tilde, K):
    """Chebyshev polynomials T_0..T_{K-1} of the scaled Laplacian."""
    N = L_tilde.shape[0]
    cheb_polynomials = [np.identity(N), L_tilde.copy()]
    for i in range(2, K):
        cheb_polynomials.append(
            2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2])
    return cheb_polynomials
