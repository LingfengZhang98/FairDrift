from __future__ import annotations

from itertools import product

import numpy as np


def generate_all_masks(n_players):
    return np.asarray([[bool((c >> (n_players - 1 - j)) & 1) for j in range(n_players)] for c in range(2**n_players)])


def get_reward2Iand_mat(n_players):
    masks = generate_all_masks(n_players)
    out = np.zeros((len(masks), len(masks)), dtype=float)
    for c, mask in enumerate(masks):
        for sub in range(len(masks)):
            if np.all(~masks[sub] | mask):
                out[c, sub] = (-1.0) ** (mask.sum() - masks[sub].sum())
    return out


def enumerate_subgroups(sensitive_indices, constraints):
    ranges = [range(int(constraints[idx][0]), int(constraints[idx][1]) + 1) for idx in sensitive_indices]
    return list(product(*ranges)) if ranges else [()]


def decompose_aod_zero_fill(y_true, pre_prob, interactions, sensitive_data, sensitive_indices, constraints):
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(pre_prob).reshape(-1)
    I = np.asarray(interactions)
    sums, vecs, groups = [], [], []
    for g in enumerate_subgroups(sensitive_indices, constraints):
        base = np.ones(len(y), dtype=bool)
        for idx, val in zip(sensitive_indices, g):
            base &= np.asarray(sensitive_data)[:, idx] == val
        m0, m1 = base & (y == 0), base & (y == 1)
        p0 = float(p[m0].mean()) if np.any(m0) else 0.0
        p1 = float(p[m1].mean()) if np.any(m1) else 0.0
        i0 = I[m0].mean(0) if np.any(m0) else np.zeros(I.shape[1])
        i1 = I[m1].mean(0) if np.any(m1) else np.zeros(I.shape[1])
        sums.append(p0 + p1); vecs.append(i0 + i1); groups.append(g)
    if not sums:
        return 0.0, np.zeros(I.shape[1])
    hi, lo = int(np.argmax(sums)), int(np.argmin(sums))
    return 0.5 * (sums[hi] - sums[lo]), 0.5 * (vecs[hi] - vecs[lo])
