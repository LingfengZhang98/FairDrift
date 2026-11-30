"""Paired, subgroup-by-label stratified bootstrap helpers."""

from __future__ import annotations

import numpy as np


def percentile_ci(samples, level=0.95):
    x = np.asarray(samples, dtype=float)
    alpha = (1.0 - level) / 2.0
    return float(np.nanquantile(x, alpha)), float(np.nanquantile(x, 1.0 - alpha))


def paired_stratified_bootstrap(
    values_ref,
    values_var,
    y,
    subgroup_codes,
    statistic,
    B=2000,
    seed=0,
):
    """Evaluate a paired statistic under fixed-size subgroup×label resampling.

    ``statistic`` receives ``(ref_values, var_values, y, subgroup_codes)`` for
    each replicate.  Indices are shared by both models, preserving pairing and
    preventing resampling from manufacturing empty cells.
    """
    ref = np.asarray(values_ref); var = np.asarray(values_var)
    y = np.asarray(y).reshape(-1); groups = np.asarray(subgroup_codes)
    if len(ref) != len(var) or len(ref) != len(y) or len(groups) != len(y):
        raise ValueError("bootstrap inputs have incompatible lengths")
    keys = [(tuple(g) if np.ndim(g) else g, int(label)) for g, label in zip(groups, y)]
    strata = {}
    for i, key in enumerate(keys):
        strata.setdefault(key, []).append(i)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(B)):
        idx = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in strata.values()
        ])
        out.append(statistic(ref[idx], var[idx], y[idx], groups[idx]))
    return np.asarray(out)
