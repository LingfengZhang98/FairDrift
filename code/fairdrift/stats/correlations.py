"""Rank correlations with explicit constant/small-sample diagnostics."""
from __future__ import annotations
import numpy as np


def rank_correlations(first, second):
    from scipy.stats import kendalltau, spearmanr
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape:
        raise ValueError("correlation arrays differ")
    usable = np.isfinite(a) & np.isfinite(b)
    a, b = a[usable], b[usable]
    if len(a) < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return {"status": "not_estimable", "n": len(a), "reason": "fewer_than_three_or_constant_values"}
    spearman, kendall = spearmanr(a, b), kendalltau(a, b)
    return {"status": "estimated", "n": len(a), "spearman_rho": float(spearman.statistic), "spearman_p": float(spearman.pvalue),
            "kendall_tau": float(kendall.statistic), "kendall_p": float(kendall.pvalue)}
