"""Exact paired decision tests and monotone multiplicity adjustments."""
from __future__ import annotations

import math
import numpy as np


def mcnemar_exact(reference_decisions, variant_decisions, labels):
    reference = np.asarray(reference_decisions).reshape(-1)
    variant = np.asarray(variant_decisions).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if reference.shape != variant.shape or reference.shape != y.shape or not len(y):
        raise ValueError("paired decision arrays must have equal nonempty shapes")
    if any(not np.all(np.isin(x, [0, 1])) for x in (reference, variant, y)):
        raise ValueError("paired decisions and labels must be binary")
    correct_ref, correct_var = reference == y, variant == y
    b = int(np.sum(correct_ref & ~correct_var))
    c = int(np.sum(~correct_ref & correct_var))
    n = b + c
    if n:
        terms = [math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)-n*math.log(2))
                 for k in range(min(b, c)+1)]
        p = min(1.0, 2*math.fsum(terms))
    else:
        p = 1.0
    return {"n": len(y), "b_reference_correct_only": b, "c_variant_correct_only": c,
            "discordant": n, "p_exact_two_sided": p, "flip_rate": float(np.mean(reference != variant)),
            "accuracy_delta": float(np.mean(correct_var)-np.mean(correct_ref))}


def adjust_pvalues(pvalues, method="holm"):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be a finite vector in [0,1]")
    if not len(p):
        return p.copy()
    order = np.argsort(p, kind="stable")
    if method == "holm":
        adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    elif method == "bh":
        adjusted = np.minimum.accumulate((p[order] * len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    else:
        raise ValueError("method must be holm or bh")
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result
