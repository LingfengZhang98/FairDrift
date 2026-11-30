"""Counterfactual metrics for base × subgroup × coalition output tables."""

from __future__ import annotations

import numpy as np

from .continuous import decompose_cfvr


def _real_table(values, name):
    table = np.asarray(values)
    if table.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    table = np.asarray(table, dtype=np.float64)
    if table.ndim != 3 or any(size == 0 for size in table.shape):
        raise ValueError(f"{name} must have nonempty [base, group, coalition] axes")
    if not np.all(np.isfinite(table)):
        raise ValueError(f"{name} must contain only finite values")
    return table


def summarize_cfvr(values, interactions=None, fixed_pairs=None):
    """Select counterfactual extremes and compute the CFVR scalar and ledger.

    ``values`` has shape ``[Nbase, Ngroup, Ncoal]`` with the full-input
    coalition last. It may contain probabilities or binary decisions; call
    this function separately for each to select their own extremes. NumPy's
    first-tie argmin/argmax convention is used in subgroup axis order.

    Supply same-shaped ``interactions`` for an interaction vector, or omit
    them for full-input-only evaluation. ``fixed_pairs`` has integer shape
    ``[Nbase, 2]`` with columns ``[lo, hi]`` and preserves reference-model
    orientation. A variant's gap can therefore be negative under fixed
    pairs. No labels or utility metrics are used.
    """
    table = _real_table(values, "values")
    n_base, n_group, n_coalition = table.shape
    if n_coalition & (n_coalition - 1):
        raise ValueError("the coalition axis must have length 2**n or 1 for full input")

    full = table[:, :, -1]
    if fixed_pairs is None:
        pairs = np.column_stack((np.argmin(full, axis=1), np.argmax(full, axis=1)))
    else:
        pairs = np.asarray(fixed_pairs)
        if pairs.shape != (n_base, 2) or pairs.dtype.kind not in "iu":
            raise ValueError("fixed_pairs must have integer shape [Nbase, 2]")
        if np.any(pairs < 0) or np.any(pairs >= n_group):
            raise ValueError("fixed_pairs contains a subgroup index outside the table")
        pairs = np.array(pairs, dtype=np.int64, copy=True)

    base = np.arange(n_base)
    low, high = pairs[:, 0], pairs[:, 1]
    gaps = full[base, high] - full[base, low]
    value = float(gaps.mean())
    vector = ledger_error = None
    if interactions is not None:
        dividends = _real_table(interactions, "interactions")
        if dividends.shape != table.shape:
            raise ValueError("interactions must have the same shape as values")
        result = decompose_cfvr(
            full[base, low], full[base, high],
            dividends[base, low], dividends[base, high],
        )
        vector = result.vector
        ledger_error = float(abs(vector.sum() - value))

    return {
        "value": value,
        "vector": vector,
        "pairs": pairs,
        "gaps": gaps,
        "ledger_error": ledger_error,
    }
