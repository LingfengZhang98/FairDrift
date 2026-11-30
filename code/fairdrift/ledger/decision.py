"""Decision-level dividends and flip bookkeeping."""

from __future__ import annotations

import numpy as np

from fairdrift.harsanyi.core import harsanyi
from fairdrift.metrics.continuous import decompose_aod, decompose_eod, decompose_fpr, decompose_ped, decompose_spd


def decision_interactions(decisions, atol=1e-12):
    """Return integer Harsanyi dividends for a 0/1 decision table."""
    d = np.asarray(decisions)
    if not np.all((d == 0) | (d == 1)):
        raise ValueError("decisions must be binary")
    I = harsanyi(d.astype(np.float64))
    if not np.allclose(I, np.rint(I), atol=atol, rtol=0):
        raise AssertionError("decision dividends are not integer within tolerance")
    return np.rint(I).astype(np.int64)


def decision_metric_vector(decisions, y_true, sensitive_data, sensitive_indices, value_ranges, metric, empty_rule="skip"):
    """Assemble one discrete metric's exact interaction vector."""
    d = np.asarray(decisions, dtype=np.int64)
    I = decision_interactions(d)
    full = d[:, -1]
    if metric == "SPD":
        return decompose_spd(full, I, sensitive_data, sensitive_indices, value_ranges).vector
    if metric == "EOD":
        return decompose_eod(full, I, y_true, sensitive_data, sensitive_indices, value_ranges).vector
    if metric == "PED":
        return decompose_ped(full, I, y_true, sensitive_data, sensitive_indices, value_ranges).vector
    if metric == "AOD":
        return decompose_aod(full, I, y_true, sensitive_data, sensitive_indices, value_ranges, empty_rule).vector
    if metric == "FPR":
        return decompose_fpr(full, I, y_true).vector
    raise ValueError(f"unsupported discrete metric {metric}")


def flip_mask(reference_L, variant_L):
    """Return full-input decision flips (ties are unfavorable, L > 0 is 1)."""
    a = np.asarray(reference_L); b = np.asarray(variant_L)
    return (a[..., -1] > 0) != (b[..., -1] > 0)
