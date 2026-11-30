"""Discrete decision metrics with the FairDrift empty-cell rule."""

from __future__ import annotations

import numpy as np

from .continuous import enumerate_subgroups


def _masks(sensitive_data, sensitive_indices, value_ranges, y=None, label=None):
    A = np.asarray(sensitive_data)
    y = None if y is None else np.asarray(y).reshape(-1)
    for subgroup in enumerate_subgroups(sensitive_indices, value_ranges):
        mask = np.ones(len(A), dtype=bool)
        for i, code in zip(sensitive_indices, subgroup):
            mask &= A[:, i] == code
        if label is not None:
            mask &= y == label
        yield subgroup, mask


def _range(pred, masks):
    vals = [float(np.mean(pred[m])) for _, m in masks if np.any(m)]
    return max(vals) - min(vals) if vals else 0.0


def discrete_spd(decisions, sensitive_data, sensitive_indices, value_ranges):
    return _range(np.asarray(decisions).reshape(-1), _masks(sensitive_data, sensitive_indices, value_ranges))


def discrete_eod(decisions, y_true, sensitive_data, sensitive_indices, value_ranges):
    return _range(np.asarray(decisions).reshape(-1), _masks(sensitive_data, sensitive_indices, value_ranges, y_true, 1))


def discrete_ped(decisions, y_true, sensitive_data, sensitive_indices, value_ranges):
    return _range(np.asarray(decisions).reshape(-1), _masks(sensitive_data, sensitive_indices, value_ranges, y_true, 0))


def discrete_aod(decisions, y_true, sensitive_data, sensitive_indices, value_ranges, empty_rule="skip"):
    d = np.asarray(decisions).reshape(-1); y = np.asarray(y_true).reshape(-1)
    vals = []
    for _, base in _masks(sensitive_data, sensitive_indices, value_ranges):
        m0, m1 = base & (y == 0), base & (y == 1)
        if empty_rule == "skip" and (not np.any(m0) or not np.any(m1)):
            continue
        r0 = float(d[m0].mean()) if np.any(m0) else 0.0
        r1 = float(d[m1].mean()) if np.any(m1) else 0.0
        vals.append(r0 + r1)
    return 0.5 * (max(vals) - min(vals)) if vals else 0.0


def discrete_fpr(decisions, y_true):
    d = np.asarray(decisions).reshape(-1); y = np.asarray(y_true).reshape(-1)
    m = y == 0
    return float(d[m].mean()) if np.any(m) else 0.0


def balanced_accuracy(decisions, y_true):
    d = np.asarray(decisions).reshape(-1); y = np.asarray(y_true).reshape(-1)
    tpr = float(d[y == 1].mean()) if np.any(y == 1) else 0.0
    tnr = float((1 - d[y == 0]).mean()) if np.any(y == 0) else 0.0
    return 0.5 * (tpr + tnr)
