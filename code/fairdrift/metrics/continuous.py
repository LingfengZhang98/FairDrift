"""MC-compatible continuous metric interaction decompositions.

All group definitions use the intersectional subgroup cartesian product. Empty
cells are skipped by default; ``mc_zero_fill`` is retained only for the AOD
diagnostic required by §2.3 and §12.6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Sequence

import numpy as np


@dataclass
class MetricResult:
    value: float
    vector: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __iter__(self):
        # This keeps the familiar ``value, vector = result`` idiom available.
        yield self.value
        yield self.vector


def enumerate_subgroups(sensitive_indices: Sequence[int], value_ranges: Sequence[Iterable[int]]):
    """Enumerate subgroup codes in lexicographic MC order.

    ``value_ranges`` may be either one iterable per sensitive field or the
    complete MC-style ``[n, 2]`` min/max constraint array.  Bounds are closed,
    matching MC's ``range(min, max + 1)`` behavior.
    """
    ranges = value_ranges
    if hasattr(value_ranges, "shape") and len(getattr(value_ranges, "shape", ())) == 2:
        ranges = [value_ranges[idx] for idx in sensitive_indices]
    elif len(value_ranges) != len(sensitive_indices):
        raise ValueError("sensitive_indices and value_ranges must have equal length")
    expanded = []
    for vals in ranges:
        vals = list(vals)
        integer_bounds = len(vals) == 2 and all(
            isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer() for v in vals
        )
        if integer_bounds:
            lo, hi = int(vals[0]), int(vals[1])
            expanded.append(tuple(range(lo, hi + 1)))
        else:
            expanded.append(tuple(vals))
    return list(product(*expanded)) if expanded else [()]


def _as_arrays(values, interactions, sensitive_data, y=None):
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    I = np.asarray(interactions, dtype=np.float64)
    A = np.asarray(sensitive_data)
    if I.ndim != 2 or I.shape[0] != len(v) or A.shape[0] != len(v):
        raise ValueError("values, interactions and sensitive_data have incompatible shapes")
    labels = None if y is None else np.asarray(y).reshape(-1)
    if labels is not None and len(labels) != len(v):
        raise ValueError("y has incompatible length")
    return v, I, A, labels


def _group_masks(sensitive_data, sensitive_indices, value_ranges, y=None, label=None):
    A = np.asarray(sensitive_data)
    labels = None if y is None else np.asarray(y).reshape(-1)
    for subgroup in enumerate_subgroups(sensitive_indices, value_ranges):
        mask = np.ones(A.shape[0], dtype=bool)
        for idx, code in zip(sensitive_indices, subgroup):
            mask &= A[:, idx] == code
        if label is not None:
            mask &= labels == label
        yield subgroup, mask


def _group_extreme(values, interactions, masks, labels, *, name):
    usable = [(g, m) for g, m in masks if np.any(m)]
    if not usable:
        return MetricResult(0.0, np.zeros(interactions.shape[1]), {"metric": name, "groups": []})
    means = np.asarray([values[m].mean() for _, m in usable], dtype=np.float64)
    hi, lo = int(np.argmax(means)), int(np.argmin(means))
    g_hi, g_lo = usable[hi], usable[lo]
    vec = interactions[g_hi[1]].mean(axis=0) - interactions[g_lo[1]].mean(axis=0)
    if abs(vec[0]) < 1e-15:
        vec[0] = 0.0
    return MetricResult(float(means[hi] - means[lo]), vec, {
        "metric": name, "groups": [g for g, _ in usable],
        "g_plus": g_hi[0], "g_minus": g_lo[0], "group_values": means,
    })


def decompose_spd(pre_prob, interactions, sensitive_data, sensitive_indices, value_ranges):
    v, I, A, _ = _as_arrays(pre_prob, interactions, sensitive_data)
    return _group_extreme(v, I, list(_group_masks(A, sensitive_indices, value_ranges)), None, name="SPD")


def _conditional_group_metric(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges, label, name):
    v, I, A, y = _as_arrays(pre_prob, interactions, sensitive_data, y_true)
    masks = list(_group_masks(A, sensitive_indices, value_ranges, y, label))
    return _group_extreme(v, I, masks, y, name=name)


def decompose_eod(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges):
    return _conditional_group_metric(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges, 1, "EOD")


def decompose_ped(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges):
    return _conditional_group_metric(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges, 0, "PED")


def decompose_aod(pre_prob, interactions, y_true, sensitive_data, sensitive_indices, value_ranges, empty_rule="skip"):
    if empty_rule not in {"skip", "mc_zero_fill"}:
        raise ValueError("empty_rule must be 'skip' or 'mc_zero_fill'")
    v, I, A, y = _as_arrays(pre_prob, interactions, sensitive_data, y_true)
    candidates = []
    for subgroup, base in _group_masks(A, sensitive_indices, value_ranges):
        m0, m1 = base & (y == 0), base & (y == 1)
        if empty_rule == "skip" and (not np.any(m0) or not np.any(m1)):
            continue
        r0 = float(v[m0].mean()) if np.any(m0) else 0.0
        r1 = float(v[m1].mean()) if np.any(m1) else 0.0
        vec0 = I[m0].mean(axis=0) if np.any(m0) else np.zeros(I.shape[1])
        vec1 = I[m1].mean(axis=0) if np.any(m1) else np.zeros(I.shape[1])
        candidates.append((subgroup, base, r0 + r1, vec0 + vec1,
                           int(np.any(m0)) + int(np.any(m1))))
    if not candidates:
        return MetricResult(0.0, np.zeros(I.shape[1]), {"metric": "AOD", "groups": []})
    hi, lo = int(np.argmax([x[2] for x in candidates])), int(np.argmin([x[2] for x in candidates]))
    plus, minus = candidates[hi], candidates[lo]
    vec = 0.5 * (plus[3] - minus[3])
    if abs(vec[0]) < 1e-15:
        vec[0] = 0.0
    return MetricResult(0.5 * (plus[2] - minus[2]), vec, {
        "metric": "AOD", "empty_rule": empty_rule,
        "groups": [x[0] for x in candidates], "g_plus": plus[0], "g_minus": minus[0],
        "group_values": np.asarray([x[2] for x in candidates]),
        "nonempty_cells": {x[0]: x[4] for x in candidates},
    })


def decompose_cfvr(low_values, high_values, low_interactions, high_interactions):
    lo = np.asarray(low_values, dtype=np.float64).reshape(-1)
    hi = np.asarray(high_values, dtype=np.float64).reshape(-1)
    lo_i, hi_i = np.asarray(low_interactions, dtype=np.float64), np.asarray(high_interactions, dtype=np.float64)
    if lo.shape != hi.shape or lo_i.shape != hi_i.shape or lo_i.shape[0] != lo.size:
        raise ValueError("CFVR arrays have incompatible shapes")
    vec = np.mean(hi_i - lo_i, axis=0)
    if abs(vec[0]) < 1e-15:
        vec[0] = 0.0
    return MetricResult(float(np.mean(hi - lo)), vec, {"metric": "CFVR"})


def decompose_accuracy(pre_prob, interactions, y_true):
    v, I, _, y = _as_arrays(pre_prob, interactions, np.zeros((len(pre_prob), 0)), y_true)
    value = 1.0 - float((v[y == 1].sum() + (1.0 - v[y == 0]).sum()) / len(v))
    vec = -(I[y == 1].sum(axis=0) - I[y == 0].sum(axis=0)) / len(v)
    alpha = float(np.mean(y))
    vec = vec.copy(); vec[0] += alpha
    return MetricResult(value, vec, {"metric": "accuracy_down", "alpha": alpha})


def decompose_recall(pre_prob, interactions, y_true):
    v, I, _, y = _as_arrays(pre_prob, interactions, np.zeros((len(pre_prob), 0)), y_true)
    positive = y == 1
    if not np.any(positive):
        return MetricResult(0.0, np.zeros(I.shape[1]), {"metric": "recall_down"})
    value = 1.0 - float(v[positive].mean())
    vec = -I[positive].mean(axis=0)
    vec = vec.copy(); vec[0] += 1.0
    return MetricResult(value, vec, {"metric": "recall_down"})


def decompose_fpr(pre_prob, interactions, y_true):
    v, I, _, y = _as_arrays(pre_prob, interactions, np.zeros((len(pre_prob), 0)), y_true)
    negative = y == 0
    if not np.any(negative):
        return MetricResult(0.0, np.zeros(I.shape[1]), {"metric": "FPR"})
    return MetricResult(float(v[negative].mean()), I[negative].mean(axis=0), {"metric": "FPR"})


def metric_suite(values, interactions, y_true, sensitive_data, sensitive_indices, value_ranges,
                 cfvr=None, empty_rule="skip"):
    """Compute the eight primary FairDrift metric interaction vectors.

    ``cfvr`` is optional and should be ``(low_values, high_values,
    low_interactions, high_interactions)`` when the caller has selected its
    counterfactual pairs.
    """
    out = {
        "accuracy_down": decompose_accuracy(values, interactions, y_true),
        "recall_down": decompose_recall(values, interactions, y_true),
        "FPR": decompose_fpr(values, interactions, y_true),
        "SPD": decompose_spd(values, interactions, sensitive_data, sensitive_indices, value_ranges),
        "EOD": decompose_eod(values, interactions, y_true, sensitive_data, sensitive_indices, value_ranges),
        "PED": decompose_ped(values, interactions, y_true, sensitive_data, sensitive_indices, value_ranges),
        "AOD": decompose_aod(values, interactions, y_true, sensitive_data, sensitive_indices, value_ranges, empty_rule),
    }
    if cfvr is not None:
        out["CFVR"] = decompose_cfvr(*cfvr)
    return out
