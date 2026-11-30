"""Drift-vector statistics and channel/order bookkeeping."""

from __future__ import annotations

import numpy as np

CHANNELS = ("EMPTY", "IOISA", "MIXED", "AFREE")
RATIO_ZERO_ATOL = 1e-12


def channel_masks(n: int, sensitive_indices):
    A = set(sensitive_indices)
    masks = {k: np.zeros(2**n, dtype=bool) for k in CHANNELS}
    for c in range(2**n):
        members = {j for j in range(n) if (c >> (n - 1 - j)) & 1}
        if not members:
            key = "EMPTY"
        elif members <= A:
            key = "IOISA"
        elif members & A:
            key = "MIXED"
        else:
            key = "AFREE"
        masks[key][c] = True
    return masks


def channel_sums(vector, n: int, sensitive_indices):
    d = np.asarray(vector, dtype=np.float64).reshape(-1)
    if len(d) != 2**n:
        raise ValueError("vector length does not match n")
    return {name: float(d[mask].sum()) for name, mask in channel_masks(n, sensitive_indices).items()}


def order_profile(vector, n: int):
    d = np.asarray(vector, dtype=np.float64).reshape(-1)
    return {k: float(np.abs(d[[c.bit_count() == k for c in range(2**n)]]).sum()) for k in range(n + 1)}


def gini(values):
    x = np.sort(np.abs(np.asarray(values, dtype=np.float64).reshape(-1)))
    if x.size == 0 or abs(x.sum()) < RATIO_ZERO_ATOL:
        return float("nan")
    return float((2 * np.arange(1, x.size + 1) - x.size - 1).dot(x) / (x.size * x.sum()))


def cancellation_ratio(vector):
    d = np.asarray(vector, dtype=np.float64).reshape(-1)
    denom = float(np.abs(d).sum())
    return float("nan") if abs(denom) < RATIO_ZERO_ATOL else 1.0 - abs(float(d.sum())) / denom


def mechanism_consistency(reference, compressed):
    a, b = np.asarray(reference, dtype=np.float64).reshape(-1), np.asarray(compressed, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:  # Preserve the registered MC zero-vector convention.
        return 0.0
    return float(np.dot(a, b) / (na * nb)) if abs(na * nb) >= RATIO_ZERO_ATOL else float("nan")


def drift_statistics(vector, n: int, sensitive_indices):
    d = np.asarray(vector, dtype=np.float64).reshape(-1)
    absd = np.abs(d)
    denom = float(absd.sum())
    defined = abs(denom) >= RATIO_ZERO_ATOL
    weights = absd / denom if defined else np.full_like(absd, np.nan)
    channels=channel_sums(d,n,sensitive_indices)
    channel_l1=float(sum(abs(x) for x in channels.values()))
    return {
        "delta": float(d.sum()),
        "l1": denom,
        "l2": float(np.linalg.norm(d)),
        "cancellation_ratio": cancellation_ratio(d),
        "gini": gini(d),
        "mean_order": float(sum(c.bit_count() * weights[c] for c in range(len(d)))),
        "channels": channels,
        "channel_cancellation_ratio": 1.0-abs(float(d.sum()))/channel_l1 if abs(channel_l1) >= RATIO_ZERO_ATOL else float('nan'),
        "topk_share": {k:float(np.sort(absd)[-min(k,len(d)):].sum()/denom) if defined else float('nan') for k in (1,5,10,20)},
        "order_profile": order_profile(d, n),
    }


def mechanism_decomposition(reference, compressed):
    """Compute MCon/Contrib and the orthogonal amplification/novelty split."""
    a=np.asarray(reference,dtype=np.float64).reshape(-1)
    b=np.asarray(compressed,dtype=np.float64).reshape(-1)
    if a.shape!=b.shape: raise ValueError('metric vector shapes differ')
    d=b-a; na=float(np.linalg.norm(a)); nb=float(np.linalg.norm(b)); nd=float(np.linalg.norm(d))
    contrib=(np.zeros_like(a) if na==0 or nb==0 else
             a*b/(na*nb) if abs(na*nb) >= RATIO_ZERO_ATOL else np.full_like(a, np.nan))
    beta=float(np.dot(d,a)/(na*na)) if abs(na*na) >= RATIO_ZERO_ATOL else float('nan')
    residual=d-beta*a if np.isfinite(beta) else d.copy()
    return {'mechanism_consistency':float(contrib.sum()),'contributions':contrib,'beta':beta,
            'novelty':float(np.linalg.norm(residual)/nd) if abs(nd) >= RATIO_ZERO_ATOL else float('nan'),'residual':residual,
            'norm_reference':na,'norm_variant':nb,'norm_drift':nd}


def compatibility_matrix(metric_vectors):
    """Return same-model MC metric compatibility matrix and named pair means."""
    names=list(metric_vectors); vec=[np.asarray(metric_vectors[k],dtype=float) for k in names]
    mat=np.array([[mechanism_consistency(a,b) for b in vec] for a in vec])
    gf={'SPD','EOD','PED','AOD'}; individual={'CFVR','GIFVR'}; utility={'accuracy_down','recall_down','FPR'}
    buckets={k:[] for k in ('GF-U','IF-U','GF-IF','GF-GF','U-U','IF-IF','ALL')}
    for i,name in enumerate(names):
        for j in range(i+1,len(names)):
            other=names[j]; value=float(mat[i,j]); buckets['ALL'].append(value)
            if name in gf and other in gf:key='GF-GF'
            elif name in utility and other in utility:key='U-U'
            elif name in individual and other in individual:key='IF-IF'
            elif (name in gf and other in utility) or (other in gf and name in utility):key='GF-U'
            elif (name in individual and other in utility) or (other in individual and name in utility):key='IF-U'
            elif (name in individual and other in gf) or (other in individual and name in gf):key='GF-IF'
            else:continue
            buckets[key].append(value)
    return {'names':names,'matrix':mat,'pair_means':{k:float(np.mean(v)) if v else float('nan') for k,v in buckets.items()}}
