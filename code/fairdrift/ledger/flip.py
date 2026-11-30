"""Exact four-channel Shapley attribution of full-input decision flips."""
from __future__ import annotations
import math
import numpy as np
from fairdrift.harsanyi.core import harsanyi
from .drift import CHANNELS,channel_masks


def flip_channel_attribution(reference_L,variant_L,n,sensitive_indices):
    a=np.asarray(reference_L,dtype=np.float64); b=np.asarray(variant_L,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2**n:
        raise ValueError('L tables must share [samples, 2**n] shape')
    delta=harsanyi(b)-harsanyi(a)
    masks=channel_masks(n,sensitive_indices)
    channels=np.stack([delta[:,masks[k]].sum(1) for k in CHANNELS],axis=1)
    base=a[:,-1]; original=base>0
    flips=original!=(b[:,-1]>0)
    if not np.allclose(channels.sum(1),b[:,-1]-base,atol=1e-9,rtol=0):
        raise ArithmeticError('channel reconstruction failed the L ledger')
    game=np.empty((len(a),16),dtype=np.float64)
    for subset in range(16):
        chosen=[j for j in range(4) if subset&(1<<j)]
        shift=channels[:,chosen].sum(1) if chosen else np.zeros(len(a))
        game[:,subset]=((base+shift>0)!=original).astype(float)
    # Use the observed endpoint at the full subset to avoid roundoff moving
    # an exactly zero model logit across the strict decision threshold.
    game[:,-1]=flips.astype(float)
    shapley=np.zeros((len(a),4))
    for j in range(4):
        for subset in range(16):
            if subset&(1<<j):continue
            k=subset.bit_count(); weight=math.factorial(k)*math.factorial(3-k)/math.factorial(4)
            shapley[:,j]+=weight*(game[:,subset|(1<<j)]-game[:,subset])
    if np.max(np.abs(shapley.sum(1)-flips))>1e-12:
        raise AssertionError('flip attribution failed efficiency')
    return {'channels':channels,'shapley':shapley,'flip':flips,'game':game,'delta_interactions':delta}
