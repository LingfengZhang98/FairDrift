import numpy as np

from fairdrift.harsanyi.core import harsanyi
from fairdrift.metrics.continuous import (
    decompose_aod, decompose_accuracy, decompose_cfvr, decompose_eod,
    decompose_fpr, decompose_ped, decompose_recall, decompose_spd,
)


def test_pair_ledger_identity_for_all_primary_metrics():
    rng = np.random.default_rng(22)
    count, n = 80, 3
    ref_u = rng.random((count, 2**n)); var_u = rng.random((count, 2**n))
    ref_I, var_I = harsanyi(ref_u), harsanyi(var_u)
    A = rng.integers(0, 2, size=(count, n)); y = rng.integers(0, 2, size=count)
    ranges = np.array([[0, 1]] * n)
    def all_metrics(u, I):
        return {
            "accuracy_down": decompose_accuracy(u[:, -1], I, y),
            "recall_down": decompose_recall(u[:, -1], I, y),
            "FPR": decompose_fpr(u[:, -1], I, y),
            "SPD": decompose_spd(u[:, -1], I, A, [0, 1, 2], ranges),
            "EOD": decompose_eod(u[:, -1], I, y, A, [0, 1, 2], ranges),
            "PED": decompose_ped(u[:, -1], I, y, A, [0, 1, 2], ranges),
            "AOD": decompose_aod(u[:, -1], I, y, A, [0, 1, 2], ranges),
        }
    r, v = all_metrics(ref_u, ref_I), all_metrics(var_u, var_I)
    for name in r:
        delta = v[name].value - r[name].value
        D = v[name].vector - r[name].vector
        assert abs(delta - D.sum()) < 1e-12, name
    # CFVR has the same exact identity for an explicitly selected pair.
    rcf = decompose_cfvr(ref_u[:20, -1], ref_u[20:40, -1], ref_I[:20], ref_I[20:40])
    vcf = decompose_cfvr(var_u[:20, -1], var_u[20:40, -1], var_I[:20], var_I[20:40])
    assert abs((vcf.value - rcf.value) - (vcf.vector - rcf.vector).sum()) < 1e-12
