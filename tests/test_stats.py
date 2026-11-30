import numpy as np

from fairdrift.stats.bootstrap import paired_stratified_bootstrap, percentile_ci


def test_paired_stratified_bootstrap_preserves_strata_sizes():
    ref = np.arange(12.0); var = ref + 1; y = np.array([0, 1] * 6); g = np.array([[0], [1]] * 6)
    def stat(a, b, yy, gg):
        assert len(a) == 12 and sum(yy == 0) == 6 and sum(yy == 1) == 6
        return float(np.mean(b - a))
    samples = paired_stratified_bootstrap(ref, var, y, g, stat, B=20, seed=1)
    np.testing.assert_allclose(samples, 1.0)
    assert percentile_ci(samples) == (1.0, 1.0)
