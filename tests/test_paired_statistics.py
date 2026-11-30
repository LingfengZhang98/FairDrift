import numpy as np
import pytest
from fairdrift.stats.paired import mcnemar_exact, adjust_pvalues


def test_exact_mcnemar_includes_both_tails_and_no_discordance():
    y = np.ones(12, dtype=int)
    ref = np.ones(12, dtype=int)
    var = np.r_[np.zeros(10, dtype=int), np.ones(2, dtype=int)]
    result = mcnemar_exact(ref, var, y)
    assert result["p_exact_two_sided"] == pytest.approx(2/1024)
    assert result["flip_rate"] == pytest.approx(10/12)
    assert mcnemar_exact(ref, ref, y)["p_exact_two_sided"] == 1
    assert mcnemar_exact(var, ref, y)["p_exact_two_sided"] == result["p_exact_two_sided"]


def test_adjustments_restore_input_order_and_are_monotone():
    p = np.array([.04, .001, .03, .2])
    np.testing.assert_allclose(adjust_pvalues(p, "holm"), [.09, .004, .09, .2])
    np.testing.assert_allclose(adjust_pvalues(p, "bh"), [.04*4/3, .004, .04*4/3, .2])
    with pytest.raises(ValueError):
        adjust_pvalues([np.nan])
