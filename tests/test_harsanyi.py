import numpy as np

from fairdrift.harsanyi.core import brute_force_harsanyi, harsanyi, inverse_harsanyi
from third_party.mc_ref import get_reward2Iand_mat


def test_mobius_roundtrip_and_mc_matrix():
    rng = np.random.default_rng(123)
    for n in range(1, 7):
        u = rng.normal(size=(4, 2**n))
        got = harsanyi(u)
        expected = u @ get_reward2Iand_mat(n).T
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(got, brute_force_harsanyi(u), atol=1e-12, rtol=0)
        np.testing.assert_allclose(inverse_harsanyi(got), u, atol=1e-12, rtol=0)


def test_efficiency():
    u = np.random.default_rng(4).normal(size=(10, 32))
    np.testing.assert_allclose(harsanyi(u).sum(axis=-1), u[:, -1], atol=1e-12)
