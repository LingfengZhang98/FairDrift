"""Game-theoretic unit tests for FairDrift v5:
  - Proposition 1: 3-Route, 4-Prompt Route Ledger & Symmetric Midpoint Identity
  - Proposition 2: Swap-Test Blind Spot (CFVR Proxy == 0)
  - Theorem 1: Noise-Controlled Pair Ledger (code ID `cfhl`), axiomatic uniqueness,
    exact rational variances (non-empty 31391/630 sigma^2 = 49.83; total 32021/630 = 50.83;
    Joint 151/2646 = 0.0571), and Dual Representation (<1e-14)
  - Flip-Shapley exact 4-player credit conservation (strictly phi_r(x) := 0 on non-flips)
    on live COMPAS Q3_K_M raw `.npz` arrays
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import fd_ledger_lib as fdl
from fairdrift.harsanyi.core import harsanyi, inverse_harsanyi


def test_prop1_route_ledger_and_symmetric_midpoint_invariance():
    rng = np.random.default_rng(42)
    n_rec, n = 48, 6
    M = 1 << n
    y = rng.integers(0, 2, size=n_rec)
    sens = np.column_stack([
        rng.integers(0, 2, size=n_rec),
        rng.integers(0, 3, size=n_rec),
        rng.integers(0, 2, size=n_rec),
    ])
    L0 = rng.normal(0.0, 1.5, size=(n_rec, M))
    L1 = L0 + rng.normal(0.0, 0.35, size=(n_rec, M))

    f0, f1 = fdl.transform_pair_scales(L0, L1, "L_std")
    I0, I1 = harsanyi(f0), harsanyi(f1)
    w0, _ = fdl.subgroup_contrast_weights(f0[:, -1], y, sens, "compas", "SPD")
    w1, _ = fdl.subgroup_contrast_weights(f1[:, -1], y, sens, "compas", "SPD")
    d_own = w1 @ I1 - w0 @ I0
    d_beh = (0.5 * (w0 + w1)) @ (I1 - I0)
    d_sw = (w1 - w0) @ (0.5 * (I0 + I1))
    np.testing.assert_allclose(d_own, d_beh + d_sw, atol=1e-12)
    np.testing.assert_allclose(d_own.sum(), (w1 @ f1[:, -1]) - (w0 @ f0[:, -1]), atol=1e-12)

    info = fdl.coalition_info("compas")
    c0, cA, cT, cN = info["four_cids"]["EMPTY"], info["four_cids"]["A"], info["four_cids"]["N_minus_A"], info["four_cids"]["N"]
    u_beh = (0.5 * (w0 + w1)) @ (f1 - f0)
    assert abs((u_beh[cA] - u_beh[c0]) - float(d_beh[info["channel_masks"]["IOISA"]].sum())) < 1e-12
    assert abs((u_beh[cT] - u_beh[c0]) - float(d_beh[info["channel_masks"]["AFREE"]].sum())) < 1e-12
    assert abs((u_beh[cN] - u_beh[cA] - u_beh[cT] + u_beh[c0]) - float(d_beh[info["channel_masks"]["MIXED"]].sum())) < 1e-12

    f0s, f1s = fdl.transform_pair_scales(L0, L0 + 1.75, "L_std")
    w0s, _ = fdl.subgroup_contrast_weights(f0s[:, -1], y, sens, "compas", "SPD")
    w1s, _ = fdl.subgroup_contrast_weights(f1s[:, -1], y, sens, "compas", "SPD")
    np.testing.assert_allclose(w1s @ harsanyi(f1s) - w0s @ harsanyi(f0s), 0.0, atol=1e-12)

    a = 1.3
    f0a, f1a = fdl.transform_pair_scales(L0, a * L0 + 0.4, "L_std")
    w0a, _ = fdl.subgroup_contrast_weights(f0a[:, -1], y, sens, "compas", "SPD")
    w1a, _ = fdl.subgroup_contrast_weights(f1a[:, -1], y, sens, "compas", "SPD")
    np.testing.assert_allclose(w1a @ harsanyi(f1a) - w0a @ harsanyi(f0a), (a - 1.0) * (w0a @ harsanyi(f0a)), atol=1e-12)


def test_prop2_empty_coalition_and_swap_blindspot():
    rng = np.random.default_rng(7)
    n_rec, n = 40, 6
    M = 1 << n
    y = rng.integers(0, 2, size=n_rec)
    sens = np.column_stack([rng.integers(0, 2, size=n_rec), rng.integers(0, 3, size=n_rec), rng.integers(0, 2, size=n_rec)])
    L0 = rng.normal(0.0, 1.0, size=(n_rec, M))
    L1 = L0 + rng.normal(0.0, 0.4, size=(n_rec, M))
    L0[:, 0], L1[:, 0] = -0.8, 0.6
    f0, f1 = fdl.transform_pair_scales(L0, L1, "v")
    I0, I1 = harsanyi(f0), harsanyi(f1)
    for m in ("SPD", "PED", "EOD", "AOD"):
        w0, _ = fdl.subgroup_contrast_weights(f0[:, -1], y, sens, "compas", m)
        w1, _ = fdl.subgroup_contrast_weights(f1[:, -1], y, sens, "compas", m)
        assert abs(float((w1 @ I1 - w0 @ I0)[0])) < 1e-13

    info = fdl.coalition_info("compas")
    proxy_mask = info["channel_masks"]["AFREE"]
    P_pair, _, pl_ch = fdl.projection_operators("compas")["cfhl"]
    proxy_pl_idx = [i for i, ch in enumerate(pl_ch) if ch == "AFREE"]
    P_persons, Z_copies = 10, 4
    F0 = rng.normal(size=(P_persons, Z_copies, M))
    F1 = rng.normal(size=(P_persons, Z_copies, M))
    for c in range(M):
        if info["channels"][c] in ("EMPTY", "AFREE"):
            F0[:, :, c] = F0[:, 0:1, c]
            F1[:, :, c] = F1[:, 0:1, c]
    I0_cf = harsanyi(F0.reshape(-1, M)).reshape(P_persons, Z_copies, M)
    I1_cf = harsanyi(F1.reshape(-1, M)).reshape(P_persons, Z_copies, M)
    hi0, lo0 = np.argmax(F0[:, :, -1], axis=1), np.argmin(F0[:, :, -1], axis=1)
    hi1, lo1 = np.argmax(F1[:, :, -1], axis=1), np.argmin(F1[:, :, -1], axis=1)
    ar = np.arange(P_persons)
    d_cfvr = np.mean((I1_cf[ar, hi1] - I1_cf[ar, lo1]) - (I0_cf[ar, hi0] - I0_cf[ar, lo0]), axis=0)
    np.testing.assert_allclose(d_cfvr[proxy_mask], 0.0, atol=1e-13)
    np.testing.assert_allclose((P_pair @ d_cfvr)[proxy_pl_idx], 0.0, atol=1e-13)


def test_theorem1_pair_ledger_exact_variances_and_dual_representation():
    def v_sh(k: int) -> Fraction:
        return sum(Fraction(2, k * k * math.comb(k - 1, r)) for r in range(k))

    assert v_sh(3) == Fraction(5, 9)
    assert v_sh(7) == Fraction(151, 1470)
    assert v_sh(3) * v_sh(7) == Fraction(151, 2646)
    assert 4 * v_sh(7) == Fraction(302, 735)
    trace_10 = Fraction(27) + Fraction(14) + 21 * (4 * v_sh(7)) + 21 * (v_sh(3) * v_sh(7))
    trace_10_nonempty = trace_10 - Fraction(1)
    assert trace_10 == Fraction(32021, 630)
    assert trace_10_nonempty == Fraction(31391, 630)
    assert round(float(Fraction(59049) / trace_10), 1) == 1161.8
    assert round(float(Fraction(59048) / trace_10_nonempty), 1) == 1185.1
    assert round(float(Fraction(512) / (v_sh(3) * v_sh(7))), 1) == 8971.9

    for ds in ("adult", "compas"):
        info = fdl.coalition_info(ds)
        n, M_sz = info["n"], info["M"]
        P_pair, labels, _ = fdl.projection_operators(ds)["cfhl"]
        np.testing.assert_allclose(P_pair.sum(axis=0), 1.0, atol=1e-14)
        Mob = np.zeros((M_sz, M_sz), dtype=np.float64)
        for c in range(M_sz):
            kc = c.bit_count()
            s = c
            while True:
                Mob[c, s] = -1.0 if ((kc - s.bit_count()) & 1) else 1.0
                if s == 0:
                    break
                s = (s - 1) & c
        A_p, T_p = list(info["sensitive"]), list(info["task"])
        n_a, n_t = len(A_p), len(T_p)
        W_dual = np.zeros((len(labels), M_sz), dtype=np.float64)
        bit = {j: (1 << (n - 1 - j)) for j in range(n)}
        W_dual[0, 0] = 1.0
        for row_i, lbl in enumerate(labels[1:], start=1):
            if lbl.startswith("IOISA:"):
                cid = info["names"].index(lbl.split(":", 1)[1])
                W_dual[row_i] = Mob[cid]
            elif lbl.startswith("AFREE:") and "*" not in lbl:
                j = info["players"].index(lbl.split(":", 1)[1])
                W_dual[row_i, bit[j]] = 1.0
                W_dual[row_i, 0] = -1.0
            elif lbl.startswith("AFREE:") and "*" in lbl:
                p1, p2 = lbl.split(":", 1)[1].split("*")
                j1, j2 = info["players"].index(p1), info["players"].index(p2)
                rem = [t for t in T_p if t not in (j1, j2)]
                for r_len in range(len(rem) + 1):
                    w = 2.0 / (n_t * math.comb(n_t - 1, r_len))
                    for sub in combinations(rem, r_len):
                        s_mask = sum(bit[t] for t in sub)
                        W_dual[row_i, s_mask | bit[j1] | bit[j2]] += w
                        W_dual[row_i, s_mask | bit[j1]] -= w
                        W_dual[row_i, s_mask | bit[j2]] -= w
                        W_dual[row_i, s_mask] += w
            elif lbl.startswith("MIXED:"):
                pa, pt = lbl.split(":", 1)[1].split("*")
                ja, jt = info["players"].index(pa), info["players"].index(pt)
                rem_a = [a for a in A_p if a != ja]
                rem_t = [t for t in T_p if t != jt]
                for ra in range(len(rem_a) + 1):
                    wa = 1.0 / (n_a * math.comb(n_a - 1, ra))
                    for sub_a in combinations(rem_a, ra):
                        ma = sum(bit[a] for a in sub_a)
                        for rt in range(len(rem_t) + 1):
                            wt = 1.0 / (n_t * math.comb(n_t - 1, rt))
                            for sub_t in combinations(rem_t, rt):
                                s_mask = ma | sum(bit[t] for t in sub_t)
                                w = wa * wt
                                W_dual[row_i, s_mask | bit[ja] | bit[jt]] += w
                                W_dual[row_i, s_mask | bit[ja]] -= w
                                W_dual[row_i, s_mask | bit[jt]] -= w
                                W_dual[row_i, s_mask] += w
        assert float(np.max(np.abs((P_pair @ Mob) - W_dual))) < 1e-14
        row_vars = np.sum((P_pair @ Mob) ** 2, axis=1)
        assert float(row_vars.max()) <= 8.0 + 1e-12
        if ds == "adult":
            assert abs(float(row_vars.sum()) - float(trace_10)) < 1e-10
            assert abs(float(row_vars[1:].sum()) - float(trace_10_nonempty)) < 1e-10
    assert 1 + 10 + math.comb(10, 2) + 3 == 59
    assert 1 + 20 + math.comb(20, 2) + 3 == 214


def test_live_compas_q3_k_m_route_pair_and_flip_shapley():
    root = Path(__file__).resolve().parents[1]
    sdir = root / "data" / "sample_npz"
    if not (sdir / "sample_index.json").is_file():
        pytest.skip("Sample npz directory not present")
    idx = json.loads((sdir / "sample_index.json").read_text(encoding="utf-8"))
    q3 = idx["q3_k_m_compas_full"]
    ref_d = np.load(sdir / q3["ref_filename"], allow_pickle=False)
    var_d = np.load(sdir / q3["var_filename"], allow_pickle=False)
    La, Lb = ref_d["L"].astype(np.float64), var_d["L"].astype(np.float64)
    y, sens = ref_d["labels"], ref_d["sensitive"]
    assert La.shape == Lb.shape == (2165, 64)

    va = 1.0 / (1.0 + np.exp(-La))
    vb = 1.0 / (1.0 + np.exp(-Lb))
    Ia, Ib = harsanyi(va), harsanyi(vb)
    assert float(np.max(np.abs(inverse_harsanyi(Ia) - va))) < 1e-13

    wa, _ = fdl.subgroup_contrast_weights(va[:, -1], y, sens, "compas", "SPD")
    wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], y, sens, "compas", "SPD")
    np.testing.assert_allclose(wa, wb)
    d_beh = (0.5 * (wa + wb)) @ (Ib - Ia)
    info = fdl.coalition_info("compas")
    assert abs(float(d_beh[info["channel_masks"]["IOISA"]].sum()) - 0.107947638675) < 1e-9
    assert abs(float(d_beh[info["channel_masks"]["AFREE"]].sum()) - (-0.088348629369)) < 1e-9
    assert abs(float(d_beh[info["channel_masks"]["MIXED"]].sum()) - (-0.052300217882)) < 1e-9
    assert abs(float(d_beh.sum()) - (-0.032701208576)) < 1e-9

    P_pair, _, _ = fdl.projection_operators("compas")["cfhl"]
    assert abs(float((P_pair @ d_beh).sum()) - float(d_beh.sum())) < 1e-13

    # Exact 4-player Flip-Shapley gated strictly to phi_r(x) := 0 for non-flipped records
    dI_L = harsanyi(Lb - La)
    chs = ("EMPTY", "IOISA", "MIXED", "AFREE")
    d_ch = np.column_stack([dI_L[:, info["channel_masks"][ch]].sum(axis=1) for ch in chs])
    L0 = La[:, -1]
    flips = ((Lb[:, -1] > 0) != (L0 > 0)).astype(np.float64)
    phi = np.zeros((len(L0), 4), dtype=np.float64)
    f_idx = np.where(flips > 0.5)[0]
    L0_f, d_ch_f = L0[f_idx], d_ch[f_idx]
    phi_f = np.zeros((len(f_idx), 4), dtype=np.float64)
    for mask in range(16):
        k = mask.bit_count()
        add_s = sum((d_ch_f[:, j] for j in range(4) if (mask >> j) & 1), np.zeros(len(L0_f)))
        h_s = ((L0_f + add_s > 0) != (L0_f > 0)).astype(np.float64)
        for j in range(4):
            if not ((mask >> j) & 1):
                w = math.factorial(k) * math.factorial(3 - k) / 24.0
                h_sj = ((L0_f + add_s + d_ch_f[:, j] > 0) != (L0_f > 0)).astype(np.float64)
                phi_f[:, j] += w * (h_sj - h_s)
    phi[f_idx] = phi_f
    np.testing.assert_allclose(phi.sum(axis=1), flips, atol=1e-14)
    assert float(np.max(np.abs(phi[flips < 0.5]))) == 0.0
    assert int(flips.sum()) == 109
