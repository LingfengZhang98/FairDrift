#!/usr/bin/env python3
r"""Core game-theoretic ledger & statistical utilities for FairDrift v5.
Note: the Pair Ledger projection operator uses internal code identifier `cfhl`
(Direct = IOISA, Proxy = AFREE, Joint = MIXED, Base = EMPTY).

Provides:
1. Unified read-only access to multi-wave offline logit archives (configurable via FAIRDRIFT_KITS_ROOT).
2. Fast float64 Harsanyi (Möbius) transform, inverse transform, and coalition metadata.
3. Metric decompositions across scales:
   - `L`: raw log-odds
   - `L_std`: reference-SD standardized log-odds (L / SD(L_ref(N)))
   - `v`: uncalibrated sigmoid probability
   - `v_cal_empty`: empty-prompt prior calibrated probability sigma(L' - dL(empty))
   - `v_cal_rate`: full-input mean-probability calibrated sigma(L' - tau*)
   - `v_cal_level`: per-coalition mean-logit calibrated sigma(L'(S) - E[dL(S)]) (pure differential v-drift)
   - `d`: binary decision 1[L > 0]
   - `d_cal_rate`: base-rate matched binary decision 1[L' > tau_d*]
4. Exact Contrast-Switching Decompositions:
   - Own-extrema: C_{f'}(w_{f'}) - C_f(w_f)
   - Reference-anchored: [C_{f'}(w_f) - C_f(w_f)] + [C_{f'}(w_{f'}) - C_{f'}(w_f)]
   - Variant-anchored: [C_{f'}(w_{f'}) - C_f(w_{f'})] - [C_f(w_f) - C_f(w_{f'})]
   - Symmetric Midpoint (Two-Player Shapley): dC(w_bar) + C_bar(dw), where dC(w_bar) satisfies
     strict zero-perturbation faithfulness and anti-symmetry!
5. Noise-controlled projections of the 2^n Harsanyi Ledger:
   - Pure Low-Order Harsanyi (|C| <= 2 or <= 3)
   - Möbius-variance whitened Harsanyi: 2^{-|C|/2} * D(C)
   - Global Order-2 Shapley-Taylor: T^{(2)}(C)
   - Channel-Factorized Harsanyi Ledger (CFHL): exact 7 IOISA dividends + Order-2 AFREE Shapley-Taylor
     + |A|x|N\A| Bi-Shapley MIXED cross-interactions B_MIXED(a, t), preserving all 4 channels and Prop. 2!
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
_KITS_ENV = os.environ.get("FAIRDRIFT_KITS_ROOT")
_KITS_ROOT = Path(_KITS_ENV).resolve() if _KITS_ENV else (ROOT / "raw_kits")
FROZEN_KIT_DIR = _KITS_ROOT / "wave1_core"
R1_KIT_DIR = _KITS_ROOT / "wave2_multifamily"
FROZEN_TABLES_DIR = ROOT / "data" / "derived_tables"
R1_TABLES_DIR = ROOT / "data" / "derived_tables"
SCRIPTS_OUT_DIR = ROOT / "outputs_reproduced"

DATASETS = {
    "adult": {
        "n": 10,
        "players": (
            "age", "workclass", "education", "marital-status", "occupation",
            "relationship", "race", "sex", "capital-gain", "hours-per-week",
        ),
        "sensitive": [0, 6, 7],
        "ranges": [[0, 1], [0, 1], [0, 1]],
    },
    "compas": {
        "n": 6,
        "players": (
            "sex", "age", "race", "decile_score", "priors_count", "c_charge_degree",
        ),
        "sensitive": [0, 1, 2],
        "ranges": [[0, 1], [0, 2], [0, 1]],
    },
    "acs": {
        "n": 10,
        "players": (
            "AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P",
        ),
        "sensitive": [0, 8, 9],
        "ranges": [[0, 1], [0, 1], [0, 1]],
    },
}

ROW_FIELDS = (
    "sample_index", "labels", "sensitive", "design_weight",
    "base_sample_index", "base_sample_position", "cf_group_id",
    "cf_subgroup", "is_original_copy",
)

GROUP_METRICS = ("SPD", "EOD", "PED", "AOD")
UTILITY_METRICS = ("accuracy_down", "recall_down", "FPR")
ALL_PRIMARY_METRICS = ("accuracy_down", "recall_down", "FPR", "SPD", "EOD", "PED", "AOD")


def sigmoid(L: np.ndarray) -> np.ndarray:
    arr = np.asarray(L, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    e = np.exp(arr[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def harsanyi(u: np.ndarray) -> np.ndarray:
    """Fast float64 Möbius transform along the last axis (MC bit ordering: player 0 = MSB)."""
    arr = np.asarray(u, dtype=np.float64)
    m = arr.shape[-1]
    n = m.bit_length() - 1
    if (1 << n) != m:
        raise ValueError(f"Last axis {m} is not a power of 2")
    out = arr.copy()
    for b in range(n):
        view = out.reshape(*out.shape[:-1], 1 << (n - b - 1), 2, 1 << b)
        view[..., 1, :] -= view[..., 0, :]
    return out


def inverse_harsanyi(I: np.ndarray) -> np.ndarray:
    arr = np.asarray(I, dtype=np.float64)
    m = arr.shape[-1]
    n = m.bit_length() - 1
    out = arr.copy()
    for b in range(n):
        view = out.reshape(*out.shape[:-1], 1 << (n - b - 1), 2, 1 << b)
        view[..., 1, :] += view[..., 0, :]
    return out


@lru_cache(maxsize=16)
def coalition_info(dataset: str):
    cfg = DATASETS[dataset]
    n = cfg["n"]
    players = cfg["players"]
    sens = set(cfg["sensitive"])
    task = [j for j in range(n) if j not in sens]
    M = 1 << n
    orders = np.array([c.bit_count() for c in range(M)], dtype=np.int64)
    members = [tuple(j for j in range(n) if (c >> (n - 1 - j)) & 1) for c in range(M)]
    names = ["EMPTY" if not mem else "+".join(players[j] for j in mem) for mem in members]
    channels = []
    for mem in members:
        s_mem = set(mem)
        if not s_mem:
            channels.append("EMPTY")
        elif s_mem <= sens:
            channels.append("IOISA")
        elif s_mem & sens:
            channels.append("MIXED")
        else:
            channels.append("AFREE")
    channel_masks = {
        ch: np.array([c == ch for c in channels], dtype=bool)
        for ch in ("EMPTY", "IOISA", "MIXED", "AFREE")
    }
    a_cid = sum(1 << (n - 1 - j) for j in sens)
    full_cid = M - 1
    four_cids = {"EMPTY": 0, "A": a_cid, "N_minus_A": full_cid ^ a_cid, "N": full_cid}
    return {
        "n": n,
        "M": M,
        "players": players,
        "sensitive": tuple(cfg["sensitive"]),
        "task": tuple(task),
        "orders": orders,
        "members": members,
        "names": names,
        "channels": channels,
        "channel_masks": channel_masks,
        "four_cids": four_cids,
    }


@lru_cache(maxsize=16)
def projection_operators(dataset: str):
    """Build exact linear projection matrices P @ I_vec for:
    1. Shapley values phi (n + 1 entries: EMPTY + n players)
    2. Global Order-2 Shapley-Taylor T^{(2)} (1 + n + n*(n-1)/2 entries)
    3. Channel-Factorized Harsanyi Ledger (CFHL):
       - EMPTY: 1 entry (c=0)
       - IOISA: 2^|A| - 1 = 7 exact Harsanyi dividends
       - AFREE: |T| (order 1) + |T|(|T|-1)/2 (order-2 Shapley-Taylor within N\\A)
       - MIXED: |A| * |N\\A| Bi-Shapley cross-interactions B_MIXED(a, t)
    All satisfy sum(P @ I) == sum(I) == m(N) identically!
    """
    info = coalition_info(dataset)
    n, M = info["n"], info["M"]
    sens = list(info["sensitive"])
    task = list(info["task"])
    sens_set = set(sens)
    members = info["members"]

    # 1. Shapley (EMPTY + n players)
    P_shap = np.zeros((1 + n, M), dtype=np.float64)
    P_shap[0, 0] = 1.0
    shap_labels = ["EMPTY"] + [info["players"][j] for j in range(n)]
    for c, mem in enumerate(members):
        if mem:
            w = 1.0 / len(mem)
            for j in mem:
                P_shap[1 + j, c] = w

    # 2. Global Order-2 Shapley-Taylor
    st_labels = ["EMPTY"] + [info["players"][j] for j in range(n)]
    pair_idx = {}
    for idx_i in range(n):
        for idx_j in range(idx_i + 1, n):
            pair_idx[(idx_i, idx_j)] = len(st_labels)
            st_labels.append(f"{info['players'][idx_i]}*{info['players'][idx_j]}")
    P_st2 = np.zeros((len(st_labels), M), dtype=np.float64)
    P_st2[0, 0] = 1.0
    for c, mem in enumerate(members):
        k = len(mem)
        if k == 1:
            P_st2[1 + mem[0], c] = 1.0
        elif k >= 2:
            w = 2.0 / (k * (k - 1))
            for a_i in range(k):
                for b_i in range(a_i + 1, k):
                    P_st2[pair_idx[(mem[a_i], mem[b_i])], c] = w

    # 3. Channel-Factorized Harsanyi Ledger (CFHL)
    cfhl_labels = ["EMPTY"]
    cfhl_channels = ["EMPTY"]
    ioisa_cids = [c for c in range(M) if info["channels"][c] == "IOISA"]
    ioisa_map = {}
    for c in ioisa_cids:
        ioisa_map[c] = len(cfhl_labels)
        cfhl_labels.append(f"IOISA:{info['names'][c]}")
        cfhl_channels.append("IOISA")

    afree_single_map = {}
    for t in task:
        afree_single_map[t] = len(cfhl_labels)
        cfhl_labels.append(f"AFREE:{info['players'][t]}")
        cfhl_channels.append("AFREE")

    afree_pair_map = {}
    for i_idx in range(len(task)):
        for j_idx in range(i_idx + 1, len(task)):
            t1, t2 = task[i_idx], task[j_idx]
            afree_pair_map[(t1, t2)] = len(cfhl_labels)
            cfhl_labels.append(f"AFREE:{info['players'][t1]}*{info['players'][t2]}")
            cfhl_channels.append("AFREE")

    mixed_pair_map = {}
    for a in sens:
        for t in task:
            mixed_pair_map[(a, t)] = len(cfhl_labels)
            cfhl_labels.append(f"MIXED:{info['players'][a]}*{info['players'][t]}")
            cfhl_channels.append("MIXED")

    P_cfhl = np.zeros((len(cfhl_labels), M), dtype=np.float64)
    P_cfhl[0, 0] = 1.0
    for c, mem in enumerate(members):
        ch = info["channels"][c]
        if ch == "IOISA":
            P_cfhl[ioisa_map[c], c] = 1.0
        elif ch == "AFREE":
            k = len(mem)
            if k == 1:
                P_cfhl[afree_single_map[mem[0]], c] = 1.0
            else:
                w = 2.0 / (k * (k - 1))
                for i_idx in range(k):
                    for j_idx in range(i_idx + 1, k):
                        P_cfhl[afree_pair_map[(mem[i_idx], mem[j_idx])], c] = w
        elif ch == "MIXED":
            s_a = [x for x in mem if x in sens_set]
            s_t = [x for x in mem if x not in sens_set]
            w = 1.0 / (len(s_a) * len(s_t))
            for a in s_a:
                for t in s_t:
                    P_cfhl[mixed_pair_map[(a, t)], c] = w

    # Sanity check: column sums of every projection matrix must equal 1.0!
    assert np.allclose(P_shap.sum(axis=0), 1.0, atol=1e-14)
    assert np.allclose(P_st2.sum(axis=0), 1.0, atol=1e-14)
    assert np.allclose(P_cfhl.sum(axis=0), 1.0, atol=1e-14)

    return {
        "shapley": (P_shap, shap_labels),
        "st2": (P_st2, st_labels),
        "cfhl": (P_cfhl, cfhl_labels, cfhl_channels),
    }


def transform_pair_scales(L_ref: np.ndarray, L_var: np.ndarray, scale: str, weights: np.ndarray | None = None):
    """Map paired (L_ref, L_var) arrays [N_rows, K_coalitions] to target scale."""
    a = np.asarray(L_ref, dtype=np.float64)
    b = np.asarray(L_var, dtype=np.float64)
    if scale == "v":
        return sigmoid(a), sigmoid(b)
    if scale == "L":
        return a, b
    if scale == "L_std":
        sd = float(np.std(a[:, -1]))
        sd = sd if sd > 1e-12 else 1.0
        return a / sd, b / sd
    if scale == "d":
        return (a > 0).astype(np.float64), (b > 0).astype(np.float64)
    if scale == "v_cal_empty":
        # Shift variant log-odds by empty-coalition shift dL(empty)
        d0 = float(np.average(b[:, 0] - a[:, 0], weights=weights))
        return sigmoid(a), sigmoid(b - d0)
    if scale == "v_cal_rate":
        # Shift variant log-odds by scalar tau* matching full-input mean probability E[v(N)]
        target = float(np.average(sigmoid(a[:, -1]), weights=weights))
        def obj(tau):
            return float(np.average(sigmoid(b[:, -1] - tau), weights=weights)) - target
        try:
            tau_star = brentq(obj, -50.0, 50.0, xtol=1e-10)
        except ValueError:
            tau_star = float(np.average(b[:, -1] - a[:, -1], weights=weights))
        return sigmoid(a), sigmoid(b - tau_star)
    if scale == "v_cal_level":
        # Shift each coalition S by E_x[L_var(x,S) - L_ref(x,S)]: isolates pure differential v-drift
        shifts = np.average(b - a, axis=0, weights=weights)
        return sigmoid(a), sigmoid(b - shifts[None, :])
    if scale == "d_cal_rate":
        # Match full-input positive decision rate via quantile threshold
        rate_ref = float(np.average((a[:, -1] > 0).astype(np.float64), weights=weights))
        if 0.0 < rate_ref < 1.0:
            tau_d = float(np.quantile(b[:, -1], 1.0 - rate_ref))
        else:
            tau_d = 0.0
        return (a > 0).astype(np.float64), (b > tau_d).astype(np.float64)
    raise ValueError(f"Unsupported scale: {scale}")


def enumerate_subgroups_cfg(dataset: str):
    cfg = DATASETS[dataset]
    return list(product(*(range(lo, hi + 1) for lo, hi in cfg["ranges"])))


def subgroup_contrast_weights(
    full_vals: np.ndarray,
    labels: np.ndarray,
    sensitive: np.ndarray,
    dataset: str,
    metric: str,
    design_weight: np.ndarray | None = None,
):
    """Return sample-level linear contrast weights w in R^N_rows such that
    metric_value == w @ full_vals and metric_vector == w @ individual_interactions!
    Also returns metadata (g_plus, g_minus).
    """
    N = len(full_vals)
    y = np.asarray(labels).reshape(-1)
    sens = np.asarray(sensitive)
    dw = np.ones(N, dtype=np.float64) if design_weight is None else np.asarray(design_weight, dtype=np.float64)
    subgroups = enumerate_subgroups_cfg(dataset)

    if metric in ("SPD", "EOD", "PED"):
        usable = []
        for g in subgroups:
            mask = np.all(sens == g, axis=1)
            if metric == "EOD":
                mask &= (y == 1)
            elif metric == "PED":
                mask &= (y == 0)
            if np.any(mask):
                w_g = np.zeros(N, dtype=np.float64)
                w_g[mask] = dw[mask] / dw[mask].sum()
                usable.append((g, w_g, float(w_g @ full_vals)))
        if not usable:
            return np.zeros(N, dtype=np.float64), {"g_plus": None, "g_minus": None}
        means = [u[2] for u in usable]
        hi, lo = int(np.argmax(means)), int(np.argmin(means))
        w = usable[hi][1] - usable[lo][1]
        return w, {"g_plus": usable[hi][0], "g_minus": usable[lo][0]}

    if metric == "AOD":
        usable = []
        for g in subgroups:
            base = np.all(sens == g, axis=1)
            m0, m1 = base & (y == 0), base & (y == 1)
            if not np.any(m0) or not np.any(m1):
                continue
            w0 = np.zeros(N, dtype=np.float64)
            w1 = np.zeros(N, dtype=np.float64)
            w0[m0] = dw[m0] / dw[m0].sum()
            w1[m1] = dw[m1] / dw[m1].sum()
            w_sum = w0 + w1
            usable.append((g, w_sum, float(w_sum @ full_vals)))
        if not usable:
            return np.zeros(N, dtype=np.float64), {"g_plus": None, "g_minus": None}
        sums = [u[2] for u in usable]
        hi, lo = int(np.argmax(sums)), int(np.argmin(sums))
        w = 0.5 * (usable[hi][1] - usable[lo][1])
        return w, {"g_plus": usable[hi][0], "g_minus": usable[lo][0]}

    raise ValueError(f"Unsupported group metric: {metric}")


def utility_metric_vector(vals: np.ndarray, interactions: np.ndarray, labels: np.ndarray, metric: str, design_weight=None):
    """Compute utility metric value and interaction vector (MC convention)."""
    y = np.asarray(labels).reshape(-1)
    N = len(y)
    dw = np.ones(N, dtype=np.float64) if design_weight is None else np.asarray(design_weight, dtype=np.float64)
    dw_norm = dw / dw.sum()
    v_full = vals[:, -1]
    if metric == "accuracy_down":
        alpha = float(dw_norm[y == 1].sum())
        w = np.where(y == 1, -dw_norm, dw_norm)
        vec = w @ interactions
        vec = vec.copy()
        vec[0] += alpha
        val = 1.0 - float((dw_norm[y == 1] @ v_full[y == 1]) + (dw_norm[y == 0] @ (1.0 - v_full[y == 0])))
        return val, vec
    if metric == "recall_down":
        pos = y == 1
        w = np.zeros(N, dtype=np.float64)
        w[pos] = -dw[pos] / dw[pos].sum()
        vec = w @ interactions
        vec = vec.copy()
        vec[0] += 1.0
        val = 1.0 - float((-w) @ v_full)
        return val, vec
    if metric == "FPR":
        neg = y == 0
        w = np.zeros(N, dtype=np.float64)
        w[neg] = dw[neg] / dw[neg].sum()
        vec = w @ interactions
        val = float(w @ v_full)
        return val, vec
    raise ValueError(metric)


def cf_cube_from_arrays(values: np.ndarray, arrays: dict, dataset: str) -> np.ndarray:
    """Reshape counterfactual flat array [N_persons * N_copies, K] -> [N_persons, N_copies, K]."""
    cfg = DATASETS[dataset]
    bases = list(dict.fromkeys(map(int, arrays["base_sample_index"])))
    ng = int(np.prod([hi - lo + 1 for lo, hi in cfg["ranges"]]))
    mapping = {
        (int(b), int(g)): i
        for i, (b, g) in enumerate(zip(arrays["base_sample_index"], arrays["cf_group_id"]))
    }
    idx = [mapping[b, g] for b in bases for g in range(ng)]
    return values[idx].reshape(len(bases), ng, values.shape[1])


def cfvr_contrast_weights(cube_full: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given cube_full [P, G] at full input N, return selection weights W [P, G] with
    +1/P at s_hi(x) and -1/P at s_lo(x) (0 if s_hi == s_lo)."""
    P, G = cube_full.shape
    hi = np.argmax(cube_full, axis=1)
    lo = np.argmin(cube_full, axis=1)
    W = np.zeros((P, G), dtype=np.float64)
    rows = np.arange(P)
    W[rows, hi] += 1.0 / P
    W[rows, lo] -= 1.0 / P
    return W, hi, lo


class ReadOnlyCompositeKit:
    """Pure read-only loader over frozen `offline_kit` and R1 `offline_kit_r1`."""

    def __init__(self):
        self.frozen_runs = {
            r["run_key"]: (FROZEN_KIT_DIR, r)
            for r in csv.DictReader(open(FROZEN_KIT_DIR / "runs.csv", encoding="utf-8"))
        }
        self.r1_runs = {
            r["run_key"]: (R1_KIT_DIR, r)
            for r in csv.DictReader(open(R1_KIT_DIR / "runs.csv", encoding="utf-8"))
        }
        self.all_runs = {**self.frozen_runs, **self.r1_runs}

        self.frozen_pairs = list(csv.DictReader(open(FROZEN_KIT_DIR / "pairs.csv", encoding="utf-8")))
        for p in self.frozen_pairs:
            p["sources_list"] = json.loads(p["sources"])
            p["noise_controls_list"] = json.loads(p["noise_controls"])

        self.r1_pairs = list(csv.DictReader(open(R1_KIT_DIR / "pairs.csv", encoding="utf-8")))
        for p in self.r1_pairs:
            p["sources_list"] = json.loads(p["sources"])
            p["noise_controls_list"] = json.loads(p["noise_controls"])

        self.frozen_controls = json.loads((FROZEN_KIT_DIR / "control_sources.json").read_text())["controls"]
        self.r1_controls = json.loads((R1_KIT_DIR / "control_sources.json").read_text())["controls"]

    @lru_cache(maxsize=64)
    def load_run(self, run_key: str) -> dict:
        kit_dir, meta = self.all_runs[run_key]
        with np.load(kit_dir / meta["filename"], allow_pickle=False) as data:
            out = {"L": np.asarray(data["L"], dtype=np.float64)}
            for f in ROW_FIELDS:
                if f in data:
                    out[f] = data[f]
            if "coalition_ids" in data:
                out["coalition_ids"] = data["coalition_ids"]
        out["_meta"] = meta
        return out

    def align_keys(self, ref_key: str, var_key: str, allow_subset: bool = False) -> tuple[dict, dict]:
        first = self.load_run(ref_key)
        second = self.load_run(var_key)

        def row_ids(d):
            if "cf_group_id" in d:
                return list(zip(map(int, d["base_sample_index"]), map(int, d["cf_group_id"])))
            return list(map(int, d["sample_index"]))

        ka, kb = row_ids(first), row_ids(second)
        if not allow_subset and set(ka) != set(kb):
            raise ValueError("Sample sets differ between paired runs")
        by_a = {k: i for i, k in enumerate(ka)}
        by_b = {k: i for i, k in enumerate(kb)}
        shared = [k for k in ka if k in by_b]
        ia = [by_a[k] for k in shared]
        ib = [by_b[k] for k in shared]
        aa = {k: (v[ia] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(ka) else v) for k, v in first.items()}
        bb = {k: (v[ib] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(kb) else v) for k, v in second.items()}
        return aa, bb
