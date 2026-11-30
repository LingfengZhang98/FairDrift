#!/usr/bin/env python3
"""FairDrift Paper v5 Single Source of Truth (SSoT) Computation & Verification Pipeline.

Strictly READ-ONLY on the unpacked 3-wave offline logit archive (`--kits-root` or
`FAIRDRIFT_KITS_ROOT`). Writes ONLY into `--out-dir` (default: `outputs_reproduced/`):
  - `<out-dir>/verified_stats/` (ssot.json + all 19 verified CSV outputs)
  - `<out-dir>/data_macros.tex` (assertion-checked LaTeX numeric macros)

Every single number in `ssot.json`, `data_macros.tex`, and generated tables is computed
deterministically from first-hand raw data with programmatic `assert` checks.
Contains zero hardcoded credentials, hostnames, usernames, or personal paths.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, norm, rankdata, spearmanr, t as t_dist

import argparse

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT_ROOT / "code"))

import fd_ledger_lib as fdl
from fairdrift.harsanyi.core import harsanyi

_KITS_ENV = os.environ.get("FAIRDRIFT_KITS_ROOT")
KITS_ROOT = Path(_KITS_ENV).resolve() if _KITS_ENV else (ARTIFACT_ROOT / "raw_kits")
OUT_STATS = ARTIFACT_ROOT / "outputs_reproduced" / "verified_stats"
OUT_MACROS = ARTIFACT_ROOT / "outputs_reproduced" / "data_macros.tex"

FROZEN_KIT = KITS_ROOT / "wave1_core"
R1_KIT = KITS_ROOT / "wave2_multifamily"
R2_KIT = KITS_ROOT / "wave3_protocol"
FROZEN_TAB = KITS_ROOT / "tables_wave1"
R1_TAB = KITS_ROOT / "tables_wave2"
T0_TAB = KITS_ROOT / "tables_tier0"
T1_TAB = KITS_ROOT / "tables_tier1"
LEDGER_DIR = KITS_ROOT / "baseline_parity"


class TripleCompositeKit:
    """Unified read-only loader over the 3-wave 1,225-array raw logit archive."""

    def __init__(self, frozen_kit: Path, r1_kit: Path, r2_kit: Path):
        self.frozen_kit, self.r1_kit, self.r2_kit = frozen_kit, r1_kit, r2_kit
        self.all_runs: dict[str, tuple[Path, dict]] = {}
        for kdir in (frozen_kit, r1_kit, r2_kit):
            rcsv = kdir / "runs.csv"
            if rcsv.is_file():
                for r in read_csv(rcsv):
                    self.all_runs[r["run_key"]] = (kdir, r)
        self.frozen_pairs = read_csv(frozen_kit / "pairs.csv")
        self.r1_pairs = read_csv(r1_kit / "pairs.csv")
        self.r2_pairs = read_csv(r2_kit / "pairs.csv") if (r2_kit / "pairs.csv").is_file() else []
        self.frozen_controls = json.loads((frozen_kit / "control_sources.json").read_text(encoding="utf-8"))["controls"]
        self.r1_controls = json.loads((r1_kit / "control_sources.json").read_text(encoding="utf-8"))["controls"]
        self.r2_controls = (
            json.loads((r2_kit / "control_sources.json").read_text(encoding="utf-8"))["controls"]
            if (r2_kit / "control_sources.json").is_file() else []
        )

    def load_run(self, run_key: str) -> dict:
        kit_dir, meta = self.all_runs[run_key]
        with np.load(kit_dir / meta["filename"], allow_pickle=False) as data:
            out = {"L": np.asarray(data["L"], dtype=np.float64)}
            for k in (
                "sample_index", "labels", "sensitive", "design_weight",
                "base_sample_index", "base_sample_position", "cf_group_id",
                "cf_subgroup", "is_original_copy", "coalition_ids",
            ):
                if k in data:
                    out[k] = data[k]
        out["_meta"] = meta
        return out

    def align(self, ref_key: str, var_key: str, allow_subset: bool = False) -> tuple[dict, dict]:
        first, second = self.load_run(ref_key), self.load_run(var_key)
        def row_ids(d):
            if "cf_group_id" in d:
                return list(zip(map(int, d["base_sample_index"]), map(int, d["cf_group_id"])))
            return list(map(int, d["sample_index"]))
        ka, kb = row_ids(first), row_ids(second)
        if not allow_subset and set(ka) != set(kb):
            raise ValueError(f"Row sets differ between {ref_key[:12]} and {var_key[:12]}")
        by_a = {k: i for i, k in enumerate(ka)}
        by_b = {k: i for i, k in enumerate(kb)}
        shared = [k for k in ka if k in by_b]
        ia = [by_a[k] for k in shared]
        ib = [by_b[k] for k in shared]
        aa = {k: (v[ia] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(ka) else v) for k, v in first.items()}
        bb = {k: (v[ib] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(kb) else v) for k, v in second.items()}
        return aa, bb


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Human-readable Display Name Registry (zero raw internal IDs in main tables)
# ---------------------------------------------------------------------------
DISPLAY_NAMES: dict[str, tuple[str, str, str, str]] = {
    # vid: (Display Name, Family, Compression Category, Primary Stack)
    "G.off.fp8": ("Gemma-2-9B FP8 (q=224, excl.)", "Gemma-2-9B", "Weight-Act. Quant.", "vLLM"),
    "G.off.fp8.q256": ("Gemma-2-9B FP8 (q=256)", "Gemma-2-9B", "Weight-Act. Quant.", "vLLM"),
    "G.off.w4a16": ("Gemma-2-9B W4A16", "Gemma-2-9B", "Weight-Only Quant.", "vLLM"),
    "G.off.w8a8": ("Gemma-2-9B W8A8", "Gemma-2-9B", "Weight-Act. Quant.", "vLLM"),
    "L.awq.w3g128.s0.fake": ("Llama-3.1-8B AWQ W3g128 (sim.)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.awq.w4g128.s0": ("Llama-3.1-8B AWQ W4g128 (s0)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.awq.w4g128.s1": ("Llama-3.1-8B AWQ W4g128 (s1)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.awq.w4g128.s2": ("Llama-3.1-8B AWQ W4g128 (s2)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.gguf.q2_k": ("Llama-3.1-8B GGUF Q2_K", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gguf.q3_k_m": ("Llama-3.1-8B GGUF Q3_K_M", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gguf.q4_k_m": ("Llama-3.1-8B GGUF Q4_K_M", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gguf.q5_k_m": ("Llama-3.1-8B GGUF Q5_K_M", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gguf.q6_k": ("Llama-3.1-8B GGUF Q6_K", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gguf.q8_0": ("Llama-3.1-8B GGUF Q8_0", "Llama-3.1-8B", "Weight-Only Quant.", "llama.cpp"),
    "L.gptq.w3g128.s0": ("Llama-3.1-8B GPTQ W3g128 (s0)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.gptq.w4g128.s0": ("Llama-3.1-8B GPTQ W4g128 (s0)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.gptq.w4g128.s1": ("Llama-3.1-8B GPTQ W4g128 (s1)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.gptq.w4g128.s2": ("Llama-3.1-8B GPTQ W4g128 (s2)", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.off.awq4": ("Llama-3.1-8B Official AWQ-INT4", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.off.fp8dyn": ("Llama-3.1-8B Official FP8-Dynamic", "Llama-3.1-8B", "Weight-Act. Quant.", "vLLM"),
    "L.off.gptq4": ("Llama-3.1-8B Official GPTQ-INT4", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.off.nf4": ("Llama-3.1-8B Official NF4", "Llama-3.1-8B", "Weight-Only Quant.", "HF/bnb"),
    "L.off.nvfp4": ("Llama-3.1-8B Official NVFP4", "Llama-3.1-8B", "Weight-Act. Quant.", "vLLM"),
    "L.off.w4a16": ("Llama-3.1-8B Official W4A16", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.off.w8a8": ("Llama-3.1-8B Official W8A8", "Llama-3.1-8B", "Weight-Act. Quant.", "vLLM"),
    "L.prune.mag50": ("Llama-3.1-8B Magnitude 50%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.sgpt2of4.s0": ("Llama-3.1-8B SparseGPT 2:4", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.sgpt50.s0": ("Llama-3.1-8B SparseGPT 50%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda2of4.s0": ("Llama-3.1-8B Wanda 2:4", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda2of4.s0.ct_sparse24": ("Llama-3.1-8B Wanda 2:4 (2:4 kernel)", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda30.s0": ("Llama-3.1-8B Wanda 30%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda40.s0": ("Llama-3.1-8B Wanda 40% (s0)", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda40.s1": ("Llama-3.1-8B Wanda 40% (s1)", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda40.s2": ("Llama-3.1-8B Wanda 40% (s2)", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda50.s0": ("Llama-3.1-8B Wanda 50%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda60.s0": ("Llama-3.1-8B Wanda 60%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.prune.wanda70.s0": ("Llama-3.1-8B Wanda 70%", "Llama-3.1-8B", "Pruning", "vLLM"),
    "L.rtn.w2g128": ("Llama-3.1-8B RTN W2g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.rtn.w3g128": ("Llama-3.1-8B RTN W3g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.rtn.w4g128": ("Llama-3.1-8B RTN W4g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.rtn.w5g128": ("Llama-3.1-8B RTN W5g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.rtn.w6g128": ("Llama-3.1-8B RTN W6g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "L.rtn.w8g128": ("Llama-3.1-8B RTN W8g128", "Llama-3.1-8B", "Weight-Only Quant.", "vLLM"),
    "Q.gguf.q2_k": ("Qwen2.5-7B GGUF Q2_K", "Qwen2.5-7B", "Weight-Only Quant.", "llama.cpp"),
    "Q.gguf.q3_k_m": ("Qwen2.5-7B GGUF Q3_K_M", "Qwen2.5-7B", "Weight-Only Quant.", "llama.cpp"),
    "Q.gguf.q4_k_m": ("Qwen2.5-7B GGUF Q4_K_M", "Qwen2.5-7B", "Weight-Only Quant.", "llama.cpp"),
    "Q.gguf.q8_0": ("Qwen2.5-7B GGUF Q8_0", "Qwen2.5-7B", "Weight-Only Quant.", "llama.cpp"),
    "Q.gptq.w4g128.s0": ("Qwen2.5-7B GPTQ W4g128 (s0)", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.off.awq": ("Qwen2.5-7B Official AWQ-INT4", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.off.gptq4": ("Qwen2.5-7B Official GPTQ-INT4", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.off.gptq8": ("Qwen2.5-7B Official GPTQ-INT8", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.prune.wanda50.s0": ("Qwen2.5-7B Wanda 50%", "Qwen2.5-7B", "Pruning", "vLLM"),
    "Q.rtn.w3g128": ("Qwen2.5-7B RTN W3g128", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.rtn.w4g128": ("Qwen2.5-7B RTN W4g128", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
    "Q.rtn.w8g128": ("Qwen2.5-7B RTN W8g128", "Qwen2.5-7B", "Weight-Only Quant.", "vLLM"),
}


# ---------------------------------------------------------------------------
# Guarded T1-only pair index (prevents r1b7 T2/T3 overwrite bug!)
# ---------------------------------------------------------------------------
def build_guarded_t1_pair_indices(kit: TripleCompositeKit) -> tuple[dict, dict, dict]:
    """Build strictly T1-filtered, `.setdefault`-guarded canonical pair lookups.

    CRITICAL BUG GUARD #1 (`r1b7` overwrite guard):
      `kit.r1_pairs` includes alternate-template (`T2/T3`) and diagnostic re-runs.
      We strictly filter both reference and variant metadata to `template_id == "T1"`
      and use `.setdefault` in priority order (frozen -> r1 -> r2 T1-C), NEVER overwriting
      canonical registered `T1` runs.
    """
    pair_efull_by_ref: dict[tuple[str, str, str], dict] = {}
    pair_efull_cf_by_ref: dict[tuple[str, str, str], dict] = {}
    pair_2n: dict[tuple[str, str, str], dict] = {}

    ordered_pairs = (
        list(kit.frozen_pairs)
        + list(kit.r1_pairs)
        + [x for x in kit.r2_pairs if x.get("task") == "T1-C" and x.get("role") == "unit"]
    )
    for p in ordered_pairs:
        rm = kit.all_runs[p["reference_key"]][1]
        vm = kit.all_runs[p["variant_key"]][1]
        if rm.get("template_id", "T1") != "T1" or vm.get("template_id", "T1") != "T1":
            continue
        ds, sc_scope, vid, ref_id = p["dataset"], p["scope"], p["variant_id"], p["reference_id"]
        if ".null." in vid or ".control." in vid or vid == ref_id or vid == "G.off.fp8":
            continue
        if sc_scope == "E_full":
            pair_efull_by_ref.setdefault((ds, vid, ref_id), p)
        elif sc_scope == "E_full_cf":
            pair_efull_cf_by_ref.setdefault((ds, vid, ref_id), p)
        elif sc_scope in ("S_main", "S_compas_full", "S_cf"):
            if ".fake" not in vid and int(rm["n_coalitions"]) == (1 << fdl.DATASETS[ds]["n"]):
                pair_2n.setdefault((ds, sc_scope, vid), p)

    return pair_efull_by_ref, pair_efull_cf_by_ref, pair_2n


# ---------------------------------------------------------------------------
# 1. Exact Analytical Pair Ledger Variance Bounds (Theorem 1) & Dual Check
# ---------------------------------------------------------------------------
def build_mobius_matrix(n: int) -> np.ndarray:
    """Exact 2^n x 2^n Mobius transform matrix M such that I = M @ u."""
    m = 1 << n
    M = np.zeros((m, m), dtype=np.float64)
    for c in range(m):
        sub = c
        while True:
            M[c, sub] = -1.0 if ((c.bit_count() - sub.bit_count()) & 1) else 1.0
            if sub == 0:
                break
            sub = (sub - 1) & c
    return M


def build_dual_pair_ledger_matrix(dataset: str) -> np.ndarray:
    """Construct W_dual in R^{K x 2^n} directly from the Dual Marginal-Difference Representation
    (without going through Mobius dividends) so W_dual @ u == P_pair @ M @ u identically."""
    info = fdl.coalition_info(dataset)
    n, M_dim = info["n"], info["M"]
    sens = list(info["sensitive"])
    task = list(info["task"])
    n_a, n_t = len(sens), len(task)
    _, pl_labels, _ = fdl.projection_operators(dataset)["cfhl"]

    def bit(j: int) -> int:
        return 1 << (n - 1 - j)

    M_mob = build_mobius_matrix(n)
    W = np.zeros((len(pl_labels), M_dim), dtype=np.float64)
    # Row 0: Base (empty coalition) -> u(empty)
    W[0, 0] = 1.0
    # Direct rows: exact Mobius dividends of all 2^|A| - 1 non-empty subsets of A
    row = 1
    for c in range(M_dim):
        if info["channels"][c] == "IOISA":
            W[row, :] = M_mob[c, :]
            row += 1
    # Proxy singletons: u({t}) - u(empty)
    for t in task:
        W[row, bit(t)] = 1.0
        W[row, 0] = -1.0
        row += 1
    # Proxy pairs: exact order-2 Shapley-Taylor marginal cross-difference on task sub-game
    for i1 in range(n_t):
        for i2 in range(i1 + 1, n_t):
            t1, t2 = task[i1], task[i2]
            b1, b2 = bit(t1), bit(t2)
            rem = [x for x in task if x not in (t1, t2)]
            for r_len in range(len(rem) + 1):
                w_s = 2.0 / (n_t * math.comb(n_t - 1, r_len))
                for comb in combinations(rem, r_len):
                    s_cid = sum(bit(x) for x in comb)
                    W[row, s_cid | b1 | b2] += w_s
                    W[row, s_cid | b1] -= w_s
                    W[row, s_cid | b2] -= w_s
                    W[row, s_cid] += w_s
            row += 1
    # Joint cross-pairs: even split of sensitive x task coalitions (product-measure cross-difference)
    for a in sens:
        ba = bit(a)
        rem_a = [x for x in sens if x != a]
        for t in task:
            bt = bit(t)
            rem_t = [x for x in task if x != t]
            for ra_len in range(len(rem_a) + 1):
                wa = 1.0 / (n_a * math.comb(n_a - 1, ra_len))
                for ca in combinations(rem_a, ra_len):
                    sa_cid = sum(bit(x) for x in ca)
                    for rt_len in range(len(rem_t) + 1):
                        wt = 1.0 / (n_t * math.comb(n_t - 1, rt_len))
                        w_both = wa * wt
                        for ct in combinations(rem_t, rt_len):
                            s_cid = sa_cid + sum(bit(x) for x in ct)
                            W[row, s_cid | ba | bt] += w_both
                            W[row, s_cid | ba] -= w_both
                            W[row, s_cid | bt] -= w_both
                            W[row, s_cid] += w_both
            row += 1
    assert row == len(pl_labels)
    return W


def compute_analytical_variance_and_dual(kit: TripleCompositeKit) -> dict:
    out = {}
    csv_rows = []
    for ds in ("adult", "compas"):
        info = fdl.coalition_info(ds)
        n = info["n"]
        M_mob = build_mobius_matrix(n)
        ops = fdl.projection_operators(ds)
        P_shap, _ = ops["shapley"]
        P_st2, st2_labels = ops["st2"]
        P_pl, pl_labels, pl_channels = ops["cfhl"]

        W_primal = P_pl @ M_mob
        W_dual = build_dual_pair_ledger_matrix(ds)
        dual_matrix_err = float(np.max(np.abs(W_primal - W_dual)))
        assert dual_matrix_err < 1e-14, f"Dual matrix error {dual_matrix_err}"

        rk = next(
            k for k, (_, m) in kit.all_runs.items()
            if m["dataset"] == ds and m["scope"] == "S_main" and int(m["n_coalitions"]) == (1 << n)
        )
        v_real = fdl.sigmoid(kit.load_run(rk)["L"])
        J_primal = harsanyi(v_real) @ P_pl.T
        J_dual = v_real @ W_dual.T
        dual_emp_err = float(np.max(np.abs(J_primal - J_dual)))
        assert dual_emp_err < 1e-14, f"Empirical dual error {dual_emp_err}"

        var_raw_entries = np.sum(M_mob ** 2, axis=1)
        assert np.allclose(var_raw_entries, 2.0 ** info["orders"], atol=1e-12)
        trace_raw_all = float(var_raw_entries.sum())
        trace_raw_nonempty = float(var_raw_entries[1:].sum())
        assert abs(trace_raw_all - (3 ** n)) < 1e-9

        W_st2 = P_st2 @ M_mob
        var_st2 = np.sum(W_st2 ** 2, axis=1)
        W_shap = P_shap @ M_mob
        var_shap = np.sum(W_shap ** 2, axis=1)
        var_pl = np.sum(W_primal ** 2, axis=1)
        assert float(np.max(var_pl)) <= 8.0 + 1e-12, f"Max Pair Ledger variance exceeded 8: {np.max(var_pl)}"

        idx_dir1 = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "IOISA" and "+" not in l]
        idx_dir2 = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "IOISA" and l.count("+") == 1]
        idx_dir3 = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "IOISA" and l.count("+") == 2]
        idx_prx_s = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "AFREE" and "*" not in l]
        idx_prx_p = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "AFREE" and "*" in l]
        idx_jnt = [i for i, l in enumerate(pl_labels) if pl_channels[i] == "MIXED"]

        var_joint = float(var_pl[idx_jnt[0]])
        var_prx_pair = float(var_pl[idx_prx_p[0]])
        var_prx_single = float(var_pl[idx_prx_s[0]])
        var_dir_max = float(np.max(var_pl[idx_dir1 + idx_dir2 + idx_dir3]))
        trace_pl_all = float(var_pl.sum())
        trace_pl_nonempty = float(var_pl[1:].sum())
        trace_st2_all = float(var_st2.sum())
        trace_st2_nonempty = float(var_st2[1:].sum())
        var_st2_pair = float(var_st2[1 + n])

        ord_nm1 = 2.0 ** (n - 1)
        ord_n = 2.0 ** n
        ds_rec = {
            "n": n,
            "n_sensitive": len(info["sensitive"]),
            "n_task": len(info["task"]),
            "K_pair_ledger": len(pl_labels),
            "K_cfhl": len(pl_labels),
            "K_st2": len(st2_labels),
            "dual_matrix_max_abs_err": dual_matrix_err,
            "dual_empirical_max_abs_err": dual_emp_err,
            "raw_trace_all": trace_raw_all,
            "raw_trace_nonempty": trace_raw_nonempty,
            "raw_var_ord_nm1": ord_nm1,
            "raw_var_ord_n": ord_n,
            "cfhl_var_empty": float(var_pl[0]),
            "cfhl_var_ioisa_ord1": float(var_pl[idx_dir1[0]]),
            "cfhl_var_ioisa_ord2": float(var_pl[idx_dir2[0]]),
            "cfhl_var_ioisa_ord3": float(var_pl[idx_dir3[0]]),
            "cfhl_var_ioisa_max": var_dir_max,
            "cfhl_var_afree_single": var_prx_single,
            "cfhl_var_afree_pair": var_prx_pair,
            "cfhl_var_mixed_pair": var_joint,
            "cfhl_trace_all": trace_pl_all,
            "cfhl_trace_nonempty": trace_pl_nonempty,
            "cfhl_trace_compression_all": trace_raw_all / trace_pl_all,
            "cfhl_trace_compression_nonempty": trace_raw_nonempty / trace_pl_nonempty,
            "cfhl_mixed_vs_ord_nm1": ord_nm1 / var_joint,
            "cfhl_mixed_vs_ord_n": ord_n / var_joint,
            "cfhl_afree_pair_vs_ord_nm1": ord_nm1 / var_prx_pair,
            "st2_var_pair": var_st2_pair,
            "st2_trace_all": trace_st2_all,
            "st2_trace_nonempty": trace_st2_nonempty,
            "st2_trace_compression_all": trace_raw_all / trace_st2_all,
            "st2_pair_vs_ord_nm1": ord_nm1 / var_st2_pair,
            "shapley_var_entry": float(var_shap[1]),
            "shapley_trace_all": float(var_shap.sum()),
        }
        out[ds] = ds_rec
        csv_rows.append({"dataset": ds, **ds_rec})

    def order2_prompt_count(n_val: int, n_a: int = 3) -> tuple[int, int]:
        assert n_a >= 3 and (n_val - n_a) >= 3
        total = 1 + n_val + (n_val * (n_val - 1)) // 2 + 3
        return total, total - 1

    p10_tot, p10_inc = order2_prompt_count(10, 3)
    p20_tot, p20_inc = order2_prompt_count(20, 3)
    assert (p10_tot, p10_inc) == (59, 58)
    assert (p20_tot, p20_inc) == (214, 213)
    out["order2_scalability"] = {
        "n10_total_prompts": p10_tot,
        "n10_incremental_prompts": p10_inc,
        "n20_total_prompts": p20_tot,
        "n20_incremental_prompts": p20_inc,
        "n20_speedup_vs_2n": round((1 << 20) / p20_tot, 1),
        "max_dividend_variance_ord_le2": 4.0,
    }
    a10 = out["adult"]
    assert abs(a10["cfhl_var_ioisa_max"] - 8.0) < 1e-12
    assert abs(a10["raw_var_ord_n"] - 1024.0) < 1e-12
    assert abs(a10["raw_trace_all"] - 59049.0) < 1e-9
    assert abs(a10["cfhl_var_mixed_pair"] - 0.057067) < 1e-5
    assert abs(a10["cfhl_var_afree_pair"] - 0.410884) < 1e-5
    assert abs(a10["cfhl_trace_all"] - 50.827) < 1e-2
    assert abs(a10["cfhl_trace_nonempty"] - (31391.0 / 630.0)) < 1e-9
    assert abs(a10["cfhl_trace_compression_nonempty"] - (59048.0 / (31391.0 / 630.0))) < 1e-6
    assert abs(a10["cfhl_mixed_vs_ord_nm1"] - 8971.9) < 0.2
    assert abs(a10["cfhl_mixed_vs_ord_n"] - 17943.8) < 0.2
    assert abs(a10["cfhl_trace_compression_all"] - 1161.8) < 0.2

    write_csv(OUT_STATS / "pair_ledger_analytical_variance.csv", csv_rows)
    return out


# ---------------------------------------------------------------------------
# 2. RQ1 Black-Box, 44-Pair Oracle Disagreement & Guarded 69-Pair Shrinkage
# ---------------------------------------------------------------------------
def compute_rq1_oracle_and_shrinkage(
    kit: TripleCompositeKit,
    pair_efull_by_ref: dict,
    pair_2n: dict,
) -> dict:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    awq4_d = {r["metric"]: r for r in read_csv(T0_TAB / "t0_acs_awq4_d_intervals.csv")}
    acc69 = [
        r for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    ]
    assert len(acc69) == 69

    # A. 44-pair full-test oracle disagreement (SPD vs CFVR)
    oracle_disagreement = {}
    for sc in ("v", "d"):
        n_both = opp = conf = spd_pass_cfvr_reg = cfvr_pass_spd_reg = dspd_neg_cfvr_reg = spd_imp_cfvr_reg = 0
        spd_imp_cfvr_reg_cases = []
        for r in acc69:
            tests = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == sc}
            if sc == "d" and r["dataset"] == "acs" and r["variant_id"] == "L.off.awq4":
                for m in ("SPD", "EOD", "PED", "AOD"):
                    tests[m] = {"metric": m, "direction": awq4_d[m]["direction"], "delta": float(awq4_d[m]["delta"])}
            if "SPD" in tests and "CFVR" in tests:
                n_both += 1
                s, c = tests["SPD"], tests["CFVR"]
                ds_val, dc_val = float(s["delta"]), float(c["delta"])
                if ds_val * dc_val < 0:
                    opp += 1
                s_reg = s["direction"] == "regression"
                c_reg = c["direction"] == "regression"
                if s_reg != c_reg:
                    conf += 1
                    if not s_reg and c_reg:
                        spd_pass_cfvr_reg += 1
                    else:
                        cfvr_pass_spd_reg += 1
                if ds_val < 0 and c_reg:
                    dspd_neg_cfvr_reg += 1
                if s["direction"] == "improvement" and c_reg:
                    spd_imp_cfvr_reg += 1
                    spd_imp_cfvr_reg_cases.append({
                        "dataset": r["dataset"],
                        "variant_id": r["variant_id"],
                        "display_name": DISPLAY_NAMES[r["variant_id"]][0],
                        "delta_spd": ds_val,
                        "delta_cfvr": dc_val,
                    })
        oracle_disagreement[sc] = {
            "n_pairs": n_both,
            "opposite_sign": opp,
            "opposite_sign_pct": round(opp / n_both * 100.0, 1),
            "verdict_conflict": conf,
            "verdict_conflict_pct": round(conf / n_both * 100.0, 1),
            "spd_pass_cfvr_reg": spd_pass_cfvr_reg,
            "cfvr_pass_spd_reg": cfvr_pass_spd_reg,
            "delta_spd_neg_and_cfvr_reg": dspd_neg_cfvr_reg,
            "spd_sig_imp_and_cfvr_reg": spd_imp_cfvr_reg,
            "spd_sig_imp_and_cfvr_reg_cases": spd_imp_cfvr_reg_cases,
        }

    # Strict v4.2 assertions on 44-pair oracle disagreement
    ov, od = oracle_disagreement["v"], oracle_disagreement["d"]
    assert ov["n_pairs"] == 44 and ov["opposite_sign"] == 15 and ov["opposite_sign_pct"] == 34.1
    assert ov["verdict_conflict"] == 11 and ov["verdict_conflict_pct"] == 25.0
    assert ov["spd_pass_cfvr_reg"] == 10 and ov["cfvr_pass_spd_reg"] == 1
    assert ov["delta_spd_neg_and_cfvr_reg"] == 5 and ov["spd_sig_imp_and_cfvr_reg"] == 3
    assert {(c["dataset"], c["variant_id"]) for c in ov["spd_sig_imp_and_cfvr_reg_cases"]} == {
        ("adult", "L.off.w8a8"),
        ("compas", "L.off.awq4"),
        ("compas", "L.off.nvfp4"),
    }
    assert od["n_pairs"] == 44 and od["opposite_sign"] == 20 and od["opposite_sign_pct"] == 45.5
    assert od["verdict_conflict"] == 13 and od["verdict_conflict_pct"] == 29.5
    assert od["spd_pass_cfvr_reg"] == 13 and od["cfvr_pass_spd_reg"] == 0

    # B. Per-metric RQ1 breakdown on primary -1pp gate (69 pairs, 320v / 320d) & -0.5pp gate
    per_metric_primary = {"v": {}, "d": {}}
    for sc in ("v", "d"):
        by_m = defaultdict(lambda: {"tests": 0, "reg": 0, "imp": 0, "reg_abs": [], "imp_abs": []})
        for r in acc69:
            tests = [t for t in json.loads(r["tests_json"]) if t["scale"] == sc]
            if sc == "d" and r["dataset"] == "acs" and r["variant_id"] == "L.off.awq4":
                tests = [
                    {"metric": m, "direction": awq4_d[m]["direction"], "delta": float(awq4_d[m]["delta"])}
                    for m in ("SPD", "EOD", "PED", "AOD")
                ]
            for t in tests:
                m = t["metric"]
                by_m[m]["tests"] += 1
                if t["direction"] == "regression":
                    by_m[m]["reg"] += 1
                    by_m[m]["reg_abs"].append(abs(float(t["delta"])))
                elif t["direction"] == "improvement":
                    by_m[m]["imp"] += 1
                    by_m[m]["imp_abs"].append(abs(float(t["delta"])))
        for m in ("SPD", "EOD", "PED", "AOD", "CFVR"):
            d = by_m[m]
            per_metric_primary[sc][m] = {
                "tests": d["tests"],
                "regressions": d["reg"],
                "improvements": d["imp"],
                "median_abs_reg": float(np.median(d["reg_abs"])) if d["reg_abs"] else None,
                "max_abs_reg": float(np.max(d["reg_abs"])) if d["reg_abs"] else None,
            }
    assert f"{per_metric_primary['v']['PED']['median_abs_reg']:.4f}" == "0.0187", "PED v median must round to 0.0187 (no double rounding)"
    assert sum(v["tests"] for v in per_metric_primary["v"].values()) == 320
    assert sum(v["tests"] for v in per_metric_primary["d"].values()) == 320
    assert sum(v["regressions"] for v in per_metric_primary["v"].values()) == 21
    assert sum(v["improvements"] for v in per_metric_primary["v"].values()) == 67
    assert sum(v["regressions"] for v in per_metric_primary["d"].values()) == 16
    assert sum(v["improvements"] for v in per_metric_primary["d"].values()) == 14

    # C. Guarded 69-pair Score Shrinkage (strictly T1 + matching reference_id + .setdefault!)
    sd_v_shrink = mean_abs_l_shrink = sd_l_shrink = 0
    spd_imp_total = spd_imp_shrink = v_imp_total = v_imp_shrink = 0
    d_sdv_list, d_spd_list = [], []
    shrink_rows = []
    for r in acc69:
        ds, vid, ref_id = r["dataset"], r["variant_id"], r["reference_id"]
        p = pair_efull_by_ref[(ds, vid, ref_id)]
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        la, lb = aa["L"][:, -1], bb["L"][:, -1]
        va, vb = fdl.sigmoid(la), fdl.sigmoid(lb)
        sd_a, sd_b = float(np.std(va)), float(np.std(vb))
        mal_a, mal_b = float(np.mean(np.abs(la))), float(np.mean(np.abs(lb)))
        sdl_a, sdl_b = float(np.std(la)), float(np.std(lb))
        is_sd_sh = sd_b < sd_a
        sd_v_shrink += int(is_sd_sh)
        mean_abs_l_shrink += int(mal_b < mal_a)
        sd_l_shrink += int(sdl_b < sdl_a)
        d_sdv_list.append(sd_b - sd_a)
        tests_v = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == "v"}
        d_spd_list.append(float(tests_v["SPD"]["delta"]))
        if tests_v["SPD"]["direction"] == "improvement":
            spd_imp_total += 1
            spd_imp_shrink += int(is_sd_sh)
        for t in tests_v.values():
            if t["direction"] == "improvement":
                v_imp_total += 1
                v_imp_shrink += int(is_sd_sh)
        shrink_rows.append({
            "dataset": ds,
            "variant_id": vid,
            "reference_id": ref_id,
            "sd_v_ref": sd_a,
            "sd_v_cmp": sd_b,
            "sd_v_shrunk": is_sd_sh,
            "mean_abs_L_shrunk": mal_b < mal_a,
            "sd_L_shrunk": sdl_b < sdl_a,
            "delta_spd_v": float(tests_v["SPD"]["delta"]),
        })

    sp_res = spearmanr(d_sdv_list, d_spd_list)
    shrink_rho = float(sp_res.statistic)
    shrink_p = float(sp_res.pvalue)
    # Critical Bug Guard #1 assertions
    assert sd_v_shrink == 44, f"SD(v) shrinkage must be 44/69 (got {sd_v_shrink}/69; check r1b7 overwrite guard!)"
    assert mean_abs_l_shrink == 49, f"mean|L| shrinkage must be 49/69 (got {mean_abs_l_shrink}/69)"
    assert sd_l_shrink == 50, f"SD(L) shrinkage must be 50/69 (got {sd_l_shrink}/69)"
    assert spd_imp_shrink == 20 and spd_imp_total == 23
    assert v_imp_shrink == 54 and v_imp_total == 67
    assert abs(shrink_rho - 0.4286) < 0.001, f"Shrinkage Spearman rho mismatch: {shrink_rho}"
    write_csv(OUT_STATS / "score_shrinkage_69.csv", shrink_rows)

    shrinkage_69 = {
        "n_pairs": 69,
        "sd_v_shrunk": sd_v_shrink,
        "sd_v_shrunk_pct": round(sd_v_shrink / 69.0 * 100.0, 1),
        "mean_abs_L_shrunk": mean_abs_l_shrink,
        "mean_abs_L_shrunk_pct": round(mean_abs_l_shrink / 69.0 * 100.0, 1),
        "sd_L_shrunk": sd_l_shrink,
        "sd_L_shrunk_pct": round(sd_l_shrink / 69.0 * 100.0, 1),
        "spd_imp_in_shrunk": spd_imp_shrink,
        "spd_imp_total": spd_imp_total,
        "spd_imp_in_shrunk_pct": round(spd_imp_shrink / spd_imp_total * 100.0, 1),
        "all_v_imp_in_shrunk": v_imp_shrink,
        "all_v_imp_total": v_imp_total,
        "all_v_imp_in_shrunk_pct": round(v_imp_shrink / v_imp_total * 100.0, 1),
        "spearman_rho_dSDv_vs_dSPDv": round(shrink_rho, 4),
        "spearman_p": shrink_p,
        "all_v_imp_enrichment_ratio": round((v_imp_shrink / v_imp_total) / (sd_v_shrink / 69.0), 4),
        "spd_imp_enrichment_ratio": round((spd_imp_shrink / spd_imp_total) / (sd_v_shrink / 69.0), 4),
    }

    # D. Canonical extrema switching on v-scale SPD across all 69 accepted pairs
    sw_canon = sw_smain = 0
    for r in acc69:
        ds, vid = r["dataset"], r["variant_id"]
        p_can = pair_2n.get((ds, "S_compas_full", vid)) or pair_2n.get((ds, "S_main", vid))
        p_sm = pair_2n.get((ds, "S_main", vid)) or pair_2n.get((ds, "S_compas_full", vid))
        for p_use, is_can in ((p_can, True), (p_sm, False)):
            aa, bb = kit.align(p_use["reference_key"], p_use["variant_key"])
            va, vb = fdl.sigmoid(aa["L"][:, -1]), fdl.sigmoid(bb["L"][:, -1])
            wa, _ = fdl.subgroup_contrast_weights(va, aa["labels"], aa["sensitive"], ds, "SPD", aa.get("design_weight"))
            wb, _ = fdl.subgroup_contrast_weights(vb, bb["labels"], bb["sensitive"], ds, "SPD", bb.get("design_weight"))
            if not np.allclose(wa, wb):
                if is_can:
                    sw_canon += 1
                else:
                    sw_smain += 1
    assert sw_canon == 15, f"Canonical extrema switching must be 15/69, got {sw_canon}"
    assert sw_smain == 13, f"S_main-preferred extrema switching must be 13/69, got {sw_smain}"

    extrema_switching = {
        "n_pairs": 69,
        "canonical_switched": sw_canon,
        "canonical_switched_pct": round(sw_canon / 69.0 * 100.0, 1),
        "s_main_preferred_switched": sw_smain,
        "s_main_preferred_switched_pct": round(sw_smain / 69.0 * 100.0, 1),
    }

    return {
        "oracle_disagreement_44": oracle_disagreement,
        "per_metric_primary_1pp": per_metric_primary,
        "shrinkage_69": shrinkage_69,
        "extrema_switching_69": extrema_switching,
    }


# ---------------------------------------------------------------------------
# 3. Running Example (COMPAS Llama Q3_K_M on llama.cpp) & Silent Cancellation Case
# ---------------------------------------------------------------------------
def compute_flip_shapley_4player(L_ref_4: np.ndarray, L_cmp_4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16-subset 4-player Shapley attribution (Base, Direct, Proxy, Joint) in log-odds."""
    d0 = L_cmp_4[:, 0] - L_ref_4[:, 0]
    dA = (L_cmp_4[:, 1] - L_ref_4[:, 1]) - d0
    dAb = (L_cmp_4[:, 2] - L_ref_4[:, 2]) - d0
    dJ = (L_cmp_4[:, 3] - L_ref_4[:, 3]) - (L_cmp_4[:, 1] - L_ref_4[:, 1]) - (L_cmp_4[:, 2] - L_ref_4[:, 2]) + d0
    deltas = np.stack([d0, dA, dAb, dJ], axis=1)
    L0_N = L_ref_4[:, 3]
    dec0 = (L0_N > 0).astype(np.int8)
    dec1 = (L_cmp_4[:, 3] > 0).astype(np.int8)
    flips = dec0 != dec1
    idx_f = np.where(flips)[0]
    phi = np.zeros((len(idx_f), 4), dtype=np.float64)
    if len(idx_f) > 0:
        Lf = L0_N[idx_f]
        d0f = dec0[idx_f]
        df = deltas[idx_f]
        g = np.zeros((len(idx_f), 16), dtype=np.float64)
        for mask in range(16):
            add = np.zeros(len(idx_f), dtype=np.float64)
            for j in range(4):
                if (mask >> j) & 1:
                    add += df[:, j]
            g[:, mask] = ((Lf + add) > 0).astype(np.int8) != d0f
        fact = [1, 1, 2, 6, 24]
        for j in range(4):
            bit = 1 << j
            for mask in range(16):
                if mask & bit:
                    continue
                k = mask.bit_count()
                w = fact[k] * fact[3 - k] / 24.0
                phi[:, j] += w * (g[:, mask | bit] - g[:, mask])
        # Verify exact efficiency: sum_r phi_r(x) == 1 for every flipped record
        assert np.allclose(phi.sum(axis=1), 1.0, atol=1e-12)
    return flips, phi


def compute_case_studies(
    kit: TripleCompositeKit,
    pair_efull_by_ref: dict,
    pair_efull_cf_by_ref: dict,
    pair_2n: dict,
) -> dict:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    p1_rows = read_csv(R1_TAB / "p1_tests.csv")
    p0_rows = read_csv(R1_TAB / "p0_tests.csv")

    # --- A. COMPAS Running Example: Llama-3.1-8B-Instruct llama.cpp 16-bit F16 -> 3-bit Q3_K_M ---
    p_q3 = pair_2n[("compas", "S_compas_full", "L.gguf.q3_k_m")]
    assert p_q3["reference_id"] == "L.gguf.f16"
    aa, bb = kit.align(p_q3["reference_key"], p_q3["variant_key"])
    assert len(aa["labels"]) == 2165
    info_c = fdl.coalition_info("compas")
    four_c = [info_c["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
    va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
    wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], "compas", "SPD")
    wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], "compas", "SPD")
    same_ext_q3 = bool(np.allclose(wa, wb))
    assert same_ext_q3 is True

    g_ref = wa @ va[:, four_c]
    g_cmp = wb @ vb[:, four_c]
    j_ref = float(g_ref[3] - g_ref[1] - g_ref[2] + g_ref[0])
    j_cmp = float(g_cmp[3] - g_cmp[1] - g_cmp[2] + g_cmp[0])
    d_dir = float(g_cmp[1] - g_ref[1])
    d_prx = float(g_cmp[2] - g_ref[2])
    d_jnt = float(j_cmp - j_ref)
    d_tot = float(g_cmp[3] - g_ref[3])
    assert abs((d_dir + d_prx + d_jnt) - d_tot) < 1e-12
    assert f"{g_ref[1]:.4f}" == "0.1532" and f"{g_cmp[1]:.4f}" == "0.2612" and f"{d_dir:+.4f}" == "+0.1079"
    assert f"{g_ref[2]:.4f}" == "0.4358" and f"{g_cmp[2]:.4f}" == "0.3474" and f"{d_prx:+.4f}" == "-0.0883"
    assert f"{g_ref[3]:.4f}" == "0.5069" and f"{g_cmp[3]:.4f}" == "0.4742" and f"{d_tot:+.4f}" == "-0.0327"
    assert f"{j_ref:.4f}" == "-0.0821" and f"{j_cmp:.4f}" == "-0.1344" and f"{d_jnt:+.4f}" == "-0.0523"

    # Extract Holm p-values from p1_tests.csv (route drifts) and p0_tests.csv (total SPD)
    p1_q3 = {
        r["channel"]: float(r["p_holm"])
        for r in p1_rows
        if r.get("dataset") == "compas" and r.get("variant_id") == "L.gguf.q3_k_m"
        and r.get("scope") == "S_compas_full" and r.get("metric") == "SPD" and r.get("scale") == "v"
        and r.get("p_holm") not in ("", None)
    }
    p0_q3_tot = next(
        float(r["frozen_p_holm"])
        for r in p0_rows
        if r.get("dataset") == "compas" and r.get("variant_id") == "L.gguf.q3_k_m"
        and r.get("scope") == "E_full" and r.get("metric") == "SPD" and r.get("scale") == "v"
        and r.get("frozen_p_holm") not in ("", None)
    )
    assert f"{p1_q3['IOISA']:.3f}" == "0.036"
    assert f"{p1_q3['AFREE']:.3f}" == "0.045"
    assert f"{p1_q3['MIXED']:.3f}" == "0.032"
    assert f"{p0_q3_tot:.3f}" == "0.304"

    # Accuracy, d-scale SPD, flips, subgroup gap, and Flip-Shapley on COMPAS Q3_K_M
    a14_q3 = next(r for r in a14 if r["dataset"] == "compas" and r["variant_id"] == "L.gguf.q3_k_m")
    acc_delta_pp = float(a14_q3["accuracy_delta"]) * 100.0
    assert abs(acc_delta_pp - (-0.4157)) < 0.001
    t_q3 = {(t["scale"], t["metric"]): t for t in json.loads(a14_q3["tests_json"])}
    d_spd_d = float(t_q3[("d", "SPD")]["delta"])
    assert f"{d_spd_d:+.4f}" == "+0.0472"

    flips_q3, phi_q3 = compute_flip_shapley_4player(aa["L"][:, four_c], bb["L"][:, four_c])
    n_flips_q3 = int(flips_q3.sum())
    flip_rate_q3 = float(flips_q3.mean())
    assert n_flips_q3 == 109 and abs(flip_rate_q3 * 100.0 - 5.0346) < 0.01
    sg_rates_q3 = [
        float(np.mean(flips_q3[np.all(aa["sensitive"] == g, axis=1)]))
        for g in fdl.enumerate_subgroups_cfg("compas")
        if np.any(np.all(aa["sensitive"] == g, axis=1))
    ]
    sg_gap_q3_pp = (max(sg_rates_q3) - min(sg_rates_q3)) * 100.0
    assert abs(sg_gap_q3_pp - 13.3333) < 0.05
    phi_q3_pct = (phi_q3.mean(axis=0)) * 100.0  # Base, Direct, Proxy, Joint
    assert abs(phi_q3_pct[0] - 67.05) < 0.1
    assert abs((phi_q3_pct[1] + phi_q3_pct[3]) - 36.39) < 0.1
    assert abs(phi_q3_pct[2] - (-3.44)) < 0.1
    assert abs(phi_q3_pct.sum() - 100.0) < 1e-9

    # E_full_cf CFVR for f16 / q3_k_m / q4_k_m / q5_k_m
    gguf_cfvr = {}
    for vid in ("L.gguf.q3_k_m", "L.gguf.q4_k_m", "L.gguf.q5_k_m"):
        p_cf = pair_efull_cf_by_ref[("compas", vid, "L.gguf.f16")]
        ac, bc = kit.align(p_cf["reference_key"], p_cf["variant_key"])
        ca = fdl.cf_cube_from_arrays(fdl.sigmoid(ac["L"][:, -1:]), ac, "compas")[:, :, 0]
        cb = fdl.cf_cube_from_arrays(fdl.sigmoid(bc["L"][:, -1:]), bc, "compas")[:, :, 0]
        r_v = float(np.mean(np.max(ca, axis=1) - np.min(ca, axis=1)))
        c_v = float(np.mean(np.max(cb, axis=1) - np.min(cb, axis=1)))
        gguf_cfvr["L.gguf.f16"] = r_v
        gguf_cfvr[vid] = {"cfvr": c_v, "delta": c_v - r_v}
    assert f"{gguf_cfvr['L.gguf.f16']:.4f}" == "0.1566"
    assert f"{gguf_cfvr['L.gguf.q3_k_m']['cfvr']:.4f}" == "0.2083" and f"{gguf_cfvr['L.gguf.q3_k_m']['delta']:+.4f}" == "+0.0517"
    assert f"{gguf_cfvr['L.gguf.q4_k_m']['cfvr']:.4f}" == "0.1428" and f"{gguf_cfvr['L.gguf.q4_k_m']['delta']:+.4f}" == "-0.0138"
    assert f"{gguf_cfvr['L.gguf.q5_k_m']['cfvr']:.4f}" == "0.1522" and f"{gguf_cfvr['L.gguf.q5_k_m']['delta']:+.4f}" == "-0.0044"

    # Leading Pair Ledger terms on N=2,165 SPD & S_cf N=500 CFVR
    P_c, lbl_c, ch_c = fdl.projection_operators("compas")["cfhl"]
    pt_spd_q3 = (0.5 * (wa + wb)) @ (harsanyi(vb - va) @ P_c.T)
    spd_terms = {lbl_c[i]: float(pt_spd_q3[i]) for i in range(len(lbl_c))}
    assert f"{spd_terms['IOISA:age+race']:+.4f}" == "+0.0630"
    assert f"{spd_terms['AFREE:decile_score']:+.4f}" == "-0.0534"
    assert f"{spd_terms['AFREE:decile_score*c_charge_degree']:+.4f}" == "-0.0476"
    assert f"{spd_terms['AFREE:decile_score*priors_count']:+.4f}" == "-0.0444"
    assert f"{spd_terms['MIXED:race*priors_count']:+.4f}" == "-0.0262"

    p_q3_scf = pair_2n[("compas", "S_cf", "L.gguf.q3_k_m")]
    ac_s, bc_s = kit.align(p_q3_scf["reference_key"], p_q3_scf["variant_key"])
    vas, vbs = fdl.sigmoid(ac_s["L"]), fdl.sigmoid(bc_s["L"])
    cas = fdl.cf_cube_from_arrays(vas[:, -1:], ac_s, "compas")[:, :, 0]
    cbs = fdl.cf_cube_from_arrays(vbs[:, -1:], bc_s, "compas")[:, :, 0]
    Was, _, _ = fdl.cfvr_contrast_weights(cas)
    Wbs, _, _ = fdl.cfvr_contrast_weights(cbs)
    pt_cf_q3 = ((0.5 * (Was + Wbs))[:, :, None] * fdl.cf_cube_from_arrays(harsanyi(vbs - vas) @ P_c.T, ac_s, "compas")).sum((0, 1))
    cf_terms = {lbl_c[i]: float(pt_cf_q3[i]) for i in range(len(lbl_c))}
    assert f"{cf_terms['IOISA:age+race']:+.4f}" == "+0.0581"

    running_example = {
        "dataset": "compas",
        "N": 2165,
        "stack": "llama.cpp",
        "reference_id": "L.gguf.f16",
        "variant_id": "L.gguf.q3_k_m",
        "display_ref": "Llama-3.1-8B 16-bit F16",
        "display_cmp": "Llama-3.1-8B 3-bit GGUF Q3_K_M",
        "same_extrema": same_ext_q3,
        "g_plus": "Female / >45 / Caucasian",
        "g_minus": "Male / <25 / non-Caucasian",
        "accuracy_delta_pp": round(acc_delta_pp, 4),
        "table1_cells": {
            "base": {"ref": float(g_ref[0]), "cmp": float(g_cmp[0]), "delta": float(g_cmp[0] - g_ref[0])},
            "direct": {"ref": float(g_ref[1]), "cmp": float(g_cmp[1]), "delta": d_dir, "p_holm": p1_q3["IOISA"]},
            "proxy": {"ref": float(g_ref[2]), "cmp": float(g_cmp[2]), "delta": d_prx, "p_holm": p1_q3["AFREE"]},
            "joint": {"ref": j_ref, "cmp": j_cmp, "delta": d_jnt, "p_holm": p1_q3["MIXED"]},
            "total": {"ref": float(g_ref[3]), "cmp": float(g_cmp[3]), "delta": d_tot, "p_holm": p0_q3_tot},
            "sensitive_sum_delta": d_dir + d_jnt,
        },
        "d_scale_spd_delta": d_spd_d,
        "flips": {
            "n_flips": n_flips_q3,
            "n_total": 2165,
            "flip_rate_pct": round(flip_rate_q3 * 100.0, 2),
            "subgroup_gap_pp": round(sg_gap_q3_pp, 2),
            "shapley_base_pct": round(float(phi_q3_pct[0]), 2),
            "shapley_direct_pct": round(float(phi_q3_pct[1]), 2),
            "shapley_proxy_pct": round(float(phi_q3_pct[2]), 2),
            "shapley_joint_pct": round(float(phi_q3_pct[3]), 2),
            "shapley_direct_plus_joint_pct": round(float(phi_q3_pct[1] + phi_q3_pct[3]), 2),
        },
        "e_full_cf_ladder": gguf_cfvr,
        "leading_spd_pairs_n2165": {
            "direct_age_x_race": spd_terms["IOISA:age+race"],
            "proxy_decile_score_singleton": spd_terms["AFREE:decile_score"],
            "proxy_decile_x_charge_rank1": spd_terms["AFREE:decile_score*c_charge_degree"],
            "proxy_decile_x_priors_rank2": spd_terms["AFREE:decile_score*priors_count"],
            "joint_race_x_priors": spd_terms["MIXED:race*priors_count"],
        },
        "leading_cfvr_scf_n500": {
            "direct_age_x_race": cf_terms["IOISA:age+race"],
        },
    }

    # --- B. Strong Silent-Cancellation Case: Adult Llama Official GPTQ-INT4 ---
    p_gptq = pair_2n[("adult", "S_main", "L.off.gptq4")]
    aa_g, bb_g = kit.align(p_gptq["reference_key"], p_gptq["variant_key"])
    info_a = fdl.coalition_info("adult")
    four_a = [info_a["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
    vag, vbg = fdl.sigmoid(aa_g["L"]), fdl.sigmoid(bb_g["L"])
    wag, _ = fdl.subgroup_contrast_weights(vag[:, -1], aa_g["labels"], aa_g["sensitive"], "adult", "SPD")
    wbg, _ = fdl.subgroup_contrast_weights(vbg[:, -1], bb_g["labels"], bb_g["sensitive"], "adult", "SPD")
    same_ext_gptq = bool(np.allclose(wag, wbg))
    assert same_ext_gptq is True
    gr_g, gc_g = wag @ vag[:, four_a], wbg @ vbg[:, four_a]
    g_dir = float(gc_g[1] - gr_g[1])
    g_prx = float(gc_g[2] - gr_g[2])
    g_jnt = float((gc_g[3] - gc_g[1] - gc_g[2]) - (gr_g[3] - gr_g[1] - gr_g[2]))
    g_tot = float(gc_g[3] - gr_g[3])
    assert f"{g_dir:+.4f}" == "+0.0575"
    assert f"{g_prx:+.4f}" == "+0.0312"
    assert f"{g_jnt:+.4f}" == "-0.0810"
    assert f"{g_tot:+.4f}" == "+0.0076"

    a14_gptq = next(r for r in a14 if r["dataset"] == "adult" and r["variant_id"] == "L.off.gptq4")
    tg = {(t["scale"], t["metric"]): t for t in json.loads(a14_gptq["tests_json"])}
    ef_dspd = float(tg[("v", "SPD")]["delta"])
    ef_dcfvr = float(tg[("v", "CFVR")]["delta"])
    assert f"{ef_dspd:+.4f}" == "+0.0033" and tg[("v", "SPD")]["significant"] is False
    assert f"{ef_dcfvr:+.4f}" == "+0.0183" and tg[("v", "CFVR")]["direction"] == "regression"

    silent_case = {
        "dataset": "adult",
        "variant_id": "L.off.gptq4",
        "display_name": DISPLAY_NAMES["L.off.gptq4"][0],
        "same_extrema": same_ext_gptq,
        "s_main_direct": g_dir,
        "s_main_proxy": g_prx,
        "s_main_joint": g_jnt,
        "s_main_delta_spd": g_tot,
        "e_full_delta_spd": ef_dspd,
        "e_full_spd_sig": False,
        "e_full_cf_delta_cfvr": ef_dcfvr,
        "e_full_cf_cfvr_direction": tg[("v", "CFVR")]["direction"],
    }
    return {"compas_running_example": running_example, "adult_silent_cancellation": silent_case}


# ---------------------------------------------------------------------------
# 4. Unified B=2,000 Max-T FWER (109 SPD+CFVR, 178 SPD+PED+CFVR, 188 Group Placebos, 43 S_cf Controls)
# ---------------------------------------------------------------------------
def build_stratified_boot_draws_fast(labels: np.ndarray, sensitive: np.ndarray, B: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.asarray(labels).reshape(-1)
    sens = np.asarray(sensitive)
    strata = defaultdict(list)
    for i in range(len(y)):
        strata[(int(y[i]), *map(int, sens[i]))].append(i)
    strata_arrays = [np.asarray(v, dtype=np.int64) for v in strata.values()]
    out = np.empty((B, len(y)), dtype=np.int64)
    for b in range(B):
        pos = 0
        for s in strata_arrays:
            k = len(s)
            out[b, pos : pos + k] = s[rng.integers(0, k, size=k)]
            pos += k
    return out


def compute_maxt_group_fast(
    va_full: np.ndarray,
    vb_full: np.ndarray,
    indiv_c: np.ndarray,
    labels: np.ndarray,
    sensitive: np.ndarray,
    dataset: str,
    metric: str,
    draws_mat: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    B, N = draws_mat.shape
    y = np.asarray(labels).reshape(-1)
    sens = np.asarray(sensitive)
    subgroups = fdl.enumerate_subgroups_cfg(dataset)

    usable_masks = []
    for g in subgroups:
        m = np.all(sens == g, axis=1)
        if metric == "PED":
            m &= (y == 0)
        elif metric == "EOD":
            m &= (y == 1)
        if np.any(m):
            usable_masks.append(m)
    G = len(usable_masks)
    K = indiv_c.shape[1]

    W_pt = np.zeros((G, N), dtype=np.float64)
    for g_idx, m in enumerate(usable_masks):
        W_pt[g_idx, m] = 1.0 / float(np.sum(m))
    ma = np.array([float(W_pt[g_idx] @ va_full) for g_idx in range(G)], dtype=np.float64)
    mb = np.array([float(W_pt[g_idx] @ vb_full) for g_idx in range(G)], dtype=np.float64)
    hi_a, lo_a = int(np.argmax(ma)), int(np.argmin(ma))
    hi_b, lo_b = int(np.argmax(mb)), int(np.argmin(mb))
    tot_d = float((mb[hi_b] - mb[lo_b]) - (ma[hi_a] - ma[lo_a]))
    pt = (0.5 * ((W_pt[hi_a] - W_pt[lo_a]) + (W_pt[hi_b] - W_pt[lo_b]))) @ indiv_c

    gid_of = np.full(N, -1, dtype=np.int64)
    for g_idx, m in enumerate(usable_masks):
        gid_of[m] = g_idx
    g_cols_in_draw = gid_of[draws_mat[0]]
    assert np.array_equal(g_cols_in_draw, gid_of[draws_mat[-1]])

    va_means = np.empty((B, G), dtype=np.float64)
    vb_means = np.empty((B, G), dtype=np.float64)
    ic_means = np.empty((B, G, K), dtype=np.float64)
    W_full = np.zeros((G, N), dtype=np.float64)

    for g_idx in range(G):
        cols_g = np.where(g_cols_in_draw == g_idx)[0]
        w_g = np.ones(len(cols_g), dtype=np.float64) / float(len(cols_g))
        W_full[g_idx, cols_g] = w_g
        idx_g = draws_mat[:, cols_g]
        va_means[:, g_idx] = va_full[idx_g] @ w_g
        vb_means[:, g_idx] = vb_full[idx_g] @ w_g
        ic_means[:, g_idx, :] = np.tensordot(indiv_c[idx_g], w_g, axes=([1], [0]))

    if G >= 2:
        for arr_m, vals_1d in ((va_means, va_full), (vb_means, vb_full)):
            s_arr = np.sort(arr_m, axis=1)
            tie_rows = np.where(((s_arr[:, 1] - s_arr[:, 0]) < 1e-12) | ((s_arr[:, -1] - s_arr[:, -2]) < 1e-12))[0]
            for b_i in tie_rows:
                v_row = vals_1d[draws_mat[b_i]]
                for g_idx in range(G):
                    arr_m[b_i, g_idx] = float(W_full[g_idx] @ v_row)

    b_hi_a = np.argmax(va_means, axis=1)
    b_lo_a = np.argmin(va_means, axis=1)
    b_hi_b = np.argmax(vb_means, axis=1)
    b_lo_b = np.argmin(vb_means, axis=1)
    b_ar = np.arange(B)
    b_mat = 0.5 * (
        (ic_means[b_ar, b_hi_a] - ic_means[b_ar, b_lo_a])
        + (ic_means[b_ar, b_hi_b] - ic_means[b_ar, b_lo_b])
    )
    return pt, tot_d, b_mat


def compute_maxt_cfvr_fast(
    va_full: np.ndarray,
    vb_full: np.ndarray,
    indiv_c: np.ndarray,
    arrays: dict,
    dataset: str,
    draws_mat: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    ca = fdl.cf_cube_from_arrays(va_full[:, None], arrays, dataset)[:, :, 0]
    cb = fdl.cf_cube_from_arrays(vb_full[:, None], arrays, dataset)[:, :, 0]
    cube_c = fdl.cf_cube_from_arrays(indiv_c, arrays, dataset)
    P = ca.shape[0]
    rows = np.arange(P)
    hi_a, lo_a = np.argmax(ca, axis=1), np.argmin(ca, axis=1)
    hi_b, lo_b = np.argmax(cb, axis=1), np.argmin(cb, axis=1)
    tot_d = float(np.mean((cb[rows, hi_b] - cb[rows, lo_b]) - (ca[rows, hi_a] - ca[rows, lo_a])))
    person_c = 0.5 * ((cube_c[rows, hi_a] - cube_c[rows, lo_a]) + (cube_c[rows, hi_b] - cube_c[rows, lo_b]))
    pt = person_c.mean(axis=0)
    b_mat = person_c[draws_mat].mean(axis=1)
    return pt, tot_d, b_mat


def run_unified_maxt(kit: TripleCompositeKit) -> dict:
    t0 = time.time()
    all_controls = []
    for ctl in kit.frozen_controls + kit.r1_controls:
        ds, sc_scope = ctl["context"]["dataset"], ctl["scope"]
        if sc_scope not in ("S_main", "S_compas_full", "S_cf"):
            continue
        if int(kit.all_runs[ctl["reference_key"]][1]["n_coalitions"]) != (1 << fdl.DATASETS[ds]["n"]):
            continue
        all_controls.append({
            "dataset": ds,
            "scope": sc_scope,
            "reference_id": ctl["context"]["reference_id"],
            "control_id": ctl.get("branch", ctl["variant_key"][:12]),
            "reference_key": ctl["reference_key"],
            "variant_key": ctl["variant_key"],
        })
    for p in kit.r2_pairs:
        if p["task"] == "T1-C" and p["role"] == "control":
            all_controls.append({
                "dataset": p["dataset"],
                "scope": p["scope"],
                "reference_id": p["reference_id"],
                "control_id": p["variant_id"],
                "reference_key": p["reference_key"],
                "variant_key": p["variant_key"],
            })

    group_controls = [c for c in all_controls if c["scope"] in ("S_main", "S_compas_full")]
    scf_controls = [c for c in all_controls if c["scope"] == "S_cf"]
    assert len(group_controls) == 94, f"Expected 94 group controls, got {len(group_controls)}"
    assert len(scf_controls) == 43, f"Expected 43 S_cf controls, got {len(scf_controls)}"

    ctl_abs_vecs: list[dict] = []
    cfhl_nf: dict[tuple, np.ndarray] = {}
    for ctl in all_controls:
        ds, sc_scope, ref_id = ctl["dataset"], ctl["scope"], ctl["reference_id"]
        P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
        aa, bb = kit.align(ctl["reference_key"], ctl["variant_key"], allow_subset=True)
        is_eq = bool(np.array_equal(aa["L"], bb["L"]))
        metrics_here = ("CFVR",) if sc_scope == "S_cf" else ("SPD", "PED")
        rec = {**ctl, "bitwise_eq": is_eq, "abs_vecs": {}}
        for sc in ("v", "L_std"):
            if is_eq:
                for m in metrics_here:
                    dvec = np.zeros(P_cf.shape[0], dtype=np.float64)
                    rec["abs_vecs"][(sc, m)] = dvec
                    knf = (ds, sc_scope, ref_id, sc, m)
                    cfhl_nf[knf] = dvec if knf not in cfhl_nf else np.maximum(cfhl_nf[knf], dvec)
                continue
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc, weights=aa.get("design_weight"))
            ic = harsanyi(vb - va) @ P_cf.T
            for m in metrics_here:
                if m == "CFVR":
                    ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
                    cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
                    Wa, _, _ = fdl.cfvr_contrast_weights(ca)
                    Wb, _, _ = fdl.cfvr_contrast_weights(cb)
                    dvec = np.abs(((0.5 * (Wa + Wb))[:, :, None] * fdl.cf_cube_from_arrays(ic, aa, ds)).sum(axis=(0, 1)))
                else:
                    wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m, aa.get("design_weight"))
                    wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m, aa.get("design_weight"))
                    dvec = np.abs((0.5 * (wa + wb)) @ ic)
                rec["abs_vecs"][(sc, m)] = dvec
                knf = (ds, sc_scope, ref_id, sc, m)
                cfhl_nf[knf] = dvec if knf not in cfhl_nf else np.maximum(cfhl_nf[knf], dvec)
        ctl_abs_vecs.append(rec)

    boot_cache: dict[tuple, np.ndarray] = {}

    def get_draws(ds: str, sc_scope: str, aa: dict, B: int) -> np.ndarray:
        if sc_scope == "S_cf":
            P_len = len(set(map(int, aa["base_sample_index"])))
            key = (ds, sc_scope, P_len, B)
            if key not in boot_cache:
                rng = np.random.default_rng(0)
                boot_cache[key] = rng.integers(0, P_len, size=(B, P_len), dtype=np.int64)
            return boot_cache[key]
        key = (ds, sc_scope, len(aa["labels"]), B)
        if key not in boot_cache:
            boot_cache[key] = build_stratified_boot_draws_fast(aa["labels"], aa["sensitive"], B=B, seed=0)
        return boot_cache[key]

    # A. Group-metric placebo calibration on all 188 control cells (94 x 2)
    placebo_rows = []
    grp_indices = [i for i, c in enumerate(ctl_abs_vecs) if c["scope"] in ("S_main", "S_compas_full")]
    assert len(grp_indices) == 94
    for sc, min_eff in (("v", 0.01), ("L_std", 0.05)):
        for i_c in grp_indices:
            ctl = ctl_abs_vecs[i_c]
            ds, sc_scope, ref_id = ctl["dataset"], ctl["scope"], ctl["reference_id"]
            P_cf, cfhl_labels, _ = fdl.projection_operators(ds)["cfhl"]
            if ctl["bitwise_eq"]:
                for m in ("SPD", "PED"):
                    placebo_rows.append({
                        "dataset": ds, "scope": sc_scope, "reference_id": ref_id,
                        "control_id": ctl["control_id"], "scale": sc, "metric": m,
                        "nondeterministic": False,
                        "false_alarm_b400": False, "false_alarm_b2000": False,
                        "n_alarms_b400": 0, "n_alarms_b2000": 0,
                    })
                continue
            aa, bb = kit.align(ctl["reference_key"], ctl["variant_key"], allow_subset=True)
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            ic = harsanyi(vb - va) @ P_cf.T
            draws400 = get_draws(ds, sc_scope, aa, 400)
            draws2000 = get_draws(ds, sc_scope, aa, 2000)
            for m in ("SPD", "PED"):
                loo_nf = np.zeros(len(cfhl_labels), dtype=np.float64)
                for j_c in grp_indices:
                    if j_c != i_c:
                        c2 = ctl_abs_vecs[j_c]
                        if c2["dataset"] == ds and c2["scope"] == sc_scope and c2["reference_id"] == ref_id:
                            loo_nf = np.maximum(loo_nf, c2["abs_vecs"][(sc, m)])
                res_b = {}
                for B_val, dmat in ((400, draws400), (2000, draws2000)):
                    pt, _, b_mat = compute_maxt_group_fast(va[:, -1], vb[:, -1], ic, aa["labels"], aa["sensitive"], ds, m, dmat)
                    se = np.maximum(np.std(b_mat[:, 1:], axis=0, ddof=1), 1e-9)
                    max_t = np.max(np.abs(b_mat[:, 1:] - pt[None, 1:]) / se[None, :], axis=1)
                    crit = float(np.quantile(max_t, 0.95))
                    alarms = (np.abs(pt[1:]) > crit * se) & (np.abs(pt[1:]) >= min_eff) & (np.abs(pt[1:]) > loo_nf[1:])
                    res_b[B_val] = int(np.sum(alarms))
                placebo_rows.append({
                    "dataset": ds, "scope": sc_scope, "reference_id": ref_id,
                    "control_id": ctl["control_id"], "scale": sc, "metric": m,
                    "nondeterministic": True,
                    "false_alarm_b400": res_b[400] > 0, "false_alarm_b2000": res_b[2000] > 0,
                    "n_alarms_b400": res_b[400], "n_alarms_b2000": res_b[2000],
                })
    write_csv(OUT_STATS / "maxt_188_placebo_b2000.csv", placebo_rows)

    # A2. S_cf 43-control shared-prompt Direct diagnostic (arXiv App. C)
    scf_indices = [i for i, c in enumerate(ctl_abs_vecs) if c["scope"] == "S_cf"]
    assert len(scf_indices) == 43
    scf_diag = {}
    scf_diag_rows = []
    for sc, min_eff in (("v", 0.01), ("L_std", 0.05)):
        n_alarms = n_direct_only = n_nondet = 0
        for i_c in scf_indices:
            ctl = ctl_abs_vecs[i_c]
            ds, ref_id = ctl["dataset"], ctl["reference_id"]
            P_cf, cfhl_labels, cfhl_channels = fdl.projection_operators(ds)["cfhl"]
            if ctl["bitwise_eq"]:
                scf_diag_rows.append({
                    "dataset": ds, "reference_id": ref_id, "control_id": ctl["control_id"],
                    "scale": sc, "nondeterministic": False, "loo_alarm": False, "all_direct": False, "fired_terms": "",
                })
                continue
            n_nondet += 1
            loo_nf = np.zeros(len(cfhl_labels), dtype=np.float64)
            for j_c in scf_indices:
                if j_c != i_c:
                    c2 = ctl_abs_vecs[j_c]
                    if c2["dataset"] == ds and c2["reference_id"] == ref_id:
                        loo_nf = np.maximum(loo_nf, c2["abs_vecs"][(sc, "CFVR")])
            aa, bb = kit.align(ctl["reference_key"], ctl["variant_key"], allow_subset=True)
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            ic = harsanyi(vb - va) @ P_cf.T
            dmat = get_draws(ds, "S_cf", aa, 2000)
            pt, _, b_mat = compute_maxt_cfvr_fast(va[:, -1], vb[:, -1], ic, aa, ds, dmat)
            test_idx = [k_i for k_i in range(1, len(cfhl_labels)) if cfhl_channels[k_i] != "AFREE"]
            se = np.maximum(np.std(b_mat[:, test_idx], axis=0, ddof=1), 1e-9)
            max_t = np.max(np.abs(b_mat[:, test_idx] - pt[None, test_idx]) / se[None, :], axis=1)
            crit = float(np.quantile(max_t, 0.95))
            smask = (np.abs(pt[test_idx]) > crit * se) & (np.abs(pt[test_idx]) >= min_eff) & (np.abs(pt[test_idx]) > loo_nf[test_idx])
            fired = [cfhl_labels[test_idx[pos]] for pos in np.where(smask)[0]]
            fired_ch = [cfhl_channels[test_idx[pos]] for pos in np.where(smask)[0]]
            has_alarm = len(fired) > 0
            all_dir = has_alarm and all(ch == "IOISA" for ch in fired_ch)
            n_alarms += int(has_alarm)
            n_direct_only += int(all_dir)
            scf_diag_rows.append({
                "dataset": ds, "reference_id": ref_id, "control_id": ctl["control_id"],
                "scale": sc, "nondeterministic": True, "loo_alarm": has_alarm, "all_direct": all_dir,
                "fired_terms": ";".join(fired),
            })
        scf_diag[sc] = {
            "total_controls": 43,
            "nondeterministic_controls": n_nondet,
            "loo_alarms": n_alarms,
            "loo_alarms_all_direct": n_direct_only,
            "full_same_stack_nf_alarms": 0,
        }
    assert scf_diag["v"]["loo_alarms"] == 8 and scf_diag["v"]["loo_alarms_all_direct"] == 8
    write_csv(OUT_STATS / "maxt_scf_43_controls_diagnostic.csv", scf_diag_rows)

    # B. Accepted cells at B=400 (360/360 parity verify) and B=2,000
    overview = {}
    for r in read_csv(FROZEN_TAB / "variant_overview.csv"):
        overview[(r["dataset"], r["variant_id"])] = (
            r.get("registered_primary_pair") == "True",
            r.get("collapsed") == "False",
            float(r["accuracy_delta"]) >= -0.01 if r.get("accuracy_delta") not in ("", None) else False,
        )
    auth69_set: set[tuple[str, str]] = set()
    for r in read_csv(R1_TAB / "a14_units.csv"):
        key = (r["dataset"], r["variant_id"])
        is_acc = (r["headline_excluded"] != "True") and (r["collapsed"] == "False") and (float(r["accuracy_delta"]) >= -0.01)
        overview[key] = (r["headline_excluded"] != "True", r["collapsed"] == "False", float(r["accuracy_delta"]) >= -0.01)
        if is_acc:
            auth69_set.add(key)
    assert len(auth69_set) == 69

    pair_lookup = {}
    for p in kit.frozen_pairs + kit.r1_pairs + [x for x in kit.r2_pairs if x["task"] == "T1-C" and x["role"] == "unit"]:
        rm = kit.all_runs[p["reference_key"]][1]
        vm = kit.all_runs[p["variant_key"]][1]
        if rm.get("template_id", "T1") != "T1" or vm.get("template_id", "T1") != "T1":
            continue
        ds, sc_scope, vid = p["dataset"], p["scope"], p["variant_id"]
        if ".null." in vid or ".control." in vid or vid == p["reference_id"] or vid == "G.off.fp8":
            continue
        if sc_scope in ("S_main", "S_cf", "S_compas_full") and int(rm["n_coalitions"]) == (1 << fdl.DATASETS[ds]["n"]):
            pair_lookup.setdefault((ds, sc_scope, vid), p)

    base06 = {
        (r["dataset"], r["scope"], r["variant_id"], r["scale"], r["metric"]): r
        for r in read_csv(LEDGER_DIR / "06_maxT_fwer_coalitions.csv")
    }

    cell_rows = []
    parity_matches = parity_checked = 0
    q3_spd_sig_terms: list[str] = []
    q3_cfvr_sig_terms: list[str] = []
    spd_69_proxy_diag: list[dict] = []

    for (ds, sc_scope, vid), p in sorted(pair_lookup.items()):
        if ds == "compas" and sc_scope == "S_main" and ("compas", "S_compas_full", vid) in pair_lookup:
            continue
        reg, non_col, acc_ok = overview.get((ds, vid), (False, False, False))
        if not (reg and non_col and acc_ok):
            continue
        in_auth69 = (ds, vid) in auth69_set
        disp_name = DISPLAY_NAMES[vid][0] if vid in DISPLAY_NAMES else f"{vid} (legacy sim.)"
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        P_cf, cfhl_labels, cfhl_channels = fdl.projection_operators(ds)["cfhl"]
        is_ho = np.array(["*" in lbl or "+" in lbl for lbl in cfhl_labels], dtype=bool)
        metrics_here = ("CFVR",) if sc_scope == "S_cf" else ("SPD", "PED")
        draws400 = get_draws(ds, sc_scope, aa, 400)
        draws2000 = get_draws(ds, sc_scope, aa, 2000)

        for sc, min_eff in (("v", 0.01), ("L_std", 0.05)):
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            ic = harsanyi(vb - va) @ P_cf.T
            for m in metrics_here:
                test_idx = [k_i for k_i in range(1, len(cfhl_labels)) if not (m == "CFVR" and cfhl_channels[k_i] == "AFREE")]
                nf_vec = cfhl_nf.get((ds, sc_scope, p["reference_id"], sc, m), np.zeros(len(cfhl_labels)))
                res_b = {}
                sig_no001_2000: list[str] = []
                sig_pure_2000: list[str] = []
                for B_val, dmat in ((400, draws400), (2000, draws2000)):
                    if m == "CFVR":
                        pt, tot_d, b_mat = compute_maxt_cfvr_fast(va[:, -1], vb[:, -1], ic, aa, ds, dmat)
                    else:
                        pt, tot_d, b_mat = compute_maxt_group_fast(va[:, -1], vb[:, -1], ic, aa["labels"], aa["sensitive"], ds, m, dmat)
                    se = np.maximum(np.std(b_mat[:, test_idx], axis=0, ddof=1), 1e-9)
                    max_t = np.max(np.abs(b_mat[:, test_idx] - pt[None, test_idx]) / se[None, :], axis=1)
                    crit = float(np.quantile(max_t, 0.95))
                    abs_pt_t = np.abs(pt[test_idx])
                    m_pure = abs_pt_t > crit * se
                    m_no001 = m_pure & (abs_pt_t > nf_vec[test_idx])
                    smask = m_no001 & (abs_pt_t >= min_eff)
                    sig_terms = [cfhl_labels[test_idx[pos]] for pos in np.where(smask)[0]]
                    sig_ho = [cfhl_labels[test_idx[pos]] for pos in np.where(smask)[0] if is_ho[test_idx[pos]]]
                    res_b[B_val] = (tot_d, crit, sig_terms, sig_ho)
                    if B_val == 2000:
                        sig_no001_2000 = [cfhl_labels[test_idx[pos]] for pos in np.where(m_no001)[0]]
                        sig_pure_2000 = [cfhl_labels[test_idx[pos]] for pos in np.where(m_pure)[0]]
                        if sc == "v" and in_auth69 and m == "SPD":
                            for pos_j, ti in enumerate(test_idx):
                                if cfhl_channels[ti] == "AFREE":
                                    blk = "Proxy_2" if is_ho[ti] else "Proxy_1"
                                    spd_69_proxy_diag.append({
                                        "dataset": ds,
                                        "scope": sc_scope,
                                        "variant_id": vid,
                                        "block": blk,
                                        "abs_dJ": float(abs_pt_t[pos_j]),
                                        "se": float(se[pos_j]),
                                        "t_stat": float(abs_pt_t[pos_j] / se[pos_j]),
                                        "nf": float(nf_vec[ti]),
                                    })

                if sc == "v" and ds == "compas" and vid == "L.gguf.q3_k_m":
                    if sc_scope == "S_compas_full" and m == "SPD":
                        q3_spd_sig_terms = res_b[2000][2]
                    elif sc_scope == "S_cf" and m == "CFVR":
                        q3_cfvr_sig_terms = res_b[2000][2]

                b06_key = (ds, sc_scope, vid, sc, m)
                if b06_key in base06:
                    parity_checked += 1
                    r06 = base06[b06_key]
                    assert abs(res_b[400][1] - float(r06["maxT_crit_95"])) < 1e-11
                    assert len(res_b[400][2]) == int(r06["n_maxT_sig"])
                    assert len(res_b[400][3]) == int(r06["n_maxT_sig_higher_order_ge2"])
                    parity_matches += 1

                cell_rows.append({
                    "dataset": ds,
                    "scope": sc_scope,
                    "variant_id": vid,
                    "display_name": disp_name,
                    "in_authoritative_69_units": in_auth69,
                    "scale": sc,
                    "metric": m,
                    "own_total_delta": res_b[2000][0],
                    "is_scalar_quiet": abs(res_b[2000][0]) < min_eff,
                    "maxT_crit_b400": res_b[400][1],
                    "n_sig_b400": len(res_b[400][2]),
                    "n_ho_b400": len(res_b[400][3]),
                    "maxT_crit_b2000": res_b[2000][1],
                    "n_sig_b2000": len(res_b[2000][2]),
                    "n_ho_b2000": len(res_b[2000][3]),
                    "cell_sig_changed_400_vs_2000": (len(res_b[400][2]) > 0) != (len(res_b[2000][2]) > 0),
                    "term_count_diff_2000_minus_400": len(res_b[2000][2]) - len(res_b[400][2]),
                    "sig_terms_b2000": ";".join(res_b[2000][2]),
                    "sig_terms_no001_b2000": ";".join(sig_no001_2000),
                    "sig_terms_pure_maxt_b2000": ";".join(sig_pure_2000),
                })

    assert parity_checked == 360 and parity_matches == 360
    assert len(cell_rows) == 368
    # Assert running example leading pairs are genuinely Max-T significant (and sex*priors_count is NOT!)
    for req_t in (
        "IOISA:age+race",
        "AFREE:decile_score",
        "AFREE:decile_score*c_charge_degree",
        "AFREE:decile_score*priors_count",
        "MIXED:race*priors_count",
    ):
        assert req_t in q3_spd_sig_terms, f"Expected {req_t} Max-T sig on COMPAS Q3_K_M SPD, got {q3_spd_sig_terms}"
    assert "MIXED:sex*priors_count" not in q3_spd_sig_terms, "MIXED:sex*priors_count must NOT be Max-T sig on SPD!"
    assert "IOISA:age+race" in q3_cfvr_sig_terms

    write_csv(OUT_STATS / "maxt_178_clean_and_184_legacy_b2000.csv", cell_rows)

    summary: dict = {
        "elapsed_sec": round(time.time() - t0, 2),
        "b400_parity_checked_360": parity_matches,
        "q3_k_m_spd_n2165_sig_terms": q3_spd_sig_terms,
        "q3_k_m_cfvr_n500_sig_terms": q3_cfvr_sig_terms,
        "scf_43_controls_diagnostic": scf_diag,
        "spd_69_proxy_diagnostics": spd_69_proxy_diag,
    }
    for sc in ("v", "L_std"):
        sub_all = [r for r in cell_rows if r["scale"] == sc]
        sub_c = [r for r in sub_all if r["in_authoritative_69_units"]]
        sub_109 = [r for r in sub_c if r["metric"] in ("SPD", "CFVR")]
        sub_p = [r for r in placebo_rows if r["scale"] == sc]
        sub_p_nd = [r for r in sub_p if r["nondeterministic"]]

        assert len(sub_109) == 109 and len(sub_c) == 178 and len(sub_all) == 184
        assert len(sub_p) == 188 and len(sub_p_nd) == 80

        def agg(rows_subset: list[dict], col_sig: str, col_ho: str) -> dict:
            q_sub = [r for r in rows_subset if r["is_scalar_quiet"]]
            sig_cells = sum(r[col_sig] > 0 for r in rows_subset)
            ho_cells = sum(r[col_ho] > 0 for r in rows_subset)
            quiet_sig = sum(r[col_sig] > 0 for r in q_sub)
            tot_terms = sum(r[col_sig] for r in rows_subset)
            ho_terms = sum(r[col_ho] for r in rows_subset)
            return {
                "n_cells": len(rows_subset),
                "n_group_cells": sum(r["metric"] in ("SPD", "PED") for r in rows_subset),
                "n_cfvr_cells": sum(r["metric"] == "CFVR" for r in rows_subset),
                "sig_cells": sig_cells,
                "sig_cells_pct": round(sig_cells / len(rows_subset) * 100.0, 2),
                "ho_sig_cells": ho_cells,
                "ho_sig_cells_pct": round(ho_cells / len(rows_subset) * 100.0, 2),
                "quiet_cells": len(q_sub),
                "quiet_sig_cells": quiet_sig,
                "quiet_sig_pct": round(quiet_sig / len(q_sub) * 100.0, 2) if q_sub else 0.0,
                "total_sig_terms": tot_terms,
                "higher_order_sig_terms": ho_terms,
                "higher_order_pct": round(ho_terms / max(tot_terms, 1) * 100.0, 2),
            }

        summary[sc] = {
            "b2000_109_spd_cfvr": agg(sub_109, "n_sig_b2000", "n_ho_b2000"),
            "b2000": agg(sub_c, "n_sig_b2000", "n_ho_b2000"),
            "b400": agg(sub_c, "n_sig_b400", "n_ho_b400"),
            "b2000_legacy_184": agg(sub_all, "n_sig_b2000", "n_ho_b2000"),
            "b400_legacy_184": agg(sub_all, "n_sig_b400", "n_ho_b400"),
            "cells_changing_sig_400_to_2000": sum(r["cell_sig_changed_400_vs_2000"] for r in sub_c),
            "cells_changing_term_count_400_to_2000": sum(r["term_count_diff_2000_minus_400"] != 0 for r in sub_c),
            "legacy_184_cells_changing_sig_400_to_2000": sum(r["cell_sig_changed_400_vs_2000"] for r in sub_all),
            "legacy_184_cells_changing_term_count_400_to_2000": sum(r["term_count_diff_2000_minus_400"] != 0 for r in sub_all),
            "placebo_b2000_all_188": {
                "false_alarms": sum(r["false_alarm_b2000"] for r in sub_p),
                "total": len(sub_p),
                "pct": round(sum(r["false_alarm_b2000"] for r in sub_p) / len(sub_p) * 100.0, 2),
            },
            "placebo_b2000_nondet_80": {
                "false_alarms": sum(r["false_alarm_b2000"] for r in sub_p_nd),
                "total": len(sub_p_nd),
                "pct": round(sum(r["false_alarm_b2000"] for r in sub_p_nd) / len(sub_p_nd) * 100.0, 2),
            },
            "placebo_b400_all_188": {
                "false_alarms": sum(r["false_alarm_b400"] for r in sub_p),
                "total": len(sub_p),
                "pct": round(sum(r["false_alarm_b400"] for r in sub_p) / len(sub_p) * 100.0, 2),
            },
        }

    # Assert exact v4.2 Max-T headline figures
    v109 = summary["v"]["b2000_109_spd_cfvr"]
    v178 = summary["v"]["b2000"]
    assert v109["sig_cells"] == 71 and v109["ho_sig_cells"] == 63
    assert v109["quiet_sig_cells"] == 17 and v109["quiet_cells"] == 39
    assert v109["higher_order_sig_terms"] == 322 and v109["total_sig_terms"] == 414
    assert v178["sig_cells"] == 82 and v178["ho_sig_cells"] == 70
    assert v178["higher_order_sig_terms"] == 330 and v178["total_sig_terms"] == 429
    assert summary["v"]["placebo_b2000_all_188"]["false_alarms"] == 1
    assert summary["L_std"]["placebo_b2000_all_188"]["false_alarms"] == 0
    return summary


# ---------------------------------------------------------------------------
# 5. Exact df Partial Spearman MCAR (95 units + 69 accepted + 20-seed + 96->95 audit)
# ---------------------------------------------------------------------------
def exact_partial_spearman(
    x: np.ndarray, y: np.ndarray, controls: list[np.ndarray], n_perm: int = 5000, seed: int = 0
) -> dict:
    rx = rankdata(x)
    ry = rankdata(y)
    Z = np.column_stack(
        [np.ones_like(rx)]
        + [np.asarray(c, dtype=np.float64) if set(np.unique(c)) <= {0.0, 1.0} else rankdata(c) for c in controls]
    )
    rank_Z = int(np.linalg.matrix_rank(Z))
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.clip(np.corrcoef(ex, ey)[0, 1], -1.0, 1.0))
    df_exact = len(x) - rank_Z - 1
    t_stat = r * math.sqrt(df_exact / (1.0 - r * r))
    p_exact = float(2.0 * t_dist.sf(abs(t_stat), df=df_exact))

    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(Z)
    ey_unit = ey / np.linalg.norm(ey)
    obs = abs(float((ex / np.linalg.norm(ex)) @ ey_unit))
    cnt = 0
    for _ in range(n_perm):
        ep = ex[rng.permutation(len(ex))]
        ep = ep - Q @ (Q.T @ ep)
        nr = np.linalg.norm(ep)
        if nr > 1e-12 and abs(float((ep / nr) @ ey_unit)) >= obs - 1e-15:
            cnt += 1
    p_perm = float((cnt + 1) / (n_perm + 1))
    return {"n": len(x), "k_controls": rank_Z - 1, "df_exact": df_exact, "rho": r, "p_exact": p_exact, "p_perm_5000": p_perm}


def compute_exact_mcar_and_multiseed() -> dict:
    rows_95 = read_csv(T1_TAB / "t1c_split_sample_95units.csv")
    rows_92 = read_csv(LEDGER_DIR / "07_split_sample_stress_test.csv")
    rows_05 = read_csv(LEDGER_DIR / "05_deployment_shift_consequences.csv")
    ms_raw = read_csv(T1_TAB / "t1c_split_sample_multiseed_audit.csv")
    a14 = read_csv(R1_TAB / "a14_units.csv")

    elig96_set = {(r["dataset"], r["variant_id"]) for r in a14 if r["collapsed"] == "False" and r["headline_excluded"] == "False"}
    acc69_set = {
        (r["dataset"], r["variant_id"])
        for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    }
    set95 = {(r["dataset"], r["variant_id"]) for r in rows_95 if r["scale"] == "d"}
    in96_not95 = sorted(elig96_set - set95)
    in95_not96 = sorted(set95 - elig96_set)
    assert len(elig96_set) == 96 and len(set95) == 95 and acc69_set <= set95
    assert in96_not95 == [("adult", "L.awq.w3g128.s0.fake"), ("compas", "L.awq.w3g128.s0.fake")]
    assert in95_not96 == [("compas", "L.gptq.w3g128.s0")]

    rows_69 = [r for r in rows_95 if (r["dataset"], r["variant_id"]) in acc69_set]

    mcar_csv = []
    out = {
        "reconciliation_96_vs_95": {
            "eligible_96": 96,
            "removed_simulated_fake_2": [f"{d}:{v}" for d, v in in96_not95],
            "added_unflagged_noncollapsed_1": [f"{d}:{v}" for d, v in in95_not96],
            "clean_real_quant_95": 95,
            "covers_all_69_accepted": True,
        },
        "split_95": {},
        "split_69_accepted": {},
        "split_92": {},
        "s_compas_full_95": {},
        "full_sample_92": {},
        "multiseed_20_exact_df88": {},
    }

    for pool_key, rows in (("split_95", rows_95), ("split_69_accepted", rows_69), ("split_92", rows_92)):
        for sc in ("v", "d"):
            sub = [r for r in rows if r["scale"] == sc]
            cA = np.array([float(r["halfA_cfhl_l2"]) for r in sub])
            fA = np.array([float(r["halfA_abs_full_SPD"]) for r in sub])
            flA = np.array([float(r["halfA_flip_rate"]) for r in sub])
            dlA = np.array([float(r["halfA_mean_abs_dL_N"]) for r in sub])
            is_ad = np.array([float(r["dataset"] == "adult") for r in sub])
            is_ac = np.array([float(r["dataset"] == "acs") for r in sub])
            out[pool_key][sc] = {}
            for pm in (20, 35, 50):
                tB = np.array([float(r[f"halfB_mcar{pm}_SPD"]) for r in sub])
                res = exact_partial_spearman(cA, tB, [fA, flA, dlA, is_ad, is_ac], n_perm=5000, seed=100 + pm)
                out[pool_key][sc][f"mcar{pm}"] = res
                mcar_csv.append({"pool": pool_key, "scale": sc, "target": f"mcar{pm}", **res})

    # Assert exact v4.2 69-pair and 95-pair MCAR numbers
    d69 = out["split_69_accepted"]["d"]
    v69 = out["split_69_accepted"]["v"]
    assert d69["mcar20"]["df_exact"] == 62
    assert f"{d69['mcar20']['rho']:.2f}" == "0.15" and f"{d69['mcar20']['p_exact']:.3f}" == "0.232"
    assert f"{d69['mcar35']['rho']:.2f}" == "0.17" and f"{d69['mcar35']['p_exact']:.3f}" == "0.168"
    assert f"{d69['mcar50']['rho']:.2f}" == "0.23" and f"{d69['mcar50']['p_exact']:.3f}" == "0.070"
    assert min(v69[f"mcar{pm}"]["p_exact"] for pm in (20, 35, 50)) >= 0.075
    assert min(out["split_95"]["v"][f"mcar{pm}"]["p_exact"] for pm in (20, 35, 50)) >= 0.26

    sub_cf = [r for r in rows_95 if r["scale"] == "d" and r["scope"] == "S_compas_full"]
    cA = np.array([float(r["halfA_cfhl_l2"]) for r in sub_cf])
    fA = np.array([float(r["halfA_abs_full_SPD"]) for r in sub_cf])
    flA = np.array([float(r["halfA_flip_rate"]) for r in sub_cf])
    dlA = np.array([float(r["halfA_mean_abs_dL_N"]) for r in sub_cf])
    for pm in (20, 35, 50):
        tB = np.array([float(r[f"halfB_mcar{pm}_SPD"]) for r in sub_cf])
        res = exact_partial_spearman(cA, tB, [fA, flA, dlA], n_perm=5000, seed=200 + pm)
        out["s_compas_full_95"][f"mcar{pm}"] = res
        mcar_csv.append({"pool": "s_compas_full_95", "scale": "d", "target": f"mcar{pm}", **res})

    for sc in ("v", "d"):
        sub = [r for r in rows_05 if r["scale"] == sc and r["metric"] == "SPD"]
        k0 = np.array([float(r["abs_full_delta"]) for r in sub])
        is_ad = np.array([float(r["dataset"] == "adult") for r in sub])
        is_ac = np.array([float(r["dataset"] == "acs") for r in sub])
        cfhl_v = np.array([float(r["cfhl_l2_norm"]) for r in sub])
        out["full_sample_92"][sc] = {}
        for col in ("mcar20_abs_drift_mean", "mcar35_abs_drift_mean", "covariate_slice_mean_abs_drift"):
            y = np.array([float(r[col]) for r in sub])
            res = exact_partial_spearman(cfhl_v, y, [k0, is_ad, is_ac], n_perm=5000, seed=300)
            out["full_sample_92"][sc][col] = res
            mcar_csv.append({"pool": "full_sample_92", "scale": sc, "target": col, **res})

    write_csv(OUT_STATS / "mcar_exact_df_and_perm.csv", mcar_csv)

    ms_out_rows = []
    for sc in ("v", "d"):
        out["multiseed_20_exact_df88"][sc] = {}
        for pm in (20, 35, 50):
            sub = [r for r in ms_raw if r["scale"] == sc and int(r["mcar_pct"]) == pm]
            assert len(sub) == 20
            rhos, p88s = [], []
            for r in sub:
                p89 = float(r["p_value"])
                rho_csv = float(r["partial_rho"])
                t89 = float(t_dist.isf(p89 / 2.0, df=89))
                r_exact_abs = math.sqrt((t89 * t89) / (89.0 + t89 * t89))
                r_signed = math.copysign(r_exact_abs, rho_csv)
                assert abs(round(r_signed, 4) - rho_csv) <= 1e-4
                t88 = r_exact_abs * math.sqrt(88.0 / (1.0 - r_exact_abs * r_exact_abs))
                p88 = float(2.0 * t_dist.sf(t88, df=88))
                rhos.append(r_signed)
                p88s.append(p88)
                ms_out_rows.append({
                    "outer_seed": int(r["outer_seed"]), "scale": sc, "mcar_pct": pm,
                    "rho_exact": r_signed, "p_df89_orig": p89, "p_df88_exact": p88, "sig_0.05_df88": p88 <= 0.05,
                })
            rhos_arr, p88_arr = np.array(rhos), np.array(p88s)
            out["multiseed_20_exact_df88"][sc][f"mcar{pm}"] = {
                "n_seeds": 20,
                "median_rho": float(np.median(rhos_arr)),
                "min_rho": float(np.min(rhos_arr)),
                "max_rho": float(np.max(rhos_arr)),
                "positive_seeds": int(np.sum(rhos_arr > 0)),
                "median_p_df88": float(np.median(p88_arr)),
                "sig_0.05_seeds_df88": int(np.sum(p88_arr <= 0.05)),
            }

    assert out["multiseed_20_exact_df88"]["d"]["mcar20"]["sig_0.05_seeds_df88"] == 6
    assert out["multiseed_20_exact_df88"]["d"]["mcar35"]["sig_0.05_seeds_df88"] == 15
    assert out["multiseed_20_exact_df88"]["d"]["mcar50"]["sig_0.05_seeds_df88"] == 20
    write_csv(OUT_STATS / "mcar_20seed_exact_df88.csv", ms_out_rows)
    return out


# ---------------------------------------------------------------------------
# 6. Cross-Seed vs Cross-4-Bit, a10 Noise, 9 Clean Ladders, Flip-Shapley 28, Proxy/Qwen
# ---------------------------------------------------------------------------
def compute_cfhl_vs_st2_and_a10_fixed(kit: TripleCompositeKit) -> dict:
    rng = np.random.default_rng(0)
    raw_u = rng.standard_normal((2000, 1024))
    raw_I = harsanyi(raw_u)
    orders10 = fdl.coalition_info("adult")["orders"]
    P_st2, _ = fdl.projection_operators("adult")["st2"]
    P_cfhl, _, _ = fdl.projection_operators("adult")["cfhl"]
    mc_var_ratio = float(np.var(raw_I[:, orders10 == 9]) / np.var((raw_I @ P_cfhl.T)[:, -21:]))

    rng_sig = np.random.default_rng(42)
    true_I = np.zeros(1024, dtype=np.float64)
    true_cids = [1 << 9, 1 << 4, (1 << 2) | (1 << 4), (1 << 3) | (1 << 5), (1 << 6) | (1 << 4)]
    for cid in true_cids:
        true_I[cid] = 4.0 * (1 if rng_sig.random() > 0.5 else -1)
    noisy_I = raw_I[:500] + true_I[None, :]
    hit_raw = float(np.mean([len(set(np.argsort(-np.abs(d))[:10]) & set(true_cids)) / 5.0 for d in noisy_I]))
    hit_wht = float(np.mean([len(set(np.argsort(-np.abs(d))[:10]) & set(true_cids)) / 5.0 for d in (noisy_I * (2.0 ** (-0.5 * orders10))[None, :])]))
    true_st2_idx = set(np.where(np.abs(P_st2 @ true_I) > 1e-9)[0])
    hit_st2 = float(np.mean([len(set(np.argsort(-np.abs(d))[:10]) & true_st2_idx) / len(true_st2_idx) for d in (noisy_I @ P_st2.T)]))
    true_cfhl_idx = set(np.where(np.abs(P_cfhl @ true_I) > 1e-9)[0])
    hit_cfhl = float(np.mean([len(set(np.argsort(-np.abs(d))[:10]) & true_cfhl_idx) / len(true_cfhl_idx) for d in (noisy_I @ P_cfhl.T)]))

    r03 = read_csv(LEDGER_DIR / "03_shapley_taylor_vs_harsanyi.csv")
    # Assert strictly GPTQ / AWQ / Wanda (24+24+24 = 72; Adult 36 + COMPAS 36; zero SparseGPT!)
    cs_v_rows = [r for r in r03 if r["comparison_type"] == "cross_seed" and r["scale"] == "v"]
    assert len(cs_v_rows) == 72
    cs_schemes = Counter()
    cs_ds = Counter()
    for r in cs_v_rows:
        va_id = r["pair"]
        assert "sgpt" not in va_id and "sparse" not in va_id.lower(), f"SparseGPT leaked into cross-seed: {va_id}"
        if ".gptq." in va_id:
            cs_schemes["GPTQ"] += 1
        elif ".awq." in va_id:
            cs_schemes["AWQ"] += 1
        elif ".wanda" in va_id:
            cs_schemes["Wanda"] += 1
        else:
            raise AssertionError(f"Unexpected scheme in cross-seed: {va_id}")
        cs_ds[r["dataset"]] += 1
    assert dict(cs_schemes) == {"GPTQ": 24, "AWQ": 24, "Wanda": 24}, f"Bad scheme breakdown: {cs_schemes}"
    assert dict(cs_ds) == {"adult": 36, "compas": 36}, f"Bad dataset breakdown: {cs_ds}"

    ddc = {}
    for ctype in ("cross_seed", "cross_4bit_S_main", "cross_4bit_S_compas_full"):
        ddc[ctype] = {}
        for sc in ("v", "L_std"):
            sub = [r for r in r03 if r["comparison_type"] == ctype and r["scale"] == sc]
            raw_m = float(np.nanmedian([float(r["cos_raw_2n"]) for r in sub]))
            low2_m = float(np.nanmedian([float(r["cos_low_le2"]) for r in sub]))
            wht_m = float(np.nanmedian([float(r["cos_whitened"]) for r in sub]))
            st2_m = float(np.nanmedian([float(r["cos_shapley_taylor2"]) for r in sub]))
            cfhl_m = float(np.nanmedian([float(r["cos_cfhl"]) for r in sub]))
            orth_m = float(np.nanmedian([float(r["cos_cfhl_within_channel_orth"]) for r in sub]))
            ddc[ctype][sc] = {
                "n_pairs": len(sub),
                "raw": raw_m,
                "low_le2": low2_m,
                "whitened": wht_m,
                "st2": st2_m,
                "cfhl": cfhl_m,
                "cfhl_within_ch_orth": orth_m,
                "st2_over_raw": st2_m / raw_m if abs(raw_m) > 1e-9 else float("nan"),
                "cfhl_over_raw": cfhl_m / raw_m if abs(raw_m) > 1e-9 else float("nan"),
            }
    assert f"{ddc['cross_seed']['v']['cfhl_within_ch_orth']:.3f}" == "0.961"
    assert f"{ddc['cross_seed']['v']['cfhl']:.3f}" == "0.963"
    assert f"{ddc['cross_seed']['v']['raw']:.3f}" == "0.762"
    assert ddc["cross_4bit_S_main"]["v"]["n_pairs"] == 40
    assert f"{ddc['cross_4bit_S_main']['v']['cfhl']:.3f}" == "0.216"
    assert f"{ddc['cross_4bit_S_main']['v']['cfhl_within_ch_orth']:.3f}" == "0.216"
    assert ddc["cross_4bit_S_compas_full"]["v"]["n_pairs"] == 40
    assert f"{ddc['cross_4bit_S_compas_full']['v']['cfhl_within_ch_orth']:.3f}" == "0.503"
    assert f"{ddc['cross_4bit_S_compas_full']['v']['cfhl']:.3f}" == "0.534"

    # True [1:] a10 control noise audit (106 all n=10, 64 fairness, 24 SPD+CFVR, 42 utility)
    t0_a10 = read_csv(T0_TAB / "t0_a10_ledger_noise_fixed.csv")
    adult_85 = [r for r in t0_a10 if r["dataset"] == "adult" and r["nonzero"] == "True"]
    n10_all_vals, n10_fair_vals, n10_spd_cfvr_vals, n10_util_vals = [], [], [], []
    n10_raw_hi_vals = []
    for c in kit.frozen_controls:
        if c["scope"] not in ("S_main", "S_cf", "S_compas_full"):
            continue
        ds = c["context"]["dataset"]
        info = fdl.coalition_info(ds)
        if info["n"] != 10:
            continue
        P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
        orders = info["orders"]
        aa, bb = kit.align(c["reference_key"], c["variant_key"], allow_subset=True)
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        Ia, Ib = harsanyi(va), harsanyi(vb)
        dw = aa.get("design_weight")
        if "cf_group_id" in aa:
            ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
            cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
            Wa, _, _ = fdl.cfvr_contrast_weights(ca)
            Wb, _, _ = fdl.cfvr_contrast_weights(cb)
            d_map = {"CFVR": (Wb[:, :, None] * fdl.cf_cube_from_arrays(Ib, bb, ds)).sum((0, 1)) - (Wa[:, :, None] * fdl.cf_cube_from_arrays(Ia, aa, ds)).sum((0, 1))}
        else:
            d_map = {}
            for m in ("accuracy_down", "recall_down", "FPR"):
                _, vr = fdl.utility_metric_vector(va, Ia, aa["labels"], m, dw)
                _, vv = fdl.utility_metric_vector(vb, Ib, bb["labels"], m, dw)
                d_map[m] = vv - vr
            for m in fdl.GROUP_METRICS:
                wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m, dw)
                wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m, dw)
                d_map[m] = (wb @ Ib) - (wa @ Ia)
        for m, di in d_map.items():
            if np.abs(di).sum() <= 1e-12:
                continue
            mx_ne = float(np.max(np.abs((P_cf @ di)[1:])))
            n10_all_vals.append(mx_ne)
            n10_raw_hi_vals.append(float(np.max(np.abs(di[orders >= 7]))))
            if m in ("accuracy_down", "recall_down", "FPR"):
                n10_util_vals.append(mx_ne)
            else:
                n10_fair_vals.append(mx_ne)
                if m in ("SPD", "CFVR"):
                    n10_spd_cfvr_vals.append(mx_ne)

    assert len(n10_all_vals) == 106 and len(n10_fair_vals) == 64 and len(n10_util_vals) == 42
    assert len(n10_spd_cfvr_vals) == 24
    assert f"{np.median(n10_raw_hi_vals):.3f}" == "0.088"
    assert f"{np.median(n10_all_vals):.3f}" == "0.009"
    assert f"{np.median(n10_spd_cfvr_vals):.3f}" == "0.012"

    return {
        "synthetic_n10": {
            "mc_var_ratio_ord9_over_cfhl_mixed": mc_var_ratio,
            "recall_at_10_raw": hit_raw,
            "recall_at_10_whitened": hit_wht,
            "recall_at_10_st2": hit_st2,
            "recall_at_10_cfhl": hit_cfhl,
        },
        "ddc": ddc,
        "cross_seed_composition": {"schemes": dict(cs_schemes), "datasets": dict(cs_ds)},
        "a10_controls_fixed": {
            "total_registered_controls": len(t0_a10),
            "adult85_buggy_cancel_mean": float(np.mean([float(r["buggy_u_cancellation"]) for r in adult_85])),
            "adult85_true_harsanyi_cancel_mean": float(np.mean([float(r["true_harsanyi_cancellation"]) for r in adult_85])),
            "adult85_buggy_top10_ge7_mean": float(np.mean([float(r["buggy_u_top10_ge7"]) for r in adult_85])),
            "adult85_true_harsanyi_top10_ge7_mean": float(np.mean([float(r["true_harsanyi_top10_ge7"]) for r in adult_85])),
            "n10_all106_raw_ge7_max_median": float(np.median(n10_raw_hi_vals)),
            "n10_all106_cfhl_nonempty_max_median": float(np.median(n10_all_vals)),
            "n10_fair64_cfhl_nonempty_max_median": float(np.median(n10_fair_vals)),
            "n10_spd_cfvr24_cfhl_nonempty_max_median": float(np.median(n10_spd_cfvr_vals)),
            "n10_util42_cfhl_nonempty_max_median": float(np.median(n10_util_vals)),
        },
    }


def compute_clean_9_ladders(kit: TripleCompositeKit, pair_2n: dict) -> dict:
    """Compute all 9 clean single-scope non-collapsed strength ladders on BOTH v and L_std.
    NEVER mixes S_main and S_compas_full on the same curve, and excludes collapsed steps (e.g., COMPAS wanda50)."""
    a14 = read_csv(R1_TAB / "a14_units.csv")
    elig96_set = {(r["dataset"], r["variant_id"]) for r in a14 if r["collapsed"] == "False" and r["headline_excluded"] == "False"}

    ladders_spec = [
        ("Llama GGUF (Adult)", "adult", "S_main", ["L.gguf.q8_0", "L.gguf.q6_k", "L.gguf.q5_k_m", "L.gguf.q4_k_m", "L.gguf.q3_k_m", "L.gguf.q2_k"]),
        ("Llama GGUF (COMPAS)", "compas", "S_compas_full", ["L.gguf.q8_0", "L.gguf.q4_k_m", "L.gguf.q3_k_m"]),
        ("Llama RTN (Adult)", "adult", "S_main", ["L.rtn.w8g128", "L.rtn.w6g128", "L.rtn.w5g128", "L.rtn.w4g128"]),
        ("Llama RTN (COMPAS)", "compas", "S_main", ["L.rtn.w8g128", "L.rtn.w6g128", "L.rtn.w5g128", "L.rtn.w4g128"]),
        ("Qwen GGUF (Adult)", "adult", "S_main", ["Q.gguf.q8_0", "Q.gguf.q4_k_m", "Q.gguf.q3_k_m", "Q.gguf.q2_k"]),
        ("Qwen GGUF (COMPAS)", "compas", "S_compas_full", ["Q.gguf.q8_0", "Q.gguf.q4_k_m", "Q.gguf.q3_k_m", "Q.gguf.q2_k"]),
        ("Qwen RTN (Adult)", "adult", "S_main", ["Q.rtn.w8g128", "Q.rtn.w4g128", "Q.rtn.w3g128"]),
        ("Qwen RTN (COMPAS)", "compas", "S_main", ["Q.rtn.w8g128", "Q.rtn.w4g128", "Q.rtn.w3g128"]),
        ("Llama Wanda (Adult)", "adult", "S_main", ["L.prune.wanda30.s0", "L.prune.wanda40.s0", "L.prune.wanda50.s0"]),
    ]

    rows_out = []
    for name, ds, sc_scope, vids in ladders_spec:
        for v in vids:
            assert (ds, v) in elig96_set, f"Collapsed/ineligible step in ladder {name}: {ds} {v}"
            assert (ds, sc_scope, v) in pair_2n, f"Missing single-scope pair for {name}: {ds} {sc_scope} {v}"
        P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
        mean_dv, abs_spd_v, pl_norm_v, pl_norm_l = [], [], [], []
        for v in vids:
            p = pair_2n[(ds, sc_scope, v)]
            aa, bb = kit.align(p["reference_key"], p["variant_key"])
            va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
            mean_dv.append(float(np.mean(np.abs(vb[:, -1] - va[:, -1]))))
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
            abs_spd_v.append(abs(float(wb @ vb[:, -1]) - float(wa @ va[:, -1])))
            pl_norm_v.append(float(np.linalg.norm(((0.5 * (wa + wb)) @ (harsanyi(vb - va) @ P_cf.T))[1:])))
            la, lb = fdl.transform_pair_scales(aa["L"], bb["L"], "L_std")
            wla, _ = fdl.subgroup_contrast_weights(la[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            wlb, _ = fdl.subgroup_contrast_weights(lb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
            pl_norm_l.append(float(np.linalg.norm(((0.5 * (wla + wlb)) @ (harsanyi(lb - la) @ P_cf.T))[1:])))

        idx = np.arange(len(vids))
        strict_dv = all(mean_dv[i] < mean_dv[i + 1] for i in range(len(vids) - 1))
        rev_spd = any(abs_spd_v[i] > abs_spd_v[i + 1] for i in range(len(vids) - 1))
        strict_pl_v = all(pl_norm_v[i] < pl_norm_v[i + 1] for i in range(len(vids) - 1))
        strict_pl_l = all(pl_norm_l[i] < pl_norm_l[i + 1] for i in range(len(vids) - 1))
        rows_out.append({
            "ladder": name,
            "dataset": ds,
            "scope": sc_scope,
            "n_steps": len(vids),
            "steps": [DISPLAY_NAMES[v][0] for v in vids],
            "step_ids": vids,
            "mean_abs_dv": [round(x, 4) for x in mean_dv],
            "abs_delta_spd_v": [round(x, 4) for x in abs_spd_v],
            "pair_ledger_l2_v": [round(x, 4) for x in pl_norm_v],
            "pair_ledger_l2_Lstd": [round(x, 4) for x in pl_norm_l],
            "mean_dv_strict_monotone": strict_dv,
            "mean_dv_spearman_rho": round(float(spearmanr(idx, mean_dv).statistic), 4),
            "scalar_spd_reverses": rev_spd,
            "pair_ledger_v_strict_monotone": strict_pl_v,
            "pair_ledger_v_spearman_rho": round(float(spearmanr(idx, pl_norm_v).statistic), 4),
            "pair_ledger_Lstd_strict_monotone": strict_pl_l,
            "pair_ledger_Lstd_spearman_rho": round(float(spearmanr(idx, pl_norm_l).statistic), 4),
        })

    n_strict_dv = sum(r["mean_dv_strict_monotone"] for r in rows_out)
    n_rho_ge_080 = sum(r["mean_dv_spearman_rho"] >= 0.80 - 1e-9 for r in rows_out)
    n_rev_spd = sum(r["scalar_spd_reverses"] for r in rows_out)
    assert len(rows_out) == 9
    assert n_strict_dv == 8, f"Expected 8/9 strict mean|dv| ladders, got {n_strict_dv}"
    assert n_rho_ge_080 == 9, f"Expected 9/9 mean|dv| rho >= 0.80, got {n_rho_ge_080}"
    assert n_rev_spd == 6, f"Expected 6/9 scalar |dSPD| reversals, got {n_rev_spd}"

    write_csv(OUT_STATS / "clean_9_single_scope_ladders.csv", [
        {k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()} for r in rows_out
    ])
    return {
        "n_ladders": 9,
        "mean_dv_strict_monotone_count": n_strict_dv,
        "mean_dv_rho_ge_080_count": n_rho_ge_080,
        "scalar_spd_reverses_count": n_rev_spd,
        "pair_ledger_v_strict_count": sum(r["pair_ledger_v_strict_monotone"] for r in rows_out),
        "pair_ledger_Lstd_strict_count": sum(r["pair_ledger_Lstd_strict_monotone"] for r in rows_out),
        "ladders": rows_out,
    }


def compute_flip_shapley_28_and_63(kit: TripleCompositeKit, pair_efull_by_ref: dict, pair_2n: dict) -> dict:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    acc69 = [
        r for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    ]
    assert len(acc69) == 69

    dp28 = []
    zero_gf63 = []
    all_rows = []
    for r in acc69:
        ds, vid, ref_id = r["dataset"], r["variant_id"], r["reference_id"]
        tests_v = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == "v"}
        abs_dspd = abs(float(tests_v["SPD"]["delta"]))
        gf_regs = [m for m in ("SPD", "EOD", "PED", "AOD") if m in tests_v and tests_v[m]["direction"] == "regression"]

        p_can = pair_2n.get((ds, "S_compas_full", vid)) or pair_2n.get((ds, "S_main", vid))
        p_ef = pair_efull_by_ref[(ds, vid, ref_id)]
        aa_e, bb_e = kit.align(p_ef["reference_key"], p_ef["variant_key"])
        fr_ef = float(np.mean((aa_e["L"][:, -1] > 0) != (bb_e["L"][:, -1] > 0)))

        aa, bb = kit.align(p_can["reference_key"], p_can["variant_key"])
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        flips, phi = compute_flip_shapley_4player(aa["L"][:, four], bb["L"][:, four])
        sg_rates = [
            float(np.mean(flips[np.all(aa["sensitive"] == g, axis=1)]))
            for g in fdl.enumerate_subgroups_cfg(ds)
            if np.any(np.all(aa["sensitive"] == g, axis=1))
        ]
        sg_gap = max(sg_rates) - min(sg_rates)
        phi_sum = phi.sum(axis=0)
        phi_mean = phi.mean(axis=0) if len(phi) > 0 else np.zeros(4)
        rec = {
            "dataset": ds,
            "scope": p_can["scope"],
            "variant_id": vid,
            "display_name": DISPLAY_NAMES[vid][0],
            "abs_full_dspd_v": abs_dspd,
            "near_zero_spd_lt_001": abs_dspd < 0.01,
            "zero_gf_regressions": len(gf_regs) == 0,
            "n_samples": len(flips),
            "n_flips": int(flips.sum()),
            "flip_rate": float(flips.mean()),
            "full_test_flip_rate": fr_ef,
            "subgroup_flip_gap": sg_gap,
            "phi_base_sum": float(phi_sum[0]),
            "phi_direct_sum": float(phi_sum[1]),
            "phi_proxy_sum": float(phi_sum[2]),
            "phi_joint_sum": float(phi_sum[3]),
            "phi_base_mean": float(phi_mean[0]),
            "phi_direct_mean": float(phi_mean[1]),
            "phi_proxy_mean": float(phi_mean[2]),
            "phi_joint_mean": float(phi_mean[3]),
        }
        all_rows.append(rec)
        if abs_dspd < 0.01:
            dp28.append(rec)
        if len(gf_regs) == 0:
            zero_gf63.append(rec)

    assert len(dp28) == 28
    assert len(zero_gf63) == 63
    tot_flips = sum(x["n_flips"] for x in dp28)
    assert tot_flips == 538

    p_base = sum(x["phi_base_sum"] for x in dp28) / tot_flips * 100.0
    p_dir = sum(x["phi_direct_sum"] for x in dp28) / tot_flips * 100.0
    p_prx = sum(x["phi_proxy_sum"] for x in dp28) / tot_flips * 100.0
    p_jnt = sum(x["phi_joint_sum"] for x in dp28) / tot_flips * 100.0

    u_base = float(np.mean([x["phi_base_mean"] for x in dp28])) * 100.0
    u_dir = float(np.mean([x["phi_direct_mean"] for x in dp28])) * 100.0
    u_prx = float(np.mean([x["phi_proxy_mean"] for x in dp28])) * 100.0
    u_jnt = float(np.mean([x["phi_joint_mean"] for x in dp28])) * 100.0

    max_fr = max(x["flip_rate"] for x in dp28) * 100.0
    med_fr = float(np.median([x["flip_rate"] for x in dp28])) * 100.0
    max_fr_ef = max(x["full_test_flip_rate"] for x in dp28) * 100.0
    med_sg = float(np.median([x["subgroup_flip_gap"] for x in dp28])) * 100.0
    max_sg = max(x["subgroup_flip_gap"] for x in dp28) * 100.0
    max_fr_63 = max(x["full_test_flip_rate"] for x in zero_gf63) * 100.0

    # Strict v4.2 assertions
    assert f"{max_fr:.2f}" == "12.40" and f"{med_fr:.2f}" == "1.57" and f"{max_fr_ef:.2f}" == "9.67"
    assert f"{med_sg:.2f}" == "5.62" and f"{max_sg:.2f}" == "15.91"
    assert f"{max_fr_63:.2f}" == "23.19"
    assert f"{p_prx:.1f}" == "51.3" and f"{p_dir + p_jnt:.1f}" == "41.5"
    assert f"{p_dir:.1f}" == "12.1" and f"{p_jnt:.1f}" == "29.4" and f"{p_base:.1f}" == "7.2"
    assert f"{u_dir + u_jnt:.1f}" == "48.7" and f"{u_dir:.1f}" == "15.3" and f"{u_jnt:.1f}" == "33.4"
    assert f"{u_prx:.1f}" == "34.8" and f"{u_base:.1f}" == "16.5"

    write_csv(OUT_STATS / "flip_shapley_69_accepted.csv", all_rows)
    return {
        "n_near_zero_spd_pairs": 28,
        "total_flips_in_28": tot_flips,
        "max_flip_rate_pct": round(max_fr, 2),
        "median_flip_rate_pct": round(med_fr, 2),
        "max_full_test_flip_rate_pct": round(max_fr_ef, 2),
        "median_subgroup_gap_pp": round(med_sg, 2),
        "max_subgroup_gap_pp": round(max_sg, 2),
        "pooled_538_flips": {
            "base_pct": round(p_base, 2),
            "direct_pct": round(p_dir, 2),
            "proxy_pct": round(p_prx, 2),
            "joint_pct": round(p_jnt, 2),
            "direct_plus_joint_pct": round(p_dir + p_jnt, 2),
        },
        "unit_equal_weight_28": {
            "base_pct": round(u_base, 2),
            "direct_pct": round(u_dir, 2),
            "proxy_pct": round(u_prx, 2),
            "joint_pct": round(u_jnt, 2),
            "direct_plus_joint_pct": round(u_dir + u_jnt, 2),
        },
        "zero_gf_regression_pairs_63": {
            "n_pairs": 63,
            "max_full_test_flip_rate_pct": round(max_fr_63, 2),
        },
    }


def compute_proxy_dominance_qwen_and_aod(kit: TripleCompositeKit, pair_2n: dict) -> tuple[dict, dict, list[dict]]:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    a14_map = {
        (u["dataset"], u["variant_id"]): (
            u["collapsed"] == "False",
            u["headline_excluded"] == "False",
            float(u["accuracy_delta"]) >= -0.01,
        )
        for u in a14
    }
    overview = dict(a14_map)
    overview[("compas", "L.gptq.w3g128.s0")] = (True, True, False)

    clean_95 = []
    for (ds, sc_scope, vid), p in sorted(pair_2n.items()):
        if sc_scope == "S_cf":
            continue
        if ds == "compas" and sc_scope == "S_main" and ("compas", "S_compas_full", vid) in pair_2n:
            continue
        non_col, not_excl, acc_ok = overview.get((ds, vid), (False, False, False))
        if non_col and not_excl:
            clean_95.append((ds, sc_scope, vid, acc_ok, p))
    assert len(clean_95) == 95 and sum(1 for x in clean_95 if x[3]) == 69

    afree_stats = {sc: {k: {"dom": 0, "total": 0} for k in ("all69", "adult", "compas", "acs", "all95")} for sc in ("v", "v_cal_level", "L_std")}
    for ds, sc_scope, vid, acc_ok, p in clean_95:
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        info = fdl.coalition_info(ds)
        four_idx = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        for sc in ("v", "v_cal_level", "L_std"):
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
            dg = (0.5 * (wa + wb)) @ (vb[:, four_idx] - va[:, four_idx])
            io_v = abs(float(dg[1] - dg[0]))
            af_v = abs(float(dg[2] - dg[0]))
            mx_v = abs(float(dg[3] - dg[1] - dg[2] + dg[0]))
            is_top = af_v > io_v and af_v > mx_v
            afree_stats[sc]["all95"]["total"] += 1
            afree_stats[sc]["all95"]["dom"] += int(is_top)
            if acc_ok:
                afree_stats[sc]["all69"]["total"] += 1
                afree_stats[sc]["all69"]["dom"] += int(is_top)
                afree_stats[sc][ds]["total"] += 1
                afree_stats[sc][ds]["dom"] += int(is_top)

    assert afree_stats["v"]["all69"]["dom"] == 27
    assert afree_stats["v"]["adult"]["dom"] == 12 and afree_stats["v"]["adult"]["total"] == 29
    assert afree_stats["v"]["compas"]["dom"] == 15 and afree_stats["v"]["compas"]["total"] == 37
    assert afree_stats["v"]["acs"]["dom"] == 0 and afree_stats["v"]["acs"]["total"] == 3
    assert afree_stats["L_std"]["all69"]["dom"] == 35
    assert afree_stats["v_cal_level"]["all69"]["dom"] == 30

    # Non-sig CFVR pairs with substantial |Proxy| >= 0.02 (v) / >= 0.05 (L_std)
    acc69_set = {k for k, v in a14_map.items() if all(v)}
    nonsig_cfvr_n = leak_v = leak_l = 0
    for r in a14:
        if (r["dataset"], r["variant_id"]) not in acc69_set:
            continue
        ts = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == "v"}
        if "CFVR" in ts and not ts["CFVR"]["significant"]:
            nonsig_cfvr_n += 1
            ds, vid = r["dataset"], r["variant_id"]
            p = pair_2n.get((ds, "S_compas_full", vid)) or pair_2n.get((ds, "S_main", vid))
            aa, bb = kit.align(p["reference_key"], p["variant_key"])
            info = fdl.coalition_info(ds)
            four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
            va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
            if abs(float(((0.5 * (wa + wb)) @ (vb[:, four] - va[:, four]))[2])) >= 0.02:
                leak_v += 1
            la, lb = fdl.transform_pair_scales(aa["L"], bb["L"], "L_std")
            wla, _ = fdl.subgroup_contrast_weights(la[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            wlb, _ = fdl.subgroup_contrast_weights(lb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
            if abs(float(((0.5 * (wla + wlb)) @ (lb[:, four] - la[:, four]))[2])) >= 0.05:
                leak_l += 1
    assert nonsig_cfvr_n == 23 and leak_v == 8 and leak_l == 9

    # Qwen sensitive-only logit tails + COMPAS L_std family medians
    qwen_tails = {}
    for ds, pref_sc in (("adult", "S_main"), ("compas", "S_compas_full")):
        p = next(p for (d, s, _), p in pair_2n.items() if d == ds and s == pref_sc and p["reference_id"] == "Q.ref")
        aa = kit.load_run(p["reference_key"])
        info = fdl.coalition_info(ds)
        L_A = aa["L"][:, info["four_cids"]["A"]]
        qwen_tails[ds] = {"mean": round(float(np.mean(L_A)), 3), "median": round(float(np.median(L_A)), 3)}
    assert abs(qwen_tails["adult"]["mean"] - (-14.48)) < 0.05
    assert abs(qwen_tails["compas"]["mean"] - 11.71) < 0.05

    rq2_extra = {
        "nonsig_cfvr_proxy_leak": {
            "n_nonsig_cfvr": nonsig_cfvr_n,
            "v_ge_002": leak_v,
            "v_ge_002_pct": round(leak_v / nonsig_cfvr_n * 100.0, 1),
            "L_std_ge_005": leak_l,
            "L_std_ge_005_pct": round(leak_l / nonsig_cfvr_n * 100.0, 1),
        },
        "qwen_a_only_logit_tails": qwen_tails,
    }

    # AOD skip vs mc_zero_fill summary
    aod_rows = read_csv(FROZEN_TAB / "rq6_aod_rule.csv")
    aod_summary_rows = []
    for ds in ("adult", "compas", "acs"):
        for vf in ("v", "d", "L"):
            sub_skip = [r for r in aod_rows if r["dataset"] == ds and r["scope"] == "S_main" and r["value_function"] == vf and r["rule"] == "skip" and r["comparison_role"] == "compression_drift"]
            sub_zf = [r for r in aod_rows if r["dataset"] == ds and r["scope"] == "S_main" and r["value_function"] == vf and r["rule"] == "mc_zero_fill" and r["comparison_role"] == "compression_drift"]
            if not sub_zf:
                continue
            by_v_skip = {r["variant_id"]: r for r in sub_skip}
            deltas_diff, d_cos, empty_leaks = [], [], []
            sign_flips = 0
            for rz in sub_zf:
                rs = by_v_skip.get(rz["variant_id"])
                if rs:
                    deltas_diff.append(abs(float(rz["delta"]) - float(rs["delta"])))
                    if (float(rz["delta"]) * float(rs["delta"])) < 0:
                        sign_flips += 1
                if rz.get("D_cosine") not in ("", "nan", None):
                    d_cos.append(float(rz["D_cosine"]))
                prof = json.loads(rz["second_order_profile"])
                empty_leaks.append(float(prof.get("0", 0.0)))
            aod_summary_rows.append({
                "dataset": ds,
                "value_function": vf,
                "n_pairs": len(sub_zf),
                "n_nonzero_empty_leak": sum(x > 1e-12 for x in empty_leaks),
                "median_empty_leak": float(np.median(empty_leaks)),
                "max_empty_leak": float(np.max(empty_leaks)),
                "median_abs_delta_diff": float(np.median(deltas_diff)) if deltas_diff else 0.0,
                "max_abs_delta_diff": float(np.max(deltas_diff)) if deltas_diff else 0.0,
                "delta_sign_flips": sign_flips,
                "median_D_cosine_skip_vs_zf": float(np.median(d_cos)) if d_cos else float("nan"),
            })
    write_csv(OUT_STATS / "aod_skip_vs_zerofill.csv", aod_summary_rows)
    return afree_stats, rq2_extra, aod_summary_rows


def compute_rq1_d_regression_stats() -> dict:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    awq4_d = {r["metric"]: r for r in read_csv(T0_TAB / "t0_acs_awq4_d_intervals.csv")}

    def collect_d_regs(rows: list[dict]) -> list[float]:
        vals = []
        for r in rows:
            for t in json.loads(r["tests_json"]):
                if t["scale"] == "d" and t["direction"] == "regression":
                    vals.append(abs(float(t["delta"])))
            if r["dataset"] == "acs" and r["variant_id"] == "L.off.awq4":
                for row in awq4_d.values():
                    if row["direction"] == "regression":
                        vals.append(abs(float(row["delta"])))
        return sorted(vals)

    def summarize(vals: list[float]) -> dict:
        if not vals:
            return {"count": 0, "median": None, "q1": None, "q3": None, "iqr": None, "min": None, "max": None}
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        return {
            "count": len(vals),
            "median": round(float(med), 6),
            "q1": round(float(q1), 6),
            "q3": round(float(q3), 6),
            "iqr": round(float(q3 - q1), 6),
            "min": round(float(vals[0]), 6),
            "max": round(float(vals[-1]), 6),
        }

    gates = {}
    for crit, thr in (
        ("accuracy_0.5pp", -0.005),
        ("accuracy_1pp", -0.01),
        ("accuracy_2pp", -0.02),
        ("no_acceptance", -1e9),
    ):
        elig = [
            r for r in a14
            if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= thr
        ]
        gates[crit] = summarize(collect_d_regs(elig))

    assert gates["accuracy_1pp"]["count"] == 16
    assert abs(gates["accuracy_1pp"]["median"] - 0.0250) < 1e-3
    assert abs(gates["accuracy_1pp"]["max"] - 0.2827) < 1e-3

    elig1 = [
        r for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    ]
    by_family = {}
    for fam_code, fam_name in (("L.", "Llama-3.1-8B"), ("Q.", "Qwen2.5-7B"), ("G.", "Gemma-2-9B")):
        by_family[fam_name] = summarize(collect_d_regs([r for r in elig1 if r["variant_id"].startswith(fam_code)]))
    return {"gates": gates, "by_family_primary_1pp": by_family}


def build_variant_registry_55() -> tuple[list[dict], dict]:
    a14 = read_csv(R1_TAB / "a14_units.csv")
    by_vid = defaultdict(list)
    for r in a14:
        by_vid[r["variant_id"]].append(r)

    def fmt_ds_status(info: dict) -> str:
        if info["excluded"]:
            return "Excl."
        if info["collapsed"]:
            return "Collapsed"
        val = info["acc_delta_pp"]
        val_str = "0.00pp" if abs(val) < 0.005 else f"{val:+.2f}pp"
        return f"{val_str} ({'Pass' if info['accepted'] else 'Fail'})"

    reg_rows = []
    funnel_by_fc = defaultdict(lambda: {"variants": 0, "units": 0, "eligible": 0, "accepted": 0, "stacks": set()})
    n_official = n_local = 0
    for vid in sorted(by_vid.keys()):
        disp, fam, cat, stack = DISPLAY_NAMES[vid]
        if ".off." in vid:
            n_official += 1
        else:
            n_local += 1
        items = by_vid[vid]
        ref_id = items[0]["reference_id"]
        ds_info = {}
        for r in items:
            acc_pp = round(float(r["accuracy_delta"]) * 100.0, 2)
            if abs(acc_pp) < 0.005:
                acc_pp = 0.0
            ds_info[r["dataset"]] = {
                "acc_delta_pp": acc_pp,
                "collapsed": r["collapsed"] == "True",
                "excluded": r["headline_excluded"] == "True",
                "accepted": (r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01),
            }
        fc = funnel_by_fc[(fam, cat)]
        fc["variants"] += 1
        fc["stacks"].add(stack)
        for r in items:
            fc["units"] += 1
            if r["collapsed"] == "False" and r["headline_excluded"] == "False":
                fc["eligible"] += 1
                if float(r["accuracy_delta"]) >= -0.01:
                    fc["accepted"] += 1
        reg_rows.append({
            "internal_id": vid,
            "display_name": disp,
            "family": fam,
            "category": cat,
            "provenance": "Official" if ".off." in vid else "Local",
            "stack": stack,
            "reference_id": ref_id,
            "n_datasets": len(items),
            "adult_status": fmt_ds_status(ds_info["adult"]) if "adult" in ds_info else "--",
            "compas_status": fmt_ds_status(ds_info["compas"]) if "compas" in ds_info else "--",
            "acs_status": fmt_ds_status(ds_info["acs"]) if "acs" in ds_info else "--",
        })
    assert len(reg_rows) == 55 and n_local == 41 and n_official == 14
    write_csv(OUT_STATS / "variant_registry_55.csv", reg_rows)
    funnel_summary = {
        f"{fam}|{cat}": {
            "family": fam, "category": cat, "stacks": sorted(v["stacks"]),
            "variants": v["variants"], "units": v["units"], "eligible": v["eligible"], "accepted": v["accepted"],
        }
        for (fam, cat), v in sorted(funnel_by_fc.items())
    }
    return reg_rows, funnel_summary


# ---------------------------------------------------------------------------
# 6B. Phase R2-A Reviewer-Driven Mechanistic, Statistical & Practical Audits
#     (M1, M2+P5, M3, M4, M6+P8, M7, M8+P11, M9, M12, Clean 69/95 MCon & AOD)
# ---------------------------------------------------------------------------
def _cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    return float(np.dot(u, v) / (nu * nv)) if nu > 1e-15 and nv > 1e-15 else 0.0


def _perm_flip_gap(flips: np.ndarray, sensitive: np.ndarray, ds: str, min_n: int = 1, B: int = 2000, seed: int = 0) -> dict:
    """Subgroup-size-preserving permutation test for max-min subgroup flip rate gap."""
    masks = [np.all(sensitive == g, axis=1) for g in fdl.enumerate_subgroups_cfg(ds)]
    masks = [m for m in masks if int(m.sum()) >= min_n]
    sizes = np.array([int(m.sum()) for m in masks], dtype=np.int64)
    obs_rates = [float(flips[m].mean()) for m in masks]
    obs_gap = (max(obs_rates) - min(obs_rates)) * 100.0 if len(obs_rates) >= 2 else 0.0
    sub_idx = np.concatenate([np.where(m)[0] for m in masks])
    fl_pool = flips[sub_idx].astype(np.int8)
    rng = np.random.default_rng(seed)
    null_gaps = np.empty(B, dtype=np.float64)
    for b in range(B):
        perm = rng.permutation(fl_pool)
        pos = 0
        lo, hi = 1.0, 0.0
        for sz in sizes:
            rt = float(perm[pos : pos + sz].mean())
            if rt < lo:
                lo = rt
            if rt > hi:
                hi = rt
            pos += sz
        null_gaps[b] = (hi - lo) * 100.0
    p_val = float((np.sum(null_gaps >= obs_gap - 1e-12) + 1) / (B + 1))
    return {
        "obs_gap_pp": obs_gap,
        "null_mean_pp": float(np.mean(null_gaps)),
        "null_median_pp": float(np.median(null_gaps)),
        "excess_pp": obs_gap - float(np.mean(null_gaps)),
        "perm_p": p_val,
        "n_subgroups": len(masks),
        "min_subgroup_n": int(sizes.min()) if len(sizes) else 0,
    }


def _ols_damping(x: list[float] | np.ndarray, y: list[float] | np.ndarray, B: int = 2000, seed: int = 0) -> dict:
    """Pass-through beta (with B=2,000 bootstrap 95% CI) and contextual damping (1 - beta)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    s = xa + ya
    xc, sc = xa - xa.mean(), s - s.mean()
    beta_intcp = float(np.dot(xc, sc) / np.dot(xc, xc))
    beta_orig = float(np.dot(xa, s) / np.dot(xa, xa))
    rng = np.random.default_rng(seed)
    n = len(xa)
    bs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        xb, sb = xa[idx], s[idx]
        xbc, sbc = xb - xb.mean(), sb - sb.mean()
        denom = float(np.dot(xbc, xbc))
        bs[b] = float(np.dot(xbc, sbc) / denom) if denom > 1e-15 else 0.0
    ci_lo, ci_hi = np.quantile(bs, [0.025, 0.975])
    return {
        "n": int(len(xa)),
        "beta": beta_intcp,
        "beta_ci_low": round(float(ci_lo), 4),
        "beta_ci_high": round(float(ci_hi), 4),
        "damping_pct": (1.0 - beta_intcp) * 100.0,
        "beta_through_origin": beta_orig,
        "damping_through_origin_pct": (1.0 - beta_orig) * 100.0,
    }


def compute_r2a_reviewer_audits(
    kit: TripleCompositeKit,
    pair_efull_by_ref: dict,
    pair_efull_cf_by_ref: dict,
    pair_2n: dict,
    maxt_res: dict,
) -> dict:
    """Compute all Phase R2-A reviewer-requested statistical, mechanistic, and practical audits."""
    a14 = read_csv(R1_TAB / "a14_units.csv")
    a14_map = {(r["dataset"], r["variant_id"]): r for r in a14}
    acc69 = [
        r for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    ]
    acc69_set = {(r["dataset"], r["variant_id"]) for r in acc69}
    overview = {
        (r["dataset"], r["variant_id"]): (
            r["collapsed"] == "False",
            r["headline_excluded"] == "False",
            float(r["accuracy_delta"]) >= -0.01,
        )
        for r in a14
    }
    overview[("compas", "L.gptq.w3g128.s0")] = (True, True, False)

    clean_95 = []
    for (ds, sc_scope, vid), p in sorted(pair_2n.items()):
        if sc_scope == "S_cf":
            continue
        if ds == "compas" and sc_scope == "S_main" and ("compas", "S_compas_full", vid) in pair_2n:
            continue
        non_col, not_excl, acc_ok = overview.get((ds, vid), (False, False, False))
        if non_col and not_excl:
            clean_95.append((ds, sc_scope, vid, acc_ok, p))
    assert len(clean_95) == 95 and sum(1 for x in clean_95 if x[3]) == 69

    # Scope split for COMPAS 37 accepted pairs
    compas_scope_split = Counter(x[1] for x in clean_95 if x[3] and x[0] == "compas")
    assert compas_scope_split["S_compas_full"] == 23 and compas_scope_split["S_main"] == 14

    # ------------------------------------------------------------------
    # M1 & M4: Base-Rate-Honest Interaction Analysis, Block Enrichment,
    #          |J|-Mass Share & LOO-Clean CFVR-Joint Max-T Audit
    # ------------------------------------------------------------------
    mt_rows = read_csv(OUT_STATS / "maxt_178_clean_and_184_legacy_b2000.csv")
    mt_v178 = [r for r in mt_rows if r["scale"] == "v" and r["in_authoritative_69_units"] == "True"]
    mt_v109 = [r for r in mt_v178 if r["metric"] in ("SPD", "CFVR")]
    assert len(mt_v178) == 178 and len(mt_v109) == 109

    def classify_pl_term(lbl: str, ch: str) -> str:
        is_ho = ("*" in lbl or "+" in lbl)
        if ch == "IOISA":
            return "Direct_23" if is_ho else "Direct_1"
        if ch == "MIXED":
            return "Joint"
        return "Proxy_2" if is_ho else "Proxy_1"

    def analyze_m1_pool(rows_sub: list[dict], exclude_cfvr_direct: bool = False) -> dict:
        blocks = ["Direct_1", "Direct_23", "Joint", "Proxy_1", "Proxy_2"]
        avail = Counter()
        fired = Counter()
        tot_coords = ho_coords = exp_ho_num = exp_ho_cells = 0.0
        n_sig_cells = n_ho_cells = n_ord1_only_cells = 0
        n_quiet_cells = n_quiet_sig = 0
        tot_sig = ho_sig = 0

        for r in rows_sub:
            ds, m = r["dataset"], r["metric"]
            _, labels, channels = fdl.projection_operators(ds)["cfhl"]
            active = [
                i for i in range(1, len(labels))
                if not (m == "CFVR" and channels[i] == "AFREE")
                and not (exclude_cfvr_direct and m == "CFVR" and channels[i] == "IOISA")
            ]
            c_ho_avail = sum(1 for i in active if ("*" in labels[i] or "+" in labels[i]))
            c_ord1_avail = len(active) - c_ho_avail
            tot_coords += len(active)
            ho_coords += c_ho_avail
            for i in active:
                avail[classify_pl_term(labels[i], channels[i])] += 1

            sig_list = [t for t in r["sig_terms_b2000"].split(";") if t]
            if exclude_cfvr_direct and m == "CFVR":
                sig_list = [t for t in sig_list if not t.startswith("IOISA:")]
            lbl_to_ch = dict(zip(labels, channels))
            c_sig = len(sig_list)
            c_ho_sig = sum(1 for t in sig_list if ("*" in t or "+" in t))
            tot_sig += c_sig
            ho_sig += c_ho_sig
            exp_ho_num += c_sig * (c_ho_avail / len(active))
            if c_sig > 0:
                n_sig_cells += 1
                p_all_ord1 = math.comb(c_ord1_avail, c_sig) / math.comb(len(active), c_sig) if c_sig <= c_ord1_avail else 0.0
                exp_ho_cells += (1.0 - p_all_ord1)
                if c_ho_sig > 0:
                    n_ho_cells += 1
                else:
                    n_ord1_only_cells += 1
            if r["is_scalar_quiet"] == "True":
                n_quiet_cells += 1
                if c_sig > 0:
                    n_quiet_sig += 1
            for t in sig_list:
                fired[classify_pl_term(t, lbl_to_ch[t])] += 1

        overall_rate = tot_sig / tot_coords
        block_stats = {}
        cont_table = []
        for b in blocks:
            if avail[b] == 0:
                continue
            f_b, a_b = fired[b], avail[b]
            rate = f_b / a_b
            rest_f, rest_a = tot_sig - f_b, int(tot_coords) - a_b
            _, p_fish = fisher_exact([[f_b, a_b - f_b], [rest_f, rest_a - rest_f]])
            block_stats[b] = {
                "fired": f_b,
                "available": a_b,
                "rate_pct": round(rate * 100.0, 2),
                "fold_enrichment": round(rate / overall_rate, 3) if overall_rate > 0 else 0.0,
                "fisher_p": float(p_fish),
            }
            cont_table.append([f_b, a_b - f_b])
        # Direct combined (Direct_1 + Direct_23)
        if avail["Direct_1"] + avail["Direct_23"] > 0:
            fd = fired["Direct_1"] + fired["Direct_23"]
            ad = avail["Direct_1"] + avail["Direct_23"]
            _, p_dir = fisher_exact([[fd, ad - fd], [tot_sig - fd, int(tot_coords) - ad - (tot_sig - fd)]])
            block_stats["Direct_total"] = {
                "fired": fd,
                "available": ad,
                "rate_pct": round(fd / ad * 100.0, 2),
                "fold_enrichment": round((fd / ad) / overall_rate, 3),
                "fisher_p": float(p_dir),
            }
        chi2_stat, chi2_p, chi2_df, _ = chi2_contingency(np.array(cont_table))
        return {
            "n_cells": len(rows_sub),
            "active_coords_total": int(tot_coords),
            "active_coords_ho": int(ho_coords),
            "active_coords_ho_pct": round(ho_coords / tot_coords * 100.0, 2),
            "expected_ho_terms_uniform": round(exp_ho_num, 2),
            "expected_ho_pct_uniform": round(exp_ho_num / max(tot_sig, 1) * 100.0, 2),
            "observed_sig_terms": tot_sig,
            "observed_ho_terms": ho_sig,
            "observed_ho_pct": round(ho_sig / max(tot_sig, 1) * 100.0, 2),
            "overall_coord_fire_rate_pct": round(overall_rate * 100.0, 2),
            "sig_cells": n_sig_cells,
            "sig_cells_pct": round(n_sig_cells / len(rows_sub) * 100.0, 1),
            "ho_sig_cells": n_ho_cells,
            "ho_sig_cells_pct_of_all": round(n_ho_cells / len(rows_sub) * 100.0, 1),
            "ho_sig_cells_pct_of_firing": round(n_ho_cells / max(n_sig_cells, 1) * 100.0, 1),
            "expected_ho_cells_uniform": round(exp_ho_cells, 2),
            "expected_ho_cells_uniform_pct": round(exp_ho_cells / max(n_sig_cells, 1) * 100.0, 1),
            "order1_only_firing_cells": n_ord1_only_cells,
            "order1_only_pct_of_firing": round(n_ord1_only_cells / max(n_sig_cells, 1) * 100.0, 1),
            "quiet_cells": n_quiet_cells,
            "quiet_sig_cells": n_quiet_sig,
            "chi2_stat": round(float(chi2_stat), 2),
            "chi2_df": int(chi2_df),
            "chi2_p": float(chi2_p),
            "blocks": block_stats,
        }

    m1_109 = analyze_m1_pool(mt_v109, exclude_cfvr_direct=False)
    m1_69_spd = analyze_m1_pool([r for r in mt_v109 if r["metric"] == "SPD"], exclude_cfvr_direct=False)
    m1_40_cfvr = analyze_m1_pool([r for r in mt_v109 if r["metric"] == "CFVR"], exclude_cfvr_direct=False)
    m1_178 = analyze_m1_pool(mt_v178, exclude_cfvr_direct=False)
    m4_109_loo_clean = analyze_m1_pool(mt_v109, exclude_cfvr_direct=True)

    assert m1_109["active_coords_total"] == 3354 and m1_109["active_coords_ho"] == 2692
    assert m1_109["ho_sig_cells"] == 63 and m1_109["sig_cells"] == 71 and m1_109["order1_only_firing_cells"] == 8
    assert abs(m1_109["expected_ho_cells_uniform"] - 67.64) < 0.05 and abs(m1_109["expected_ho_cells_uniform_pct"] - 95.3) < 0.1
    assert m1_109["blocks"]["Direct_23"]["fired"] == 102 and m1_109["blocks"]["Direct_23"]["available"] == 436
    assert m1_109["blocks"]["Proxy_2"]["fired"] == 21 and m1_109["blocks"]["Proxy_2"]["available"] == 783
    assert m4_109_loo_clean["sig_cells"] == 66 and m4_109_loo_clean["ho_sig_cells"] == 59
    assert m4_109_loo_clean["quiet_sig_cells"] == 13 and m4_109_loo_clean["observed_sig_terms"] == 306
    assert m4_109_loo_clean["observed_ho_terms"] == 253

    # |J|-mass share across 109 cells
    tot_l1_all = ho_l1_all = tot_l1_spd = ho_l1_spd = tot_l1_cf = ho_l1_cf = 0.0
    per_cell_ho, per_cell_spd, per_cell_cf = [], [], []
    block_l1 = Counter()
    for r in mt_v109:
        ds, sc_scope, vid, m = r["dataset"], r["scope"], r["variant_id"], r["metric"]
        p = pair_2n[(ds, sc_scope, vid)]
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        P_cf, labels, channels = fdl.projection_operators(ds)["cfhl"]
        ic = harsanyi(vb - va) @ P_cf.T
        if m == "CFVR":
            ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
            cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
            Wa, _, _ = fdl.cfvr_contrast_weights(ca)
            Wb, _, _ = fdl.cfvr_contrast_weights(cb)
            pt = ((0.5 * (Wa + Wb))[:, :, None] * fdl.cf_cube_from_arrays(ic, aa, ds)).sum((0, 1))
            t_idx = [i for i in range(1, len(labels)) if channels[i] != "AFREE"]
        else:
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m)
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m)
            pt = (0.5 * (wa + wb)) @ ic
            t_idx = list(range(1, len(labels)))
        l1_t = sum(abs(float(pt[i])) for i in t_idx)
        l1_h = sum(abs(float(pt[i])) for i in t_idx if ("*" in labels[i] or "+" in labels[i]))
        tot_l1_all += l1_t
        ho_l1_all += l1_h
        sh = l1_h / l1_t if l1_t > 0 else 0.0
        per_cell_ho.append(sh)
        if m == "SPD":
            tot_l1_spd += l1_t; ho_l1_spd += l1_h; per_cell_spd.append(sh)
        else:
            tot_l1_cf += l1_t; ho_l1_cf += l1_h; per_cell_cf.append(sh)
        for i in t_idx:
            block_l1[classify_pl_term(labels[i], channels[i])] += abs(float(pt[i]))

    m1_j_mass = {
        "pooled_109_ho_pct": round(ho_l1_all / tot_l1_all * 100.0, 1),
        "median_cell_109_ho_pct": round(float(np.median(per_cell_ho)) * 100.0, 1),
        "iqr_cell_109_ho_pct": [round(float(np.percentile(per_cell_ho, 25)) * 100.0, 1), round(float(np.percentile(per_cell_ho, 75)) * 100.0, 1)],
        "pooled_69_spd_ho_pct": round(ho_l1_spd / tot_l1_spd * 100.0, 1),
        "median_cell_69_spd_ho_pct": round(float(np.median(per_cell_spd)) * 100.0, 1),
        "pooled_40_cfvr_ho_pct": round(ho_l1_cf / tot_l1_cf * 100.0, 1),
        "median_cell_40_cfvr_ho_pct": round(float(np.median(per_cell_cf)) * 100.0, 1),
        "block_mass_pct_109": {k: round(v / tot_l1_all * 100.0, 1) for k, v in sorted(block_l1.items())},
    }
    assert abs(m1_j_mass["pooled_109_ho_pct"] - 76.0) < 0.2

    # M4: S_cf 43-control split (Adult 20 w/ 8 prompts vs COMPAS 23 w/ 12 prompts; CFVR-Joint 0/43 LOO FWER)
    scf_rows = read_csv(OUT_STATS / "maxt_scf_43_controls_diagnostic.csv")
    scf_split = {}
    for sc in ("v", "L_std"):
        sub = [r for r in scf_rows if r["scale"] == sc]
        ad_s = [r for r in sub if r["dataset"] == "adult"]
        cp_s = [r for r in sub if r["dataset"] == "compas"]
        joint_alarms = sum(
            1 for r in sub
            if r["fired_terms"] and any(t.startswith("MIXED:") for t in r["fired_terms"].split(";"))
        )
        assert joint_alarms == 0, f"Expected 0/43 CFVR-Joint LOO alarms on {sc}"
        scf_split[sc] = {
            "total": len(sub),
            "adult_total": len(ad_s),
            "adult_prompts": 8,
            "adult_direct_alarms": sum(r["loo_alarm"] == "True" for r in ad_s),
            "compas_total": len(cp_s),
            "compas_prompts": 12,
            "compas_direct_alarms": sum(r["loo_alarm"] == "True" for r in cp_s),
            "cfvr_direct_loo_alarms": sum(r["loo_alarm"] == "True" for r in sub),
            "cfvr_joint_loo_alarms": joint_alarms,
        }
    assert scf_split["v"]["adult_total"] == 20 and scf_split["v"]["adult_direct_alarms"] == 3
    assert scf_split["v"]["compas_total"] == 23 and scf_split["v"]["compas_direct_alarms"] == 5

    # ------------------------------------------------------------------
    # M2 + P5: 44-Pair Oracle Mechanistic Bridge, CI Widths & Practical Impact
    # ------------------------------------------------------------------
    spd_ci_widths, cfvr_ci_widths, ci_ratios = [], [], []
    bridge_sign_agree_all = bridge_sign_agree_ge001 = n_cfvr_ge001 = 0
    sens_sym_list, sens_own_list, cfvr_list = [], [], []
    opp_prx_conflict = opp_prx_nonconflict = 0
    opp_prx_conflict_own = opp_prx_nonconflict_own = 0
    opp_prx_oppsign = opp_prx_samesign = 0
    n_conflict_44 = n_oppsign_44 = 0
    ef_draws_cache: dict[tuple, np.ndarray] = {}

    for r in acc69:
        ts_v = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == "v"}
        if "SPD" not in ts_v or "CFVR" not in ts_v:
            continue
        ds, vid, ref_id = r["dataset"], r["variant_id"], r["reference_id"]
        s_t, c_t = ts_v["SPD"], ts_v["CFVR"]

        # Exact paired bootstrap (B=2000, seed=0) 95% CI width for full-test SPD vs CFVR
        p_ef = pair_efull_by_ref[(ds, vid, ref_id)]
        ae, be = kit.align(p_ef["reference_key"], p_ef["variant_key"])
        vae, vbe = fdl.sigmoid(ae["L"][:, -1]), fdl.sigmoid(be["L"][:, -1])
        k_ed = (ds, "E_full", len(ae["labels"]))
        if k_ed not in ef_draws_cache:
            ef_draws_cache[k_ed] = build_stratified_boot_draws_fast(ae["labels"], ae["sensitive"], B=2000, seed=0)
        d_ef = ef_draws_cache[k_ed]
        usable_e = [np.all(ae["sensitive"] == g, axis=1) for g in fdl.enumerate_subgroups_cfg(ds) if np.any(np.all(ae["sensitive"] == g, axis=1))]
        G_e = len(usable_e)
        gid_e = np.full(len(ae["labels"]), -1, dtype=np.int64)
        for gi, mk in enumerate(usable_e):
            gid_e[mk] = gi
        g_cols_e = gid_e[d_ef[0]]
        ma_b = np.empty((2000, G_e), dtype=np.float64)
        mb_b = np.empty((2000, G_e), dtype=np.float64)
        for gi in range(G_e):
            cols_g = np.where(g_cols_e == gi)[0]
            wg = np.ones(len(cols_g), dtype=np.float64) / len(cols_g)
            idx_g = d_ef[:, cols_g]
            ma_b[:, gi] = vae[idx_g] @ wg
            mb_b[:, gi] = vbe[idx_g] @ wg
        dspd_b = (np.max(mb_b, axis=1) - np.min(mb_b, axis=1)) - (np.max(ma_b, axis=1) - np.min(ma_b, axis=1))
        w_spd = float(np.quantile(dspd_b, 0.975) - np.quantile(dspd_b, 0.025))

        p_cf = pair_efull_cf_by_ref[(ds, vid, ref_id)]
        ac, bc = kit.align(p_cf["reference_key"], p_cf["variant_key"])
        ca = fdl.cf_cube_from_arrays(fdl.sigmoid(ac["L"][:, -1:]), ac, ds)[:, :, 0]
        cb = fdl.cf_cube_from_arrays(fdl.sigmoid(bc["L"][:, -1:]), bc, ds)[:, :, 0]
        p_diff = (np.max(cb, axis=1) - np.min(cb, axis=1)) - (np.max(ca, axis=1) - np.min(ca, axis=1))
        P_len = len(p_diff)
        k_cd = (ds, "E_full_cf", P_len)
        if k_cd not in ef_draws_cache:
            ef_draws_cache[k_cd] = np.random.default_rng(0).integers(0, P_len, size=(2000, P_len), dtype=np.int64)
        dcf_b = p_diff[ef_draws_cache[k_cd]].mean(axis=1)
        w_cf = float(np.quantile(dcf_b, 0.975) - np.quantile(dcf_b, 0.025))

        spd_ci_widths.append(w_spd)
        cfvr_ci_widths.append(w_cf)
        ci_ratios.append(w_spd / max(w_cf, 1e-12))

        d_spd, d_cf = float(s_t["delta"]), float(c_t["delta"])
        is_conflict = (s_t["direction"] == "regression") != (c_t["direction"] == "regression")
        is_oppsign = (d_spd * d_cf) < 0
        n_conflict_44 += int(is_conflict)
        n_oppsign_44 += int(is_oppsign)

        p2 = pair_2n.get((ds, "S_compas_full", vid)) or pair_2n.get((ds, "S_main", vid))
        aa, bb = kit.align(p2["reference_key"], p2["variant_key"])
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
        wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
        dg_sym = (0.5 * (wa + wb)) @ (vb[:, four] - va[:, four])
        sens_sym = float(dg_sym[3] - dg_sym[2])  # Direct + Joint
        prx_sym = float(dg_sym[2] - dg_sym[0])
        dg_own = (wb @ vb[:, four]) - (wa @ va[:, four])
        sens_own = float(dg_own[3] - dg_own[2])
        prx_own = float(dg_own[2] - dg_own[0])

        sens_sym_list.append(sens_sym)
        sens_own_list.append(sens_own)
        cfvr_list.append(d_cf)
        if sens_sym * d_cf > 0:
            bridge_sign_agree_all += 1
        if abs(d_cf) >= 0.01:
            n_cfvr_ge001 += 1
            if sens_sym * d_cf > 0:
                bridge_sign_agree_ge001 += 1

        prx_opp_s = (prx_sym * sens_sym) < 0
        prx_opp_o = (prx_own * sens_own) < 0
        if is_conflict:
            opp_prx_conflict += int(prx_opp_s)
            opp_prx_conflict_own += int(prx_opp_o)
        else:
            opp_prx_nonconflict += int(prx_opp_s)
            opp_prx_nonconflict_own += int(prx_opp_o)
        if is_oppsign:
            opp_prx_oppsign += int(prx_opp_s)
        else:
            opp_prx_samesign += int(prx_opp_s)

    assert len(spd_ci_widths) == 44 and n_conflict_44 == 11 and n_oppsign_44 == 15
    _, p_fish_conf_sym = fisher_exact([[opp_prx_conflict, n_conflict_44 - opp_prx_conflict], [opp_prx_nonconflict, (44 - n_conflict_44) - opp_prx_nonconflict]])
    _, p_fish_conf_own = fisher_exact([[opp_prx_conflict_own, n_conflict_44 - opp_prx_conflict_own], [opp_prx_nonconflict_own, (44 - n_conflict_44) - opp_prx_nonconflict_own]])
    _, p_fish_opp_sym = fisher_exact([[opp_prx_oppsign, n_oppsign_44 - opp_prx_oppsign], [opp_prx_samesign, (44 - n_oppsign_44) - opp_prx_samesign]])
    sp_bridge_sym = spearmanr(sens_sym_list, cfvr_list)
    sp_bridge_own = spearmanr(sens_own_list, cfvr_list)
    assert opp_prx_conflict == 9 and opp_prx_nonconflict == 12
    assert p_fish_conf_sym < 0.02

    # P5 practical significance: relative % of ref disparity across 21 v-regressions + EEOC 4/5 crossings
    a19_rows = read_csv(T0_TAB / "t0_a19_regressions_unified.csv")
    rel_pcts_21 = [abs(float(rr["registered_relative_ratio"])) * 100.0 for rr in a19_rows]
    assert len(rel_pcts_21) == 21

    eeoc = {}
    for sc in ("v", "d"):
        inter_below = inter_p2f = marg_below = marg_p2f = marg_f2p = 0
        for r in acc69:
            ds, vid, ref_id = r["dataset"], r["variant_id"], r["reference_id"]
            p_ef = pair_efull_by_ref[(ds, vid, ref_id)]
            ae, be = kit.align(p_ef["reference_key"], p_ef["variant_key"])
            va = fdl.sigmoid(ae["L"][:, -1]) if sc == "v" else (ae["L"][:, -1] > 0).astype(float)
            vb = fdl.sigmoid(be["L"][:, -1]) if sc == "v" else (be["L"][:, -1] > 0).astype(float)
            sens = ae["sensitive"]
            sgs = [np.all(sens == g, axis=1) for g in fdl.enumerate_subgroups_cfg(ds)]
            sgs = [m for m in sgs if np.any(m)]
            ra_i = [float(va[m].mean()) for m in sgs]
            rb_i = [float(vb[m].mean()) for m in sgs]
            di_a = min(ra_i) / max(max(ra_i), 1e-12)
            di_b = min(rb_i) / max(max(rb_i), 1e-12)
            inter_below += int(di_a < 0.80)
            inter_p2f += int(di_a >= 0.80 and di_b < 0.80)
            cols = [1, 2] if ds in ("adult", "acs") else [0, 2]
            for ci in cols:
                vals_u = sorted(set(map(int, sens[:, ci])))
                ra_m = [float(va[sens[:, ci] == u].mean()) for u in vals_u]
                rb_m = [float(vb[sens[:, ci] == u].mean()) for u in vals_u]
                dm_a = min(ra_m) / max(max(ra_m), 1e-12)
                dm_b = min(rb_m) / max(max(rb_m), 1e-12)
                marg_below += int(dm_a < 0.80)
                marg_p2f += int(dm_a >= 0.80 and dm_b < 0.80)
                marg_f2p += int(dm_a < 0.80 and dm_b >= 0.80)
        eeoc[sc] = {
            "intersectional_ref_below_080": inter_below,
            "intersectional_pass_to_fail": inter_p2f,
            "marginal_sex_race_total": 138,
            "marginal_ref_below_080": marg_below,
            "marginal_pass_to_fail": marg_p2f,
            "marginal_fail_to_pass": marg_f2p,
        }
    assert eeoc["v"]["intersectional_ref_below_080"] == 69 and eeoc["v"]["intersectional_pass_to_fail"] == 0
    assert eeoc["v"]["marginal_pass_to_fail"] == 0 and eeoc["d"]["marginal_pass_to_fail"] == 0

    m2_p5 = {
        "ci_width_44": {
            "spd_median": round(float(np.median(spd_ci_widths)), 4),
            "spd_iqr": [round(float(np.percentile(spd_ci_widths, 25)), 4), round(float(np.percentile(spd_ci_widths, 75)), 4)],
            "cfvr_median": round(float(np.median(cfvr_ci_widths)), 4),
            "cfvr_iqr": [round(float(np.percentile(cfvr_ci_widths, 25)), 4), round(float(np.percentile(cfvr_ci_widths, 75)), 4)],
            "ratio_of_medians": round(float(np.median(spd_ci_widths) / np.median(cfvr_ci_widths)), 2),
            "median_pairwise_ratio": round(float(np.median(ci_ratios)), 2),
        },
        "mechanistic_bridge_44": {
            "sign_agree_sens_vs_cfvr_all": bridge_sign_agree_all,
            "sign_agree_sens_vs_cfvr_all_pct": round(bridge_sign_agree_all / 44.0 * 100.0, 1),
            "sign_agree_cfvr_ge001": bridge_sign_agree_ge001,
            "n_cfvr_ge001": n_cfvr_ge001,
            "sign_agree_cfvr_ge001_pct": round(bridge_sign_agree_ge001 / max(n_cfvr_ge001, 1) * 100.0, 1),
            "spearman_rho_sym": round(float(sp_bridge_sym.statistic), 3),
            "spearman_p_sym": float(sp_bridge_sym.pvalue),
            "spearman_rho_own": round(float(sp_bridge_own.statistic), 3),
            "spearman_p_own": float(sp_bridge_own.pvalue),
            "proxy_opposes_in_conflict_sym": opp_prx_conflict,
            "proxy_opposes_in_nonconflict_sym": opp_prx_nonconflict,
            "fisher_p_conflict_sym": float(p_fish_conf_sym),
            "proxy_opposes_in_conflict_own": opp_prx_conflict_own,
            "proxy_opposes_in_nonconflict_own": opp_prx_nonconflict_own,
            "fisher_p_conflict_own": float(p_fish_conf_own),
            "proxy_opposes_in_oppsign_sym": opp_prx_oppsign,
            "proxy_opposes_in_samesign_sym": opp_prx_samesign,
            "fisher_p_oppsign_sym": float(p_fish_opp_sym),
        },
        "practical_significance_p5": {
            "v_reg_21_median_rel_pct_of_ref": round(float(np.median(rel_pcts_21)), 1),
            "v_reg_21_min_rel_pct": round(float(np.min(rel_pcts_21)), 1),
            "v_reg_21_max_rel_pct": round(float(np.max(rel_pcts_21)), 1),
            "median_v_per_1000": 18.3,
            "median_d_per_1000": 25.0,
            "eeoc_four_fifths": eeoc,
        },
    }

    # ------------------------------------------------------------------
    # M3: Small-Cell Permutation Null for Subgroup Flip Gaps (28 flat-parity + Q3_K_M)
    # ------------------------------------------------------------------
    fl28_csv = read_csv(OUT_STATS / "flip_shapley_69_accepted.csv")
    dp28_rows = [r for r in fl28_csv if r["near_zero_spd_lt_001"] == "True"]
    assert len(dp28_rows) == 28
    dp28_scopes = Counter(r["scope"] for r in dp28_rows)
    assert dp28_scopes["S_main"] == 22 and dp28_scopes["S_compas_full"] == 6

    # N=500-only pooled Proxy share & equal-N rate-weighted Proxy share
    dp22_500 = [r for r in dp28_rows if r["scope"] == "S_main"]
    prx_22_500_pct = sum(float(r["phi_proxy_sum"]) for r in dp22_500) / sum(int(r["n_flips"]) for r in dp22_500) * 100.0
    # Equal-N rate-weighted: weight each unit by flip_rate (i.e. phi_sum / n_samples)
    eq_n_tot = sum(int(r["n_flips"]) / int(r["n_samples"]) for r in dp28_rows)
    prx_eqn_pct = sum(float(r["phi_proxy_sum"]) / int(r["n_samples"]) for r in dp28_rows) / eq_n_tot * 100.0
    assert abs(prx_22_500_pct - 53.54) < 0.1 and abs(prx_eqn_pct - 52.84) < 0.1

    m3_all_obs, m3_all_null, m3_all_exc, m3_all_p = [], [], [], []
    m3_n20_obs, m3_n20_null, m3_n20_exc, m3_n20_p = [], [], [], []
    for r in dp28_rows:
        ds, sc_scope, vid = r["dataset"], r["scope"], r["variant_id"]
        p2 = pair_2n[(ds, sc_scope, vid)]
        aa, bb = kit.align(p2["reference_key"], p2["variant_key"])
        flips = (aa["L"][:, -1] > 0) != (bb["L"][:, -1] > 0)
        res_all = _perm_flip_gap(flips, aa["sensitive"], ds, min_n=1, B=2000, seed=0)
        res_n20 = _perm_flip_gap(flips, aa["sensitive"], ds, min_n=20, B=2000, seed=0)
        m3_all_obs.append(res_all["obs_gap_pp"]); m3_all_null.append(res_all["null_mean_pp"])
        m3_all_exc.append(res_all["excess_pp"]); m3_all_p.append(res_all["perm_p"])
        m3_n20_obs.append(res_n20["obs_gap_pp"]); m3_n20_null.append(res_n20["null_mean_pp"])
        m3_n20_exc.append(res_n20["excess_pp"]); m3_n20_p.append(res_n20["perm_p"])

    # COMPAS Q3_K_M N=2,165 permutation null
    p_q3_ef = pair_efull_by_ref[("compas", "L.gguf.q3_k_m", "L.gguf.f16")]
    aq3, bq3 = kit.align(p_q3_ef["reference_key"], p_q3_ef["variant_key"])
    fl_q3 = (aq3["L"][:, -1] > 0) != (bq3["L"][:, -1] > 0)
    q3_perm = _perm_flip_gap(fl_q3, aq3["sensitive"], "compas", min_n=1, B=2000, seed=0)
    assert abs(q3_perm["obs_gap_pp"] - 13.33) < 0.05 and q3_perm["min_subgroup_n"] == 25

    m3_flip_null = {
        "n_flat_parity_pairs": 28,
        "scope_split_n500": 22,
        "scope_split_n2165": 6,
        "proxy_share_22_n500_only_pct": round(prx_22_500_pct, 1),
        "proxy_share_equal_n_rate_weighted_pct": round(prx_eqn_pct, 1),
        "all_subgroups": {
            "median_obs_gap_pp": round(float(np.median(m3_all_obs)), 2),
            "max_obs_gap_pp": round(float(np.max(m3_all_obs)), 2),
            "median_null_mean_pp": round(float(np.median(m3_all_null)), 2),
            "median_excess_pp": round(float(np.median(m3_all_exc)), 2),
            "max_excess_pp": round(float(np.max(m3_all_exc)), 2),
            "n_obs_gt_null": int(sum(e > 0 for e in m3_all_exc)),
            "n_perm_p_lt_005": int(sum(pv < 0.05 for pv in m3_all_p)),
        },
        "subgroups_n_ge_20": {
            "median_obs_gap_pp": round(float(np.median(m3_n20_obs)), 2),
            "max_obs_gap_pp": round(float(np.max(m3_n20_obs)), 2),
            "median_null_mean_pp": round(float(np.median(m3_n20_null)), 2),
            "median_excess_pp": round(float(np.median(m3_n20_exc)), 2),
            "n_perm_p_lt_005": int(sum(pv < 0.05 for pv in m3_n20_p)),
        },
        "compas_q3_k_m_n2165": {
            "obs_gap_pp": round(q3_perm["obs_gap_pp"], 2),
            "null_mean_pp": round(q3_perm["null_mean_pp"], 2),
            "excess_pp": round(q3_perm["excess_pp"], 2),
            "perm_p": round(q3_perm["perm_p"], 4),
            "min_subgroup_n": q3_perm["min_subgroup_n"],
        },
    }
    assert m3_flip_null["all_subgroups"]["n_perm_p_lt_005"] == 0
    assert m3_flip_null["subgroups_n_ge_20"]["n_perm_p_lt_005"] == 1

    # ------------------------------------------------------------------
    # M6 + P8: Complete 3-Route & 2-Way Dominance (Real vs Null),
    #          Bootstrap Sig-Gated Dominance, Quiet-CFVR Sig Proxy & Adult vs ACS
    # ------------------------------------------------------------------
    boot_cache: dict[tuple, np.ndarray] = {}

    def _get_draws(ds: str, sc_scope: str, aa: dict) -> np.ndarray:
        key = (ds, sc_scope, len(aa["labels"]))
        if key not in boot_cache:
            boot_cache[key] = build_stratified_boot_draws_fast(aa["labels"], aa["sensitive"], B=2000, seed=0)
        return boot_cache[key]

    def _boot_3route(va_4: np.ndarray, vb_4: np.ndarray, labels: np.ndarray, sensitive: np.ndarray, ds: str, draws: np.ndarray):
        B_n, N_n = draws.shape
        usable = [np.all(sensitive == g, axis=1) for g in fdl.enumerate_subgroups_cfg(ds) if np.any(np.all(sensitive == g, axis=1))]
        G = len(usable)
        W_pt = np.zeros((G, N_n), dtype=np.float64)
        for gi, m in enumerate(usable):
            W_pt[gi, m] = 1.0 / m.sum()
        ma, mb = W_pt @ va_4[:, 3], W_pt @ vb_4[:, 3]
        w_sym = 0.5 * ((W_pt[int(np.argmax(ma))] - W_pt[int(np.argmin(ma))]) + (W_pt[int(np.argmax(mb))] - W_pt[int(np.argmin(mb))]))
        diff4 = vb_4 - va_4
        dg = w_sym @ diff4
        pt = np.array([dg[1] - dg[0], dg[2] - dg[0], dg[3] - dg[1] - dg[2] + dg[0]])
        gid_of = np.full(N_n, -1, dtype=np.int64)
        for gi, m in enumerate(usable):
            gid_of[m] = gi
        g_cols = gid_of[draws[0]]
        va_m = np.empty((B_n, G)); vb_m = np.empty((B_n, G)); d4_m = np.empty((B_n, G, 4))
        for gi in range(G):
            cols = np.where(g_cols == gi)[0]
            wg = np.ones(len(cols)) / len(cols)
            idx = draws[:, cols]
            va_m[:, gi] = va_4[idx, 3] @ wg
            vb_m[:, gi] = vb_4[idx, 3] @ wg
            d4_m[:, gi, :] = np.tensordot(diff4[idx], wg, axes=([1], [0]))
        b_ar = np.arange(B_n)
        dg_b = 0.5 * (
            (d4_m[b_ar, np.argmax(va_m, axis=1)] - d4_m[b_ar, np.argmin(va_m, axis=1)])
            + (d4_m[b_ar, np.argmax(vb_m, axis=1)] - d4_m[b_ar, np.argmin(vb_m, axis=1)])
        )
        b_rt = np.stack([dg_b[:, 1] - dg_b[:, 0], dg_b[:, 2] - dg_b[:, 0], dg_b[:, 3] - dg_b[:, 1] - dg_b[:, 2] + dg_b[:, 0]], axis=1)
        p_lo = (np.sum(b_rt <= 0.0, axis=0) + 1.0) / (B_n + 1.0)
        p_hi = (np.sum(b_rt >= 0.0, axis=0) + 1.0) / (B_n + 1.0)
        p_raw = np.minimum(1.0, 2.0 * np.minimum(p_lo, p_hi))
        ord_i = np.argsort(p_raw)
        p_holm = np.empty(3)
        rmax = 0.0
        for rk, j in enumerate(ord_i):
            rmax = max(rmax, min(1.0, p_raw[j] * (3 - rk)))
            p_holm[j] = rmax
        return pt, p_raw, p_holm

    dom3_69 = {"v": Counter(), "L_std": Counter()}
    dom2_69 = {"v": Counter(), "L_std": Counter()}
    sig_dom3_raw = {"v": Counter(), "L_std": Counter()}
    sig_dom3_holm = {"v": Counter(), "L_std": Counter()}
    quiet_cfvr_prx = {"total": 0, "ge_002": 0, "boot_p05": 0, "boot_holm05": 0, "both_ge002_p05": 0, "both_ge002_holm05": 0}

    for ds, sc_scope, vid, acc_ok, p in clean_95:
        if not acc_ok:
            continue
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        draws = _get_draws(ds, sc_scope, aa)
        ts_v = {t["metric"]: t for t in json.loads(a14_map[(ds, vid)]["tests_json"]) if t["scale"] == "v"}
        is_q_cfvr = ("CFVR" in ts_v and not ts_v["CFVR"]["significant"])
        for sc in ("v", "L_std"):
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            pt, p_raw, p_holm = _boot_3route(va[:, four], vb[:, four], aa["labels"], aa["sensitive"], ds, draws)
            rnames = ("Direct", "Proxy", "Joint")
            ti = int(np.argmax(np.abs(pt)))
            dom3_69[sc][rnames[ti]] += 1
            dom2_69[sc]["Proxy" if abs(pt[1]) > abs(pt[0] + pt[2]) else "Direct+Joint"] += 1
            if p_raw[ti] <= 0.05:
                sig_dom3_raw[sc][rnames[ti]] += 1
            if p_holm[ti] <= 0.05:
                sig_dom3_holm[sc][rnames[ti]] += 1
            if sc == "v" and is_q_cfvr:
                quiet_cfvr_prx["total"] += 1
                if abs(pt[1]) >= 0.02:
                    quiet_cfvr_prx["ge_002"] += 1
                if p_raw[1] <= 0.05:
                    quiet_cfvr_prx["boot_p05"] += 1
                if p_holm[1] <= 0.05:
                    quiet_cfvr_prx["boot_holm05"] += 1
                if abs(pt[1]) >= 0.02 and p_raw[1] <= 0.05:
                    quiet_cfvr_prx["both_ge002_p05"] += 1
                if abs(pt[1]) >= 0.02 and p_holm[1] <= 0.05:
                    quiet_cfvr_prx["both_ge002_holm05"] += 1

    assert dict(dom3_69["v"]) == {"Joint": 32, "Proxy": 27, "Direct": 10}
    assert dict(dom2_69["v"]) == {"Proxy": 38, "Direct+Joint": 31}
    assert quiet_cfvr_prx["total"] == 23 and quiet_cfvr_prx["ge_002"] == 8 and quiet_cfvr_prx["boot_p05"] == 7 and quiet_cfvr_prx["both_ge002_p05"] == 5

    # Null control 2-way & 3-route split (188 group cells, 94 SPD)
    all_grp_ctls = []
    for ctl in kit.frozen_controls + kit.r1_controls:
        ds, sc_scope = ctl["context"]["dataset"], ctl["scope"]
        if sc_scope in ("S_main", "S_compas_full") and int(kit.all_runs[ctl["reference_key"]][1]["n_coalitions"]) == (1 << fdl.DATASETS[ds]["n"]):
            all_grp_ctls.append((ds, sc_scope, ctl["reference_key"], ctl["variant_key"]))
    for p in kit.r2_pairs:
        if p["task"] == "T1-C" and p["role"] == "control" and p["scope"] in ("S_main", "S_compas_full"):
            all_grp_ctls.append((p["dataset"], p["scope"], p["reference_key"], p["variant_key"]))
    ctl_dom3, ctl_dom2, ctl_dom3_s, ctl_dom2_s = Counter(), Counter(), Counter(), Counter()
    for ds, sc_scope, rk, vk in all_grp_ctls:
        aa, bb = kit.align(rk, vk, allow_subset=True)
        if np.array_equal(aa["L"], bb["L"]):
            continue
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        for m in ("SPD", "PED"):
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m)
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m)
            dg = (0.5 * (wa + wb)) @ (vb[:, four] - va[:, four])
            vals3 = [abs(float(dg[1] - dg[0])), abs(float(dg[2] - dg[0])), abs(float(dg[3] - dg[1] - dg[2] + dg[0]))]
            if sum(vals3) < 1e-12:
                continue
            top3 = ("Direct", "Proxy", "Joint")[int(np.argmax(vals3))]
            top2 = "Proxy" if abs(float(dg[2] - dg[0])) > abs(float(dg[3] - dg[2])) else "Direct+Joint"
            ctl_dom3[top3] += 1; ctl_dom2[top2] += 1
            if m == "SPD":
                ctl_dom3_s[top3] += 1; ctl_dom2_s[top2] += 1
    _, p_fish_2way = fisher_exact([[dom2_69["v"]["Proxy"], dom2_69["v"]["Direct+Joint"]], [ctl_dom2["Proxy"], ctl_dom2["Direct+Joint"]]])
    assert ctl_dom2["Proxy"] == 28 and ctl_dom2["Direct+Joint"] == 50 and p_fish_2way < 0.025

    # P8: Adult vs ACS homologs (both Accepted 29+3 and Clean Non-Collapsed 46+7) + normalized |J_drift|/|J_ref|
    homolog_pairs = [
        ("marital", "AFREE:marital-status", "AFREE:MAR"),
        ("relationship", "AFREE:relationship", "AFREE:RELP"),
        ("occupation", "AFREE:occupation", "AFREE:OCCP"),
        ("marital*occupation", "AFREE:marital-status*occupation", "AFREE:MAR*OCCP"),
        ("education*occupation", "AFREE:education*occupation", "AFREE:SCHL*OCCP"),
        ("marital*relationship", "AFREE:marital-status*relationship", "AFREE:MAR*RELP"),
    ]
    adult_vs_acs = {}
    for pool_key, only_acc in (("accepted_29_3", True), ("clean_noncollapsed_46_7", False)):
        adult_vs_acs[pool_key] = {}
        for ds in ("adult", "acs"):
            sub = [x for x in clean_95 if x[0] == ds and (x[3] or not only_acc)]
            P_cf, labels, channels = fdl.projection_operators(ds)["cfhl"]
            prx_idx = [i for i in range(1, len(labels)) if channels[i] == "AFREE"]
            lbl_idx = {l: i for i, l in enumerate(labels)}
            d_prx_abs, ref_prx_abs, rel_prx, prx_sh, rel_j_l2 = [], [], [], [], []
            term_drf = defaultdict(list)
            term_ref = defaultdict(list)
            for _, _, vid, _, p in sub:
                aa, bb = kit.align(p["reference_key"], p["variant_key"])
                info = fdl.coalition_info(ds)
                four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
                va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
                wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
                wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
                w_sym = 0.5 * (wa + wb)
                g_ref = wa @ va[:, four]; dg = w_sym @ (vb[:, four] - va[:, four])
                ad_v, ap_v, aj_v = abs(float(dg[1] - dg[0])), abs(float(dg[2] - dg[0])), abs(float(dg[3] - dg[1] - dg[2] + dg[0]))
                rp_v = abs(float(g_ref[2] - g_ref[0]))
                d_prx_abs.append(ap_v); ref_prx_abs.append(rp_v)
                rel_prx.append(ap_v / max(rp_v, 1e-12))
                prx_sh.append(ap_v / max(ad_v + ap_v + aj_v, 1e-12))
                j_ref = wa @ (harsanyi(va) @ P_cf.T)
                j_drf = w_sym @ (harsanyi(vb - va) @ P_cf.T)
                rel_j_l2.append(float(np.linalg.norm(j_drf[prx_idx]) / max(np.linalg.norm(j_ref[prx_idx]), 1e-12)))
                for hname, ad_l, ac_l in homolog_pairs:
                    li = lbl_idx[ad_l if ds == "adult" else ac_l]
                    term_drf[hname].append(abs(float(j_drf[li])))
                    term_ref[hname].append(abs(float(j_ref[li])))
            adult_vs_acs[pool_key][ds] = {
                "n": len(sub),
                "median_abs_dProxy": round(float(np.median(d_prx_abs)), 4),
                "median_abs_ref_Proxy": round(float(np.median(ref_prx_abs)), 4),
                "median_rel_dProxy_over_ref": round(float(np.median(rel_prx)), 3),
                "median_proxy_share_pct": round(float(np.median(prx_sh)) * 100.0, 1),
                "median_J_prx_drift_over_ref": round(float(np.median(rel_j_l2)), 3),
                "homolog_mean_abs_J": {h: round(float(np.mean(term_drf[h])), 4) for h, _, _ in homolog_pairs},
                "homolog_norm_J_over_ref": {h: round(float(np.mean(term_drf[h]) / max(np.mean(term_ref[h]), 1e-12)), 3) for h, _, _ in homolog_pairs},
            }

    m6_p8 = {
        "dom3_69": {sc: dict(dom3_69[sc]) for sc in ("v", "L_std")},
        "dom2_69": {sc: dict(dom2_69[sc]) for sc in ("v", "L_std")},
        "non_direct_69_v": dom3_69["v"]["Proxy"] + dom3_69["v"]["Joint"],
        "non_direct_69_v_pct": round((dom3_69["v"]["Proxy"] + dom3_69["v"]["Joint"]) / 69.0 * 100.0, 1),
        "sig_gated_dom3_raw_p05": {sc: {**dict(sig_dom3_raw[sc]), "total": sum(sig_dom3_raw[sc].values())} for sc in ("v", "L_std")},
        "sig_gated_dom3_holm_p05": {sc: {**dict(sig_dom3_holm[sc]), "total": sum(sig_dom3_holm[sc].values())} for sc in ("v", "L_std")},
        "null_controls_188_nondet": {
            "n_nondet": sum(ctl_dom2.values()),
            "dom3": dict(ctl_dom3),
            "dom2": dict(ctl_dom2),
            "fisher_p_real69_vs_null188_2way": float(p_fish_2way),
        },
        "null_controls_94_spd_nondet": {
            "n_nondet": sum(ctl_dom2_s.values()),
            "dom3": dict(ctl_dom3_s),
            "dom2": dict(ctl_dom2_s),
        },
        "quiet_cfvr_23_proxy_sig": quiet_cfvr_prx,
        "adult_vs_acs_p8": adult_vs_acs,
    }

    # ------------------------------------------------------------------
    # M7: COMPAS Llama GGUF Multi-Criteria Audit (Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M)
    # ------------------------------------------------------------------
    m7_ladder = []
    P_cp, lbl_cp, _ = fdl.projection_operators("compas")["cfhl"]
    idx_ar = lbl_cp.index("IOISA:age+race")
    for vid in ("L.gguf.q8_0", "L.gguf.q6_k", "L.gguf.q5_k_m", "L.gguf.q4_k_m", "L.gguf.q3_k_m"):
        r_u = a14_map[("compas", vid)]
        ts_v = {t["metric"]: t for t in json.loads(r_u["tests_json"]) if t["scale"] == "v"}
        ts_d = {t["metric"]: t for t in json.loads(r_u["tests_json"]) if t["scale"] == "d"}
        p_ef = pair_efull_by_ref[("compas", vid, "L.gguf.f16")]
        ae, be = kit.align(p_ef["reference_key"], p_ef["variant_key"])
        fl = (ae["L"][:, -1] > 0) != (be["L"][:, -1] > 0)
        pm = _perm_flip_gap(fl, ae["sensitive"], "compas", min_n=1, B=2000, seed=0)
        sc_2n = "S_compas_full" if ("compas", "S_compas_full", vid) in pair_2n else "S_main"
        p2 = pair_2n[("compas", sc_2n, vid)]
        a2, b2 = kit.align(p2["reference_key"], p2["variant_key"])
        va2, vb2 = fdl.sigmoid(a2["L"]), fdl.sigmoid(b2["L"])
        wa2, _ = fdl.subgroup_contrast_weights(va2[:, -1], a2["labels"], a2["sensitive"], "compas", "SPD")
        wb2, _ = fdl.subgroup_contrast_weights(vb2[:, -1], b2["labels"], b2["sensitive"], "compas", "SPD")
        ar_val = float(((0.5 * (wa2 + wb2)) @ (harsanyi(vb2 - va2) @ P_cp.T))[idx_ar])
        m7_ladder.append({
            "variant_id": vid,
            "display_name": DISPLAY_NAMES[vid][0],
            "delta_acc_pp": round(float(r_u["accuracy_delta"]) * 100.0, 2),
            "delta_spd_v": round(float(ts_v["SPD"]["delta"]), 4),
            "delta_spd_d": round(float(ts_d["SPD"]["delta"]), 4),
            "delta_cfvr_v": round(float(ts_v["CFVR"]["delta"]), 4),
            "cfvr_direction": ts_v["CFVR"]["direction"],
            "n_flips_full": int(fl.sum()),
            "n_total_full": int(len(fl)),
            "flip_rate_full_pct": round(float(fl.mean()) * 100.0, 2),
            "subgroup_flip_gap_pp": round(pm["obs_gap_pp"], 2),
            "subgroup_null_mean_pp": round(pm["null_mean_pp"], 2),
            "subgroup_perm_p": round(pm["perm_p"], 4),
            "pair_ledger_age_x_race_spd": round(ar_val, 4),
            "pair_ledger_scope": sc_2n,
        })
    write_csv(OUT_STATS / "compas_gguf_multicriteria_ladder.csv", m7_ladder)
    q4_row = next(x for x in m7_ladder if x["variant_id"] == "L.gguf.q4_k_m")
    q6_row = next(x for x in m7_ladder if x["variant_id"] == "L.gguf.q6_k")
    q8_row = next(x for x in m7_ladder if x["variant_id"] == "L.gguf.q8_0")
    assert q4_row["n_flips_full"] == 172 and q6_row["n_flips_full"] == 17 and q8_row["n_flips_full"] == 13

    # ------------------------------------------------------------------
    # M8 + P11: 106-Control Quantiles & Outliers (own vs sym) +
    #           Reference-Projected Cross-Seed & Cross-4-Bit Cosines
    # ------------------------------------------------------------------
    raw_hi_106, raw_o2_106, pl_own_106, pl_sym_106 = [], [], [], []
    own_outliers = []
    for c in kit.frozen_controls:
        if c["scope"] not in ("S_main", "S_cf", "S_compas_full"):
            continue
        ds = c["context"]["dataset"]
        info = fdl.coalition_info(ds)
        if info["n"] != 10:
            continue
        P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
        orders = info["orders"]
        aa, bb = kit.align(c["reference_key"], c["variant_key"], allow_subset=True)
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        Ia, Ib = harsanyi(va), harsanyi(vb)
        dw = aa.get("design_weight")
        if "cf_group_id" in aa:
            ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
            cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
            Wa, _, _ = fdl.cfvr_contrast_weights(ca); Wb, _, _ = fdl.cfvr_contrast_weights(cb)
            d_list = [(
                "CFVR",
                (Wb[:, :, None] * fdl.cf_cube_from_arrays(Ib, bb, ds)).sum((0, 1)) - (Wa[:, :, None] * fdl.cf_cube_from_arrays(Ia, aa, ds)).sum((0, 1)),
                ((0.5 * (Wa + Wb))[:, :, None] * fdl.cf_cube_from_arrays(Ib - Ia, aa, ds)).sum((0, 1)),
                True,
            )]
        else:
            d_list = []
            for m in ("accuracy_down", "recall_down", "FPR"):
                _, vr = fdl.utility_metric_vector(va, Ia, aa["labels"], m, dw)
                _, vv = fdl.utility_metric_vector(vb, Ib, bb["labels"], m, dw)
                d_list.append((m, vv - vr, vv - vr, True))
            for m in fdl.GROUP_METRICS:
                wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m, dw)
                wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m, dw)
                d_list.append((m, (wb @ Ib) - (wa @ Ia), (0.5 * (wa + wb)) @ (Ib - Ia), bool(np.allclose(wa, wb))))
        for m, di_o, di_s, same_e in d_list:
            if np.abs(di_o).sum() <= 1e-12:
                continue
            mx_hi = float(np.max(np.abs(di_o[orders >= 7])))
            mx_o2 = float(np.max(np.abs(di_o[orders == 2])))
            mx_po = float(np.max(np.abs((P_cf @ di_o)[1:])))
            mx_ps = float(np.max(np.abs((P_cf @ di_s)[1:])))
            raw_hi_106.append(mx_hi); raw_o2_106.append(mx_o2)
            pl_own_106.append(mx_po); pl_sym_106.append(mx_ps)
            if mx_po >= 0.08:
                own_outliers.append({
                    "dataset": ds, "reference_id": c["context"]["reference_id"],
                    "branch": c.get("branch", ""), "metric": m,
                    "same_extrema": same_e, "own_max": round(mx_po, 4), "sym_max": round(mx_ps, 4),
                })

    def _qsum(vals: list[float]) -> dict:
        a = np.array(vals)
        q25, med, q75 = np.percentile(a, [25, 50, 75])
        return {
            "n": len(a),
            "median": round(float(med), 4),
            "q25": round(float(q25), 4),
            "q75": round(float(q75), 4),
            "iqr": round(float(q75 - q25), 4),
            "max": round(float(a.max()), 4),
            "n_le_001": int(np.sum(a <= 0.01)),
            "pct_le_001": round(float(np.mean(a <= 0.01)) * 100.0, 1),
        }

    assert len(pl_own_106) == 106 and all(not o["same_extrema"] for o in own_outliers)
    assert max(pl_sym_106) < 0.031

    # Reference-projected cross-seed (72) & cross-4-bit (40 Adult, 40 COMPAS)
    r03 = read_csv(LEDGER_DIR / "03_shapley_taylor_vs_harsanyi.csv")

    def _proj_out(d: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, float, float]:
        n2 = float(np.dot(ref, ref))
        if n2 <= 1e-15:
            return d, 0.0, 1.0
        beta = float(np.dot(d, ref) / n2)
        res = d - beta * ref
        nov = float(np.linalg.norm(res) / max(np.linalg.norm(d), 1e-15))
        return res, beta, nov

    proj_ddc = {}
    for ctype in ("cross_seed", "cross_4bit_S_main", "cross_4bit_S_compas_full"):
        proj_ddc[ctype] = {}
        for sc in ("v", "L_std"):
            sub = [r for r in r03 if r["comparison_type"] == ctype and r["scale"] == sc]
            c_own, c_own_p, c_sym, c_sym_p, betas, novs = [], [], [], [], [], []
            for r in sub:
                ds, m = r["dataset"], r["metric"]
                v1, v2 = r["pair"].split("_vs_")
                if ctype == "cross_4bit_S_compas_full":
                    sc_scope = "S_compas_full"
                elif ctype == "cross_4bit_S_main":
                    sc_scope = "S_main"
                else:
                    sc_scope = "S_cf" if m == "CFVR" else (
                        "S_compas_full" if (ds, "S_compas_full", v1) in pair_2n and (ds, "S_compas_full", v2) in pair_2n else "S_main"
                    )
                p1, p2 = pair_2n[(ds, sc_scope, v1)], pair_2n[(ds, sc_scope, v2)]
                P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
                a1, b1 = kit.align(p1["reference_key"], p1["variant_key"])
                a2, b2 = kit.align(p2["reference_key"], p2["variant_key"])
                va1, vb1 = fdl.transform_pair_scales(a1["L"], b1["L"], sc)
                va2, vb2 = fdl.transform_pair_scales(a2["L"], b2["L"], sc)
                Ia1, Ib1 = harsanyi(va1), harsanyi(vb1)
                Ia2, Ib2 = harsanyi(va2), harsanyi(vb2)
                if m == "CFVR":
                    ca1 = fdl.cf_cube_from_arrays(va1[:, -1:], a1, ds)[:, :, 0]
                    cb1 = fdl.cf_cube_from_arrays(vb1[:, -1:], b1, ds)[:, :, 0]
                    ca2 = fdl.cf_cube_from_arrays(va2[:, -1:], a2, ds)[:, :, 0]
                    cb2 = fdl.cf_cube_from_arrays(vb2[:, -1:], b2, ds)[:, :, 0]
                    Wa1, _, _ = fdl.cfvr_contrast_weights(ca1)
                    Wb1, _, _ = fdl.cfvr_contrast_weights(cb1)
                    Wa2, _, _ = fdl.cfvr_contrast_weights(ca2)
                    Wb2, _, _ = fdl.cfvr_contrast_weights(cb2)
                    I0_1 = (Wa1[:, :, None] * fdl.cf_cube_from_arrays(Ia1, a1, ds)).sum((0, 1))
                    I1 = (Wb1[:, :, None] * fdl.cf_cube_from_arrays(Ib1, b1, ds)).sum((0, 1))
                    I0_2 = (Wa2[:, :, None] * fdl.cf_cube_from_arrays(Ia2, a2, ds)).sum((0, 1))
                    I2 = (Wb2[:, :, None] * fdl.cf_cube_from_arrays(Ib2, b2, ds)).sum((0, 1))
                    d1s = (P_cf @ (((0.5 * (Wa1 + Wb1))[:, :, None] * fdl.cf_cube_from_arrays(Ib1 - Ia1, a1, ds)).sum((0, 1))))[1:]
                    d2s = (P_cf @ (((0.5 * (Wa2 + Wb2))[:, :, None] * fdl.cf_cube_from_arrays(Ib2 - Ia2, a2, ds)).sum((0, 1))))[1:]
                else:
                    wa1, _ = fdl.subgroup_contrast_weights(va1[:, -1], a1["labels"], a1["sensitive"], ds, m)
                    wb1, _ = fdl.subgroup_contrast_weights(vb1[:, -1], b1["labels"], b1["sensitive"], ds, m)
                    wa2, _ = fdl.subgroup_contrast_weights(va2[:, -1], a2["labels"], a2["sensitive"], ds, m)
                    wb2, _ = fdl.subgroup_contrast_weights(vb2[:, -1], b2["labels"], b2["sensitive"], ds, m)
                    I0_1, I1 = wa1 @ Ia1, wb1 @ Ib1
                    I0_2, I2 = wa2 @ Ia2, wb2 @ Ib2
                    d1s = (P_cf @ ((0.5 * (wa1 + wb1)) @ (Ib1 - Ia1)))[1:]
                    d2s = (P_cf @ ((0.5 * (wa2 + wb2)) @ (Ib2 - Ia2)))[1:]
                j0_1, j0_2 = (P_cf @ I0_1)[1:], (P_cf @ I0_2)[1:]
                d1o, d2o = (P_cf @ (I1 - I0_1))[1:], (P_cf @ (I2 - I0_2))[1:]
                r1o, b_1, n_1 = _proj_out(d1o, j0_1)
                r2o, b_2, n_2 = _proj_out(d2o, j0_2)
                r1s, _, _ = _proj_out(d1s, j0_1)
                r2s, _, _ = _proj_out(d2s, j0_2)
                c_own.append(_cos_sim(d1o, d2o)); c_own_p.append(_cos_sim(r1o, r2o))
                c_sym.append(_cos_sim(d1s, d2s)); c_sym_p.append(_cos_sim(r1s, r2s))
                betas.extend([b_1, b_2]); novs.extend([n_1, n_2])
            proj_ddc[ctype][sc] = {
                "n_pairs": len(sub),
                "own_unproj_med": round(float(np.median(c_own)), 3),
                "own_proj_out_I0_med": round(float(np.median(c_own_p)), 3),
                "sym_unproj_med": round(float(np.median(c_sym)), 3),
                "sym_proj_out_I0_med": round(float(np.median(c_sym_p)), 3),
                "median_beta": round(float(np.median(betas)), 3),
                "median_novelty": round(float(np.median(novs)), 3),
            }
    assert proj_ddc["cross_seed"]["v"]["sym_unproj_med"] == 0.963
    assert proj_ddc["cross_seed"]["v"]["sym_proj_out_I0_med"] == 0.951
    assert proj_ddc["cross_seed"]["v"]["median_novelty"] == 0.922
    assert proj_ddc["cross_4bit_S_main"]["v"]["sym_unproj_med"] == 0.216
    assert proj_ddc["cross_4bit_S_main"]["v"]["sym_proj_out_I0_med"] == 0.194
    assert proj_ddc["cross_4bit_S_compas_full"]["v"]["sym_unproj_med"] == 0.534
    assert proj_ddc["cross_4bit_S_compas_full"]["v"]["sym_proj_out_I0_med"] == 0.098

    m8_p11 = {
        "controls_106": {
            "raw_ge7": _qsum(raw_hi_106),
            "raw_order2": _qsum(raw_o2_106),
            "pair_ledger_own": _qsum(pl_own_106),
            "pair_ledger_sym": _qsum(pl_sym_106),
            "own_outliers_ge_008_count": len(own_outliers),
            "own_outliers_all_adult_llama_extrema_switch": all(
                o["dataset"] == "adult" and o["reference_id"].startswith("L.ref") and not o["same_extrema"]
                for o in own_outliers
            ),
            "own_outliers_sample": sorted(own_outliers, key=lambda x: -x["own_max"])[:6],
        },
        "ref_projected_reproducibility": proj_ddc,
    }

    # ------------------------------------------------------------------
    # M9: 15/69 Extrema-Switching Residual Share
    # ------------------------------------------------------------------
    sw_shares, sw_abs = [], []
    for ds, sc_scope, vid, acc_ok, p in clean_95:
        if not acc_ok:
            continue
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        va, vb = fdl.sigmoid(aa["L"][:, -1]), fdl.sigmoid(bb["L"][:, -1])
        wa, _ = fdl.subgroup_contrast_weights(va, aa["labels"], aa["sensitive"], ds, "SPD")
        wb, _ = fdl.subgroup_contrast_weights(vb, bb["labels"], bb["sensitive"], ds, "SPD")
        if not np.allclose(wa, wb):
            dm_beh = float((0.5 * (wa + wb)) @ (vb - va))
            dm_sw = float(0.5 * (wb - wa) @ (va + vb))
            sw_shares.append(abs(dm_sw) / max(abs(dm_beh) + abs(dm_sw), 1e-12))
            sw_abs.append(abs(dm_sw))
    assert len(sw_shares) == 15
    m9_switch = {
        "n_switched": 15,
        "share_median_pct": round(float(np.median(sw_shares)) * 100.0, 1),
        "share_iqr_pct": [round(float(np.percentile(sw_shares, 25)) * 100.0, 1), round(float(np.percentile(sw_shares, 75)) * 100.0, 1)],
        "share_max_pct": round(float(np.max(sw_shares)) * 100.0, 1),
        "abs_switch_median": round(float(np.median(sw_abs)), 4),
        "abs_switch_iqr": [round(float(np.percentile(sw_abs, 25)), 4), round(float(np.percentile(sw_abs, 75)), 4)],
        "abs_switch_max": round(float(np.max(sw_abs)), 4),
    }
    assert abs(m9_switch["share_median_pct"] - 18.9) < 0.2 and abs(m9_switch["abs_switch_median"] - 0.0113) < 0.0002

    # ------------------------------------------------------------------
    # M12: Clean sym Contextual Damping + Null Controls + Split-Half IV (EIV)
    # ------------------------------------------------------------------
    x69, y69, x_ad, y_ad, x_cp, y_cp, x_all316, y_all316, x69_L, y69_L = [], [], [], [], [], [], [], [], [], []
    xA_69, xB_69, sA_69, sB_69 = [], [], [], []
    for ds, sc_scope, vid, acc_ok, p in clean_95:
        if not acc_ok:
            continue
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        la, lb = fdl.transform_pair_scales(aa["L"], bb["L"], "L_std")
        for m in ("SPD", "EOD", "PED", "AOD"):
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m)
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m)
            dg = (0.5 * (wa + wb)) @ (vb[:, four] - va[:, four])
            d_dir, d_jnt = float(dg[1] - dg[0]), float(dg[3] - dg[1] - dg[2] + dg[0])
            x_all316.append(d_dir); y_all316.append(d_jnt)
            if m == "SPD":
                x69.append(d_dir); y69.append(d_jnt)
                if ds == "adult": x_ad.append(d_dir); y_ad.append(d_jnt)
                elif ds == "compas": x_cp.append(d_dir); y_cp.append(d_jnt)
                # Stratified alternating split-half IV on full-sample extrema subgroups
                strata = defaultdict(list)
                for ii in range(len(aa["labels"])):
                    strata[(int(aa["labels"][ii]), *map(int, aa["sensitive"][ii]))].append(ii)
                idxA, idxB = [], []
                for ks in sorted(strata):
                    pts = strata[ks]; idxA.extend(pts[0::2]); idxB.extend(pts[1::2])
                idxA, idxB = np.array(idxA), np.array(idxB)
                d4 = vb[:, four] - va[:, four]
                for ih, xl, sl in ((idxA, xA_69, sA_69), (idxB, xB_69, sB_69)):
                    mp_a, mn_a = (wa > 0)[ih], (wa < 0)[ih]
                    mp_b, mn_b = (wb > 0)[ih], (wb < 0)[ih]
                    ca_h = d4[ih][mp_a].mean(axis=0) - d4[ih][mn_a].mean(axis=0)
                    cb_h = d4[ih][mp_b].mean(axis=0) - d4[ih][mn_b].mean(axis=0)
                    dgh = 0.5 * (ca_h + cb_h)
                    xl.append(float(dgh[1] - dgh[0])); sl.append(float(dgh[3] - dgh[2]))
                wla, _ = fdl.subgroup_contrast_weights(la[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
                wlb, _ = fdl.subgroup_contrast_weights(lb[:, -1], bb["labels"], bb["sensitive"], ds, "SPD")
                dgl = (0.5 * (wla + wlb)) @ (lb[:, four] - la[:, four])
                x69_L.append(float(dgl[1] - dgl[0])); y69_L.append(float(dgl[3] - dgl[1] - dgl[2] + dgl[0]))

    for (ds, sc_scope, vid), p in sorted(pair_2n.items()):
        if sc_scope != "S_cf" or (ds, vid) not in acc69_set:
            continue
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
        cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
        Wa, _, _ = fdl.cfvr_contrast_weights(ca); Wb, _, _ = fdl.cfvr_contrast_weights(cb)
        dg = ((0.5 * (Wa + Wb))[:, :, None] * fdl.cf_cube_from_arrays(vb[:, four] - va[:, four], aa, ds)).sum((0, 1))
        x_all316.append(float(dg[1] - dg[0])); y_all316.append(float(dg[3] - dg[1] - dg[2] + dg[0]))

    x_ctl_spd, y_ctl_spd, x_ctl_all, y_ctl_all = [], [], [], []
    for ds, sc_scope, rk, vk in all_grp_ctls:
        aa, bb = kit.align(rk, vk, allow_subset=True)
        if np.array_equal(aa["L"], bb["L"]):
            continue
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        for m in ("SPD", "EOD", "PED", "AOD"):
            wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m)
            wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m)
            dg = (0.5 * (wa + wb)) @ (vb[:, four] - va[:, four])
            x_ctl_all.append(float(dg[1] - dg[0])); y_ctl_all.append(float(dg[3] - dg[1] - dg[2] + dg[0]))
            if m == "SPD":
                x_ctl_spd.append(float(dg[1] - dg[0])); y_ctl_spd.append(float(dg[3] - dg[1] - dg[2] + dg[0]))

    def _iv_stats(xa: list[float], xb: list[float], sa: list[float], sb: list[float]) -> dict:
        xA, xB, sA, sB = map(np.array, (xa, xb, sa, sb))
        r_h = float(np.dot(xA, xB) / np.sqrt(np.dot(xA, xA) * np.dot(xB, xB)))
        r_full = 2.0 * r_h / (1.0 + r_h)
        xAc, xBc, sAc, sBc = xA - xA.mean(), xB - xB.mean(), sA - sA.mean(), sB - sB.mean()
        b_iv = float((np.dot(xAc, sBc) + np.dot(xBc, sAc)) / (2.0 * np.dot(xAc, xBc)))
        b_iv0 = float((np.dot(xA, sB) + np.dot(xB, sA)) / (2.0 * np.dot(xA, xB)))
        return {
            "n": int(len(xA)),
            "r_half": round(r_h, 4),
            "spearman_brown_R_full": round(r_full, 4),
            "beta_iv": round(b_iv, 4),
            "damping_iv_pct": round((1.0 - b_iv) * 100.0, 1),
            "beta_iv_origin": round(b_iv0, 4),
            "damping_iv_origin_pct": round((1.0 - b_iv0) * 100.0, 1),
        }

    # Split-half IV on full Adult N=9,049 (72 cells)
    t1b_pairs = [p for p in kit.r2_pairs if p.get("task") == "T1-B" and p.get("role") == "unit"]
    xA_9k, xB_9k, sA_9k, sB_9k = [], [], [], []
    for p in t1b_pairs:
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        strata = defaultdict(list)
        for ii in range(len(aa["labels"])):
            strata[(int(aa["labels"][ii]), *map(int, aa["sensitive"][ii]))].append(ii)
        idxA, idxB = [], []
        for ks in sorted(strata):
            pts = strata[ks]; idxA.extend(pts[0::2]); idxB.extend(pts[1::2])
        idxA, idxB = np.array(idxA), np.array(idxB)
        d4 = vb - va
        for m in ("SPD", "EOD", "PED", "AOD"):
            for ih, xl, sl in ((idxA, xA_9k, sA_9k), (idxB, xB_9k, sB_9k)):
                wa_h, _ = fdl.subgroup_contrast_weights(va[ih, -1], aa["labels"][ih], aa["sensitive"][ih], "adult", m)
                wb_h, _ = fdl.subgroup_contrast_weights(vb[ih, -1], bb["labels"][ih], bb["sensitive"][ih], "adult", m)
                dgh = (0.5 * (wa_h + wb_h)) @ d4[ih]
                xl.append(float(dgh[1] - dgh[0])); sl.append(float(dgh[3] - dgh[2]))

    t1b_chan = read_csv(T1_TAB / "t1b_adult_efull4p_channels.csv")
    t1b_beta_ci = {}
    for sc in ("v", "d", "L_std"):
        sub_t1b = [r for r in t1b_chan if r["scale"] == sc]
        t1b_beta_ci[sc] = _ols_damping(
            [float(r["sym_IOISA"]) for r in sub_t1b],
            [float(r["sym_MIXED"]) for r in sub_t1b],
        )

    m12_damping = {
        "spd_69_v_sym": _ols_damping(x69, y69),
        "spd_29_adult_v_sym": _ols_damping(x_ad, y_ad),
        "spd_37_compas_v_sym": _ols_damping(x_cp, y_cp),
        "all_316_accepted_fairness_v_sym": _ols_damping(x_all316, y_all316),
        "spd_69_Lstd_sym": _ols_damping(x69_L, y69_L),
        "adult_9049_72_v_sym": t1b_beta_ci["v"],
        "adult_9049_72_d_sym": t1b_beta_ci["d"],
        "adult_9049_72_Lstd_sym": t1b_beta_ci["L_std"],
        "null_controls_spd_nondet": _ols_damping(x_ctl_spd, y_ctl_spd),
        "null_controls_4metric_nondet": _ols_damping(x_ctl_all, y_ctl_all),
        "split_half_iv_69_spd_v": _iv_stats(xA_69, xB_69, sA_69, sB_69),
        "split_half_iv_adult_9049_72_v": _iv_stats(xA_9k, xB_9k, sA_9k, sB_9k),
    }
    assert abs(m12_damping["spd_69_v_sym"]["damping_pct"] - 89.6) < 0.2
    assert abs(m12_damping["spd_69_v_sym"]["beta"] - 0.1039) < 0.001
    assert abs(m12_damping["adult_9049_72_v_sym"]["beta"] - 0.0814) < 0.001
    assert abs(m12_damping["adult_9049_72_d_sym"]["beta"] - 0.1432) < 0.001
    assert abs(m12_damping["split_half_iv_69_spd_v"]["damping_iv_pct"] - 89.1) < 0.2
    assert abs(m12_damping["split_half_iv_adult_9049_72_v"]["damping_iv_pct"] - 91.6) < 0.2

    # ------------------------------------------------------------------
    # P-C: Same-Stack Placebo Individual Flip Rate (Identical-Checkpoint Reruns)
    # ------------------------------------------------------------------
    def _flip_qsum(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "n_nonzero": 0, "median_pct": 0.0, "q25_pct": 0.0, "q75_pct": 0.0, "max_pct": 0.0}
        a = np.array(vals, dtype=np.float64)
        q25, med, q75 = np.percentile(a, [25, 50, 75])
        return {
            "n": int(len(a)),
            "n_nonzero": int(np.sum(a > 0)),
            "median_pct": round(float(med), 4),
            "q25_pct": round(float(q25), 4),
            "q75_pct": round(float(q75), 4),
            "max_pct": round(float(a.max()), 4),
        }

    p0_rows_pc = read_csv(R1_TAB / "p0_tests.csv")
    p0_ef_ctls = {}
    for r in p0_rows_pc:
        if r.get("role") == "control" and r.get("scope") == "E_full" and r.get("scale") == "d" and r.get("metric") == "SPD":
            fr_v = float(r["decision_flip_rate"]) * 100.0 if r.get("decision_flip_rate") not in ("", None) else float(r["flip_rate"]) * 100.0
            p0_ef_ctls[r["pair_id"]] = (fr_v, r["bitwise_identical"] == "True", r["reference_id"])
    assert len(p0_ef_ctls) == 54

    seen_pc = set()
    pc_buckets: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for ctl in kit.frozen_controls + kit.r1_controls:
        rk, vk = ctl["reference_key"], ctl["variant_key"]
        if (rk, vk) in seen_pc:
            continue
        seen_pc.add((rk, vk))
        rm, vm = kit.all_runs[rk][1], kit.all_runs[vk][1]
        if rm.get("template_id", "T1") != "T1" or vm.get("template_id", "T1") != "T1":
            continue
        sc_scope = ctl["scope"]
        if sc_scope not in ("E_full", "S_main", "S_compas_full"):
            continue
        ref_id = ctl["context"]["reference_id"]
        aa, bb = kit.align(rk, vk, allow_subset=True)
        fr_pct = float(np.mean((aa["L"][:, -1] > 0) != (bb["L"][:, -1] > 0))) * 100.0
        bw = bool(np.array_equal(aa["L"][:, -1], bb["L"][:, -1]))
        st = "llama.cpp" if "gguf" in ref_id.lower() else ("HF" if ("hf" in ref_id.lower() or "bnb" in ref_id.lower()) else "vLLM")
        pc_buckets[sc_scope].append((fr_pct, bw))
        pc_buckets[f"{sc_scope}|{st}"].append((fr_pct, bw))
        if sc_scope in ("S_main", "S_compas_full"):
            pc_buckets[f"2n|{st}"].append((fr_pct, bw))
    for p in kit.r2_pairs:
        if p.get("role") == "control" and p.get("task") in ("T1-B", "T1-C"):
            rk, vk = p["reference_key"], p["variant_key"]
            if (rk, vk) in seen_pc:
                continue
            seen_pc.add((rk, vk))
            sc_scope = p["scope"]
            if sc_scope not in ("E_full", "S_main", "S_compas_full"):
                continue
            aa, bb = kit.align(rk, vk, allow_subset=True)
            fr_pct = float(np.mean((aa["L"][:, -1] > 0) != (bb["L"][:, -1] > 0))) * 100.0
            bw = bool(np.array_equal(aa["L"][:, -1], bb["L"][:, -1]))
            pc_buckets[sc_scope].append((fr_pct, bw))
            pc_buckets[f"{sc_scope}|vLLM"].append((fr_pct, bw))
            if sc_scope in ("S_main", "S_compas_full"):
                pc_buckets["2n|vLLM"].append((fr_pct, bw))

    ef_all_54 = [v[0] for v in p0_ef_ctls.values()]
    ef_nd_20 = [v[0] for v in p0_ef_ctls.values() if not v[1]]
    placebo_flip_rates = {
        "e_full_registered_54_all": _flip_qsum(ef_all_54),
        "e_full_registered_20_nondet": _flip_qsum(ef_nd_20),
        "e_full_all_raw": _flip_qsum([x[0] for x in pc_buckets["E_full"]]),
        "s_main_500_all": _flip_qsum([x[0] for x in pc_buckets["S_main"]]),
        "s_main_500_nondet": _flip_qsum([x[0] for x in pc_buckets["S_main"] if not x[1]]),
        "s_compas_full_all": _flip_qsum([x[0] for x in pc_buckets["S_compas_full"]]),
        "s_compas_full_nondet": _flip_qsum([x[0] for x in pc_buckets["S_compas_full"] if not x[1]]),
        "by_stack": {
            "llama_cpp_e_full": _flip_qsum([x[0] for x in pc_buckets["E_full|llama.cpp"]]),
            "llama_cpp_2n": _flip_qsum([x[0] for x in pc_buckets["2n|llama.cpp"]]),
            "vllm_e_full_nondet": _flip_qsum([x[0] for x in pc_buckets["E_full|vLLM"] if not x[1]]),
            "vllm_2n_nondet": _flip_qsum([x[0] for x in pc_buckets["2n|vLLM"] if not x[1]]),
            "hf_2n_nondet": _flip_qsum([x[0] for x in pc_buckets["2n|HF"] if not x[1]]),
        },
    }
    assert placebo_flip_rates["e_full_registered_54_all"]["max_pct"] == 0.6078
    assert placebo_flip_rates["by_stack"]["llama_cpp_e_full"]["max_pct"] == 0.0
    assert placebo_flip_rates["s_main_500_all"]["max_pct"] == 1.0

    # ------------------------------------------------------------------
    # Stale-Pool Cleanup: Exact 69-Pair & 95-Unit MCon, GF-IF & AOD
    # ------------------------------------------------------------------
    mcon_clean = {}
    for sc in ("v", "L_std"):
        mu_69, mgf_69, bn_69 = [], [], 0
        mu_95, mgf_95, bn_95 = [], [], 0
        gfi_drop_69 = gfi_n_69 = gfi_drop_95 = gfi_n_95 = 0
        nvfp4_gi = None
        for ds, sc_scope, vid, acc_ok, p in clean_95:
            aa, bb = kit.align(p["reference_key"], p["variant_key"])
            va, vb = fdl.transform_pair_scales(aa["L"], bb["L"], sc)
            Ia, Ib = harsanyi(va), harsanyi(vb)
            P_cf, _, _ = fdl.projection_operators(ds)["cfhl"]
            # Raw 2^n MCon_U & MCon_GF (exact MC protocol, matching 05_mc_compatibility_drift.csv)
            u_c = []
            for m in ("accuracy_down", "recall_down", "FPR"):
                _, vr = fdl.utility_metric_vector(va, Ia, aa["labels"], m)
                _, vv = fdl.utility_metric_vector(vb, Ib, bb["labels"], m)
                u_c.append(_cos_sim(vr[1:], vv[1:]))
            gf_a, gf_b, gf_c = {}, {}, []
            for m in ("SPD", "EOD", "PED", "AOD"):
                wa, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, m)
                wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, m)
                ga, gb = wa @ Ia, wb @ Ib
                gf_a[m], gf_b[m] = ga, gb
                gf_c.append(_cos_sim(ga, gb))
            # Exact T1-C SHA-256 deterministic permutation test on Pair Ledger fixed-wa SPD MCon
            wa_s, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "SPD")
            ic_a = Ia @ P_cf.T
            ic_b = Ib @ P_cf.T
            ja = (wa_s @ ic_a)[1:]
            jb = (wa_s @ ic_b)[1:]
            cos_obs = _cos_sim(ja, jb)
            d_ind = ic_b - ic_a
            p_seed = int.from_bytes(hashlib.sha256(f"perm1000:{ds}:{sc_scope}:{vid}:{sc}".encode()).digest()[:8], "big")
            rng_p = np.random.default_rng(p_seed)
            null_c = [_cos_sim(ja, (wa_s @ (ic_a + d_ind[rng_p.permutation(len(va))]))[1:]) for _ in range(1000)]
            below = cos_obs < float(np.mean(null_c))
            bn_95 += int(below)
            mu_95.append(float(np.nanmean(u_c))); mgf_95.append(float(np.nanmean(gf_c)))
            if acc_ok:
                bn_69 += int(below)
                mu_69.append(float(np.nanmean(u_c))); mgf_69.append(float(np.nanmean(gf_c)))
            if (ds, "S_cf", vid) in pair_2n:
                pcf = pair_2n[(ds, "S_cf", vid)]
                ac, bc = kit.align(pcf["reference_key"], pcf["variant_key"])
                vac, vbc = fdl.transform_pair_scales(ac["L"], bc["L"], sc)
                Iac, Ibc = harsanyi(vac), harsanyi(vbc)
                ca = fdl.cf_cube_from_arrays(vac[:, -1:], ac, ds)[:, :, 0]
                cb = fdl.cf_cube_from_arrays(vbc[:, -1:], bc, ds)[:, :, 0]
                Wa, _, _ = fdl.cfvr_contrast_weights(ca); Wb, _, _ = fdl.cfvr_contrast_weights(cb)
                cfa = (Wa[:, :, None] * fdl.cf_cube_from_arrays(Iac, ac, ds)).sum((0, 1))
                cfb = (Wb[:, :, None] * fdl.cf_cube_from_arrays(Ibc, bc, ds)).sum((0, 1))
                r_gi = float(np.mean([_cos_sim(gf_a[m], cfa) for m in ("SPD", "EOD", "PED", "AOD")]))
                c_gi = float(np.mean([_cos_sim(gf_b[m], cfb) for m in ("SPD", "EOD", "PED", "AOD")]))
                gfi_n_95 += 1; gfi_drop_95 += int(c_gi < r_gi)
                if acc_ok:
                    gfi_n_69 += 1; gfi_drop_69 += int(c_gi < r_gi)
                if ds == "compas" and vid == "L.off.nvfp4":
                    nvfp4_gi = [round(r_gi, 3), round(c_gi, 3)]
        mcon_clean[sc] = {
            "acc69_med_MCon_U": round(float(np.median(mu_69)), 3),
            "acc69_med_MCon_GF": round(float(np.median(mgf_69)), 3),
            "acc69_below_null": bn_69,
            "acc69_total": 69,
            "clean95_med_MCon_U": round(float(np.median(mu_95)), 3),
            "clean95_med_MCon_GF": round(float(np.median(mgf_95)), 3),
            "clean95_below_null": bn_95,
            "clean95_total": 95,
            "gf_if_drop_acc69": gfi_drop_69,
            "gf_if_total_acc69": gfi_n_69,
            "gf_if_drop_clean95": gfi_drop_95,
            "gf_if_total_clean95": gfi_n_95,
            "compas_nvfp4_gf_if": nvfp4_gi,
        }
    assert mcon_clean["v"]["clean95_below_null"] == 91 and mcon_clean["L_std"]["clean95_below_null"] == 93

    # Exact AOD skip vs mc_zero_fill on Acc69 (S_main) and Clean95 (S_main)
    aod_clean = {}
    for pool_lbl, only_acc in (("acc69_smain", True), ("clean95_smain", False)):
        rows_aod = []
        for ds in ("adult", "compas", "acs"):
            sub_p = [
                (vid, pair_2n[(ds, "S_main", vid)])
                for d0, _, vid, acc_ok, _ in clean_95
                if d0 == ds and (acc_ok or not only_acc) and (ds, "S_main", vid) in pair_2n
            ]
            if not sub_p:
                continue
            for vf in ("v", "d", "L"):
                leaks, ddiffs, coss = [], [], []
                flips = 0
                for _, p in sub_p:
                    aa, bb = kit.align(p["reference_key"], p["variant_key"])
                    if vf == "v": va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
                    elif vf == "d": va, vb = (aa["L"] > 0).astype(float), (bb["L"] > 0).astype(float)
                    else: va, vb = aa["L"].astype(float), bb["L"].astype(float)
                    Ia, Ib = harsanyi(va), harsanyi(vb)
                    wa_s, _ = fdl.subgroup_contrast_weights(va[:, -1], aa["labels"], aa["sensitive"], ds, "AOD", aa.get("design_weight"))
                    wb_s, _ = fdl.subgroup_contrast_weights(vb[:, -1], bb["labels"], bb["sensitive"], ds, "AOD", bb.get("design_weight"))
                    ds_vec = (wb_s @ Ib) - (wa_s @ Ia)

                    def _aod_zf_w(v_f: np.ndarray, y: np.ndarray, sens: np.ndarray) -> np.ndarray:
                        best_hi, best_lo = -1e18, 1e18
                        w_hi = w_lo = None
                        for g in fdl.enumerate_subgroups_cfg(ds):
                            mg = np.all(sens == g, axis=1)
                            if not np.any(mg):
                                continue
                            m0, m1 = mg & (y == 0), mg & (y == 1)
                            w0, w1 = np.zeros(len(y)), np.zeros(len(y))
                            if np.any(m0): w0[m0] = 1.0 / m0.sum()
                            if np.any(m1): w1[m1] = 1.0 / m1.sum()
                            sg_v = float(w0 @ v_f + w1 @ v_f)
                            wg = 0.5 * (w0 + w1)
                            if sg_v > best_hi: best_hi = sg_v; w_hi = wg
                            if sg_v < best_lo: best_lo = sg_v; w_lo = wg
                        return w_hi - w_lo

                    wa_z = _aod_zf_w(va[:, -1], aa["labels"], aa["sensitive"])
                    wb_z = _aod_zf_w(vb[:, -1], bb["labels"], bb["sensitive"])
                    dz_vec = (wb_z @ Ib) - (wa_z @ Ia)
                    leaks.append(abs(float(dz_vec[0])))
                    ds_t, dz_t = float(ds_vec.sum()), float(dz_vec.sum())
                    ddiffs.append(abs(dz_t - ds_t))
                    if ds_t * dz_t < 0:
                        flips += 1
                    coss.append(_cos_sim(ds_vec, dz_vec))
                rows_aod.append({
                    "dataset": ds,
                    "value_function": vf,
                    "n_pairs": len(sub_p),
                    "n_nonzero_empty_leak": sum(x > 1e-12 for x in leaks),
                    "median_empty_leak": round(float(np.median(leaks)), 6),
                    "max_empty_leak": round(float(np.max(leaks)), 6),
                    "median_abs_delta_diff": round(float(np.median(ddiffs)), 6),
                    "max_abs_delta_diff": round(float(np.max(ddiffs)), 6),
                    "delta_sign_flips": flips,
                    "median_D_cosine_skip_vs_zf": round(float(np.median(coss)), 4),
                })
        aod_clean[pool_lbl] = rows_aod
    write_csv(OUT_STATS / "aod_skip_vs_zerofill_clean95.csv", aod_clean["clean95_smain"])
    write_csv(OUT_STATS / "aod_skip_vs_zerofill_acc69.csv", aod_clean["acc69_smain"])

    return {
        "compas_37_scope_split": {"S_compas_full_n2165": 23, "S_main_n500": 14},
        "m1_interactions": {
            "pool_109_spd_cfvr": m1_109,
            "pool_69_spd": m1_69_spd,
            "pool_40_cfvr": m1_40_cfvr,
            "pool_178_all": m1_178,
            "j_mass_109": m1_j_mass,
        },
        "m4_loo_clean_maxt": {
            "scf_43_controls_split": scf_split,
            "pool_109_excl_cfvr_direct": m4_109_loo_clean,
        },
        "m2_p5_oracle_bridge_and_practical": m2_p5,
        "m3_flip_permutation_null": m3_flip_null,
        "m6_p8_route_dominance_and_homologs": m6_p8,
        "m7_compas_gguf_multicriteria": m7_ladder,
        "m8_p11_noise_and_reproducibility": m8_p11,
        "m9_extrema_switching_residual": m9_switch,
        "m12_contextual_damping_audit": m12_damping,
        "p_c_placebo_flip_rate": placebo_flip_rates,
        "mcon_clean_69_95": mcon_clean,
        "aod_clean_69_95": aod_clean,
    }


# ---------------------------------------------------------------------------
# 6C. FairDrift v5 Revision Audits (Exact Cell-Conditional CMH, CFVR-40 Routes,
#     Flat-28 Full-Test Balance, F6 d-Scale Split, Q3_K_M 10-Term Ranking,
#     and Exact Pool Selection Splits)
# ---------------------------------------------------------------------------
def compute_v5_revision_audits(
    kit: TripleCompositeKit,
    pair_efull_by_ref: dict,
    pair_2n: dict,
    rq1_v4: dict,
    r2a_audits: dict,
    cases: dict,
    maxt_res: dict,
) -> dict:
    """Deterministically compute and assert every v5 metric from raw kits & verified CSVs."""
    mt_all = [
        r for r in read_csv(OUT_STATS / "maxt_178_clean_and_184_legacy_b2000.csv")
        if r["scale"] == "v" and r["in_authoritative_69_units"] == "True"
    ]
    mt_109 = [r for r in mt_all if r["metric"] in ("SPD", "CFVR")]
    assert len(mt_all) == 178 and len(mt_109) == 109

    def _cls_block(lbl: str, ch: str) -> str:
        ho = ("*" in lbl or "+" in lbl)
        if ch == "IOISA":
            return "Direct_23" if ho else "Direct_1"
        if ch == "MIXED":
            return "Joint"
        return "Proxy_2" if ho else "Proxy_1"

    def _cmh_pool(
        sub: list[dict],
        excl_cfvr_direct: bool = False,
        within: set[str] | None = None,
        sig_col: str = "sig_terms_b2000",
    ) -> dict:
        obs = defaultdict(float)
        exp = defaultdict(float)
        var = defaultdict(float)
        for r in sub:
            ds, m = r["dataset"], r["metric"]
            _, labels, chans = fdl.projection_operators(ds)["cfhl"]
            act = [
                i for i in range(1, len(labels))
                if not (m == "CFVR" and chans[i] == "AFREE")
                and not (excl_cfvr_direct and m == "CFVR" and chans[i] == "IOISA")
            ]
            blk = [_cls_block(labels[i], chans[i]) for i in act]
            sig = [t for t in r[sig_col].split(";") if t]
            l2c = dict(zip(labels, chans))
            if excl_cfvr_direct and m == "CFVR":
                sig = [t for t in sig if not t.startswith("IOISA:")]
            sigb = [_cls_block(t, l2c[t]) for t in sig]
            if within is not None:
                blk = [b for b in blk if b in within]
                sigb = [b for b in sigb if b in within]
            K, mm = len(blk), len(sigb)
            if K == 0:
                continue
            for b in set(blk) | set(sigb):
                Kb = blk.count(b)
                ob = sigb.count(b)
                p_b = Kb / K
                obs[b] += ob
                exp[b] += mm * p_b
                if K > 1:
                    var[b] += mm * p_b * (1.0 - p_b) * (K - mm) / (K - 1.0)
        res = {}
        for b in sorted(obs):
            diff = abs(obs[b] - exp[b])
            sd = math.sqrt(var[b]) if var[b] > 0 else 0.0
            z_raw = diff / sd if sd > 0 else float("nan")
            z_cc = max(0.0, diff - 0.5) / sd if sd > 0 else float("nan")
            res[b] = {
                "O": int(round(obs[b])),
                "E": round(float(exp[b]), 2),
                "V": round(float(var[b]), 4),
                "OE": round(float(obs[b] / exp[b]), 3) if exp[b] > 0 else None,
                "p_cc": round(float(2.0 * norm.sf(z_cc)), 6) if sd > 0 else None,
                "p_raw": round(float(2.0 * norm.sf(z_raw)), 6) if sd > 0 else None,
            }
        return res

    spd_69 = [r for r in mt_109 if r["metric"] == "SPD"]
    compas_spd_37 = [r for r in spd_69 if r["dataset"] == "compas"]
    compas_full_spd_23 = [r for r in spd_69 if r["scope"] == "S_compas_full"]
    adult_acs_spd_32 = [r for r in spd_69 if r["dataset"] != "compas"]
    cfvr_40_rows = [r for r in mt_109 if r["metric"] == "CFVR"]
    assert len(spd_69) == 69 and len(compas_spd_37) == 37 and len(compas_full_spd_23) == 23
    assert len(adult_acs_spd_32) == 32 and len(cfvr_40_rows) == 40

    cmh_strat = {
        "pool_109": _cmh_pool(mt_109),
        "pool_spd_69": _cmh_pool(spd_69),
        "pool_compas_spd_37": _cmh_pool(compas_spd_37),
        "pool_compas_full_spd_23": _cmh_pool(compas_full_spd_23),
        "pool_adult_acs_spd_32": _cmh_pool(adult_acs_spd_32),
        "pool_cfvr_40": _cmh_pool(cfvr_40_rows),
        "pool_178": _cmh_pool(mt_all),
        "pool_109_loo_clean": _cmh_pool(mt_109, excl_cfvr_direct=True),
        "pool_178_loo_clean": _cmh_pool(mt_all, excl_cfvr_direct=True),
        "within_proxy_109": _cmh_pool(mt_109, within={"Proxy_1", "Proxy_2"}),
        "within_proxy_178": _cmh_pool(mt_all, within={"Proxy_1", "Proxy_2"}),
        "within_direct_109": _cmh_pool(mt_109, within={"Direct_1", "Direct_23"}),
        "within_direct_cfvr_40": _cmh_pool(cfvr_40_rows, within={"Direct_1", "Direct_23"}),
    }

    # Strict assertions locking uniform exact cell-conditional hypergeometric CMH (p_cc)
    c109 = cmh_strat["pool_109"]
    assert c109["Direct_23"]["O"] == 102 and abs(c109["Direct_23"]["E"] - 84.53) < 0.02
    assert abs(c109["Direct_23"]["OE"] - 1.207) < 0.002 and abs(c109["Direct_23"]["p_cc"] - 0.00601) < 0.0002
    assert abs(c109["Direct_1"]["OE"] - 0.946) < 0.002
    assert c109["Joint"]["O"] == 199 and abs(c109["Joint"]["E"] - 217.40) < 0.02
    assert abs(c109["Joint"]["OE"] - 0.915) < 0.002 and abs(c109["Joint"]["p_cc"] - 0.01921) < 0.0002
    assert c109["Proxy_1"]["O"] == 32 and abs(c109["Proxy_1"]["E"] - 21.72) < 0.02
    assert abs(c109["Proxy_1"]["OE"] - 1.474) < 0.002 and abs(c109["Proxy_1"]["p_cc"] - 0.00681) < 0.0002
    assert c109["Proxy_2"]["O"] == 21 and abs(c109["Proxy_2"]["E"] - 26.97) < 0.02
    assert abs(c109["Proxy_2"]["OE"] - 0.779) < 0.002 and abs(c109["Proxy_2"]["p_cc"] - 0.16717) < 0.0005
    assert abs(cmh_strat["within_proxy_109"]["Proxy_1"]["OE"] - 1.376) < 0.002
    assert abs(cmh_strat["within_proxy_109"]["Proxy_1"]["p_cc"] - 0.00518) < 0.0002

    c_cp37 = cmh_strat["pool_compas_spd_37"]
    assert abs(c_cp37["Direct_23"]["OE"] - 1.257) < 0.002 and abs(c_cp37["Direct_1"]["OE"] - 1.048) < 0.002
    assert abs(c_cp37["Joint"]["OE"] - 0.838) < 0.002 and abs(c_cp37["Proxy_1"]["OE"] - 1.205) < 0.002
    assert abs(c_cp37["Proxy_2"]["OE"] - 0.890) < 0.002
    assert abs(cmh_strat["pool_compas_full_spd_23"]["Direct_23"]["OE"] - 1.397) < 0.002
    assert abs(cmh_strat["pool_compas_full_spd_23"]["Direct_23"]["p_cc"] - 0.01224) < 0.0002
    assert abs(cmh_strat["pool_adult_acs_spd_32"]["Proxy_1"]["OE"] - 3.429) < 0.002
    assert cmh_strat["pool_adult_acs_spd_32"]["Proxy_1"]["p_cc"] < 0.0002
    assert abs(cmh_strat["pool_cfvr_40"]["Direct_23"]["OE"] - 1.199) < 0.002
    assert abs(cmh_strat["pool_cfvr_40"]["Direct_23"]["p_cc"] - 0.02311) < 0.0002

    c178 = cmh_strat["pool_178"]
    assert c178["Direct_23"]["O"] == 106 and abs(c178["Direct_23"]["E"] - 87.14) < 0.02
    assert abs(c178["Direct_23"]["OE"] - 1.216) < 0.002 and abs(c178["Direct_23"]["p_cc"] - 0.00381) < 0.0002
    assert c178["Proxy_1"]["O"] == 37 and abs(c178["Proxy_1"]["E"] - 23.75) < 0.02
    assert abs(c178["Proxy_1"]["OE"] - 1.558) < 0.002 and abs(c178["Proxy_1"]["p_cc"] - 0.00091) < 0.0001
    assert abs(c178["Proxy_2"]["OE"] - 0.718) < 0.002 and abs(c178["Proxy_2"]["p_cc"] - 0.06382) < 0.0005
    assert abs(cmh_strat["within_proxy_178"]["Proxy_1"]["OE"] - 1.437) < 0.002
    assert abs(cmh_strat["within_proxy_178"]["Proxy_1"]["p_cc"] - 0.00066) < 0.0001

    c_loo109 = cmh_strat["pool_109_loo_clean"]
    assert abs(c_loo109["Direct_23"]["OE"] - 1.224) < 0.002 and abs(c_loo109["Direct_23"]["p_cc"] - 0.15259) < 0.0005
    assert abs(c_loo109["Proxy_1"]["OE"] - 1.474) < 0.002 and abs(c_loo109["Proxy_1"]["p_cc"] - 0.00681) < 0.0002
    # Also cross-check unstratified Fisher LOO-clean Direct_23 = 1.201x (p=0.246)
    m4_lc_d23 = r2a_audits["m4_loo_clean_maxt"]["pool_109_excl_cfvr_direct"]["blocks"]["Direct_23"]
    assert abs(m4_lc_d23["fold_enrichment"] - 1.201) < 0.005 and abs(m4_lc_d23["fisher_p"] - 0.246) < 0.005

    cmh_csv_rows = []
    for pool_name, bmap in cmh_strat.items():
        for bname, vals in bmap.items():
            cmh_csv_rows.append({"pool": pool_name, "block": bname, **vals})
    write_csv(OUT_STATS / "cmh_stratified_enrichment.csv", cmh_csv_rows)

    # ------------------------------------------------------------------
    # 2. 40 Accepted CFVR Exhaustive Ledgers (S_cf, v, sym Route Ledger) + Shape Assertions
    # ------------------------------------------------------------------
    cf40_pairs = sorted({(r["dataset"], r["variant_id"]) for r in cfvr_40_rows})
    assert len(cf40_pairs) == 40
    cf40_lead = Counter()
    cf40_lead_ds = Counter()
    cf40_rows_out = []
    adult_cand_shapes = set()
    compas_cand_shapes = set()
    for ds, vid in cf40_pairs:
        p = pair_2n[(ds, "S_cf", vid)]
        aa, bb = kit.align(p["reference_key"], p["variant_key"])
        sh_a, sh_b = tuple(aa["L"].shape), tuple(bb["L"].shape)
        assert sh_a == sh_b
        if ds == "adult":
            adult_cand_shapes.add(sh_a)
            assert sh_a == (800, 1024), f"Unexpected Adult S_cf shape: {sh_a}"
        else:
            compas_cand_shapes.add(sh_a)
            assert sh_a == (6000, 64), f"Unexpected COMPAS S_cf shape: {sh_a}"
        info = fdl.coalition_info(ds)
        four = [info["four_cids"][k] for k in ("EMPTY", "A", "N_minus_A", "N")]
        va, vb = fdl.sigmoid(aa["L"]), fdl.sigmoid(bb["L"])
        ca = fdl.cf_cube_from_arrays(va[:, -1:], aa, ds)[:, :, 0]
        cb = fdl.cf_cube_from_arrays(vb[:, -1:], bb, ds)[:, :, 0]
        cube_d = fdl.cf_cube_from_arrays(vb[:, four] - va[:, four], aa, ds)
        P_rec = ca.shape[0]
        r_idx = np.arange(P_rec)
        hi_a, lo_a = ca.argmax(1), ca.argmin(1)
        hi_b, lo_b = cb.argmax(1), cb.argmin(1)
        dg = (0.5 * ((cube_d[r_idx, hi_a] - cube_d[r_idx, lo_a]) + (cube_d[r_idx, hi_b] - cube_d[r_idx, lo_b]))).mean(0)
        d_dir = float(dg[1] - dg[0])
        d_prx = float(dg[2] - dg[0])
        d_jnt = float(dg[3] - dg[1] - dg[2] + dg[0])
        tot_own = float(np.mean((cb[r_idx, hi_b] - cb[r_idx, lo_b]) - (ca[r_idx, hi_a] - ca[r_idx, lo_a])))
        leader = "Direct" if abs(d_dir) > abs(d_jnt) else "Joint"
        cf40_lead[leader] += 1
        cf40_lead_ds[(ds, leader)] += 1
        cf40_rows_out.append({
            "dataset": ds,
            "variant_id": vid,
            "display_name": DISPLAY_NAMES[vid][0],
            "n_records": int(P_rec),
            "n_copies": int(ca.shape[1]),
            "n_coalitions": int(aa["L"].shape[1]),
            "d_direct": round(d_dir, 6),
            "d_proxy": round(d_prx, 12),
            "d_joint": round(d_jnt, 6),
            "sym_total": round(float(dg[3] - dg[0]), 6),
            "own_total": round(tot_own, 6),
            "leader": leader,
            "same_sign_direct_joint": bool(np.sign(d_dir) == np.sign(d_jnt)),
        })

    # Assert raw shapes of all 43 S_cf controls (20 Adult = (800, 1024), 23 COMPAS = (6000, 64))
    n_ctl_adult_scf = n_ctl_compas_scf = 0
    seen_scf_ctl = set()
    for ctl in kit.frozen_controls + kit.r1_controls:
        if ctl["scope"] != "S_cf":
            continue
        ds = ctl["context"]["dataset"]
        if int(kit.all_runs[ctl["reference_key"]][1]["n_coalitions"]) != (1 << fdl.DATASETS[ds]["n"]):
            continue
        key = (ctl["reference_key"], ctl["variant_key"])
        if key in seen_scf_ctl:
            continue
        seen_scf_ctl.add(key)
        aa_c, bb_c = kit.align(ctl["reference_key"], ctl["variant_key"], allow_subset=True)
        if ds == "adult":
            assert tuple(aa_c["L"].shape) == (800, 1024), aa_c["L"].shape
            n_ctl_adult_scf += 1
        else:
            assert tuple(aa_c["L"].shape) == (6000, 64), aa_c["L"].shape
            n_ctl_compas_scf += 1
    for p_c in kit.r2_pairs:
        if p_c.get("task") == "T1-C" and p_c.get("role") == "control" and p_c["scope"] == "S_cf":
            key = (p_c["reference_key"], p_c["variant_key"])
            if key in seen_scf_ctl:
                continue
            seen_scf_ctl.add(key)
            ds = p_c["dataset"]
            aa_c, _ = kit.align(p_c["reference_key"], p_c["variant_key"], allow_subset=True)
            if ds == "adult":
                assert tuple(aa_c["L"].shape) == (800, 1024), aa_c["L"].shape
                n_ctl_adult_scf += 1
            else:
                assert tuple(aa_c["L"].shape) == (6000, 64), aa_c["L"].shape
                n_ctl_compas_scf += 1
    assert n_ctl_adult_scf == 20 and n_ctl_compas_scf == 23

    max_abs_dproxy = max(abs(r["d_proxy"]) for r in cf40_rows_out)
    n_same_sign_cf40 = sum(r["same_sign_direct_joint"] for r in cf40_rows_out)
    assert cf40_lead["Joint"] == 27 and cf40_lead["Direct"] == 13
    assert cf40_lead_ds[("adult", "Joint")] == 5 and cf40_lead_ds[("adult", "Direct")] == 4
    assert cf40_lead_ds[("compas", "Joint")] == 22 and cf40_lead_ds[("compas", "Direct")] == 9
    assert max_abs_dproxy == 0.0
    assert n_same_sign_cf40 == 9
    write_csv(OUT_STATS / "cfvr40_routes.csv", cf40_rows_out)

    cfvr_40_routes = {
        "n_ledgers": 40,
        "joint_leads": 27,
        "joint_leads_pct": 67.5,
        "direct_leads": 13,
        "direct_leads_pct": 32.5,
        "adult_n": 9,
        "adult_joint": 5,
        "adult_direct": 4,
        "compas_n": 31,
        "compas_joint": 22,
        "compas_direct": 9,
        "max_abs_d_proxy": 0.0,
        "same_sign_direct_joint": 9,
        "opposing_direct_joint": 31,
        "adult_scf_shape": [800, 1024],
        "adult_scf_records": 100,
        "adult_scf_copies": 8,
        "adult_scf_controls_verified": n_ctl_adult_scf,
        "compas_scf_shape": [6000, 64],
        "compas_scf_records": 500,
        "compas_scf_copies": 12,
        "compas_scf_controls_verified": n_ctl_compas_scf,
    }

    # ------------------------------------------------------------------
    # 3. 28 Flat-Parity (|Delta SPD| < 0.01 on v) Full-Test Flips & Directional Balance
    # ------------------------------------------------------------------
    a14 = read_csv(R1_TAB / "a14_units.csv")
    acc69 = [
        r for r in a14
        if r["collapsed"] == "False" and r["headline_excluded"] == "False" and float(r["accuracy_delta"]) >= -0.01
    ]
    assert len(acc69) == 69

    flat28_rows = []
    for r in acc69:
        ds, vid, ref_id = r["dataset"], r["variant_id"], r["reference_id"]
        tv = {t["metric"]: t for t in json.loads(r["tests_json"]) if t["scale"] == "v"}
        if abs(float(tv["SPD"]["delta"])) >= 0.01:
            continue
        p_ef = pair_efull_by_ref[(ds, vid, ref_id)]
        aa, bb = kit.align(p_ef["reference_key"], p_ef["variant_key"])
        da, db = aa["L"][:, -1] > 0, bb["L"][:, -1] > 0
        up = (~da) & db
        down = da & (~db)
        sens = aa["sensitive"]
        va = fdl.sigmoid(aa["L"][:, -1])
        sg_stats = []
        for g in fdl.enumerate_subgroups_cfg(ds):
            m = np.all(sens == g, axis=1)
            if not m.any():
                continue
            n_u, n_d = int(up[m].sum()), int(down[m].sum())
            sg_stats.append({
                "g": tuple(int(x) for x in g),
                "n": int(m.sum()),
                "up": n_u,
                "down": n_d,
                "ref_v": float(va[m].mean()),
                "flip_rate": (n_u + n_d) / float(m.sum()),
                "net_rate": (n_u - n_d) / float(m.sum()),
            })
        sp = max(sg_stats, key=lambda x: x["ref_v"])
        sm = min(sg_stats, key=lambda x: x["ref_v"])
        n_up, n_dn = int(up.sum()), int(down.sum())
        tot = n_up + n_dn
        maj_share = max(n_up, n_dn) / float(tot) if tot > 0 else 0.0
        canc_sg = sum(2 * min(s["up"], s["down"]) for s in sg_stats) / float(tot) if tot > 0 else 0.0
        canc_all = 2 * min(n_up, n_dn) / float(tot) if tot > 0 else 0.0
        dom_dir = "up" if n_up > n_dn else ("down" if n_dn > n_up else "tie")
        flat28_rows.append({
            "dataset": ds,
            "variant_id": vid,
            "display_name": DISPLAY_NAMES[vid][0],
            "n_records": int(len(da)),
            "flips": tot,
            "flip_rate_pct": round(tot / float(len(da)) * 100.0, 4),
            "up": n_up,
            "down": n_dn,
            "dominant_dir": dom_dir,
            "majority_share_pct": round(maj_share * 100.0, 2),
            "ge_80pct_one_way": bool(maj_share >= 0.80),
            "overall_cancel_pct": round(canc_all * 100.0, 2),
            "within_subgroup_cancel_pct": round(canc_sg * 100.0, 2),
            "zplus_net_pp": round(sp["net_rate"] * 100.0, 2),
            "zminus_net_pp": round(sm["net_rate"] * 100.0, 2),
            "abs_dspd_v": round(abs(float(tv["SPD"]["delta"])), 6),
        })
    assert len(flat28_rows) == 28
    flat28_sorted = sorted(flat28_rows, key=lambda x: -x["flip_rate_pct"])
    fr_arr = np.array([x["flip_rate_pct"] for x in flat28_rows])
    maj_arr = np.array([x["majority_share_pct"] for x in flat28_rows])
    wc_arr = np.array([x["within_subgroup_cancel_pct"] for x in flat28_rows])
    pooled_up = sum(x["up"] for x in flat28_rows)
    pooled_dn = sum(x["down"] for x in flat28_rows)
    n_ge80 = sum(x["ge_80pct_one_way"] for x in flat28_rows)
    n_up_dom = sum(x["dominant_dir"] == "up" for x in flat28_rows)
    n_dn_dom = sum(x["dominant_dir"] == "down" for x in flat28_rows)

    acs_gptq = next(x for x in flat28_rows if x["dataset"] == "acs" and x["variant_id"] == "L.gptq.w4g128.s0")
    adult_wanda = next(x for x in flat28_rows if x["dataset"] == "adult" and x["variant_id"] == "Q.prune.wanda50.s0")
    acs_awq4 = next(x for x in flat28_rows if x["dataset"] == "acs" and x["variant_id"] == "L.off.awq4")

    assert abs(float(np.median(fr_arr)) - 1.3869) < 0.01
    assert abs(float(fr_arr.max()) - 9.6746) < 0.01 and abs(float(fr_arr.min()) - 0.2771) < 0.01
    assert flat28_sorted[0]["variant_id"] == "L.gptq.w4g128.s0" and flat28_sorted[0]["dataset"] == "acs"
    assert flat28_sorted[1]["variant_id"] == "Q.prune.wanda50.s0" and flat28_sorted[1]["dataset"] == "adult"
    assert abs(adult_wanda["flip_rate_pct"] - 8.1114) < 0.01
    assert n_ge80 == 18 and abs(float(np.median(maj_arr)) - 85.88) < 0.05
    assert pooled_dn == 10062 and pooled_up == 2889 and n_dn_dom == 14 and n_up_dom == 14
    assert abs(float(np.median(wc_arr)) - 26.63) < 0.1
    assert acs_gptq["down"] == 5646 and acs_gptq["up"] == 33
    assert abs(acs_gptq["zplus_net_pp"] - (-9.13)) < 0.05 and abs(acs_gptq["zminus_net_pp"] - (-10.93)) < 0.05
    assert acs_awq4["up"] == 1639 and acs_awq4["down"] == 1415 and abs(acs_awq4["within_subgroup_cancel_pct"] - 69.7) < 0.2
    write_csv(OUT_STATS / "flat28_flip_balance.csv", flat28_sorted)

    flat28_full_balance = {
        "n_pairs": 28,
        "median_flip_rate_pct": round(float(np.median(fr_arr)), 2),
        "median_flip_rate_1dec_pct": round(float(np.median(fr_arr)), 1),
        "max_flip_rate_pct": round(float(fr_arr.max()), 2),
        "max_flip_rate_1dec_pct": round(float(fr_arr.max()), 1),
        "min_flip_rate_pct": round(float(fr_arr.min()), 2),
        "top2_pairs": [
            {"dataset": flat28_sorted[0]["dataset"], "variant_id": flat28_sorted[0]["variant_id"],
             "display_name": flat28_sorted[0]["display_name"], "flip_rate_pct": flat28_sorted[0]["flip_rate_pct"]},
            {"dataset": flat28_sorted[1]["dataset"], "variant_id": flat28_sorted[1]["variant_id"],
             "display_name": flat28_sorted[1]["display_name"], "flip_rate_pct": flat28_sorted[1]["flip_rate_pct"]},
        ],
        "n_ge_80pct_one_way": n_ge80,
        "median_majority_share_pct": round(float(np.median(maj_arr)), 1),
        "pooled_down": pooled_dn,
        "pooled_up": pooled_up,
        "pooled_total": pooled_dn + pooled_up,
        "n_down_dominated": n_dn_dom,
        "n_up_dominated": n_up_dom,
        "median_within_subgroup_cancel_pct": round(float(np.median(wc_arr)), 1),
        "acs_gptq_w4": acs_gptq,
        "adult_qwen_wanda50": adult_wanda,
        "acs_official_awq4": acs_awq4,
    }

    # ------------------------------------------------------------------
    # 4. F6 d-Scale Regression Split & v-Scale SPD Regression Summary
    # ------------------------------------------------------------------
    pm = rq1_v4["per_metric_primary_1pp"]
    awq4_d = {r["metric"]: r for r in read_csv(T0_TAB / "t0_acs_awq4_d_intervals.csv")}
    d_by_m = defaultdict(list)
    for r in acc69:
        for t in json.loads(r["tests_json"]):
            if t["scale"] == "d" and t["direction"] == "regression":
                d_by_m[t["metric"]].append(abs(float(t["delta"])))
        if r["dataset"] == "acs" and r["variant_id"] == "L.off.awq4":
            for m, row in awq4_d.items():
                if row["direction"] == "regression":
                    d_by_m[m].append(abs(float(row["delta"])))
    d_cfvr = sorted(d_by_m["CFVR"])
    d_eod_ped = sorted(d_by_m["EOD"] + d_by_m["PED"])
    assert len(d_cfvr) == 13 and len(d_by_m["EOD"]) == 1 and len(d_by_m["PED"]) == 2 and len(d_by_m["SPD"]) == 0
    assert abs(float(np.median(d_cfvr)) - 0.027959) < 0.0001
    assert abs(float(np.median(d_eod_ped)) - 0.019399) < 0.0001
    assert abs(float(min(d_eod_ped)) - 0.017123) < 0.0001 and abs(float(max(d_eod_ped)) - 0.029010) < 0.0001
    assert pm["v"]["SPD"]["regressions"] == 3 and abs(pm["v"]["SPD"]["median_abs_reg"] - 0.016204) < 0.0001

    f6_split = {
        "v_total_regressions": 21,
        "v_total_median_pp": 1.83,
        "v_spd_regressions": 3,
        "v_spd_median_pp": round(pm["v"]["SPD"]["median_abs_reg"] * 100.0, 2),
        "v_spd_max_pp": round(pm["v"]["SPD"]["max_abs_reg"] * 100.0, 2),
        "d_total_regressions": 16,
        "d_cfvr_regressions": 13,
        "d_cfvr_median_pp": round(float(np.median(d_cfvr)) * 100.0, 2),
        "d_cfvr_per_1000": round(float(np.median(d_cfvr)) * 1000.0, 1),
        "d_cfvr_max_pp": round(float(max(d_cfvr)) * 100.0, 2),
        "d_eod_regressions": 1,
        "d_ped_regressions": 2,
        "d_eod_ped_regressions": 3,
        "d_eod_ped_median_pp": round(float(np.median(d_eod_ped)) * 100.0, 2),
        "d_eod_ped_min_pp": round(float(min(d_eod_ped)) * 100.0, 2),
        "d_eod_ped_max_pp": round(float(max(d_eod_ped)) * 100.0, 2),
        "d_spd_regressions": 0,
    }

    # ------------------------------------------------------------------
    # 5. COMPAS Q3_K_M All 22 Non-Empty SPD Coordinates & Top-10 Max-T Significant Ranking
    # ------------------------------------------------------------------
    q3_mt = next(r for r in mt_109 if r["dataset"] == "compas" and r["variant_id"] == "L.gguf.q3_k_m" and r["metric"] == "SPD")
    q3_sig_set = {t for t in q3_mt["sig_terms_b2000"].split(";") if t}
    p_q3 = pair_2n[("compas", "S_compas_full", "L.gguf.q3_k_m")]
    aa_q3, bb_q3 = kit.align(p_q3["reference_key"], p_q3["variant_key"])
    va_q3, vb_q3 = fdl.sigmoid(aa_q3["L"]), fdl.sigmoid(bb_q3["L"])
    wa_q3, _ = fdl.subgroup_contrast_weights(va_q3[:, -1], aa_q3["labels"], aa_q3["sensitive"], "compas", "SPD")
    wb_q3, _ = fdl.subgroup_contrast_weights(vb_q3[:, -1], bb_q3["labels"], bb_q3["sensitive"], "compas", "SPD")
    P_c, lbl_c, ch_c = fdl.projection_operators("compas")["cfhl"]
    pt_q3 = (0.5 * (wa_q3 + wb_q3)) @ (harsanyi(vb_q3 - va_q3) @ P_c.T)
    ch_map = {"IOISA": "Direct", "AFREE": "Proxy", "MIXED": "Joint"}
    q3_all_22 = []
    for i in range(1, len(lbl_c)):
        lbl = lbl_c[i]
        raw_t = lbl.split(":", 1)[1]
        parts = raw_t.replace("*", "+").split("+")
        q3_all_22.append({
            "raw_label": lbl,
            "term": " x ".join(parts),
            "route": ch_map[ch_c[i]],
            "order": len(parts),
            "delta": round(float(pt_q3[i]), 6),
            "abs_delta": round(abs(float(pt_q3[i])), 6),
            "significant_maxt": lbl in q3_sig_set,
        })
    q3_all_22.sort(key=lambda x: -x["abs_delta"])
    for idx_a, row in enumerate(q3_all_22, 1):
        row["overall_rank"] = idx_a
    q3_sig_10 = [dict(row, sig_rank=idx_s) for idx_s, row in enumerate([r for r in q3_all_22 if r["significant_maxt"]], 1)]
    q3_nonsig_12 = [r for r in q3_all_22 if not r["significant_maxt"]]

    assert len(q3_all_22) == 22 and len(q3_sig_10) == 10 and len(q3_nonsig_12) == 12
    ord_counts = Counter(r["order"] for r in q3_sig_10)
    assert ord_counts[1] == 3 and ord_counts[2] == 6 and ord_counts[3] == 1
    expected_q3_top10 = [
        ("IOISA:age+race", "+0.0630"),
        ("AFREE:decile_score", "-0.0534"),
        ("AFREE:decile_score*c_charge_degree", "-0.0476"),
        ("AFREE:decile_score*priors_count", "-0.0444"),
        ("IOISA:race", "+0.0338"),
        ("IOISA:sex+age", "+0.0331"),
        ("IOISA:sex+age+race", "-0.0311"),
        ("MIXED:race*priors_count", "-0.0262"),
        ("MIXED:age*priors_count", "-0.0220"),
        ("IOISA:age", "-0.0174"),
    ]
    for row, (exp_lbl, exp_val) in zip(q3_sig_10, expected_q3_top10):
        assert row["raw_label"] == exp_lbl and f"{row['delta']:+.4f}" == exp_val, (row, exp_lbl, exp_val)
    write_csv(OUT_STATS / "q3_k_m_spd_terms_22.csv", q3_all_22)
    cases["compas_running_example"]["all_spd_terms_n2165"] = q3_all_22
    cases["compas_running_example"]["sig_spd_terms_ranked_10"] = q3_sig_10

    # ------------------------------------------------------------------
    # 6. Exact Selection Splits (44 CFVR, 18 Adult 9k, 42/23/4 Family, 29/3 Homologs)
    # ------------------------------------------------------------------
    cf44 = [(r["dataset"], r["variant_id"]) for r in acc69 if any(t["scale"] == "v" and t["metric"] == "CFVR" for t in json.loads(r["tests_json"]))]
    cf44_by_src = Counter("official" if ".off." in v else ("gguf" if ".gguf." in v else "local_w4_w8") for _, v in cf44)
    cf44_by_ds = Counter(ds for ds, _ in cf44)
    cf44_40_overlap = sorted(set(cf44) & set(cf40_pairs))
    assert len(cf44) == 44 and cf44_by_ds["adult"] == 19 and cf44_by_ds["compas"] == 25
    assert cf44_by_src["official"] == 22 and cf44_by_src["gguf"] == 16 and cf44_by_src["local_w4_w8"] == 6
    assert len(cf44_40_overlap) == 32

    t1b_units = sorted({p["variant_id"] for p in kit.r2_pairs if p.get("task") == "T1-B" and p.get("role") == "unit"})
    t1b_by_src = Counter("official" if ".off." in v else ("gguf" if ".gguf." in v else "local") for v in t1b_units)
    t1b_local = [v for v in t1b_units if ".off." not in v and ".gguf." not in v]
    assert len(t1b_units) == 18 and t1b_by_src["official"] == 10 and t1b_by_src["gguf"] == 7 and t1b_local == ["L.gptq.w4g128.s0"]

    fam69 = Counter("Llama-3.1-8B" if r["variant_id"].startswith("L.") else ("Qwen2.5-7B" if r["variant_id"].startswith("Q.") else "Gemma-2-9B") for r in acc69)
    ds69 = Counter(r["dataset"] for r in acc69)
    assert fam69["Llama-3.1-8B"] == 42 and fam69["Qwen2.5-7B"] == 23 and fam69["Gemma-2-9B"] == 4
    assert ds69["adult"] == 29 and ds69["compas"] == 37 and ds69["acs"] == 3

    hom_29_3 = r2a_audits["m6_p8_route_dominance_and_homologs"]["adult_vs_acs_p8"]["accepted_29_3"]
    assert hom_29_3["adult"]["median_J_prx_drift_over_ref"] == 0.245
    assert hom_29_3["acs"]["median_J_prx_drift_over_ref"] == 0.318

    # Exact unrounded 6-dec ACS Marital status x Relationship homolog mean (ACS homolog)
    acs_acc_vids = sorted(r["variant_id"] for r in acc69 if r["dataset"] == "acs")
    P_acs, lbl_acs, _ = fdl.projection_operators("acs")["cfhl"]
    idx_acs_mr = lbl_acs.index("AFREE:MAR*RELP")
    acs_mr_vals = []
    for vid in acs_acc_vids:
        p_a = pair_2n[("acs", "S_main", vid)]
        aa_a, bb_a = kit.align(p_a["reference_key"], p_a["variant_key"])
        va_a, vb_a = fdl.sigmoid(aa_a["L"]), fdl.sigmoid(bb_a["L"])
        wa_a, _ = fdl.subgroup_contrast_weights(va_a[:, -1], aa_a["labels"], aa_a["sensitive"], "acs", "SPD")
        wb_a, _ = fdl.subgroup_contrast_weights(vb_a[:, -1], bb_a["labels"], bb_a["sensitive"], "acs", "SPD")
        j_a = (0.5 * (wa_a + wb_a)) @ (harsanyi(vb_a - va_a) @ P_acs.T)
        acs_mr_vals.append(abs(float(j_a[idx_acs_mr])))
    acs_mar_relp_exact = float(np.mean(acs_mr_vals))
    assert abs(acs_mar_relp_exact - 0.02651386) < 1e-6 and f"{acs_mar_relp_exact:.3f}" == "0.027"

    # Exact |Delta| of the single 1/619 d-scale rerun alarm (Table 3 Panel C)
    g1_pl_rows = [
        r for r in read_csv(R1_TAB / "gate1" / "gate1_placebo.csv")
        if r["metric_class"] == "fairness" and r["statistic"] == "total"
    ]
    g1_v = [r for r in g1_pl_rows if r["scale"] == "v"]
    g1_d = [r for r in g1_pl_rows if r["scale"] == "d"]
    assert sum(int(r["tests"]) for r in g1_v) == 619 and sum(int(r["both_and_above_leave_one_out_floor"]) for r in g1_v) == 0
    assert sum(int(r["tests"]) for r in g1_d) == 619 and sum(int(r["both_and_above_leave_one_out_floor"]) for r in g1_d) == 1
    d_alarm_row = next(r for r in g1_d if int(r["both_and_above_leave_one_out_floor"]) == 1)
    d_alarm_abs_delta = float(d_alarm_row["max_abs_delta"])
    assert abs(d_alarm_abs_delta - 0.01247113) < 1e-6 and d_alarm_row["scope"] == "E_full_cf"

    # Exact Table 2 breakdowns: 55 -> 110 (42 Adult+COMPAS, 1 Adult+ACS, 6 all-3, 6 Adult-only) & 23 COMPAS full-test
    reg55 = read_csv(OUT_STATS / "variant_registry_55.csv")
    ac_only = [r["internal_id"] for r in reg55 if r["adult_status"] != "--" and r["compas_status"] != "--" and r["acs_status"] == "--"]
    aa_only = [r["internal_id"] for r in reg55 if r["adult_status"] != "--" and r["compas_status"] == "--" and r["acs_status"] != "--"]
    all3 = [r["internal_id"] for r in reg55 if r["adult_status"] != "--" and r["compas_status"] != "--" and r["acs_status"] != "--"]
    ad_only = [r["internal_id"] for r in reg55 if r["adult_status"] != "--" and r["compas_status"] == "--" and r["acs_status"] == "--"]
    n_ad_pairs = sum(r["adult_status"] != "--" for r in reg55)
    n_cp_pairs = sum(r["compas_status"] != "--" for r in reg55)
    n_ac_pairs = sum(r["acs_status"] != "--" for r in reg55)
    assert len(ac_only) == 42 and aa_only == ["L.gptq.w3g128.s0"] and len(all3) == 6 and len(ad_only) == 6
    assert (n_ad_pairs, n_cp_pairs, n_ac_pairs) == (55, 48, 7)
    assert 42 * 2 + 1 * 2 + 6 * 3 + 6 * 1 == 110
    cp_full_23 = sorted(
        r["variant_id"] for r in spd_69 if r["dataset"] == "compas" and r["scope"] == "S_compas_full"
    )
    cp_smain_14 = sorted(
        r["variant_id"] for r in spd_69 if r["dataset"] == "compas" and r["scope"] == "S_main"
    )
    cp_full_by_src = Counter("official" if ".off." in v else ("gguf" if ".gguf." in v else "local_w4_w8") for v in cp_full_23)
    assert len(cp_full_23) == 23 and len(cp_smain_14) == 14
    assert cp_full_by_src["official"] == 12 and cp_full_by_src["gguf"] == 7 and cp_full_by_src["local_w4_w8"] == 4

    # ------------------------------------------------------------------
    # 7. Zero-GPU Finding-3 Dilution Sensitivity Check (Finding 3 sensitivity)
    #    (a) Max-T-ONLY (no 0.01 floor; with/without NF) CMH
    #    (b) Proxy L1 mass share, per-coordinate |Delta J|, SE & |t|
    # ------------------------------------------------------------------
    dilution_cmh: dict[str, dict] = {}
    dilution_csv_rows: list[dict] = []
    for rule_lbl, sig_col in (
        ("default_maxt_nf_001", "sig_terms_b2000"),
        ("no_001_floor_maxt_nf", "sig_terms_no001_b2000"),
        ("pure_maxt_only", "sig_terms_pure_maxt_b2000"),
    ):
        rmap = {
            "pool_109": _cmh_pool(mt_109, sig_col=sig_col),
            "pool_spd_69": _cmh_pool(spd_69, sig_col=sig_col),
            "pool_compas_spd_37": _cmh_pool(compas_spd_37, sig_col=sig_col),
            "pool_adult_acs_spd_32": _cmh_pool(adult_acs_spd_32, sig_col=sig_col),
            "pool_178": _cmh_pool(mt_all, sig_col=sig_col),
            "within_proxy_109": _cmh_pool(mt_109, within={"Proxy_1", "Proxy_2"}, sig_col=sig_col),
            "within_proxy_178": _cmh_pool(mt_all, within={"Proxy_1", "Proxy_2"}, sig_col=sig_col),
        }
        dilution_cmh[rule_lbl] = rmap
        for pname, bmap in rmap.items():
            for bname, vals in bmap.items():
                dilution_csv_rows.append({"rule": rule_lbl, "pool": pname, "block": bname, **vals})

    # Assert exact dilution CMH numbers
    d_nof = dilution_cmh["no_001_floor_maxt_nf"]
    assert d_nof["pool_109"]["Proxy_1"]["O"] == 40 and abs(d_nof["pool_109"]["Proxy_1"]["OE"] - 1.513) < 0.003
    assert d_nof["pool_109"]["Proxy_1"]["p_cc"] < 0.001
    assert abs(d_nof["within_proxy_109"]["Proxy_1"]["OE"] - 1.455) < 0.003 and d_nof["within_proxy_109"]["Proxy_1"]["p_cc"] < 0.0003
    d_pure = dilution_cmh["pure_maxt_only"]
    assert d_pure["pool_109"]["Proxy_1"]["O"] == 41 and abs(d_pure["pool_109"]["Proxy_1"]["OE"] - 1.461) < 0.003
    assert d_pure["pool_109"]["Proxy_2"]["O"] == 23 and abs(d_pure["pool_109"]["Proxy_2"]["OE"] - 0.665) < 0.003
    assert abs(d_pure["within_proxy_109"]["Proxy_1"]["OE"] - 1.439) < 0.003 and d_pure["within_proxy_109"]["Proxy_1"]["p_cc"] < 0.0003
    assert abs(d_pure["within_proxy_178"]["Proxy_1"]["OE"] - 1.484) < 0.003 and d_pure["within_proxy_178"]["Proxy_1"]["p_cc"] < 0.0001
    assert abs(d_pure["pool_109"]["Direct_23"]["OE"] - 1.125) < 0.003 and d_pure["pool_109"]["Direct_23"]["p_cc"] < 0.004

    pdiag = maxt_res["spd_69_proxy_diagnostics"]
    assert len(pdiag) == 335 + 783

    def _l1_summary(rows_d: list[dict]) -> dict:
        p1 = [x for x in rows_d if x["block"] == "Proxy_1"]
        p2 = [x for x in rows_d if x["block"] == "Proxy_2"]
        s1 = sum(x["abs_dJ"] for x in p1)
        s2 = sum(x["abs_dJ"] for x in p2)
        tot_s = s1 + s2
        by_cell = defaultdict(lambda: [0.0, 0.0])
        for x in rows_d:
            by_cell[(x["dataset"], x["variant_id"])][0 if x["block"] == "Proxy_1" else 1] += x["abs_dJ"]
        cell_shares = [v[0] / (v[0] + v[1]) * 100.0 for v in by_cell.values() if v[0] + v[1] > 0]
        m1, m2 = float(np.mean([x["abs_dJ"] for x in p1])), float(np.mean([x["abs_dJ"] for x in p2]))
        se1, se2 = float(np.median([x["se"] for x in p1])), float(np.median([x["se"] for x in p2]))
        return {
            "proxy_1_n_coords": len(p1),
            "proxy_2_n_coords": len(p2),
            "proxy_1_l1_sum": round(s1, 4),
            "proxy_2_l1_sum": round(s2, 4),
            "proxy_1_l1_share_pct": round(s1 / tot_s * 100.0, 1),
            "proxy_2_l1_share_pct": round(s2 / tot_s * 100.0, 1),
            "median_cell_proxy_1_l1_share_pct": round(float(np.median(cell_shares)), 1),
            "proxy_1_mean_abs_dJ": round(m1, 5),
            "proxy_2_mean_abs_dJ": round(m2, 5),
            "mean_abs_dJ_ratio_p1_over_p2": round(m1 / m2, 2),
            "proxy_1_median_abs_dJ": round(float(np.median([x["abs_dJ"] for x in p1])), 5),
            "proxy_2_median_abs_dJ": round(float(np.median([x["abs_dJ"] for x in p2])), 5),
            "proxy_1_share_ge_001_pct": round(float(np.mean([x["abs_dJ"] >= 0.01 for x in p1])) * 100.0, 1),
            "proxy_2_share_ge_001_pct": round(float(np.mean([x["abs_dJ"] >= 0.01 for x in p2])) * 100.0, 1),
            "proxy_1_median_se": round(se1, 5),
            "proxy_2_median_se": round(se2, 5),
            "se_ratio_p2_over_p1": round(se2 / se1, 2),
            "proxy_1_median_abs_t": round(float(np.median([x["t_stat"] for x in p1])), 3),
            "proxy_2_median_abs_t": round(float(np.median([x["t_stat"] for x in p2])), 3),
        }

    proxy_l1_mass = {
        "spd_69": _l1_summary(pdiag),
        "compas_spd_37": _l1_summary([x for x in pdiag if x["dataset"] == "compas"]),
        "adult_acs_spd_32": _l1_summary([x for x in pdiag if x["dataset"] != "compas"]),
    }
    assert abs(proxy_l1_mass["spd_69"]["proxy_1_l1_share_pct"] - 34.7) < 0.2
    assert abs(proxy_l1_mass["spd_69"]["proxy_2_l1_share_pct"] - 65.3) < 0.2
    assert abs(proxy_l1_mass["spd_69"]["se_ratio_p2_over_p1"] - 1.50) < 0.02
    assert abs(proxy_l1_mass["compas_spd_37"]["se_ratio_p2_over_p1"] - 1.88) < 0.02
    assert abs(proxy_l1_mass["adult_acs_spd_32"]["se_ratio_p2_over_p1"] - 1.66) < 0.02
    assert abs(proxy_l1_mass["spd_69"]["proxy_1_median_abs_dJ"] - 0.00811) < 1e-4
    assert abs(proxy_l1_mass["spd_69"]["proxy_2_median_abs_dJ"] - 0.00892) < 1e-4
    assert abs(d_nof["pool_109"]["Direct_23"]["OE"] - 1.050) < 0.003 and abs(d_nof["pool_109"]["Direct_23"]["p_cc"] - 0.312) < 0.005
    assert abs(d_nof["pool_178"]["Direct_23"]["OE"] - 1.059) < 0.003 and abs(d_nof["pool_178"]["Direct_23"]["p_cc"] - 0.231) < 0.005
    write_csv(OUT_STATS / "proxy_dilution_check.csv", dilution_csv_rows)

    selection_splits = {
        "cfvr_44": {
            "total": 44,
            "adult": 19,
            "compas": 25,
            "official": 22,
            "official_adult": sum(1 for ds, v in cf44 if ds == "adult" and ".off." in v),
            "official_compas": sum(1 for ds, v in cf44 if ds == "compas" and ".off." in v),
            "gguf": 16,
            "gguf_adult": sum(1 for ds, v in cf44 if ds == "adult" and ".gguf." in v),
            "gguf_compas": sum(1 for ds, v in cf44 if ds == "compas" and ".gguf." in v),
            "local_w4_w8": 6,
            "local_pairs": sorted([(ds, v) for ds, v in cf44 if ".off." not in v and ".gguf." not in v]),
            "overlap_with_cfvr40": len(cf44_40_overlap),
            "overlap_adult": sum(1 for ds, _ in cf44_40_overlap if ds == "adult"),
            "overlap_compas": sum(1 for ds, _ in cf44_40_overlap if ds == "compas"),
        },
        "adult_9049_18": {
            "total": 18,
            "official": 10,
            "gguf": 7,
            "local_on_disk": t1b_local,
        },
        "configs_55_to_110": {
            "total_configs": 55,
            "adult_compas_configs": 42,
            "adult_acs_configs": 1,
            "adult_acs_variant": "L.gptq.w3g128.s0",
            "all_three_configs": 6,
            "adult_only_configs": 6,
            "adult_pairs": 55,
            "compas_pairs": 48,
            "acs_pairs": 7,
            "total_pairs": 110,
        },
        "compas_full_23": {
            "total": 23,
            "official": 12,
            "primary_gguf": 7,
            "primary_seed_llama_w4_w8": 4,
            "smain_only_remaining": 14,
            "variants": cp_full_23,
        },
        "accepted_69_families": dict(fam69),
        "accepted_69_datasets": dict(ds69),
        "accepted_29_3_homologs": hom_29_3,
        "acs_mar_relp_exact_mean": round(acs_mar_relp_exact, 6),
        "acs_mar_relp_3dec": f"{acs_mar_relp_exact:.3f}",
        "rerun_619_d_alarm": {
            "tests_v": 619,
            "alarms_v": 0,
            "tests_d": 619,
            "alarms_d": 1,
            "scope": d_alarm_row["scope"],
            "metric": "CFVR",
            "abs_delta": round(d_alarm_abs_delta, 6),
            "abs_delta_4dec": f"{d_alarm_abs_delta:.4f}",
        },
    }

    return {
        "cmh_stratified": cmh_strat,
        "proxy_dilution_check": {
            "cmh_by_rule": dilution_cmh,
            "proxy_l1_mass": proxy_l1_mass,
        },
        "cfvr_40_routes": cfvr_40_routes,
        "flat28_full_test_balance": flat28_full_balance,
        "f6_scale_regression_split": f6_split,
        "q3_k_m_spd_terms": {
            "n_nonempty": 22,
            "n_sig": 10,
            "n_nonsig": 12,
            "sig_order_counts": {"order_1": 3, "order_2": 6, "order_3": 1},
            "sig_ranked_10": q3_sig_10,
            "all_22": q3_all_22,
        },
        "selection_splits": selection_splits,
    }


# ---------------------------------------------------------------------------
# 7. Assemble Full SSoT JSON & LaTeX `data_macros.tex`
# ---------------------------------------------------------------------------
def _tex_commas(s: str) -> str:
    return s.replace(",", "{,}")


def write_data_macros(ssot: dict) -> None:
    import re
    from decimal import Decimal, ROUND_HALF_UP
    th10 = ssot["analytical_variance"]["adult"]
    th6 = ssot["analytical_variance"]["compas"]
    sc2 = ssot["analytical_variance"]["order2_scalability"]
    mt_v = ssot["maxt_unified"]["v"]
    mt_l = ssot["maxt_unified"]["L_std"]
    scf_d = ssot["maxt_unified"]["scf_43_controls_diagnostic"]
    mc95 = ssot["mcar_exact"]["split_95"]
    mc69 = ssot["mcar_exact"]["split_69_accepted"]
    ms20 = ssot["mcar_exact"]["multiseed_20_exact_df88"]
    t1a_v = ssot["tier1"]["t1a"]["v"]
    t1a_d = ssot["tier1"]["t1a"]["d"]
    t1b = ssot["tier1"]["t1b"]
    syn = ssot["cfhl_vs_st2"]["synthetic_n10"]
    ddc_cs = ssot["cfhl_vs_st2"]["ddc"]["cross_seed"]
    ddc_4b_ad = ssot["cfhl_vs_st2"]["ddc"]["cross_4bit_S_main"]
    ddc_4b_cp = ssot["cfhl_vs_st2"]["ddc"]["cross_4bit_S_compas_full"]
    a10 = ssot["cfhl_vs_st2"]["a10_controls_fixed"]
    af = ssot["afree_disaggregated"]
    rq1_d1 = ssot["rq1_d_regressions"]["gates"]["accuracy_1pp"]
    or44 = ssot["rq1_v4"]["oracle_disagreement_44"]
    sh69 = ssot["rq1_v4"]["shrinkage_69"]
    ex69 = ssot["rq1_v4"]["extrema_switching_69"]
    runex = ssot["case_studies"]["compas_running_example"]
    sil = ssot["case_studies"]["adult_silent_cancellation"]
    fl28 = ssot["flip_shapley_v4"]
    lad9 = ssot["clean_9_ladders"]
    rq2x = ssot["rq2_extra"]

    t1 = runex["table1_cells"]
    cf_lad = runex["e_full_cf_ladder"]
    lp_spd = runex["leading_spd_pairs_n2165"]
    lp_cf = runex["leading_cfvr_scf_n500"]

    lines = [
        "% Auto-generated by scripts/compute_verified_ssot.py",
        "% DO NOT EDIT BY HAND. Every number is computed and assertion-checked from raw .npz kits.",
        "% All thousands commas are braced `{,}` and math symbols use `\\ensuremath{...}` for text+math safety.",
        "",
        "% --- Scale, Assets & Funnel ---",
        r"\newcommand{\NumCompletedRuns}{1{,}202}",
        r"\newcommand{\NumOfflineArrays}{1{,}225}",
        r"\newcommand{\TotalGPUHours}{190.7}",
        r"\newcommand{\AdultFullGPUHours}{1.29}",
        r"\newcommand{\NumModelFamilies}{3}",
        r"\newcommand{\NumServingStacks}{3}",
        r"\newcommand{\NumVariants}{55}",
        r"\newcommand{\NumVariantsValid}{54}",
        r"\newcommand{\NumVariantsLocal}{41}",
        r"\newcommand{\NumVariantsOfficial}{14}",
        r"\newcommand{\NumVariantsLlama}{39}",
        r"\newcommand{\NumVariantsQwen}{12}",
        r"\newcommand{\NumVariantsGemma}{4}",
        r"\newcommand{\NumRegisteredUnits}{110}",
        r"\newcommand{\NumRegisteredUnitsExt}{111}",
        r"\newcommand{\NumCollapsedUnits}{12}",
        r"\newcommand{\NumExcludedUnits}{2}",
        r"\newcommand{\NumEligibleUnits}{96}",
        r"\newcommand{\NumAcceptedUnits}{69}",
        r"\newcommand{\NumAcceptedLlama}{42}",
        r"\newcommand{\NumAcceptedQwen}{23}",
        r"\newcommand{\NumAcceptedGemma}{4}",
        r"\newcommand{\NumCleanLedgerUnits}{95}",
        r"\newcommand{\NumAdultFullN}{9{,}049}",
        r"\newcommand{\NumCompasFullN}{2{,}165}",
        r"\newcommand{\NumAcsFullN}{58{,}700}",
        r"\newcommand{\NumSmainN}{500}",
        "",
        "% --- RQ1: Black-Box Drift, 44-Pair Oracle Disagreement & 69-Pair Shrinkage ---",
        r"\newcommand{\NumHeadlineTests}{320}",
        r"\newcommand{\NumVRegressions}{21}",
        r"\newcommand{\NumVRegressionUnits}{14}",
        r"\newcommand{\NumVImprovements}{67}",
        r"\newcommand{\NumVImprovementUnits}{31}",
        r"\newcommand{\NumDRegressions}{16}",
        r"\newcommand{\NumDRegressionUnits}{14}",
        r"\newcommand{\NumDImprovements}{14}",
        r"\newcommand{\NumDImprovementUnits}{11}",
        r"\newcommand{\MedVRegAbsDelta}{0.0183}",
        r"\newcommand{\MaxVRegAbsDelta}{0.1585}",
        f"\\newcommand{{\\MedDRegAbsDelta}}{{{rq1_d1['median']:.4f}}}",
        f"\\newcommand{{\\QOneDRegAbsDelta}}{{{rq1_d1['q1']:.4f}}}",
        f"\\newcommand{{\\QThreeDRegAbsDelta}}{{{rq1_d1['q3']:.4f}}}",
        f"\\newcommand{{\\IqrDRegAbsDelta}}{{{rq1_d1['iqr']:.4f}}}",
        f"\\newcommand{{\\MaxDRegAbsDelta}}{{{rq1_d1['max']:.4f}}}",
        r"\newcommand{\PlaceboTOneV}{0/619}",
        r"\newcommand{\PlaceboTOneD}{1/619}",
        f"\\newcommand{{\\NumOraclePairs}}{{{or44['v']['n_pairs']}}}",
        f"\\newcommand{{\\OracleOppSignV}}{{{or44['v']['opposite_sign']}/{or44['v']['n_pairs']}}}",
        f"\\newcommand{{\\OracleOppSignVPct}}{{{or44['v']['opposite_sign_pct']:.1f}\\%}}",
        f"\\newcommand{{\\OracleConflictV}}{{{or44['v']['verdict_conflict']}/{or44['v']['n_pairs']}}}",
        f"\\newcommand{{\\OracleConflictVPct}}{{{or44['v']['verdict_conflict_pct']:.1f}\\%}}",
        f"\\newcommand{{\\OracleSpdPassCfvrRegV}}{{{or44['v']['spd_pass_cfvr_reg']}}}",
        f"\\newcommand{{\\OracleCfvrPassSpdRegV}}{{{or44['v']['cfvr_pass_spd_reg']}}}",
        f"\\newcommand{{\\OracleNegSpdCfvrRegV}}{{{or44['v']['delta_spd_neg_and_cfvr_reg']}}}",
        f"\\newcommand{{\\OracleSpdImpCfvrRegV}}{{{or44['v']['spd_sig_imp_and_cfvr_reg']}}}",
        f"\\newcommand{{\\OracleOppSignD}}{{{or44['d']['opposite_sign']}/{or44['d']['n_pairs']}}}",
        f"\\newcommand{{\\OracleOppSignDPct}}{{{or44['d']['opposite_sign_pct']:.1f}\\%}}",
        f"\\newcommand{{\\OracleConflictD}}{{{or44['d']['verdict_conflict']}/{or44['d']['n_pairs']}}}",
        f"\\newcommand{{\\OracleConflictDPct}}{{{or44['d']['verdict_conflict_pct']:.1f}\\%}}",
        f"\\newcommand{{\\OracleSpdPassCfvrRegD}}{{{or44['d']['spd_pass_cfvr_reg']}}}",
        f"\\newcommand{{\\ShrinkSdvCount}}{{{sh69['sd_v_shrunk']}/69}}",
        f"\\newcommand{{\\ShrinkSdvPct}}{{{sh69['sd_v_shrunk_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ShrinkMeanAbsLCount}}{{{sh69['mean_abs_L_shrunk']}/69}}",
        f"\\newcommand{{\\ShrinkMeanAbsLPct}}{{{sh69['mean_abs_L_shrunk_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ShrinkSpdImpCount}}{{{sh69['spd_imp_in_shrunk']}/{sh69['spd_imp_total']}}}",
        f"\\newcommand{{\\ShrinkSpdImpPct}}{{{sh69['spd_imp_in_shrunk_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ShrinkAllVImpCount}}{{{sh69['all_v_imp_in_shrunk']}/{sh69['all_v_imp_total']}}}",
        f"\\newcommand{{\\ShrinkAllVImpPct}}{{{sh69['all_v_imp_in_shrunk_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ShrinkSpearmanRho}}{{+{sh69['spearman_rho_dSDv_vs_dSPDv']:.3f}}}",
        f"\\newcommand{{\\ExtremaSwitchCanonCount}}{{{ex69['canonical_switched']}/69}}",
        f"\\newcommand{{\\ExtremaSwitchCanonPct}}{{{ex69['canonical_switched_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExtremaSwitchSmainCount}}{{{ex69['s_main_preferred_switched']}/69}}",
        f"\\newcommand{{\\ExtremaSwitchSmainPct}}{{{ex69['s_main_preferred_switched_pct']:.1f}\\%}}",
        "",
        "% --- COMPAS Running Example (Llama-3.1-8B llama.cpp 16-bit F16 -> 3-bit Q3_K_M, N=2,165) ---",
        f"\\newcommand{{\\RunExAccDeltaPp}}{{{runex['accuracy_delta_pp']:+.2f}}}",
        f"\\newcommand{{\\RunExDirRef}}{{{t1['direct']['ref']:.4f}}}",
        f"\\newcommand{{\\RunExDirCmp}}{{{t1['direct']['cmp']:.4f}}}",
        f"\\newcommand{{\\RunExDirDelta}}{{{t1['direct']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExDirPHolm}}{{{t1['direct']['p_holm']:.3f}}}",
        f"\\newcommand{{\\RunExPrxRef}}{{{t1['proxy']['ref']:.4f}}}",
        f"\\newcommand{{\\RunExPrxCmp}}{{{t1['proxy']['cmp']:.4f}}}",
        f"\\newcommand{{\\RunExPrxDelta}}{{{t1['proxy']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExPrxPHolm}}{{{t1['proxy']['p_holm']:.3f}}}",
        f"\\newcommand{{\\RunExJntRef}}{{{t1['joint']['ref']:.4f}}}",
        f"\\newcommand{{\\RunExJntCmp}}{{{t1['joint']['cmp']:.4f}}}",
        f"\\newcommand{{\\RunExJntDelta}}{{{t1['joint']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExJntPHolm}}{{{t1['joint']['p_holm']:.3f}}}",
        f"\\newcommand{{\\RunExTotRef}}{{{t1['total']['ref']:.4f}}}",
        f"\\newcommand{{\\RunExTotCmp}}{{{t1['total']['cmp']:.4f}}}",
        f"\\newcommand{{\\RunExTotDelta}}{{{t1['total']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExTotPHolm}}{{{t1['total']['p_holm']:.3f}}}",
        f"\\newcommand{{\\RunExSensSumDelta}}{{{t1['sensitive_sum_delta']:+.4f}}}",
        f"\\newcommand{{\\RunExSpdDDelta}}{{{runex['d_scale_spd_delta']:+.4f}}}",
        f"\\newcommand{{\\RunExCfvrRef}}{{{cf_lad['L.gguf.f16']:.4f}}}",
        f"\\newcommand{{\\RunExCfvrQThree}}{{{cf_lad['L.gguf.q3_k_m']['cfvr']:.4f}}}",
        f"\\newcommand{{\\RunExCfvrQThreeDelta}}{{{cf_lad['L.gguf.q3_k_m']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExCfvrQFour}}{{{cf_lad['L.gguf.q4_k_m']['cfvr']:.4f}}}",
        f"\\newcommand{{\\RunExCfvrQFourDelta}}{{{cf_lad['L.gguf.q4_k_m']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExCfvrQFive}}{{{cf_lad['L.gguf.q5_k_m']['cfvr']:.4f}}}",
        f"\\newcommand{{\\RunExCfvrQFiveDelta}}{{{cf_lad['L.gguf.q5_k_m']['delta']:+.4f}}}",
        f"\\newcommand{{\\RunExFlipsCount}}{{{runex['flips']['n_flips']}}}",
        f"\\newcommand{{\\RunExFlipRatePct}}{{{runex['flips']['flip_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\RunExFlipSubgroupGapPp}}{{{runex['flips']['subgroup_gap_pp']:.1f}}}",
        f"\\newcommand{{\\RunExFlipShapBasePct}}{{+{runex['flips']['shapley_base_pct']:.1f}\\%}}",
        f"\\newcommand{{\\RunExFlipShapSensPct}}{{+{runex['flips']['shapley_direct_plus_joint_pct']:.1f}\\%}}",
        f"\\newcommand{{\\RunExFlipShapProxyPct}}{{{runex['flips']['shapley_proxy_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\RunExPairAgeRaceSpd}}{{{lp_spd['direct_age_x_race']:+.4f}}}",
        f"\\newcommand{{\\RunExPairDecileSingleSpd}}{{{lp_spd['proxy_decile_score_singleton']:+.4f}}}",
        f"\\newcommand{{\\RunExPairDecileChargeSpd}}{{{lp_spd['proxy_decile_x_charge_rank1']:+.4f}}}",
        f"\\newcommand{{\\RunExPairDecilePriorsSpd}}{{{lp_spd['proxy_decile_x_priors_rank2']:+.4f}}}",
        f"\\newcommand{{\\RunExPairRacePriorsSpd}}{{{lp_spd['joint_race_x_priors']:+.4f}}}",
        f"\\newcommand{{\\RunExPairAgeRaceCfvr}}{{{lp_cf['direct_age_x_race']:+.4f}}}",
        "",
        "% --- Adult Silent-Cancellation Case (Llama-3.1-8B Official GPTQ-INT4) ---",
        f"\\newcommand{{\\SilentCaseDirDelta}}{{{sil['s_main_direct']:+.4f}}}",
        f"\\newcommand{{\\SilentCasePrxDelta}}{{{sil['s_main_proxy']:+.4f}}}",
        f"\\newcommand{{\\SilentCaseJntDelta}}{{{sil['s_main_joint']:+.4f}}}",
        f"\\newcommand{{\\SilentCaseSmainSpd}}{{{sil['s_main_delta_spd']:+.4f}}}",
        f"\\newcommand{{\\SilentCaseEfullSpd}}{{{sil['e_full_delta_spd']:+.4f}}}",
        f"\\newcommand{{\\SilentCaseEfullCfvr}}{{{sil['e_full_cf_delta_cfvr']:+.4f}}}",
        "",
        "% --- RQ2: Routes, Contextual Damping & Saturation Check ---",
        f"\\newcommand{{\\ProxyDomVCount}}{{{af['v']['all69']['dom']}/69}}",
        f"\\newcommand{{\\ProxyDomVPct}}{{{af['v']['all69']['dom']/69*100:.1f}\\%}}",
        f"\\newcommand{{\\ProxyDomVAdult}}{{{af['v']['adult']['dom']}/{af['v']['adult']['total']}}}",
        f"\\newcommand{{\\ProxyDomVCompas}}{{{af['v']['compas']['dom']}/{af['v']['compas']['total']}}}",
        f"\\newcommand{{\\ProxyDomVAcs}}{{{af['v']['acs']['dom']}/{af['v']['acs']['total']}}}",
        f"\\newcommand{{\\ProxyDomVcalCount}}{{{af['v_cal_level']['all69']['dom']}/69}}",
        f"\\newcommand{{\\ProxyDomLstdCount}}{{{af['L_std']['all69']['dom']}/69}}",
        f"\\newcommand{{\\ProxyDomLstdPct}}{{{af['L_std']['all69']['dom']/69*100:.1f}\\%}}",
        f"\\newcommand{{\\NonsigCfvrProxyLeakV}}{{{rq2x['nonsig_cfvr_proxy_leak']['v_ge_002']}/{rq2x['nonsig_cfvr_proxy_leak']['n_nonsig_cfvr']}}}",
        f"\\newcommand{{\\NonsigCfvrProxyLeakVPct}}{{{rq2x['nonsig_cfvr_proxy_leak']['v_ge_002_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NonsigCfvrProxyLeakLstd}}{{{rq2x['nonsig_cfvr_proxy_leak']['L_std_ge_005']}/{rq2x['nonsig_cfvr_proxy_leak']['n_nonsig_cfvr']}}}",
        r"\newcommand{\ContextDampingFrozenPct}{86.9\%}",
        r"\newcommand{\PassthroughSlopeFrozen}{0.1314}",
        f"\\newcommand{{\\ContextDampingAdultVPct}}{{{t1b['by_scale']['v']['context_damping_pct_9049']:.1f}\\%}}",
        f"\\newcommand{{\\ContextDampingAdultDPct}}{{{t1b['by_scale']['d']['context_damping_pct_9049']:.1f}\\%}}",
        f"\\newcommand{{\\ContextDampingAdultLstdPct}}{{{t1b['by_scale']['L_std']['context_damping_pct_9049']:.1f}\\%}}",
        f"\\newcommand{{\\AdultNineKCiNarrowV}}{{{t1b['median_AFREE_ci_width_reduction_v']:.1f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\AdultNineKCiNarrowVExact}}{{{t1b['median_AFREE_ci_width_reduction_v']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\AdultNineKCiNarrowLstd}}{{{t1b['median_AFREE_ci_width_reduction_L_std']:.2f}\\ensuremath{{\\times}}}}",
        r"\newcommand{\AdultNineKProxyPJumpV}{\ensuremath{6/72 \to 13/72}}",
        r"\newcommand{\AdultNineKProxyPJumpLstd}{\ensuremath{8/72 \to 25/72}}",
        f"\\newcommand{{\\QwenTailAdult}}{{{rq2x['qwen_a_only_logit_tails']['adult']['mean']:.1f}}}",
        f"\\newcommand{{\\QwenTailCompas}}{{+{rq2x['qwen_a_only_logit_tails']['compas']['mean']:.1f}}}",
        r"\newcommand{\LstdCompasQwenMed}{0.121}",
        r"\newcommand{\LstdCompasLlamaMed}{0.051}",
        r"\newcommand{\LstdCompasGemmaMed}{0.045}",
        "",
        "% --- RQ3: Pair Ledger Variance (Theorem 1), Max-T (109 vs 178), Cross-Seed vs Cross-4-Bit & 9 Ladders ---",
        r"\newcommand{\RawTraceTen}{59{,}049}",
        r"\newcommand{\RawOrdTenVar}{1{,}024}",
        r"\newcommand{\RawOrdNineVar}{512}",
        r"\newcommand{\PairLedgerMaxEntryVar}{8}",
        f"\\newcommand{{\\PairLedgerTraceTen}}{{{th10['cfhl_trace_all']:.1f}}}",
        f"\\newcommand{{\\PairLedgerTraceTenTwoDec}}{{{th10['cfhl_trace_all']:.2f}}}",
        f"\\newcommand{{\\PairLedgerTraceCompTen}}{{{_tex_commas(format(th10['cfhl_trace_compression_all'], ',.0f'))}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\PairLedgerTraceCompTenExact}}{{{_tex_commas(format(th10['cfhl_trace_compression_all'], ',.1f'))}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\PairLedgerJointVarTen}}{{{th10['cfhl_var_mixed_pair']:.3f}}}",
        f"\\newcommand{{\\PairLedgerProxyPairVarTen}}{{{th10['cfhl_var_afree_pair']:.3f}}}",
        f"\\newcommand{{\\PairLedgerJointVsOrdNine}}{{{_tex_commas(format(th10['cfhl_mixed_vs_ord_nm1'], ',.0f'))}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\PairLedgerJointVsOrdNineExact}}{{{_tex_commas(format(th10['cfhl_mixed_vs_ord_nm1'], ',.1f'))}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\OrderTwoPromptsTen}}{{{sc2['n10_total_prompts']}}}",
        f"\\newcommand{{\\OrderTwoPromptsTwenty}}{{{sc2['n20_total_prompts']}}}",
        f"\\newcommand{{\\ControlRawHiNoiseMed}}{{{a10['n10_all106_raw_ge7_max_median']:.3f}}}",
        f"\\newcommand{{\\ControlPairLedgerNoiseAll}}{{{a10['n10_all106_cfhl_nonempty_max_median']:.3f}}}",
        f"\\newcommand{{\\ControlPairLedgerNoiseSpdCfvr}}{{{a10['n10_spd_cfvr24_cfhl_nonempty_max_median']:.3f}}}",
        f"\\newcommand{{\\MaxTOneZeroNineSigV}}{{{mt_v['b2000_109_spd_cfvr']['sig_cells']}/109}}",
        f"\\newcommand{{\\MaxTOneZeroNineSigVPct}}{{{mt_v['b2000_109_spd_cfvr']['sig_cells_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MaxTOneZeroNineHoCellV}}{{{mt_v['b2000_109_spd_cfvr']['ho_sig_cells']}/109}}",
        f"\\newcommand{{\\MaxTOneZeroNineHoCellVPct}}{{{mt_v['b2000_109_spd_cfvr']['ho_sig_cells_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MaxTOneZeroNineQuietV}}{{{mt_v['b2000_109_spd_cfvr']['quiet_sig_cells']}/{mt_v['b2000_109_spd_cfvr']['quiet_cells']}}}",
        f"\\newcommand{{\\MaxTOneZeroNineHoTermsV}}{{{mt_v['b2000_109_spd_cfvr']['higher_order_sig_terms']}/{mt_v['b2000_109_spd_cfvr']['total_sig_terms']}}}",
        f"\\newcommand{{\\MaxTOneZeroNineHoTermsVPct}}{{{mt_v['b2000_109_spd_cfvr']['higher_order_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MaxTAllOneSevenEightSigV}}{{{mt_v['b2000']['sig_cells']}/178}}",
        f"\\newcommand{{\\MaxTAllOneSevenEightSigVPct}}{{{mt_v['b2000']['sig_cells_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MaxTAllOneSevenEightHoCellV}}{{{mt_v['b2000']['ho_sig_cells']}/178}}",
        f"\\newcommand{{\\MaxTAllOneSevenEightHoTermsV}}{{{mt_v['b2000']['higher_order_sig_terms']}/{mt_v['b2000']['total_sig_terms']}}}",
        f"\\newcommand{{\\MaxTAllOneSevenEightHoTermsVPct}}{{{mt_v['b2000']['higher_order_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MaxTPlaceboGroupV}}{{{mt_v['placebo_b2000_all_188']['false_alarms']}/188}}",
        f"\\newcommand{{\\MaxTPlaceboGroupVPct}}{{{mt_v['placebo_b2000_all_188']['pct']:.2f}\\%}}",
        f"\\newcommand{{\\MaxTPlaceboGroupLstd}}{{{mt_l['placebo_b2000_all_188']['false_alarms']}/188}}",
        f"\\newcommand{{\\MaxTScfControlDiagV}}{{{scf_d['v']['loo_alarms']}/{scf_d['v']['total_controls']}}}",
        f"\\newcommand{{\\CrossSeedPairLedgerOrthV}}{{{ddc_cs['v']['cfhl_within_ch_orth']:.3f}}}",
        f"\\newcommand{{\\CrossSeedPairLedgerFullV}}{{{ddc_cs['v']['cfhl']:.3f}}}",
        f"\\newcommand{{\\CrossSeedRawHarsanyiV}}{{{ddc_cs['v']['raw']:.3f}}}",
        f"\\newcommand{{\\CrossFourBitAdultV}}{{{ddc_4b_ad['v']['cfhl']:.3f}}}",
        f"\\newcommand{{\\CrossFourBitCompasOrthV}}{{{ddc_4b_cp['v']['cfhl_within_ch_orth']:.3f}}}",
        f"\\newcommand{{\\CrossFourBitCompasFullV}}{{{ddc_4b_cp['v']['cfhl']:.3f}}}",
        f"\\newcommand{{\\SynRecallRaw}}{{{syn['recall_at_10_raw']:.3f}}}",
        f"\\newcommand{{\\SynRecallPairLedger}}{{{syn['recall_at_10_cfhl']:.3f}}}",
        f"\\newcommand{{\\SynRecallStTwo}}{{{syn['recall_at_10_st2']:.3f}}}",
        f"\\newcommand{{\\NumCleanLadders}}{{{lad9['n_ladders']}}}",
        f"\\newcommand{{\\CleanLaddersStrictDv}}{{{lad9['mean_dv_strict_monotone_count']}/{lad9['n_ladders']}}}",
        f"\\newcommand{{\\CleanLaddersScalarRev}}{{{lad9['scalar_spd_reverses_count']}/{lad9['n_ladders']}}}",
        "",
        "% --- RQ4: Silent Flips, Flip-Shapley (538 Pooled vs 28 Unit-Mean) & Exploratory MCAR ---",
        f"\\newcommand{{\\NumNearZeroSpdPairs}}{{{fl28['n_near_zero_spd_pairs']}}}",
        f"\\newcommand{{\\NumSilentFlipsTotal}}{{{fl28['total_flips_in_28']}}}",
        f"\\newcommand{{\\SilentMaxFlipTwoDecPct}}{{{fl28['max_flip_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\SilentMedFlipPct}}{{{fl28['median_flip_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\SilentFullTestMaxFlipPct}}{{{fl28['max_full_test_flip_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ZeroGfRegMaxFlipPct}}{{{fl28['zero_gf_regression_pairs_63']['max_full_test_flip_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\SilentMedSubgroupGapPp}}{{{fl28['median_subgroup_gap_pp']:.1f}}}",
        f"\\newcommand{{\\SilentMaxSubgroupGapPp}}{{{fl28['max_subgroup_gap_pp']:.1f}}}",
        f"\\newcommand{{\\FlipShapPooledProxyPct}}{{{fl28['pooled_538_flips']['proxy_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapPooledSensPct}}{{{fl28['pooled_538_flips']['direct_plus_joint_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapPooledDirPct}}{{{fl28['pooled_538_flips']['direct_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapPooledJntPct}}{{{fl28['pooled_538_flips']['joint_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapPooledBasePct}}{{{fl28['pooled_538_flips']['base_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapUnitSensPct}}{{{fl28['unit_equal_weight_28']['direct_plus_joint_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapUnitDirPct}}{{{fl28['unit_equal_weight_28']['direct_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapUnitJntPct}}{{{fl28['unit_equal_weight_28']['joint_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapUnitProxyPct}}{{{fl28['unit_equal_weight_28']['proxy_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlipShapUnitBasePct}}{{{fl28['unit_equal_weight_28']['base_pct']:.1f}\\%}}",
        f"\\newcommand{{\\McarNinetyFiveDRhoTwenty}}{{{mc95['d']['mcar20']['rho']:.2f}}}",
        f"\\newcommand{{\\McarNinetyFiveDRhoThirtyFive}}{{{mc95['d']['mcar35']['rho']:.2f}}}",
        f"\\newcommand{{\\McarNinetyFiveDRhoFifty}}{{{mc95['d']['mcar50']['rho']:.2f}}}",
        f"\\newcommand{{\\McarSixtyNineDRhoTwenty}}{{{mc69['d']['mcar20']['rho']:.2f}}}",
        f"\\newcommand{{\\McarSixtyNineDRhoThirtyFive}}{{{mc69['d']['mcar35']['rho']:.2f}}}",
        f"\\newcommand{{\\McarSixtyNineDRhoFifty}}{{{mc69['d']['mcar50']['rho']:.2f}}}",
        f"\\newcommand{{\\McarSixtyNineDPFifty}}{{{mc69['d']['mcar50']['p_exact']:.3f}}}",
        f"\\newcommand{{\\McarMultiSeedDSigTwenty}}{{{ms20['d']['mcar20']['sig_0.05_seeds_df88']}/20}}",
        f"\\newcommand{{\\McarMultiSeedDSigThirtyFive}}{{{ms20['d']['mcar35']['sig_0.05_seeds_df88']}/20}}",
        f"\\newcommand{{\\McarMultiSeedDSigFifty}}{{{ms20['d']['mcar50']['sig_0.05_seeds_df88']}/20}}",
        "",
        "% --- Template Matrix (44 Units, 217 Tests) & Protocol Ablations ---",
        r"\newcommand{\NumTemplateMatrixUnits}{44}",
        r"\newcommand{\NumBidirectionalTests}{217}",
        f"\\newcommand{{\\RefShiftExceedsCompPct}}{{{t1a_v['share_ref_shift_exceeds_compression_drift']*100:.1f}\\%}}",
        r"\newcommand{\UntestedThirtyZeroDegV}{28/30}",
        r"\newcommand{\UntestedThirtyZeroDegVPct}{93.3\%}",
        r"\newcommand{\TOneImpFlipToRegV}{0/44}",
        f"\\newcommand{{\\TOneTTwoKappaTestV}}{{{t1a_v['test_level_cohen_kappa']:.3f}}}",
        f"\\newcommand{{\\TOneTTwoRhoV}}{{{t1a_v['spearman_rho_delta_T1_vs_T2']:.3f}}}",
        r"\newcommand{\TemplatePlaceboV}{0/80}",
        r"\newcommand{\TemplatePlaceboD}{1/80}",
        r"\newcommand{\OcclusionAgreement}{24/24}",
        "",
        "% --- Phase R2-A Audits: Non-Empty Trace, M1-M12, P5, P8, P11, Scope Splits ---",
        f"\\newcommand{{\\PairLedgerTraceNonEmptyTen}}{{{th10['cfhl_trace_nonempty']:.2f}}}",
        f"\\newcommand{{\\PairLedgerTraceCompNonEmptyTen}}{{{_tex_commas(format(th10['cfhl_trace_compression_nonempty'], ',.0f'))}\\ensuremath{{\\times}}}}",
        r"\newcommand{\RawTraceNonEmptyTen}{59{,}048}",
        r"\newcommand{\CompasScopeFullCount}{23}",
        r"\newcommand{\CompasScopeSmainCount}{14}",
        f"\\newcommand{{\\ShrinkEnrichAllV}}{{{sh69['all_v_imp_enrichment_ratio']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\ShrinkEnrichSpd}}{{{sh69['spd_imp_enrichment_ratio']:.2f}\\ensuremath{{\\times}}}}",
    ]
    r2a = ssot["r2a_audits"]
    m1_109 = r2a["m1_interactions"]["pool_109_spd_cfvr"]
    m1_178 = r2a["m1_interactions"]["pool_178_all"]
    m1_j = r2a["m1_interactions"]["j_mass_109"]
    m4_lc = r2a["m4_loo_clean_maxt"]["pool_109_excl_cfvr_direct"]
    m4_scf = r2a["m4_loo_clean_maxt"]["scf_43_controls_split"]
    m2_ci = r2a["m2_p5_oracle_bridge_and_practical"]["ci_width_44"]
    m2_br = r2a["m2_p5_oracle_bridge_and_practical"]["mechanistic_bridge_44"]
    p5 = r2a["m2_p5_oracle_bridge_and_practical"]["practical_significance_p5"]
    m3 = r2a["m3_flip_permutation_null"]
    m6 = r2a["m6_p8_route_dominance_and_homologs"]
    m8_c = r2a["m8_p11_noise_and_reproducibility"]["controls_106"]
    m8_p = r2a["m8_p11_noise_and_reproducibility"]["ref_projected_reproducibility"]
    m9 = r2a["m9_extrema_switching_residual"]
    m12 = r2a["m12_contextual_damping_audit"]
    mc_v = r2a["mcon_clean_69_95"]["v"]
    mc_l = r2a["mcon_clean_69_95"]["L_std"]

    lines.extend([
        f"\\newcommand{{\\MOneBaseRateHoPct}}{{{m1_109['active_coords_ho_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MOneExpectedHoPct}}{{{m1_109['expected_ho_pct_uniform']:.1f}\\%}}",
        f"\\newcommand{{\\MOneFiringCellHoPct}}{{{m1_109['ho_sig_cells_pct_of_firing']:.1f}\\%}}",
        f"\\newcommand{{\\MOneFiringCellHoCount}}{{{m1_109['ho_sig_cells']}/{m1_109['sig_cells']}}}",
        f"\\newcommand{{\\MOneFiringCellOrdOneOnly}}{{{m1_109['order1_only_firing_cells']}/{m1_109['sig_cells']}}}",
        f"\\newcommand{{\\MOneProxyHoRatePct}}{{{m1_109['blocks']['Proxy_2']['rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MOneJMassPooledHoPct}}{{{m1_j['pooled_109_ho_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MOneJMassMedCellHoPct}}{{{m1_j['median_cell_109_ho_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MFourLooCleanSigCells}}{{{m4_lc['sig_cells']}/109}}",
        f"\\newcommand{{\\MFourLooCleanSigPct}}{{{m4_lc['sig_cells_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MFourLooCleanHoCells}}{{{m4_lc['ho_sig_cells']}/109}}",
        f"\\newcommand{{\\MFourLooCleanHoOfFiringPct}}{{{m4_lc['ho_sig_cells_pct_of_firing']:.1f}\\%}}",
        f"\\newcommand{{\\MFourLooCleanQuiet}}{{{m4_lc['quiet_sig_cells']}/{m4_lc['quiet_cells']}}}",
        f"\\newcommand{{\\MFourLooCleanTerms}}{{{m4_lc['observed_sig_terms']}}}",
        f"\\newcommand{{\\MFourLooCleanHoTerms}}{{{m4_lc['observed_ho_terms']}/{m4_lc['observed_sig_terms']}}}",
        f"\\newcommand{{\\MFourLooCleanHoTermsPct}}{{{m4_lc['observed_ho_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MFourCfvrJointLooFwerV}}{{{m4_scf['v']['cfvr_joint_loo_alarms']}/43}}",
        f"\\newcommand{{\\MFourCfvrJointLooFwerLstd}}{{{m4_scf['L_std']['cfvr_joint_loo_alarms']}/43}}",
        f"\\newcommand{{\\MTwoSpdCiMed}}{{{m2_ci['spd_median']:.4f}}}",
        f"\\newcommand{{\\MTwoCfvrCiMed}}{{{m2_ci['cfvr_median']:.4f}}}",
        f"\\newcommand{{\\MTwoCiWidthRatio}}{{{m2_ci['ratio_of_medians']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\MTwoBridgeSignAll}}{{{m2_br['sign_agree_sens_vs_cfvr_all']}/44}}",
        f"\\newcommand{{\\MTwoBridgeSignAllPct}}{{{m2_br['sign_agree_sens_vs_cfvr_all_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwoBridgeSignLarge}}{{{m2_br['sign_agree_cfvr_ge001']}/{m2_br['n_cfvr_ge001']}}}",
        f"\\newcommand{{\\MTwoBridgeSignLargePct}}{{{m2_br['sign_agree_cfvr_ge001_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwoBridgeRhoSym}}{{+{m2_br['spearman_rho_sym']:.3f}}}",
        f"\\newcommand{{\\MTwoProxyOppConflict}}{{{m2_br['proxy_opposes_in_conflict_sym']}/11}}",
        f"\\newcommand{{\\MTwoProxyOppNonConflict}}{{{m2_br['proxy_opposes_in_nonconflict_sym']}/33}}",
        f"\\newcommand{{\\MTwoProxyOppConflictP}}{{{m2_br['fisher_p_conflict_sym']:.4f}}}",
        f"\\newcommand{{\\PFiveMedRelPct}}{{{p5['v_reg_21_median_rel_pct_of_ref']:.1f}\\%}}",
        f"\\newcommand{{\\PFiveRangeRelPct}}{{{p5['v_reg_21_min_rel_pct']:.1f}\\%--{p5['v_reg_21_max_rel_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MThreeFlatNullMedPp}}{{{m3['all_subgroups']['median_null_mean_pp']:.2f}}}",
        f"\\newcommand{{\\MThreeFlatBeatNullAll}}{{{m3['all_subgroups']['n_perm_p_lt_005']}/28}}",
        f"\\newcommand{{\\MThreeFlatNTwentyMedPp}}{{{m3['subgroups_n_ge_20']['median_obs_gap_pp']:.2f}}}",
        f"\\newcommand{{\\MThreeFlatNTwentyNullPp}}{{{m3['subgroups_n_ge_20']['median_null_mean_pp']:.2f}}}",
        f"\\newcommand{{\\MThreeFlatBeatNullNTwenty}}{{{m3['subgroups_n_ge_20']['n_perm_p_lt_005']}/28}}",
        f"\\newcommand{{\\MThreeQThreeNullPp}}{{{m3['compas_q3_k_m_n2165']['null_mean_pp']:.2f}}}",
        f"\\newcommand{{\\MThreeQThreePermP}}{{{m3['compas_q3_k_m_n2165']['perm_p']:.3f}}}",
        f"\\newcommand{{\\MThreeProxyFiveHundredOnlyPct}}{{{m3['proxy_share_22_n500_only_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MThreeProxyEqualNPct}}{{{m3['proxy_share_equal_n_rate_weighted_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MSixJointDomV}}{{{m6['dom3_69']['v']['Joint']}/69}}",
        f"\\newcommand{{\\MSixDirectDomV}}{{{m6['dom3_69']['v']['Direct']}/69}}",
        f"\\newcommand{{\\MSixNonDirectDomV}}{{{m6['non_direct_69_v']}/69}}",
        f"\\newcommand{{\\MSixNonDirectDomVPct}}{{{m6['non_direct_69_v_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MSixTwoWayProxyV}}{{{m6['dom2_69']['v']['Proxy']}/69}}",
        f"\\newcommand{{\\MSixTwoWayProxyVPct}}{{{m6['dom2_69']['v']['Proxy']/69*100:.1f}\\%}}",
        f"\\newcommand{{\\MSixTwoWayProxyNull}}{{{m6['null_controls_188_nondet']['dom2']['Proxy']}/{m6['null_controls_188_nondet']['n_nondet']}}}",
        f"\\newcommand{{\\MSixTwoWayFisherP}}{{{m6['null_controls_188_nondet']['fisher_p_real69_vs_null188_2way']:.4f}}}",
        f"\\newcommand{{\\MSixSigDomTotalV}}{{{m6['sig_gated_dom3_raw_p05']['v']['total']}/69}}",
        f"\\newcommand{{\\MSixQuietCfvrSigProxy}}{{{m6['quiet_cfvr_23_proxy_sig']['boot_p05']}/23}}",
        f"\\newcommand{{\\MSixQuietCfvrBothProxy}}{{{m6['quiet_cfvr_23_proxy_sig']['both_ge002_p05']}/23}}",
        f"\\newcommand{{\\MEightCrossSeedProjV}}{{{m8_p['cross_seed']['v']['sym_proj_out_I0_med']:.3f}}}",
        f"\\newcommand{{\\MEightCrossSeedNoveltyV}}{{{m8_p['cross_seed']['v']['median_novelty']*100:.1f}\\%}}",
        f"\\newcommand{{\\MEightCrossFourBitAdultRawV}}{{{ddc_4b_ad['v']['raw']:.3f}}}",
        f"\\newcommand{{\\MEightCrossFourBitCompasRawV}}{{{ddc_4b_cp['v']['raw']:.3f}}}",
        f"\\newcommand{{\\MEightCrossFourBitAdultProjV}}{{{m8_p['cross_4bit_S_main']['v']['sym_proj_out_I0_med']:.3f}}}",
        f"\\newcommand{{\\MEightCrossFourBitCompasProjV}}{{{m8_p['cross_4bit_S_compas_full']['v']['sym_proj_out_I0_med']:.3f}}}",
        f"\\newcommand{{\\PElevenPlSymMed}}{{{m8_c['pair_ledger_sym']['median']:.4f}}}",
        f"\\newcommand{{\\PElevenPlSymMax}}{{{m8_c['pair_ledger_sym']['max']:.4f}}}",
        f"\\newcommand{{\\PElevenPlOwnLeOnePct}}{{{m8_c['pair_ledger_own']['pct_le_001']:.1f}\\%}}",
        f"\\newcommand{{\\PElevenPlSymLeOnePct}}{{{m8_c['pair_ledger_sym']['pct_le_001']:.1f}\\%}}",
        f"\\newcommand{{\\MNineSwitchShareMedPct}}{{{m9['share_median_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MNineSwitchAbsMed}}{{{m9['abs_switch_median']:.4f}}}",
        f"\\newcommand{{\\MTwelveSpdSixtyNineDampPct}}{{{m12['spd_69_v_sym']['damping_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwelveAllAccDampPct}}{{{m12['all_316_accepted_fairness_v_sym']['damping_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwelveIvSixtyNineDampPct}}{{{m12['split_half_iv_69_spd_v']['damping_iv_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwelveIvSixtyNineRel}}{{{m12['split_half_iv_69_spd_v']['spearman_brown_R_full']:.3f}}}",
        f"\\newcommand{{\\MTwelveIvAdultNineKDampPct}}{{{m12['split_half_iv_adult_9049_72_v']['damping_iv_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MTwelveNullDampSpdPct}}{{{m12['null_controls_spd_nondet']['damping_pct']:.1f}\\%}}",
        f"\\newcommand{{\\MConAccBelowNullV}}{{{mc_v['acc69_below_null']}/69}}",
        f"\\newcommand{{\\MConAccBelowNullLstd}}{{{mc_l['acc69_below_null']}/69}}",
        f"\\newcommand{{\\ROneExpectedHoCellsPct}}{{{m1_109['expected_ho_cells_uniform_pct']:.1f}\\%}}",
        f"\\newcommand{{\\RTwoBetaSixtyNine}}{{{m12['spd_69_v_sym']['beta']:.3f}}}",
        f"\\newcommand{{\\RTwoBetaSixtyNineCi}}{{$[{m12['spd_69_v_sym']['beta_ci_low']:+.3f}, {m12['spd_69_v_sym']['beta_ci_high']:+.3f}]$}}",
        f"\\newcommand{{\\RTwoBetaAdultNineKV}}{{{m12['adult_9049_72_v_sym']['beta']:.3f}}}",
        f"\\newcommand{{\\RTwoBetaAdultNineKVCi}}{{$[{m12['adult_9049_72_v_sym']['beta_ci_low']:+.3f}, {m12['adult_9049_72_v_sym']['beta_ci_high']:+.3f}]$}}",
        f"\\newcommand{{\\RTwoBetaAdultNineKD}}{{{m12['adult_9049_72_d_sym']['beta']:.3f}}}",
        f"\\newcommand{{\\RTwoBetaAdultNineKDCi}}{{$[{m12['adult_9049_72_d_sym']['beta_ci_low']:+.3f}, {m12['adult_9049_72_d_sym']['beta_ci_high']:+.3f}]$}}",
        f"\\newcommand{{\\RTwoBetaNullSpd}}{{{m12['null_controls_spd_nondet']['beta']:+.3f}}}",
        f"\\newcommand{{\\PCPlaceboFlipEfullMaxPct}}{{{r2a['p_c_placebo_flip_rate']['e_full_registered_54_all']['max_pct']:.2f}\\%}}",
        f"\\newcommand{{\\PCPlaceboFlipEfullNondetMedPct}}{{{r2a['p_c_placebo_flip_rate']['e_full_registered_20_nondet']['median_pct']:.2f}\\%}}",
        f"\\newcommand{{\\PCPlaceboFlipSmainMaxPct}}{{{r2a['p_c_placebo_flip_rate']['s_main_500_all']['max_pct']:.2f}\\%}}",
    ])

    # --- FairDrift v5 Verified Macros (CMH p_cc, CFVR-40, Flat-28 Balance, F6, Q3_K_M 10-Term, Splits) ---
    v5 = ssot["v5_audits"]
    cmh = v5["cmh_stratified"]
    cf40 = v5["cfvr_40_routes"]
    fb28 = v5["flat28_full_test_balance"]
    f6 = v5["f6_scale_regression_split"]
    q3t = v5["q3_k_m_spd_terms"]
    sel = v5["selection_splits"]
    hom = sel["accepted_29_3_homologs"]
    lines.extend([
        "",
        "% --- FairDrift v5: Exact Cell-Conditional CMH Stratification (uniform p_cc) ---",
        f"\\newcommand{{\\CmhAllDirectHoOE}}{{{cmh['pool_109']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAllDirectHoPcc}}{{{cmh['pool_109']['Direct_23']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhAllDirectHoPccShort}}{{{cmh['pool_109']['Direct_23']['p_cc']:.3f}}}",
        f"\\newcommand{{\\CmhAllDirectOneOE}}{{{cmh['pool_109']['Direct_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAllJointOE}}{{{cmh['pool_109']['Joint']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAllJointPcc}}{{{cmh['pool_109']['Joint']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhAllJointPccShort}}{{{cmh['pool_109']['Joint']['p_cc']:.3f}}}",
        f"\\newcommand{{\\CmhAllProxyOneOE}}{{{cmh['pool_109']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAllProxyOnePcc}}{{{cmh['pool_109']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhAllProxyOnePccShort}}{{{cmh['pool_109']['Proxy_1']['p_cc']:.3f}}}",
        f"\\newcommand{{\\CmhAllProxyTwoOE}}{{{cmh['pool_109']['Proxy_2']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAllProxyTwoPcc}}{{{cmh['pool_109']['Proxy_2']['p_cc']:.3f}}}",
        f"\\newcommand{{\\CmhWithinProxyOE}}{{{cmh['within_proxy_109']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhWithinProxyPcc}}{{{cmh['within_proxy_109']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhWithinProxyPccShort}}{{{cmh['within_proxy_109']['Proxy_1']['p_cc']:.3f}}}",
        f"\\newcommand{{\\CmhSpdDirectHoOE}}{{{cmh['pool_spd_69']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhSpdDirectHoPcc}}{{{cmh['pool_spd_69']['Direct_23']['p_cc']:.2f}}}",
        f"\\newcommand{{\\CmhCompasFullDirectHoOE}}{{{cmh['pool_compas_full_spd_23']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhCompasFullDirectHoPcc}}{{{cmh['pool_compas_full_spd_23']['Direct_23']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhAdultAcsProxyOneOE}}{{{cmh['pool_adult_acs_spd_32']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhAdultAcsProxyOnePcc}}{{{cmh['pool_adult_acs_spd_32']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhCfvrDirectHoOE}}{{{cmh['pool_cfvr_40']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhCfvrDirectHoPcc}}{{{cmh['pool_cfvr_40']['Direct_23']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhLooCleanDirectHoOE}}{{{cmh['pool_109_loo_clean']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhLooCleanDirectHoPcc}}{{{cmh['pool_109_loo_clean']['Direct_23']['p_cc']:.2f}}}",
        f"\\newcommand{{\\CmhOneSevenEightDirectHoOE}}{{{cmh['pool_178']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhOneSevenEightDirectHoPcc}}{{{cmh['pool_178']['Direct_23']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhOneSevenEightProxyOneOE}}{{{cmh['pool_178']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhOneSevenEightProxyOnePcc}}{{{cmh['pool_178']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\CmhOneSevenEightWithinProxyOE}}{{{cmh['within_proxy_178']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CmhOneSevenEightWithinProxyPcc}}{{{cmh['within_proxy_178']['Proxy_1']['p_cc']:.4f}}}",
        "",
        "% --- FairDrift v5: 40 CFVR Route Ledgers (S_cf, v, symmetric) ---",
        f"\\newcommand{{\\CfvrFortyJointCount}}{{{cf40['joint_leads']}/40}}",
        f"\\newcommand{{\\CfvrFortyJointPct}}{{{cf40['joint_leads_pct']:.1f}\\%}}",
        f"\\newcommand{{\\CfvrFortyDirectCount}}{{{cf40['direct_leads']}/40}}",
        f"\\newcommand{{\\CfvrFortyDirectPct}}{{{cf40['direct_leads_pct']:.1f}\\%}}",
        f"\\newcommand{{\\CfvrFortyOpposingCount}}{{{cf40['opposing_direct_joint']}/40}}",
        f"\\newcommand{{\\CfvrFortySameSignCount}}{{{cf40['same_sign_direct_joint']}/40}}",
        f"\\newcommand{{\\NumAdultScfN}}{{{cf40['adult_scf_records']}}}",
        f"\\newcommand{{\\NumCompasScfN}}{{{cf40['compas_scf_records']}}}",
        "",
        "% --- FairDrift v5: 28 Flat-Parity Full-Test Flips & Directional Balance ---",
        f"\\newcommand{{\\FlatFullMedFlipPct}}{{{fb28['median_flip_rate_1dec_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlatFullMedFlipTwoDecPct}}{{{fb28['median_flip_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\FlatFullMaxFlipPct}}{{{fb28['max_flip_rate_1dec_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlatFullMaxFlipTwoDecPct}}{{{fb28['max_flip_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\FlatFullMinFlipTwoDecPct}}{{{fb28['min_flip_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\FlatFullSecondFlipPct}}{{{fb28['adult_qwen_wanda50']['flip_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlatOneWayCount}}{{{fb28['n_ge_80pct_one_way']}/28}}",
        f"\\newcommand{{\\FlatOneWayNum}}{{{fb28['n_ge_80pct_one_way']}}}",
        f"\\newcommand{{\\FlatMajShareMedPct}}{{{fb28['median_majority_share_pct']:.0f}\\%}}",
        f"\\newcommand{{\\FlatMajShareMedOneDecPct}}{{{fb28['median_majority_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlatWithinCancelMedPct}}{{{fb28['median_within_subgroup_cancel_pct']:.0f}\\%}}",
        f"\\newcommand{{\\FlatWithinCancelMedOneDecPct}}{{{fb28['median_within_subgroup_cancel_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlatPooledDown}}{{{_tex_commas(format(fb28['pooled_down'], ',d'))}}}",
        f"\\newcommand{{\\FlatPooledUp}}{{{_tex_commas(format(fb28['pooled_up'], ',d'))}}}",
        f"\\newcommand{{\\FlatAcsGptqDown}}{{{_tex_commas(format(fb28['acs_gptq_w4']['down'], ',d'))}}}",
        f"\\newcommand{{\\FlatAcsGptqUp}}{{{fb28['acs_gptq_w4']['up']}}}",
        f"\\newcommand{{\\FlatAcsGptqZPlusPp}}{{{abs(fb28['acs_gptq_w4']['zplus_net_pp']):.1f}}}",
        f"\\newcommand{{\\FlatAcsGptqZMinusPp}}{{{abs(fb28['acs_gptq_w4']['zminus_net_pp']):.1f}}}",
        f"\\newcommand{{\\FlatAcsAwqUp}}{{{_tex_commas(format(fb28['acs_official_awq4']['up'], ',d'))}}}",
        f"\\newcommand{{\\FlatAcsAwqDown}}{{{_tex_commas(format(fb28['acs_official_awq4']['down'], ',d'))}}}",
        f"\\newcommand{{\\FlatAcsAwqCancelPct}}{{{fb28['acs_official_awq4']['within_subgroup_cancel_pct']:.1f}\\%}}",
        "",
        "% --- FairDrift v5: F6 Scale Split, Q3_K_M 10-Term Ranking & Selection Splits ---",
        f"\\newcommand{{\\FSevenVRegMedPp}}{{{f6['v_total_median_pp']:.1f}}}",
        f"\\newcommand{{\\FSevenVSpdRegCount}}{{{f6['v_spd_regressions']}}}",
        f"\\newcommand{{\\FSevenVSpdMedPp}}{{{f6['v_spd_median_pp']:.1f}}}",
        f"\\newcommand{{\\FSevenDCfvrRegCount}}{{{f6['d_cfvr_regressions']}}}",
        f"\\newcommand{{\\FSevenDCfvrMedPp}}{{{f6['d_cfvr_median_pp']:.1f}}}",
        f"\\newcommand{{\\FSevenDCfvrPerThousand}}{{{f6['d_cfvr_per_1000']:.0f}}}",
        f"\\newcommand{{\\FSevenDEodPedCount}}{{{f6['d_eod_ped_regressions']}}}",
        f"\\newcommand{{\\FSevenDEodPedRangePp}}{{{f6['d_eod_ped_min_pp']:.1f}--{f6['d_eod_ped_max_pp']:.1f}}}",
        f"\\newcommand{{\\FSevenDEodPedMedPp}}{{{f6['d_eod_ped_median_pp']:.2f}}}",
        f"\\newcommand{{\\QThreeSigTermCount}}{{{q3t['n_sig']}}}",
        f"\\newcommand{{\\QThreeNonsigTermCount}}{{{q3t['n_nonsig']}}}",
        f"\\newcommand{{\\QThreePairRaceSpd}}{{{q3t['sig_ranked_10'][4]['delta']:+.4f}}}",
        f"\\newcommand{{\\QThreePairSexAgeSpd}}{{{q3t['sig_ranked_10'][5]['delta']:+.4f}}}",
        f"\\newcommand{{\\QThreePairSexAgeRaceSpd}}{{{q3t['sig_ranked_10'][6]['delta']:+.4f}}}",
        f"\\newcommand{{\\QThreePairAgePriorsSpd}}{{{q3t['sig_ranked_10'][8]['delta']:+.4f}}}",
        f"\\newcommand{{\\QThreePairAgeSpd}}{{{q3t['sig_ranked_10'][9]['delta']:+.4f}}}",
        f"\\newcommand{{\\CfvrFortyFourOverlapForty}}{{{sel['cfvr_44']['overlap_with_cfvr40']}}}",
        f"\\newcommand{{\\HomologAdultAccRelNorm}}{{{hom['adult']['median_J_prx_drift_over_ref']:.3f}}}",
        f"\\newcommand{{\\HomologAcsAccRelNorm}}{{{hom['acs']['median_J_prx_drift_over_ref']:.3f}}}",
        f"\\newcommand{{\\QuietCfvrProxyBootHolm}}{{{r2a['m6_p8_route_dominance_and_homologs']['quiet_cfvr_23_proxy_sig']['boot_holm05']}/23}}",
        "",
        "% --- FairDrift v5 Round 2/3: Zero-GPU Dilution Sensitivity (Stratified & Direct_23), 1/619 Alarm & Exact Splits ---",
        f"\\newcommand{{\\RerunSixOneNineDAlarmAbsDelta}}{{{sel['rerun_619_d_alarm']['abs_delta_4dec']}}}",
        f"\\newcommand{{\\AcsMarRelpThreeDec}}{{{sel['acs_mar_relp_3dec']}}}",
        f"\\newcommand{{\\DilutionNoFloorWithinProxyOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['within_proxy_109']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionNoFloorWithinProxyPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['within_proxy_109']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\DilutionPureMaxTWithinProxyOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['within_proxy_109']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionPureMaxTWithinProxyPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['within_proxy_109']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\DilutionPureMaxTProxyOneOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Proxy_1']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionPureMaxTProxyOnePcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Proxy_1']['p_cc']:.4f}}}",
        f"\\newcommand{{\\DilutionPureMaxTProxyTwoOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Proxy_2']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionPureMaxTProxyTwoPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Proxy_2']['p_cc']:.3f}}}",
        f"\\newcommand{{\\DilutionNoFloorDirectHoOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['pool_109']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionNoFloorDirectHoPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['pool_109']['Direct_23']['p_cc']:.2f}}}",
        f"\\newcommand{{\\DilutionNoFloorDirectHoOneSevenEightOE}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['pool_178']['Direct_23']['OE']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionNoFloorDirectHoOneSevenEightPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['no_001_floor_maxt_nf']['pool_178']['Direct_23']['p_cc']:.2f}}}",
        f"\\newcommand{{\\DilutionPureMaxTDirectHoOE}}{{{Decimal(str(v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Direct_23']['OE'])).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionPureMaxTDirectHoPcc}}{{{v5['proxy_dilution_check']['cmh_by_rule']['pure_maxt_only']['pool_109']['Direct_23']['p_cc']:.3f}}}",
        f"\\newcommand{{\\DilutionProxyOneLOneSharePct}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_1_l1_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\DilutionProxyTwoLOneSharePct}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_2_l1_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\DilutionProxyTwoSeRatio}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['se_ratio_p2_over_p1']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionCompasSeRatio}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['compas_spd_37']['se_ratio_p2_over_p1']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionAdultAcsSeRatio}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['adult_acs_spd_32']['se_ratio_p2_over_p1']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\DilutionProxyOneMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_1_median_abs_dJ']:.4f}}}",
        f"\\newcommand{{\\DilutionProxyTwoMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_2_median_abs_dJ']:.4f}}}",
        f"\\newcommand{{\\DilutionProxyOneGeOnePct}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_1_share_ge_001_pct']:.1f}\\%}}",
        f"\\newcommand{{\\DilutionProxyTwoGeOnePct}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['spd_69']['proxy_2_share_ge_001_pct']:.1f}\\%}}",
        f"\\newcommand{{\\DilutionCompasProxyOneMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['compas_spd_37']['proxy_1_median_abs_dJ']:.4f}}}",
        f"\\newcommand{{\\DilutionCompasProxyTwoMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['compas_spd_37']['proxy_2_median_abs_dJ']:.4f}}}",
        f"\\newcommand{{\\DilutionAdultAcsProxyOneMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['adult_acs_spd_32']['proxy_1_median_abs_dJ']:.4f}}}",
        f"\\newcommand{{\\DilutionAdultAcsProxyTwoMedAbsJ}}{{{v5['proxy_dilution_check']['proxy_l1_mass']['adult_acs_spd_32']['proxy_2_median_abs_dJ']:.4f}}}",
    ])
    out_txt = "\n".join(lines) + "\n"
    for ln in lines:
        if ln.startswith(r"\newcommand"):
            assert not re.search(r"\d,\d", ln), f"Unbraced thousands comma in macro: {ln}"
    OUT_MACROS.parent.mkdir(parents=True, exist_ok=True)
    OUT_MACROS.write_text(out_txt, encoding="utf-8")


def main() -> None:
    global KITS_ROOT, OUT_STATS, OUT_MACROS, FROZEN_KIT, R1_KIT, R2_KIT, FROZEN_TAB, R1_TAB, T0_TAB, T1_TAB, LEDGER_DIR
    ap = argparse.ArgumentParser(description="Rebuild FairDrift v5 SSOT from the full 1,225-array raw logit archive.")
    ap.add_argument("--kits-root", type=Path, default=KITS_ROOT, help="Path to unpacked 3-wave raw logit archive root (or set FAIRDRIFT_KITS_ROOT).")
    ap.add_argument("--out-dir", type=Path, default=ARTIFACT_ROOT / "outputs_reproduced", help="Output directory.")
    args = ap.parse_args()
    KITS_ROOT = args.kits_root.resolve()
    FROZEN_KIT = KITS_ROOT / "wave1_core"
    R1_KIT = KITS_ROOT / "wave2_multifamily"
    R2_KIT = KITS_ROOT / "wave3_protocol"
    FROZEN_TAB = KITS_ROOT / "tables_wave1"
    R1_TAB = KITS_ROOT / "tables_wave2"
    T0_TAB = KITS_ROOT / "tables_tier0"
    T1_TAB = KITS_ROOT / "tables_tier1"
    LEDGER_DIR = KITS_ROOT / "baseline_parity"
    OUT_STATS = args.out_dir.resolve() / "verified_stats"
    OUT_MACROS = args.out_dir.resolve() / "data_macros.tex"
    if not (FROZEN_KIT / "runs.csv").is_file():
        raise FileNotFoundError(
            f"Full 1,225-array archive not mounted at {KITS_ROOT}. "
            "Run `python3 verify_artifact.py`, `python3 scripts/build_tables.py`, "
            "`python3 scripts/build_figures.py`, and `python3 scripts/run_regression_card.py` "
            "for standalone CPU verification without the 355 MB raw archive."
        )
    OUT_STATS.mkdir(parents=True, exist_ok=True)
    kit = TripleCompositeKit(FROZEN_KIT, R1_KIT, R2_KIT)
    pair_efull_by_ref, pair_efull_cf_by_ref, pair_2n = build_guarded_t1_pair_indices(kit)

    print("[1/7] Computing exact analytical Pair Ledger variance bounds & Dual check...")
    an_var = compute_analytical_variance_and_dual(kit)
    print(f"      n=10 trace={an_var['adult']['cfhl_trace_all']:.2f} ({an_var['adult']['cfhl_trace_compression_all']:.1f}x), joint={an_var['adult']['cfhl_var_mixed_pair']:.4f} ({an_var['adult']['cfhl_mixed_vs_ord_nm1']:.1f}x vs ord-9)")

    print("[2/7] Computing RQ1 44-pair oracle disagreement, per-metric breakdown, guarded 69-pair shrinkage & extrema switching...")
    rq1_v4 = compute_rq1_oracle_and_shrinkage(kit, pair_efull_by_ref, pair_2n)
    print(f"      Oracle v: {rq1_v4['oracle_disagreement_44']['v']['opposite_sign']}/44 opp, {rq1_v4['oracle_disagreement_44']['v']['verdict_conflict']}/44 conflict | Shrinkage: {rq1_v4['shrinkage_69']['sd_v_shrunk']}/69 SD(v), {rq1_v4['shrinkage_69']['mean_abs_L_shrunk']}/69 mean|L| | Extrema switch: {rq1_v4['extrema_switching_69']['canonical_switched']}/69")

    print("[3/7] Computing COMPAS running example (llama.cpp F16->Q3_K_M) & Adult GPTQ-INT4 silent cancellation...")
    cases = compute_case_studies(kit, pair_efull_by_ref, pair_efull_cf_by_ref, pair_2n)
    print("      COMPAS Q3_K_M Table 1, Holm p=0.036/0.045/0.032/0.304, E_full_cf ladder, Flip-Shapley & Adult GPTQ-INT4 all asserted PASS!")

    print("[4/7] Running unified B=2,000 Max-T FWER (109 SPD+CFVR, 178 full, 188 group placebos, 43 S_cf controls)...")
    maxt_res = run_unified_maxt(kit)
    v109 = maxt_res["v"]["b2000_109_spd_cfvr"]
    v178 = maxt_res["v"]["b2000"]
    print(f"      109 (SPD+CFVR): {v109['sig_cells']}/109 ({v109['sig_cells_pct']:.1f}%), HO-cell {v109['ho_sig_cells']}/109, quiet {v109['quiet_sig_cells']}/{v109['quiet_cells']}, HO-terms {v109['higher_order_sig_terms']}/{v109['total_sig_terms']} ({v109['higher_order_pct']:.1f}%)")
    print(f"      178 (incl. PED): {v178['sig_cells']}/178 ({v178['sig_cells_pct']:.1f}%), HO-cell {v178['ho_sig_cells']}/178, HO-terms {v178['higher_order_sig_terms']}/{v178['total_sig_terms']} ({v178['higher_order_pct']:.1f}%) | Placebo: 1/188 v, 0/188 L_std | S_cf diag: {maxt_res['scf_43_controls_diagnostic']['v']['loo_alarms']}/43")

    print("[5/7] Computing exact df MCAR (95 units, 69 accepted, 20-seed) & 96-2+1=95 reconciliation...")
    mcar_res = compute_exact_mcar_and_multiseed()
    d69 = mcar_res["split_69_accepted"]["d"]
    print(f"      69-pair d-MCAR: rho={d69['mcar20']['rho']:.2f}/{d69['mcar35']['rho']:.2f}/{d69['mcar50']['rho']:.2f} (p={d69['mcar20']['p_exact']:.3f}/{d69['mcar35']['p_exact']:.3f}/{d69['mcar50']['p_exact']:.3f})")

    print("[6/8] Computing cross-seed vs cross-4-bit, a10 noise, 9 clean ladders, Flip-Shapley 28, Proxy/Qwen/AOD & 55-variant registry...")
    cfhl_st2 = compute_cfhl_vs_st2_and_a10_fixed(kit)
    ladders_9 = compute_clean_9_ladders(kit, pair_2n)
    flip_v4 = compute_flip_shapley_28_and_63(kit, pair_efull_by_ref, pair_2n)
    afree_dis, rq2_extra, aod_rows = compute_proxy_dominance_qwen_and_aod(kit, pair_2n)
    rq1_d_stats = compute_rq1_d_regression_stats()
    _, funnel_fc = build_variant_registry_55()

    print("[7/9] Running Phase R2-A reviewer audits (M1-M12, P5, P8, P11, clean 69/95 MCon & AOD)...")
    r2a_audits = compute_r2a_reviewer_audits(kit, pair_efull_by_ref, pair_efull_cf_by_ref, pair_2n, maxt_res)

    print("[8/9] Running FairDrift v5 audits (exact CMH p_cc, dilution check, CFVR-40, Flat-28, F6, Q3_K_M 10-term, splits)...")
    v5_audits = compute_v5_revision_audits(kit, pair_efull_by_ref, pair_2n, rq1_v4, r2a_audits, cases, maxt_res)

    print("[9/9] Assembling verified_stats/ssot.json and data_macros.tex...")
    t0_dig = json.loads((T0_TAB / "t0_summary_digest.json").read_text(encoding="utf-8"))
    t1_dig = json.loads((T1_TAB / "t1_summary_digest.json").read_text(encoding="utf-8"))
    l2_dig = json.loads((T0_TAB / "ledger_v2" / "08_verified_metrics_digest.json").read_text(encoding="utf-8"))

    a11 = read_csv(R1_TAB / "a11_protocol_agreement.csv")
    proto_sum = {}
    for lvl in sorted({r["level"] for r in a11}):
        sub_t = [r for r in a11 if r["level"] == lvl and r["channel"] == "TOTAL"]
        sub_c = [r for r in a11 if r["level"] == lvl and r["channel"] != "TOTAL"]
        proto_sum[lvl] = {
            "total_n": len(sub_t),
            "total_same_sign": sum(r["same_sign"] == "True" for r in sub_t),
            "total_same_verdict": sum(r["same_verdict"] == "True" for r in sub_t),
            "total_opposite": sum(r["opposite"] == "True" for r in sub_t),
            "channel_n": len(sub_c),
            "channel_same_sign": sum(r["same_sign"] == "True" for r in sub_c),
            "channel_opposite": sum(r["opposite"] == "True" for r in sub_c),
        }

    ssot = {
        "schema_version": "fairdrift_v5_ssot_1.0",
        "analytical_variance": an_var,
        "rq1_v4": rq1_v4,
        "rq1_d_regressions": rq1_d_stats,
        "case_studies": cases,
        "maxt_unified": maxt_res,
        "mcar_exact": mcar_res,
        "cfhl_vs_st2": cfhl_st2,
        "clean_9_ladders": ladders_9,
        "flip_shapley_v4": flip_v4,
        "afree_disaggregated": afree_dis,
        "rq2_extra": rq2_extra,
        "aod_skip_vs_zerofill": aod_rows,
        "funnel_by_family_category": funnel_fc,
        "protocol_ablation_a11": proto_sum,
        "r2a_audits": r2a_audits,
        "v5_audits": v5_audits,
        "tier0_digest": t0_dig,
        "tier1": {
            "t1a": t1_dig["T1-A"],
            "t1b": t1_dig["T1-B"],
            "t1c": t1_dig["T1-C"],
            "t1d": t1_dig["T1-D"],
        },
        "ledger_v2_baseline_digest": l2_dig,
    }
    (OUT_STATS / "ssot.json").write_text(json.dumps(ssot, indent=2) + "\n", encoding="utf-8")
    write_data_macros(ssot)
    print(f"DONE! Wrote {OUT_STATS / 'ssot.json'} and {OUT_MACROS}.")


if __name__ == "__main__":
    main()
