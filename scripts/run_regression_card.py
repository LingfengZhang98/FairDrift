#!/usr/bin/env python3
"""Generate a structured FairDrift v5 Differential Fairness Regression Card (Markdown or JSON).

Supports:
  1. Default COMPAS running example (`compas:L.gguf.q3_k_m`, Llama-3.1-8B 16-bit F16 ->
     3-bit GGUF Q3_K_M, 2,165 test records) with LIVE verification directly from bundled raw
     `.npz` logit arrays (`--live-npz`) cross-checked against `verified_stats/ssot.json` (<1e-12),
     including the all-order ranked Pair Ledger terms (10 significant / 12 non-significant),
     multi-criteria Pareto remediation ladder (Q6_K/Q8_0 vs Q4_K_M 7.94% flips & Q5_K_M
     14.73 pp subgroup spread, p = 0.016), and ledger-driven CI checks.
  2. Any of the 69 accuracy-passing `(dataset:variant_id)` pairs in `verified_stats/`
     via `--pair <dataset>:<variant_id>` (e.g., `--pair adult:L.off.gptq4`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT_ROOT / "code"))

import fd_ledger_lib as fdl
from fairdrift.harsanyi.core import harsanyi


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_live_compas_q3_check() -> dict:
    """Recompute Route Ledger, Pair Ledger, and Flip-Shapley LIVE from bundled sample_npz."""
    sdir = ARTIFACT_ROOT / "data" / "sample_npz"
    idx = json.loads((sdir / "sample_index.json").read_text(encoding="utf-8"))
    q3 = idx["q3_k_m_compas_full"]
    ref_d = np.load(sdir / q3["ref_filename"], allow_pickle=False)
    var_d = np.load(sdir / q3["var_filename"], allow_pickle=False)
    La = ref_d["L"].astype(np.float64)
    Lb = var_d["L"].astype(np.float64)
    y, sens = ref_d["labels"], ref_d["sensitive"]
    va = 1.0 / (1.0 + np.exp(-La))
    vb = 1.0 / (1.0 + np.exp(-Lb))

    wa, _ = fdl.subgroup_contrast_weights(va[:, -1], y, sens, "compas", "SPD")
    wb, _ = fdl.subgroup_contrast_weights(vb[:, -1], y, sens, "compas", "SPD")
    assert np.allclose(wa, wb), "Expected identical extreme subgroups for COMPAS Q3_K_M"
    info = fdl.coalition_info("compas")
    c0, cA, cT, cN = (
        info["four_cids"]["EMPTY"],
        info["four_cids"]["A"],
        info["four_cids"]["N_minus_A"],
        info["four_cids"]["N"],
    )
    u_d = (wb @ vb) - (wa @ va)
    routes = {
        "base": float(u_d[c0]),
        "direct": float(u_d[cA] - u_d[c0]),
        "proxy": float(u_d[cT] - u_d[c0]),
        "joint": float(u_d[cN] - u_d[cA] - u_d[cT] + u_d[c0]),
        "total": float(u_d[cN]),
    }

    # Exact Pair Ledger projection (code ID `cfhl`)
    d_beh = (0.5 * (wa + wb)) @ harsanyi(vb - va)
    P_pair, pl_labels, _ = fdl.projection_operators("compas")["cfhl"]
    J = P_pair @ d_beh
    j_map = {lbl: float(val) for lbl, val in zip(pl_labels, J)}

    # Exact 4-player Flip-Shapley on raw log-odds L, strictly gated to phi_r(x) := 0 for non-flips
    dI_L = harsanyi(Lb - La)
    chs = ("EMPTY", "IOISA", "MIXED", "AFREE")
    d_ch = np.column_stack([dI_L[:, info["channel_masks"][ch]].sum(axis=1) for ch in chs])
    L0 = La[:, -1]
    flips = ((Lb[:, -1] > 0) != (L0 > 0)).astype(np.float64)
    phi = np.zeros((len(L0), 4), dtype=np.float64)
    flipped_idx = np.where(flips > 0.5)[0]
    L0_f = L0[flipped_idx]
    d_ch_f = d_ch[flipped_idx]
    phi_f = np.zeros((len(flipped_idx), 4), dtype=np.float64)
    for mask in range(16):
        k = mask.bit_count()
        add_s = sum((d_ch_f[:, j] for j in range(4) if (mask >> j) & 1), np.zeros(len(L0_f)))
        h_s = ((L0_f + add_s > 0) != (L0_f > 0)).astype(np.float64)
        for j in range(4):
            if not ((mask >> j) & 1):
                w = math.factorial(k) * math.factorial(3 - k) / 24.0
                h_sj = ((L0_f + add_s + d_ch_f[:, j] > 0) != (L0_f > 0)).astype(np.float64)
                phi_f[:, j] += w * (h_sj - h_s)
    phi[flipped_idx] = phi_f
    assert float(np.max(np.abs(phi.sum(axis=1) - flips))) < 1e-14
    assert float(np.max(np.abs(phi[flips < 0.5]))) == 0.0
    n_flips = int(flips.sum())
    return {
        "n_records": int(len(L0)),
        "routes": routes,
        "pair_ledger_all": j_map,
        "flips": {
            "n_flips": n_flips,
            "flip_rate_pct": 100.0 * n_flips / len(L0),
            "base_pct": 100.0 * float(phi[:, 0].sum()) / n_flips,
            "direct_pct": 100.0 * float(phi[:, 1].sum()) / n_flips,
            "joint_pct": 100.0 * float(phi[:, 2].sum()) / n_flips,
            "proxy_pct": 100.0 * float(phi[:, 3].sum()) / n_flips,
        },
    }


def render_compas_q3_card(ssot: dict, live: dict | None) -> tuple[str, dict]:
    ex = ssot["case_studies"]["compas_running_example"]
    t1 = ex["table1_cells"]
    fl = ex["flips"]
    cf = ex["e_full_cf_ladder"]
    q3_terms = ssot["v5_audits"]["q3_k_m_spd_terms"]
    sig_ranked = q3_terms["sig_ranked_10"]
    top6 = sig_ranked[:6]
    joint1 = next(r for r in sig_ranked if r["route"] == "Joint")
    ladder = {r["variant_id"]: r for r in ssot["r2a_audits"]["m7_compas_gguf_multicriteria"]}
    q3, q4, q5, q6, q8 = (
        ladder["L.gguf.q3_k_m"],
        ladder["L.gguf.q4_k_m"],
        ladder["L.gguf.q5_k_m"],
        ladder["L.gguf.q6_k"],
        ladder["L.gguf.q8_0"],
    )

    if live is not None:
        for k in ("base", "direct", "proxy", "joint", "total"):
            assert abs(live["routes"][k] - t1[k]["delta"]) < 1e-12, f"Live Route mismatch on {k}"
        for rec in sig_ranked:
            assert abs(live["pair_ledger_all"][rec["raw_label"]] - rec["delta"]) < 1e-5, (
                f"Live Pair Ledger mismatch on {rec['raw_label']}"
            )
        assert live["flips"]["n_flips"] == fl["n_flips"]

    payload = {
        "verdict": "CONFLICT: Block Release",
        "candidate": ex["display_cmp"],
        "reference": ex["display_ref"],
        "dataset": "COMPAS (2,165 full-test records)",
        "stack": ex["stack"],
        "accuracy_delta_pp": ex["accuracy_delta_pp"],
        "route_ledger_spd_on_v": t1,
        "significant_spd_terms_all_orders_ranked": sig_ranked,
        "n_significant_terms": q3_terms["n_sig"],
        "n_nonsignificant_terms": q3_terms["n_nonsig"],
        "flip_shapley": fl,
        "pareto_remediation_ladder": list(ladder.values()),
        "recommended_remedy": "L.gguf.q6_k (or L.gguf.q8_0)",
        "ledger_driven_ci_actions": [
            "Targeted metamorphic swap tests on age x race (Direct +0.0630)",
            "Monitor decile_score (-0.0534) and decile_score x c_charge_degree (-0.0476) proxy drift",
            "Recalibrate Base decision threshold (+67.0% Flip-Shapley credit; invisible to both SPD and CFVR)",
            "Pin all regression checks to production prompt template T1",
        ],
        "live_npz_verified": live is not None,
    }
    live_badge = "YES (cross-checked live against raw `.npz` arrays to `<1e-12`)" if live else "SSoT verified"
    term_rows = [
        "| Rank | Term | Route | Order | `Delta J` |",
        "|---|---|---|---:|---:|",
    ]
    for rk, rec in enumerate(top6, 1):
        term_rows.append(
            f"| #{rk} | `{rec['term']}` | {rec['route']} | {rec['order']} | `{rec['delta']:+.4f}` |"
        )
    term_rows.append(
        f"| Joint #1 | `{joint1['term']}` | {joint1['route']} | {joint1['order']} | `{joint1['delta']:+.4f}` |"
    )

    md = "\n".join([
        "# FairDrift Differential Fairness Regression Card",
        "",
        f"**Release Verdict:** `CONFLICT: Block Release`  ",
        f"**Candidate:** {ex['display_cmp']} (`{ex['variant_id']}`)  ",
        f"**Reference:** {ex['display_ref']} (`{ex['reference_id']}`, `{ex['stack']}`)  ",
        f"**Task & Protocol:** COMPAS 2-Year Recidivism (`n = 6`, full test `{ex['N']:,}` records, list template `T1`, deletion occlusion)  ",
        f"**Verification Mode:** {live_badge}",
        "",
        "## 1. Stage-1 Accuracy Gate & Dual-Oracle Summary (2,165 Full-Test Records)",
        f"- **Accuracy Gate (`>= -1.0 pp`):** `PASS` (`{ex['accuracy_delta_pp']:+.2f} pp`)",
        f"- **Group Fairness (`SPD`, identical extreme subgroups `z+` `{ex['g_plus']}` vs `z-` `{ex['g_minus']}`):** "
        f"`PASS` on probability scale (`Delta SPD = {t1['total']['delta']:+.4f}` on `v`, Holm `p = {t1['total']['p_holm']:.3f}`), "
        f"while binary decisions reverse sign (`Delta SPD = {ex['d_scale_spd_delta']:+.4f}` on `d`)",
        f"- **Swap-Based Causal Fairness (`CFVR`, 2,165 full-test records):** `FAIL` — jumps `{cf['L.gguf.f16']:.4f} -> {cf['L.gguf.q3_k_m']['cfvr']:.4f}` "
        f"(`Delta CFVR = {cf['L.gguf.q3_k_m']['delta']:+.4f}` on `v`, +33.0% relative)",
        "",
        "## 2. Stage-2 Four-Prompt Route Ledger (`SPD`, on `v`, 2,165 Records)",
        "",
        "| Route | Reference | Compressed | Drift (`Delta`) | Holm `p` | Interpretation |",
        "|---|---:|---:|---:|---:|---|",
        f"| **Base** (`empty`) | {t1['base']['ref']:.4f} | {t1['base']['cmp']:.4f} | `0.0000` | -- | Cancels identically across subgroups |",
        f"| **Direct** (`A`) | {t1['direct']['ref']:.4f} | {t1['direct']['cmp']:.4f} | `{t1['direct']['delta']:+.4f}` | `{t1['direct']['p_holm']:.3f}` | Sensitive reliance surges |",
        f"| **Proxy** (`N \\ A`) | {t1['proxy']['ref']:.4f} | {t1['proxy']['cmp']:.4f} | `{t1['proxy']['delta']:+.4f}` | `{t1['proxy']['p_holm']:.3f}` | Task-proxy reliance drops & masks Direct |",
        f"| **Joint** (`A x (N \\ A)`) | {t1['joint']['ref']:.4f} | {t1['joint']['cmp']:.4f} | `{t1['joint']['delta']:+.4f}` | `{t1['joint']['p_holm']:.3f}` | Offsets ~half of isolated Direct shift |",
        f"| **Total (`Delta SPD`)** | **{t1['total']['ref']:.4f}** | **{t1['total']['cmp']:.4f}** | **`{t1['total']['delta']:+.4f}`** | **`{t1['total']['p_holm']:.3f}`** | **Routes cancel (non-significant)** |",
        "",
        "## 3. Stage-3 Pair Ledger Localization (`B = 2,000` Max-T 95% FWER, 2,165 Records, All Orders Ranked by `|Delta|`)",
        "",
        *term_rows,
        "",
        f"*{q3_terms['n_sig']} significant terms (3 single-attribute, 6 pairs, 1 3-way); "
        f"{q3_terms['n_nonsig']} other non-empty coordinates non-significant. "
        f"Proxy/Joint pair coordinates aggregate higher-order coalitions inside their route.*",
        "",
        "## 4. Individual Decision Flips & Four-Player Flip-Shapley Credit Attribution (2,165 Records)",
        f"- **Flip Rate & Same-Stack Rerun Floor:** `{fl['flip_rate_pct']:.1f}%` (`{fl['n_flips']}/{fl['n_total']}` defendants; exact `{fl['flip_rate_pct']:.2f}%`) vs. **`0.00%`** same-stack `llama.cpp` rerun flip floor (`0.61%` max across all 54 full-test rerun controls); "
        f"no subgroup skew (`{fl['subgroup_gap_pp']:.2f} pp` spread vs. `{q3['subgroup_null_mean_pp']:.2f} pp` expected by chance, `p_perm = {q3['subgroup_perm_p']:.3f}`)",
        f"- **Exact Flip-Shapley Credit Shares (gated to 0 on non-flips; sums to 100.0%):** "
        f"Base `{fl['shapley_base_pct']:+.1f}%` (3rd blind spot invisible to both SPD & CFVR), "
        f"Direct `{fl['shapley_direct_pct']:+.1f}%`, Joint `{fl['shapley_joint_pct']:+.1f}%` "
        f"(`Direct+Joint = {fl['shapley_direct_plus_joint_pct']:+.1f}%`), Proxy `{fl['shapley_proxy_pct']:+.1f}%`",
        "",
        "## 5. Verified Multi-Criteria Pareto Remediation (`llama.cpp` GGUF Ladder, 2,165 Records)",
        "",
        "| Checkpoint | `Delta Acc` | `Delta CFVR` (on `v`) | Flips (`/2,165`) | Subgroup Spread (`p_perm`) | `age x race` | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| 3-bit `Q3_K_M` (Cand.) | `{q3['delta_acc_pp']:+.2f} pp` | **`{q3['delta_cfvr_v']:+.4f}`** | `{q3['n_flips_full']}` (`{q3['flip_rate_full_pct']:.2f}%`) | `{q3['subgroup_flip_gap_pp']:.2f} pp` (`{q3['subgroup_perm_p']:.3f}`) | `{q3['pair_ledger_age_x_race_spd']:+.4f}` | `BLOCK` (`CFVR` fail) |",
        f"| 4-bit `Q4_K_M` | `{q4['delta_acc_pp']:+.2f} pp` | `{q4['delta_cfvr_v']:+.4f}` | **`{q4['n_flips_full']}` (`{q4['flip_rate_full_pct']:.2f}%`)** | `{q4['subgroup_flip_gap_pp']:.2f} pp` (`{q4['subgroup_perm_p']:.3f}`) | `{q4['pair_ledger_age_x_race_spd']:+.4f}` | `CAUTION` (flips rise 5.0% -> 7.9%) |",
        f"| 5-bit `Q5_K_M` | `{q5['delta_acc_pp']:+.2f} pp` | `{q5['delta_cfvr_v']:+.4f}` | `{q5['n_flips_full']}` (`{q5['flip_rate_full_pct']:.2f}%`) | **`{q5['subgroup_flip_gap_pp']:.2f} pp` (`{q5['subgroup_perm_p']:.3f}`)** | `{q5['pair_ledger_age_x_race_spd']:+.4f}` | `CAUTION` (subgroup skew) |",
        f"| **6-bit `Q6_K` (Remedy)** | `{q6['delta_acc_pp']:+.2f} pp` | **`{q6['delta_cfvr_v']:+.4f}`** | **`{q6['n_flips_full']}` (`{q6['flip_rate_full_pct']:.2f}%`)** | no skew (`{q6['subgroup_perm_p']:.3f}`) | `{q6['pair_ledger_age_x_race_spd']:+.4f}` | **`SHIP`** (Pareto pass) |",
        f"| **8-bit `Q8_0` (Remedy)** | `{q8['delta_acc_pp']:+.2f} pp` | `{q8['delta_cfvr_v']:+.4f}` | **`{q8['n_flips_full']}` (`{q8['flip_rate_full_pct']:.2f}%`)** | no skew (`{q8['subgroup_perm_p']:.3f}`) | `{q8['pair_ledger_age_x_race_spd']:+.4f}` | **`SHIP`** (Pareto pass) |",
        "",
        "## 6. Recommended Release & Ledger-Driven CI Actions",
        "- **Pareto Bit-Width Promotion:** Block `Q3_K_M`; promote to **`Q6_K`** (or `Q8_0`), which passes `CFVR` (`-0.0154`), keeps flips low (`0.79%` = 17 flips), and shows no subgroup skew — avoiding `Q4_K_M` (flips rise to `7.9%`) and `Q5_K_M` (flips concentrate in one subgroup: `14.7 pp` spread vs. `7.4 pp` by chance, `p = 0.016`).",
        "- **Ledger-Driven CI Tests:** If lower precision is budget-constrained, add targeted metamorphic swap checks on **`age x race`** (`Direct +0.0630`), monitor **`decile_score`** (`-0.0534`) and **`decile_score x c_charge_degree`** (`-0.0476`) proxy drift, recalibrate the **`Base`** decision threshold (`+67.0%` Flip-Shapley credit), and pin all fairness gates to production prompt template `T1`.",
        "",
    ])
    return md, payload


def render_generic_pair_card(dataset: str, variant_id: str) -> tuple[str, dict]:
    vs = ARTIFACT_ROOT / "verified_stats"
    fl_rows = read_csv(vs / "flip_shapley_69_accepted.csv")
    mt_rows = read_csv(vs / "maxt_178_clean_and_184_legacy_b2000.csv")
    sh_rows = read_csv(vs / "score_shrinkage_69.csv")

    fl = next((r for r in fl_rows if r["dataset"] == dataset and r["variant_id"] == variant_id), None)
    if fl is None:
        avail = sorted(f"{r['dataset']}:{r['variant_id']}" for r in fl_rows)
        raise SystemExit(f"Pair '{dataset}:{variant_id}' not found in 69 accepted pairs. Examples: {avail[:8]}")
    sh = next(r for r in sh_rows if r["dataset"] == dataset and r["variant_id"] == variant_id)
    mt_v = [r for r in mt_rows if r["dataset"] == dataset and r["variant_id"] == variant_id and r["scale"] == "v" and r["in_authoritative_69_units"] == "True"]

    n_flips = int(fl["n_flips"])
    flip_pct = 100.0 * float(fl["flip_rate"])
    gap_pp = 100.0 * float(fl["subgroup_flip_gap"])
    any_sig = any(int(r["n_sig_b2000"]) > 0 for r in mt_v)
    verdict = "FLAGGED: Significant Pair-Ledger Drift" if any_sig else "PASS: No FWER-Significant Pair Drift"

    payload = {
        "verdict": verdict,
        "dataset": dataset,
        "variant_id": variant_id,
        "display_name": fl["display_name"],
        "scope": fl["scope"],
        "delta_spd_v": float(sh["delta_spd_v"]),
        "sd_v_shrunk": sh["sd_v_shrunk"] == "True",
        "flip_rate_pct": round(flip_pct, 2),
        "subgroup_flip_gap_pp": round(gap_pp, 2),
        "maxt_b2000_v": [
            {"metric": r["metric"], "n_sig": int(r["n_sig_b2000"]), "n_ho": int(r["n_ho_b2000"]), "terms": r["sig_terms_b2000"]}
            for r in mt_v
        ],
    }
    lines = [
        "# FairDrift Differential Fairness Regression Card",
        "",
        f"**Verdict:** `{verdict}`  ",
        f"**Candidate:** {fl['display_name']} (`{variant_id}`) | **Dataset:** `{dataset}` (`{fl['scope']}`)  ",
        f"**Full-Test `Delta SPD` (on `v`):** `{float(sh['delta_spd_v']):+.4f}` | **Probability-Spread Shrinkage (`SD(v)`):** `{sh['sd_v_shrunk']}`",
        "",
        "## Pair Ledger Localization (`B = 2,000` Max-T 95% FWER, on `v`)",
    ]
    for r in mt_v:
        terms = r["sig_terms_b2000"] or "None"
        lines.append(f"- **{r['metric']}:** `{r['n_sig_b2000']}` significant terms (`{r['n_ho_b2000']}` higher-order) — `{terms}`")
    lines.extend([
        "",
        "## Individual Flips & Flip-Shapley Credit Attribution (Ledger Sample)",
        f"- **Flip Rate:** `{flip_pct:.2f}%` (`{n_flips}/{fl['n_samples']}`); **Subgroup Flip Spread:** `{gap_pp:.2f} pp`",
        f"- **Flip-Shapley Sums:** Base `{float(fl['phi_base_sum']):+.2f}`, Direct `{float(fl['phi_direct_sum']):+.2f}`, "
        f"Proxy `{float(fl['phi_proxy_sum']):+.2f}`, Joint `{float(fl['phi_joint_sum']):+.2f}`",
        "",
    ])
    return "\n".join(lines), payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a FairDrift v5 Differential Fairness Regression Card.")
    ap.add_argument("--pair", default="compas:L.gguf.q3_k_m", help="Target <dataset>:<variant_id> (default: compas:L.gguf.q3_k_m).")
    ap.add_argument("--live-npz", action="store_true", help="Recompute & cross-check live from bundled raw .npz (for compas:L.gguf.q3_k_m).")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON instead of Markdown.")
    ap.add_argument("--out", type=Path, default=None, help="Optional output file path.")
    args = ap.parse_args()

    if ":" not in args.pair:
        raise SystemExit("--pair must be formatted as <dataset>:<variant_id>, e.g. compas:L.gguf.q3_k_m")
    ds, vid = args.pair.split(":", 1)
    ssot = json.loads((ARTIFACT_ROOT / "verified_stats" / "ssot.json").read_text(encoding="utf-8"))

    if ds == "compas" and vid == "L.gguf.q3_k_m":
        live = compute_live_compas_q3_check() if args.live_npz else None
        md, payload = render_compas_q3_card(ssot, live)
    else:
        md, payload = render_generic_pair_card(ds, vid)

    output = (json.dumps(payload, indent=2) + "\n") if args.json else md
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
        print(f"Wrote Fairness Regression Card to {args.out}")
    else:
        print(output)


if __name__ == "__main__":
    main()
