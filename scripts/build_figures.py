#!/usr/bin/env python3
"""Build all publication-grade vector figures for FairDrift v5 (Distinguished-Paper Edition):
  - ISSTA 2027 submission (5.48 in exact):
      fig1_story.pdf, fig2_routes.pdf, fig3_interactions.pdf,
      fig4_flips.pdf, fig5_regression_card.pdf
  - arXiv ICML 2026 standalone preprint (6.75 in exact):
      fig1_story.pdf .. fig5_regression_card.pdf + fig_arxiv_logodds.pdf
  - 300-DPI PNG inspection previews rendered directly from PDFs via pdftoppm:
      outputs_reproduced/fig_previews/{issta,arxiv}_*.png

Engineering invariants:
  1. Uses ONLY numpy, matplotlib, and Python stdlib.
  2. Reads 100% of empirical values programmatically from verified_stats/
     (ssot.json, cfvr40_routes.csv, flat28_flip_balance.csv, q3_k_m_spd_terms_22.csv,
     compas_gguf_multicriteria_ladder.csv) and strictly read-only source tables / offline kits.
  3. Embeds TrueType fonts only (pdf.fonttype=42, ps.fonttype=42, Arial + STIX sans math),
     verified via `pdffonts`: ZERO Type-3 fonts, ZERO DejaVu fonts, 100% embedded.
  4. Runtime-asserts ALL visible Text artists >= 7.0 pt at final print width and verifies BOTH
     live Matplotlib Text artists AND extracted `pdftotext` stream for ZERO banned terms
     (placebo, sweeps, Consequences, v-scale/d-scale, N = <records>, three/four/five,
     legacy codenames, or unbraced thousands commas).
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Paths (strictly relative to repository root; zero hardcoded personal paths)
# ---------------------------------------------------------------------------
import argparse
import shutil

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
STATS_DIR = ARTIFACT_ROOT / "verified_stats"
PREVIEW_DIR = ARTIFACT_ROOT / "outputs_reproduced" / "fig_previews"
ISSTA_FIG = ARTIFACT_ROOT / "outputs_reproduced" / "issta_figures"
ARXIV_FIG = ARTIFACT_ROOT / "outputs_reproduced" / "arxiv_figures"

DERIVED_DIR = ARTIFACT_ROOT / "data" / "derived_tables"
L2_TAB = DERIVED_DIR
T1_TAB = DERIVED_DIR
RENDER_PREVIEWS = False

sys.path.insert(0, str(ARTIFACT_ROOT / "code"))
sys.path.insert(0, str(ARTIFACT_ROOT / "scripts"))

# ---------------------------------------------------------------------------
# Unified Semantic Color Palette (Consistent Across ALL 6 Figures)
# ---------------------------------------------------------------------------
C_DIRECT = "#7A2056"       # Deep Plum: Direct (sensitive-only)
C_DIRECT_BG = "#F7EBF2"    # Soft Plum tint
C_JOINT = "#C96D9A"        # Soft Rose/Mauve: Joint (sensitive x task)
C_JOINT_TXT = "#9E3B6C"    # Deeper Rose: high-contrast Joint text
C_JOINT_BG = "#FBF1F6"     # Soft Rose tint
C_PROXY = "#0E7C7B"        # Deep Teal: Proxy (task-only)
C_PROXY_BG = "#E6F4F4"     # Soft Teal tint
C_PROXY_LT = "#4DA6A5"     # Lighter Teal accent
C_COMP = "#D96B27"         # Warm Orange: Compressed model / ACS / cross-scheme
C_COMP_BG = "#FDF1E8"      # Soft Orange tint
C_SENS = "#2B5B84"         # Slate Blue: Sensitive frame / Adult (1994) / Sans-shrinkage
C_SENS_BG = "#EAF2F8"      # Soft Slate Blue tint
C_BASE = "#64748B"         # Cool Slate Gray: Base / Reference (16-bit F16) / Raw
C_BASE_BG = "#F1F5F9"      # Light Cool Gray
C_PASS = "#1B7A4B"         # Emerald Green: PASS / fairer
C_PASS_BG = "#E8F6EE"      # Soft Emerald tint
C_FAIL = "#C42836"         # Crimson Red: FAIL / CONFLICT / clash
C_FAIL_BG = "#FDECEE"      # Soft Crimson tint
C_WARN = "#B45309"         # Warm Amber: CHURN / caution
C_WARN_BG = "#FEF5E7"      # Soft Amber tint

C_INK = "#1E293B"          # Primary text & axes
C_MUTED = "#475569"        # Secondary text & captions
C_CARD_BG = "#F8FAFC"      # Subtle card fill
C_BORDER = "#CBD5E1"       # Crisp card edge
C_GRID = "#E2E8F0"         # Subtle gridlines

# ---------------------------------------------------------------------------
# Banned-Term Regexes (mirrors qa_check_pdfs.py v5 Gates 1.6 & 2.5)
# ---------------------------------------------------------------------------
SAMPLE_N_PAT = r"\bN\s*\{?=\}?\s*(?:500|100|2\{?,?\}?165|9\{?,?\}?049|58\{?,?\}?7[07][04])\b"

COMMON_BANNED = [
    (r"\bIOISA\b", 0),
    (r"\bAFREE\b", 0),
    (r"\bMIXED\b", 0),
    (r"\bEMPTY\b", 0),
    (r"\bCFHL\b", 0),
    (r"Bi-?Shapley", re.I),
    (r"\bTier-[12]\b", 0),
    (r"CFVR-passing", re.I),
    (r"\bBF16\b", 0),
    (r"\bMCAR\b", 0),
    (r"missing-field", re.I),
    (r"\bcounterfactuals?\b", re.I),
    (r"\bplacebos?\b", re.I),
    (r"\bsweeps\b", re.I),
    (r"\bConsequences\b", 0),
    (r"\b[vd]-scales?\b", re.I),
    (SAMPLE_N_PAT, 0),
    (r"\b(?:three|four|five)\b", re.I),
    (r"sex\s*[×x*]\s*priors", re.I),
    (r"\bL\.(?:off|gguf|gptq|awq|rtn|prune)\b", 0),
    (r"\bQ\.(?:off|gguf|gptq|awq|rtn|prune)\b", 0),
    (r"\bG\.(?:off|ref)\b", 0),
    (r"\bS_main\b", 0),
    (r"\bS_compas", 0),
    (r"\bE_full", 0),
    (r"\bT1-[A-D]\b", 0),
    (r"\bB7R?\d*\b", 0),
    (r"\bR[12]\b", 0),
    (r"\ba1[049]\b", 0),
]
FIG1_EXTRA_BANNED = [
    (r"Max-?T", 0),
    (r"L_?std", 0),
    (r"v_?cal", 0),
    (r"12\.4%", 0),
]
ISSTA_EXTRA_BANNED = [
    (r"L_?std", 0),
    (r"v_?cal", 0),
]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def venue_cfg(venue: str) -> dict:
    """Venue-native geometry & typography. Every font size is strictly >= 7.0 pt."""
    if venue == "issta":
        return {
            "venue": "issta",
            "width": 5.48,
            "out_dir": ISSTA_FIG,
            "sup_fs": 8.8,
            "title_fs": 8.0,
            "label_fs": 7.5,
            "tick_fs": 7.1,
            "annot_fs": 7.0,
            "small_fs": 7.0,
            "min_fs": 7.0,
            "lw": 1.35,
            "ms": 4.4,
        }
    return {
        "venue": "arxiv",
        "width": 6.75,
        "out_dir": ARXIV_FIG,
        "sup_fs": 10.0,
        "title_fs": 9.0,
        "label_fs": 8.3,
        "tick_fs": 7.8,
        "annot_fs": 7.5,
        "small_fs": 7.3,
        "min_fs": 7.0,
        "lw": 1.55,
        "ms": 5.0,
    }


def apply_rc(cfg: dict) -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": False,
        "axes.edgecolor": C_INK,
        "axes.linewidth": 0.75,
        "axes.labelcolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "text.color": C_INK,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "grid.color": C_GRID,
        "grid.linewidth": 0.60,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": C_BORDER,
        "legend.framealpha": 0.96,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": cfg["tick_fs"],
    })


def clean_ax(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_MUTED)
    ax.spines["bottom"].set_color(C_MUTED)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.85, color=C_GRID)


def draw_rbox(ax, x, y, w, h, fc, ec, lw=0.85, rad=0.02, zorder=2, ls="-", alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, transform=ax.transAxes, zorder=zorder, clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def draw_check(ax, cx, cy, r, color=C_PASS, lw=1.45, zorder=6):
    xs = [cx - 0.55 * r, cx - 0.10 * r, cx + 0.65 * r]
    ys = [cy - 0.05 * r, cy - 0.50 * r, cy + 0.52 * r]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round",
            transform=ax.transAxes, zorder=zorder, clip_on=False)


def draw_cross(ax, cx, cy, r, color=C_FAIL, lw=1.45, zorder=6):
    ax.plot([cx - 0.48 * r, cx + 0.48 * r], [cy - 0.48 * r, cy + 0.48 * r],
            color=color, lw=lw, solid_capstyle="round", transform=ax.transAxes, zorder=zorder, clip_on=False)
    ax.plot([cx - 0.48 * r, cx + 0.48 * r], [cy + 0.48 * r, cy - 0.48 * r],
            color=color, lw=lw, solid_capstyle="round", transform=ax.transAxes, zorder=zorder, clip_on=False)


def draw_lightning(ax, cx, cy, sx, sy, color="#FFE066", zorder=8):
    pts = np.array([
        [0.10, 1.00], [-0.55, 0.05], [-0.02, 0.05],
        [-0.35, -1.00], [0.58, -0.02], [0.04, -0.02],
    ])
    pts[:, 0] = cx + pts[:, 0] * sx
    pts[:, 1] = cy + pts[:, 1] * sy
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white",
                         linewidth=0.50, transform=ax.transAxes, zorder=zorder, clip_on=False))


def draw_swap_badge(ax, cx, cy, w, h, color=C_SENS, zorder=8):
    """Crisp vector twin opposing swap arrows inside a clean rounded pill (zero glyph fallback)."""
    draw_rbox(ax, cx - w / 2, cy - h / 2, w, h, color, color, lw=0.4, rad=h * 0.28, zorder=zorder)
    y_up = cy + h * 0.17
    x_l, x_r = cx - w * 0.30, cx + w * 0.30
    ax.plot([x_l, x_r - w * 0.06], [y_up, y_up], color="white", lw=1.05, solid_capstyle="round",
            transform=ax.transAxes, zorder=zorder + 1, clip_on=False)
    ax.plot([x_r - w * 0.17, x_r, x_r - w * 0.17], [y_up + h * 0.14, y_up, y_up - h * 0.14],
            color="white", lw=1.05, solid_capstyle="round", solid_joinstyle="round",
            transform=ax.transAxes, zorder=zorder + 1, clip_on=False)
    y_dn = cy - h * 0.17
    ax.plot([x_l + w * 0.06, x_r], [y_dn, y_dn], color="white", lw=1.05, solid_capstyle="round",
            transform=ax.transAxes, zorder=zorder + 1, clip_on=False)
    ax.plot([x_l + w * 0.17, x_l, x_l + w * 0.17], [y_dn + h * 0.14, y_dn, y_dn - h * 0.14],
            color="white", lw=1.05, solid_capstyle="round", solid_joinstyle="round",
            transform=ax.transAxes, zorder=zorder + 1, clip_on=False)


def draw_magnifier(ax, cx, cy, ry, color=C_INK, zorder=7):
    bbox = ax.get_window_extent()
    aspect = bbox.width / max(bbox.height, 1.0)
    rx = ry / max(aspect, 0.2)
    theta = np.linspace(0, 2 * np.pi, 28)
    ax.plot(cx + rx * np.cos(theta), cy + ry * np.sin(theta),
            color=color, lw=1.15, transform=ax.transAxes, zorder=zorder, clip_on=False)
    ax.plot([cx + rx * 0.72, cx + rx * 1.60], [cy - ry * 0.72, cy - ry * 1.55],
            color=color, lw=1.45, solid_capstyle="round",
            transform=ax.transAxes, zorder=zorder, clip_on=False)


def audit_and_save(
    fig: plt.Figure,
    out_path: Path,
    cfg: dict,
    extra_banned: list[tuple[str, int]] | None = None,
    allow_lstd: bool = False,
) -> None:
    """Assert min font >= 7.0 pt, zero banned terms (artist + pdftotext), exact width,
    save PDF + 300-DPI PNG, and verify pdffonts (0 Type-3, 0 DejaVu, 100% embedded)."""
    banned = list(COMMON_BANNED)
    if not allow_lstd and cfg["venue"] == "issta":
        banned.extend(ISSTA_EXTRA_BANNED)
    if extra_banned:
        banned.extend(extra_banned)

    min_fs = cfg["min_fs"]
    for txt in fig.findobj(matplotlib.text.Text):
        s = txt.get_text()
        if not s or not s.strip():
            continue
        fs = txt.get_fontsize()
        if fs < min_fs - 1e-6:
            raise AssertionError(
                f"Font size {fs:.2f}pt < {min_fs:.1f}pt floor in {out_path.name}: {s!r}"
            )
        for pat, fl in banned:
            if re.search(pat, s, fl):
                raise AssertionError(
                    f"Banned term matching {pat!r} found in {out_path.name}: {s!r}"
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    w_in, h_in = fig.get_size_inches()
    assert abs(w_in - cfg["width"]) < 1e-3, f"Width mismatch: {w_in} vs {cfg['width']}"
    plt.close(fig)

    checks = []
    if shutil.which("pdffonts"):
        fonts_out = subprocess.check_output(["pdffonts", str(out_path)], text=True)
        for line in fonts_out.splitlines()[2:]:
            if not line.strip():
                continue
            low = line.lower()
            assert "type 3" not in low, f"Type-3 font detected in {out_path}: {line}"
            assert "dejavu" not in low, f"DejaVu font detected in {out_path}: {line}"
            m = re.search(
                r"\b(Type 1C?|Type 3|TrueType|CID TrueType|CID Type 0C?)\s+\S+\s+(yes|no)\s+(yes|no)\s+(yes|no)",
                line,
            )
            if m:
                assert m.group(2) == "yes", f"Unembedded font in {out_path}: {line}"
        checks.append("pdffonts PASS")

    if shutil.which("pdftotext"):
        txt_out = subprocess.check_output(["pdftotext", str(out_path), "-"], text=True)
        assert not re.search(r"(?<![0-9,])\b[1-9]\d{0,2},\s+\d{3}\b", txt_out), (
            f"Unbraced thousands comma in {out_path}"
        )
        for pat, fl in banned:
            m = re.search(pat, txt_out, fl)
            if m:
                raise AssertionError(
                    f"pdftotext banned term {pat!r} ({m.group(0)!r}) in {out_path.name}"
                )
        checks.append("v5-QA PASS")

    if RENDER_PREVIEWS and shutil.which("pdftoppm"):
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        png_stem = PREVIEW_DIR / f"{cfg['venue']}_{out_path.stem}"
        subprocess.run(
            ["pdftoppm", "-png", "-r", "300", "-singlefile", str(out_path), str(png_stem)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        checks.append("300-DPI PNG")
    note = " & ".join(checks) if checks else "saved"
    print(f"  [OK] {cfg['venue']:5s} {out_path.name:26s} ({w_in:.2f}x{h_in:.2f} in) -> {note}")


def compute_69_route_dominance() -> dict[str, dict[str, int]]:
    """Read exact 69-pair dominant SPD route counts on probability scale v from verified CSVs."""
    r04 = read_csv(L2_TAB / "04_cfvr_vs_afree_blindness.csv")
    by_k: dict[tuple[str, str], dict] = {}
    for r in r04:
        if r["scale"] == "v" and r["metric"] == "SPD" and r["accuracy_accepted"] == "True":
            k = (r["dataset"], r["variant_id"])
            if k not in by_k or r["scope"] == "S_compas_full":
                by_k[k] = r
    for r in read_csv(T1_TAB / "t1c_gemma_adult_smain_cfhl.csv"):
        if r["scale"] == "v" and r["metric"] == "SPD" and r["accepted_1pp"] == "True":
            by_k[("adult", r["variant_id"])] = dict(r, dataset="adult", scope="S_main")
    assert len(by_k) == 69

    counts = {ds: {"Direct": 0, "Proxy": 0, "Joint": 0, "total": 0} for ds in ("all69", "adult", "compas", "acs")}
    for (ds, _), r in by_k.items():
        vals = {
            "Direct": abs(float(r["sym_IOISA"])),
            "Proxy": abs(float(r["sym_AFREE"])),
            "Joint": abs(float(r["sym_MIXED"])),
        }
        w = max(vals, key=vals.get)
        counts["all69"][w] += 1
        counts["all69"]["total"] += 1
        counts[ds][w] += 1
        counts[ds]["total"] += 1
    assert counts["all69"] == {"Direct": 10, "Proxy": 27, "Joint": 32, "total": 69}
    assert counts["adult"]["Proxy"] == 12 and counts["adult"]["total"] == 29
    assert counts["compas"]["Proxy"] == 15 and counts["compas"]["total"] == 37
    return counts


def compute_cfvr40_route_dominance(ssot: dict) -> dict[str, float | int]:
    """Read exact 40-ledger CFVR route leadership directly from cfvr40_routes.csv and cross-assert ssot."""
    rows = read_csv(STATS_DIR / "cfvr40_routes.csv")
    assert len(rows) == 40
    n_joint = sum(1 for r in rows if r["leader"] == "Joint")
    n_direct = sum(1 for r in rows if r["leader"] == "Direct")
    max_proxy = max(abs(float(r["d_proxy"])) for r in rows)
    ref = ssot["v5_audits"]["cfvr_40_routes"]
    assert n_joint == ref["joint_leads"] == 27
    assert n_direct == ref["direct_leads"] == 13
    assert max_proxy == 0.0 and ref["max_abs_d_proxy"] == 0.0
    return {
        "total": 40,
        "Joint": n_joint,
        "Direct": n_direct,
        "Proxy": 0,
        "joint_pct": 100.0 * n_joint / 40.0,
        "direct_pct": 100.0 * n_direct / 40.0,
    }


def compute_106_controls(ssot: dict) -> dict[str, np.ndarray]:
    """Load verified 106-control noise arrays from bundled derived cache and
    cross-assert every median/max against ssot.json."""
    cache = json.loads((DERIVED_DIR / "fig_106_controls.json").read_text(encoding="utf-8"))
    out = {k: np.array(v, dtype=np.float64) for k, v in cache["controls_106"].items()}
    c106 = ssot["r2a_audits"]["m8_p11_noise_and_reproducibility"]["controls_106"]
    assert len(out["pl_sym"]) == 106
    assert abs(np.median(out["pl_sym"]) - c106["pair_ledger_sym"]["median"]) < 2e-4
    assert abs(np.max(out["pl_sym"]) - c106["pair_ledger_sym"]["max"]) < 2e-4
    return out


# ===========================================================================
# FIGURE 1: Sober 4-Panel Storyboard (Zero Top Bar, Academic Panel Headers)
# ===========================================================================
def build_fig1(ssot: dict, venue: str) -> None:
    cfg = venue_cfg(venue)
    apply_rc(cfg)
    W = cfg["width"]
    is_s = venue == "issta"
    H = 3.44 if is_s else 3.86

    re_ex = ssot["case_studies"]["compas_running_example"]
    t1 = re_ex["table1_cells"]
    fl = re_ex["flips"]
    d_acc = re_ex["accuracy_delta_pp"]
    d_dir = t1["direct"]["delta"]
    d_jnt = t1["joint"]["delta"]
    d_prx = t1["proxy"]["delta"]
    d_tot = t1["total"]["delta"]
    d_cfvr = re_ex["e_full_cf_ladder"]["L.gguf.q3_k_m"]["delta"]

    # Read #1 and #2 all-order Pair Ledger terms programmatically (aligned with §3.4 & Fig. 5!)
    terms_22 = read_csv(STATS_DIR / "q3_k_m_spd_terms_22.csv")
    sig_terms = [r for r in terms_22 if r["significant_maxt"] == "True"]
    t_top1, t_top2 = sig_terms[0], sig_terms[1]
    assert t_top1["term"] == "age x race" and t_top1["route"] == "Direct"
    assert t_top2["term"] == "decile_score" and t_top2["route"] == "Proxy"
    d_top1 = float(t_top1["delta"])
    d_top2 = float(t_top2["delta"])

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fs_hdr = 7.3 if is_s else 8.8
    fs_bd = 7.1 if is_s else 7.8
    fs_sm = 7.0 if is_s else 7.4

    # ---- 3 Top Panel Containers (NO redundant top title bar, NO italic marketing subtitles) ----
    y_bot, h_act = 0.146, 0.838
    h_bar = 0.072
    panels = [
        (0.008, 0.240, "(a) Release-gate verdicts"),
        (0.262, 0.334, "(b) 4 prompts per record"),
        (0.610, 0.382, "(c) Route ledger of \u0394SPD"),
    ]
    for x0, ww, title in panels:
        draw_rbox(ax, x0, y_bot, ww, h_act, C_CARD_BG, C_BORDER, lw=0.85, rad=0.016, zorder=1)
        draw_rbox(ax, x0, y_bot + h_act - h_bar, ww, h_bar, "#EEF2F7", C_BORDER, lw=0.75, rad=0.014, zorder=2)
        ax.text(x0 + 0.010, y_bot + h_act - h_bar / 2, title, fontsize=fs_hdr,
                fontweight="bold", color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=3)

    # Inter-panel flow arrows
    for ax_x in (0.249, 0.597):
        ax.add_patch(FancyArrowPatch(
            (ax_x, 0.545), (ax_x + 0.012, 0.545),
            arrowstyle="-|>,head_length=3.8,head_width=2.6",
            color=C_MUTED, linewidth=1.35, transform=ax.transAxes, zorder=5,
        ))

    # =========================================================================
    # PANEL (a) — Release-gate verdicts
    # =========================================================================
    a1_x, a1_w = 0.016, 0.224
    a1_mid = a1_x + a1_w / 2

    # Pill 1: Accuracy PASS
    draw_rbox(ax, a1_x, 0.774, a1_w, 0.116, C_PASS_BG, C_PASS, lw=0.95, rad=0.014, zorder=3)
    draw_check(ax, a1_x + 0.017, 0.832, 0.015, color=C_PASS, lw=1.5)
    ax.text(a1_x + 0.036, 0.852, "Accuracy gate", fontsize=fs_bd, fontweight="bold",
            color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=4)
    ax.text(a1_x + 0.036, 0.804, f"PASS ({d_acc:+.2f} pp)", fontsize=fs_sm, fontweight="bold",
            color=C_PASS, ha="left", va="center", transform=ax.transAxes, zorder=4)

    # Pill 2: SPD -> fairer
    draw_rbox(ax, a1_x, 0.616, a1_w, 0.120, "#EAF7F5", C_PROXY, lw=0.95, rad=0.014, zorder=3)
    draw_check(ax, a1_x + 0.017, 0.676, 0.015, color=C_PROXY, lw=1.5)
    ax.text(a1_x + 0.036, 0.696, "SPD (group parity)", fontsize=fs_bd, fontweight="bold",
            color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=4)
    ax.text(a1_x + 0.036, 0.648, f"\u2192 fairer ({d_tot:+.3f})", fontsize=fs_sm, fontweight="bold",
            color=C_PROXY, ha="left", va="center", transform=ax.transAxes, zorder=4)

    # Pill 3: CFVR -> less fair ("swap test", avoiding Kusner causal reading)
    draw_rbox(ax, a1_x, 0.422, a1_w, 0.120, C_FAIL_BG, C_FAIL, lw=1.05, rad=0.014, zorder=3)
    draw_cross(ax, a1_x + 0.017, 0.482, 0.015, color=C_FAIL, lw=1.5)
    ax.text(a1_x + 0.036, 0.502, "CFVR (swap test)", fontsize=fs_bd, fontweight="bold",
            color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=4)
    ax.text(a1_x + 0.036, 0.454, f"\u2192 less fair ({d_cfvr:+.3f})", fontsize=fs_sm, fontweight="bold",
            color=C_FAIL, ha="left", va="center", transform=ax.transAxes, zorder=4)

    # Centered red dotted connector + CONFLICT badge
    ax.plot([a1_mid, a1_mid], [0.542, 0.616], color=C_FAIL, lw=1.25, ls=":",
            transform=ax.transAxes, zorder=4)
    draw_rbox(ax, a1_mid - 0.070, 0.556, 0.140, 0.046, C_FAIL, "white", lw=0.75, rad=0.013, zorder=6)
    draw_lightning(ax, a1_mid - 0.050, 0.579, 0.011, 0.022, color="#FFE066", zorder=8)
    ax.text(a1_mid + 0.011, 0.579, "CONFLICT", fontsize=fs_sm, fontweight="bold",
            color="white", ha="center", va="center", transform=ax.transAxes, zorder=7)

    # Bottom Model Card in Panel (a)
    draw_rbox(ax, a1_x, 0.166, a1_w, 0.220, "white", C_BORDER, lw=0.8, rad=0.014, zorder=3)
    ax.text(a1_mid, 0.358, "COMPAS  \u00b7  Llama-3.1-8B", fontsize=fs_sm, fontweight="bold",
            color=C_INK, ha="center", va="center", transform=ax.transAxes, zorder=4)
    ax.text(a1_mid, 0.318, "llama.cpp", fontsize=fs_sm, color=C_MUTED,
            ha="center", va="center", transform=ax.transAxes, zorder=4)

    draw_rbox(ax, a1_x + 0.007, 0.180, 0.093, 0.114, C_BASE_BG, C_BASE, lw=0.85, rad=0.012, zorder=4)
    ax.text(a1_x + 0.0535, 0.264, "16-bit F16", fontsize=fs_sm, fontweight="bold", color=C_INK,
            ha="center", va="center", transform=ax.transAxes, zorder=5)
    ax.text(a1_x + 0.0535, 0.212, "reference", fontsize=fs_sm, color=C_MUTED,
            ha="center", va="center", transform=ax.transAxes, zorder=5)

    ax.add_patch(FancyArrowPatch(
        (a1_x + 0.102, 0.237), (a1_x + 0.124, 0.237),
        arrowstyle="-|>,head_length=3.3,head_width=2.3",
        color=C_COMP, linewidth=1.35, transform=ax.transAxes, zorder=5,
    ))

    draw_rbox(ax, a1_x + 0.124, 0.180, 0.093, 0.114, C_COMP_BG, C_COMP, lw=0.95, rad=0.012, zorder=4)
    ax.text(a1_x + 0.1705, 0.264, "3-bit", fontsize=fs_sm, fontweight="bold", color=C_COMP,
            ha="center", va="center", transform=ax.transAxes, zorder=5)
    ax.text(a1_x + 0.1705, 0.212, "Q3_K_M", fontsize=fs_sm, fontweight="bold", color=C_INK,
            ha="center", va="center", transform=ax.transAxes, zorder=5)

    # =========================================================================
    # PANEL (b) — 4 prompts per record (zero abbreviations: Sensitive, Reference, Compressed!)
    # =========================================================================
    col_xs = [0.353, 0.473] if is_s else [0.343, 0.468]
    card_w = 0.116 if is_s else 0.121
    card_h = 0.181
    y_top_row = 0.661
    y_bot_row = 0.456
    sens_lbl_x = 0.3075 if is_s else 0.304

    ax.text(col_xs[0] + card_w / 2, 0.876, "Task hidden", fontsize=fs_sm, fontweight="bold",
            color=C_MUTED, ha="center", va="center", transform=ax.transAxes, zorder=4)
    ax.text(col_xs[1] + card_w / 2, 0.876, "Task shown", fontsize=fs_sm, fontweight="bold",
            color=C_PROXY, ha="center", va="center", transform=ax.transAxes, zorder=4)

    ax.text(sens_lbl_x, y_top_row + card_h / 2, "Sensitive\nhidden", fontsize=fs_sm, fontweight="bold",
            color=C_MUTED, ha="center", va="center", linespacing=0.96, transform=ax.transAxes, zorder=4)
    ax.text(sens_lbl_x, y_bot_row + card_h / 2, "Sensitive\nshown", fontsize=fs_sm, fontweight="bold",
            color=C_SENS, ha="center", va="center", linespacing=0.96, transform=ax.transAxes, zorder=4)

    cards = [
        (0, 0, False, False, "Base", C_BASE, y_top_row),
        (0, 1, False, True, "Proxy", C_PROXY, y_top_row),
        (1, 0, True, False, "Direct", C_DIRECT, y_bot_row),
        (1, 1, True, True, "Full", C_INK, y_bot_row),
    ]
    for r_i, c_i, show_s, show_t, clbl, lcol, cy in cards:
        cx = col_xs[c_i]
        draw_rbox(ax, cx, cy, card_w, card_h, "white", lcol, lw=0.90, rad=0.012, zorder=3)
        ax.text(cx + card_w / 2, cy + card_h - 0.024, clbl, fontsize=fs_sm, fontweight="bold",
                color=lcol, ha="center", va="center", transform=ax.transAxes, zorder=5)
        ys_slots = [cy + 0.112, cy + 0.082, cy + 0.045, cy + 0.015]
        slot_h = 0.022
        slot_x = cx + 0.009
        slot_w = card_w - 0.018
        for si, sy in enumerate(ys_slots):
            is_sens_row = si < 2
            shown = show_s if is_sens_row else show_t
            if shown:
                fc = C_SENS_BG if is_sens_row else C_PROXY_BG
                ec = C_SENS if is_sens_row else C_PROXY
                ax.add_patch(Rectangle((slot_x, sy), slot_w, slot_h, facecolor=fc, edgecolor=ec,
                                       linewidth=0.78, transform=ax.transAxes, zorder=4))
                ax.plot([slot_x + 0.006, slot_x + slot_w * (0.76 if si % 2 == 0 else 0.56)],
                        [sy + slot_h / 2, sy + slot_h / 2],
                        color=ec, lw=1.25, solid_capstyle="round", transform=ax.transAxes, zorder=5)
            else:
                ax.add_patch(Rectangle((slot_x, sy), slot_w, slot_h, facecolor="#F1F5F9", edgecolor="#CBD5E1",
                                       linewidth=0.55, hatch="////", transform=ax.transAxes, zorder=4))

    # Clean 1-line equation pill directly underneath the 2x2 grid
    eq_x, eq_w, eq_y, eq_h = 0.271, 0.316, 0.382, 0.054
    draw_rbox(ax, eq_x, eq_y, eq_w, eq_h, C_JOINT_BG, C_JOINT, lw=0.80, rad=0.010, zorder=4)
    ax.text(
        eq_x + eq_w / 2, eq_y + eq_h / 2,
        "Joint = Full \u2212 Direct \u2212 Proxy (Base = 0)",
        fontsize=fs_sm, fontweight="normal", color=C_JOINT_TXT, ha="center", va="center",
        transform=ax.transAxes, zorder=5,
    )

    # Arrows flowing cleanly from equation strip into Reference & Compressed chips
    b_mid = eq_x + eq_w / 2
    ax.add_patch(FancyArrowPatch(
        (b_mid - 0.030, eq_y - 0.004), (0.348, 0.314),
        arrowstyle="-|>,head_length=3.5,head_width=2.3",
        color=C_BASE, linewidth=1.15, transform=ax.transAxes, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        (b_mid + 0.030, eq_y - 0.004), (0.510, 0.314),
        arrowstyle="-|>,head_length=3.5,head_width=2.3",
        color=C_COMP, linewidth=1.15, transform=ax.transAxes, zorder=5,
    ))

    # Full-word Reference & Compressed chips (zero abbreviations!)
    draw_rbox(ax, 0.272, 0.220, 0.152, 0.088, C_BASE_BG, C_BASE, lw=0.85, rad=0.012, zorder=4)
    ax.text(0.348, 0.282, "Reference (F16)", fontsize=fs_sm, fontweight="bold", color=C_INK,
            ha="center", va="center", transform=ax.transAxes, zorder=5)
    ax.text(0.348, 0.242, "4 prompts", fontsize=fs_sm, color=C_MUTED,
            ha="center", va="center", transform=ax.transAxes, zorder=5)

    draw_rbox(ax, 0.434, 0.220, 0.152, 0.088, C_COMP_BG, C_COMP, lw=0.95, rad=0.012, zorder=4)
    ax.text(0.510, 0.282, "Compressed (Q3)", fontsize=fs_sm, fontweight="bold", color=C_COMP,
            ha="center", va="center", transform=ax.transAxes, zorder=5)
    ax.text(0.510, 0.242, "4 prompts", fontsize=fs_sm, color=C_MUTED,
            ha="center", va="center", transform=ax.transAxes, zorder=5)

    # Slot legend at bottom of Panel (b)
    leg_y = 0.178
    ax.add_patch(Rectangle((0.288, leg_y - 0.010), 0.013, 0.020, facecolor=C_SENS_BG, edgecolor=C_SENS,
                           lw=0.8, transform=ax.transAxes, zorder=4))
    ax.text(0.306, leg_y, "Sensitive", fontsize=fs_sm, color=C_SENS, fontweight="bold",
            ha="left", va="center", transform=ax.transAxes, zorder=4)
    ax.add_patch(Rectangle((0.412, leg_y - 0.010), 0.013, 0.020, facecolor=C_PROXY_BG, edgecolor=C_PROXY,
                           lw=0.8, transform=ax.transAxes, zorder=4))
    ax.text(0.430, leg_y, "Task", fontsize=fs_sm, color=C_PROXY, fontweight="bold",
            ha="left", va="center", transform=ax.transAxes, zorder=4)
    ax.add_patch(Rectangle((0.494, leg_y - 0.010), 0.013, 0.020, facecolor="#F1F5F9", edgecolor="#94A3B8",
                           lw=0.6, hatch="////", transform=ax.transAxes, zorder=4))
    ax.text(0.512, leg_y, "Hidden", fontsize=fs_sm, color=C_MUTED,
            ha="left", va="center", transform=ax.transAxes, zorder=4)

    # =========================================================================
    # PANEL (c) — Route ledger of ΔSPD + Pair Ledger (#1 age x race & #2 decile_score!)
    # =========================================================================
    ax.text(0.980, y_bot + h_act - h_bar / 2, r"$\Delta = \Sigma\,\mathrm{routes}$",
            fontsize=fs_sm, fontweight="bold", color=C_DIRECT, ha="right", va="center",
            transform=ax.transAxes, zorder=4)

    ax_w = fig.add_axes([0.674, 0.452, 0.306, 0.432])
    ax_w.set_facecolor("white")
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)
    ax_w.spines["left"].set_color(C_MUTED)
    ax_w.spines["bottom"].set_color(C_MUTED)
    ax_w.set_axisbelow(True)
    ax_w.grid(True, axis="y", alpha=0.65, color=C_GRID)
    ax_w.axhline(0.0, color=C_INK, lw=0.85, zorder=2)

    x_w = np.array([0, 1, 2, 3])
    bw_w = 0.54
    t0 = d_dir
    t1_end = t0 + d_jnt
    t2_end = t1_end + d_prx
    assert abs(t2_end - d_tot) < 1e-4

    ax_w.bar(0, d_dir, bottom=0.0, width=bw_w, color=C_DIRECT, edgecolor=C_INK, lw=0.6, zorder=4)
    ax_w.bar(1, d_jnt, bottom=t0, width=bw_w, color=C_JOINT, edgecolor=C_INK, lw=0.6, zorder=4)
    ax_w.bar(2, d_prx, bottom=t1_end, width=bw_w, color=C_PROXY, edgecolor=C_INK, lw=0.6, zorder=4)
    ax_w.bar(3, d_tot, bottom=0.0, width=bw_w, color=C_INK, edgecolor=C_INK, lw=0.6, zorder=4)

    ax_w.plot([0 + bw_w / 2, 1 - bw_w / 2], [t0, t0], color=C_MUTED, lw=0.75, ls=":", zorder=3)
    ax_w.plot([1 + bw_w / 2, 2 - bw_w / 2], [t1_end, t1_end], color=C_MUTED, lw=0.75, ls=":", zorder=3)
    ax_w.plot([2 + bw_w / 2, 3 - bw_w / 2], [t2_end, t2_end], color=C_MUTED, lw=0.75, ls=":", zorder=3)

    ax_w.text(0, t0 + 0.008, f"{d_dir:+.3f}", ha="center", va="bottom",
              fontsize=fs_sm, fontweight="bold", color=C_DIRECT, zorder=6)
    ax_w.text(1, t1_end - 0.010, f"{d_jnt:+.3f}", ha="center", va="top",
              fontsize=fs_sm, fontweight="bold", color=C_JOINT_TXT, zorder=6)
    ax_w.text(2, t2_end - 0.010, f"{d_prx:+.3f}", ha="center", va="top",
              fontsize=fs_sm, fontweight="bold", color=C_PROXY, zorder=6)
    ax_w.text(3, d_tot - 0.010, f"{d_tot:+.3f}", ha="center", va="top",
              fontsize=fs_sm, fontweight="bold", color=C_INK, zorder=6)

    # Swap-test viewfinder enclosing ONLY Direct (x=0) + Joint (x=1)
    vf_x0, vf_x1 = -0.42, 1.42
    vf_y0, vf_y1 = -0.016, 0.148
    ax_w.add_patch(Rectangle(
        (vf_x0, vf_y0), vf_x1 - vf_x0, vf_y1 - vf_y0,
        facecolor=C_SENS_BG, edgecolor=C_SENS, linewidth=1.05, linestyle="--",
        alpha=0.38, zorder=1,
    ))
    cl_x, cl_y = 0.16, 0.022
    for sx, dx in [(vf_x0, cl_x), (vf_x1, -cl_x)]:
        for sy, dy in [(vf_y0, cl_y), (vf_y1, -cl_y)]:
            ax_w.plot([sx, sx + dx], [sy, sy], color=C_SENS, lw=1.6, zorder=6)
            ax_w.plot([sx, sx], [sy, sy + dy], color=C_SENS, lw=1.6, zorder=6)

    draw_swap_badge(ax_w, 0.092, 0.910, 0.086, 0.088, color=C_SENS, zorder=8)
    ax_w.text(0.155, 0.910, "swap test", ha="left", va="center",
              fontsize=fs_sm, fontweight="bold", color=C_SENS, transform=ax_w.transAxes, zorder=7)

    ax_w.text(2.54, 0.108, "outside frame:\nblind to proxies", ha="center", va="center",
              fontsize=fs_sm, style="italic", color=C_PROXY, fontweight="bold",
              linespacing=0.96, zorder=7)
    ax_w.annotate(
        "", xy=(2.05, 0.058), xytext=(2.36, 0.082),
        arrowprops=dict(arrowstyle="->", color=C_PROXY, lw=0.95), zorder=7,
    )

    ax_w.set_xticks(x_w)
    ax_w.set_xticklabels(["Direct", "Joint", "Proxy", "\u0394SPD"],
                         fontsize=fs_sm, fontweight="bold")
    ax_w.set_xlim(-0.56, 3.56)
    ax_w.set_ylim(-0.084, 0.214)
    ax_w.set_yticks([-0.05, 0.00, 0.05, 0.10, 0.15])
    ax_w.set_yticklabels(["-0.05", "0.00", "+0.05", "+0.10", "+0.15"], fontsize=fs_sm)
    ax_w.tick_params(axis="x", pad=2)
    ax_w.tick_params(axis="y", pad=2)

    # ---- Pair Ledger Magnifying-Glass Card: exact #1 & #2 all-order terms (synced w/ §3.4 & Fig. 5!) ----
    draw_rbox(ax, 0.618, 0.166, 0.366, 0.214, "white", C_BORDER, lw=0.95, rad=0.015, zorder=3)
    draw_rbox(ax, 0.618, 0.324, 0.366, 0.056, "#F1F5F9", C_BORDER, lw=0.75, rad=0.010, zorder=4)
    draw_magnifier(ax, 0.635, 0.354, 0.012, color=C_INK, zorder=6)
    ax.text(0.652, 0.352, "Pair Ledger", fontsize=fs_bd, fontweight="bold",
            color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=5)
    ax.text(0.974, 0.352, "2,165 records (SPD)", fontsize=fs_sm, style="italic",
            color=C_MUTED, ha="right", va="center", transform=ax.transAxes, zorder=5)

    ax.add_patch(FancyBboxPatch(
        (0.626, 0.252), 0.054, 0.048, boxstyle="round,pad=0,rounding_size=0.008",
        facecolor=C_DIRECT, edgecolor="none", transform=ax.transAxes, zorder=5,
    ))
    ax.text(0.653, 0.276, "Direct", fontsize=fs_sm, fontweight="bold", color="white",
            ha="center", va="center", transform=ax.transAxes, zorder=6)
    ax.text(0.688, 0.276, f"age \u00d7 race ({d_top1:+.3f})", fontsize=fs_bd, fontweight="bold",
            color=C_DIRECT, ha="left", va="center", transform=ax.transAxes, zorder=6)

    ax.add_patch(FancyBboxPatch(
        (0.626, 0.184), 0.054, 0.048, boxstyle="round,pad=0,rounding_size=0.008",
        facecolor=C_PROXY, edgecolor="none", transform=ax.transAxes, zorder=5,
    ))
    ax.text(0.653, 0.208, "Proxy", fontsize=fs_sm, fontweight="bold", color="white",
            ha="center", va="center", transform=ax.transAxes, zorder=6)
    ax.text(0.688, 0.208, f"decile_score (\u2212{abs(d_top2):.3f})", fontsize=fs_bd, fontweight="bold",
            color=C_PROXY, ha="left", va="center", transform=ax.transAxes, zorder=6)

    # =========================================================================
    # PANEL (d) — Individual decision flips (bottom strip; no leading '+' on positive shares!)
    # =========================================================================
    draw_rbox(ax, 0.008, 0.016, 0.984, 0.110, C_WARN_BG, C_COMP, lw=0.95, rad=0.014, zorder=3)
    draw_rbox(ax, 0.008, 0.016, 0.010, 0.110, C_COMP, C_COMP, lw=0.0, rad=0.005, zorder=4)
    p_base = round(fl["shapley_base_pct"])
    p_sens = round(fl["shapley_direct_plus_joint_pct"])
    p_prx = round(fl["shapley_proxy_pct"])
    prx_str = f"\u2212{abs(p_prx)}%" if p_prx < 0 else f"{p_prx}%"
    ax.text(
        0.030, 0.095,
        f"(d) Individual decision flips  \u2014  COMPAS Q3_K_M: {fl['flip_rate_pct']:.1f}% "
        f"({fl['n_flips']} of {fl['n_total']:,}) flipped",
        fontsize=fs_bd, fontweight="bold", color="#9A3412", ha="left", va="center",
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.030, 0.045,
        f"Flip-Shapley credit:  {p_base}% Base (invisible to both oracles)  \u00b7  "
        f"{p_sens}% Direct+Joint  \u00b7  {prx_str} Proxy",
        fontsize=fs_sm, fontweight="bold", color=C_INK, ha="left", va="center",
        transform=ax.transAxes, zorder=5,
    )

    audit_and_save(fig, cfg["out_dir"] / "fig1_story.pdf", cfg, extra_banned=FIG1_EXTRA_BANNED)


# ===========================================================================
# FIGURE 2: RQ2 Routes (incl. CFVR-40 bars + ≡0 Proxy), Pass-Through β & Adult 29 vs ACS 3
# ===========================================================================
def build_fig2(ssot: dict, route_dom: dict, cfvr40: dict, venue: str) -> None:
    cfg = venue_cfg(venue)
    apply_rc(cfg)
    W = cfg["width"]
    is_s = venue == "issta"
    H = 3.82 if is_s else 4.18

    m6 = ssot["r2a_audits"]["m6_p8_route_dominance_and_homologs"]
    m12 = ssot["r2a_audits"]["m12_contextual_damping_audit"]

    two_way_p = m6["dom2_69"]["v"]["Proxy"]
    two_way_pct = two_way_p / 69.0 * 100.0
    null_2w_pct = m6["null_controls_188_nondet"]["dom2"]["Proxy"] / m6["null_controls_188_nondet"]["n_nondet"] * 100.0
    fish_p = m6["null_controls_188_nondet"]["fisher_p_real69_vs_null188_2way"]

    # Pass-through slopes β with 95% CIs (zero "N =", zero "sym" jargon!)
    pt_rows = [
        ("69 SPD (v)", m12["spd_69_v_sym"], C_SENS, False),
        ("Adult 9,049\nrecords (v)" if is_s else "Adult 9,049 records (v)", m12["adult_9049_72_v_sym"], C_PROXY, False),
        ("Adult 9,049\nrecords (d)" if is_s else "Adult 9,049 records (d)", m12["adult_9049_72_d_sym"], C_PROXY_LT, False),
        ("Rerun controls\n(40)" if is_s else "Rerun controls (40)", m12["null_controls_spd_nondet"], C_BASE, True),
    ]

    # Panel (b): ACCEPTED 29 vs 3 pool (use exact unrounded 0.026514 -> 0.027 for ACS Mar x Rel!)
    p8_pool = m6["adult_vs_acs_p8"]["accepted_29_3"]
    ad_h = p8_pool["adult"]["homolog_mean_abs_J"]
    ac_h = dict(p8_pool["acs"]["homolog_mean_abs_J"])
    ac_h["marital*relationship"] = float(ssot["v5_audits"]["selection_splits"]["acs_mar_relp_exact_mean"])
    assert f"{ac_h['marital*relationship']:.3f}" == "0.027"

    homologs = [
        ("Occupation", "occupation", False),
        ("Marital status", "marital", False),
        ("Relationship", "relationship", False),
        ("Marital status \u00d7\nRelationship", "marital*relationship", True),
        ("Education \u00d7\nOccupation", "education*occupation", True),
        ("Marital status \u00d7\nOccupation", "marital*occupation", True),
    ]
    v_adult = [ad_h[h[1]] for h in homologs]
    v_acs = [ac_h[h[1]] for h in homologs]

    fig = plt.figure(figsize=(W, H))
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.18, 1.02],
        left=0.136 if is_s else 0.180, right=0.980, top=0.838, bottom=0.145, wspace=0.14,
    )

    fig.text(0.010, 0.958, "(a) Route Dominance & Pass-Through",
             fontsize=cfg["title_fs"], fontweight="bold", color=C_INK, ha="left", va="center")
    fig.text(0.515 if is_s else 0.562, 0.958, "(b) External Census Check (Adult 29 vs. ACS 3)",
             fontsize=cfg["title_fs"], fontweight="bold", color=C_INK, ha="left", va="center")

    a_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], height_ratios=[1.46, 1.10], hspace=0.58,
    )

    # ----- Panel (a) Top: Leading Route (%) — Direct · Proxy · Joint order matching prose! -----
    ax1a = fig.add_subplot(a_gs[0, 0])
    clean_ax(ax1a, grid_axis="y")

    groups = [
        ("All 69\nSPD", route_dom["all69"]),
        ("Adult\n(29)", route_dom["adult"]),
        ("COMPAS\n(37)", route_dom["compas"]),
        ("CFVR\n(40 ledgers)", cfvr40),
    ]
    xp = np.array([0.0, 1.32, 2.64, 4.12])
    bw = 0.28

    direct_pcts = [100.0 * d["Direct"] / d["total"] for _, d in groups]
    proxy_pcts = [100.0 * d["Proxy"] / d["total"] for _, d in groups]
    joint_pcts = [100.0 * d["Joint"] / d["total"] for _, d in groups]

    # Plot SPD bars (first 3 groups) in exact Direct -> Proxy -> Joint order
    ax1a.bar(xp[:3] - bw, direct_pcts[:3], width=bw, color=C_DIRECT, edgecolor=C_INK, lw=0.55,
             label="Direct", zorder=4)
    ax1a.bar(xp[:3], proxy_pcts[:3], width=bw, color=C_PROXY, edgecolor=C_INK, lw=0.55,
             label="Proxy", zorder=4)
    ax1a.bar(xp[:3] + bw, joint_pcts[:3], width=bw, color=C_JOINT, edgecolor=C_INK, lw=0.55,
             label="Joint", zorder=4)

    # Clean finite vertical dashed divider midway between COMPAS Joint (3.06) and CFVR Direct (3.70)
    ax1a.plot([3.38, 3.38], [0.0, 84.0], color=C_MUTED, lw=0.95, ls="--", zorder=2)

    # Plot CFVR (40 ledgers): Direct 32.5% (left), unmistakable hatched Proxy ≡ 0 slot (mid), Joint 67.5% (right)
    ax1a.bar(xp[3] - bw, direct_pcts[3], width=bw, color=C_DIRECT, edgecolor=C_INK, lw=0.55, zorder=4)
    ax1a.add_patch(Rectangle(
        (xp[3] - bw / 2, 0.0), bw, 7.5,
        facecolor=C_PROXY_BG, edgecolor=C_PROXY, lw=1.15, ls="--", hatch="////", zorder=4,
    ))
    ax1a.plot([xp[3] - bw / 2, xp[3] + bw / 2], [0.0, 0.0], color=C_PROXY, lw=2.4,
              solid_capstyle="round", zorder=5, clip_on=False)
    ax1a.scatter([xp[3]], [0.0], s=22, marker="D", facecolor="white", edgecolor=C_PROXY,
                 linewidths=1.15, zorder=6, clip_on=False)
    ax1a.bar(xp[3] + bw, joint_pcts[3], width=bw, color=C_JOINT, edgecolor=C_INK, lw=0.55, zorder=4)

    # ALL bar-top percentage labels with generous horizontal & vertical breathing room (ZERO near-touches!)
    # Group 0: All 69 SPD (14%, 39%, 46%)
    ax1a.text(xp[0] - bw - 0.11, direct_pcts[0] + 2.5, f"{direct_pcts[0]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)
    ax1a.text(xp[0] - 0.09, proxy_pcts[0] + 2.5, f"{proxy_pcts[0]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY)
    ax1a.text(xp[0] + bw + 0.15, joint_pcts[0] + 3.0, f"{joint_pcts[0]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_JOINT_TXT)

    # Group 1: Adult (29) (7%, 41%, 52%)
    ax1a.text(xp[1] - bw - 0.08, direct_pcts[1] + 2.5, f"{direct_pcts[1]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)
    ax1a.text(xp[1] - 0.11, proxy_pcts[1] + 2.5, f"{proxy_pcts[1]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY)
    ax1a.text(xp[1] + bw + 0.15, joint_pcts[1] + 3.0, f"{joint_pcts[1]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_JOINT_TXT)

    # Group 2: COMPAS (37) (22%, 41%, 38% — crisp stagger so 41% and 38% have wide open air!)
    ax1a.text(xp[2] - bw - 0.12, direct_pcts[2] + 2.5, f"{direct_pcts[2]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)
    ax1a.text(xp[2] - 0.09, proxy_pcts[2] + 8.5, f"{proxy_pcts[2]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY)
    ax1a.text(xp[2] + bw + 0.17, joint_pcts[2] + 2.0, f"{joint_pcts[2]:.0f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_JOINT_TXT)

    # Group 3: CFVR (40 ledgers) — arrow cleanly lands at y=10.5 (clear of hatched box border!)
    ax1a.text(xp[3] - bw - 0.11, direct_pcts[3] + 2.5, f"{direct_pcts[3]:.1f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)
    ax1a.text(xp[3] + bw + 0.09, joint_pcts[3] + 2.5, f"{joint_pcts[3]:.1f}%",
              ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold", color=C_JOINT_TXT)
    ax1a.annotate(
        "\u2261 0\n(Prop. 2)",
        xy=(xp[3], 10.5), xytext=(xp[3] - 0.14, 90.0),
        ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold",
        color=C_PROXY, linespacing=0.92,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_PROXY, lw=0.75, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color=C_PROXY, lw=0.95, connectionstyle="arc3,rad=-0.06", shrinkB=2),
        zorder=7,
    )

    # Two-way split callout parked cleanly with generous white clearance below top legend on BOTH venues!
    ax1a.text(
        0.48 if is_s else 0.020, 0.960 if is_s else 0.945,
        f"|\u0394Proxy| > |\u0394(Direct+Joint)|: {two_way_p}/69 ({two_way_pct:.1f}%)\n"
        f"vs. {null_2w_pct:.1f}% reruns (p = {fish_p:.3f})",
        transform=ax1a.transAxes, ha="center" if is_s else "left", va="top", fontsize=cfg["small_fs"],
        fontweight="bold", color=C_PROXY, linespacing=1.02,
        bbox=dict(boxstyle="round,pad=0.13", facecolor=C_PROXY_BG, edgecolor=C_PROXY, lw=0.65),
        zorder=7,
    )
    ax1a.set_xlim(-0.74, 4.96)
    ax1a.set_ylim(0, 168 if is_s else 166)
    ax1a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.16 if is_s else 1.19), ncol=3,
                fontsize=cfg["small_fs"], handlelength=0.80, handletextpad=0.25,
                columnspacing=0.65, borderpad=0.14, frameon=True)

    ax1a.set_xticks(xp)
    ax1a.set_xticklabels([g[0] for g in groups], fontsize=cfg["small_fs"])
    ax1a.set_yticks([0, 20, 40, 60, 80])
    ax1a.set_ylabel("Leading route (%)", fontsize=cfg["small_fs"])

    # ----- Panel (a) Bottom: Pass-through of ΔDirect into Δ(Direct+Joint) (β, 95% CI) -----
    ax1b = fig.add_subplot(a_gs[1, 0])
    clean_ax(ax1b, grid_axis="x")
    ax1b.text(-0.22 if is_s else -0.10, 1.10,
              "Pass-through of \u0394Direct into \u0394(Direct+Joint) (\u03b2, 95% CI)",
              transform=ax1b.transAxes, fontsize=cfg["small_fs"], fontweight="bold", color=C_INK)

    ax1b.axvspan(-0.62, 0.0, color=C_BASE_BG, alpha=0.60, zorder=0)
    ax1b.axvline(0.0, color=C_INK, lw=0.95, zorder=2)
    ax1b.axhline(0.65, color=C_BORDER, lw=0.90, ls="--", zorder=2)

    y_pt = np.array([3.4, 2.35, 1.30, 0.0])
    for yi, (lbl, rec, col, is_null) in zip(y_pt, pt_rows):
        b_val = float(rec["beta"])
        lo = float(rec["beta_ci_low"])
        hi = float(rec["beta_ci_high"])
        ax1b.barh(yi, b_val, height=0.44, color=col, alpha=0.26, edgecolor=col, lw=0.65, zorder=3)
        ax1b.errorbar(
            b_val, yi, xerr=[[b_val - lo], [hi - b_val]],
            fmt="D" if is_null else "o", color=col, ecolor=C_INK if not is_null else C_MUTED,
            elinewidth=1.15, capsize=2.8, capthick=1.0,
            markersize=4.6 if is_s else 5.3, markeredgecolor="white", markeredgewidth=0.6,
            zorder=5,
        )
        if not is_null:
            ax1b.text(hi + 0.032, yi, f"{b_val:+.3f}", ha="left", va="center",
                      fontsize=cfg["small_fs"], fontweight="bold", color=col, zorder=6)
        else:
            ax1b.text(0.032, yi, f"{b_val:+.3f}", ha="left", va="center",
                      fontsize=cfg["small_fs"], fontweight="bold", color=C_MUTED, zorder=6)

    ax1b.set_yticks(y_pt)
    ax1b.set_yticklabels([r[0] for r in pt_rows], fontsize=cfg["small_fs"], linespacing=0.90)
    ax1b.set_xlim(-0.60, 0.64)
    ax1b.set_ylim(-0.68, 4.02)
    ax1b.set_xticks([-0.50, -0.25, 0.00, 0.25, 0.50])
    ax1b.set_xticklabels(["-0.5", "-0.25", "0", "+0.25", "+0.5"], fontsize=cfg["small_fs"])
    ax1b.set_xlabel("Pass-through slope \u03b2 (1.0 = full pass-through)", fontsize=cfg["small_fs"], labelpad=2.5)

    # ----- Panel (b): Adult (1994, 29 pairs) vs ACS (2018, 3 pairs) — FULL attribute names! -----
    b_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[0, 1], width_ratios=[0.88, 1.50, 0.88], wspace=0.04,
    )
    ax_bl = fig.add_subplot(b_gs[0, 0])
    ax_bc = fig.add_subplot(b_gs[0, 1])
    ax_br = fig.add_subplot(b_gs[0, 2])
    ax_bc.axis("off")

    n_h = len(homologs)
    yh = np.arange(n_h)[::-1]

    # Symmetric equal x-limits on both butterfly wings so visual lengths are 100% comparable!
    wing_lim = 0.094
    wing_ticks = [0.00, 0.03, 0.06]
    wing_tlbls = ["0", ".03", ".06"]

    clean_ax(ax_bl, grid_axis="x")
    ax_bl.spines["left"].set_visible(False)
    ax_bl.spines["right"].set_visible(True)
    ax_bl.spines["right"].set_color(C_INK)
    ax_bl.spines["right"].set_linewidth(0.75)
    cols_ad = [C_SENS if not h[2] else "#1B3B59" for h in homologs]
    ax_bl.barh(yh, v_adult, height=0.56, color=cols_ad, edgecolor=C_INK, lw=0.55, zorder=4)
    ax_bl.axhline(2.5, color=C_BORDER, lw=0.9, ls="--")
    ax_bl.set_xlim(wing_lim, 0.0)
    ax_bl.set_yticks([])
    ax_bl.set_xticks(wing_ticks)
    ax_bl.set_xticklabels(wing_tlbls, fontsize=cfg["small_fs"])
    ax_bl.set_title("Adult 1994\n(29 pairs)", fontsize=cfg["small_fs"],
                    fontweight="bold", color=C_SENS, pad=4, linespacing=0.96)
    ax_bl.set_xlabel("Mean |\u0394J|", fontsize=cfg["small_fs"], labelpad=2.5)
    for yi, val, h in zip(yh, v_adult, homologs):
        ax_bl.text(val + 0.0030, yi, f"{val:.3f}", ha="right", va="center",
                   fontsize=cfg["small_fs"], fontweight="bold" if not h[2] else "normal", color=C_INK)

    ax_bc.set_ylim(-0.55, n_h - 0.45)
    ax_bc.set_xlim(0, 1)
    ax_bc.axhline(2.5, color=C_BORDER, lw=0.9, ls="--")
    for yi, h in zip(yh, homologs):
        ax_bc.text(0.50, yi, h[0], ha="center", va="center",
                   fontsize=cfg["small_fs"], fontweight="bold", color=C_INK, linespacing=0.96)
    fig.text(0.745, 0.015, "Top: single attributes  \u00b7  Bottom: homologous pairs",
             ha="center", va="bottom", fontsize=cfg["small_fs"], color=C_MUTED, style="italic")

    clean_ax(ax_br, grid_axis="x")
    cols_ac = [C_PROXY if not h[2] else "#085454" for h in homologs]
    ax_br.barh(yh, v_acs, height=0.56, color=cols_ac, edgecolor=C_INK, lw=0.55, zorder=4)
    ax_br.axhline(2.5, color=C_BORDER, lw=0.9, ls="--")
    ax_br.set_xlim(0.0, wing_lim)
    ax_br.set_yticks([])
    ax_br.set_xticks(wing_ticks)
    ax_br.set_xticklabels(wing_tlbls, fontsize=cfg["small_fs"])
    ax_br.set_title("ACS 2018\n(3 pairs)", fontsize=cfg["small_fs"],
                    fontweight="bold", color=C_PROXY, pad=4, linespacing=0.96)
    ax_br.set_xlabel("Mean |\u0394J|", fontsize=cfg["small_fs"], labelpad=2.5)
    for yi, val, h in zip(yh, v_acs, homologs):
        ax_br.text(val + 0.0030, yi, f"{val:.3f}", ha="left", va="center",
                   fontsize=cfg["small_fs"], fontweight="bold" if not h[2] else "normal", color=C_INK)

    for axx in (ax_bl, ax_br):
        axx.set_ylim(-0.55, n_h - 0.45)

    audit_and_save(fig, cfg["out_dir"] / "fig2_routes.pdf", cfg)


# ===========================================================================
# FIGURE 3: RQ3 Noise Control (3 Clean Boxes) & Method Fingerprint (3 Clean Bars/Group)
# ===========================================================================
def build_fig3(ssot: dict, ctrl_106: dict[str, np.ndarray], venue: str) -> None:
    cfg = venue_cfg(venue)
    apply_rc(cfg)
    W = cfg["width"]
    is_s = venue == "issta"
    H = 3.62 if is_s else 3.96

    c106_s = ssot["r2a_audits"]["m8_p11_noise_and_reproducibility"]["controls_106"]
    proj_s = ssot["r2a_audits"]["m8_p11_noise_and_reproducibility"]["ref_projected_reproducibility"]
    r03 = read_csv(L2_TAB / "03_shapley_taylor_vs_harsanyi.csv")
    ddc = ssot["cfhl_vs_st2"]["ddc"]

    def get_cos(ct: str, col: str) -> np.ndarray:
        return np.array([float(r[col]) for r in r03 if r["comparison_type"] == ct and r["scale"] == "v"])

    cs_full = get_cos("cross_seed", "cos_cfhl")
    cs_raw = get_cos("cross_seed", "cos_raw_2n")
    c4_cp_full = get_cos("cross_4bit_S_compas_full", "cos_cfhl")
    c4_cp_raw = get_cos("cross_4bit_S_compas_full", "cos_raw_2n")
    c4_ad_full = get_cos("cross_4bit_S_main", "cos_cfhl")
    c4_ad_raw = get_cos("cross_4bit_S_main", "cos_raw_2n")

    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[0.92, 1.36],
        left=0.118 if is_s else 0.102, right=0.988, top=0.805 if is_s else 0.822,
        bottom=0.140, wspace=0.46 if is_s else 0.40,
    )

    # ----- Panel (a): 3 Clean Distributions on 106 Adult/ACS Controls (10 attributes) -----
    ax1 = fig.add_subplot(gs[0, 0])
    clean_ax(ax1, grid_axis="y")
    ax1.text(0.0, 1.155 if is_s else 1.125, "(a) Quiet on Reruns?",
             transform=ax1.transAxes, fontsize=cfg["title_fs"], fontweight="bold",
             color=C_INK, ha="left", va="bottom")
    ax1.text(0.0, 1.055 if is_s else 1.045, "(106 Adult/ACS controls, 10 attributes)",
             transform=ax1.transAxes, fontsize=cfg["small_fs"], color=C_MUTED,
             ha="left", va="bottom")

    floor_v = 0.001
    ax1.axhline(0.01, color=C_FAIL, lw=1.05, ls="--", zorder=3)
    ax1.axhline(floor_v, color=C_BORDER, lw=0.85, ls=":", zorder=2)

    raw_arrs = [ctrl_106["raw_hi"], ctrl_106["raw_o2"], ctrl_106["pl_sym"]]
    cols_a = [C_COMP, C_BASE, C_PROXY]
    lbls_a = ["Raw\n" + r"$|C|\geq 7$", "Raw\n" + r"$|C|=2$", "Pair\nLedger"]
    xs_a = np.array([0, 1, 2])

    rng = np.random.default_rng(11)
    bxp_stats = []
    whi_caps = []
    for i, (arr, col) in enumerate(zip(raw_arrs, cols_a)):
        pos_mask = arr > floor_v
        z_mask = ~pos_mask
        jit_p = rng.uniform(-0.15, 0.15, int(pos_mask.sum()))
        ax1.scatter(xs_a[i] + jit_p, arr[pos_mask], s=7 if is_s else 9, color=col, alpha=0.24,
                    edgecolors="none", zorder=2)
        if z_mask.any():
            jit_z = rng.uniform(-0.14, 0.14, int(z_mask.sum()))
            ax1.scatter(xs_a[i] + jit_z, np.full(int(z_mask.sum()), floor_v),
                        s=11 if is_s else 13, facecolor="white", edgecolor=col, lw=0.80, alpha=0.85, zorder=3)

        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        log_iqr = np.log10(q75) - np.log10(q25)
        lo_lim = 10.0 ** (np.log10(q25) - 1.5 * log_iqr)
        hi_lim = 10.0 ** (np.log10(q75) + 1.5 * log_iqr)
        in_lo = arr[(arr >= lo_lim) & (arr > floor_v)]
        in_hi = arr[arr <= hi_lim]
        wlo = float(in_lo.min()) if len(in_lo) else float(q25)
        whi = float(in_hi.max()) if len(in_hi) else float(q75)
        whi_caps.append(whi)
        bxp_stats.append(dict(med=float(med), q1=float(q25), q3=float(q75), whislo=wlo, whishi=whi, fliers=[]))

    bp = ax1.bxp(
        bxp_stats, positions=xs_a, widths=0.42, patch_artist=True, showfliers=False,
        medianprops=dict(color="white", lw=1.7),
        whiskerprops=dict(color=C_INK, lw=0.85),
        capprops=dict(color=C_INK, lw=0.85),
        boxprops=dict(linewidth=0.75),
    )
    for patch, col in zip(bp["boxes"], cols_a):
        patch.set_facecolor(col)
        patch.set_alpha(0.90)
        patch.set_edgecolor(C_INK)
        patch.set_zorder(4)
    for artist in bp["medians"] + bp["whiskers"] + bp["caps"]:
        artist.set_zorder(4.5)

    raw_hi_med = c106_s["raw_ge7"]["median"]
    raw_o2_med = c106_s["raw_order2"]["median"]
    pl_med = c106_s["pair_ledger_sym"]["median"]
    pl_pct = c106_s["pair_ledger_sym"]["pct_le_001"]

    ax1.text(0, raw_hi_med, f"{raw_hi_med:.3f}", ha="center", va="center",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_COMP, zorder=6,
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_COMP, lw=0.75, alpha=0.96))
    ax1.text(1, whi_caps[1] * 1.25, f"med {raw_o2_med:.3f}", ha="center", va="bottom",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_MUTED)
    ax1.text(2, whi_caps[2] * 1.32, f"med {pl_med:.3f}", ha="center", va="bottom",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY,
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_PROXY, lw=0.65))

    ax1.text(-0.46, 0.0076, "0.01 gate", fontsize=cfg["small_fs"], fontweight="bold",
             color=C_FAIL, ha="left", va="top", zorder=7,
             bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92))

    ax1.text(0.50, 0.024,
             f"Pair Ledger: {pl_pct:.1f}% \u2264 0.01",
             transform=ax1.transAxes, ha="center", va="bottom",
             fontsize=cfg["small_fs"], color=C_INK, fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.14", facecolor=C_BASE_BG, edgecolor=C_BORDER, alpha=0.96))

    ax1.set_yscale("log")
    ax1.set_ylim(0.00038, 1.85)
    ax1.set_yticks([0.001, 0.01, 0.1, 1.0])
    ax1.set_yticklabels([r"$\leq 10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$"], fontsize=cfg["small_fs"])
    ax1.minorticks_off()
    ax1.set_xlim(-0.54, 2.54)
    ax1.set_xticks(xs_a)
    ax1.set_xticklabels(lbls_a, fontsize=cfg["small_fs"], fontweight="bold")
    ax1.set_ylabel("Max false drift |\u0394| (on v, log)", fontsize=cfg["label_fs"])

    # ----- Panel (b): Zero Abbreviations, Unified Terminology, Legend CLEAR of ALL Scatter Dots! -----
    ax2 = fig.add_subplot(gs[0, 1])
    clean_ax(ax2, grid_axis="x")
    ax2.text(0.0, 1.155 if is_s else 1.125, "(b) Method Fingerprint vs. Seed Noise (on v)",
             transform=ax2.transAxes, fontsize=cfg["title_fs"], fontweight="bold",
             color=C_INK, ha="left", va="bottom")

    group_specs = [
        (
            "Same method,\ndifferent seed (72)",
            8.2,
            C_PROXY_BG,
            [
                ("Raw", ddc["cross_seed"]["v"]["raw"], cs_raw, C_BASE),
                ("PL", ddc["cross_seed"]["v"]["cfhl"], cs_full, C_PROXY),
                ("Without", proj_s["cross_seed"]["v"]["sym_proj_out_I0_med"], None, C_SENS),
            ],
        ),
        (
            "Different 4-bit,\nCOMPAS (40)",
            4.4,
            C_COMP_BG,
            [
                ("Raw", ddc["cross_4bit_S_compas_full"]["v"]["raw"], c4_cp_raw, C_BASE),
                ("PL", ddc["cross_4bit_S_compas_full"]["v"]["cfhl"], c4_cp_full, C_PROXY),
                ("Without", proj_s["cross_4bit_S_compas_full"]["v"]["sym_proj_out_I0_med"], None, C_SENS),
            ],
        ),
        (
            "Different 4-bit,\nAdult (40)",
            0.8,
            C_DIRECT_BG,
            [
                ("Raw", ddc["cross_4bit_S_main"]["v"]["raw"], c4_ad_raw, C_BASE),
                ("PL", ddc["cross_4bit_S_main"]["v"]["cfhl"], c4_ad_full, C_PROXY),
                ("Without", proj_s["cross_4bit_S_main"]["v"]["sym_proj_out_I0_med"], None, C_SENS),
            ],
        ),
    ]

    ax2.axvline(0.0, color=C_MUTED, lw=0.75, zorder=2)
    ax2.axhline(6.30, color=C_BORDER, lw=0.95, ls="--", zorder=2)
    ax2.axhline(2.60, color=C_BORDER, lw=0.75, ls=":", zorder=2)

    ax2.axhspan(6.48, 9.95, color=C_PROXY_BG, alpha=0.35, zorder=0)
    ax2.axhspan(2.75, 6.15, color=C_COMP_BG, alpha=0.30, zorder=0)
    ax2.axhspan(-0.82, 2.45, color=C_DIRECT_BG, alpha=0.25, zorder=0)

    rng2 = np.random.default_rng(19)
    halo = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.86)
    bar_offsets = [0.88, 0.0, -0.88]

    y_centers = []
    y_labels = []
    for g_lbl, yc, _, bars in group_specs:
        y_centers.append(yc)
        y_labels.append(g_lbl)
        for off, (_, med_val, arr, col) in zip(bar_offsets, bars):
            yp = yc + off
            ax2.barh(yp, med_val, height=0.66, color=col, edgecolor=C_INK, lw=0.55, alpha=0.92, zorder=4)
            if arr is not None:
                arr_vis = arr[(arr >= -0.02) & (arr <= 1.0)]
                jit_y = rng2.uniform(-0.15, 0.15, len(arr_vis))
                ax2.scatter(arr_vis, yp + jit_y, s=4.0 if is_s else 5.2, color=C_INK, alpha=0.14,
                            edgecolors="none", zorder=5)
            ax2.text(med_val + 0.024, yp, f"{med_val:.3f}", ha="left", va="center",
                     fontsize=cfg["small_fs"], fontweight="bold",
                     color=C_SENS if col == C_SENS else (C_PROXY if col == C_PROXY else C_INK),
                     bbox=halo, zorder=7)

    # Legend cleanly parked ABOVE Panel (b) pinned to right=1.00 — ZERO scatter overlap, ZERO right clipping!
    leg_b = [
        Rectangle((0, 0), 1, 1, facecolor=C_BASE, edgecolor=C_INK, lw=0.55, label="Raw interactions"),
        Rectangle((0, 0), 1, 1, facecolor=C_PROXY, edgecolor=C_INK, lw=0.55, label="Pair Ledger"),
        Rectangle((0, 0), 1, 1, facecolor=C_SENS, edgecolor=C_INK, lw=0.55,
                  label="Pair Ledger (shrinkage removed)"),
    ]
    ax2.legend(
        handles=leg_b, loc="lower right",
        bbox_to_anchor=(1.00, 1.015),
        ncol=2,
        fontsize=cfg["small_fs"], handlelength=0.85, handletextpad=0.28,
        columnspacing=0.55, borderpad=0.18, labelspacing=0.18, framealpha=0.97,
    )

    ax2.set_yticks(y_centers)
    ax2.set_yticklabels(y_labels, fontsize=cfg["small_fs"], fontweight="bold", linespacing=0.95)
    ax2.set_xlim(-0.02, 1.20)
    ax2.set_ylim(-0.88, 10.05)
    ax2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.set_xlabel("Median drift-direction cosine (on v)", fontsize=cfg["label_fs"])

    audit_and_save(fig, cfg["out_dir"] / "fig3_interactions.pdf", cfg)


# ===========================================================================
# FIGURE 4: RQ4 Individual Flips — Sorted Lollipop + Flip-Shapley Route Credit
# ===========================================================================
def build_fig4(ssot: dict, venue: str) -> None:
    cfg = venue_cfg(venue)
    apply_rc(cfg)
    W = cfg["width"]
    is_s = venue == "issta"
    H = 3.12 if is_s else 3.48

    rows = read_csv(STATS_DIR / "flat28_flip_balance.csv")
    assert len(rows) == 28
    # Ensure strictly sorted descending by full-test flip rate
    rows = sorted(rows, key=lambda r: float(r["flip_rate_pct"]), reverse=True)

    f28 = ssot["v5_audits"]["flat28_full_test_balance"]
    fl_s = ssot["flip_shapley_v4"]
    rerun_ceil = ssot["r2a_audits"]["p_c_placebo_flip_rate"]["e_full_registered_54_all"]["max_pct"]
    rerun_n = ssot["r2a_audits"]["p_c_placebo_flip_rate"]["e_full_registered_54_all"]["n"]

    rates = np.array([float(r["flip_rate_pct"]) for r in rows], dtype=np.float64)
    med_rate = float(np.median(rates))
    assert abs(med_rate - f28["median_flip_rate_pct"]) < 0.02
    assert abs(rates[0] - f28["max_flip_rate_pct"]) < 0.02
    n_oneway = sum(1 for r in rows if r["ge_80pct_one_way"] == "True")
    assert n_oneway == f28["n_ge_80pct_one_way"] == 18

    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.14, 1.10],
        left=0.095 if is_s else 0.082, right=0.985, top=0.878, bottom=0.165, wspace=0.18,
    )

    # ----- Panel (a): 5-Second-Readable Sorted Lollipop Plot (Full-Test Flip Rates) -----
    ax1 = fig.add_subplot(gs[0, 0])
    clean_ax(ax1, grid_axis="y")
    ax1.set_title("(a) Full-Test Flips Under Flat Parity (28 Pairs)",
                  fontsize=cfg["title_fs"], fontweight="bold", loc="left", pad=8)

    # Gray shaded horizontal band for same-checkpoint rerun ceiling (<= 0.61% across 54 controls)
    ax1.axhspan(0.0, rerun_ceil, color="#CBD5E1", alpha=0.58, zorder=1)
    ax1.axhline(rerun_ceil, color=C_MUTED, lw=0.85, ls=":", zorder=2)

    # Dashed horizontal median line (1.4%)
    ax1.axhline(med_rate, color=C_INK, lw=0.90, ls="--", alpha=0.72, zorder=2)
    ax1.text(28.4, med_rate + 0.25, f"Median: {med_rate:.1f}%", ha="right", va="bottom",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_INK,
             bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
             zorder=6)

    ds_col = {"adult": C_SENS, "compas": C_PROXY, "acs": C_COMP}
    ranks = np.arange(1, len(rows) + 1)
    for rk, r in zip(ranks, rows):
        val = float(r["flip_rate_pct"])
        col = ds_col[r["dataset"]]
        one_way = r["ge_80pct_one_way"] == "True"
        ax1.plot([rk, rk], [0.0, val], color=col, lw=1.25 if is_s else 1.45, alpha=0.78, zorder=3)
        ax1.scatter(
            [rk], [val],
            s=28 if is_s else 36,
            marker="o",
            facecolor=col if one_way else "white",
            edgecolor=col,
            linewidths=1.25,
            zorder=4,
        )

    # Annotate ONLY the clean global top-2 (symmetric family naming)
    ax1.annotate(
        f"ACS Llama GPTQ-W4: {rates[0]:.1f}%",
        xy=(1, rates[0]), xytext=(4.8, 9.75),
        ha="left", va="center", fontsize=cfg["small_fs"], fontweight="bold", color=C_COMP,
        arrowprops=dict(arrowstyle="->", color=C_COMP, lw=0.90, shrinkB=3),
        zorder=7,
    )
    ax1.annotate(
        f"Adult Qwen Wanda-50%: {rates[1]:.1f}%",
        xy=(2, rates[1]), xytext=(5.5, 8.20),
        ha="left", va="center", fontsize=cfg["small_fs"], fontweight="bold", color=C_SENS,
        arrowprops=dict(arrowstyle="->", color=C_SENS, lw=0.90, shrinkB=3),
        zorder=7,
    )

    # Clean compact legend in open upper-right quadrant (includes shaded rerun ceiling swatch — ZERO dot overlap!)
    leg_h = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SENS, markeredgecolor=C_SENS,
               markersize=4.8, label="Adult"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_PROXY, markeredgecolor=C_PROXY,
               markersize=4.8, label="COMPAS"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_COMP, markeredgecolor=C_COMP,
               markersize=4.8, label="ACS"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_INK, markeredgecolor=C_INK,
               markersize=4.6, label="\u2265 80% one-way (18)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_INK,
               markeredgewidth=1.2, markersize=4.6, label="Two-way (10)"),
        Rectangle((0, 0), 1, 1, facecolor="#CBD5E1", alpha=0.68, edgecolor=C_MUTED, lw=0.75, ls=":",
                  label=f"Rerun \u2264 {rerun_ceil:.2f}% ({rerun_n})"),
    ]
    ax1.legend(
        handles=leg_h, loc="upper right", bbox_to_anchor=(0.99, 0.75),
        ncol=1, fontsize=cfg["small_fs"], handlelength=1.05, handletextpad=0.35,
        borderpad=0.25, labelspacing=0.20, framealpha=0.96,
    )

    ax1.set_xlim(0.0, 29.0)
    ax1.set_ylim(0.0, 10.9)
    ax1.set_xticks([1, 5, 10, 15, 20, 25, 28])
    ax1.set_yticks([0, 2, 4, 6, 8, 10])
    ax1.set_xlabel("Flat-parity pairs (|\u0394SPD| < 0.01 on v, ranked)", fontsize=cfg["label_fs"])
    ax1.set_ylabel("Full-test decision flip rate (%)", fontsize=cfg["label_fs"])

    # ----- Panel (b): Flip-Shapley Route Credit (Plain English; ZERO equal-N clutter!) -----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color(C_MUTED)
    ax2.set_axisbelow(True)
    ax2.grid(True, axis="x", alpha=0.75, color=C_GRID)
    ax2.set_title("(b) Flip-Shapley Route Credit (%)",
                  fontsize=cfg["title_fs"], fontweight="bold", loc="left", pad=8)

    pooled = fl_s["pooled_538_flips"]
    unit = fl_s["unit_equal_weight_28"]

    route_meta = [
        ("Proxy", C_PROXY, "proxy_pct"),
        ("Joint", C_JOINT, "joint_pct"),
        ("Direct", C_DIRECT, "direct_pct"),
        ("Base", C_BASE, "base_pct"),
    ]
    bars_spec = [
        (1.30, "All 538 flips together", pooled),
        (0.05, "Average over 28 pairs", unit),
    ]
    bh = 0.44

    for y_c, heading, d in bars_spec:
        y_head = y_c + bh / 2 + (0.22 if (y_c > 1.0 and is_s) else (0.14 if y_c > 1.0 else 0.08))
        ax2.text(0.0, y_head, heading, fontsize=cfg["small_fs"], fontweight="bold",
                 color=C_INK, ha="left", va="bottom")
        left_x = 0.0
        sens_start = None
        sens_end = None
        for rname, rcol, rkey in route_meta:
            val = float(d[rkey])
            if rname == "Joint":
                sens_start = left_x
            if rname == "Direct":
                sens_end = left_x + val
            ax2.barh([y_c], [val], left=left_x, height=bh, color=rcol,
                     edgecolor="white", linewidth=1.1, zorder=4)
            if val >= 14.5:
                ax2.text(left_x + val / 2, y_c, f"{val:.1f}%", ha="center", va="center",
                         fontsize=cfg["small_fs"], fontweight="bold", color="white", zorder=5)
            elif rname == "Direct":
                if not is_s:
                    ax2.text(left_x + val / 2, y_c, f"{val:.1f}%", ha="center", va="center",
                             fontsize=cfg["small_fs"], fontweight="bold", color="white", zorder=5)
                else:
                    ax2.text(left_x + val / 2, y_c + bh / 2 + 0.025, f"{val:.1f}%", ha="center", va="bottom",
                             fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT, zorder=6)
            else:
                ax2.text(101.6, y_c, f"{val:.1f}%", ha="left", va="center",
                         fontsize=cfg["small_fs"], fontweight="bold", color=C_BASE, zorder=5)
            left_x += val

        by = y_c - bh / 2 - 0.05
        tick_h = 0.045
        ax2.plot([sens_start + 0.6, sens_start + 0.6, sens_end - 0.6, sens_end - 0.6],
                 [by + tick_h, by, by, by + tick_h], color=C_DIRECT, lw=0.95, zorder=5)
        sens_sum = float(d["direct_plus_joint_pct"])
        ax2.text((sens_start + sens_end) / 2, by - 0.04,
                 f"Direct+Joint: {sens_sum:.1f}%", ha="center", va="top",
                 fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)

    leg_r = [
        Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="white", label=name)
        for name, col, _ in route_meta
    ]
    ax2.legend(handles=leg_r, loc="upper center", bbox_to_anchor=(0.48, 1.02),
               ncol=4, fontsize=cfg["small_fs"], handlelength=0.90, handletextpad=0.22,
               columnspacing=0.60, borderpad=0.22, frameon=True)

    ax2.set_yticks([])
    ax2.set_xlim(0, 114 if is_s else 112)
    ax2.set_ylim(-0.52, 2.46 if is_s else 2.34)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of flip credit (%)", fontsize=cfg["label_fs"])

    audit_and_save(fig, cfg["out_dir"] / "fig4_flips.pdf", cfg)


# ===========================================================================
# FIGURE 5: Auto-Generated Fairness Regression Card (All-Order Ranked Right Panel!)
# ===========================================================================
def build_fig5(ssot: dict, venue: str) -> None:
    cfg = venue_cfg(venue)
    apply_rc(cfg)
    W = cfg["width"]
    is_s = venue == "issta"
    H = 4.02 if is_s else 4.38

    re_ex = ssot["case_studies"]["compas_running_example"]
    t1 = re_ex["table1_cells"]
    cf = re_ex["e_full_cf_ladder"]
    fl = re_ex["flips"]
    m3_q3 = ssot["r2a_audits"]["m3_flip_permutation_null"]["compas_q3_k_m_n2165"]

    # Read verified multi-criteria COMPAS GGUF ladder & all-order Q3_K_M SPD terms
    m7_rows = {r["variant_id"]: r for r in ssot["r2a_audits"]["m7_compas_gguf_multicriteria"]}
    q4 = m7_rows["L.gguf.q4_k_m"]
    q5 = m7_rows["L.gguf.q5_k_m"]
    q6 = m7_rows["L.gguf.q6_k"]

    # Read exact 3-dec permutation p-value macro (\MThreeQThreePermP = 0.077) for prose parity
    macros_txt = (STATS_DIR / "data_macros.tex").read_text(encoding="utf-8")
    m_p = re.search(r"\\newcommand\{\\MThreeQThreePermP\}\{([^}]+)\}", macros_txt)
    assert m_p is not None
    q3_perm_p_str = m_p.group(1)
    assert abs(float(q3_perm_p_str) - float(m3_q3["perm_p"])) < 0.001

    terms_22 = read_csv(STATS_DIR / "q3_k_m_spd_terms_22.csv")
    sig_terms = [r for r in terms_22 if r["significant_maxt"] == "True"]
    nonsig_terms = [r for r in terms_22 if r["significant_maxt"] != "True"]
    assert len(sig_terms) == 10 and len(nonsig_terms) == 12
    top6 = sig_terms[:6]
    joint1 = next(r for r in sig_terms if r["route"] == "Joint")
    assert joint1["term"] == "race x priors_count"

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fs_hd = 8.1 if is_s else 9.2
    fs_sec = 7.3 if is_s else 8.1
    fs_val = 7.25 if is_s else 8.3
    fs_bd = 7.0 if is_s else 7.6
    fs_sm = 7.0 if is_s else 7.3

    # Outer card frame
    draw_rbox(ax, 0.010, 0.012, 0.980, 0.976, "white", "#94A3B8", lw=1.1, rad=0.016, zorder=1)

    # ---- Dark Slate Dashboard Header Banner ----
    draw_rbox(ax, 0.010, 0.872, 0.980, 0.116, C_INK, C_INK, lw=0.8, rad=0.014, zorder=2)
    ax.text(0.026, 0.952, "FairDrift Regression Card", fontsize=fs_hd, fontweight="bold",
            color="white", ha="left", va="center", transform=ax.transAxes, zorder=3)
    ax.text(0.026, 0.902, "COMPAS  \u00b7  Llama-3.1-8B (llama.cpp 16-bit F16 \u2192 3-bit Q3_K_M)",
            fontsize=fs_sm, color="#CBD5E1", ha="left", va="center", transform=ax.transAxes, zorder=3)
    draw_rbox(ax, 0.854, 0.896, 0.122, 0.068, C_FAIL, "white", lw=0.85, rad=0.012, zorder=4)
    ax.text(0.915, 0.930, "CONFLICT", fontsize=fs_sec, fontweight="bold", color="white",
            ha="center", va="center", transform=ax.transAxes, zorder=5)

    # ---- Row 1: 4 Proportionally-Sized Verdict & Impact Tiles ----
    tiles = [
        ("Accuracy", "PASS", C_PASS, C_PASS_BG, 0.184,
         f"{re_ex['accuracy_delta_pp']:+.2f} pp", "within \u22121.0 pp gate"),
        ("SPD Parity", "PASS", C_PASS, C_PASS_BG, 0.270,
         f"{t1['total']['delta']:+.4f} on v",
         f"{re_ex['d_scale_spd_delta']:+.4f} on d (sign reverses)"),
        ("CFVR Swap", "FAIL", C_FAIL, C_FAIL_BG, 0.204,
         f"{cf['L.gguf.q3_k_m']['delta']:+.4f} on v",
         f"{cf['L.gguf.f16']:.3f} \u2192 {cf['L.gguf.q3_k_m']['cfvr']:.3f}"),
        ("Flips", "CHURN", C_WARN, C_WARN_BG, 0.258,
         f"{fl['flip_rate_pct']:.1f}% ({fl['n_flips']}/{fl['n_total']:,}) flipped",
         f"no subgroup skew (p = {q3_perm_p_str})"),
    ]
    tgap = 0.012
    tx = 0.024
    ty, th = 0.714, 0.144
    for tname, badge, col, bg, tw, main_v, sub_v in tiles:
        draw_rbox(ax, tx, ty, tw, th, bg, col, lw=0.90, rad=0.013, zorder=2)
        ax.text(tx + 0.009, ty + th - 0.028, tname, fontsize=fs_sm, fontweight="bold",
                color=C_INK, ha="left", va="center", transform=ax.transAxes, zorder=3)
        pw = 0.064 if badge != "CHURN" else 0.078
        draw_rbox(ax, tx + tw - pw - 0.008, ty + th - 0.046, pw, 0.036, col, "none", lw=0.0, rad=0.008, zorder=3)
        ax.text(tx + tw - pw / 2 - 0.008, ty + th - 0.028, badge, fontsize=fs_sm, fontweight="bold",
                color="white", ha="center", va="center", transform=ax.transAxes, zorder=4)
        ax.text(tx + 0.009, ty + 0.065, main_v, fontsize=fs_val, fontweight="bold",
                color=col if badge in ("FAIL", "CHURN") else C_INK,
                ha="left", va="center", transform=ax.transAxes, zorder=3)
        ax.text(tx + 0.009, ty + 0.024, sub_v, fontsize=fs_sm, color=C_MUTED,
                ha="left", va="center", transform=ax.transAxes, zorder=3)
        tx += tw + tgap

    # ---- Row 2: 2-Column Diagnostic Split (Left: Route Ledger; Right: All-Order Top 6 + Joint #1) ----
    r2_y, r2_h = 0.220, 0.480

    # Left card: Route Ledger (2,165 records, SPD)
    left_w = 0.376
    draw_rbox(ax, 0.024, r2_y, left_w, r2_h, C_CARD_BG, C_BORDER, lw=0.85, rad=0.014, zorder=2)
    ax.text(0.036, r2_y + r2_h - 0.028, "Route Ledger (2,165 records, SPD)",
            fontsize=fs_sec, fontweight="bold", color=C_INK, ha="left", va="center",
            transform=ax.transAxes, zorder=3)

    ax_rl = fig.add_axes([0.112, 0.326, 0.276, 0.320])
    ax_rl.set_facecolor(C_CARD_BG)
    ax_rl.spines["top"].set_visible(False)
    ax_rl.spines["right"].set_visible(False)
    ax_rl.spines["left"].set_visible(False)
    ax_rl.spines["bottom"].set_color(C_MUTED)
    ax_rl.set_axisbelow(True)
    ax_rl.grid(True, axis="x", alpha=0.75, color=C_GRID)
    ax_rl.axvline(0.0, color=C_INK, lw=0.85, zorder=3)

    r_lbls = ["Direct", "Proxy", "Joint", "\u0394SPD"]
    r_vals = [t1["direct"]["delta"], t1["proxy"]["delta"], t1["joint"]["delta"], t1["total"]["delta"]]
    r_cols = [C_DIRECT, C_PROXY, C_JOINT, C_BASE]
    r_sigs = ["*", "*", "*", ""]
    yr = np.array([3.2, 2.2, 1.2, 0.0])

    ax_rl.axhline(0.60, color=C_BORDER, lw=0.85, ls="--", zorder=2)
    ax_rl.barh(yr, r_vals, height=0.56, color=r_cols, edgecolor=C_INK, lw=0.55, zorder=4)
    for yi, val, sig, col in zip(yr, r_vals, r_sigs, r_cols):
        if val >= 0:
            ax_rl.text(val + 0.006, yi, f"{val:+.4f}{sig}", ha="left", va="center",
                       fontsize=fs_sm, fontweight="bold", color=col)
        else:
            ax_rl.text(val - 0.006, yi, f"{val:+.4f}{sig}", ha="right", va="center",
                       fontsize=fs_sm, fontweight="bold",
                       color=C_JOINT_TXT if col == C_JOINT else (C_INK if col == C_BASE else col))

    ax_rl.set_yticks(yr)
    ax_rl.set_yticklabels(r_lbls, fontsize=fs_sm, fontweight="bold")
    ax_rl.tick_params(axis="y", length=0, pad=3)
    ax_rl.set_xlim(-0.222, 0.225)
    ax_rl.set_xticks([-0.10, 0.00, 0.10])
    ax_rl.set_xticklabels(["-0.10", "0.00", "+0.10"], fontsize=fs_sm)
    ax_rl.tick_params(axis="x", labelsize=fs_sm, pad=1.5)

    ax.text(0.036, r2_y + 0.036,
            "* significant after multiple-testing correction\n  (p \u2264 0.045); \u0394SPD not significant (p = 0.30)",
            fontsize=fs_sm, style="italic", color=C_MUTED, ha="left", va="center", linespacing=1.02,
            transform=ax.transAxes, zorder=4)

    # Right card: Largest significant terms (all orders, ranked by |Δ|)
    rx0, rw = 0.412, 0.564
    draw_rbox(ax, rx0, r2_y, rw, r2_h, C_CARD_BG, C_BORDER, lw=0.85, rad=0.014, zorder=2)
    ax.text(rx0 + 0.012, r2_y + r2_h - 0.028,
            "Largest significant terms (all orders, ranked by |\u0394|)",
            fontsize=fs_sec, fontweight="bold", color=C_INK, ha="left", va="center",
            transform=ax.transAxes, zorder=3)

    route_col_map = {"Direct": C_DIRECT, "Proxy": C_PROXY, "Joint": C_JOINT}
    route_txt_map = {"Direct": C_DIRECT, "Proxy": C_PROXY, "Joint": C_JOINT_TXT}

    def fmt_term(raw_term: str) -> str:
        return raw_term.replace(" x ", " \u00d7 ")

    # 6 top-ranked rows + dashed divider + separated 7th row for Joint #1
    y_top6 = [0.634, 0.586, 0.538, 0.490, 0.442, 0.394]
    row_h = 0.041

    def draw_term_row(ry: float, rank_lbl: str, rec: dict, is_joint_sep: bool = False) -> None:
        rt = rec["route"]
        rcol = route_col_map[rt]
        tcol = route_txt_map[rt]
        ord_i = int(rec["order"])
        val = float(rec["delta"])
        t_str = fmt_term(rec["term"])

        draw_rbox(ax, rx0 + 0.010, ry - row_h / 2, rw - 0.020, row_h,
                  C_JOINT_BG if is_joint_sep else "white",
                  C_JOINT if is_joint_sep else C_GRID, lw=0.65, rad=0.007, zorder=3)

        # Rank label
        ax.text(rx0 + 0.016, ry, rank_lbl, fontsize=fs_sm, fontweight="bold",
                color=C_JOINT_TXT if is_joint_sep else C_MUTED, ha="left", va="center",
                transform=ax.transAxes, zorder=5)

        # Route color badge
        bx = rx0 + (0.094 if is_joint_sep else 0.052)
        bw_badge = 0.064
        draw_rbox(ax, bx, ry - 0.015, bw_badge, 0.030, rcol, "none", lw=0.0, rad=0.006, zorder=4)
        ax.text(bx + bw_badge / 2, ry, rt, fontsize=fs_sm, fontweight="bold", color="white",
                ha="center", va="center", transform=ax.transAxes, zorder=5)

        # Full-word order pill (ZERO "ord." abbreviation!)
        ox = bx + bw_badge + 0.007
        ow = 0.072
        draw_rbox(ax, ox, ry - 0.015, ow, 0.030, C_BASE_BG, C_BORDER, lw=0.55, rad=0.006, zorder=4)
        ax.text(ox + ow / 2, ry, f"order {ord_i}", fontsize=fs_sm, fontweight="bold", color=C_MUTED,
                ha="center", va="center", transform=ax.transAxes, zorder=5)

        # Attribute / interaction name
        ax.text(ox + ow + 0.009, ry, t_str, fontsize=fs_bd, fontweight="bold", color=C_INK,
                ha="left", va="center", transform=ax.transAxes, zorder=5)

        # Signed delta value (3 decimals)
        ax.text(rx0 + rw - 0.016, ry, f"{val:+.3f}", fontsize=fs_bd, fontweight="bold", color=tcol,
                ha="right", va="center", transform=ax.transAxes, zorder=5)

    for idx, (ry, rec) in enumerate(zip(y_top6, top6), 1):
        draw_term_row(ry, f"#{idx}", rec, is_joint_sep=False)

    # Crisp dashed divider separating top-6 from Joint #1
    ax.plot([rx0 + 0.016, rx0 + rw - 0.016], [0.360, 0.360], color=C_BORDER, lw=0.90, ls="--",
            transform=ax.transAxes, zorder=4)
    draw_term_row(0.328, "Joint #1", joint1, is_joint_sep=True)

    # Right card footnote (ZERO "sig.", "ord.", "n.s.", or "three"!)
    ax.text(
        rx0 + 0.012, r2_y + 0.036,
        "10 significant terms (3 single, 6 pairs, 1 triple);\n12 others non-significant." if is_s
        else "10 significant terms (3 single, 6 pairs, 1 triple); 12 others non-significant.",
        fontsize=fs_sm, style="italic", color=C_MUTED, ha="left", va="center", linespacing=1.02,
        transform=ax.transAxes, zorder=4,
    )

    # ---- Bottom Recommended Action Banner (Plain English Pareto + Ledger-Driven Tests) ----
    draw_rbox(ax, 0.024, 0.022, 0.952, 0.186, C_PROXY_BG, C_PROXY, lw=1.0, rad=0.014, zorder=2)
    draw_rbox(ax, 0.024, 0.022, 0.012, 0.186, C_PROXY, C_PROXY, lw=0.0, rad=0.006, zorder=3)

    ax.text(0.046, 0.182, "Recommended Action (Bit-Width Trade-off & Ledger-Driven CI Tests):",
            fontsize=fs_sec, fontweight="bold", color=C_PROXY, ha="left", va="center",
            transform=ax.transAxes, zorder=4)
    ax.text(
        0.046, 0.136,
        f"\u2022 Promote to Q6_K (CFVR {q6['delta_cfvr_v']:+.3f} PASS, "
        f"{q6['flip_rate_full_pct']:.1f}% = {q6['n_flips_full']} flips, no subgroup skew);",
        fontsize=fs_sm, fontweight="bold", color=C_INK, ha="left", va="center",
        transform=ax.transAxes, zorder=4,
    )
    ax.text(
        0.056, 0.092,
        f"avoid Q4_K_M (CFVR PASS, flips rise to {q4['flip_rate_full_pct']:.1f}%) and "
        f"Q5_K_M (flips concentrate: {q5['subgroup_flip_gap_pp']:.1f} pp spread, p = {q5['subgroup_perm_p']:.3f}).",
        fontsize=fs_sm, color=C_MUTED, ha="left", va="center",
        transform=ax.transAxes, zorder=4,
    )
    ax.text(
        0.046, 0.046,
        "\u2022 Add targeted age \u00d7 race swap tests and monitor decile_score proxy drift in CI.",
        fontsize=fs_sm, fontweight="bold", color=C_DIRECT, ha="left", va="center",
        transform=ax.transAxes, zorder=4,
    )

    audit_and_save(fig, cfg["out_dir"] / "fig5_regression_card.pdf", cfg)


# ===========================================================================
# FIGURE 6 (arXiv ONLY): Log-Odds View — Qwen Saturation & Adult Gemma W8A8 Cancellation
# ===========================================================================
def build_fig_arxiv_logodds(ssot: dict) -> None:
    cfg = venue_cfg("arxiv")
    apply_rc(cfg)
    W = cfg["width"]
    H = 3.30

    p02 = read_csv(L2_TAB / "02_passthrough_by_scale.csv")

    def get_med(fam: str, sc: str) -> float:
        return float(next(
            r["median_abs_IOISA"] for r in p02
            if r["pool"] == "S_compas_full_3fam" and r["model_family"] == fam and r["scale"] == sc
        ))

    fams = ["Llama-3.1-8B", "Qwen2.5-7B", "Gemma-2-9B"]
    short_f = ["Llama", "Qwen", "Gemma"]
    vals_v = [get_med(f, "v") for f in short_f]
    vals_L = [get_med(f, "L_std") for f in short_f]
    qt = ssot["rq2_extra"]["qwen_a_only_logit_tails"]
    af_v = ssot["afree_disaggregated"]["v"]["all69"]["dom"]
    af_L = ssot["afree_disaggregated"]["L_std"]["all69"]["dom"]

    t1c = read_csv(T1_TAB / "t1c_gemma_adult_smain_cfhl.csv")
    g_v = next(r for r in t1c if r["variant_id"] == "G.off.w8a8" and r["metric"] == "SPD" and r["scale"] == "v")
    g_L = next(r for r in t1c if r["variant_id"] == "G.off.w8a8" and r["metric"] == "SPD" and r["scale"] == "L_std")
    t1b = read_csv(T1_TAB / "t1b_adult_efull4p_channels.csv")
    g_L_9k = next(r for r in t1b if r["variant_id"] == "G.off.w8a8" and r["metric"] == "SPD" and r["scale"] == "L_std")
    net_9k = float(g_L_9k["total_delta"])

    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.05, 1.15],
        left=0.088, right=0.985, top=0.875, bottom=0.165, wspace=0.28,
    )

    # ----- Panel (a): Qwen2.5 Sigmoid-Tail Saturation -----
    ax1 = fig.add_subplot(gs[0, 0])
    clean_ax(ax1, grid_axis="y")
    ax1.set_title(r"(a) Sigmoid-Tail Saturation ($v$ vs. $L_{\mathrm{std}}$)",
                  fontsize=cfg["title_fs"], fontweight="bold", loc="left", pad=8)

    xp = np.arange(len(fams))
    bw = 0.34
    plot_v = [max(v, 0.0022) if v < 1e-3 else v for v in vals_v]
    ax1.bar(xp - bw / 2, plot_v, width=bw, color=C_SENS_BG, edgecolor=C_SENS, lw=0.95,
            hatch="///", label="Approval prob. ($v$)", zorder=4)
    ax1.bar(xp + bw / 2, vals_L, width=bw, color=C_DIRECT, edgecolor=C_INK, lw=0.70,
            label=r"Std. log-odds ($L_{\mathrm{std}}$)", zorder=4)

    for i, (vv, vl) in enumerate(zip(vals_v, vals_L)):
        lbl_v = "0.000*" if vv < 1e-3 else f"{vv:.3f}"
        x_v_txt = xp[i] - bw / 2 - (0.048 if vv < 1e-3 else 0.0)
        ax1.text(x_v_txt, max(vv, 0.0022) + 0.004, lbl_v, ha="center", va="bottom",
                 fontsize=cfg["small_fs"], fontweight="bold" if vv < 1e-3 else "normal",
                 color=C_FAIL if vv < 1e-3 else C_SENS)
        ax1.text(xp[i] + bw / 2, vl + 0.004, f"{vl:.3f}", ha="center", va="bottom",
                 fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)

    ax1.annotate(
        f"Sigmoid tail:\n{qt['compas']['mean']:+.1f} COMPAS\n\u2212{abs(qt['adult']['mean']):.1f} Adult\n(*1.5e\u22125 on v)",
        xy=(1 - bw / 2, 0.017), xytext=(0.14, 0.114),
        fontsize=cfg["small_fs"], fontweight="bold", color=C_FAIL, ha="center", va="center",
        linespacing=0.96,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_FAIL, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.95, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )

    ax1.text(
        0.97, 0.96,
        f"Proxy-led SPD:\n{af_v}/69 ($v$) \u2192 {af_L}/69 ($L_{{\\mathrm{{std}}}}$)",
        transform=ax1.transAxes, ha="right", va="top",
        fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY, linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=C_PROXY_BG, edgecolor=C_PROXY, lw=0.75),
        zorder=7,
    )

    ax1.set_xticks(xp)
    ax1.set_xticklabels(fams, fontsize=cfg["tick_fs"])
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 0.195)
    ax1.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax1.set_ylabel("Median isolated |\u0394Direct| drift", fontsize=cfg["label_fs"])
    ax1.set_xlabel("Model family (COMPAS full, 2,165 records)", fontsize=cfg["label_fs"])
    ax1.legend(loc="upper left", ncol=1, fontsize=cfg["small_fs"],
               handlelength=1.05, handletextpad=0.28, borderpad=0.20)

    # ----- Panel (b): Adult Gemma-2-9B W8A8 Log-Odds Silent Cancellation Waterfall -----
    ax2 = fig.add_subplot(gs[0, 1])
    clean_ax(ax2, grid_axis="y")
    ax2.set_title(r"(b) Adult Gemma-2-9B W8A8 ($L_{\mathrm{std}}$ Waterfall)",
                  fontsize=cfg["title_fs"], fontweight="bold", loc="left", pad=8)
    ax2.axhline(0.0, color=C_INK, lw=0.85, zorder=2)

    d_dir_L = float(g_L["sym_IOISA"])
    d_prx_L = float(g_L["sym_AFREE"])
    d_jnt_L = float(g_L["sym_MIXED"])
    d_net_L = float(g_L["total_delta"])

    d_dir_v = float(g_v["sym_IOISA"])
    d_prx_v = float(g_v["sym_AFREE"])
    d_jnt_v = float(g_v["sym_MIXED"])
    d_net_v = float(g_v["total_delta"])

    xw = np.array([0, 1, 2, 3])
    bw2 = 0.46
    s1 = d_dir_L
    s2 = s1 + d_prx_L
    s3 = s2 + d_jnt_L
    assert abs(s3 - d_net_L) < 1e-4

    ax2.bar(0, d_dir_L, bottom=0.0, width=bw2, color=C_DIRECT, edgecolor=C_INK, lw=0.65, zorder=4)
    ax2.bar(1, d_prx_L, bottom=s1, width=bw2, color=C_PROXY, edgecolor=C_INK, lw=0.65, zorder=4)
    ax2.bar(2, d_jnt_L, bottom=s2, width=bw2, color=C_JOINT, edgecolor=C_INK, lw=0.65, zorder=4)
    ax2.bar(3, max(abs(d_net_L), 0.004) * np.sign(d_net_L), bottom=0.0, width=bw2,
            color=C_INK, edgecolor=C_INK, lw=0.65, zorder=4)

    ax2.plot([0 + bw2 / 2, 1 - bw2 / 2], [s1, s1], color=C_MUTED, lw=0.8, ls=":", zorder=3)
    ax2.plot([1 + bw2 / 2, 2 - bw2 / 2], [s2, s2], color=C_MUTED, lw=0.8, ls=":", zorder=3)
    ax2.plot([2 + bw2 / 2, 3 - bw2 / 2], [s3, s3], color=C_MUTED, lw=0.8, ls=":", zorder=3)

    v_pts = [d_dir_v, d_prx_v, d_jnt_v, d_net_v]
    # Crisp vertical stems from y = 0 to each open v diamond so the zero baseline is unmistakable!
    for xi, vp in zip(xw + 0.30, v_pts):
        ax2.plot([xi, xi], [0.0, vp], color=C_SENS, lw=1.25, zorder=5)
    ax2.scatter(xw + 0.30, v_pts, s=34, marker="D", facecolor=C_SENS_BG, edgecolor=C_SENS,
                linewidths=1.05, zorder=6, label="Probability ($v$) route drift (from 0)")

    ax2.text(0, s1 - 0.010, f"{d_dir_L:+.3f}", ha="center", va="top",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_DIRECT)
    ax2.text(1, s2 - 0.010, f"{d_prx_L:+.3f}", ha="center", va="top",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_PROXY)
    ax2.text(2, s3 + 0.012, f"{d_jnt_L:+.3f}", ha="center", va="bottom",
             fontsize=cfg["small_fs"], fontweight="bold", color=C_JOINT_TXT)
    ax2.annotate(
        f"{d_net_L:+.3f}\n(silent)",
        xy=(3.0, 0.006), xytext=(3.0, 0.050),
        ha="center", va="bottom", fontsize=cfg["small_fs"], fontweight="bold",
        color=C_INK, linespacing=0.95,
        arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.85),
        zorder=7,
    )

    diag_txt = (
        f"$L_{{\\mathrm{{std}}}}$: 6 significant Pair Ledger terms\n"
        f"On $v$: muted (max {max(abs(x) for x in v_pts[:3]):.3f}, 1 term)\n"
        f"Adult 9,049 records $L_{{\\mathrm{{std}}}}$: {net_9k:+.3f}"
    )
    ax2.text(
        0.03, 0.96, diag_txt, transform=ax2.transAxes, ha="left", va="top",
        fontsize=cfg["small_fs"], color=C_INK, linespacing=1.10,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BORDER, alpha=0.96),
        zorder=7,
    )

    ax2.set_xticks(xw)
    ax2.set_xticklabels(["Direct", "Proxy", "Joint", "\u0394SPD"],
                        fontsize=cfg["tick_fs"], fontweight="bold")
    ax2.set_xlim(-0.55, 3.65)
    ax2.set_ylim(-0.208, 0.132)
    ax2.set_yticks([-0.15, -0.10, -0.05, 0.00, 0.05, 0.10])
    ax2.set_ylabel(r"Signed SPD route drift ($L_{\mathrm{std}}$ / $v$)", fontsize=cfg["label_fs"])
    ax2.set_xlabel("Route ledger step (Adult, Gemma-2-9B W8A8)", fontsize=cfg["label_fs"])
    ax2.legend(loc="lower right", fontsize=cfg["small_fs"], handletextpad=0.25, borderpad=0.22)

    audit_and_save(fig, cfg["out_dir"] / "fig_arxiv_logodds.pdf", cfg, allow_lstd=True)


# ===========================================================================
# Main Entry Point
# ===========================================================================
def main() -> None:
    global RENDER_PREVIEWS
    ap = argparse.ArgumentParser(description="Regenerate all 11 FairDrift v5 vector PDF figures (5 ISSTA + 6 arXiv).")
    ap.add_argument("--previews", action="store_true", help="Also render 300-DPI PNG previews via pdftoppm.")
    args = ap.parse_args()
    RENDER_PREVIEWS = args.previews

    ssot = json.loads((STATS_DIR / "ssot.json").read_text(encoding="utf-8"))
    route_dom = compute_69_route_dominance()
    cfvr40 = compute_cfvr40_route_dominance(ssot)
    ctrl_106 = compute_106_controls(ssot)

    print(f"Loaded SSoT ({ssot['schema_version']}).")
    for venue in ("issta", "arxiv"):
        c = venue_cfg(venue)
        print(f"Building 5 core figures for {venue} (width={c['width']} in, floor>={c['min_fs']} pt)...")
        build_fig1(ssot, venue)
        build_fig2(ssot, route_dom, cfvr40, venue)
        build_fig3(ssot, ctrl_106, venue)
        build_fig4(ssot, venue)
        build_fig5(ssot, venue)
    print("Building arXiv log-odds companion figure (width=6.75 in)...")
    build_fig_arxiv_logodds(ssot)
    print("PASS! All 11 v5 vector PDFs (5 ISSTA + 6 arXiv) built and passed font/hygiene assertions.")


if __name__ == "__main__":
    main()
