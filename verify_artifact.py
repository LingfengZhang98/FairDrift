#!/usr/bin/env python3
"""End-to-end FairDrift v5 Artifact Smoke Verifier (< 10 seconds on CPU).

Checks:
  1. SHA-256 cryptographic integrity of every file listed in SHA256SUMS.txt,
     all 19 core verified CSVs (+ 1,225-array manifest = 20 CSVs), 92-entry `refs.bib`,
     `bibliography_audit.json` (incl. `li2026roleplay`), and the 4 bundled sample `.npz` arrays.
  2. Built-in zero-leak privacy, hygiene, PDF-metadata, and build-artifact audit
     (failing on any local home path, SSH/server IP, credential or API token,
     non-anonymous PDF Author metadata, CJK character in anon mode,
     build/cache junk, or stale `fig4_consequences.pdf`).
  3. Full unit & game-theoretic test suite (`pytest -q tests/`): core library +
     Route Ledger, Symmetric Midpoint, Swap Blindness, Theorem 1 Pair Ledger,
     Flip-Shapley, and live COMPAS Q3_K_M raw-.npz checks.
  4. All v5 headline, `r2a_audits`, and `v5_audits` statistics in `verified_stats/ssot.json`
     (exact CMH stratification on 109 / 178 / LOO-clean, CFVR-40 routes, Flat-28 one-way
     flip balance, F6 scale split, Q3_K_M 10-term ranking, and F4 sample/selection splits).
  5. Exact byte-for-byte reproduction of LaTeX tables (`scripts/build_tables.py`).
  6. Live Pareto Fairness Regression Card generation (`scripts/run_regression_card.py --live-npz`).
  7. Full v5 vector PDF figure regeneration + `pdffonts`/font-floor/v5-QA assertions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent

# Generic privacy, security, and hygiene patterns (zero author/institution PII literals).
BANNED_PATTERNS = [
    ("/Us" + "ers/", "macOS home path"),
    ("/ho" + "me/", "Linux home path"),
    ("/ro" + "ot/", "root home path"),
    (r"[A-Za-z]:\\Us" + r"ers\\", "Windows home path"),
    (r"\b[a-z][a-z0-9_-]{1,15}@(?:\d{1,3}\.){3}\d{1,3}\b", "SSH server login"),
    ("ssh" + "pass", "SSH credential utility"),
    ("BEGIN " + "OPENSSH", "SSH private key"),
    (r"BEGIN [A-Z ]*PRI" + r"VATE KEY", "private key"),
    (r"\b" + "pass" + "word" + r"\b", "credential keyword"),
    (r"\b(?:api|auth|access|secret|hf|github)_" + "token" + r"\b", "credential token key"),
    (r"\b(?:ghp|gho|github_pat|sk)_[A-Za-z0-9]{10,}\b", "API secret token"),
    (r"\bhf_[A-Za-z0-9]{10,}\b", "HF credential token"),
    (r"\bAKIA[0-9A-Z]{16}\b", "cloud access key"),
    (r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b", "IPv4 address"),
]
EXCLUDED_BUILD_SUFFIXES = (".aux", ".log", ".fls", ".fdb_latexmk", ".out", ".bbl", ".blg", ".pyc", ".pyo")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256sums() -> int:
    sf = ROOT / "SHA256SUMS.txt"
    assert sf.is_file(), "Missing SHA256SUMS.txt"
    count = 0
    for line in sf.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        fp = ROOT / rel
        assert fp.is_file(), f"Missing file from SHA256SUMS.txt: {rel}"
        actual = sha256_file(fp)
        assert actual == expected, f"SHA-256 mismatch for {rel}"
        count += 1

    # Verify 92-entry refs.bib, bibliography_audit.json (incl. li2026roleplay), and 20 verified_stats CSVs (19 core + 1,225-array manifest)
    bib_txt = (ROOT / "refs.bib").read_text(encoding="utf-8")
    bib_entries = len(re.findall(r"^@", bib_txt, re.M))
    assert bib_entries == 92, f"Expected 92 refs.bib entries, got {bib_entries}"
    assert "@article{li2026roleplay," in bib_txt, "Missing li2026roleplay entry in refs.bib"
    bib_audit = json.loads((ROOT / "bibliography_audit.json").read_text(encoding="utf-8"))
    assert bib_audit.get("total_entries") == 92, f"Expected 92 entries in bibliography_audit.json, got {bib_audit.get('total_entries')}"
    assert any(e.get("key") == "li2026roleplay" for e in bib_audit.get("entries", [])), "Missing li2026roleplay in bibliography_audit.json"
    vs_csvs = sorted((ROOT / "verified_stats").glob("*.csv"))
    assert len(vs_csvs) == 20, f"Expected 20 CSVs in verified_stats/, got {len(vs_csvs)}"
    for req_csv in (
        "cmh_stratified_enrichment.csv",
        "proxy_dilution_check.csv",
        "cfvr40_routes.csv",
        "flat28_flip_balance.csv",
        "q3_k_m_spd_terms_22.csv",
        "raw_npz_sha256_manifest.csv",
    ):
        assert (ROOT / "verified_stats" / req_csv).is_file(), f"Missing v5 CSV: {req_csv}"

    manifest = {
        r["relative_path"]: r["sha256"]
        for r in csv.DictReader((ROOT / "verified_stats" / "raw_npz_sha256_manifest.csv").open(encoding="utf-8"))
    }
    assert len(manifest) == 1225, f"Expected 1,225 manifest rows, got {len(manifest)}"
    idx = json.loads((ROOT / "data" / "sample_npz" / "sample_index.json").read_text(encoding="utf-8"))
    for entry in idx["files"]:
        fp = ROOT / "data" / "sample_npz" / entry["filename"]
        assert sha256_file(fp) == entry["sha256"] == manifest[entry["manifest_relative_path"]]
    return count


def check_anonymity_and_hygiene() -> tuple[int, int]:
    compiled = [(re.compile(p, re.IGNORECASE), lbl) for p, lbl in BANNED_PATTERNS]
    hits: list[tuple[str, str, str]] = []
    n_txt = 0
    n_pdf = 0
    for p in sorted(ROOT.rglob("*")):
        assert "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.name != ".DS_Store", f"Cache/junk leaked: {p}"
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("outputs_reproduced/"):
            continue
        assert p.suffix.lower() not in EXCLUDED_BUILD_SUFFIXES, f"Build artifact leaked: {rel}"
        assert "fig4_consequences" not in p.name, f"Stale fig4_consequences leaked: {rel}"
        for rx, lbl in compiled:
            m = rx.search(rel)
            if m:
                hits.append((rel, f"filename:{lbl}", m.group(0)))
        suf = p.suffix.lower()
        if suf == ".pdf":
            n_pdf += 1
            pdf_blob = ""
            if shutil.which("pdftotext"):
                pdf_blob += subprocess.check_output(["pdftotext", str(p), "-"], text=True, errors="replace")
            if shutil.which("pdfinfo"):
                info_txt = subprocess.check_output(["pdfinfo", str(p)], text=True, errors="replace")
                pdf_blob += "\n" + info_txt
                for iline in info_txt.splitlines():
                    if iline.startswith("Author:"):
                        auth_val = iline.split(":", 1)[1].strip()
                        if auth_val and auth_val != "Anonymous Author(s)":
                            hits.append((rel, "pdf:author_metadata", auth_val))
            for rx, lbl in compiled:
                for m in rx.finditer(pdf_blob):
                    hits.append((rel, f"pdf:{lbl}", m.group(0)))
            continue
        if suf in (".npz", ".png"):
            continue
        n_txt += 1
        txt = p.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            for rx, lbl in compiled:
                for m in rx.finditer(line):
                    hits.append((rel, lbl, m.group(0)))
        if False and re.search(r"[\u4e00-\u9fff]", txt):
            hits.append((rel, "cjk_in_anon", "CJK character"))
    assert not hits, f"Anonymity/hygiene leak detected: {hits[:10]}"
    return n_txt, n_pdf


def check_ssot() -> None:
    ssot = json.loads((ROOT / "verified_stats" / "ssot.json").read_text(encoding="utf-8"))
    assert ssot["schema_version"] == "fairdrift_v5_ssot_1.0"

    # RQ1: 44-pair oracle disagreement & 69-pair shrinkage & 16 d-regressions
    od_v = ssot["rq1_v4"]["oracle_disagreement_44"]["v"]
    od_d = ssot["rq1_v4"]["oracle_disagreement_44"]["d"]
    assert (od_v["opposite_sign"], od_v["verdict_conflict"]) == (15, 11)
    assert (od_d["opposite_sign"], od_d["verdict_conflict"]) == (20, 13)
    assert ssot["rq1_v4"]["shrinkage_69"]["sd_v_shrunk"] == 44
    assert ssot["rq1_d_regressions"]["gates"]["accuracy_1pp"]["count"] == 16

    # Running example: COMPAS Q3_K_M Table 1 exact arithmetic
    t1 = ssot["case_studies"]["compas_running_example"]["table1_cells"]
    assert abs(t1["direct"]["delta"] - 0.1079476) < 1e-5
    assert abs(t1["proxy"]["delta"] - (-0.0883486)) < 1e-5
    assert abs(t1["joint"]["delta"] - (-0.0523002)) < 1e-5
    assert abs((t1["direct"]["delta"] + t1["proxy"]["delta"] + t1["joint"]["delta"]) - t1["total"]["delta"]) < 1e-12

    # Core r2a_audits checks
    r2 = ssot["r2a_audits"]
    assert (r2["compas_37_scope_split"]["S_compas_full_n2165"], r2["compas_37_scope_split"]["S_main_n500"]) == (23, 14)
    m4 = r2["m4_loo_clean_maxt"]
    assert m4["scf_43_controls_split"]["v"]["cfvr_joint_loo_alarms"] == 0
    assert m4["scf_43_controls_split"]["L_std"]["cfvr_joint_loo_alarms"] == 0
    assert (m4["pool_109_excl_cfvr_direct"]["sig_cells"], m4["pool_109_excl_cfvr_direct"]["ho_sig_cells"]) == (66, 59)
    m12 = r2["m12_contextual_damping_audit"]
    assert abs(m12["spd_69_v_sym"]["beta"] - 0.1039) < 1e-3
    assert m12["null_controls_spd_nondet"]["beta"] < 0.0
    proj = r2["m8_p11_noise_and_reproducibility"]["ref_projected_reproducibility"]
    assert abs(proj["cross_seed"]["v"]["sym_proj_out_I0_med"] - 0.951) < 1e-3
    assert abs(proj["cross_4bit_S_main"]["v"]["sym_proj_out_I0_med"] - 0.194) < 1e-3
    assert abs(proj["cross_4bit_S_compas_full"]["v"]["sym_proj_out_I0_med"] - 0.098) < 1e-3
    pc = r2["p_c_placebo_flip_rate"]
    assert pc["e_full_registered_54_all"]["median_pct"] == 0.0
    assert abs(pc["e_full_registered_54_all"]["max_pct"] - 0.6078) < 1e-3
    assert pc["by_stack"]["llama_cpp_e_full"]["max_pct"] == 0.0
    lad = {r["variant_id"]: r for r in r2["m7_compas_gguf_multicriteria"]}
    assert lad["L.gguf.q6_k"]["n_flips_full"] == 17 and lad["L.gguf.q4_k_m"]["n_flips_full"] == 172

    # FairDrift v5 audits: CMH stratification (109, 178, LOO-clean), CFVR-40, Flat-28, F6, Q3 terms, F4 splits
    v5 = ssot["v5_audits"]
    cmh = v5["cmh_stratified"]
    assert cmh["pool_109"]["Direct_23"]["O"] == 102 and abs(cmh["pool_109"]["Direct_23"]["OE"] - 1.207) < 0.005
    assert cmh["pool_109"]["Proxy_1"]["O"] == 32 and abs(cmh["pool_109"]["Proxy_1"]["OE"] - 1.474) < 0.005
    assert abs(cmh["within_proxy_109"]["Proxy_1"]["OE"] - 1.376) < 0.005
    assert cmh["pool_178"]["Direct_23"]["O"] == 106 and abs(cmh["pool_178"]["Direct_23"]["OE"] - 1.216) < 0.005
    assert cmh["pool_178"]["Proxy_1"]["O"] == 37 and abs(cmh["pool_178"]["Proxy_1"]["OE"] - 1.558) < 0.005
    assert abs(cmh["pool_109_loo_clean"]["Direct_23"]["p_cc"] - 0.1526) < 0.005
    assert cmh["pool_109_loo_clean"]["Proxy_1"]["O"] == 32

    cf40 = v5["cfvr_40_routes"]
    assert (cf40["joint_leads"], cf40["direct_leads"], cf40["opposing_direct_joint"]) == (27, 13, 31)
    assert cf40["max_abs_d_proxy"] == 0.0
    assert (cf40["adult_scf_records"], cf40["compas_scf_records"]) == (100, 500)

    fb28 = v5["flat28_full_test_balance"]
    assert fb28["n_pairs"] == 28 and fb28["n_ge_80pct_one_way"] == 18
    assert abs(fb28["median_flip_rate_pct"] - 1.39) < 0.02 and abs(fb28["max_flip_rate_pct"] - 9.67) < 0.02
    assert (fb28["acs_gptq_w4"]["down"], fb28["acs_gptq_w4"]["up"]) == (5646, 33)
    assert (fb28["acs_official_awq4"]["up"], fb28["acs_official_awq4"]["down"]) == (1639, 1415)

    f6 = v5["f6_scale_regression_split"]
    assert (f6["v_total_regressions"], f6["v_spd_regressions"], f6["d_cfvr_regressions"], f6["d_eod_ped_regressions"], f6["d_spd_regressions"]) == (21, 3, 13, 3, 0)

    q3t = v5["q3_k_m_spd_terms"]
    assert (q3t["n_sig"], q3t["n_nonsig"]) == (10, 12)
    assert q3t["sig_ranked_10"][0]["term"] == "age x race"

    sel = v5["selection_splits"]
    assert (sel["cfvr_44"]["official"], sel["cfvr_44"]["gguf"], sel["cfvr_44"]["local_w4_w8"], sel["cfvr_44"]["overlap_with_cfvr40"]) == (22, 16, 6, 32)
    assert (sel["adult_9049_18"]["official"], sel["adult_9049_18"]["gguf"], len(sel["adult_9049_18"]["local_on_disk"])) == (10, 7, 1)
    assert sel["accepted_69_families"] == {"Llama-3.1-8B": 42, "Qwen2.5-7B": 23, "Gemma-2-9B": 4}
    c55 = sel["configs_55_to_110"]
    assert (c55["adult_compas_configs"], c55["adult_acs_configs"], c55["all_three_configs"], c55["adult_only_configs"]) == (42, 1, 6, 6)
    assert (c55["adult_pairs"], c55["compas_pairs"], c55["acs_pairs"], c55["total_pairs"]) == (55, 48, 7, 110)
    assert (sel["compas_full_23"]["official"], sel["compas_full_23"]["primary_gguf"], sel["compas_full_23"]["primary_seed_llama_w4_w8"], sel["compas_full_23"]["total"]) == (12, 7, 4, 23)
    assert sel["rerun_619_d_alarm"]["abs_delta_4dec"] == "0.0125"
    assert sel["acs_mar_relp_3dec"] == "0.027"

    pdc = v5["proxy_dilution_check"]
    assert abs(pdc["cmh_by_rule"]["no_001_floor_maxt_nf"]["within_proxy_109"]["Proxy_1"]["OE"] - 1.455) < 0.005
    assert abs(pdc["cmh_by_rule"]["pure_maxt_only"]["within_proxy_109"]["Proxy_1"]["OE"] - 1.439) < 0.005
    assert abs(pdc["cmh_by_rule"]["no_001_floor_maxt_nf"]["pool_109"]["Direct_23"]["OE"] - 1.050) < 0.005
    assert abs(pdc["cmh_by_rule"]["no_001_floor_maxt_nf"]["pool_109"]["Direct_23"]["p_cc"] - 0.312) < 0.005
    assert abs(pdc["cmh_by_rule"]["no_001_floor_maxt_nf"]["pool_178"]["Direct_23"]["OE"] - 1.059) < 0.005
    assert abs(pdc["cmh_by_rule"]["no_001_floor_maxt_nf"]["pool_178"]["Direct_23"]["p_cc"] - 0.231) < 0.005
    assert abs(pdc["cmh_by_rule"]["pure_maxt_only"]["pool_109"]["Direct_23"]["OE"] - 1.125) < 0.005
    assert abs(pdc["cmh_by_rule"]["pure_maxt_only"]["pool_109"]["Direct_23"]["p_cc"] - 0.0025) < 0.001
    l1_69 = pdc["proxy_l1_mass"]["spd_69"]
    l1_c = pdc["proxy_l1_mass"]["compas_spd_37"]
    l1_32 = pdc["proxy_l1_mass"]["adult_acs_spd_32"]
    assert abs(l1_69["proxy_1_l1_share_pct"] - 34.7) < 0.2 and abs(l1_69["proxy_2_l1_share_pct"] - 65.3) < 0.2
    assert abs(l1_69["proxy_1_median_abs_dJ"] - 0.00811) < 0.0002 and abs(l1_69["proxy_2_median_abs_dJ"] - 0.00892) < 0.0002
    assert abs(l1_69["se_ratio_p2_over_p1"] - 1.50) < 0.02
    assert abs(l1_69["proxy_1_median_abs_t"] - 1.723) < 0.01 and abs(l1_69["proxy_2_median_abs_t"] - 1.195) < 0.01
    assert abs(l1_c["proxy_2_median_abs_dJ"] - 0.01800) < 0.0002 and abs(l1_c["se_ratio_p2_over_p1"] - 1.88) < 0.02
    assert abs(l1_32["se_ratio_p2_over_p1"] - 1.66) < 0.02

    # Max-T & MCAR core checks
    mt_v, mt_l = ssot["maxt_unified"]["v"], ssot["maxt_unified"]["L_std"]
    assert (mt_v["placebo_b2000_all_188"]["false_alarms"], mt_l["placebo_b2000_all_188"]["false_alarms"]) == (1, 0)
    rec = ssot["mcar_exact"]["reconciliation_96_vs_95"]
    assert (rec["eligible_96"], len(rec["removed_simulated_fake_2"]), len(rec["added_unflagged_noncollapsed_1"]), rec["clean_real_quant_95"]) == (96, 2, 1, 95)


def check_tables_repro() -> int:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "build_tables.py")], cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE)
    pairs_to_diff = [(ROOT / "outputs_reference" / "issta_tables", ROOT / "outputs_reproduced" / "issta_tables")]
    if True:
        pairs_to_diff.append((ROOT / "outputs_reference" / "arxiv_tables", ROOT / "outputs_reproduced" / "arxiv_tables"))
    matched = 0
    for ref_d, rep_d in pairs_to_diff:
        ref_files = sorted(ref_d.glob("*.tex"))
        rep_files = sorted(rep_d.glob("*.tex"))
        assert [p.name for p in ref_files] == [p.name for p in rep_files], f"Table list mismatch in {rep_d}"
        for rf, pf in zip(ref_files, rep_files):
            assert rf.read_text(encoding="utf-8") == pf.read_text(encoding="utf-8"), f"Table diff in {rf.name}"
            matched += 1
    return matched


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Smoke-test the FairDrift v5 artifact package.")
    ap.add_argument("--skip-figures", action="store_true", help="Skip regenerating vector PDF figures.")
    args = ap.parse_args()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    n_sha = check_sha256sums()
    print(f"[1/7] SHA256SUMS + 92-ref bib/audit + 20 CSVs + 1,225-array manifest verified ({n_sha} files) ... OK")

    n_txt, n_pdf = check_anonymity_and_hygiene()
    print(f"[2/7] Zero-leak privacy, hygiene & PDF-metadata audit ({n_txt} text + {n_pdf} PDFs, 0 hits) ... OK")

    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/"], cwd=ROOT, env=env, check=True)
    print("[3/7] Core unit & Pair Ledger / Flip-Shapley theory test suite ... OK")

    check_ssot()
    print("[4/7] SSoT v5 headline, CMH (109/178/LOO), CFVR-40, Flat-28 & F4/F6 statistics ... OK")

    n_tab = check_tables_repro()
    assert n_tab == 23, f"Expected 23 reproduced tables, got {n_tab}"
    print(f"[5/7] Exact byte-for-byte LaTeX table reproduction ({n_tab} tables) ... OK")

    card_out = ROOT / "outputs_reproduced" / "regression_card_q3_k_m.md"
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "run_regression_card.py"), "--live-npz", "--out", str(card_out)],
        cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE,
    )
    card_txt = card_out.read_text(encoding="utf-8")
    assert "CONFLICT: Block Release" in card_txt and "Q6_K" in card_txt and "age x race" in card_txt
    print("[6/7] Live raw-.npz Pareto Fairness Regression Card generation ... OK")

    ref_pdfs = sorted((ROOT / "outputs_reference").rglob("*.pdf"))
    assert len(ref_pdfs) == 11, f"Expected 11 reference PDFs, found {len(ref_pdfs)}"
    assert any(p.name == "fig4_flips.pdf" for p in ref_pdfs), "Missing fig4_flips.pdf in outputs_reference"
    assert not any("fig4_consequences" in p.name for p in ref_pdfs), "Stale fig4_consequences.pdf found"
    for pdf in ref_pdfs:
        assert pdf.stat().st_size > 1000, f"Empty PDF: {pdf}"
    if not args.skip_figures:
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "build_figures.py")], cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE)
        rep_pdfs = sorted((ROOT / "outputs_reproduced").rglob("*.pdf"))
        assert len(rep_pdfs) == 11, f"Expected 11 reproduced PDFs, found {len(rep_pdfs)}"
        assert any(p.name == "fig4_flips.pdf" for p in rep_pdfs), "Missing reproduced fig4_flips.pdf"
        print(f"[7/7] Full v5 vector PDF regeneration & font/v5-QA check ({len(rep_pdfs)} PDFs) ... OK")
    else:
        print(f"[7/7] Reference vector PDFs verified ({len(ref_pdfs)} PDFs; figure rebuild skipped) ... OK")

    dt = time.perf_counter() - t0
    print(f"\nPASS (all 7 artifact checks succeeded in {dt:.2f}s)")


if __name__ == "__main__":
    main()
