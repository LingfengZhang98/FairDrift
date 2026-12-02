# FairDrift: Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions

> **Author / Maintainer:** Lingfeng Zhang (Software Engineering Institute, East China Normal University, `lanford217@gmail.com`)  
> **Repository:** https://github.com/LingfengZhang98/FairDrift  
> **Standalone arXiv Preprint:** *Direct, Proxy, or Joint? Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions* — https://arxiv.org/abs/2612.01009 (`arXiv:2612.01009 [cs.LG]`, DOI: https://doi.org/10.48550/arXiv.2612.01009)  
> **Full 1,225-Array Raw-Logit Archive (314 MB compressed / 355 MB unpacked):** https://doi.org/10.5281/zenodo.24684488

This repository provides the official code, theorem verification suite, verified statistical Single Source of Truth (`verified_stats/ssot.json` [`fairdrift_v5_ssot_1.0`], `data_macros.tex`, 19 core verified CSVs + 1,225-array manifest = 20 CSVs, 92-entry `refs.bib` + `bibliography_audit.json`), self-contained documentation (`docs/`), Pareto **Fairness Regression Card** CLI, and standalone CPU reproduction pipeline for **FairDrift v5** (`Route Ledger`, `Pair Ledger` [code ID `cfhl`], and `Flip-Shapley`).

**Zero GPU required** to verify every theorem, run all 31 unit/theory tests, validate every finalized statistic, generate a live Pareto Fairness Regression Card from bundled real `.npz` logits, and regenerate all publication tables (**5 ISSTA + 18 arXiv = 23 tables**) and vector PDF figures (**5 ISSTA 5.48 in + 6 arXiv 6.75 in = 11 PDFs**, including `fig4_flips.pdf`) in **< 5 seconds on CPU**.

## Terminology Mapping (Paper ↔ Code)

| Paper Term (v5) | Meaning | Code Identifier |
|---|---|---|
| **Base / Direct / Proxy / Joint** | 4 disjoint coalition routes partitioning $2^N$ (`Base` = 3rd blind spot) | `EMPTY` / `IOISA` / `AFREE` / `MIXED` |
| **Route Ledger** | Exact 3-route decomposition from 4 prompts ($\emptyset, A, N \setminus A, N$) | `four_cids` / route sums |
| **Pair Ledger** | Unique route-closed noise-controlled pair projection (Theorem 1, $|\bar{A}| \ge 2$) | `cfhl` |
| **Flip-Shapley** | Exact 4-player Shapley credit on flipped records ($\varphi_r(x) \triangleq 0$ for non-flips) | `flip_shapley` |
| **Fairness Regression Card** | Release-gate differential audit + Pareto remediation card (Fig. 5 & Appendix F) | `scripts/run_regression_card.py` |

## Highlights (FairDrift v5 Verified)

- **When Fairness Oracles Disagree:** Across `44` accuracy-passing full-test pairs carrying both oracles, `SPD` and `CFVR` yield conflicting release verdicts in **`11/44` (`25.0%`)** on `v` (**`13/44`, `29.5%`** on `d`, including 3 official releases with opposite significant verdicts), driven by `4.85x` wider `SPD` CI widths and `Proxy` opposing `Direct+Joint` in **`9/11` (`81.8%`)** conflict pairs vs. **`12/33` (`36.4%`)** non-conflict (Fisher $p = 0.0141$). On `d`, `13` of `16` regressions are `CFVR` surges (median `2.8 pp` = `28` more swap-flipped people per `1,000`) plus `3` `EOD`/`PED` gaps (`1.7–2.9 pp`; `0` `SPD`).
- **Exact Game-Theoretic Decomposition:** The 4-prompt **Route Ledger** (Proposition 1) reveals `Proxy` outweighs `Direct+Joint` in **`38/69` (`55.1%`)** accepted pairs vs. `28/78` (`35.9%`) controls ($p = 0.0213$), low pass-through from sensitive-only prompts to full inputs (**$\beta = 0.104$**, 95% CI `[-0.011, +0.254]` vs. rerun controls $\beta = -0.282 \le 0$; full Adult 9,049 records: `0.081` on `v`, `0.143` on `d`), and `27/40` (`67.5%`) `Joint`-led `CFVR` ledgers (`0.0` `Proxy` identically, Proposition 2). **Theorem 1** proves the **Pair Ledger** ($|\bar{A}| \ge 2$) is the *unique* route-closed symmetric pair projection given its coordinate resolution, compressing non-empty $n=10$ noise trace by **$1,185.1\times$** ($59,048\sigma^2 \to 49.83\sigma^2$; total $1,161.8\times$ to $50.83\sigma^2$) and `Joint` variance by **$8,971.9\times$** ($512\sigma^2 \to 0.0571\sigma^2$).
- **Exact Cell-Conditional CMH Localization & Fingerprints:** Conditioning strictly on each ledger's own flag count (`cmh_stratified_enrichment.csv`) eliminates both Simpson confounders: significant task drift is reliably detected mostly in **single task attributes** (**`1.47x`**, $p = 0.0068$ on 109 ledgers; **`1.56x`**, $p = 0.00091$ on 178 incl. `PED`; **`1.38x`/`1.44x`** vs. task pairs within `Proxy`, $p \le 0.0052$, strengthening to **`1.46x`/`1.44x`** without floors; `65.3%` of raw `Proxy` $L_1$ mass lies in task pairs with `1.50x` larger SE and median `|t| = 1.20` vs. `1.72`, reflecting signal-to-noise). By contrast, **demographic combinations** (`age x race`, etc.) are **pool- and gate-dependent** (**`1.21x`**, $p = 0.0060$ default on 109; **`1.22x`**, $p = 0.0038$ on 178; **`1.40x`** full-test COMPAS; **`1.20x`** `CFVR-40`; `1.05x`, $p = 0.31$ on 109 and `1.06x`, $p = 0.23$ on 178 without the `0.01` floor; `1.13x`, $p = 0.0025$ under pure Max-$T$; `1.22x`, $p = 0.15$ n.s. on LOO-clean excluding `CFVR-Direct`). Removing uniform scaling preserves **`0.951`** cross-seed cosine (72 pairs) vs. **`0.194`** (Adult) and **`0.098`** (COMPAS) across 4-bit methods.
- **Flat-Parity Parallel One-Way Shift & Pareto Remediation:** Among `28` flat-parity pairs ($|\Delta\mathrm{SPD}| < 0.01$ on `v`), full-test flips reach median **`1.4%`** / max **`9.7%`** (`ACS Llama GPTQ-W4`: `5,646` down vs. `33` up; two-way `ACS AWQ4`: `1,639` up vs. `1,415` down) against a same-checkpoint rerun ceiling of **`<= 0.61%`** (`0.00%` `llama.cpp`), with **`18/28` pairs `>= 80%` one-way** (median `86%` dominant share, `27%` within-subgroup cancellation, `0/28` exceeding permutation null) and `51.3%` pooled `Proxy` Flip-Shapley credit. Our Fairness Regression Card selects **`Q6_K`** (`0.79%` = 17 flips, `CFVR -0.0154 PASS`, no subgroup skew) over `Q4_K_M` (`7.9%` flips) and `Q5_K_M` (`14.7 pp` subgroup spread, $p = 0.016$).

## Evaluation Tiers, Sample Sizes & Selection Rules

| Tier | Prompts per record | Records | Pairs | Metrics | Rerun controls (false alarms) | Selection / Scope Note |
|---|---|---|---|---|---|---|
| **1. Black-box audit** | 1; `CFVR`: 1 per demographic copy (8 Adult/ACS, 12 COMPAS) | Full test set (9,049 Adult; 2,165 COMPAS; 58,700 ACS) | `69`; `CFVR`: `44` | `SPD`, `EOD`, `PED`, `AOD`, `CFVR` | `0/619` (on `v`), `1/619` (on `d`; sole alarm `|Delta| = 0.0125` on full-test `CFVR`) | `44 = 22 official + 16 GGUF + 6 primary-seed Llama W4/W8` local checkpoints (`19 Adult + 25 COMPAS`); overlaps `40` `CFVR` ledgers in **`32` pairs**; paired full-test bootstrap uses `B = 2,000` (refined to `10,000` at boundary $p$-values) |
| **2. Route Ledger** | 4 (sensitive shown/hidden $\times$ task shown/hidden) | Ledger sample; plus full Adult test set (9,049 records) for `18` pairs | `69` | `SPD` | Rerun pass-through slope $\le 0$ (40 controls) | `18` accepted Adult pairs (`10` official releases, `7` GGUF checkpoints, and `1` local GPTQ-W4 checkpoint `L.gptq.w4g128.s0`) |
| **3. Pair Ledger** | $2^n$ (64 COMPAS; 1,024 Adult/ACS); `CFVR` $\times$ 8 or 12 copies | Ledger sample (500 Adult/ACS & 14 COMPAS; all 2,165 for `23` COMPAS); **`CFVR`: 500 COMPAS, 100 Adult** | `69 SPD + 40 CFVR` (`31` COMPAS, `9` Adult) | `SPD`, `CFVR` | `1/188` (`SPD`+`PED` group controls); `CFVR-Joint` `0/43` | `23` COMPAS full-test = `12 official + 7 primary GGUF + 4 primary-seed Llama W4/W8`; Adult $S_{\mathrm{cf}}$ uses **100 records** ($8 \times 1,024 = 8,192$ prompts/record) |
| **4. Individual flips** | 0 extra (flips reuse **Tier 1**; credit reuses **Tier 2**) | Flip rates: full test set; credit: ledger sample (538 flips) | `28` with $|\Delta\mathrm{SPD}| < 0.01$ on `v` | Decisions | $\le 0.61\%$ flips (54 controls; `0.00%` `llama.cpp`) | Isolates directional churn (`18/28` pairs $\ge 80\%$ one-way) that flat group parity misses |

**Primary analysis unit (`69` accuracy-passing pairs):** `55` configurations (`41` local + `14` official: `42` on Adult+COMPAS, `1` on Adult+ACS [`Llama GPTQ W3g128`], `6` Llama on all 3 datasets, `6` severe-compression Llama on Adult only; $42 \times 2 + 1 \times 2 + 6 \times 3 + 6 \times 1 = 110$ candidate pairs: `55 Adult`, `48 COMPAS`, `7 ACS`; `1` defective `G.off.fp8` `q=224` checkpoint with wrong attention-scaling constant excluded) $\to$ `96` non-collapsed $\to$ **`69`** with $\Delta\mathrm{Acc} \ge -1.0\text{ pp}$ (`29 Adult`, `37 COMPAS`, `3 ACS`; **`42 Llama-3.1-8B + 23 Qwen2.5-7B + 4 Gemma-2-9B`** across `vLLM`, `llama.cpp`, and `HF/bnb`).

## Important Note on `03_significant_coalitions.csv` (`sig_holm` vs. Max-$T$) & Zero-GPU Dilution Sensitivity

- **`03_significant_coalitions.csv` (`sig_holm` vs. Max-$T$):** In `data/derived_tables/03_significant_coalitions.csv` (retained for legacy provenance), `sig_holm` flags per-term Holm–Bonferroni significance (`p_holm <= 0.05` at `B = 400`). By contrast, **the paper's RQ3 headline counts (`109` main `SPD + CFVR` ledgers, `178` adding `PED`, and `10` significant terms for COMPAS `Q3_K_M` `SPD`) use the stricter simultaneous Westfall–Young max-$T$ 95% FWER threshold (`p_maxT <= 0.05` at `B = 2,000`)**, recorded verbatim in `verified_stats/maxt_178_clean_and_184_legacy_b2000.csv`, `verified_stats/q3_k_m_spd_terms_22.csv`, and `verified_stats/cmh_stratified_enrichment.csv`.
- **Zero-GPU Finding-3 Dilution & Gate Sensitivity (`verified_stats/proxy_dilution_check.csv`):** Removing the `|Delta J| >= 0.01` floor (**Rule B**, Max-$T$ + NF) strengthens within-`Proxy` single-task enrichment to **`1.46x` (`p_cc = 0.00015`)** on 109 ledgers (`1.50x` on 178); **Rule C** (pure Max-$T$, removing both `0.01` floor and NF) gives **`1.44x` (`p_cc = 0.00017`)** (`Proxy_1 = 1.46x`, `Proxy_2 = 0.67x`). Across unthresholded raw `Proxy` $L_1$ mass on the 69 `SPD` ledgers, **`65.3%`** lies in `Proxy_2` (`70%` of `Proxy` coordinates) vs. `34.7%` in `Proxy_1`, with overall medians `0.0081` vs. `0.0089` (COMPAS pairs slightly larger: median `0.0180` vs. `0.0123`, mean `0.0455` vs. `0.0417`; Adult+ACS mean `0.0174` vs. `0.0164`), while pairs carry **`1.50x` larger SE overall** (`1.88x` COMPAS, `1.66x` Adult+ACS; median `|t| = 1.72` vs. `1.20`) — so singletons' higher flagging rate reflects signal-to-noise (significant task drift is reliably detected mostly in single task attributes). By contrast, demographic combinations (`Direct_23`) are **pool- and gate-dependent**: `1.21x` (`p = 0.0060`) default on 109, **`1.05x` (`p = 0.31`)** on 109 and **`1.06x` (`p = 0.23`)** on 178 without the `0.01` floor (Rule B), **`1.13x` (`p = 0.0025`)** under pure Max-$T$ (Rule C), and `1.22x` (`p = 0.153`, n.s.) in `109 LOO-Clean` (excluding `CFVR-Direct`, where all 40 `CFVR` ledgers retain only `Joint` with $O = E = 145, V = 0$, making `LOO-Clean Direct` identical to `SPD 69 Direct`).

## Quick Start (CPU Only, < 5 Seconds)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify SHA-256 cryptographic checksums directly
shasum -a 256 -c SHA256SUMS.txt

# 2. One-command end-to-end verification (checksums, anonymity, tests, SSoT, 23 tables, 11 PDFs, live card)
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_artifact.py

# 3. Generate a live Pareto Fairness Regression Card (default: COMPAS Q3_K_M, or any of the 69 accepted pairs)
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/run_regression_card.py --live-npz
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/run_regression_card.py --pair adult:L.off.gptq4
```

## Documentation (`docs/`) & Reference Outputs (`outputs_reference/`)

- `docs/PROOFS_AND_DERIVATIONS.md` — Complete proofs matching Appendices A & B verbatim (`f_M(\omega, S)`, `\mathbf{F}_M`, `\Delta f_\emptyset`, `\omega \in \mathcal{U}`, `z \in Z`, `u_M(S)`, `V(\cdot)`), Theorem 1 axiomatic uniqueness, Flip-Shapley non-flip gating, and $O(n^2)$ / permutation scaling.
- `docs/STATISTICAL_PROTOCOL_AND_MCAR.md` — Westfall–Young max-$T$ ($B = 2,000$), `03_significant_coalitions.csv` (`sig_holm` vs. max-$T$), exact CMH stratification (`109` / `178` / `LOO-clean`), `1/188` group reruns, $S_{\mathrm{cf}}$ (`100` Adult / `500` COMPAS) `8/43 -> 0/43` diagnostic (`0/43` `CFVR-Joint` LOO), flat-parity one-way shift balance (`18/28`), `$96 - 2 + 1 = 95$` reconciliation, and exploratory MCAR (matches Appendix C).
- `docs/PROMPTS_AND_REGISTRY.md` — Verbatim `T1/T2/T3` templates, readable mappings, 55-config registry, Gemma FP8 (`q = 224 -> 256`) & AWQ audits (matches Appendix D).
- `docs/FULL_TABLES_AND_REGRESSION_CARD.md` — Supplementary Tables S1–S11 & expanded COMPAS `Q3_K_M` Pareto Fairness Regression Card (matches Appendices E & F).
- `refs.bib` & `bibliography_audit.json` — Complete verified 92-entry bibliography & audit log.
- `outputs_reference/{issta_tables,arxiv_tables}` — All 5 ISSTA `.tex` tables and 18 arXiv `.tex` tables (4 main + 14 appendix).
- `outputs_reference/{issta_figures,arxiv_figures}` — All 5 ISSTA vector PDFs and 6 arXiv vector PDFs (`fig1_story.pdf` .. `fig5_regression_card.pdf` incl. `fig4_flips.pdf` + `fig_arxiv_logodds.pdf`).

## Full 1,225-Array Raw Logit Archive (`--kits-root`)

All 1,225 raw logit `.npz` arrays (355 MB total across 1,202 completed GPU runs) are cryptographically indexed in `verified_stats/raw_npz_sha256_manifest.csv`. After unpacking the external archive to `<KITS_ROOT>` (or setting `FAIRDRIFT_KITS_ROOT`), rebuild `ssot.json`, all 19 verified CSVs, and `data_macros.tex` from scratch on CPU via:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/compute_verified_ssot.py \
    --kits-root /path/to/unpacked_raw_kits \
    --out-dir outputs_reproduced
```

## Citation

```bibtex
@misc{fairdrift2026,
  title         = {Direct, Proxy, or Joint? Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions},
  author        = {Lingfeng Zhang},
  year          = {2026},
  eprint        = {2612.01009},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.01009},
  note          = {Code: https://github.com/LingfengZhang98/FairDrift; Raw-Logit Archive: https://doi.org/10.5281/zenodo.24684488}
}
```

## License

MIT License for source code; CC-BY 4.0 for verified derived tables, documentation, and manifests (see `LICENSE`).
