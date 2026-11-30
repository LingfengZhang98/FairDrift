# FairDrift v5: Statistical Protocol, CMH Stratification, Rerun Calibration, and Exploratory MCAR

This document specifies our Westfall–Young max-$T$ 95% FWER procedure, same-checkpoint rerun control calibration, the $S_{\mathrm{cf}}$ `Direct` shared-prompt diagnostic (`8 Adult / 12 COMPAS` prompts on `100 Adult / 500 COMPAS` records) and out-of-sample LOO-clean subset (`CFVR-Joint` `0/43`), **exact cell-conditional hypergeometric Cochran–Mantel–Haenszel (CMH) stratification** across the 109-ledger, 178-ledger, and LOO-clean pools (`verified_stats/cmh_stratified_enrichment.csv`), the **legacy `sig_holm` vs. max-$T$ distinction** in `data/derived_tables/03_significant_coalitions.csv`, all Tier 1–4 sample/selection rules, the 44-pair oracle bridge and scale-specific regression breakdown, flat-parity one-way shift balance (`verified_stats/flat28_flip_balance.csv`), and exploratory split-half MCAR (`95` vs. `69`).

---

## 1. Westfall–Young Max-$T$ 95% FWER Simultaneous Inference

To test all $K - 1$ non-empty Pair Ledger coordinates $J_k$ within a model pair $(M_0, M_1)$ and metric $m$ simultaneously at family-wise error rate $\alpha = 0.05$:
1. **Paired Stratified / Clustered Bootstrap ($B = 2,000$):** Group metrics (`SPD`, `PED`, `EOD`, `AOD`) use paired resamples stratified by intersectional $(z, Y)$ cells; `CFVR` resamples original individuals $x \in X_{\mathrm{cf}}$ as complete clusters carrying all $|Z|$ sensitive-swap copies. Inside every bootstrap draw $b \in \{1, \dots, B\}$, each model's extreme subgroups $(z_M^+, z_M^-)$ (or extreme swap copies) are **re-selected** before computing $\mathbf{J}^{*(b)} = \mathbf{P}_{\mathrm{Pair}}\mathbf{D}^{\mathrm{beh}, *(b)}$.
2. **Studentized Max-$T$ Critical Value:**
   $$\widehat{\mathrm{SE}}_k = \mathrm{SD}_b(J_k^{*(b)}), \qquad T_{\max}^{*(b)} = \max_{k : \widehat{\mathrm{SE}}_k > 0} \frac{|J_k^{*(b)} - \hat{J}_k|}{\widehat{\mathrm{SE}}_k}, \qquad q_{0.95} = \mathrm{Quantile}_{0.95}\!\bigl(\{T_{\max}^{*(b)}\}_{b=1}^B\bigr).$$
3. **Three-Part Significance Gate:** Coordinate $k$ is flagged iff (i) its standardized drift $|\hat{J}_k| / \widehat{\mathrm{SE}}_k > q_{0.95}$ (equivalently $|\hat{J}_k| > q_{0.95} \cdot \widehat{\mathrm{SE}}_k$), (ii) $|\hat{J}_k| > \mathrm{NF}_k$ (same-stack rerun-control coordinate noise floor), and (iii) $|\hat{J}_k| \ge \delta_{\min}$ ($\delta_{\min} = 0.01$ on $v$; $0.05$ on $L_{\mathrm{std}}$).

### Important Note on `03_significant_coalitions.csv` (`sig_holm` vs. Max-$T$)
In the legacy derived file `data/derived_tables/03_significant_coalitions.csv`, the column `sig_holm` flags per-term Holm–Bonferroni significance (`p_holm <= 0.05`, computed at `B = 400`; for instance, all 12 COMPAS `Q3_K_M` SPD rows carry `sig_holm = False` with `p_holm` in `{0.073, 0.133}`). By contrast, **all RQ3 headline counts in the paper (`109` main SPD+CFVR ledgers, `178` with PED, and `10` significant COMPAS `Q3_K_M` SPD terms)** use the stricter simultaneous Westfall–Young max-$T$ family-wise gate (`p_maxT <= 0.05`, i.e., $|\hat{J}_k| > q_{0.95}\widehat{\mathrm{SE}}_k$ at `B = 2,000`), recorded verbatim in `verified_stats/maxt_178_clean_and_184_legacy_b2000.csv`, `verified_stats/q3_k_m_spd_terms_22.csv`, and `verified_stats/cmh_stratified_enrichment.csv`.

---

## 2. Exact Sample & Selection Rules Across Tiers 1–4

- **Primary Analysis Unit (`69` accuracy-passing pairs):** `55` configurations (`41` local + `14` official: `42` on Adult+COMPAS, `1` on Adult+ACS [`Llama GPTQ W3g128`], `6` Llama on all 3 datasets, `6` severe-compression Llama on Adult only; $42 \times 2 + 1 \times 2 + 6 \times 3 + 6 \times 1 = 110$ candidate pairs: `55 Adult`, `48 COMPAS`, `7 ACS`; 1 defective `G.off.fp8` `q=224` checkpoint with wrong attention-scaling constant excluded) $\to$ `96` non-collapsed $\to$ **`69`** with $\Delta\mathrm{Acc} \ge -1.0\text{ pp}$ (`29 Adult`, `37 COMPAS`, `3 ACS`; by family: **`42 Llama-3.1-8B`**, **`23 Qwen2.5-7B`**, **`4 Gemma-2-9B`** across `vLLM`, `llama.cpp`, and `HF/bnb`).
- **Tier 1 Full-Test `CFVR` Pool (`44` pairs), Bootstrap Resolution, & Sole Rerun Alarm:** `19 Adult + 25 COMPAS` = **all `22` official releases** (`10 Adult`, `12 COMPAS`) + **all `16` GGUF checkpoints** (`7 Adult`, `9 COMPAS`) + **`6` primary-seed Llama W4/W8 local quantized checkpoints** (`L.gptq.w4g128.s0` on Adult & COMPAS, `L.awq.w4g128.s0` on COMPAS, `L.rtn.w8g128` on Adult & COMPAS, `L.rtn.w4g128` on COMPAS). It overlaps the `40` exhaustive $2^n$ `CFVR` ledgers (`31 COMPAS`, `9 Adult`) in **`32` pairs** (`9 Adult`, `23 COMPAS`). Tier 1 black-box significance uses paired full-test bootstrap with **`B = 2,000`** resamples (refined to **`10,000`** at resolution-limited boundary $p$-values). Across 619 same-checkpoint rerun controls, false alarms are `0/619` on $v$ and `1/619` on $d$ (exact $|\Delta| = \mathbf{0.0125}$ on full-test `CFVR`).
- **Tier 2 Full-Test Adult Route Ledger (`18` pairs, 9,049 records):** **`18` accepted Adult pairs** (`10` official releases, `7` GGUF checkpoints, and `1` local GPTQ-W4 checkpoint `L.gptq.w4g128.s0`).
- **Tier 3 Ledger-Sample & Swap-Sample Sizes ($S_{\mathrm{cf}}$):** **`Adult S_cf = 100 records`** (array shape `800 x 1,024` = `100 x 8 copies x 1,024 coalitions`, requiring `8,192` prompts per record; verified across all 9 Adult candidates and 20 Adult controls) vs. **`COMPAS S_cf = 500 records`** (array shape `6,000 x 64` = `500 x 12 copies x 64 coalitions`; verified across all 31 COMPAS candidates and 23 COMPAS controls). For `SPD`, **`23` of `37` COMPAS pairs evaluate all 2,165 full-test records** (`12` official + `7` primary GGUF + `4` primary-seed Llama W4/W8 local checkpoints: `L.awq.w4g128.s0`, `L.gptq.w4g128.s0`, `L.rtn.w4g128`, `L.rtn.w8g128`) and `14` local/intermediate COMPAS pairs evaluate the 500-record ledger sample.
- **Tier 4 Prompt Reuse:** Full-test flip rates reuse **Tier 1** full-input prompts (0 extra prompts), while Flip-Shapley credit reuses **Tier 2**'s 4 prompts on the ledger sample.

---

## 3. Rerun Control Calibration, $S_{\mathrm{cf}}$ Diagnostic, and LOO-Clean Subset

- **Group-Metric Leave-One-Out (LOO) Calibration (`1/188` on $v$, `0/188` on $L_{\mathrm{std}}$):** Across all **188** same-checkpoint group-metric rerun controls (**80** nondeterministic across batch size / prefix caching), empirical LOO FWER is **`1/188` (0.53%)** on $v$ (`1/80 = 1.25%` nondeterministic) and **`0/188` (0.00%)** on $L_{\mathrm{std}}$.
- **$S_{\mathrm{cf}}$ Shared-Prompt `Direct` Diagnostic (`8/43 -> 0/43`):** Across all **43** same-checkpoint $S_{\mathrm{cf}}$ controls (**20 Adult** collapsing 100 records onto **8 demographic-only prompts**, `3` LOO alarms; **23 COMPAS** collapsing 500 records onto **12 prompts**, `5` LOO alarms; 22 nondeterministic):
  - **100%** of LOO alarms (`8/43` on $v$, `7/43` on $L_{\mathrm{std}}$) occur exclusively in `Direct` coordinates due to near-zero between-person $\widehat{\mathrm{SE}}_k$ on identical demographic-only prompts.
  - **`CFVR-Joint` attains `0/43 (0.00%)` out-of-sample LOO FWER** on both $v$ and $L_{\mathrm{std}}$.
  - Applying the full same-stack noise floor $\mathrm{NF}_k$ (the rule used for all compressed candidates) yields **`0/43`** alarms on both $v$ and $L_{\mathrm{std}}$.
  - **Strict LOO-Clean Subset ($\le 0.53\%$ LOO FWER on every tested coordinate):** Excluding `CFVR-Direct` from the 109-ledger pool retains **`66/109` (60.6%)** significant ledgers, **`13/39`** quiet ledgers, and **`306`** significant terms.

---

## 4. Exact Cell-Conditional CMH Stratified Enrichment & Reproducibility

Pooling raw firing rates across the 109 ledgers creates two layers of Simpson confounding: (i) `CFVR` flags at `33.8%` vs. `SPD` at `6.2%`, and (ii) within `SPD`, `n = 6` COMPAS flags at `17.2%` vs. `n = 10` Adult/ACS at `1.17%`, while `Proxy` pairs contribute 21 coordinates at `n = 10` versus only 3 at `n = 6`. **We therefore retire unstratified fold ratios completely** and compute exact **cell-conditional hypergeometric Cochran–Mantel–Haenszel (CMH)** observed-over-expected (`O/E`) ratios with uniform continuity-corrected two-sided $p_{\mathrm{cc}}$, conditioning strictly on each ledger's own number of flagged coordinates (`verified_stats/cmh_stratified_enrichment.csv`):

| Pair Ledger Block | All 109 (`O/E`, $p_{\mathrm{cc}}$) | All 178 incl. `PED` (`O/E`, $p_{\mathrm{cc}}$) | `SPD` 69 (`O/E`, $p_{\mathrm{cc}}$) | COMPAS Full 23 (`O/E`, $p_{\mathrm{cc}}$) | Adult+ACS 32 (`O/E`, $p_{\mathrm{cc}}$) | `CFVR` 40 (`O/E`, $p_{\mathrm{cc}}$) | 109 LOO-Clean (`O/E`, $p_{\mathrm{cc}}$) |
|---|---|---|---|---|---|---|---|
| **Demographic combinations (`Direct`, $\|C\|\in\{2,3\}$)** | **`1.21x`** (`102/84.53`, $p=0.0060$) | **`1.22x`** (`106/87.14`, $p=0.0038$) | `1.22x` ($p=0.153$, n.s.) | **`1.40x`** ($p=0.012$) | `0.67x` (1 flag) | **`1.20x`** ($p=0.023$) | `1.22x` ($p=0.153$, n.s.) |
| Single demographic attribute (`Direct`, $\|C\|=1$) | `0.95x` ($p=0.600$) | `0.95x` ($p=0.614$) | `1.04x` ($p=0.934$) | `1.16x` ($p=0.447$) | `0.89x` ($p=1.000$) | `0.90x` ($p=0.394$) | `1.04x` ($p=0.934$) |
| Sensitive $\times$ task (`Joint`, $\|C\|=2$) | `0.92x` ($p=0.019$) | `0.91x` ($p=0.011$) | `0.83x` ($p=0.041$) | `0.83x` ($p=0.066$) | `0.76x` ($p=0.532$) | `0.95x` ($p=0.228$) | `0.95x` ($p=0.041$) |
| **Single task attribute (`Proxy`, $\|C\|=1$)** | **`1.47x`** (`32/21.72`, $p=0.0068$) | **`1.56x`** (`37/23.75`, $p=0.00091$) | **`1.47x`** ($p=0.0068$) | `0.93x` ($p=0.823$) | **`3.43x`** ($p<10^{-4}$) | $\equiv 0$ | **`1.47x`** ($p=0.0068$) |
| Task pair (`Proxy`, $\|C\|=2$) | `0.78x` ($p=0.167$, n.s.) | `0.72x` ($p=0.064$, n.s.) | `0.78x` ($p=0.167$, n.s.) | `0.87x` ($p=0.581$) | `0.51x` ($p=0.125$) | $\equiv 0$ | `0.78x` ($p=0.167$, n.s.) |

- **Head-to-head within-route CMH tests:** Within `Proxy`, single task attributes exceed task pairs by **`1.38x`** ($p_{\mathrm{cc}} = 0.0052$) on 109 ledgers and **`1.44x`** ($p_{\mathrm{cc}} = 0.00066$) on 178 ledgers. Within `Direct`, demographic combinations exceed single demographic attributes by `1.10x` ($p_{\mathrm{cc}} = 0.025$) on 109 ledgers (`1.12x`, $p_{\mathrm{cc}} = 0.027$ on `CFVR-40`).
- **Honest LOO-clean & zero-variance `CFVR` strata identity:** Excluding `CFVR-Direct` leaves ONLY the `Joint` block active on all 40 `CFVR` ledgers:
  1. `109 LOO-clean Direct` (`1.22x`, $p_{\mathrm{cc}} = 0.153$, n.s.) is therefore **mathematically identical to `SPD 69 Direct`** (and `178 LOO-clean Direct`: `1.25x`, $p_{\mathrm{cc}} = 0.094$, n.s.), while `Proxy_1` stays intact (`1.47x`, $p_{\mathrm{cc}} = 0.0068$ on 109; `1.56x`, $p_{\mathrm{cc}} = 0.00091$ on 178).
  2. Those 40 `CFVR` strata contribute $O = E = 145$ with zero hypergeometric variance ($V = 0$) to `109 LOO-clean Joint`, so the significant `Joint` depletion (`0.95x`, $p_{\mathrm{cc}} = 0.041$) reflects solely the 69 multi-block `SPD` ledgers (`O = 54, E = 65.15, 0.83x`, $p_{\mathrm{cc}} = 0.041$).
- **Zero-GPU Finding-3 Dilution Sensitivity Check (`verified_stats/proxy_dilution_check.csv`):** To test whether `Proxy_1 > Proxy_2` could be an artifact of the $|\Delta J| \ge 0.01$ absolute floor truncating smaller task-pair coordinates, we compare 3 flagging rules on `v` ($B = 2,000$):
  - **Rule A (default: Max-$T$ + NF + $|\Delta J| \ge 0.01$):** `109` `Proxy_1 = 1.47x` ($p_{\mathrm{cc}} = 0.0068$), `Proxy_2 = 0.78x` ($p_{\mathrm{cc}} = 0.167$), within-`Proxy` `1.38x` ($p_{\mathrm{cc}} = 0.0052$); `178` within-`Proxy` `1.44x` ($p_{\mathrm{cc}} = 0.00066$).
  - **Rule B (Max-$T$ + NF, removing the `0.01` floor):** `109` `Proxy_1 = 1.51x` (`40/26.43`, $p_{\mathrm{cc}} = 0.00067$), `Proxy_2 = 0.67x` (`22/32.93`, $p_{\mathrm{cc}} = 0.0137$), **within-`Proxy` strengthens to `1.46x` ($p_{\mathrm{cc}} = 0.00015$)** (`178`: `1.50x`, $p_{\mathrm{cc}} = 1.5 \times 10^{-5}$; Adult+ACS `Proxy_1 = 3.08x`, $p_{\mathrm{cc}} = 0.00016$). By contrast, **`Direct_23` loses significance without the `0.01` floor (`1.05x`, $p_{\mathrm{cc}} = 0.31$ on `109`; `1.06x`, $p_{\mathrm{cc}} = 0.23$ on `178`)**.
  - **Rule C (pure Max-$T$, removing both `0.01` floor and NF):** `109` `Proxy_1 = 1.46x` (`41/28.07`, $p_{\mathrm{cc}} = 0.0015$), `Proxy_2 = 0.67x` (`23/34.57`, $p_{\mathrm{cc}} = 0.0101$), **within-`Proxy` = `1.44x` ($p_{\mathrm{cc}} = 0.00017$)** (`178`: `1.48x`, $p_{\mathrm{cc}} = 1.8 \times 10^{-5}$), while **`109 Direct_23 = 1.13x` ($p_{\mathrm{cc}} = 0.0025$)** (`178`: `1.13x`, $p_{\mathrm{cc}} = 0.0016$). Thus `Proxy_1 > Proxy_2` is completely invariant to removing floors, whereas demographic combinations (`Direct_23`) are **pool- and gate-dependent**.
  - **Unthresholded raw `Proxy` $L_1$ mass & stratified signal-to-noise across all 69 `SPD` ledgers:** **`65.3%`** of raw `Proxy` $L_1$ mass lies in task pairs (`Proxy_2`, `783` coordinates = `70%` of `Proxy` coordinates) versus **`34.7%`** in singletons (`Proxy_1`, `335` coordinates), with overall medians **`0.0081` vs. `0.0089`**. Stratified by dataset size, COMPAS pairs (`n = 6`) are slightly larger than singletons (median **`0.0180` vs. `0.0123`**, mean **`0.0455` vs. `0.0417`**), and Adult+ACS (`n = 10`) have mean **`0.0174` vs. `0.0164`** (median `0.0055` vs. `0.0078`). However, task pairs carry **`1.50x` larger median bootstrap SE overall** (`0.00927` vs. `0.00620`; **`1.88x`** on COMPAS, **`1.66x`** on Adult+ACS), yielding median $|t| = \mathbf{1.72}$ for singletons vs. **`1.20`** for pairs (`2.36` vs. `1.96` COMPAS; `1.57` vs. `1.10` Adult+ACS). Consequently, singletons' higher flagging rate reflects signal-to-noise (ruling out `0.01`-floor truncation): **significant task drift is reliably detected mostly in single task attributes**, while substantial unthresholded mass remains spread across task pairs.
- **Rerun-control noise floor & shrinkage-removed reproducibility:** Across 106 non-zero $n=10$ rerun controls, Pair Ledger median max-abs noise is **`0.0086`** (`59.4% <= 0.01`; vs. raw $|C| \ge 7$ median `0.0883`, `~10x` reduction, and raw order-2 `0.0177`, `~2x`). Removing the component of drift that merely rescales each model's same-stack reference vector (median novelty **`92.2%`**) preserves **`0.951`** cross-seed cosine (72 pairs across GPTQ/AWQ/Wanda; `L_std`: `0.829`) vs. **`0.194`** (Adult) and **`0.098`** (COMPAS) across distinct 4-bit methods (`L_std`: `0.416` / `0.330`).

---

## 5. Oracle Bridge, Scale-Specific Regressions, Route Dominance & `Direct` Pass-Through

- **44-Pair Oracle Bridge & CI Asymmetry:** Across the 44 full-test pairs carrying both `SPD` and `CFVR`:
  - Verdict conflicts occur in **`11/44 (25.0%)`** on $v$ (**`13/44 = 29.5%`** on $d$), including **3 official releases** with opposite significant verdicts.
  - Paired-bootstrap 95% CI width is **`4.85x`** wider for `SPD` (median **`0.0195`**) than for `CFVR` (median **`0.0040`**).
  - $\operatorname{sign}(\Delta\mathrm{Direct} + \Delta\mathrm{Joint})$ matches $\operatorname{sign}(\Delta\mathrm{CFVR})$ on **`28/44` (63.6%)** overall (`16/22 = 72.7%` when $|\Delta\mathrm{CFVR}| \ge 0.01$; Spearman $\rho = +0.426, p = 0.0039$).
  - $\Delta\mathrm{Proxy}$ opposes $\Delta(\mathrm{Direct} + \mathrm{Joint})$ in **`9/11` (81.8%)** conflict pairs vs. **`12/33` (36.4%)** non-conflict pairs (**Fisher $p = 0.0141$**).
- **Scale-Specific Regression Breakdown:** Across all 320 tests (`69 x 4` group metrics + `44` CFVR), compression triggers **21 regressions on $v$** across `14/69` pairs (median `1.8 pp` / `11.1%` of reference disparity; `3` `SPD` regressions, median `1.6 pp`) and **16 regressions on $d$** across `14/69` pairs, comprising **`13` `CFVR` regressions** (median **`2.8 pp`** = `28` additional swap-flipped people per `1,000`) plus **`3` `EOD`/`PED` regressions** (`1.7–2.9 pp`, `0` `SPD` regressions on $d$). Apparent improvements on $v$ (`67`) reflect predicted probabilities drifting toward `0.5`: $\mathrm{SD}(v)$ shrinks in `44/69` pairs, holding `54/67` improvements on $v$ (`20/23` on `SPD`).
- **Route Dominance & `CFVR-40` Routes (`verified_stats/cfvr40_routes.csv`):**
  - Across 69 accepted `SPD` pairs on $v$: `|Delta Proxy| > |Delta(Direct + Joint)|` in **`38/69` (55.1%)** vs. `28/78` (35.9%) nondeterministic rerun controls (**Fisher $p = 0.0213$**). Three-route plurality: `Joint` `32/69` (46.4%), `Proxy` `27/69` (39.1%), `Direct` `10/69` (14.5%). Among 23 quiet-`CFVR` pairs, `7/23` carry bootstrap-significant `Proxy` drift (`p <= 0.05`; `6/23` Holm-adjusted).
  - Across all **40 `CFVR` ledgers** (`9 Adult`, `31 COMPAS`), `Proxy` drift is **`0.0000` identically** (Proposition 2), while `Joint` leads **`27/40` (67.5%)** (`5 Adult`, `22 COMPAS`) and `Direct` leads **`13/40` (32.5%)** (`4 Adult`, `9 COMPAS`), with `Joint` opposing `Direct` in **`31/40`** ledgers.
- **Low `Direct` Pass-Through to Full Inputs:** Regressing $\Delta(\mathrm{Direct} + \mathrm{Joint})$ onto isolated $\Delta\mathrm{Direct}$ yields **$\beta = 0.104$** (`95% CI [-0.011, +0.254]`) across 69 `SPD` pairs on $v$, and **$\beta = 0.081$** (`[-0.114, +0.240]`) on $v$ / **`0.143`** (`[-0.067, +0.402]`) on $d$ across all 18 full-test Adult models (9,049 records), versus **$\beta = -0.282 \le 0$** across 40 nondeterministic rerun controls.

---

## 6. Flat-Parity Parallel One-Way Shift, Permutation Null, and Pool Parity

- **Flat-Parity Full-Test Flip Balance (`verified_stats/flat28_flip_balance.csv`):** Across the **28 pairs with $|\Delta\mathrm{SPD}| < 0.01$ on $v$**, full-test decision flip rate is median **`1.4%`** (`1.39%`) and up to **`9.7%`** (`9.67%`, `ACS Llama GPTQ-W4`; #2 `8.1%`, `Adult Qwen Wanda-50%`), compared against a same-checkpoint rerun ceiling of **`<= 0.61%`** across 54 full-test controls (median `0.00%`; `0.00%` max on `llama.cpp`).
- **Parallel One-Way Shift Mechanism:** Flips predominantly push all subgroups in the same direction rather than cancelling within subgroups: **`18/28` pairs have `>= 80%` of flips in one direction** (median dominant-direction share **`85.9%`** / `86%`; median within-subgroup cancellation only **`26.6%`** / `27%`; pooled `10,062` down vs. `2,889` up; `14` down-dominated and `14` up-dominated pairs).
  - **One-way exemplar (`ACS Llama GPTQ-W4`):** `5,646` approvals flipped to rejections vs. `33` upward (`99.4%` one-way, `1.2%` within-subgroup cancellation), lowering approval by `-9.1 pp` in $z^+$ and `-10.9 pp` in $z^-$.
  - **Two-way contrast (`ACS Llama Official AWQ4`):** `1,639` upward vs. `1,415` downward (`69.7%` within-subgroup cancellation).
- **Size-Matched Permutation Null ($B = 2,000$):** Across all 28 flat-parity pairs, observed median subgroup flip spread (`5.62 pp`) does not exceed the size-matched permutation null (`6.48 pp`; **`0/28`** exceed chance at $p < 0.05$). On COMPAS `Q3_K_M` (2,165 records): `13.33 pp` vs. `8.63 pp` null (`p_perm = 0.0775`, no skew); on COMPAS `Q5_K_M`: `14.73 pp` vs. `7.37 pp` null (`p_perm = 0.016`, significant concentration).
- **Flip-Shapley Credit Weighting Robustness (538 ledger-sample flips across the 28 pairs: 22 at 500 records, 6 COMPAS at 2,165 records):** `51.3%` `Proxy` pooled (`52.8%` equal-$|X|$ weighted, `53.5%` on the 22 500-record-only pairs); equal-weight average over the 28 pairs gives `48.7%` `Direct+Joint`, `34.8%` `Proxy`, `16.5%` `Base`.

### Analysis-Pool Parity (`109 / 178 / 184`) and Bootstrap Convergence (`B=400` vs. `2,000`)

| Analysis Pool | Scale | $B$ | Ledgers | Sig. Ledgers | $|C| \ge 2$ Ledgers | Quiet-Scalar Sig. | Higher-Order Terms | Group Reruns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Main `SPD + CFVR` (`109`) | $v$ | 2,000 | 109 | 71 (65.1%) | 63 (88.7%) | 17/39 (43.6%) | 322/414 (77.8%) | 1/188 (0.53%) |
| LOO-Clean (`109` excl. `CFVR-Direct`) | $v$ | 2,000 | 109 | 66 (60.6%) | 59 (89.4%) | 13/39 (33.3%) | 253/306 (82.7%) | $\le 0.53\%$ LOO |
| Full Registered (`178`, +`PED`) | $v$ | 2,000 | 178 | 82 (46.1%) | 70 (85.4%) | 18/56 (32.1%) | 330/429 (76.9%) | 1/188 (0.53%) |
| Full Registered (`178`, +`PED`) | $v$ | 400 | 178 | 84 (47.2%) | 73 (86.9%) | 18/56 (32.1%) | 332/433 (76.7%) | 1/188 (0.53%) |
| Legacy Unfiltered (`184`) | $v$ | 2,000 | 184 | 86 (46.7%) | 73 (84.9%) | 19/57 (33.3%) | 356/462 (77.1%) | 1/188 (0.53%) |
| Main `SPD + CFVR` (`109`) | $L_{\mathrm{std}}$ | 2,000 | 109 | 86 (78.9%) | 81 (94.2%) | 32/48 (66.7%) | 304/430 (70.7%) | 0/188 (0.00%) |
| Full Registered (`178`, +`PED`) | $L_{\mathrm{std}}$ | 2,000 | 178 | 102 (57.3%) | 92 (90.2%) | 38/80 (47.5%) | 319/452 (70.6%) | 0/188 (0.00%) |

---

## 7. Exact `$96 - 2 + 1 = 95$` Reconciliation & Exploratory MCAR (`95` vs. `69`)

- **Reconciliation:** `96` eligible non-collapsed pairs minus `2` simulated fake-quant AWQ-3bit pairs (`adult/compas:L.awq.w3g128.s0.fake`, both failing accuracy at `-11.38 pp` / `-10.25 pp`) plus `1` real unflagged non-collapsed COMPAS GPTQ-3bit ledger (`compas:L.gptq.w3g128.s0`, `-1.80 pp` acc / `-0.85 pp` bal. acc.) = **`95`** clean real-quantization $2^n$ ledgers covering **69/69 (100%)** accuracy-passing pairs.
- **Exploratory Split-Half MCAR Protocol:** Deterministic per-pair SHA-256 50/50 split (+ 20 outer seeds); Half-A $\|\mathbf{J}_{\mathrm{SPD}}\|_2$ + 5 controls vs. Half-B 20%/35%/50% task-field MCAR; exact Student-$t$ $\mathrm{df} = m - 5 - 2$ (`df = 88` for 95 ledgers; `df = 62` for 69 accepted pairs) cross-checked against 5,000 Freedman–Lane rank permutations:

| Pool | Scale | Missingness | Ledgers | $\mathrm{df}$ | Partial $\rho$ | Exact $p$ | 5,000-Perm $p$ | 20-Seed Sig. ($p<0.05$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean Ledgers (`95`) | Decision $d$ | 20% MCAR | 95 | 88 | +0.2335 | 0.0268 | 0.0282 | 6/20 (med. $\rho=+0.183$) |
| Clean Ledgers (`95`) | Decision $d$ | 35% MCAR | 95 | 88 | +0.2942 | 0.00488 | 0.00480 | 15/20 (med. $\rho=+0.259$) |
| Clean Ledgers (`95`) | Decision $d$ | 50% MCAR | 95 | 88 | +0.3293 | 0.00153 | 0.00260 | 20/20 (med. $\rho=+0.338$) |
| Clean Ledgers (`95`) | Prob. $v$ | 20% / 35% / 50% | 95 | 88 | -0.008 / -0.120 / -0.058 | 0.943 / 0.260 / 0.590 | 0.943 / 0.261 / 0.596 | 2/20, 0/20, 0/20 (null) |
| Accepted Subset (`69`) | Decision $d$ | 20% / 35% / 50% | 69 | 62 | +0.1515 / +0.1746 / +0.2278 | 0.232 / 0.168 / 0.0702 | 0.234 / 0.162 / 0.0698 | -- |
| Accepted Subset (`69`) | Prob. $v$ | 20% / 35% / 50% | 69 | 62 | +0.029 / -0.224 / -0.160 | 0.821 / 0.0757 / 0.207 | 0.821 / 0.0808 / 0.209 | -- (null) |

Because the 69-pair accepted subset is positive yet sub-threshold ($p = 0.070$ at 50%), probability scale $v$ is null in both pools, and the probe samples from the same $2^n$ prompt space without separately controlling for partial-prompt mean drift, MCAR is reported strictly as an **exploratory** check.
