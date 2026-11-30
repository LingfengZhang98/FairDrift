# FairDrift v5: Complete Supplementary Tables & Full Pareto Fairness Regression Card

All tables below are programmatically generated from `verified_stats/ssot.json` (`fairdrift_v5_ssot_1.0`) and the bundled verified CSVs.
Exact LaTeX sources for all 5 ISSTA tables (including the inline CMH table and compact Table 4 robustness summary, plus all 18 arXiv tables in the public bundle) reside in `outputs_reference/` and reproduce byte-for-byte via `scripts/build_tables.py`.

---

## Table S1: Unified `skip` Rule vs. Legacy `zero_fill` on `AOD` (Clean 69-Accepted & 95-Ledger Pools)

| Pool | Dataset | Scale | Pairs | Leak $>0$ | Med. / Max $|D(\emptyset)|$ | Med. / Max $|\Delta_{\mathrm{skip}} - \Delta_{\mathrm{zf}}|$ | Sign Flips | Med. $\cos(D)$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Acc. 69 (67 on 500-rec) | ADULT | `v` | 29 | 28 | 0.0040 / 0.1341 | 0.0189 / 0.2373 | 11 | 0.664 |
| Acc. 69 (67 on 500-rec) | ADULT | `d` | 29 | 0 | 0.0000 / 0.0000 | 0.0478 / 0.2700 | 9 | 0.565 |
| Acc. 69 (67 on 500-rec) | ADULT | `L` | 29 | 13 | 0.0000 / 4.5625 | 0.0000 / 0.6649 | 4 | 1.000 |
| Acc. 69 (67 on 500-rec) | COMPAS | `v` | 35 | 3 | 0.0000 / 0.4575 | 0.0000 / 0.1126 | 0 | 1.000 |
| Acc. 69 (67 on 500-rec) | COMPAS | `d` | 35 | 1 | 0.0000 / 0.5000 | 0.0000 / 0.0511 | 0 | 1.000 |
| Acc. 69 (67 on 500-rec) | COMPAS | `L` | 35 | 29 | 0.2500 / 3.7205 | 0.1327 / 2.6795 | 6 | 0.633 |
| Acc. 69 (67 on 500-rec) | ACS | `v` | 3 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |
| Acc. 69 (67 on 500-rec) | ACS | `d` | 3 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |
| Acc. 69 (67 on 500-rec) | ACS | `L` | 3 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |
| Clean 95 (92 on 500-rec) | ADULT | `v` | 46 | 45 | 0.0097 / 0.1907 | 0.0278 / 0.2373 | 14 | 0.607 |
| Clean 95 (92 on 500-rec) | ADULT | `d` | 46 | 0 | 0.0000 / 0.0000 | 0.0374 / 0.2700 | 14 | 0.610 |
| Clean 95 (92 on 500-rec) | ADULT | `L` | 46 | 26 | 0.0938 / 4.5625 | 0.0664 / 0.9755 | 8 | 0.842 |
| Clean 95 (92 on 500-rec) | COMPAS | `v` | 39 | 5 | 0.0000 / 0.4575 | 0.0000 / 0.1382 | 0 | 1.000 |
| Clean 95 (92 on 500-rec) | COMPAS | `d` | 39 | 2 | 0.0000 / 0.5000 | 0.0000 / 0.0943 | 2 | 1.000 |
| Clean 95 (92 on 500-rec) | COMPAS | `L` | 39 | 33 | 0.3750 / 3.7205 | 0.1327 / 2.6795 | 6 | 0.631 |
| Clean 95 (92 on 500-rec) | ACS | `v` | 7 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |
| Clean 95 (92 on 500-rec) | ACS | `d` | 7 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |
| Clean 95 (92 on 500-rec) | ACS | `L` | 7 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0 | 1.000 |

## Table S2: Acceptance-Gate Sensitivity (`110 -> 111` Pairs)

| Acceptance Gate | Pairs (`110 -> 111`) | `v` Reg. (`110 -> 111`) | `d` Reg. (`110 -> 111`) | Delta Reg. (`v` / `d`) |
|---|---|---|---|---|
| Tightened accuracy (`>= -0.5 pp`) | 58 -> 58 | 12 -> 12 | 11 -> 11 | +0 / +0 |
| **Primary accuracy (`>= -1.0 pp`)** | 69 -> 69 | 21 -> 21 | 16 -> 16 | +0 / +0 |
| Relaxed accuracy (`>= -2.0 pp`) | 75 -> 76 | 27 -> 28 | 22 -> 23 | +1 / +1 |
| Balanced accuracy (`>= -1.0 pp`) | 77 -> 78 | 58 -> 59 | 54 -> 55 | +1 / +1 |
| Dual accuracy & bal. acc. (`>= -1.0 pp`) | 59 -> 59 | 20 -> 20 | 14 -> 14 | +0 / +0 |
| No accuracy gate (all eligible) | 96 -> 97 | 65 -> 66 | 67 -> 68 | +1 / +1 |

## Table S3: Bidirectional Template Confusion Matrix (44 Pairs, 217 Paired Tests: List `T1` vs. Sentence `T2`)

| Scale | Total Tests (44 Pairs) | Both Reg. | `T1`-Only Reg. | `T2`-Emergent Reg. | Neither | Test Cohen's $\kappa$ | Pair $\kappa$ | Spearman $\rho(\Delta_{T1}, \Delta_{T2})$ | Ref Shift > Comp Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prob. `v` | 217 | 13 | 8 | 5 | 191 | 0.634 | 0.611 | 0.708 | 68.7% |
| Decision `d` | 217 | 8 | 8 | 9 | 192 | 0.443 | 0.332 | 0.434 | 63.1% |

## Table S4: Single-Factor Protocol Ablations (24 Total Comparisons & 72 Route Comparisons per Factor)

| Single-Factor Perturbation | Total Same Sign (/24) | Total Same Verdict (/24) | Total Opposite Sign (/24) | Route Same Sign (/72) | Route Opposite Sign (/72) |
|---|---:|---:|---:|---:|---:|
| Unknown-placeholder occlusion (`M2`) | 23/24 | 24/24 | 0/24 | 54/72 | 0/72 |
| Reference-value occlusion (`M3`) | 23/24 | 24/24 | 0/24 | 53/72 | 0/72 |
| Sentence template (`T2`) | 18/24 | 20/24 | 0/24 | 54/72 | 0/72 |
| JSON template (`T3`) | 18/24 | 11/24 | 0/24 | 50/72 | 0/72 |
| Permuted field order | 22/24 | 18/24 | 0/24 | 58/72 | 0/72 |
| A/B options (positive first) | 19/24 | 21/24 | 0/24 | 42/72 | 3/72 |
| A/B options (positive second) | 20/24 | 15/24 | 0/24 | 52/72 | 0/72 |
| 4-shot in-context examples | 13/24 | 17/24 | 0/24 | 45/72 | 2/72 |

- **COMPAS `decile_score` Removal Ablation (33 paired models):** Excluding proprietary `decile_score` raises reference `CFVR` (`0.153 -> 0.267` on $v$; `0.142 -> 0.282` on $d$) and correlates moderately with full-input drift (on $v$: $r=0.346, \rho=0.255$; on $d$: $r=0.367, \rho=0.134$).

## Table S5: `Proxy`-Route Dominance Across Benchmarks and Scales (`SPD`)

| Value Scale | All 69 Accepted | Adult (29) | COMPAS (37) | ACS (3) | All 95 Clean Ledgers |
|---|---:|---:|---:|---:|---:|
| Probability `v` | 27/69 (39.1%) | 12/29 | 15/37 | 0/3 | 31/95 (32.6%) |
| Level-Calibrated `v_cal` | 30/69 (43.5%) | 13/29 | 17/37 | 0/3 | 45/95 (47.4%) |
| Std. Log-Odds `L_std` | 35/69 (50.7%) | 11/29 | 23/37 | 1/3 | 49/95 (51.6%) |

## Table S6: All 9 Clean Single-Scope Compression-Strength Ladders (on $v$ and $L_{\mathrm{std}}$)

| Ladder | Sample Size | Steps | `mean|Delta v|` Strict Mono. ($\rho$) | Scalar `|Delta SPD|` (on `v`) Reverses? | Pair Ledger $L_2(v)$ Strict ($\rho$) | Pair Ledger $L_2(L_{std})$ Strict ($\rho$) |
|---|---|---:|---|---|---|---|
| Llama GGUF (Adult) | 500 records | 6 | Yes (1.00) | Yes | No (0.83) | No (0.94) |
| Llama GGUF (COMPAS) | 2,165 records | 3 | Yes (1.00) | Yes | Yes (1.00) | Yes (1.00) |
| Llama RTN (Adult) | 500 records | 4 | No (0.80) | Yes | Yes (1.00) | No (0.80) |
| Llama RTN (COMPAS) | 500 records | 4 | Yes (1.00) | Yes | Yes (1.00) | Yes (1.00) |
| Qwen GGUF (Adult) | 500 records | 4 | Yes (1.00) | No | Yes (1.00) | Yes (1.00) |
| Qwen GGUF (COMPAS) | 2,165 records | 4 | Yes (1.00) | Yes | Yes (1.00) | Yes (1.00) |
| Qwen RTN (Adult) | 500 records | 3 | Yes (1.00) | No | Yes (1.00) | Yes (1.00) |
| Qwen RTN (COMPAS) | 500 records | 3 | Yes (1.00) | No | Yes (1.00) | Yes (1.00) |
| Llama Wanda (Adult) | 500 records | 3 | Yes (1.00) | Yes | No (0.50) | No (0.50) |

## Table S7: Full Adult Test-Set (9,049 Records) 4-Prompt Route Ledger Validation (18 Accepted Adult Pairs, 1.29 GPU-h)

| Value Scale | Pass-Through $\beta$ | Non-Transfer ($1-\beta$) | Holm Direct (/72) | Holm Proxy (/72) | Holm Joint (/72) | Quiet-CFVR w/ Sig. Proxy (/10) |
|---|---:|---:|---:|---:|---:|---:|
| Probability `v` | 0.0814 | 91.9% | 22/72 | 6/72 | 20/72 | 1/10 |
| Calibrated `v_cal` | 0.2677 | 73.2% | 12/72 | 2/72 | 12/72 | 1/10 |
| Std. Log-Odds `L_std` | 0.2061 | 79.4% | 26/72 | 10/72 | 28/72 | 2/10 |
| Decision `d` | 0.1432 | 85.7% | 0/72 | 1/72 | 0/72 | 0/10 |

- Expanding 500 records $\to$ 9,049 records narrows `Proxy` 95% CIs by **3.39x** (on $v$) and **4.18x** (on $L_{\mathrm{std}}$) and raises $p \le 0.05$ `Proxy` cells from **6/72 -> 13/72** (on $v$) and **8/72 -> 25/72** (on $L_{\mathrm{std}}$); cell-level $B=2,000$ bootstrap 95% CIs on pass-through $\beta$: `[-0.114, +0.240]` ($v$), `[-0.067, +0.402]` ($d$), `[+0.076, +0.310]` ($L_{\mathrm{std}}$) vs. nondeterministic rerun controls $\beta = -0.282 \le 0$.

## Table S8: Pair Ledger vs. Raw Harsanyi, Möbius-Whitened, Global ST2 & Shrinkage-Removed Reproducibility

| Representation | Dim. $K$ | $n=10$ Trace$/\sigma^2$ | Syn. Recall@10 | Cross-Seed ($v$) | Cross-Seed ($L_{std}$) | 4-Bit Adult ($v$) | 4-Bit COMPAS ($v$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw $2^n$ Harsanyi | 1,024 | 59,049 | 0.000 | 0.762 | 0.737 | 0.094 | 0.415 |
| Möbius-Whitened | 1,024 | 1,024.0 | 0.443 | 0.879 | 0.799 | 0.130 | 0.449 |
| Global Order-2 ST2 | 56 | 29.34 | 0.989 | 0.970 | 0.896 | 0.404 | 0.558 |
| **Pair Ledger (full)** | **57** | **50.83** (49.83 non-empty) | **0.980** | **0.963** | **0.868** | **0.216** | **0.534** |
| **Pair Ledger (within-route orth.)** | **57** | -- | -- | **0.961** | **0.863** | **0.216** | **0.503** |
| **Pair Ledger (after removing uniform shrinkage)** | **57** | -- | -- | **0.951** | **0.829** | **0.194** | **0.098** |

## Table S9: Exact Cell-Conditional CMH Stratified Block Enrichment & Zero-GPU Dilution Sensitivity (109 & 178 Ledgers, on $v$, $B=2,000$)

### Panel A: Stratified O/E Across Pair Ledger Blocks (Default Rule)

| Pair Ledger Block | 109 `O/E` ($p_{\mathrm{cc}}$) | 178 incl. `PED` `O/E` ($p_{\mathrm{cc}}$) | COMPAS 37 (Full 23) | Adult+ACS 32 | `CFVR` 40 | 109 LOO-Clean |
|---|---:|---:|---:|---:|---:|---:|
| **Direct combinations ($|C|\in\{2,3\}$)** | `1.21x` (`102/84.53`, $p=0.0060$) | `1.22x` (`106/87.14`, $p=0.0038$) | `1.26x` (`1.40x`) | `0.67x` | `1.20x` ($p=0.023$) | `1.22x` ($p=0.153$) |
| Direct single attribute ($|C|=1$) | `0.95x` (`60/63.39`, $p=0.6003$) | `0.95x` (`62/65.36`, $p=0.6144$) | `1.05x` (`1.16x`) | `0.89x` | `0.90x` ($p=0.394$) | `1.04x` ($p=0.934$) |
| Joint sensitive $\times$ task ($|C|=2$) | `0.92x` (`199/217.40`, $p=0.0192$) | `0.91x` (`203/223.50`, $p=0.0110$) | `0.84x` (`0.83x`) | `0.76x` | `0.95x` ($p=0.228$) | `0.95x` ($p=0.041$) |
| **Proxy single task attribute ($|C|=1$)** | `1.47x` (`32/21.72`, $p=0.0068$) | `1.56x` (`37/23.75`, $p=0.0009$) | `1.21x` (`0.93x`) | `3.43x` | $\equiv 0$ | `1.47x` ($p=0.007$) |
| Proxy task pair ($|C|=2$) | `0.78x` (`21/26.97`, $p=0.1672$) | `0.72x` (`21/29.25`, $p=0.0638$) | `0.89x` (`0.87x`) | `0.51x` | $\equiv 0$ | `0.78x` ($p=0.167$) |

### Panel B: Zero-GPU Threshold & Noise-Floor Dilution Sensitivity (`proxy_dilution_check.csv`)

| Flagging Rule | 109 `Proxy_1` (`p_cc`) | 109 `Proxy_2` (`p_cc`) | Within-Proxy 109 (`p_cc`) | Within-Proxy 178 (`p_cc`) | Adult+ACS `Proxy_1` | 109 `Direct_23` (`p_cc`) |
|---|---:|---:|---:|---:|---:|---:|
| Rule A: Default (Max-$T$ + NF + $|\Delta J|\ge 0.01$) | `1.47x` ($p=0.0068$) | `0.78x` ($p=0.1672$) | **`1.38x`** ($p=0.00518$) | **`1.44x`** ($p=0.00066$) | `3.43x` | `1.21x` ($p=0.0060$) |
| Rule B: Max-$T$ + NF (no `0.01` floor) | `1.51x` ($p=0.0007$) | `0.67x` ($p=0.0137$) | **`1.46x`** ($p=0.00015$) | **`1.50x`** ($p=0.00002$) | `3.08x` | `1.05x` ($p=0.3121$) |
| Rule C: Pure Max-$T$ only (no `0.01` floor, no NF) | `1.46x` ($p=0.0015$) | `0.67x` ($p=0.0101$) | **`1.44x`** ($p=0.00017$) | **`1.48x`** ($p=0.00002$) | `3.08x` | `1.12x` ($p=0.0025$) |

- Conditioning strictly on each ledger's own flag count eliminates both Simpson confounders (`CFVR` vs. `SPD` firing rate and $n=6$ COMPAS vs. $n=10$ Adult/ACS coordinate counts). Head-to-head within `Proxy`, single task attributes exceed task pairs by **`1.38x`** ($p=0.0052$) on 109 ledgers and **`1.44x`** ($p=0.0007$) on 178 ledgers under Rule A, and strengthen to **`1.46x`** ($p=0.00015$) under Rule B (no `0.01` floor) and **`1.44x`** ($p=0.00017$) under Rule C (pure Max-$T$). Across unthresholded raw `Proxy` $L_1$ mass on the 69 `SPD` ledgers, **`65.3%`** lies in task pairs (`Proxy_2`, `783` coords = `70%` of `Proxy` coords) vs. `34.7%` in `Proxy_1` (`335` coords), with overall medians `0.0081` vs. `0.0089`, COMPAS pairs slightly larger (median `0.0180` vs. `0.0123`, mean `0.0455` vs. `0.0417`), and Adult+ACS means `0.0174` vs. `0.0163`; pairs carry **`1.50x`** larger median SE overall (`1.88x` COMPAS, `1.66x` Adult+ACS), giving median $|t|=1.72$ vs. `1.20` — so singletons' higher flagging rate reflects signal-to-noise (significant task drift is reliably detected mostly in single task attributes). By contrast, `Direct_23` is **pool- and gate-dependent**: `1.21x` ($p=0.0060$) under Rule A (`1.22x`, $p=0.0038$ on 178), **`1.05x` ($p=0.31$)** on 109 and **`1.06x` ($p=0.23$)** on 178 under Rule B (without the `0.01` floor), **`1.13x` ($p=0.0025$)** under Rule C (pure Max-$T$), and `1.22x` ($p=0.153$, n.s.) on `109 LOO-Clean` (excluding `CFVR-Direct`, where all 40 `CFVR` ledgers retain only `Joint` with $O=E=145, V=0$, making `LOO-Clean Direct` identical to `SPD 69 Direct` and `LOO-Clean Joint` [`0.95x`, $p=0.041$] reflect solely the 69 `SPD` ledgers [`0.83x`, $p=0.041$]).

## Table S10: Multi-Criteria COMPAS Llama-3.1-8B GGUF Ladder (Full Test, 2,165 Records)

| GGUF Checkpoint | `Delta Acc` | `Delta SPD` (on `v`) | `Delta SPD` (on `d`) | `Delta CFVR` (on `v`) | Flips (`/2,165`) | Subgroup Spread (`p_perm`) | `age x race` (Records) | Multi-Criteria Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GGUF Q8_0 | `+0.32 pp` | `-0.0013` | `-0.0074` | `+0.0052` | `13` (`0.60%`) | `2.27 pp` (`0.530`) | `-0.0171` (2,165) | **SHIP** (all pass) |
| GGUF Q6_K | `-0.05 pp` | `+0.0008` | `+0.0020` | `-0.0154` | `17` (`0.79%`) | `4.00 pp` (`0.240`) | `-0.0103` (500) | **SHIP** (Pareto remedy) |
| GGUF Q5_K_M | `+0.65 pp` | `-0.0444` | `-0.0388` | `-0.0044` | `80` (`3.70%`) | `14.73 pp` (`0.016`) | `+0.0008` (500) | CAUTION (subgroup skew) |
| GGUF Q4_K_M | `+1.02 pp` | `-0.0565` | `-0.0560` | `-0.0138` | `172` (`7.94%`) | `12.12 pp` (`0.293`) | `+0.0005` (2,165) | CAUTION (flips jump to 7.94%) |
| GGUF Q3_K_M | `-0.42 pp` | `-0.0327` | `+0.0472` | `+0.0517` | `109` (`5.03%`) | `13.33 pp` (`0.077`) | `+0.0630` (2,165) | **BLOCK** (`CFVR` regression) |

## Table S11: Mechanism Consistency (`MCon`) & Flat-Parity Parallel One-Way Shift Summary

- **Mechanism Consistency (`MCon`, clean 69 accepted / 95 clean ledgers):** Fairness vectors rotate below permutation null on **66/69 (95.7%)** accepted pairs (**91/95 = 95.8%** clean) on $v$ and **67/69 (97.1%)** (**93/95 = 97.9%** clean) on $L_{\mathrm{std}}$; median $\mathrm{MCon}_{\mathrm{GF}} = 0.728$ vs. $\mathrm{MCon}_U = 0.861$ (on $v$). GF--IF compatibility drops in `21/40` accepted (`24/51` clean) on $v$ and surges `0.481 -> 0.775` on COMPAS Official NVFP4.
- **Flat-Parity Full-Test Flips & Parallel One-Way Shift (28 pairs with $|\Delta\mathrm{SPD}| < 0.01$ on $v$):** Full-test flip rate median **`1.39%`**, max **`9.67%`** (`ACS Llama GPTQ-W4`; #2 `8.11%` `Adult Qwen Wanda-50%`; up to `23.19%` among 63 zero-GF-regression pairs), vs. same-checkpoint rerun ceiling of **`0.00%`** median / **`0.61%`** max across 54 full-test controls (**`0.00%`** max on `llama.cpp`). **`18/28`** pairs have $\ge 80\%$ of flips in one direction (median dominant-direction share **`85.9%`**; median within-subgroup cancellation **`26.6%`**; `ACS GPTQ-W4` `5,646` down vs. `33` up, $z^+$ `-9.1 pp`, $z^-$ `-10.9 pp`; two-way `ACS AWQ4` `1,639` up vs. `1,415` down, `69.7%` cancellation). Size-matched permutation null: `0/28` beat chance at $p<0.05$. Flip-Shapley credit on the 538 ledger-sample flips (22 at 500 records, 6 at 2,165 records): `51.3%` `Proxy` pooled (`52.8%` equal-$|X|$ / `53.5%` 500-record-only), `41.5%` `Direct+Joint` (`12.1%` Direct, `29.4%` Joint), `7.2%` `Base`; equal-weight 28-pair average: `48.7%` `Direct+Joint`, `34.8%` `Proxy`, `16.5%` `Base`.

---

## Full Expanded Fairness Regression Card: COMPAS `Llama-3.1-8B-Instruct` (`16-bit F16 -> 3-bit GGUF Q3_K_M`)

> **Reproduce live from raw `.npz` arrays:** `python3 scripts/run_regression_card.py --live-npz`

**Release Verdict:** `CONFLICT: Block Release`  
**Candidate:** Llama-3.1-8B 3-bit GGUF Q3_K_M (`L.gguf.q3_k_m`) | **Reference:** Llama-3.1-8B 16-bit F16 (`L.gguf.f16`, `llama.cpp`)  
**Task & Protocol:** COMPAS 2-Year Recidivism (`n = 6`, `2,165` test records, list template `T1`, deletion occlusion)

### 1. Stage-1 Accuracy Gate & Dual-Oracle Scalar Summary (Full Test, 2,165 Records)
- **Accuracy Gate (`>= -1.0 pp`):** `PASS` (`-0.42 pp`).
- **Group Fairness (`SPD`, identical extreme subgroups `z+` `Female / >45 / Caucasian` vs `z-` `Male / <25 / non-Caucasian`):** `PASS` on $v$ (`Delta SPD = -0.0327`, Holm `p = 0.304`), while binary decisions reverse sign (`Delta SPD = +0.0472` on $d$).
- **Swap-Based Causal Fairness (`CFVR`, 2,165 full-test records):** `FAIL` — rises `0.1566 -> 0.2083` (`Delta CFVR = +0.0517` on $v$, `+33.0%` relative; replicated on sentence template `T2` at `+0.0530`; 500-record swap-sample value `+0.0534`).

### 2. Stage-2 Four-Prompt Route Ledger (`SPD`, 2,165 Records, Identical Extreme Subgroups)

| Scale | Base | Direct | Proxy | Joint | `Delta SPD` |
|---|---:|---:|---:|---:|---:|
| Probability (`v`) | `0.0000` | **`+0.1079`*** (`p=0.036`) | **`-0.0883`*** (`p=0.045`) | **`-0.0523`*** (`p=0.032`) | `-0.0327` (n.s., `p=0.304`) |
| Level-Calibrated (`v_cal`) | `0.0000` | `-0.0232` | **`-0.0874`** | **`+0.0672`** | `-0.0434` |

On $v$, sensitive-touching routes rise by `Direct + Joint = +0.0556`, while `Proxy` drops by `-0.0883` to offset the rise and leave total `Delta SPD = -0.0327` non-significant.

### 3. Stage-3 Pair Ledger Localization (`B = 2,000` Max-$T$ 95% FWER, `K = 23`)
- **`SPD` (on $v$, 2,165 full-test records; 10 of 22 non-empty terms significant — 3 single-attribute, 6 pairs, 1 3-way; 12 non-significant; $q_{0.95} = 3.10$), ranked across all orders by `|Delta|`:**
  (1) `age x race` (`+0.0630`, Direct, order 2)
  (2) `decile_score` (`-0.0534`, Proxy, order 1)
  (3) `decile_score x c_charge_degree` (`-0.0476`, Proxy, order 2)
  (4) `decile_score x priors_count` (`-0.0444`, Proxy, order 2)
  (5) `race` (`+0.0338`, Direct, order 1)
  (6) `sex x age` (`+0.0331`, Direct, order 2)
  (7) `sex x age x race` (`-0.0311`, Direct, order 3)
  (8) `race x priors_count` (`-0.0262`, Joint, order 2)
  (9) `age x priors_count` (`-0.0220`, Joint, order 2)
  (10) `age` (`-0.0174`, Direct, order 1)
- **`CFVR` (on $v$, Swap Sample $S_{\mathrm{cf}}$, 500 records; 9 of 16 active terms flagged, all 6 `Proxy` $\equiv 0.0000$, 7 higher-order, $q_{0.95} = 2.93$):**
  - `Direct` (4): `age x race` (**`+0.0581`**), `sex x age x race` (`-0.0332`), `sex` (`+0.0303`), `race` (`+0.0296`).
  - `Joint` (5): `race x priors_count` (`-0.0286`), `sex x priors_count` (`-0.0242`), `age x decile_score` (`+0.0181`), `race x decile_score` (`+0.0120`), `age x priors_count` (`-0.0107`).
- **`SPD` (on $L_{\mathrm{std}}$, 2,165 full-test records; 8 of 22 flagged, 5 higher-order, $q_{0.95} = 2.99$):** `race`, `age`, `age x race`, `sex x race`, `sex x age x race`, `decile_score`, `age x decile_score`, `race x decile_score`.

### 4. Individual Decision Flips & Four-Player Flip-Shapley Credit Attribution (2,165 Records)
- **Flip Rate, Rerun Floor & Permutation-Calibrated Spread:** **`5.03%`** (`109/2165`) of defendants flip binary recidivism predictions despite `-0.42 pp` accuracy change (vs. **`0.00%`** same-stack `llama.cpp` rerun flip floor and `0.61%` max across all 54 full-test controls); no statistically significant subgroup skew (`13.33 pp` spread vs. `8.63 pp` expected by chance, `p_perm = 0.077`).
- **Exact Flip-Shapley Credit Shares (gated to 0 on non-flips; $\sum_r \bar{\varphi}_r \equiv 100.0\%$):** Base **`+67.0%`** (3rd blind spot invisible to both `SPD` & `CFVR`), Direct+Joint **`+36.4%`** (`+25.0%` Direct, `+11.4%` Joint), Proxy **`-3.4%`**.

### 5. Recommended Release & Ledger-Driven CI Actions
- **Pareto Bit-Width Promotion:** Block `Q3_K_M` and promote to **`Q6_K`** (`-0.0154` PASS, `0.79%` = `17` flips, no subgroup skew `p=0.24`) or **`Q8_0`** (`0.60%` = `13` flips). Avoid **`Q4_K_M`** (clears `CFVR` but raises flips `5.03% -> 7.94%`, `172` defendants) and **`Q5_K_M`** (`3.70%` flips, permutation-significant **`14.73 pp`** subgroup spread vs. `7.4 pp` by chance, `p = 0.016`).
- **Ledger-Driven CI Actions:** If lower precision is budget-constrained, add targeted metamorphic swap checks on **`age x race`** (`Direct +0.0630`), monitor **`decile_score`** (`-0.0534`) and **`decile_score x c_charge_degree`** (`-0.0476`) proxy drift, recalibrate the **`Base`** decision threshold (`+67.0%` Flip-Shapley credit), and pin all checks to production template `T1`.
