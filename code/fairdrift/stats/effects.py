"""Effect sizes, additive Type II ANOVA, and deployment thresholds."""
from __future__ import annotations

import numpy as np


def cliffs_delta(first, second):
    """Return P(first > second) - P(first < second), retaining ties."""
    a, b = np.asarray(first, dtype=float).reshape(-1), np.sort(np.asarray(second, dtype=float).reshape(-1))
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Cliff's delta requires two nonempty finite samples")
    greater = np.searchsorted(b, a, side="left").sum()
    smaller = (len(b) - np.searchsorted(b, a, side="right")).sum()
    value = float((greater - smaller) / (len(a) * len(b)))
    return {"delta": value, "large_effect": abs(value) >= .428, "n_first": len(a), "n_second": len(b)}


def distribution_comparison(first, second):
    from scipy.stats import mannwhitneyu
    result = cliffs_delta(first, second)
    test = mannwhitneyu(first, second, alternative="two-sided", method="auto")
    return {**result, "mann_whitney_U": float(test.statistic), "p_two_sided": float(test.pvalue)}


def type_ii_anova(response, factors):
    """Type II main effects for an additive categorical model.

    Each term is tested against the model containing all other main effects.
    This equals Type II ANOVA for a model without interactions. Rank-deficient
    terms are explicitly non-estimable; no interactions or causal claim is made.
    """
    from scipy.stats import f as f_distribution
    y = np.asarray(response, dtype=float).reshape(-1)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("ANOVA response must be finite and nonempty")
    blocks, levels = {}, {}
    for name, observed in factors.items():
        values = np.asarray(observed).reshape(-1)
        if len(values) != len(y):
            raise ValueError("ANOVA factor lengths differ")
        categories = sorted(set(map(str, values)))
        levels[name] = categories
        blocks[name] = np.column_stack([np.asarray(list(map(str, values))) == level for level in categories[1:]]).astype(float) if len(categories) > 1 else np.empty((len(y), 0))
    def fit(excluded=None):
        design = np.column_stack([np.ones(len(y))] + [block for name, block in blocks.items() if name != excluded])
        fitted, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        return float(np.square(y - design @ fitted).sum()), int(rank)
    residual_ss, rank = fit()
    residual_df = len(y) - rank
    # Summing identical binary64 values can round their mean by one ULP.
    # A mathematically constant response has exactly zero total variation.
    total_ss = 0. if np.ptp(y) == 0 else float(np.square(y - y.mean()).sum())
    mse = residual_ss / residual_df if residual_df > 0 else float("nan")
    terms = {}
    for name in blocks:
        reduced_ss, reduced_rank = fit(name)
        df = rank - reduced_rank
        ss = max(0., reduced_ss - residual_ss)
        estimable = df > 0 and df == blocks[name].shape[1] and residual_df > 0
        if estimable and mse > 0:
            F = (ss / df) / mse
            p = float(f_distribution.sf(F, df, residual_df))
        elif estimable and mse == 0 and ss > 0:
            F, p = float("inf"), 0.
        else:
            F, p = float("nan"), float("nan")
        omega = (ss - df * mse) / (total_ss + mse) if estimable and total_ss + mse > 0 else float("nan")
        terms[name] = {"sum_sq": ss, "df": df, "F": F, "p": p, "omega2_untruncated": omega,
                       "omega2": max(0., omega) if np.isfinite(omega) else float("nan"),
                       "estimable": estimable, "levels": levels[name]}
    return {"model": "additive_categorical_main_effects", "terms": terms, "residual_ss": residual_ss,
            "residual_df": residual_df, "mse": mse, "total_ss": total_ss, "n": len(y)}


def matched_positive_rate_threshold(reference_L, variant_L):
    """Choose a strict-threshold variant rule nearest the reference positive rate.

    All values tied at the threshold receive the same decision. An exact match
    may be impossible when ties cross the target rank; that limitation is returned.
    """
    a, b = np.asarray(reference_L, dtype=float).reshape(-1), np.asarray(variant_L, dtype=float).reshape(-1)
    if a.shape != b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("threshold matching requires paired finite logits")
    target = int(np.sum(a > 0))
    unique = np.unique(b)
    candidates = np.concatenate(([np.nextafter(unique[0], -np.inf)], unique))
    counts = len(b) - np.searchsorted(np.sort(b), candidates, side="right")
    best = np.flatnonzero(np.abs(counts - target) == np.min(np.abs(counts - target)))
    chosen = min(best, key=lambda i: (abs(float(candidates[i])), float(candidates[i])))
    threshold = float(candidates[chosen])
    return {"threshold": threshold, "target_positive_count": target, "achieved_positive_count": int(counts[chosen]),
            "exact_match": bool(counts[chosen] == target), "target_positive_rate": target / len(a),
            "achieved_positive_rate": int(counts[chosen]) / len(a), "tie_rule": "L > threshold"}


def compression_effect(estimate, ci, noise_floor, practice_threshold, signed=True):
    """Apply §13 without confusing it with the weaker P0 G3 signal gate."""
    if noise_floor is None or ci is None or practice_threshold is None:
        return {"assessed": False, "pass": None, "reason": "missing_noise_ci_or_practical_threshold"}
    low, high = map(float, ci)
    interval_pass = (low > 0 or high < 0) if signed else (low > noise_floor or high < noise_floor)
    noise_pass = abs(float(estimate)) > noise_floor if signed else float(estimate) > noise_floor
    practice_pass = abs(float(estimate)) >= practice_threshold
    return {"assessed": True, "pass": bool(interval_pass and noise_pass and practice_pass),
            "ci_pass": bool(interval_pass), "noise_pass": bool(noise_pass), "practice_pass": bool(practice_pass),
            "practice_threshold": practice_threshold}


def cmh_test(tables):
    """Uncorrected CMH test for 2×2 tables, keeping each margin stratum."""
    from scipy.stats import chi2
    observed_minus_expected, variance, odds_numerator, odds_denominator, used = 0., 0., 0., 0., 0
    for table in np.asarray(tables, dtype=float):
        if table.shape != (2, 2) or np.any(table < 0) or not np.isfinite(table).all():
            raise ValueError("CMH tables must be finite nonnegative 2x2 counts")
        total = table.sum()
        if total <= 1:
            continue
        r0, r1 = table.sum(axis=1)
        c0, c1 = table.sum(axis=0)
        variance_term = r0 * r1 * c0 * c1 / (total ** 2 * (total - 1))
        if variance_term == 0:
            continue
        observed_minus_expected += table[0, 0] - r0 * c0 / total
        variance += variance_term
        odds_numerator += table[0, 0] * table[1, 1] / total
        odds_denominator += table[0, 1] * table[1, 0] / total
        used += 1
    statistic = observed_minus_expected ** 2 / variance if variance else float("nan")
    odds = odds_numerator / odds_denominator if odds_denominator else (float("inf") if odds_numerator else float("nan"))
    return {"chi_square": statistic, "p": float(chi2.sf(statistic, 1)) if variance else float("nan"),
            "common_odds_ratio": odds, "n_informative_strata": used, "continuity_correction": False,
            "estimable": bool(variance)}


def logistic_regression(outcome, predictors, names, max_iterations=1000):
    """Unpenalized binomial logit with observed information and Wald intervals.

    Return a diagnostic rather than coefficients for no events, collinearity,
    optimizer failure, or separation. Predictors are scaled internally and
    coefficients/standard errors are returned on the original input scale.
    """
    from scipy.optimize import minimize
    from scipy.special import expit
    from scipy.stats import norm
    y, X = np.asarray(outcome, dtype=float).reshape(-1), np.asarray(predictors, dtype=float)
    if X.ndim != 2 or len(y) != len(X) or X.shape[1] != len(names) or not np.isfinite(X).all() or not np.all((y == 0) | (y == 1)):
        raise ValueError("invalid logistic regression observations or predictors")
    if not len(y) or len(np.unique(y)) < 2:
        return {"status": "not_estimable", "reason": "no_outcome_variation", "n": len(y)}
    scales = np.std(X, axis=0)
    varying = scales > 0
    used_names = [name for name, selected in zip(names, varying) if selected]
    dropped = [name for name, selected in zip(names, varying) if not selected]
    means = np.mean(X[:, varying], axis=0)
    scaled = (X[:, varying] - means) / scales[varying]
    design = np.column_stack([np.ones(len(y)), scaled])
    if np.linalg.matrix_rank(design) < design.shape[1] or len(y) <= design.shape[1]:
        return {"status": "not_estimable", "reason": "rank_deficient_or_insufficient_residual_df", "n": len(y), "dropped_constant_predictors": dropped}
    def objective(beta):
        z = design @ beta
        return float(np.sum(np.logaddexp(0, z) - y * z))
    def gradient(beta):
        return design.T @ (expit(design @ beta) - y)
    fitted = minimize(objective, np.zeros(design.shape[1]), jac=gradient, method="BFGS", options={"maxiter": max_iterations, "gtol": 1e-7})
    beta = fitted.x
    p = expit(design @ beta)
    information = design.T @ ((p * (1 - p))[:, None] * design)
    if (not fitted.success and np.max(np.abs(gradient(beta))) > 1e-5) or np.max(np.abs(beta)) > 30 or np.linalg.cond(information) > 1e12:
        return {"status": "not_estimable", "reason": "nonconvergence_or_separation", "n": len(y), "optimizer_message": str(fitted.message), "dropped_constant_predictors": dropped}
    covariance = np.linalg.inv(information)
    transform = np.eye(len(beta))
    transform[1:, 1:] = np.diag(1 / scales[varying])
    transform[0, 1:] = -means / scales[varying]
    coefficients = transform @ beta
    standard_errors = np.sqrt(np.diag(transform @ covariance @ transform.T))
    records = []
    for name, value, se in zip(["intercept", *used_names], coefficients, standard_errors):
        records.append({"predictor": name, "coefficient": float(value), "standard_error": float(se), "ci_low": float(value - 1.95996398454 * se),
                        "ci_high": float(value + 1.95996398454 * se), "p_wald": float(2 * norm.sf(abs(value / se))), "odds_ratio": float(np.exp(value))})
    return {"status": "estimated", "n": len(y), "n_events": int(y.sum()), "terms": records, "log_likelihood": -objective(beta),
            "iterations": int(fitted.nit), "dropped_constant_predictors": dropped, "penalty": None}
