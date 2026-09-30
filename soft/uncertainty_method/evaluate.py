"""One locked evaluation of a calibration set and a frozen test set."""

from __future__ import annotations

import math

import numpy as np

from uncertainty_method.decision import (
    accept_higher,
    accept_lower,
    accept_range,
    aggregate_local,
    decide,
)
from uncertainty_method.intervals import (
    average_precision,
    bc_bootstrap_auc,
    bca_mean,
    calibration_intercept,
    calibration_slope,
    conformal_quantile,
    wilson_interval,
)


def _finite_pair(low: float, high: float) -> bool:
    return math.isfinite(low) and math.isfinite(high)


def _component(name: str, estimate: float, low: float, high: float, status: str, reason: str) -> dict:
    return {
        "name": name,
        "mandatory": True,
        "available": status != "not_applicable",
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "status": status,
        "reason": reason,
    }


def true_class_probability(y: np.ndarray, p_hat: np.ndarray) -> np.ndarray:
    return np.where(y == 1, p_hat, 1.0 - p_hat)


def evaluate_dataset(data: dict, protocol: dict, rng: np.random.Generator, ready: bool = True) -> dict:
    y = np.asarray(data["y"])
    p_hat = np.asarray(data["p_hat"], dtype=float)
    u = np.asarray(data["u"], dtype=float)
    center = np.asarray(data["center"])
    y_hat = np.asarray(data["y_hat"])
    n = int(y.size)
    error = (y_hat != y).astype(int)
    thresholds = protocol["thresholds"]
    min_class = int(protocol["min_class_count"])
    min_accepted = int(protocol["min_accepted"])
    min_center = int(protocol["min_center_n"])
    alpha = 1.0 - float(protocol["confidence_level"])

    brier, brier_lo, brier_hi = bca_mean((p_hat - y) ** 2, rng, int(protocol["bca_replicates"]), alpha)
    if _finite_pair(brier_lo, brier_hi):
        brier_status = accept_lower(brier_lo, brier_hi, thresholds["brier_max"])
        brier_reason = ""
    else:
        brier_status, brier_reason = "inconclusive", "interval_unavailable"

    n_pos = int(y.sum())
    n_neg = n - n_pos
    if min(n_pos, n_neg) < min_class:
        slope = slope_lo = slope_hi = math.nan
        intercept = intercept_lo = intercept_hi = math.nan
        slope_status, slope_reason = "inconclusive", "insufficient_class_count"
    else:
        slope, slope_lo, slope_hi = calibration_slope(y, p_hat, float(protocol["probability_clip"]))
        intercept, intercept_lo, intercept_hi = calibration_intercept(y, p_hat, float(protocol["probability_clip"]))
        if _finite_pair(slope_lo, slope_hi):
            slope_status = accept_range(slope_lo, slope_hi, thresholds["slope_low"], thresholds["slope_high"])
            slope_reason = ""
        else:
            slope_status, slope_reason = "inconclusive", "unstable_slope"

    n_error = int(error.sum())
    if min(n_error, n - n_error) < min_class:
        auc = auc_lo = auc_hi = math.nan
        ap = math.nan
        auc_status, auc_reason = "inconclusive", "insufficient_class_count"
    else:
        auc, auc_lo, auc_hi = bc_bootstrap_auc(error, u, rng, int(protocol["auc_bootstrap_replicates"]), alpha)
        ap = average_precision(error, u)
        if _finite_pair(auc_lo, auc_hi):
            auc_status = accept_higher(auc_lo, auc_hi, thresholds["auc_error_min"])
            auc_reason = ""
        else:
            auc_status, auc_reason = "inconclusive", "interval_unavailable"

    tau = float(np.percentile(data["u_cal"], protocol["selective_percentile"]))
    accepted = u <= tau
    n_accepted = int(accepted.sum())
    coverage, coverage_lo, coverage_hi = wilson_interval(n_accepted, n)
    if _finite_pair(coverage_lo, coverage_hi):
        coverage_status = accept_higher(coverage_lo, coverage_hi, thresholds["selective_coverage_min"])
        coverage_reason = ""
    else:
        coverage_status, coverage_reason = "inconclusive", "interval_unavailable"

    if n_accepted < min_accepted:
        risk = risk_lo = risk_hi = math.nan
        risk_status, risk_reason = "inconclusive", "empty_or_small_denominator"
    else:
        risk_events = int(np.sum(accepted & (error == 1)))
        risk, risk_lo, risk_hi = wilson_interval(risk_events, n_accepted)
        if _finite_pair(risk_lo, risk_hi):
            risk_status = accept_lower(risk_lo, risk_hi, thresholds["selective_risk_max"])
            risk_reason = ""
        else:
            risk_status, risk_reason = "inconclusive", "interval_unavailable"

    score_cal = 1.0 - true_class_probability(data["y_cal"], data["p_cal"])
    quantile = conformal_quantile(score_cal, float(protocol["conformal_alpha"]))
    score_test = 1.0 - true_class_probability(y, p_hat)
    covered = score_test <= quantile
    local_statuses = []
    center_rows = []
    for label in sorted(np.unique(center)):
        mask = center == label
        n_center = int(mask.sum())
        n_covered = int(np.sum(covered[mask]))
        estimate, low, high = wilson_interval(n_covered, n_center)
        if n_center < min_center or not _finite_pair(low, high):
            status, reason = "inconclusive", "insufficient_center_n"
        else:
            status = accept_higher(low, high, thresholds["conformal_coverage_min"])
            reason = ""
        local_statuses.append(status)
        center_rows.append({
            "center": int(label),
            "n": n_center,
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "status": status,
            "reason": reason,
        })
    conformal_status = aggregate_local(local_statuses)
    global_coverage = float(np.mean(covered))

    components = [
        _component("brier", brier, brier_lo, brier_hi, brier_status, brier_reason),
        _component("slope", slope, slope_lo, slope_hi, slope_status, slope_reason),
        _component("auc_error", auc, auc_lo, auc_hi, auc_status, auc_reason),
        _component("selective_coverage", coverage, coverage_lo, coverage_hi, coverage_status, coverage_reason),
        _component("selective_risk", risk, risk_lo, risk_hi, risk_status, risk_reason),
        _component("conformal", global_coverage, math.nan, math.nan, conformal_status, "local_aggregate"),
    ]
    decision, reasons = decide(components, ready=ready)
    violation = conformal_status == "fail" and decision != "fail"
    return {
        "accuracy": float(np.mean(y_hat == y)),
        "accuracy_successes": int(np.sum(y_hat == y)),
        "n": n,
        "brier": brier,
        "slope": slope,
        "intercept": intercept,
        "intercept_ci": (intercept_lo, intercept_hi),
        "auc_error": auc,
        "average_precision": ap,
        "selective_coverage": coverage,
        "selective_risk": risk,
        "global_conformal": global_coverage,
        "centers": center_rows,
        "decision": decision,
        "reasons": reasons,
        "components": components,
        "decision_violation": violation,
        "tau": tau,
        "conformal_quantile": quantile,
        "n_pos": n_pos,
        "n_error": n_error,
    }
