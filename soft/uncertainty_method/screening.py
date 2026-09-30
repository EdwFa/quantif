"""Screening passport: task metrics, their intervals, and Δ_U of case closure."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from uncertainty_method.decision import (
    accept_higher,
    accept_lower,
    accept_range,
    aggregate_local,
    decide,
)
from uncertainty_method.generator import assign_centers, logit, sample_binary, uncertainty_score
from uncertainty_method.intervals import (
    bc_bootstrap_auc,
    calibration_slope,
    conformal_quantile,
    wilson_interval,
)
from uncertainty_method.evaluate import _component, _finite_pair, true_class_probability


CLINICAL_IDS = ("sensitivity", "npv")
DELTA_IDS = (
    "slope",
    "auc_miss",
    "closure_risk",
    "conformal_centers",
)


def operating_threshold(y: np.ndarray, p_hat: np.ndarray, target_sensitivity: float = 0.90) -> float:
    """Largest threshold on calibration with empirical sensitivity at least `target_sensitivity`."""
    positives = np.asarray(p_hat, dtype=float)[np.asarray(y) == 1]
    n_pos = int(positives.size)
    if n_pos == 0:
        return math.nan
    n_required = math.ceil(float(target_sensitivity) * n_pos)
    if n_required > n_pos:
        return math.nan
    order = np.sort(positives)
    return float(order[n_pos - n_required])


def hard_call(p_hat: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(p_hat, dtype=float) >= threshold).astype(int)


def _wilson_component(name: str, successes: int, n: int, *, higher: bool, threshold: float, min_n: int) -> dict:
    estimate, low, high = wilson_interval(successes, n)
    if n < min_n or not _finite_pair(low, high):
        status, reason = "inconclusive", "insufficient_denominator"
    elif higher:
        status, reason = accept_higher(low, high, threshold), ""
    else:
        status, reason = accept_lower(low, high, threshold), ""
    return _component(name, estimate, low, high, status, reason)


def evaluate_screening(data: dict, protocol: dict, rng: np.random.Generator) -> dict:
    """Point, 95% interval, and three-way status for the screening passport."""
    passport = protocol["screening_passport"]
    y = np.asarray(data["y"]).astype(int)
    p_hat = np.asarray(data["p_hat"], dtype=float)
    u = np.asarray(data["u"], dtype=float)
    center = np.asarray(data["center"])
    n = int(y.size)
    clip = float(protocol["probability_clip"])
    alpha = 1.0 - float(protocol["confidence_level"])
    min_class = int(protocol["min_class_count"])
    min_accepted = int(protocol["min_accepted"])
    min_center = int(protocol["min_center_n"])
    min_miss = int(passport["min_false_negatives"])
    rules = passport["delta_u"]
    aggregate_rules = passport["aggregate_outside_delta_u"]

    threshold = operating_threshold(
        data["y_cal"],
        data["p_cal"],
        float(passport.get("target_sensitivity", 0.90)),
    )
    operating_ready = math.isfinite(threshold)
    y_hat = hard_call(p_hat, threshold) if operating_ready else np.full(n, -1, dtype=int)
    referred = y_hat == 1
    negative = y_hat == 0
    n_pos = int(np.sum(y == 1))
    n_neg_call = int(negative.sum())
    true_positive = int(np.sum(referred & (y == 1)))
    true_negative_call = int(np.sum(negative & (y == 0)))
    false_negative = int(np.sum(negative & (y == 1)))

    if operating_ready:
        sensitivity = _wilson_component(
            "sensitivity",
            true_positive,
            n_pos,
            higher=True,
            threshold=float(aggregate_rules["sensitivity_wilson_lower_min"]),
            min_n=1,
        )
        npv = _wilson_component(
            "npv",
            true_negative_call,
            n_neg_call,
            higher=True,
            threshold=float(aggregate_rules["npv_wilson_lower_min"]),
            min_n=1,
        )
    else:
        sensitivity = _component("sensitivity", math.nan, math.nan, math.nan, "inconclusive", "operating_point_unavailable")
        npv = _component("npv", math.nan, math.nan, math.nan, "inconclusive", "operating_point_unavailable")

    n_pos_fit = n_pos
    n_neg_fit = n - n_pos
    if min(n_pos_fit, n_neg_fit) < min_class:
        slope = slope_lo = slope_hi = math.nan
        slope_status, slope_reason = "inconclusive", "insufficient_class_count"
    else:
        slope, slope_lo, slope_hi = calibration_slope(y, p_hat, clip)
        if _finite_pair(slope_lo, slope_hi):
            slope_status = accept_range(slope_lo, slope_hi, rules["slope_range"][0], rules["slope_range"][1])
            slope_reason = ""
        else:
            slope_status, slope_reason = "inconclusive", "unstable_slope"

    if not operating_ready:
        auc = auc_lo = auc_hi = math.nan
        auc_status, auc_reason = "inconclusive", "operating_point_unavailable"
    elif min(false_negative, n_neg_call - false_negative) < min_miss:
        auc = auc_lo = auc_hi = math.nan
        auc_status, auc_reason = "inconclusive", "insufficient_false_negatives"
    else:
        auc, auc_lo, auc_hi = bc_bootstrap_auc(
            y[negative],
            u[negative],
            rng,
            int(protocol["auc_bootstrap_replicates"]),
            alpha,
        )
        if _finite_pair(auc_lo, auc_hi):
            auc_status = accept_higher(auc_lo, auc_hi, float(rules["auc_false_negative_lower_min"]))
            auc_reason = ""
        else:
            auc_status, auc_reason = "inconclusive", "interval_unavailable"

    tau = float(np.percentile(data["u_cal"], protocol["selective_percentile"]))
    closed = negative & (u <= tau) if operating_ready else np.zeros(n, dtype=bool)
    n_closed = int(closed.sum())
    if not operating_ready or n_closed < min_accepted:
        risk = risk_lo = risk_hi = math.nan
        risk_status, risk_reason = "inconclusive", "empty_or_small_denominator"
    else:
        risk_events = int(np.sum(closed & (y == 1)))
        risk, risk_lo, risk_hi = wilson_interval(risk_events, n_closed)
        if _finite_pair(risk_lo, risk_hi):
            risk_status = accept_lower(risk_lo, risk_hi, float(rules["closure_risk_upper_max"]))
            risk_reason = ""
        else:
            risk_status, risk_reason = "inconclusive", "interval_unavailable"

    score_cal = 1.0 - true_class_probability(data["y_cal"], data["p_cal"])
    quantile = conformal_quantile(score_cal, float(protocol["conformal_alpha"]))
    score_test = 1.0 - true_class_probability(y, p_hat)
    covered = score_test <= quantile

    positive = y == 1
    n_positive = int(positive.sum())
    n_positive_covered = int(np.sum(covered & positive))
    pos_est, pos_lo, pos_hi = wilson_interval(n_positive_covered, n_positive)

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
            status = accept_higher(low, high, float(rules["per_center_coverage_lower_min"]))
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

    clinical = [sensitivity, npv]
    delta = [
        _component("slope", slope, slope_lo, slope_hi, slope_status, slope_reason),
        _component("auc_miss", auc, auc_lo, auc_hi, auc_status, auc_reason),
        _component("closure_risk", risk, risk_lo, risk_hi, risk_status, risk_reason),
        _component("conformal_centers", float(np.mean(covered)), math.nan, math.nan, conformal_status, "local_aggregate"),
    ]
    clinical_decision, clinical_reasons = decide(clinical, ready=operating_ready)
    delta_decision, delta_reasons = decide(delta, ready=True)
    return {
        "n": n,
        "n_pos": n_pos,
        "prevalence": float(np.mean(y)),
        "operating_threshold": threshold,
        "tau": tau,
        "false_negatives": false_negative,
        "n_negative_calls": n_neg_call,
        "n_closed": n_closed,
        "conformal_quantile": quantile,
        "pooled_positive_coverage": pos_est,
        "pooled_positive_coverage_interval": (pos_lo, pos_hi),
        "clinical": clinical,
        "delta": delta,
        "centers": center_rows,
        "clinical_decision": clinical_decision,
        "clinical_reasons": clinical_reasons,
        "delta_decision": delta_decision,
        "delta_reasons": delta_reasons,
    }


def make_screening_systems(
    rng: np.random.Generator,
    protocol: dict,
    *,
    n_cal: int,
    n_test: int,
    intercept: float,
    centers: list[int],
) -> dict[str, dict]:
    """Three systems on one latent sample: calibrated, overconfident, random score."""
    signal = float(protocol["signal"])
    clip = float(protocol["probability_clip"])
    y_cal, p_cal, _ = sample_binary(rng, n_cal, signal, intercept, 1.0, clip)
    y, p_base, _ = sample_binary(rng, n_test, signal, intercept, 1.0, clip)
    center = assign_centers(rng, n_test, centers)
    over_cal = 1.0 / (1.0 + np.exp(-np.clip(3.0 * logit(p_cal, clip), -30.0, 30.0)))
    over_test = 1.0 / (1.0 + np.exp(-np.clip(3.0 * logit(p_base, clip), -30.0, 30.0)))
    specs = {
        "calibrated": (p_cal, uncertainty_score(p_cal), p_base, uncertainty_score(p_base)),
        "overconfident": (over_cal, uncertainty_score(over_cal), over_test, uncertainty_score(over_test)),
        "random_score": (p_cal, rng.random(n_cal), p_base, rng.random(n_test)),
    }
    systems = {}
    for name, (p_calibration, u_calibration, p_test, u_test) in specs.items():
        systems[name] = {
            "y_cal": y_cal,
            "p_cal": p_calibration,
            "u_cal": u_calibration,
            "y": y,
            "p_hat": p_test,
            "u": u_test,
            "center": center,
        }
    return systems


def _json_number(value: float) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _metric_record(component: dict, *, role: str, title: str, event: str, requirement: str) -> dict:
    return {
        "id": component["name"],
        "role": role,
        "title": title,
        "event": event,
        "requirement": requirement,
        "point": _json_number(component["estimate"]),
        "interval": [_json_number(component["ci_low"]), _json_number(component["ci_high"])],
        "uncertainty": component["status"],
        "reason": component["reason"],
    }


def screening_report(result: dict, *, system: str) -> dict:
    """Four-part result: nomenclature, points, intervals, uncertainty of those estimates."""
    catalog = {
        "sensitivity": ("clinical_task", "Чувствительность", "целевые случаи", "нижняя граница ≥ 0,80"),
        "npv": ("clinical_task", "Прогностичность отрицательного результата", "результат «не направлять»", "нижняя граница ≥ 0,95"),
        "slope": ("uncertainty", "Наклон калибровки", "регрессия метки на логит вероятности", "интервал внутри [0,75; 1,25]"),
        "auc_miss": ("uncertainty", "AUC по пропускам", "целевое состояние среди результатов «не направлять»", "нижняя граница ≥ 0,60"),
        "closure_risk": ("uncertainty", "Риск закрытия", "целевое состояние среди автоматически закрытых", "верхняя граница ≤ 0,05"),
    }
    rows = []
    for component in result["clinical"] + result["delta"]:
        if component["name"] == "conformal_centers":
            continue
        role, title, event, requirement = catalog[component["name"]]
        rows.append(_metric_record(component, role=role, title=title, event=event, requirement=requirement))
    center_uncertainty = []
    for row in result["centers"]:
        center_id = f"center_{row['center']}"
        center_uncertainty.append({
            "center": row["center"],
            "n": row["n"],
            "point": _json_number(row["estimate"]),
            "interval": [_json_number(row["ci_low"]), _json_number(row["ci_high"])],
            "uncertainty": row["status"],
        })
        rows.append({
            "id": center_id,
            "role": "uncertainty",
            "title": f"Покрытие центра {row['center']}",
            "event": "заранее указанный центр",
            "requirement": "нижняя граница ≥ 0,85",
            "point": _json_number(row["estimate"]),
            "interval": [_json_number(row["ci_low"]), _json_number(row["ci_high"])],
            "uncertainty": row["status"],
            "reason": row["reason"],
        })
    return {
        "system": system,
        "n": result["n"],
        "prevalence": result["prevalence"],
        "operating_threshold": _json_number(result["operating_threshold"]),
        "false_negatives": result["false_negatives"],
        "n_closed": result["n_closed"],
        "nomenclature": [
            {"id": row["id"], "role": row["role"], "title": row["title"], "event": row["event"], "requirement": row["requirement"]}
            for row in rows
        ],
        "point_estimates": {row["id"]: row["point"] for row in rows},
        "interval_estimates": {row["id"]: row["interval"] for row in rows},
        "uncertainty_quantification": {
            "by_metric": {row["id"]: row["uncertainty"] for row in rows},
            "centers": center_uncertainty,
            "clinical_task": result["clinical_decision"],
            "clinical_reasons": result["clinical_reasons"],
            "delta_u": result["delta_decision"],
            "delta_reasons": result["delta_reasons"],
        },
        "pooled_positive_coverage": {
            "point": _json_number(result["pooled_positive_coverage"]),
            "interval": [
                _json_number(result["pooled_positive_coverage_interval"][0]),
                _json_number(result["pooled_positive_coverage_interval"][1]),
            ],
            "in_decision": False,
        },
    }


def run_screening(protocol: dict, rng: np.random.Generator | None = None) -> dict:
    passport = protocol["screening_passport"]
    rng = rng or np.random.default_rng(int(passport["seed"]))
    systems = make_screening_systems(
        rng,
        protocol,
        n_cal=int(passport["n_cal"]),
        n_test=int(passport["n_test"]),
        intercept=float(passport["intercept"]),
        centers=[int(count) for count in passport["centers"]],
    )
    reports = []
    for name, data in systems.items():
        # Separate interval RNGs so a system's bootstrap does not depend on the others' order.
        interval_rng = np.random.default_rng(int(passport["seed"]) + 1009 * (1 + reports.__len__()))
        reports.append(screening_report(evaluate_screening(data, protocol, interval_rng), system=name))
    return {
        "seed": int(passport["seed"]),
        "intercept": float(passport["intercept"]),
        "n_cal": int(passport["n_cal"]),
        "n_test": int(passport["n_test"]),
        "centers": passport["centers"],
        "systems": reports,
    }


def write_screening(protocol_path: Path, output_dir: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    payload = run_screening(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "screening_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload
