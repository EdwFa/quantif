"""Screening passport v2 (protocol amendment UNCERTAINTY-SCREENING-2026-02).

Changes against v1 (uncertainty_method.screening):
- tau is taken among calibration cases with result "do not refer";
- calibration-in-the-large (offset intercept) is a mandatory component;
- the share of misses returned to the physician replaces closure risk;
- coverage of the target class (Mondrian by class) is checked in each center.
The v1 decision is computed on the same data for comparison.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from uncertainty_method.decision import accept_higher, accept_lower, accept_range, aggregate_local, decide
from uncertainty_method.evaluate import _component, _finite_pair, true_class_probability
from uncertainty_method.generator import expit, logit, uncertainty_score
from uncertainty_method.intervals import (
    _wald,
    bc_bootstrap_auc,
    calibration_slope,
    conformal_quantile,
    wilson_interval,
)
from uncertainty_method.screening import hard_call, operating_threshold

SYSTEMS = ("calibrated", "overconfident", "random_score", "risk_underestimate", "center_b_degraded")
V2_IDS = ("slope", "citl", "auc_miss", "miss_return", "target_coverage_centers")
V1_IDS = ("slope", "auc_miss", "closure_risk_v1", "pooled_coverage_centers_v1")


# ---------------------------------------------------------------- estimators

def calibration_in_the_large(y: np.ndarray, p_hat: np.ndarray, clip: float = 1e-12) -> tuple[float, float, float]:
    """Wald interval for a in logit P(Y=1) = a + logit(p_hat) (offset model)."""
    y = np.asarray(y, dtype=float)
    offset = logit(np.asarray(p_hat, dtype=float), clip)
    a = 0.0
    info = math.nan
    for _ in range(50):
        mu = expit(a + offset)
        info = float(np.sum(mu * (1.0 - mu)))
        if not info > 0:
            return math.nan, math.nan, math.nan
        step = float(np.sum(y - mu)) / info
        a += step
        if abs(step) < 1e-12:
            break
    mu = expit(a + offset)
    info = float(np.sum(mu * (1.0 - mu)))
    if not info > 0:
        return math.nan, math.nan, math.nan
    return _wald(a, 1.0 / info)


def _wilson_status(successes: int, n: int, *, higher: bool, threshold: float, min_n: int, name: str) -> dict:
    estimate, low, high = wilson_interval(successes, n)
    if n < min_n or not _finite_pair(low, high):
        return _component(name, estimate, low, high, "inconclusive", "insufficient_denominator")
    status = accept_higher(low, high, threshold) if higher else accept_lower(low, high, threshold)
    return _component(name, estimate, low, high, status, "")


def _centers_component(name: str, covered: np.ndarray, mask_base: np.ndarray, center: np.ndarray,
                       threshold: float, min_n: int) -> tuple[dict, list[dict]]:
    rows, statuses = [], []
    for label in sorted(np.unique(center)):
        mask = mask_base & (center == label)
        n_c = int(mask.sum())
        k = int(np.sum(covered[mask]))
        est, lo, hi = wilson_interval(k, n_c)
        if n_c < min_n or not _finite_pair(lo, hi):
            status, reason = "inconclusive", "insufficient_center_n"
        else:
            status, reason = accept_higher(lo, hi, threshold), ""
        statuses.append(status)
        rows.append({"center": int(label), "n": n_c, "estimate": est, "ci_low": lo, "ci_high": hi,
                     "status": status, "reason": reason})
    overall = float(np.mean(covered[mask_base])) if mask_base.any() else math.nan
    return _component(name, overall, math.nan, math.nan, aggregate_local(statuses), "local_aggregate"), rows


# ---------------------------------------------------------------- evaluation

def evaluate_v2(data: dict, protocol: dict, rng: np.random.Generator, *, auc_replicates: int | None = None) -> dict:
    p = protocol
    rules = p["delta_u"]
    mins = p["minimums"]
    clip = float(p["probability_clip"])
    alpha = 1.0 - float(p["confidence_level"])
    auc_replicates = int(auc_replicates or p["auc_bootstrap_replicates"])

    y = np.asarray(data["y"]).astype(int)
    p_hat = np.asarray(data["p_hat"], dtype=float)
    u = np.asarray(data["u"], dtype=float)
    center = np.asarray(data["center"])
    y_cal = np.asarray(data["y_cal"]).astype(int)
    p_cal = np.asarray(data["p_cal"], dtype=float)
    u_cal = np.asarray(data["u_cal"], dtype=float)
    n = int(y.size)

    # Quality layer (outside Δ_U)
    t = operating_threshold(y_cal, p_cal, float(p["target_sensitivity"]))
    ready = math.isfinite(t)
    y_hat = hard_call(p_hat, t) if ready else np.full(n, -1)
    referred, negative = y_hat == 1, y_hat == 0
    miss = negative & (y == 1)
    n_miss = int(miss.sum())
    q = p["quality_layer"]
    sensitivity = _wilson_status(int(np.sum(referred & (y == 1))), int(np.sum(y == 1)), higher=True,
                                 threshold=float(q["sensitivity_wilson_lower_min"]), min_n=1, name="sensitivity")
    npv = _wilson_status(int(np.sum(negative & (y == 0))), int(negative.sum()), higher=True,
                         threshold=float(q["npv_wilson_lower_min"]), min_n=1, name="npv")

    # Calibration: slope and calibration-in-the-large
    if min(int(y.sum()), n - int(y.sum())) < int(mins["min_class_count"]):
        slope = _component("slope", math.nan, math.nan, math.nan, "inconclusive", "insufficient_class_count")
        citl = _component("citl", math.nan, math.nan, math.nan, "inconclusive", "insufficient_class_count")
    else:
        b, b_lo, b_hi = calibration_slope(y, p_hat, clip)
        st = accept_range(b_lo, b_hi, *rules["slope_range"]) if _finite_pair(b_lo, b_hi) else "inconclusive"
        slope = _component("slope", b, b_lo, b_hi, st, "" if _finite_pair(b_lo, b_hi) else "unstable_slope")
        a, a_lo, a_hi = calibration_in_the_large(y, p_hat, clip)
        st = accept_range(a_lo, a_hi, *rules["citl_range"]) if _finite_pair(a_lo, a_hi) else "inconclusive"
        citl = _component("citl", a, a_lo, a_hi, st, "" if _finite_pair(a_lo, a_hi) else "unstable_citl")

    # AUC of u for misses among "do not refer"
    if not ready or min(n_miss, int(negative.sum()) - n_miss) < int(mins["min_false_negatives"]):
        auc_miss = _component("auc_miss", math.nan, math.nan, math.nan, "inconclusive", "insufficient_false_negatives")
    else:
        est, lo, hi = bc_bootstrap_auc(y[negative], u[negative], rng, auc_replicates, alpha)
        st = accept_higher(lo, hi, float(rules["auc_miss_lower_min"])) if _finite_pair(lo, hi) else "inconclusive"
        auc_miss = _component("auc_miss", est, lo, hi, st, "")

    # Deferral: tau among calibration "do not refer"
    neg_cal = hard_call(p_cal, t) == 0 if ready else np.zeros(y_cal.size, dtype=bool)
    share = float(p["deferral"]["share_of_negative_results_returned"])
    tau = float(np.percentile(u_cal[neg_cal], 100.0 * (1.0 - share))) if neg_cal.any() else math.nan
    closed = negative & (u <= tau) if ready else np.zeros(n, dtype=bool)
    returned_miss = miss & ~closed
    miss_return = _wilson_status(int(returned_miss.sum()), n_miss, higher=True,
                                 threshold=float(rules["miss_return_lower_min"]),
                                 min_n=int(mins["min_false_negatives"]), name="miss_return")
    n_closed = int(closed.sum())
    cr_est, cr_lo, cr_hi = wilson_interval(int(np.sum(closed & (y == 1))), n_closed)

    # Mondrian-by-class conformal: coverage of the target class in each center
    score_cal_pos = 1.0 - p_cal[y_cal == 1]
    q_pos = conformal_quantile(score_cal_pos, float(rules["conformal_alpha"]))
    target_in_set = (1.0 - p_hat) <= q_pos
    target_cov, target_rows = _centers_component(
        "target_coverage_centers", target_in_set, y == 1, center,
        float(rules["target_coverage_per_center_lower_min"]), int(mins["min_center_target"]))

    delta_v2 = [slope, citl, auc_miss, miss_return, target_cov]
    decision_v2, reasons_v2 = decide(delta_v2, ready=True)
    quality_decision, quality_reasons = decide([sensitivity, npv], ready=ready)

    # ---- v1 passport on the same data (for comparison)
    tau_v1 = float(np.percentile(u_cal, 80.0))
    closed_v1 = negative & (u <= tau_v1) if ready else np.zeros(n, dtype=bool)
    n_closed_v1 = int(closed_v1.sum())
    if n_closed_v1 < 20:
        closure_v1 = _component("closure_risk_v1", math.nan, math.nan, math.nan, "inconclusive", "small")
    else:
        e, lo, hi = wilson_interval(int(np.sum(closed_v1 & (y == 1))), n_closed_v1)
        closure_v1 = _component("closure_risk_v1", e, lo, hi, accept_lower(lo, hi, 0.05), "")
    q_all = conformal_quantile(1.0 - true_class_probability(y_cal, p_cal), 0.10)
    covered_all = (1.0 - true_class_probability(y, p_hat)) <= q_all
    pooled_cov_v1, pooled_rows_v1 = _centers_component(
        "pooled_coverage_centers_v1", covered_all, np.ones(n, dtype=bool), center, 0.85, 20)
    delta_v1 = [slope, auc_miss, closure_v1, pooled_cov_v1]
    decision_v1, reasons_v1 = decide(delta_v1, ready=True)

    return {
        "n": n,
        "prevalence": float(y.mean()),
        "operating_threshold": t,
        "n_referred": int(referred.sum()),
        "n_negative": int(negative.sum()),
        "n_miss": n_miss,
        "tau": tau,
        "n_closed": n_closed,
        "n_returned": int(np.sum(negative & ~closed)),
        "n_miss_returned": int(returned_miss.sum()),
        "closure_risk": (cr_est, cr_lo, cr_hi),
        "conformal_quantile_target": q_pos,
        "pooled_target_coverage_v1": float(np.mean(covered_all[y == 1])) if np.any(y == 1) else math.nan,
        "quality": [sensitivity, npv],
        "quality_decision": quality_decision,
        "quality_reasons": quality_reasons,
        "delta_v2": delta_v2,
        "target_centers": target_rows,
        "decision_v2": decision_v2,
        "reasons_v2": reasons_v2,
        "v1": {
            "tau": tau_v1,
            "n_closed": n_closed_v1,
            "n_miss_returned": int(np.sum(miss & ~closed_v1)),
            "components": delta_v1,
            "centers": pooled_rows_v1,
            "decision": decision_v1,
            "reasons": reasons_v1,
        },
    }


# ---------------------------------------------------------------- systems

def make_systems_v2(rng: np.random.Generator, protocol: dict, extra_rng: np.random.Generator) -> dict[str, dict]:
    """Five systems on one latent sample.

    The draws from `rng` follow uncertainty_method.screening.make_screening_systems exactly,
    so the first three systems coincide with the v1 illustration at the same seed.
    Draws for the additional systems come from `extra_rng`.
    """
    clip = float(protocol["probability_clip"])
    signal, intercept = float(protocol["signal"]), float(protocol["intercept"])
    n_cal, n_test = int(protocol["n_cal"]), int(protocol["n_test"])
    counts = [int(c) for c in protocol["centers"]]

    x_cal = rng.normal(size=n_cal)
    p_true_cal = expit(signal * x_cal + intercept)
    y_cal = rng.binomial(1, p_true_cal).astype(int)
    x = rng.normal(size=n_test)
    p_true = expit(signal * x + intercept)
    y = rng.binomial(1, p_true).astype(int)
    p_cal = expit(logit(p_true_cal, clip))
    p_base = expit(logit(p_true, clip))
    center = np.concatenate([np.full(c, i, dtype=int) for i, c in enumerate(counts)])
    rng.shuffle(center)
    u_rand_cal = rng.random(n_cal)
    u_rand = rng.random(n_test)

    def scale(prob, lam=1.0, shift=0.0):
        return expit(lam * logit(prob, clip) + shift)

    over_cal, over = scale(p_cal, 3.0), scale(p_base, 3.0)
    low_cal, low = scale(p_cal, 1.0, -1.0), scale(p_base, 1.0, -1.0)

    # Center B (its own share of the test set) reads the input through a degraded channel:
    # a constant logit shift and/or extra input noise. D_cal is pooled from both centers.
    cb = protocol["center_b"]
    share_b = float(cb["share"])
    center_cal = (extra_rng.random(n_cal) < share_b).astype(int)
    if cb.get("calibration_from") == "A":
        center_cal[:] = 0
    center_deg = np.zeros(n_test, dtype=int)
    center_deg[extra_rng.permutation(n_test)[: int(round(share_b * n_test))]] = 1
    sd, shift_b = float(cb["noise_sd"]), float(cb["logit_shift"])
    x_obs_cal = x_cal + sd * extra_rng.normal(size=n_cal) * center_cal
    x_obs = x + sd * extra_rng.normal(size=n_test) * center_deg
    deg_cal = expit(signal * x_obs_cal + intercept + shift_b * center_cal)
    deg = expit(signal * x_obs + intercept + shift_b * center_deg)

    specs = {
        "calibrated": (p_cal, uncertainty_score(p_cal), p_base, uncertainty_score(p_base)),
        "overconfident": (over_cal, uncertainty_score(over_cal), over, uncertainty_score(over)),
        "random_score": (p_cal, u_rand_cal, p_base, u_rand),
        "risk_underestimate": (low_cal, uncertainty_score(low_cal), low, uncertainty_score(low)),
        "center_b_degraded": (deg_cal, uncertainty_score(deg_cal), deg, uncertainty_score(deg)),
    }
    return {
        name: {"y_cal": y_cal, "p_cal": pc, "u_cal": uc, "y": y, "p_hat": pt, "u": ut,
               "center": center_deg if name == "center_b_degraded" else center}
        for name, (pc, uc, pt, ut) in specs.items()
    }


# ---------------------------------------------------------------- runs

def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _comp_json(c: dict) -> dict:
    return {"name": c["name"], "estimate": _num(c["estimate"]), "ci": [_num(c["ci_low"]), _num(c["ci_high"])],
            "status": c["status"], "reason": c["reason"]}


def result_json(r: dict) -> dict:
    out = {k: (_num(v) if isinstance(v, float) else v) for k, v in r.items()
           if k not in ("quality", "delta_v2", "v1", "target_centers", "closure_risk")}
    out["closure_risk"] = [_num(v) for v in r["closure_risk"]]
    out["quality"] = [_comp_json(c) for c in r["quality"]]
    out["delta_v2"] = [_comp_json(c) for c in r["delta_v2"]]
    out["target_centers"] = [{k: (_num(v) if isinstance(v, float) else v) for k, v in row.items()}
                             for row in r["target_centers"]]
    v1 = dict(r["v1"])
    v1["components"] = [_comp_json(c) for c in v1["components"]]
    v1["centers"] = [{k: (_num(v) if isinstance(v, float) else v) for k, v in row.items()} for row in v1["centers"]]
    v1["tau"] = _num(v1["tau"])
    out["v1"] = v1
    return out


def run_illustration(protocol: dict) -> dict:
    seed = int(protocol["seed_illustration"])
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 7_000_001)
    systems = make_systems_v2(rng, protocol, extra)
    out = {}
    for index, name in enumerate(SYSTEMS):
        # Same per-system bootstrap seeds as the v1 illustration for the first three systems.
        interval_rng = np.random.default_rng(seed + 1009 * (1 + index))
        out[name] = result_json(evaluate_v2(systems[name], protocol, interval_rng))
    return {"seed": seed, "protocol_id": protocol["protocol_id"], "systems": out}


def _one_replication(args):
    protocol, replication, auc_replicates = args
    base = int(protocol["seed_replications"])
    rng = np.random.default_rng(base + replication)
    extra = np.random.default_rng(base + 7_000_001 + replication)
    systems = make_systems_v2(rng, protocol, extra)
    rows = []
    for index, name in enumerate(SYSTEMS):
        interval_rng = np.random.default_rng(base + 3_000_017 + 10 * replication + index)
        r = evaluate_v2(systems[name], protocol, interval_rng, auc_replicates=auc_replicates)
        row = {
            "replication": replication,
            "system": name,
            "decision_v2": r["decision_v2"],
            "decision_v1": r["v1"]["decision"],
            "quality_decision": r["quality_decision"],
            "n_miss": r["n_miss"],
            "n_miss_returned": r["n_miss_returned"],
            "n_miss_returned_v1": r["v1"]["n_miss_returned"],
            "n_closed": r["n_closed"],
            "n_closed_v1": r["v1"]["n_closed"],
            "n_referred": r["n_referred"],
            "closure_risk": r["closure_risk"][0],
        }
        for c in r["quality"] + r["delta_v2"]:
            row[f"{c['name']}_est"] = c["estimate"]
            row[f"{c['name']}_status"] = c["status"]
        for c in r["v1"]["components"]:
            if c["name"].endswith("_v1"):
                row[f"{c['name']}_est"] = c["estimate"]
                row[f"{c['name']}_status"] = c["status"]
        for t in r["target_centers"]:
            row[f"target_center_{t['center']}_est"] = t["estimate"]
            row[f"target_center_{t['center']}_status"] = t["status"]
        rows.append(row)
    return rows


def run_replications(protocol: dict, n_replications: int, auc_replicates: int, workers: int = 1) -> list[dict]:
    tasks = [(protocol, r, auc_replicates) for r in range(n_replications)]
    rows: list[dict] = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, chunk in enumerate(pool.imap(_one_replication, tasks, chunksize=4)):
                rows.extend(chunk)
                if (i + 1) % 50 == 0:
                    print(f"{i + 1}/{n_replications}", flush=True)
    else:
        for task in tasks:
            rows.extend(_one_replication(task))
    return rows


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
