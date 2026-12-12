"""Real models through the balanced-binary specification (protocol REAL-MODEL-2026-02).

Several frozen public classifiers are taken through the acceptance rule of
``uncertainty_method.evaluate.evaluate_dataset`` without changing the rule or its
thresholds. Labels are the radiologist-adjudicated labels of a subset of NIH
ChestX-ray14. Inference lives in ``experiment_real_model_2.py``.
"""

from __future__ import annotations

import math

import numpy as np

from uncertainty_method.decision import accept_higher
from uncertainty_method.evaluate import evaluate_dataset
from uncertainty_method.generator import expit, logit, uncertainty_score
from uncertainty_method.intervals import auc, wilson_interval
from uncertainty_method.real_model import PARTS, platt_fit

SYSTEMS = ("base_recalibrated", "overconfident", "underconfident", "random_score", "raw_output")
CENTERS = {"PA": 0, "AP": 1}


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def result_json(r: dict) -> dict:
    out = {}
    for key, value in r.items():
        if key == "components":
            out[key] = [{"name": c["name"], "estimate": _num(c["estimate"]),
                         "ci": [_num(c["ci_low"]), _num(c["ci_high"])],
                         "status": c["status"], "reason": c["reason"]} for c in value]
        elif key == "centers":
            out[key] = [{k: (_num(v) if isinstance(v, float) else v) for k, v in row.items()} for row in value]
        elif key == "intercept_ci":
            out[key] = [_num(v) for v in value]
        elif isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (float, np.floating)):
            out[key] = _num(value)
        elif isinstance(value, (int, np.integer)):
            out[key] = int(value)
        else:
            out[key] = value
    return out


def accuracy_criterion(y: np.ndarray, y_hat: np.ndarray, threshold: float) -> dict:
    """Wilson interval for the share of correct binary results against `threshold`."""
    successes, n = int(np.sum(y_hat == y)), int(y.size)
    estimate, low, high = wilson_interval(successes, n)
    status = accept_higher(low, high, threshold) if math.isfinite(low) else "inconclusive"
    return {"name": "accuracy", "estimate": _num(estimate), "ci": [_num(low), _num(high)], "status": status,
            "reason": ""}


def build_systems(y: np.ndarray, z: np.ndarray, raw: np.ndarray, part: np.ndarray, center: np.ndarray,
                  protocol: dict, clip: float, u_seed: int) -> tuple[dict, dict]:
    """Five systems from the outputs of one model on one set of images."""
    y = np.asarray(y).astype(int)
    z = np.asarray(z, dtype=float)
    raw = np.asarray(raw, dtype=float)
    part = np.asarray(part)
    center = np.asarray(center).astype(int)
    rec, cal, test = part == "recalibration", part == "calibration", part == "control"

    a, b = platt_fit(y[rec], z[rec])
    p_base = expit(a + b * z)
    spoil = protocol["systems_parameters"]
    over = expit(float(spoil["overconfident_logit_factor"]) * logit(p_base, clip))
    under = expit(float(spoil["underconfident_logit_factor"]) * logit(p_base, clip))
    u_rng = np.random.default_rng(int(u_seed))
    u_rand_cal = u_rng.random(int(cal.sum()))
    u_rand_test = u_rng.random(int(test.sum()))

    def pack(p, u_cal=None, u_test=None):
        return {
            "y_cal": y[cal], "p_cal": p[cal], "u_cal": uncertainty_score(p[cal]) if u_cal is None else u_cal,
            "y": y[test], "p_hat": p[test], "u": uncertainty_score(p[test]) if u_test is None else u_test,
            "y_hat": (p[test] >= 0.5).astype(int), "center": center[test],
        }

    systems = {
        "base_recalibrated": pack(p_base),
        "overconfident": pack(over),
        "underconfident": pack(under),
        "random_score": pack(p_base, u_rand_cal, u_rand_test),
        "raw_output": pack(raw),
    }
    summary = {"a": a, "b": b, "n": int(rec.sum()), "n_target": int(y[rec].sum())}
    return systems, summary


def evaluate_model(table: dict, model: str, model_index: int, mask: np.ndarray, protocol: dict,
                   rule_protocol: dict, seed_shift: int = 0) -> dict:
    """evaluate_dataset for the five systems of one model on the images selected by `mask`."""
    seed = int(protocol["seed"]) + int(seed_shift)
    offsets = protocol["seed_offsets"]
    mask = np.asarray(mask, dtype=bool)
    y = np.asarray(table["y"])[mask]
    part = np.asarray(table["part"])[mask]
    center = np.asarray(table["center"])[mask]
    systems, recal = build_systems(
        y, np.asarray(table[f"logit_{model}"])[mask], np.asarray(table[f"raw_{model}"])[mask], part, center,
        protocol, float(rule_protocol["probability_clip"]),
        seed + int(offsets["random_score"]) + int(offsets["per_model"]) * model_index)
    threshold = float(protocol["rule"]["accuracy_wilson_lower_min"])
    base = systems["base_recalibrated"]
    out = {}
    for index, name in enumerate(SYSTEMS):
        data = systems[name]
        rng = np.random.default_rng(seed + 1009 * (1 + index) + int(offsets["per_model"]) * model_index)
        r = result_json(evaluate_dataset(data, rule_protocol, rng))
        r["accuracy_criterion"] = accuracy_criterion(data["y"], data["y_hat"], threshold)
        r["binary_results_different_from_base"] = int(np.sum(data["y_hat"] != base["y_hat"]))
        out[name] = r
    test = part == "control"
    descriptive = {
        "recalibration": recal,
        "n_calibration": int(np.sum(part == "calibration")),
        "n_control": int(test.sum()),
        "n_control_target": int(y[test].sum()),
        "auc_control": auc(base["y"], base["p_hat"]),
        "auc_control_by_center": {
            label: auc(base["y"][base["center"] == code], base["p_hat"][base["center"] == code])
            for label, code in CENTERS.items()
        },
    }
    return {"descriptive": descriptive, "systems": out}


def _counts(table: dict, mask: np.ndarray) -> list[dict]:
    part, center, y = (np.asarray(table[k])[mask] for k in ("part", "center", "y"))
    patient = np.asarray(table["patient"])[mask]
    rows = []
    for p in PARTS:
        for label, code in CENTERS.items():
            m = (part == p) & (center == code)
            rows.append({"part": p, "center": label, "n": int(m.sum()), "n_target": int(y[m].sum()),
                         "patients": int(np.unique(patient[m]).size)})
    return rows


def run(table: dict, protocol: dict, rule_protocol: dict) -> dict:
    """Primary analysis (one image per patient) and the repeat on all images."""
    primary_mask = np.asarray(table["primary"]).astype(bool)
    all_mask = np.ones(primary_mask.size, dtype=bool)
    models = list(protocol["models"])
    shift = int(protocol["seed_offsets"]["all_images"])
    return {
        "protocol_id": protocol["protocol_id"],
        "rule_protocol_id": rule_protocol["protocol_id"],
        "counts": {"primary": _counts(table, primary_mask), "all_images": _counts(table, all_mask)},
        "primary": {m: evaluate_model(table, m, i, primary_mask, protocol, rule_protocol)
                    for i, m in enumerate(models)},
        "all_images": {m: evaluate_model(table, m, i, all_mask, protocol, rule_protocol, seed_shift=shift)
                       for i, m in enumerate(models)},
    }


def table_rows(results: dict) -> list[dict]:
    rows = []
    for analysis in ("primary", "all_images"):
        for model, block in results[analysis].items():
            for system in SYSTEMS:
                r = block["systems"][system]
                base = {"analysis": analysis, "model": model, "system": system}
                c = r["accuracy_criterion"]
                rows.append({**base, "layer": "quality", "criterion": c["name"], "estimate": c["estimate"],
                             "ci_low": c["ci"][0], "ci_high": c["ci"][1], "status": c["status"], "reason": ""})
                for c in r["components"]:
                    rows.append({**base, "layer": "delta_u", "criterion": c["name"], "estimate": c["estimate"],
                                 "ci_low": c["ci"][0], "ci_high": c["ci"][1], "status": c["status"],
                                 "reason": c["reason"]})
                for row in r["centers"]:
                    rows.append({**base, "layer": "delta_u", "criterion": f"conformal_center_{row['center']}",
                                 "estimate": row["estimate"], "ci_low": row["ci_low"], "ci_high": row["ci_high"],
                                 "status": row["status"], "reason": row["reason"] or f"n={row['n']}"})
                rows.append({**base, "layer": "verdict", "criterion": "decision", "estimate": None, "ci_low": None,
                             "ci_high": None, "status": r["decision"], "reason": ";".join(r["reasons"])})
    return rows
