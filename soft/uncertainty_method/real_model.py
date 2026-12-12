"""Real-model check of the revised screening specification (protocol REAL-MODEL-2026-01).

A frozen public classifier is taken through the acceptance rule of
``uncertainty_method.screening_v2`` without changing the rule or its thresholds.
This module holds everything that does not need the images: the patient-level
split, the logistic recalibration, the five systems built from one set of model
outputs, and the evaluation. Model inference lives in ``experiment_real_model.py``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from uncertainty_method.generator import expit, logit, uncertainty_score
from uncertainty_method.intervals import auc
from uncertainty_method.screening import hard_call, operating_threshold
from uncertainty_method.screening_v2 import evaluate_v2, result_json

SYSTEMS = ("base_recalibrated", "overconfident", "risk_underestimate", "random_score", "raw_output")
PARTS = ("recalibration", "calibration", "control")
CENTERS = {"PA": 0, "AP": 1}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- split

def assign_parts(patient_ids: np.ndarray, seed: int, shares: dict) -> dict:
    """Map every patient to one part. Patients are sorted, then permuted with `seed`.

    The first round(share_recalibration * n) patients of the permutation go to
    "recalibration", the next round(share_calibration * n) to "calibration", the rest
    to "control". All images of a patient therefore fall into one part.
    """
    patients = np.unique(np.asarray(patient_ids))
    n = int(patients.size)
    order = np.random.default_rng(int(seed)).permutation(n)
    n_rec = int(round(float(shares["recalibration"]) * n))
    n_cal = int(round(float(shares["calibration"]) * n))
    part = np.empty(n, dtype=object)
    part[order[:n_rec]] = "recalibration"
    part[order[n_rec:n_rec + n_cal]] = "calibration"
    part[order[n_rec + n_cal:]] = "control"
    return {p.item() if hasattr(p, "item") else p: str(s) for p, s in zip(patients, part)}


def one_image_per_patient(patient_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask that keeps one uniformly chosen image of every patient."""
    patient_ids = np.asarray(patient_ids)
    key = rng.random(patient_ids.size)
    order = np.lexsort((key, patient_ids))
    sorted_ids = patient_ids[order]
    first = np.ones(sorted_ids.size, dtype=bool)
    first[1:] = sorted_ids[1:] != sorted_ids[:-1]
    mask = np.zeros(patient_ids.size, dtype=bool)
    mask[order[first]] = True
    return mask


# ---------------------------------------------------------------- recalibration

def platt_fit(y: np.ndarray, z: np.ndarray, iterations: int = 100) -> tuple[float, float]:
    """Maximum-likelihood a, b in logit P(Y=1) = a + b z (Newton steps, no penalty)."""
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    design = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(iterations):
        mu = expit(design @ beta)
        w = mu * (1.0 - mu)
        hessian = design.T @ (design * w[:, None])
        step = np.linalg.solve(hessian, design.T @ (y - mu))
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


# ---------------------------------------------------------------- systems

def build_systems(table: dict, protocol: dict, clip: float) -> tuple[dict, dict]:
    """Five systems from one set of model outputs.

    `table` holds equally long arrays: part, patient, center (0 = PA, 1 = AP), y,
    logit (classifier output before the sigmoid) and raw_output (the library's
    default output). Returns (systems, recalibration summary).
    """
    part = np.asarray(table["part"])
    y = np.asarray(table["y"]).astype(int)
    z = np.asarray(table["logit"], dtype=float)
    raw = np.asarray(table["raw_output"], dtype=float)
    center = np.asarray(table["center"]).astype(int)
    rec, cal, test = part == "recalibration", part == "calibration", part == "control"

    a, b = platt_fit(y[rec], z[rec])
    p_base = expit(a + b * z)
    spoil = protocol["systems_parameters"]
    lam, shift = float(spoil["overconfident_logit_factor"]), float(spoil["risk_underestimate_logit_shift"])
    over = expit(lam * logit(p_base, clip))
    low = expit(logit(p_base, clip) + shift)

    seed = int(protocol["seed"])
    u_rng = np.random.default_rng(seed + int(protocol["seed_offsets"]["random_score"]))
    u_rand_cal = u_rng.random(int(cal.sum()))
    u_rand_test = u_rng.random(int(test.sum()))

    def pack(p, u_cal=None, u_test=None):
        return {
            "y_cal": y[cal], "p_cal": p[cal], "u_cal": uncertainty_score(p[cal]) if u_cal is None else u_cal,
            "y": y[test], "p_hat": p[test], "u": uncertainty_score(p[test]) if u_test is None else u_test,
            "center": center[test],
        }

    systems = {
        "base_recalibrated": pack(p_base),
        "overconfident": pack(over),
        "risk_underestimate": pack(low),
        "random_score": pack(p_base, u_rand_cal, u_rand_test),
        "raw_output": pack(raw),
    }
    summary = {"a": a, "b": b, "n": int(rec.sum()), "n_target": int(y[rec].sum())}
    return systems, summary


def subset_system(data: dict, mask_cal: np.ndarray, mask_test: np.ndarray) -> dict:
    out = {k: np.asarray(data[k])[mask_cal] for k in ("y_cal", "p_cal", "u_cal")}
    out.update({k: np.asarray(data[k])[mask_test] for k in ("y", "p_hat", "u", "center")})
    return out


def hard_calls(data: dict, target_sensitivity: float) -> np.ndarray:
    t = operating_threshold(data["y_cal"], data["p_cal"], target_sensitivity)
    return hard_call(data["p_hat"], t)


# ---------------------------------------------------------------- evaluation

def evaluate_systems(systems: dict, screening_protocol: dict, seed: int) -> dict:
    """evaluate_v2 for every system; bootstrap seeds follow the simulation pattern."""
    out = {}
    for index, name in enumerate(SYSTEMS):
        interval_rng = np.random.default_rng(int(seed) + 1009 * (1 + index))
        out[name] = result_json(evaluate_v2(systems[name], screening_protocol, interval_rng))
    return out


def _counts(part, center, y) -> list[dict]:
    rows = []
    for p in PARTS:
        for label, code in CENTERS.items():
            m = (part == p) & (center == code)
            rows.append({"part": p, "center": label, "n": int(m.sum()), "n_target": int(y[m].sum())})
    return rows


def run(table: dict, protocol: dict, screening_protocol: dict) -> dict:
    """Primary analysis (all images) and the one-image-per-patient repeat."""
    clip = float(screening_protocol["probability_clip"])
    seed = int(protocol["seed"])
    part = np.asarray(table["part"])
    patient = np.asarray(table["patient"])
    center = np.asarray(table["center"]).astype(int)
    y = np.asarray(table["y"]).astype(int)
    cal, test = part == "calibration", part == "control"

    systems, recal = build_systems(table, protocol, clip)
    primary = evaluate_systems(systems, screening_protocol, seed)

    sens = float(screening_protocol["target_sensitivity"])
    base_calls = hard_calls(systems["base_recalibrated"], sens)
    agreement = {name: int(np.sum(hard_calls(systems[name], sens) != base_calls)) for name in SYSTEMS}

    base = systems["base_recalibrated"]
    descriptive = {
        "counts": _counts(part, center, y),
        "n_patients": {p: int(np.unique(patient[part == p]).size) for p in PARTS},
        "recalibration": recal,
        "auc_control": auc(base["y"], base["p_hat"]),
        "auc_control_by_center": {
            label: auc(base["y"][base["center"] == code], base["p_hat"][base["center"] == code])
            for label, code in CENTERS.items()
        },
        "hard_calls_different_from_base": agreement,
    }

    pick = np.random.default_rng(seed + int(protocol["seed_offsets"]["one_image_per_patient"]))
    keep_cal = one_image_per_patient(patient[cal], pick)
    keep_test = one_image_per_patient(patient[test], pick)
    reduced = {name: subset_system(systems[name], keep_cal, keep_test) for name in SYSTEMS}
    sensitivity = {
        "n_calibration": int(keep_cal.sum()),
        "n_control": int(keep_test.sum()),
        "systems": evaluate_systems(reduced, screening_protocol, seed + int(protocol["seed_offsets"]["one_image_per_patient"])),
    }
    return {
        "protocol_id": protocol["protocol_id"],
        "screening_protocol_id": screening_protocol["protocol_id"],
        "descriptive": descriptive,
        "primary": primary,
        "one_image_per_patient": sensitivity,
    }


def table_rows(results: dict) -> list[dict]:
    """Flat table: one row per analysis, system and criterion, plus the verdict rows."""
    rows = []
    for analysis, block in (("primary", results["primary"]),
                            ("one_image_per_patient", results["one_image_per_patient"]["systems"])):
        for system in SYSTEMS:
            r = block[system]
            for layer, key in (("quality", "quality"), ("delta_u", "delta_v2")):
                for c in r[key]:
                    rows.append({"analysis": analysis, "system": system, "layer": layer, "criterion": c["name"],
                                 "estimate": c["estimate"], "ci_low": c["ci"][0], "ci_high": c["ci"][1],
                                 "status": c["status"], "reason": c["reason"]})
            for row in r["target_centers"]:
                rows.append({"analysis": analysis, "system": system, "layer": "delta_u",
                             "criterion": f"target_coverage_center_{row['center']}", "estimate": row["estimate"],
                             "ci_low": row["ci_low"], "ci_high": row["ci_high"], "status": row["status"],
                             "reason": row["reason"] or f"n={row['n']}"})
            for name, status, reasons in (("quality_decision", r["quality_decision"], r["quality_reasons"]),
                                          ("decision_v2", r["decision_v2"], r["reasons_v2"]),
                                          ("decision_v1", r["v1"]["decision"], r["v1"]["reasons"])):
                rows.append({"analysis": analysis, "system": system, "layer": "verdict", "criterion": name,
                             "estimate": None, "ci_low": None, "ci_high": None, "status": status,
                             "reason": ";".join(reasons)})
    return rows


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
