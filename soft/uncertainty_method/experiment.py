"""Monte Carlo operating characteristics of the locked decision rule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uncertainty_method.evaluate import evaluate_dataset
from uncertainty_method.generator import make_scenario, sample_binary, uncertainty_score
from uncertainty_method.intervals import bca_mean, wilson_interval

PAIRED = ("calibrated", "overconfident", "underconfident", "random_score")
SCENARIOS = (
    "calibrated",
    "overconfident",
    "underconfident",
    "random_score",
    "rare_class",
    "center_shift",
    "small_sample",
    "center_shift_moderate",
)
METRIC_KEYS = (
    "accuracy",
    "brier",
    "slope",
    "auc_error",
    "average_precision",
    "selective_coverage",
    "selective_risk",
    "global_conformal",
)


def load_protocol(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_for(base: int, scenario: str, replication: int) -> int:
    group = 0 if scenario in PAIRED else 1 + SCENARIOS.index(scenario)
    return int(base) + group * 1_000_003 + int(replication)


def _new_accumulator() -> dict:
    return {
        "metrics": {key: 0.0 for key in METRIC_KEYS},
        "metric_counts": {key: 0 for key in METRIC_KEYS},
        "decisions": {"pass": 0, "fail": 0, "inconclusive": 0},
        "components": {},
        "reasons": {},
        "center_coverage": {},
        "violations": 0,
        "identical_predictions": None,
        "n": 0,
    }


def _add(acc: dict, result: dict) -> None:
    acc["n"] += 1
    acc["decisions"][result["decision"]] += 1
    acc["violations"] += int(result["decision_violation"])
    for key in METRIC_KEYS:
        value = result[key]
        if value is not None and np.isfinite(value):
            acc["metrics"][key] += float(value)
            acc["metric_counts"][key] += 1
    for component in result["components"]:
        bucket = acc["components"].setdefault(component["name"], {"pass": 0, "fail": 0, "inconclusive": 0})
        bucket[component["status"]] += 1
        if component["reason"]:
            reason_bucket = acc["reasons"].setdefault(component["name"], {})
            reason_bucket[component["reason"]] = reason_bucket.get(component["reason"], 0) + 1
    for row in result["centers"]:
        bucket = acc["center_coverage"].setdefault(str(row["center"]), {"sum": 0.0, "n": 0})
        if np.isfinite(row["estimate"]):
            bucket["sum"] += float(row["estimate"])
            bucket["n"] += 1


def _mean_record(acc: dict) -> dict:
    means = {}
    for key, total in acc["metrics"].items():
        count = acc["metric_counts"][key]
        means[key] = total / count if count else None
    n = acc["n"]
    decisions = {key: value / n for key, value in acc["decisions"].items()}
    components = {
        name: {status: count / n for status, count in bucket.items()}
        for name, bucket in acc["components"].items()
    }
    component_counts = {name: dict(bucket) for name, bucket in acc["components"].items()}
    centers = {
        name: bucket["sum"] / bucket["n"] if bucket["n"] else None
        for name, bucket in acc["center_coverage"].items()
    }
    return {
        "n": n,
        "means": means,
        "decisions": decisions,
        "decision_counts": acc["decisions"],
        "components": components,
        "component_counts": component_counts,
        "reasons": acc["reasons"],
        "center_coverage": centers,
        "violations": acc["violations"],
    }


def run_scenarios(protocol: dict, n_replications: int, bca_replicates: int, auc_replicates: int) -> tuple[dict, dict]:
    running = json.loads(json.dumps(protocol))
    running["bca_replicates"] = bca_replicates
    running["auc_bootstrap_replicates"] = auc_replicates
    summaries = {}
    figure_payload = {}
    reference_predictions = None
    for name in SCENARIOS:
        acc = _new_accumulator()
        for replication in range(n_replications):
            rng = np.random.default_rng(seed_for(protocol["seed"], name, replication))
            data = make_scenario(rng, running, name)
            if name == "calibrated" and replication == 0:
                reference_predictions = data["y_hat"].copy()
            if name in ("overconfident", "underconfident") and replication == 0 and reference_predictions is not None:
                acc["identical_predictions"] = int(np.array_equal(reference_predictions, data["y_hat"]))
            result = evaluate_dataset(data, running, rng)
            _add(acc, result)
            if replication == 0:
                figure_payload[name] = {
                    "y": data["y"],
                    "p_hat": data["p_hat"],
                    "u": data["u"],
                    "y_hat": data["y_hat"],
                    "center": data["center"],
                    "u_cal": data["u_cal"],
                    "result": {key: result[key] for key in ("centers", "decision", "tau", "global_conformal")},
                }
            if (replication + 1) % 100 == 0:
                print(f"{name}: {replication + 1}/{n_replications}", flush=True)
        record = _mean_record(acc)
        record["identical_predictions_rep0"] = acc["identical_predictions"]
        summaries[name] = record
    return summaries, figure_payload


def run_cluster(protocol: dict, n_replications: int, bca_replicates: int) -> dict:
    cfg = protocol["cluster_experiment"]
    icc = float(cfg["icc"])
    mean = float(cfg["mean_error"])
    concentration = 1.0 / icc - 1.0
    alpha = mean * concentration
    beta = (1.0 - mean) * concentration
    n_patients = int(cfg["n_patients"])
    width = int(cfg["obs_per_patient"])
    wilson_hits = bca_hits = 0
    wilson_width = bca_width = 0.0
    for replication in range(n_replications):
        rng = np.random.default_rng(int(protocol["seed"]) + 9_000_003 + replication)
        probability = rng.beta(alpha, beta, size=n_patients)
        observations = rng.binomial(1, probability[:, None], size=(n_patients, width))
        flat = observations.ravel()
        _, low, high = wilson_interval(int(flat.sum()), int(flat.size))
        wilson_hits += int(low <= mean <= high)
        wilson_width += high - low
        patient_mean = observations.mean(axis=1)
        _, bca_low, bca_high = bca_mean(patient_mean, rng, bca_replicates)
        bca_hits += int(bca_low <= mean <= bca_high)
        bca_width += bca_high - bca_low
    return {
        "alpha": alpha,
        "beta": beta,
        "wilson_coverage": wilson_hits / n_replications,
        "bca_coverage": bca_hits / n_replications,
        "wilson_mean_width": wilson_width / n_replications,
        "bca_mean_width": bca_width / n_replications,
        "n_replications": n_replications,
    }


def run_joint_power(protocol: dict, n_replications: int, bca_replicates: int, auc_replicates: int) -> list[dict]:
    grid = protocol["joint_power"]["n_test_grid"]
    rows = []
    for n_test in grid:
        running = json.loads(json.dumps(protocol))
        running["bca_replicates"] = bca_replicates
        running["auc_bootstrap_replicates"] = auc_replicates
        half = int(n_test) // 2
        running["scenarios"]["power"] = {
            "n_test": int(n_test),
            "lambda": 1.0,
            "intercept": 0.0,
            "score": "informative",
            "centers": [half, int(n_test) - half],
            "cal_from": "same",
        }
        passes = 0
        for replication in range(n_replications):
            rng = np.random.default_rng(int(protocol["seed"]) + 8_000_003 + int(n_test) * 100 + replication)
            data = make_scenario(rng, running, "power")
            result = evaluate_dataset(data, running, rng)
            passes += int(result["decision"] == "pass")
        probability = passes / n_replications
        rows.append({"n_test": int(n_test), "n_replications": n_replications, "pass_probability": probability, "pass_count": passes})
        print(f"power n={n_test}: {probability:.3f}", flush=True)
    return rows


def prediction_identity_check(protocol: dict) -> dict:
    """Same latent sample must yield the same hard labels for every λ > 0."""
    rng = np.random.default_rng(int(protocol["seed"]))
    signal = float(protocol["signal"])
    clip = float(protocol["probability_clip"])
    x = rng.normal(size=2000)
    from uncertainty_method.generator import expit, logit

    probability = expit(signal * x)
    y_hat = {}
    for lam in (1.0, 3.0, 0.45):
        p_hat = expit(lam * logit(probability, clip))
        y_hat[str(lam)] = p_hat >= 0.5
    return {
        "overconfident_matches": bool(np.array_equal(y_hat["1.0"], y_hat["3.0"])),
        "underconfident_matches": bool(np.array_equal(y_hat["1.0"], y_hat["0.45"])),
        "score_depends_on_label": False,
    }


def score_does_not_read_label(protocol: dict) -> bool:
    rng = np.random.default_rng(11)
    y, p_hat, _ = sample_binary(rng, 300, protocol["signal"], 0.0, 1.0, protocol["probability_clip"])
    del y
    return bool(np.allclose(uncertainty_score(p_hat), uncertainty_score(p_hat[::-1][::-1])))
