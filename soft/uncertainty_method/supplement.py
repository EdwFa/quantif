"""Sensitivity checks that do not change the locked confirmatory cycle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uncertainty_method.decision import accept_higher, accept_range
from uncertainty_method.evaluate import evaluate_dataset
from uncertainty_method.experiment import SCENARIOS, load_protocol, seed_for
from uncertainty_method.generator import make_scenario
from uncertainty_method.intervals import calibration_intercept, wilson_interval


def _center_sizes(n_test: int, n_centers: int) -> list[int]:
    base, extra = divmod(n_test, n_centers)
    return [base + int(index < extra) for index in range(n_centers)]


def _running(protocol: dict) -> dict:
    copy = json.loads(json.dumps(protocol))
    supplement = protocol["supplement"]
    copy["bca_replicates"] = int(supplement.get("bca_replicates", protocol["bca_replicates"]))
    copy["auc_bootstrap_replicates"] = int(
        supplement.get("auc_bootstrap_replicates", protocol["auc_bootstrap_replicates"])
    )
    return copy


def _counts(values: list[str]) -> dict[str, float]:
    n = len(values)
    return {status: values.count(status) / n for status in ("pass", "fail", "inconclusive")}


def quality_rule_comparison(protocol: dict) -> list[dict]:
    """Point and interval accuracy versus locked Δ_U. Accuracy is not in Δ_U."""
    threshold = float(protocol["supplement"]["quality_accuracy_min"])
    n_replications = int(protocol["n_replications"])
    rows = []
    for name in SCENARIOS:
        point = []
        interval = []
        accuracies = []
        for replication in range(n_replications):
            rng = np.random.default_rng(seed_for(protocol["seed"], name, replication))
            data = make_scenario(rng, protocol, name)
            successes = int(np.sum(data["y_hat"] == data["y"]))
            n = int(data["y"].size)
            accuracy, low, high = wilson_interval(successes, n)
            accuracies.append(accuracy)
            point.append("pass" if accuracy >= threshold else "fail")
            interval.append(accept_higher(low, high, threshold) if np.isfinite(low) else "inconclusive")
        rows.append({
            "scenario": name,
            "n_replications": n_replications,
            "accuracy_mean": float(np.mean(accuracies)),
            "quality_threshold": threshold,
            "point": _counts(point),
            "interval": _counts(interval),
        })
        print(f"quality {name}: point pass {rows[-1]['point']['pass']:.3f}", flush=True)
    return rows


def _evaluate_named(protocol: dict, name: str, n_replications: int, seed_offset: int) -> dict:
    running = _running(protocol)
    intercepts = []
    intercept_status = []
    decisions = []
    slopes = []
    accuracies = []
    risks = []
    conformal = []
    intercept_range = protocol["supplement"]["intercept_range"]
    for replication in range(n_replications):
        rng = np.random.default_rng(int(protocol["seed"]) + seed_offset + replication)
        data = make_scenario(rng, running, name)
        result = evaluate_dataset(data, running, rng)
        decisions.append(result["decision"])
        slopes.append(result["slope"])
        accuracies.append(result["accuracy"])
        risks.append(result["selective_risk"])
        conformal.append(result["components"][-1]["status"])
        estimate, low, high = calibration_intercept(data["y"], data["p_hat"], float(protocol["probability_clip"]))
        intercepts.append(estimate)
        if np.isfinite(low) and np.isfinite(high):
            intercept_status.append(accept_range(low, high, intercept_range[0], intercept_range[1]))
        else:
            intercept_status.append("inconclusive")
    return {
        "n_replications": n_replications,
        "accuracy": float(np.nanmean(accuracies)),
        "slope": float(np.nanmean(slopes)),
        "intercept": float(np.nanmean(intercepts)),
        "selective_risk": float(np.nanmean(risks)),
        "delta_u": _counts(decisions),
        "conformal": _counts(conformal),
        "intercept_status": _counts(intercept_status),
    }


def logit_shift_check(protocol: dict) -> dict:
    running = _running(protocol)
    spec = protocol["supplement"]
    n_replications = int(spec["n_replications"])
    running["scenarios"]["logit_shift"] = {
        "n_test": 600,
        "lambda": 1.0,
        "intercept": 0.0,
        "logit_shift": float(spec["logit_shift"]),
        "score": "informative",
        "centers": [300, 300],
        "cal_from": "same",
    }
    record = _evaluate_named(running, "logit_shift", n_replications, int(spec["seed_offset"]))
    record["logit_shift"] = float(spec["logit_shift"])
    record["intercept_range"] = spec["intercept_range"]
    print(f"logit_shift intercept {record['intercept']:.3f} Δ_U fail {record['delta_u']['fail']:.3f}", flush=True)
    return record


def multiplicity_check(protocol: dict) -> list[dict]:
    spec = protocol["supplement"]
    n_replications = int(spec["n_replications"])
    rows = []
    for index, n_centers in enumerate(spec["center_counts"]):
        running = _running(protocol)
        n_test = 600
        running["scenarios"]["multiplicity"] = {
            "n_test": n_test,
            "lambda": 1.0,
            "intercept": 0.0,
            "score": "informative",
            "centers": _center_sizes(n_test, int(n_centers)),
            "cal_from": "same",
        }
        record = _evaluate_named(
            running,
            "multiplicity",
            n_replications,
            int(spec["seed_offset"]) + 100_000 + index * 10_000,
        )
        record["n_centers"] = int(n_centers)
        record["n_test"] = n_test
        rows.append(record)
        print(
            f"multiplicity K={n_centers}: conformal fail {record['conformal']['fail']:.3f} "
            f"Δ_U fail {record['delta_u']['fail']:.3f}",
            flush=True,
        )
    return rows


def signal_boundary_check(protocol: dict) -> list[dict]:
    spec = protocol["supplement"]
    n_replications = int(spec["n_replications"])
    rows = []
    for index, n_test in enumerate(spec["signal_n_test"]):
        running = _running(protocol)
        running["signal"] = float(spec["signal_low"])
        half = int(n_test) // 2
        running["scenarios"]["signal_boundary"] = {
            "n_test": int(n_test),
            "lambda": 1.0,
            "intercept": 0.0,
            "score": "informative",
            "centers": [half, int(n_test) - half],
            "cal_from": "same",
        }
        record = _evaluate_named(
            running,
            "signal_boundary",
            n_replications,
            int(spec["seed_offset"]) + 200_000 + index * 10_000,
        )
        record["signal"] = float(spec["signal_low"])
        record["n_test"] = int(n_test)
        rows.append(record)
        print(
            f"signal {spec['signal_low']} n={n_test}: risk {record['selective_risk']:.3f} "
            f"Δ_U fail {record['delta_u']['fail']:.3f}",
            flush=True,
        )
    return rows


def attach_locked_delta(quality_rows: list[dict], locked: dict) -> list[dict]:
    for row in quality_rows:
        decisions = locked["scenarios"][row["scenario"]]["decisions"]
        row["delta_u"] = {
            "pass": decisions["pass"],
            "fail": decisions["fail"],
            "inconclusive": decisions["inconclusive"],
        }
    return quality_rows


def run_supplement(protocol: dict, locked: dict) -> dict:
    quality = attach_locked_delta(quality_rule_comparison(protocol), locked)
    return {
        "protocol_id": protocol["protocol_id"],
        "quality_rules": quality,
        "logit_shift": logit_shift_check(protocol),
        "multiplicity": multiplicity_check(protocol),
        "signal_boundary": signal_boundary_check(protocol),
    }


def write_supplement_tables(payload: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "supplement.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write(name: str, header: list[str], rows: list[list[object]]) -> None:
        lines = [",".join(header)]
        lines.extend(",".join(str(cell) for cell in row) for row in rows)
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    quality_rows = []
    for row in payload["quality_rules"]:
        quality_rows.append([
            row["scenario"],
            row["accuracy_mean"],
            row["quality_threshold"],
            row["point"]["pass"],
            row["point"]["fail"],
            row["interval"]["pass"],
            row["interval"]["fail"],
            row["interval"]["inconclusive"],
            row["delta_u"]["pass"],
            row["delta_u"]["fail"],
            row["delta_u"]["inconclusive"],
        ])
    write(
        "table_6_quality_rules.csv",
        [
            "scenario",
            "accuracy_mean",
            "quality_threshold",
            "point_pass",
            "point_fail",
            "interval_pass",
            "interval_fail",
            "interval_inconclusive",
            "delta_pass",
            "delta_fail",
            "delta_inconclusive",
        ],
        quality_rows,
    )

    shift = payload["logit_shift"]
    write(
        "table_7_logit_shift.csv",
        [
            "logit_shift",
            "n_replications",
            "accuracy",
            "slope",
            "intercept",
            "delta_pass",
            "delta_fail",
            "delta_inconclusive",
            "intercept_pass",
            "intercept_fail",
            "intercept_inconclusive",
        ],
        [[
            shift["logit_shift"],
            shift["n_replications"],
            shift["accuracy"],
            shift["slope"],
            shift["intercept"],
            shift["delta_u"]["pass"],
            shift["delta_u"]["fail"],
            shift["delta_u"]["inconclusive"],
            shift["intercept_status"]["pass"],
            shift["intercept_status"]["fail"],
            shift["intercept_status"]["inconclusive"],
        ]],
    )

    write(
        "table_8_multiplicity.csv",
        [
            "n_centers",
            "n_test",
            "n_replications",
            "conformal_fail",
            "conformal_inconclusive",
            "delta_fail",
            "delta_inconclusive",
            "delta_pass",
        ],
        [[
            row["n_centers"],
            row["n_test"],
            row["n_replications"],
            row["conformal"]["fail"],
            row["conformal"]["inconclusive"],
            row["delta_u"]["fail"],
            row["delta_u"]["inconclusive"],
            row["delta_u"]["pass"],
        ] for row in payload["multiplicity"]],
    )

    write(
        "table_9_signal_boundary.csv",
        [
            "signal",
            "n_test",
            "n_replications",
            "selective_risk",
            "delta_pass",
            "delta_fail",
            "delta_inconclusive",
        ],
        [[
            row["signal"],
            row["n_test"],
            row["n_replications"],
            row["selective_risk"],
            row["delta_u"]["pass"],
            row["delta_u"]["fail"],
            row["delta_u"]["inconclusive"],
        ] for row in payload["signal_boundary"]],
    )
