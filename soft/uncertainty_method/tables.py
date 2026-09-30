"""Write locked confirmatory tables from results.json. Does not rerun the study."""

from __future__ import annotations

import csv
import json
from pathlib import Path


SCENARIO_ORDER = (
    "calibrated",
    "overconfident",
    "underconfident",
    "random_score",
    "rare_class",
    "center_shift",
    "center_shift_moderate",
    "small_sample",
)

ESTIMANDS = (
    ("Brier score", "lower", "upper CI <= 0.20", "BCa of mean squared error, 999 replicates", "patient"),
    ("Calibration slope", "range", "CI inside [0.75, 1.25]", "Wald, y on logit(p_hat)", "patient"),
    ("Error AUROC", "higher", "lower CI >= 0.60", "bias-corrected bootstrap, acceleration 0", "patient"),
    ("Selective coverage", "higher", "lower Wilson CI >= 0.75", "Wilson, all test patients", "patient"),
    ("Selective risk", "lower", "upper Wilson CI <= 0.20", "Wilson, accepted patients", "accepted patient"),
    ("Center conformal coverage", "higher", "lower Wilson CI >= 0.85", "Wilson within center", "patient within center"),
)

SCENARIO_SPEC = (
    ("calibrated", "1.0", "informative", "600", "0.0", "300/300"),
    ("overconfident", "3.0", "informative", "600", "0.0", "300/300"),
    ("underconfident", "0.45", "informative", "600", "0.0", "300/300"),
    ("random_score", "1.0", "random", "600", "0.0", "300/300"),
    ("rare_class", "1.0", "informative", "300", "-2.7", "300"),
    ("center_shift", "1.0", "informative", "600", "0.0", "480/120, B signal 0.15"),
    ("center_shift_moderate", "1.0", "informative", "600", "0.0", "480/120, B signal 0.70"),
    ("small_sample", "1.0", "informative", "80", "0.0", "40/40"),
)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def load_results(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_locked_tables(results: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        directory / "table_2_estimands.csv",
        ["estimand", "direction", "acceptance", "interval", "unit"],
        [list(row) for row in ESTIMANDS],
    )
    _write_csv(
        directory / "table_3_scenarios.csv",
        ["scenario", "lambda", "uncertainty", "n_test", "prevalence_intercept", "centers"],
        [list(row) for row in SCENARIO_SPEC],
    )

    summary_rows = []
    component_rows = []
    for name in SCENARIO_ORDER:
        item = results["scenarios"][name]
        means = item["means"]
        decisions = item["decisions"]
        centers = item["center_coverage"]
        smaller = centers.get("1")
        if smaller is None:
            coverage = f"{centers.get('0', '')}"
        else:
            coverage = f"{item['means']['global_conformal']}/{smaller}"
        summary_rows.append(
            [
                name,
                item["n"],
                means["accuracy"],
                means["brier"],
                means["slope"],
                means["auc_error"],
                means["selective_coverage"],
                means["selective_risk"],
                means["global_conformal"],
                centers.get("0", ""),
                centers.get("1", ""),
                decisions["pass"],
                decisions["fail"],
                decisions["inconclusive"],
                item["violations"],
            ]
        )
        for component, counts in item["components"].items():
            component_rows.append([name, component, counts["pass"], counts["fail"], counts["inconclusive"]])

    _write_csv(
        directory / "scenario_summary.csv",
        [
            "scenario",
            "n",
            "accuracy",
            "brier",
            "slope",
            "auc_error",
            "selective_coverage",
            "selective_risk",
            "global_conformal",
            "center_0",
            "center_1",
            "pass",
            "fail",
            "inconclusive",
            "violations",
        ],
        summary_rows,
    )
    _write_csv(
        directory / "component_status.csv",
        ["scenario", "component", "pass", "fail", "inconclusive"],
        component_rows,
    )

    cluster = results["cluster"]
    _write_csv(
        directory / "cluster_bootstrap_summary.csv",
        [
            "true_error",
            "patients",
            "observations_per_patient",
            "target_icc",
            "wilson_coverage",
            "cluster_bca_coverage",
            "wilson_mean_width",
            "cluster_bca_mean_width",
            "n_replications",
        ],
        [[
            0.2,
            120,
            3,
            0.55,
            cluster["wilson_coverage"],
            cluster["bca_coverage"],
            cluster["wilson_mean_width"],
            cluster["bca_mean_width"],
            cluster["n_replications"],
        ]],
    )

    _write_csv(
        directory / "joint_power.csv",
        ["n_test", "n_replications", "pass_count", "pass_probability"],
        [[row["n_test"], row["n_replications"], row["pass_count"], row["pass_probability"]] for row in results["joint_power"]],
    )
