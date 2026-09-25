#!/usr/bin/env python3
"""Reproduce the locked uncertainty-protocol simulation.

Run from the repository root:
  PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode smoke
  PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode full
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from uncertainty_method.experiment import (
    load_protocol,
    prediction_identity_check,
    run_cluster,
    run_joint_power,
    run_scenarios,
    score_does_not_read_label,
)
from uncertainty_method.figures import write_figures

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "soft" / "uncertainty_article_protocol.json"
RESULTS_DIR = ROOT / "soft" / "article_uncertainty_results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = load_protocol(PROTOCOL_PATH)
    if args.mode == "smoke":
        n_replications = 5
        bca_replicates = 99
        auc_replicates = 99
        power_reps = 3
        cluster_reps = 20
    else:
        n_replications = int(protocol["n_replications"])
        bca_replicates = int(protocol["bca_replicates"])
        auc_replicates = int(protocol["auc_bootstrap_replicates"])
        power_reps = int(protocol["joint_power"]["n_replications"])
        cluster_reps = int(protocol["cluster_experiment"]["n_replications"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries, figure_payload = run_scenarios(protocol, n_replications, bca_replicates, auc_replicates)
    cluster = run_cluster(protocol, cluster_reps, bca_replicates)
    power = run_joint_power(protocol, power_reps, bca_replicates, auc_replicates)
    payload = {
        "protocol_id": protocol["protocol_id"],
        "mode": args.mode,
        "n_replications": n_replications,
        "bca_replicates": bca_replicates,
        "auc_bootstrap_replicates": auc_replicates,
        "prediction_identity": prediction_identity_check(protocol),
        "score_ignores_label": score_does_not_read_label(protocol),
        "scenarios": summaries,
        "cluster": cluster,
        "joint_power": power,
    }
    results_path = RESULTS_DIR / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    digest = hashlib.sha256(results_path.read_bytes()).hexdigest()
    (RESULTS_DIR / "results.sha256").write_text(digest + "\n", encoding="utf-8")
    arrays = {f"{name}_{key}": value for name, item in figure_payload.items() for key, value in item.items() if key != "result"}
    np.savez(RESULTS_DIR / "replication0.npz", **arrays)
    (RESULTS_DIR / "replication0_meta.json").write_text(
        json.dumps({name: item["result"] for name, item in figure_payload.items()}, indent=2),
        encoding="utf-8",
    )
    if args.mode == "full":
        write_figures(payload, figure_payload, RESULTS_DIR)
    print(digest, flush=True)


if __name__ == "__main__":
    main()
