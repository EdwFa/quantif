#!/usr/bin/env python3
"""Screening passport v2: illustration (seed 20260930) and replicated series (seed 20261110).

Run from the repository root:
  PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode illustration
  PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode smoke
  PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode full --workers 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from uncertainty_method.screening_v2 import SYSTEMS, load, run_illustration, run_replications

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "soft" / "screening_protocol_v2.json"
OUT = ROOT / "soft" / "article_uncertainty_results" / "screening_v2"


def mc_se(p: float, n: int) -> float:
    return math.sqrt(p * (1.0 - p) / n) if n else math.nan


def summarize(rows: list[dict], n_rep: int) -> list[dict]:
    summary = []
    for system in SYSTEMS:
        sub = [r for r in rows if r["system"] == system]
        rec = {"system": system, "n_replications": len(sub)}
        for key in ("decision_v2", "decision_v1", "quality_decision"):
            for outcome in ("pass", "fail", "inconclusive"):
                share = sum(r[key] == outcome for r in sub) / len(sub)
                rec[f"{key}_{outcome}"] = share
                rec[f"{key}_{outcome}_mcse"] = mc_se(share, len(sub))
        for comp in ("slope", "citl", "auc_miss", "miss_return", "target_coverage_centers",
                     "closure_risk_v1", "pooled_coverage_centers_v1", "target_center_0", "target_center_1"):
            for outcome in ("pass", "fail", "inconclusive"):
                rec[f"{comp}_{outcome}"] = sum(r.get(f"{comp}_status") == outcome for r in sub) / len(sub)
        for est in ("sensitivity_est", "npv_est", "slope_est", "citl_est", "auc_miss_est", "miss_return_est",
                    "target_center_0_est", "target_center_1_est", "closure_risk", "n_miss", "n_miss_returned",
                    "n_miss_returned_v1", "n_closed", "n_closed_v1", "n_referred"):
            vals = [float(r[est]) for r in sub if r.get(est) is not None and math.isfinite(float(r[est]))]
            rec[f"mean_{est}"] = sum(vals) / len(vals) if vals else math.nan
        summary.append(rec)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("illustration", "smoke", "full"), default="smoke")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    protocol = load(PROTOCOL)
    OUT.mkdir(parents=True, exist_ok=True)

    illustration = run_illustration(protocol)
    (OUT / "illustration.json").write_text(json.dumps(illustration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("illustration written", flush=True)
    if args.mode == "illustration":
        return

    n_rep = 10 if args.mode == "smoke" else int(protocol["n_replications"])
    boot = 99 if args.mode == "smoke" else int(protocol["auc_bootstrap_replicates"])
    rows = run_replications(protocol, n_rep, boot, workers=args.workers)
    suffix = "_smoke" if args.mode == "smoke" else ""
    write_csv(OUT / f"replications{suffix}.csv", rows)
    write_csv(OUT / f"summary{suffix}.csv", summarize(rows, n_rep))
    if args.mode == "full":
        from uncertainty_method.figures_v2 import illustration_figure, replication_figure
        illustration_figure(OUT / "illustration.json", protocol, OUT / "figure_screening_v2_illustration.png")
        replication_figure(OUT / "summary.csv", OUT / "figure_screening_v2_replications.png")
        digest = hashlib.sha256((OUT / "replications.csv").read_bytes()).hexdigest()
        (OUT / "replications.sha256").write_text(digest + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
