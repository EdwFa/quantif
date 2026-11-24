#!/usr/bin/env python3
"""Post hoc planning check for passport v2: share of 'pass' for the calibrated system vs test size.

Run from the repository root:
  PYTHONPATH=soft python3 soft/experiment_screening_v2_power.py
"""
from __future__ import annotations

import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from uncertainty_method.screening_v2 import evaluate_v2, load, make_systems_v2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "soft" / "article_uncertainty_results" / "screening_v2" / "power_calibrated.csv"
GRID = (12000, 18000, 24000)
N_REP = 200
BOOT = 499
SEED = 20261111


def one(args):
    protocol, n_test, rep = args
    p = json.loads(json.dumps(protocol))
    p["n_test"] = n_test
    p["centers"] = [n_test // 2, n_test - n_test // 2]
    systems = make_systems_v2(np.random.default_rng(SEED + 100_000 * (n_test // 1000) + rep), p,
                              np.random.default_rng(SEED + 7_000_001 + rep))
    r = evaluate_v2(systems["calibrated"], p, np.random.default_rng(SEED + 31 * rep + n_test), auc_replicates=BOOT)
    return n_test, r["decision_v2"], r["n_miss"]


def main() -> None:
    protocol = load(ROOT / "soft" / "screening_protocol_v2.json")
    tasks = [(protocol, n, r) for n in GRID for r in range(N_REP)]
    with Pool(2) as pool:
        res = pool.map(one, tasks, chunksize=8)
    rows = []
    for n in GRID:
        sub = [d for m, d, _ in res if m == n]
        misses = [k for m, _, k in res if m == n]
        q = sum(d == "pass" for d in sub) / len(sub)
        rows.append({"n_test": n, "n_replications": len(sub), "pass": q, "mcse": math.sqrt(q * (1 - q) / len(sub)),
                     "fail": sum(d == "fail" for d in sub) / len(sub), "mean_misses": float(np.mean(misses))})
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
