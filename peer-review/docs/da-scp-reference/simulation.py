"""Reproducible simulation study for DA-SCP and honest baselines.

The data-generating process uses absolute residuals as nonconformity scores.
Calls within a sample share a Gaussian random effect; prediction-set efficiency
is therefore reported as interval width ``2 * threshold``.  Infinite widths
are summarized separately through the infinity rate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Iterable

from da_scp import calibrate_primary_scores


METHODS = (
    "DA-SCP",
    "HCP equal-domain",
    "one-per-domain split",
    "pooled flat split",
)
EXCHANGEABLE_SCENARIOS = {
    "balanced_reference",
    "small_D_infinity",
    "large_D_unequal_sizes",
    "low_dependence",
    "high_dependence",
    "informative_N_and_M",
}


@dataclass(frozen=True)
class Domain:
    sample_scores: tuple[float, ...]
    hard: bool


def _fraction(value: Any) -> Fraction:
    return Fraction(str(value))


def _split_threshold(scores: Iterable[float], alpha: Fraction) -> float:
    """Ordinary split-conformal threshold, including its infinity atom."""

    ordered = sorted(scores)
    rank = math.ceil((len(ordered) + 1) * (1 - alpha))
    return ordered[rank - 1] if rank <= len(ordered) else math.inf


def hcp_equal_domain_threshold(
    scores_by_domain: list[list[float]], alpha: Fraction
) -> float:
    """Independent implementation of the standard equal-cluster HCP rule."""

    domain_count = len(scores_by_domain)
    atoms = sorted(
        (
            score,
            Fraction(1, (domain_count + 1) * len(domain_scores)),
        )
        for domain_scores in scores_by_domain
        for score in domain_scores
    )
    target = 1 - alpha
    cumulative = Fraction(0)
    for score, weight in atoms:
        cumulative += weight
        if cumulative >= target:
            return score
    return math.inf


def _draw_size(
    rng: random.Random, rule: dict[str, Any], *, hard: bool
) -> int:
    mode = rule["mode"]
    if mode == "fixed":
        return int(rule["value"])
    if mode == "uniform":
        return rng.randint(int(rule["low"]), int(rule["high"]))
    if mode == "informative":
        return int(rule["hard"] if hard else rule["easy"])
    raise ValueError(f"unknown size mode: {mode}")


def generate_domain(
    rng: random.Random,
    scenario: dict[str, Any],
    *,
    target: bool = False,
) -> Domain:
    """Generate one complete finite domain array."""

    hard = rng.random() < float(scenario["hard_probability"])
    domain_scale = float(scenario["hard_scale"]) if hard else 1.0
    if target:
        domain_scale *= float(scenario.get("target_scale_multiplier", 1.0))
    sample_count = _draw_size(rng, scenario["N"], hard=hard)
    rho = float(scenario["rho"])
    shared_weight = math.sqrt(rho)
    innovation_weight = math.sqrt(1.0 - rho)
    scores: list[float] = []
    for _ in range(sample_count):
        m_rule = scenario["M"]
        sample_hard = False
        sample_scale = 1.0
        if m_rule["mode"] == "informative":
            sample_hard = (
                rng.random() < float(m_rule["sample_hard_probability"])
            )
            if sample_hard:
                sample_scale = float(m_rule["sample_hard_scale"])
        call_count = _draw_size(rng, m_rule, hard=sample_hard)
        sample_effect = rng.gauss(0.0, 1.0)
        call_scores = [
            abs(
                domain_scale
                * sample_scale
                * (
                    shared_weight * sample_effect
                    + innovation_weight * rng.gauss(0.0, 1.0)
                )
            )
            for _ in range(call_count)
        ]
        scores.append(max(call_scores))
    return Domain(tuple(scores), hard)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _mean_and_se(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    return mean, se


def _aggregate(
    scenario: dict[str, Any],
    method: str,
    records: list[dict[str, Any]],
    alpha: Fraction,
) -> dict[str, Any]:
    coverage_values = [record["domain_coverage"] for record in records]
    coverage, coverage_se = _mean_and_se(coverage_values)
    finite_widths = [
        record["width"] for record in records if math.isfinite(record["width"])
    ]
    hard_values = [
        record["domain_coverage"] for record in records if record["target_hard"]
    ]
    easy_values = [
        record["domain_coverage"]
        for record in records
        if not record["target_hard"]
    ]
    return {
        "scenario": scenario["id"],
        "method": method,
        "replications": len(records),
        "nominal_coverage": float(1 - alpha),
        "meta_marginal_coverage": coverage,
        "coverage_mc_se": coverage_se,
        "coverage_ci_low": max(0.0, coverage - 1.96 * coverage_se),
        "coverage_ci_high": min(1.0, coverage + 1.96 * coverage_se),
        "per_domain_coverage_q10": _quantile(coverage_values, 0.10),
        "per_domain_coverage_median": _quantile(coverage_values, 0.50),
        "per_domain_coverage_q90": _quantile(coverage_values, 0.90),
        "hard_domain_coverage": (
            statistics.fmean(hard_values) if hard_values else None
        ),
        "easy_domain_coverage": (
            statistics.fmean(easy_values) if easy_values else None
        ),
        "threshold_infinity_rate": statistics.fmean(
            record["infinite"] for record in records
        ),
        "finite_interval_width_mean": (
            statistics.fmean(finite_widths) if finite_widths else None
        ),
        "finite_interval_width_median": (
            _quantile(finite_widths, 0.50) if finite_widths else None
        ),
    }


def _validate_config(config: dict[str, Any]) -> None:
    alpha = float(config["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    if int(config["replications_per_seed"]) < 2:
        raise ValueError("replications_per_seed must be at least two")
    if not config["seeds"] or not config["scenarios"]:
        raise ValueError("at least one seed and scenario are required")
    ids = [scenario["id"] for scenario in config["scenarios"]]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario ids must be unique")
    for scenario in config["scenarios"]:
        if int(scenario["D"]) < 1:
            raise ValueError("D must be positive")
        rho = float(scenario["rho"])
        if not 0 <= rho <= 1:
            raise ValueError("rho must lie in [0, 1]")


def run_study(config: dict[str, Any]) -> dict[str, Any]:
    """Run all scenarios and return raw configuration plus summary rows."""

    _validate_config(config)
    alpha = _fraction(config["alpha"])
    repetitions = int(config["replications_per_seed"])
    summary: list[dict[str, Any]] = []
    checks: list[str] = []
    for scenario_index, scenario in enumerate(config["scenarios"]):
        by_method: dict[str, list[dict[str, Any]]] = {
            method: [] for method in METHODS
        }
        for seed in config["seeds"]:
            rng = random.Random(int(seed) + 1_000_003 * scenario_index)
            for _ in range(repetitions):
                calibration = [
                    generate_domain(rng, scenario)
                    for _ in range(int(scenario["D"]))
                ]
                target = generate_domain(rng, scenario, target=True)
                score_arrays = [
                    list(domain.sample_scores) for domain in calibration
                ]
                da_threshold = calibrate_primary_scores(
                    score_arrays, alpha
                ).threshold
                hcp_threshold = hcp_equal_domain_threshold(
                    score_arrays, alpha
                )
                if da_threshold != hcp_threshold:
                    raise AssertionError(
                        "DA-SCP and equal-domain HCP thresholds differ"
                    )
                one_per_domain = _split_threshold(
                    [rng.choice(scores) for scores in score_arrays], alpha
                )
                pooled = _split_threshold(
                    [score for scores in score_arrays for score in scores],
                    alpha,
                )
                thresholds = {
                    "DA-SCP": da_threshold,
                    "HCP equal-domain": hcp_threshold,
                    "one-per-domain split": one_per_domain,
                    "pooled flat split": pooled,
                }
                for method, threshold in thresholds.items():
                    covered = [
                        score <= threshold for score in target.sample_scores
                    ]
                    by_method[method].append(
                        {
                            "domain_coverage": statistics.fmean(covered),
                            "target_hard": target.hard,
                            "infinite": float(math.isinf(threshold)),
                            "width": (
                                math.inf
                                if math.isinf(threshold)
                                else 2.0 * threshold
                            ),
                        }
                    )
        for method in METHODS:
            summary.append(
                _aggregate(scenario, method, by_method[method], alpha)
            )
        checks.append(
            f"{scenario['id']}: DA-SCP equals equal-domain HCP in every replicate"
        )

    row_index = {
        (row["scenario"], row["method"]): row for row in summary
    }
    nominal = float(1 - alpha)
    for scenario_id in EXCHANGEABLE_SCENARIOS:
        if (scenario_id, "DA-SCP") not in row_index:
            continue
        for method in (
            "DA-SCP",
            "HCP equal-domain",
            "one-per-domain split",
        ):
            row = row_index[(scenario_id, method)]
            if (
                row["meta_marginal_coverage"]
                + 3 * row["coverage_mc_se"]
                < nominal
            ):
                raise AssertionError(
                    f"{method} failed coverage check in {scenario_id}"
                )
    checks.append(
        "Guaranteed methods pass nominal-minus-3-MC-SE checks in exchangeable scenarios"
    )
    small = row_index.get(("small_D_infinity", "DA-SCP"))
    if small and small["threshold_infinity_rate"] != 1.0:
        raise AssertionError("small-D scenario must always return infinity")
    checks.append("D=8 DA-SCP infinity rate is exactly one at alpha=0.1")
    return {
        "schema_version": 1,
        "config": config,
        "methods": {
            "DA-SCP": "Finite-sample meta-marginal guarantee under exchangeable complete domain arrays.",
            "HCP equal-domain": "Standard HCP empirical-cluster measure; algebraically identical to DA-SCP on sample maxima.",
            "one-per-domain split": "Valid subsampling-once comparator; guarantee includes its random representative selection.",
            "pooled flat split": "Ordinary sample-pooled split conformal; requires flat sample exchangeability and has no stated domain-meta guarantee here.",
        },
        "checks": checks,
        "summary": summary,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("simulation_config.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).with_name("results")
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = json.load(handle)
    result = run_study(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "simulation_results.json"
    csv_path = args.output_dir / "simulation_summary.csv"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(csv_path, result["summary"])
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    for check in result["checks"]:
        print(f"PASS: {check}")


if __name__ == "__main__":
    main()
