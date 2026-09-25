"""Role-specific uncertainty diagnostics."""

from __future__ import annotations

import math
import random
from typing import Any

from .intervals import wilson_interval


def _binary_ranking_auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    positive_scores = [score for score, label in zip(scores, labels) if label]
    negative_scores = [score for score, label in zip(scores, labels) if not label]
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positive_scores
        for negative in negative_scores
    )
    return wins / (positives * negatives)


def uncertainty_error_metrics(
    labels: list[str],
    predictions: list[str],
    uncertainty: list[float],
) -> dict[str, float | None]:
    """Measure whether larger uncertainty is associated with errors."""
    if not (len(labels) == len(predictions) == len(uncertainty)) or not labels:
        raise ValueError("Метки, прогнозы и uncertainty должны быть одинакового размера.")
    errors = [int(label != prediction) for label, prediction in zip(labels, predictions)]
    auc = _binary_ranking_auc(errors, uncertainty)
    positives = sum(errors)
    if not positives:
        auprc = None
    else:
        ordered = sorted(zip(uncertainty, errors), reverse=True)
        found = 0
        precision_sum = 0.0
        for index, (_, is_error) in enumerate(ordered, start=1):
            if is_error:
                found += 1
                precision_sum += found / index
        auprc = precision_sum / positives
    return {"error_auroc": auc, "error_auprc": auprc}


def bootstrap_uncertainty_error_intervals(
    labels: list[str],
    predictions: list[str],
    uncertainty: list[float],
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
) -> dict[str, tuple[float, float] | None]:
    """Bootstrap intervals for the ability of uncertainty to detect errors."""
    if not 0 < confidence < 1 or replicates < 100:
        raise ValueError("Некорректны confidence или число bootstrap-репликаций.")
    if not (len(labels) == len(predictions) == len(uncertainty)) or not labels:
        raise ValueError("Метки, прогнозы и uncertainty должны быть согласованы.")
    rng = random.Random(seed)
    values = {"error_auroc": [], "error_auprc": []}
    for _ in range(replicates):
        indexes = [rng.randrange(len(labels)) for _ in labels]
        result = uncertainty_error_metrics(
            [labels[index] for index in indexes],
            [predictions[index] for index in indexes],
            [uncertainty[index] for index in indexes],
        )
        for name, value in result.items():
            if value is not None:
                values[name].append(value)

    intervals: dict[str, tuple[float, float] | None] = {}
    alpha = (1 - confidence) / 2
    for name, items in values.items():
        if not items:
            intervals[name] = None
            continue
        items.sort()
        low = items[max(0, math.floor(alpha * len(items)))]
        high = items[min(len(items) - 1, math.ceil((1 - alpha) * len(items)) - 1)]
        intervals[name] = (low, high)
    return intervals


def summarize_uncertainty_components(
    case_ids: list[str],
    **components: dict[str, float],
) -> dict[str, dict[str, float | int]]:
    """Summarize availability and central tendency of uncertainty components."""
    summary: dict[str, dict[str, float | int]] = {}
    for name, values in components.items():
        selected = [float(values[case_id]) for case_id in case_ids if case_id in values]
        summary[name] = {
            "available": len(selected),
            "coverage": len(selected) / len(case_ids) if case_ids else 0.0,
            "mean": sum(selected) / len(selected) if selected else None,
            "minimum": min(selected) if selected else None,
            "maximum": max(selected) if selected else None,
        }
    return summary


def capability_status(
    probabilities: dict[str, Any] | None,
    uncertainty: dict[str, float] | None,
    require_uncertainty: bool = False,
    aleatoric: dict[str, float] | None = None,
    epistemic: dict[str, float] | None = None,
    ood: dict[str, float] | None = None,
    abstentions: dict[str, bool] | None = None,
    calibration_scores: dict[str, float] | None = None,
) -> dict[str, str]:
    """Declare which uncertainty components are available for the run."""
    result = {
        "probability_calibration": "applicable" if probabilities else "not_applicable",
        "selective_classification": "applicable" if probabilities else "not_applicable",
        "error_detection": "applicable" if uncertainty else "not_applicable",
        "conformal_prediction": "applicable" if calibration_scores else "not_applicable",
        "aleatoric_uncertainty": "applicable" if aleatoric else "not_applicable",
        "epistemic_uncertainty": "applicable" if epistemic else "not_applicable",
        "ood_detection": "applicable" if ood else "not_applicable",
        "abstention": "applicable" if abstentions else "not_applicable",
    }
    if require_uncertainty and not uncertainty:
        result["error_detection"] = "inconclusive"
    return result


def conformal_threshold(calibration_scores: list[float], alpha: float = 0.1) -> float:
    """Finite-sample split-conformal quantile for nonconformity scores."""
    if not calibration_scores or not 0 < alpha < 1:
        raise ValueError("Нужна непустая калибровочная выборка и alpha в (0, 1).")
    ordered = sorted(calibration_scores)
    rank = min(len(ordered) - 1, math.ceil((len(ordered) + 1) * (1 - alpha)) - 1)
    return ordered[max(0, rank)]


def conformal_coverage(
    calibration_scores: list[float],
    test_scores: list[float],
    alpha: float = 0.1,
) -> float:
    threshold = conformal_threshold(calibration_scores, alpha)
    return sum(score <= threshold for score in test_scores) / len(test_scores) if test_scores else 0.0


def conformal_coverage_by_center(
    calibration_scores: list[float],
    test_scores_by_center: dict[str, list[float]],
    alpha: float = 0.1,
    confidence: float = 0.95,
    min_cases: int = 30,
) -> list[dict[str, Any]]:
    """Per-center empirical coverage with Wilson CI.

    Marginal conformal guarantees require exchangeability of calibration and
    test data, which is not assumed across centers.
    """
    threshold = conformal_threshold(calibration_scores, alpha)
    rows = []
    for center, scores in sorted(test_scores_by_center.items()):
        covered = sum(score <= threshold for score in scores)
        n = len(scores)
        low, high = wilson_interval(covered, n, confidence) if n else (None, None)
        rows.append(
            {
                "center": center,
                "n": n,
                "covered": covered,
                "coverage": covered / n if n else None,
                "ci_low": low,
                "ci_high": high,
                "status": "insufficient_data" if n < min_cases else "evaluated",
            }
        )
    return rows
