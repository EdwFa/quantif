"""Selective classification and reject-option metrics."""

from __future__ import annotations

from typing import Any


def selective_metrics(
    labels: list[str],
    predictions: list[str],
    probabilities: list[Any],
    threshold: float,
) -> dict[str, float | int]:
    if not (0 <= threshold <= 1):
        raise ValueError("Порог уверенности должен лежать в диапазоне [0, 1].")
    if not (len(labels) == len(predictions) == len(probabilities)):
        raise ValueError("Метки, прогнозы и вероятности должны иметь одинаковый размер.")
    confidence = [
        max(record.values()) if isinstance(record, dict) else max(float(record), 1 - float(record))
        for record in probabilities
    ]
    accepted = [index for index, value in enumerate(confidence) if value >= threshold]
    errors = sum(predictions[index] != labels[index] for index in accepted)
    accepted_count = len(accepted)
    total = len(labels)
    return {
        "threshold": threshold,
        "coverage": accepted_count / total if total else 0.0,
        "selective_risk": errors / accepted_count if accepted_count else None,
        "abstention_rate": 1 - accepted_count / total if total else 0.0,
        "accepted": accepted_count,
        "abstained": total - accepted_count,
    }


def risk_coverage_curve(
    labels: list[str],
    predictions: list[str],
    probabilities: list[Any],
    thresholds: list[float] | None = None,
) -> list[dict[str, float | int | None]]:
    thresholds = thresholds or [index / 20 for index in range(21)]
    return [
        selective_metrics(labels, predictions, probabilities, threshold)
        for threshold in thresholds
    ]
