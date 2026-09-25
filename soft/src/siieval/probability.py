"""Metrics for probabilistic binary forecasts."""

from __future__ import annotations

import math
import random
from statistics import NormalDist


def _clip(value: float, eps: float = 1e-12) -> float:
    return min(1.0 - eps, max(eps, value))


def _logit(value: float) -> float:
    value = _clip(value)
    return math.log(value / (1.0 - value))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def auroc(labels: list[int], scores: list[float]) -> float:
    """Mann–Whitney AUROC of a probabilistic risk score."""
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        raise ValueError("AUROC требует оба исхода.")
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def probability_metric(name: str, labels: list[int], probabilities: list[float]) -> float:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("Метки и вероятности должны иметь одинаковый непустой размер.")
    if name == "AUROC":
        return auroc(labels, probabilities)
    if name == "Brier":
        return sum((probability - label) ** 2 for label, probability in zip(labels, probabilities)) / len(labels)
    if name == "Log Loss":
        return -sum(
            label * math.log(_clip(probability))
            + (1 - label) * math.log(_clip(1 - probability))
            for label, probability in zip(labels, probabilities)
        ) / len(labels)
    if name == "Calibration-in-the-large":
        return _logit(sum(labels) / len(labels)) - _logit(sum(probabilities) / len(probabilities))
    if name == "Calibration slope":
        x = [_logit(value) for value in probabilities]
        intercept = 0.0
        slope = 1.0
        for _ in range(30):
            fitted = [_sigmoid(intercept + slope * feature) for feature in x]
            residual = [label - prediction for label, prediction in zip(labels, fitted)]
            h00 = sum(prediction * (1 - prediction) for prediction in fitted)
            h01 = sum(weight * feature for weight, feature in zip(
                (prediction * (1 - prediction) for prediction in fitted), x
            ))
            h11 = sum(weight * feature * feature for weight, feature in zip(
                (prediction * (1 - prediction) for prediction in fitted), x
            ))
            g0 = sum(residual)
            g1 = sum(item * feature for item, feature in zip(residual, x))
            determinant = h00 * h11 - h01 * h01
            if abs(determinant) < 1e-12:
                break
            intercept += (h11 * g0 - h01 * g1) / determinant
            slope += (-h01 * g0 + h00 * g1) / determinant
        return slope
    raise ValueError(f"Неизвестный вероятностный показатель: {name}")


def bootstrap_metric_interval(
    name: str,
    labels: list[int],
    probabilities: list[float],
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(labels)
    values = []
    for _ in range(replicates):
        indexes = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[index] for index in indexes]
        sample_probabilities = [probabilities[index] for index in indexes]
        try:
            values.append(probability_metric(name, sample_labels, sample_probabilities))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    if not values:
        raise ValueError("Не удалось сформировать bootstrap-репликации.")
    values.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = max(0, min(len(values) - 1, math.floor(alpha * len(values))))
    high_index = max(0, min(len(values) - 1, math.ceil((1 - alpha) * len(values)) - 1))
    return values[low_index], values[high_index]


def reliability_points(
    labels: list[int], probabilities: list[float], bins: int = 10
) -> list[dict[str, float]]:
    points = []
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        selected = [
            (label, probability)
            for label, probability in zip(labels, probabilities)
            if low <= probability < high or (index == bins - 1 and probability == high)
        ]
        if selected:
            points.append({
                "bin": (low + high) / 2,
                "predicted": sum(item[1] for item in selected) / len(selected),
                "observed": sum(item[0] for item in selected) / len(selected),
                "count": float(len(selected)),
            })
    return points
