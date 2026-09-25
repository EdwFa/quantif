"""Paired comparison of diagnostic AI systems on the same test cases."""

from __future__ import annotations

import math
import random

from .metrics import binary_metrics


def validate_paired_predictions(
    case_ids: list[str],
    labels: dict[str, str],
    predictions: dict[str, dict[str, str]],
) -> tuple[bool, list[str]]:
    errors = []
    expected = set(case_ids)
    if len(expected) != len(case_ids):
        errors.append("В общем наборе обнаружены дубликаты case_id.")
    for model_id, model_predictions in predictions.items():
        actual = set(model_predictions)
        missing = expected - actual
        extra = actual - expected
        if missing:
            errors.append(f"{model_id}: отсутствуют прогнозы для {len(missing)} случаев.")
        if extra:
            errors.append(f"{model_id}: найдены прогнозы для неизвестных случаев.")
    if set(labels) != expected:
        errors.append("Набор эталонных меток не совпадает с набором case_id.")
    return not errors, errors


def paired_metric_difference(
    metric: str,
    labels: list[str],
    predictions_a: list[str],
    predictions_b: list[str],
    positive: str | None = None,
) -> tuple[float | None, float | None, float | None]:
    positive = positive or sorted(set(labels))[-1]
    values_a = binary_metrics(labels, predictions_a, positive)
    values_b = binary_metrics(labels, predictions_b, positive)
    value_a = values_a.get(metric, (None, None, None))[0]
    value_b = values_b.get(metric, (None, None, None))[0]
    difference = value_a - value_b if value_a is not None and value_b is not None else None
    return value_a, value_b, difference


def paired_bootstrap_interval(
    metric: str,
    labels: list[str],
    predictions_a: list[str],
    predictions_b: list[str],
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
    positive: str | None = None,
) -> tuple[float, float]:
    n = len(labels)
    if n == 0 or len(predictions_a) != n or len(predictions_b) != n:
        raise ValueError("Парные массивы должны иметь одинаковый непустой размер.")
    rng = random.Random(seed)
    differences = []
    for _ in range(replicates):
        indexes = [rng.randrange(n) for _ in range(n)]
        sampled_labels = [labels[index] for index in indexes]
        sampled_a = [predictions_a[index] for index in indexes]
        sampled_b = [predictions_b[index] for index in indexes]
        _, _, difference = paired_metric_difference(
            metric, sampled_labels, sampled_a, sampled_b, positive=positive
        )
        if difference is not None:
            differences.append(difference)
    if not differences:
        raise ValueError(f"Невозможно оценить разность {metric}.")
    differences.sort()
    alpha = (1 - confidence) / 2
    low = differences[max(0, math.floor(alpha * len(differences)))]
    high = differences[min(len(differences) - 1, math.ceil((1 - alpha) * len(differences)) - 1)]
    return low, high


def discordance_table(
    labels: list[str],
    predictions_a: list[str],
    predictions_b: list[str],
) -> dict[str, int]:
    correct_a = [prediction == label for label, prediction in zip(labels, predictions_a)]
    correct_b = [prediction == label for label, prediction in zip(labels, predictions_b)]
    return {
        "a_only_correct": sum(a and not b for a, b in zip(correct_a, correct_b)),
        "b_only_correct": sum(b and not a for a, b in zip(correct_a, correct_b)),
        "both_correct": sum(a and b for a, b in zip(correct_a, correct_b)),
        "both_incorrect": sum(not a and not b for a, b in zip(correct_a, correct_b)),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, preserving input order."""
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(indexed):
        running = max(running, min(1.0, (len(p_values) - rank) * value))
        adjusted[index] = running
    return adjusted


def vsi(
    metric_values: dict[str, float],
    weights: dict[str, float],
    directions: dict[str, str],
) -> float:
    """Weighted clinical-value index after direction normalization."""
    if not metric_values:
        raise ValueError("Для V_SI нужен хотя бы один показатель.")
    total_weight = sum(weights.get(name, 1.0) for name in metric_values)
    if total_weight <= 0:
        raise ValueError("Сумма весов должна быть положительной.")
    score = 0.0
    for name, value in metric_values.items():
        normalized = value if directions.get(name, "higher-is-better") == "higher-is-better" else 1.0 - value
        score += weights.get(name, 1.0) * normalized
    return score / total_weight


def pareto_front(
    models: dict[str, dict[str, float]],
    directions: dict[str, str],
) -> list[str]:
    """Return non-dominated models under the declared metric directions."""
    def dominates(left: dict[str, float], right: dict[str, float]) -> bool:
        better_or_equal = True
        strictly_better = False
        for name, right_value in right.items():
            left_value = left[name]
            if directions.get(name, "higher-is-better") == "lower-is-better":
                left_value, right_value = -left_value, -right_value
            better_or_equal &= left_value >= right_value
            strictly_better |= left_value > right_value
        return better_or_equal and strictly_better

    return [
        model
        for model, values in models.items()
        if not any(
            other != model and dominates(other_values, values)
            for other, other_values in models.items()
        )
    ]


def ranking_si(
    models: dict[str, dict[str, float]],
    weights: dict[str, float],
    directions: dict[str, str],
) -> list[tuple[str, float]]:
    """Rank models by V_SI; Pareto status remains available separately."""
    ranked = [
        (model, vsi(values, weights, directions))
        for model, values in models.items()
    ]
    return sorted(ranked, key=lambda item: item[1], reverse=True)
