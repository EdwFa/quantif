"""Distribution-shift and uncertainty-decomposition diagnostics."""

from __future__ import annotations

import math
from typing import Iterable


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return ordered[left]
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def population_stability_index(
    reference: list[float],
    test: list[float],
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using reference quantile bins."""
    if not reference or not test or bins < 2:
        raise ValueError("Нужны непустые выборки и минимум две bins.")
    edges = [_quantile(reference, index / bins) for index in range(bins + 1)]
    edges = sorted(set(edges))
    if len(edges) < 2:
        return 0.0

    def distribution(values: list[float]) -> list[float]:
        counts = [0] * (len(edges) - 1)
        for value in values:
            index = min(
                len(counts) - 1,
                max(0, next((i for i in range(len(edges) - 1) if value <= edges[i + 1]), len(counts) - 1)),
            )
            counts[index] += 1
        total = len(values)
        return [(count + epsilon) / (total + epsilon * len(counts)) for count in counts]

    reference_distribution = distribution(reference)
    test_distribution = distribution(test)
    return sum(
        (test_share - reference_share)
        * math.log(test_share / reference_share)
        for reference_share, test_share in zip(reference_distribution, test_distribution)
    )


def wasserstein_1d(reference: list[float], test: list[float], points: int = 101) -> float:
    """Approximate the first Wasserstein distance for one-dimensional features."""
    if not reference or not test:
        raise ValueError("Выборки не должны быть пустыми.")
    return sum(
        abs(
            _quantile(reference, index / (points - 1))
            - _quantile(test, index / (points - 1))
        )
        for index in range(points)
    ) / points


def distribution_shift_report(
    reference_features: dict[str, list[float]],
    test_features: dict[str, list[float]],
    psi_threshold: float = 0.2,
) -> list[dict[str, float | int | str]]:
    """Compare matching numeric features without using test labels."""
    rows = []
    for feature in sorted(set(reference_features) & set(test_features)):
        reference = reference_features[feature]
        test = test_features[feature]
        psi = population_stability_index(reference, test)
        distance = wasserstein_1d(reference, test)
        rows.append(
            {
                "Признак": feature,
                "n reference": len(reference),
                "n test": len(test),
                "PSI": psi,
                "Wasserstein": distance,
                "Статус": "shift обнаружен" if psi >= psi_threshold else "сдвиг не обнаружен",
            }
        )
    return rows


def uncertainty_decomposition_report(
    case_ids: list[str],
    aleatoric: dict[str, float],
    epistemic: dict[str, float],
    total: dict[str, float] | None = None,
) -> dict[str, object]:
    """Summarize separate uncertainty sources without assuming additivity."""
    components = {"aleatoric": aleatoric, "epistemic": epistemic}
    result: dict[str, object] = {"method": "reported_components", "components": {}}
    for name, values in components.items():
        selected = [values[case_id] for case_id in case_ids if case_id in values]
        result["components"][name] = {
            "available": len(selected),
            "coverage": len(selected) / len(case_ids) if case_ids else 0.0,
            "mean": sum(selected) / len(selected) if selected else None,
            "minimum": min(selected) if selected else None,
            "maximum": max(selected) if selected else None,
        }
    if total:
        selected_total = [total[case_id] for case_id in case_ids if case_id in total]
        result["total"] = {
            "available": len(selected_total),
            "coverage": len(selected_total) / len(case_ids) if case_ids else 0.0,
            "mean": sum(selected_total) / len(selected_total) if selected_total else None,
        }
    result["additivity_checked"] = False
    result["note"] = "Компоненты не складываются автоматически без спецификации модели."
    return result
