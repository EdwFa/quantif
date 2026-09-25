"""Inter-center stability metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .metrics import binary_metrics


def metrics_by_center(
    centers: Iterable[str | None],
    labels: list[str],
    predictions: list[str],
    positive: str | None = None,
) -> dict[str, dict[str, tuple[float | None, int, int]]]:
    grouped: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for center, label, prediction in zip(centers, labels, predictions):
        center_name = center or "Не указан"
        grouped[center_name][0].append(label)
        grouped[center_name][1].append(prediction)
    return {
        center_name: binary_metrics(
            values[0],
            values[1],
            positive=positive or sorted(set(labels))[-1],
        )
        for center_name, values in grouped.items()
    }


def aggregate_center_metrics(
    centers: Iterable[str | None],
    labels: list[str],
    predictions: list[str],
    positive: str,
) -> dict[str, object]:
    """Aggregate comparable center counts and describe heterogeneity."""
    local = metrics_by_center(centers, labels, predictions, positive)
    values: dict[str, list[float]] = defaultdict(list)
    for metrics in local.values():
        for name, (value, _, denominator) in metrics.items():
            if value is not None and denominator:
                values[name].append(value)
    return {
        "centers": len(local),
        "metrics": {
            name: {
                "mean": sum(items) / len(items),
                "minimum": min(items),
                "maximum": max(items),
                "range": max(items) - min(items),
            }
            for name, items in values.items()
        },
        "local": local,
    }
