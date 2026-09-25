"""Deterministic fixed-design sample-size and cost planning."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from .domain import Requirement
from .intervals import required_binomial_n


def plan_requirements(
    requirements: Iterable[Requirement],
    labels: list[str],
    cost_positive: float,
    cost_negative: float,
    cost_verification: float = 0.0,
    cost_additional: float = 0.0,
) -> dict[str, object]:
    counts = Counter(labels)
    rows: list[dict[str, object]] = []
    total_cost = 0.0
    shortfall_cost = 0.0
    for requirement in requirements:
        if (
            requirement.expected_value is None
            or requirement.max_half_width is None
            or not 0 < requirement.expected_value < 1
        ):
            rows.append({"Показатель": requirement.name, "Статус": "неопределенно"})
            continue
        threshold = None if requirement.direction == "target-range" else requirement.threshold
        try:
            required = required_binomial_n(
                requirement.expected_value,
                requirement.max_half_width,
                requirement.confidence,
                threshold,
                requirement.direction,
            )
        except ValueError:
            rows.append(
                {
                    "Показатель": requirement.name,
                    "Статус": "недостижимо: ожидаемое значение не лучше порога",
                }
            )
            continue
        metric, _, class_name = requirement.name.partition(":")
        positive = metric in {"Sensitivity", "FNR"}
        available = (
            counts[class_name]
            if positive and class_name
            else len(labels) - counts[class_name]
            if class_name
            else len(labels)
        )
        unit = (cost_positive if positive else cost_negative) + cost_verification + cost_additional
        missing = max(0, required - available)
        cost = required * unit
        total_cost += cost
        shortfall_cost += missing * unit
        rows.append(
            {
                "Показатель": requirement.name,
                "Требуемый знаменатель": required,
                "Доступно сейчас": available,
                "Недобор": missing,
                "Стоимость": cost,
                "Стоимость недобора": missing * unit,
                "Статус": "готов" if missing == 0 else "недостаточно данных",
            }
        )
    return {
        "rows": rows,
        "total_cost": total_cost,
        "shortfall_cost": shortfall_cost,
    }
