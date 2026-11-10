"""Acceptance rules for metric confidence intervals."""

from __future__ import annotations

from .domain import MetricResult, Requirement


def assess_metric(result: MetricResult, requirement: Requirement) -> MetricResult:
    if requirement.applicability == "not_applicable":
        return MetricResult(
            **{
                **result.__dict__,
                "status": "not_applicable",
                "applicability": "not_applicable",
                "message": "Показатель не применим к данной конфигурации СИИ.",
            }
        )
    if result.value is None or result.ci_low is None or result.ci_high is None:
        return MetricResult(**{**result.__dict__, "status": "inconclusive", "message": "Недостаточно данных."})
    if result.required_denominator is not None and (
        result.denominator is None or result.denominator < result.required_denominator
    ):
        return MetricResult(
            **{
                **result.__dict__,
                "status": "inconclusive",
                "message": (
                    f"Недостаточный объем знаменателя: {result.denominator or 0}; "
                    f"требуется примерно не менее {result.required_denominator}."
                ),
            }
        )
    if (
        requirement.max_half_width is not None
        and (result.ci_high - result.ci_low) / 2 > requirement.max_half_width
    ):
        return MetricResult(
            **{
                **result.__dict__,
                "status": "inconclusive",
                "message": (
                    f"Ширина CI недостаточна: фактическая полуширина "
                    f"{(result.ci_high - result.ci_low) / 2:.4f} превышает "
                    f"допустимую {requirement.max_half_width:.4f}."
                ),
            }
        )
    if requirement.direction == "higher-is-better":
        passed = result.ci_low >= (requirement.threshold or 0.0)
    elif requirement.direction == "lower-is-better":
        passed = result.ci_high <= (requirement.threshold or 1.0)
    else:
        if requirement.target_range is None:
            raise ValueError(f"Для {requirement.name} не задан target_range.")
        low, high = requirement.target_range
        passed = result.ci_low >= low and result.ci_high <= high
    status = "pass" if passed else "fail"
    return MetricResult(**{**result.__dict__, "status": status})


def assess_scalar_metric(result: MetricResult, requirement: Requirement) -> MetricResult:
    """Assess a non-binomial scalar metric such as PSI or coverage."""
    if result.value is None:
        return MetricResult(
            **{**result.__dict__, "status": "inconclusive", "message": "Значение не рассчитано."}
        )
    if requirement.direction == "higher-is-better":
        passed = result.value >= (requirement.threshold or 0.0)
    elif requirement.direction == "lower-is-better":
        passed = result.value <= (requirement.threshold or 1.0)
    else:
        if requirement.target_range is None:
            raise ValueError(f"Для {requirement.name} не задан target_range.")
        passed = requirement.target_range[0] <= result.value <= requirement.target_range[1]
    return MetricResult(
        **{
            **result.__dict__,
            "status": "pass" if passed else "fail",
            "message": "Скалярный критерий оценен без биномиального CI.",
        }
    )
