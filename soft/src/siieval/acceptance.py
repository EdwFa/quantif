"""Three-valued acceptance rules for metric confidence intervals (Sections 3.1 and 3.7.5).

Accept_i is checked on the interval CI of level 1 - alpha, Reject_i on the interval CI^R of
level 1 - alpha / k_R (for proportions: Clopper–Pearson). A metric gets ``pass`` when the
requirement is proven, ``fail`` when the violation is proven and ``inconclusive`` otherwise.
"""

from __future__ import annotations

from .domain import MetricResult, Requirement


def _with(result: MetricResult, **changes) -> MetricResult:
    return MetricResult(**{**result.__dict__, **changes})


def _accept_reject(
    requirement: Requirement,
    low: float,
    high: float,
    r_low: float,
    r_high: float,
) -> tuple[bool, bool]:
    if requirement.direction == "higher-is-better":
        threshold = requirement.threshold or 0.0
        return low >= threshold, r_high < threshold
    if requirement.direction == "lower-is-better":
        threshold = requirement.threshold if requirement.threshold is not None else 1.0
        return high <= threshold, r_low > threshold
    if requirement.target_range is None:
        raise ValueError(f"Для {requirement.name} не задан target_range.")
    lower, upper = requirement.target_range
    return (low >= lower and high <= upper), (r_high < lower or r_low > upper)


def assess_metric(result: MetricResult, requirement: Requirement) -> MetricResult:
    if requirement.applicability == "not_applicable":
        return _with(
            result,
            status="not_applicable",
            applicability="not_applicable",
            message="Показатель не применим к данной конфигурации СИИ.",
        )
    if result.value is None or result.ci_low is None or result.ci_high is None:
        return _with(result, status="inconclusive", message=result.message or "Недостаточно данных.")

    r_low, r_high = result.ci_r_low, result.ci_r_high
    notes: list[str] = []
    if r_low is None or r_high is None:
        # CI^R is not available (e.g. bootstrap metrics computed at one level only):
        # the violation condition falls back to CI and the record says so.
        r_low, r_high = result.ci_low, result.ci_high
        notes.append("Интервал CI^R недоступен: условие нарушения проверено по CI без поправки k_R.")
    accept, reject = _accept_reject(requirement, result.ci_low, result.ci_high, r_low, r_high)
    if accept and reject:  # cannot happen when both intervals contain the estimate
        raise ValueError(f"{requirement.name}: условия Accept и Reject выполнены одновременно.")

    if reject:
        notes.insert(0, "Нарушение требования доказано (CI^R целиком за порогом).")
        return _with(result, status="fail", message=" ".join(notes))

    if result.required_denominator is not None and (
        result.denominator is None or result.denominator < result.required_denominator
    ):
        notes.insert(
            0,
            f"Недостаточный объем знаменателя: {result.denominator or 0}; "
            f"требуется примерно не менее {result.required_denominator}.",
        )
        return _with(result, status="inconclusive", message=" ".join(notes))
    if (
        requirement.max_half_width is not None
        and (result.ci_high - result.ci_low) / 2 > requirement.max_half_width
    ):
        notes.insert(
            0,
            f"Ширина CI недостаточна: фактическая полуширина "
            f"{(result.ci_high - result.ci_low) / 2:.4f} превышает "
            f"допустимую {requirement.max_half_width:.4f}.",
        )
        return _with(result, status="inconclusive", message=" ".join(notes))
    if accept:
        return _with(result, status="pass", message=" ".join(notes) or result.message)
    notes.insert(0, "Интервал содержит порог: ни выполнение, ни нарушение не доказано.")
    return _with(result, status="inconclusive", message=" ".join(notes))


def assess_scalar_metric(result: MetricResult, requirement: Requirement) -> MetricResult:
    """A metric without a confidence interval cannot prove either outcome (Section 3.7.5)."""
    if requirement.applicability == "not_applicable":
        return _with(result, status="not_applicable", applicability="not_applicable")
    return _with(
        result,
        status="inconclusive",
        message=(
            "Доверительный интервал не рассчитан: точечное значение "
            f"{'—' if result.value is None else f'{result.value:.4f}'} не доказывает ни "
            "выполнение, ни нарушение требования (раздел 3.7.5)."
        ),
    )
