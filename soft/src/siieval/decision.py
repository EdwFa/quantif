"""Final decision rule Δ (Section 3.7.9) with design feasibility and sensitivity to
admissible analysis scenarios."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping

from .domain import DecisionRecord

CONFORMS = "соответствует"
DOES_NOT_CONFORM = "не соответствует"
INCONCLUSIVE = "неопределенно"


def core_decision(statuses: Iterable[str]) -> str:
    """Δ_core(σ): any fail → does not conform; all pass → conforms; otherwise inconclusive.

    ``not_applicable`` statuses must already be removed (they are allowed by R(t) only)."""
    values = list(statuses)
    if any(value == "fail" for value in values):
        return DOES_NOT_CONFORM
    if values and all(value == "pass" for value in values):
        return CONFORMS
    return INCONCLUSIVE


def apply_rule(
    primary_core: str,
    ready: bool,
    feasible: bool | None = True,
    alternatives: Mapping[str, str] | None = None,
) -> tuple[str, int, str | None]:
    """Rows of rule 3.7.9 checked top-down. Returns (Δ, row, S_sens)."""
    alternatives = dict(alternatives or {})
    sensitivity = None
    if alternatives:
        stable = all(value == primary_core for value in alternatives.values())
        sensitivity = "устойчиво" if stable else "неустойчиво"
    if not ready or feasible is False:
        return INCONCLUSIVE, 1, sensitivity
    if sensitivity == "неустойчиво":
        return INCONCLUSIVE, 2, sensitivity
    return primary_core, 3, sensitivity


def decide_with_sensitivity(
    primary: DecisionRecord,
    alternatives: Mapping[str, DecisionRecord],
    design_feasible: bool | None = None,
) -> DecisionRecord:
    """Combine the primary scenario σ0 with admissible alternative scenarios Σ_adm.

    Each record must come from ``evaluate`` on the same frozen data under one admissible
    analysis scenario; their core decisions Δ_core(σ) are compared (Section 3.7.3)."""
    feasible = primary.design_feasible if design_feasible is None else design_feasible
    core = _core_of(primary)
    alt = {name: _core_of(record) for name, record in alternatives.items()}
    status, row, sensitivity = apply_rule(core, primary.quality_report.data_ready, feasible, alt)
    reasons = tuple(primary.reasons)
    if row == 2:
        changed = [name for name, value in alt.items() if value != core]
        reasons = (
            f"Вывод неустойчив: основной сценарий дает «{core}», "
            f"сценарии {', '.join(changed)} — иной вывод.",
        ) + reasons
    return replace(
        primary,
        status=status,
        reasons=reasons,
        rule_row=row,
        design_feasible=feasible,
        sensitivity_status=sensitivity,
        scenario_statuses={"sigma0": core, **alt},
    )


def _core_of(record: DecisionRecord) -> str:
    return record.scenario_statuses.get("sigma0", record.status)
