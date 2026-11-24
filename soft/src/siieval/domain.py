"""Typed domain objects used by the evaluation pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Direction = Literal["higher-is-better", "lower-is-better", "target-range"]
IntervalMethod = Literal["wilson", "bca", "stratified_bca"]
ReferenceStandard = Literal["objective", "consensus", "temporal", "procedural", "mixed"]
Applicability = Literal["applicable", "not_applicable", "inconclusive"]
DecisionStatus = Literal["соответствует", "не соответствует", "неопределенно"]


@dataclass(frozen=True)
class Requirement:
    name: str
    threshold: float | None = None
    direction: Direction = "higher-is-better"
    confidence: float = 0.95
    expected_value: float | None = None
    max_half_width: float | None = None
    interval_method: IntervalMethod = "wilson"
    bootstrap_replicates: int = 2000
    required: bool = True
    target_range: tuple[float, float] | None = None
    estimand: str | None = None
    applicability: Applicability = "applicable"
    stratum: str | None = None
    center_required: bool = False
    tolerance: float | None = None


@dataclass(frozen=True)
class RequirementPassport:
    role: str
    requirements: tuple[Requirement, ...]
    protocol_id: str = "unspecified"
    population: str | None = None
    version: str = "1"
    reference_standard: ReferenceStandard | None = None
    unverified_excluded: int = 0
    min_center_cases: int = 30
    k_r: int | None = None

    @property
    def violation_conditions(self) -> int:
        """k_R: number of violation conditions over mandatory applicable checks (Section 3.1.2.2).

        A one-sided check contributes 1, a target-range check contributes 2. An explicit
        passport value overrides the computed one.
        """
        if self.k_r is not None:
            return max(1, int(self.k_r))
        total = sum(
            2 if item.direction == "target-range" else 1
            for item in self.requirements
            if item.required and item.applicability != "not_applicable"
        )
        return max(1, total)

    @property
    def primary_requirements(self) -> tuple[Requirement, ...]:
        return tuple(item for item in self.requirements if item.required)


@dataclass(frozen=True)
class TestCase:
    case_id: str
    patient_id: str
    true_label: str | None
    center: str | None = None
    stratum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GTRecord:
    case_id: str
    label: str | None
    status: Literal["verified", "uncertain", "excluded"] = "verified"
    source: str | None = None
    quality_score: float | None = None


@dataclass(frozen=True)
class EvaluationRun:
    model_id: str
    model_version: str
    predictions: dict[str, str]
    probabilities: dict[str, Any] = field(default_factory=dict)
    uncertainty: dict[str, float] = field(default_factory=dict)
    aleatoric_uncertainty: dict[str, float] = field(default_factory=dict)
    epistemic_uncertainty: dict[str, float] = field(default_factory=dict)
    uncertainty_score: dict[str, float] = field(default_factory=dict)
    ood_score: dict[str, float] = field(default_factory=dict)
    abstentions: dict[str, bool] = field(default_factory=dict)
    uncertainty_method: str | None = None
    uncertainty_version: str | None = None
    calibration_probabilities: dict[str, Any] = field(default_factory=dict)
    calibration_labels: dict[str, str] = field(default_factory=dict)
    calibration_scores: dict[str, float] = field(default_factory=dict)
    calibration_case_ids: tuple[str, ...] = ()
    reference_features: dict[str, list[float]] = field(default_factory=dict)
    test_features: dict[str, list[float]] = field(default_factory=dict)
    shift_method: str | None = None


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float | None
    numerator: int | None
    denominator: int | None
    ci_low: float | None = None
    ci_high: float | None = None
    required_denominator: int | None = None
    interval_method: str | None = None
    status: str = "not-evaluated"
    message: str | None = None
    applicability: Applicability = "applicable"
    estimand: str | None = None
    stratum: str | None = None
    center: str | None = None
    seed: int | None = None
    ci_r_low: float | None = None
    ci_r_high: float | None = None
    ci_r_method: str | None = None


@dataclass(frozen=True)
class QualityReport:
    protocol_id: str
    model_id: str
    model_version: str
    data_ready: bool
    warnings: tuple[str, ...]
    metrics: tuple[MetricResult, ...]


@dataclass(frozen=True)
class DecisionRecord:
    status: DecisionStatus
    protocol_id: str
    model_id: str
    model_version: str
    reasons: tuple[str, ...]
    quality_report: QualityReport
    limitations: tuple[str, ...] = ()
    rule_row: int | None = None
    design_feasible: bool | None = None
    sensitivity_status: str | None = None
    scenario_statuses: dict[str, str] = field(default_factory=dict)
    k_r: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
