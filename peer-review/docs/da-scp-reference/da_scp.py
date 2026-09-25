"""Dependency-free reference implementation of DA-SCP calibration.

The implementation follows ``formal-domain-aware-conformal-method.md``:
domain mass is balanced exactly with :class:`fractions.Fraction`, the missing
outer domain is represented by an explicit +infinity atom, and quantiles are
left weighted quantiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Number
from typing import Any, Callable, Iterable, Sequence, TypeVar


Score = Any
Label = TypeVar("Label")


@dataclass(frozen=True)
class WeightedAtom:
    """A calibration atom and its exact probability mass."""

    score: Score
    weight: Fraction
    domain: int | None
    sample: int | None
    call: int | None = None


@dataclass(frozen=True)
class CalibrationResult:
    """Threshold, exact calibration measure, and estimand metadata."""

    threshold: Score
    alpha: Fraction
    atoms: tuple[WeightedAtom, ...]
    target_unit: str
    coverage_event: str
    aggregation_within_sample: str
    quantile: str = "left_weighted_with_outer_infinity_atom"
    ties: str = "include_boundary"

    @property
    def finite_atoms(self) -> tuple[WeightedAtom, ...]:
        return tuple(atom for atom in self.atoms if atom.domain is not None)

    @property
    def infinity_atom(self) -> WeightedAtom:
        return self.atoms[-1]


PRIMARY_TARGET_UNIT = "random_sample_in_random_exchangeable_domain"
PRIMARY_COVERAGE_EVENT = "all_calls_of_target_sample"
PATH_TARGET_UNIT = "random_call_in_random_sample_in_random_exchangeable_domain"
PATH_COVERAGE_EVENT = "single_random_call"


def _as_fraction(value: Any, *, name: str) -> Fraction:
    """Convert decimal-like input without inheriting binary-float error."""

    if isinstance(value, bool):
        raise TypeError(f"{name} must be a rational number, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    try:
        # str(0.1) expresses the caller-facing decimal, unlike Fraction(0.1).
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise TypeError(f"{name} must be convertible to a rational number") from exc


def _validate_alpha(alpha: Any) -> Fraction:
    result = _as_fraction(alpha, name="alpha")
    if not 0 < result < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    return result


def _validate_score(score: Score) -> None:
    if isinstance(score, bool) or not isinstance(score, Number):
        raise TypeError("scores must be finite real values")
    try:
        if score != score or score in (math.inf, -math.inf):
            raise ValueError("calibration scores must be finite real values")
        # Force an orderability check while preserving the original score type.
        _ = score < score
    except TypeError as exc:
        raise TypeError("calibration scores must be ordered real values") from exc


def _validate_nonempty_domains(domains: Sequence[Sequence[Any]]) -> None:
    if not domains:
        raise ValueError("at least one calibration domain is required")
    if any(not domain for domain in domains):
        raise ValueError("every calibration domain must contain a sample")


def _left_weighted_quantile(
    finite_atoms: Iterable[WeightedAtom],
    *,
    alpha: Fraction,
    domain_count: int,
) -> tuple[Score, tuple[WeightedAtom, ...]]:
    atoms = tuple(finite_atoms)
    infinity_atom = WeightedAtom(
        score=math.inf,
        weight=Fraction(1, domain_count + 1),
        domain=None,
        sample=None,
    )
    ordered = tuple(sorted(atoms, key=lambda atom: atom.score)) + (infinity_atom,)
    target = 1 - alpha
    cumulative = Fraction(0)
    for atom in ordered:
        cumulative += atom.weight
        if cumulative >= target:
            return atom.score, ordered
    raise AssertionError("calibration measure must have total mass one")


def calibrate_primary_scores(
    sample_scores_by_domain: Sequence[Sequence[Score]],
    alpha: Any,
) -> CalibrationResult:
    """Calibrate primary DA-SCP from precomputed sample-maximum scores.

    Each outer item is one domain and each inner score is one sample. Every
    domain receives exact mass ``1 / (D + 1)`` regardless of its sample count.
    """

    _validate_nonempty_domains(sample_scores_by_domain)
    rational_alpha = _validate_alpha(alpha)
    domain_count = len(sample_scores_by_domain)
    atoms: list[WeightedAtom] = []
    for domain_index, domain in enumerate(sample_scores_by_domain):
        sample_count = len(domain)
        weight = Fraction(1, (domain_count + 1) * sample_count)
        for sample_index, score in enumerate(domain):
            _validate_score(score)
            atoms.append(
                WeightedAtom(score, weight, domain_index, sample_index)
            )
    threshold, ordered = _left_weighted_quantile(
        atoms, alpha=rational_alpha, domain_count=domain_count
    )
    return CalibrationResult(
        threshold=threshold,
        alpha=rational_alpha,
        atoms=ordered,
        target_unit=PRIMARY_TARGET_UNIT,
        coverage_event=PRIMARY_COVERAGE_EVENT,
        aggregation_within_sample="maximum",
    )


def calibrate_primary(
    call_scores_by_domain: Sequence[Sequence[Sequence[Score]]],
    alpha: Any,
) -> CalibrationResult:
    """Calibrate primary DA-SCP from domain/sample/call score arrays."""

    _validate_nonempty_domains(call_scores_by_domain)
    sample_scores: list[list[Score]] = []
    for domain in call_scores_by_domain:
        domain_scores: list[Score] = []
        for calls in domain:
            if not calls:
                raise ValueError("every sample must contain at least one call")
            for score in calls:
                _validate_score(score)
            domain_scores.append(max(calls))
        sample_scores.append(domain_scores)
    return calibrate_primary_scores(sample_scores, alpha)


def calibrate_path(
    call_scores_by_domain: Sequence[Sequence[Sequence[Score]]],
    alpha: Any,
) -> CalibrationResult:
    """Calibrate the separate domain -> sample -> call path estimand."""

    _validate_nonempty_domains(call_scores_by_domain)
    rational_alpha = _validate_alpha(alpha)
    domain_count = len(call_scores_by_domain)
    atoms: list[WeightedAtom] = []
    for domain_index, domain in enumerate(call_scores_by_domain):
        sample_count = len(domain)
        for sample_index, calls in enumerate(domain):
            if not calls:
                raise ValueError("every sample must contain at least one call")
            call_count = len(calls)
            weight = Fraction(
                1, (domain_count + 1) * sample_count * call_count
            )
            for call_index, score in enumerate(calls):
                _validate_score(score)
                atoms.append(
                    WeightedAtom(
                        score, weight, domain_index, sample_index, call_index
                    )
                )
    threshold, ordered = _left_weighted_quantile(
        atoms, alpha=rational_alpha, domain_count=domain_count
    )
    return CalibrationResult(
        threshold=threshold,
        alpha=rational_alpha,
        atoms=ordered,
        target_unit=PATH_TARGET_UNIT,
        coverage_event=PATH_COVERAGE_EVENT,
        aggregation_within_sample="none_path_weighting",
    )


def covered(score: Score, threshold: Score) -> bool:
    """Return the closed-boundary event ``score <= threshold``."""

    return score <= threshold


def sample_covered(call_scores: Iterable[Score], threshold: Score) -> bool:
    """Return simultaneous coverage of all calls in one target sample."""

    scores = tuple(call_scores)
    if not scores:
        raise ValueError("a target sample must contain at least one call")
    return all(covered(score, threshold) for score in scores)


def prediction_set(
    x: Any,
    candidates: Iterable[Label],
    score: Callable[[Any, Label], Score],
    threshold: Score,
) -> list[Label]:
    """Materialize ``{y: score(x, y) <= threshold}`` in candidate order."""

    return [label for label in candidates if covered(score(x, label), threshold)]
