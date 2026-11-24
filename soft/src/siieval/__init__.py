"""Reproducible evaluation of diagnostic AI systems."""

__version__ = "0.2.0"

from .decision import apply_rule, core_decision, decide_with_sensitivity
from .domain import (
    DecisionRecord,
    EvaluationRun,
    GTRecord,
    MetricResult,
    Requirement,
    RequirementPassport,
    TestCase,
)

__all__ = [
    "apply_rule",
    "core_decision",
    "decide_with_sensitivity",
    "DecisionRecord",
    "EvaluationRun",
    "GTRecord",
    "MetricResult",
    "Requirement",
    "RequirementPassport",
    "TestCase",
]
