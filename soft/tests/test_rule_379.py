"""Rule 3.7.9 conformance: the 14 scenarios of Table 4.15 (dissertation, Section 4.8.4)
and pipeline-level checks of the three-valued acceptance."""

from dataclasses import replace

import pytest

from siieval.acceptance import assess_metric
from siieval.decision import apply_rule, core_decision, decide_with_sensitivity
from siieval.domain import EvaluationRun, GTRecord, MetricResult, Requirement, RequirementPassport, TestCase
from siieval.intervals import clopper_pearson_interval, wilson_interval
from siieval.pipeline import evaluate


def metric(name, direction, threshold, ci, ci_r, target=None, applicable=True, na_allowed=False):
    applicability = "applicable" if applicable else ("not_applicable" if na_allowed else "applicable")
    requirement = Requirement(
        name,
        threshold=threshold,
        direction=direction,
        target_range=target,
        applicability=applicability,
    )
    if not applicable:
        result = MetricResult(name, None, None, None)
        status = assess_metric(result, requirement).status
        # a mandatory output that is absent and not allowed as not_applicable is a fail
        return "fail" if status == "inconclusive" and not na_allowed else status
    value = (ci[0] + ci[1]) / 2
    result = MetricResult(name, value, None, None, ci[0], ci[1], ci_r_low=ci_r[0], ci_r_high=ci_r[1])
    return assess_metric(result, requirement).status


def H(name, low, high, r_low=None, r_high=None, threshold=0.90):
    return (name, "higher-is-better", threshold, (low, high),
            (low - 0.02 if r_low is None else r_low, high + 0.02 if r_high is None else r_high), None)


def L(name, low, high, threshold=0.20):
    return (name, "lower-is-better", threshold, (low, high), (low - 0.01, high + 0.01), None)


def T(name, low, high, lower=0.75, upper=1.25):
    return (name, "target-range", None, (low, high), (low - 0.05, high + 0.05), (lower, upper))


OK = [
    H("Se", 0.91, 0.96),
    H("Sp", 0.91, 0.96, threshold=0.85),
    L("Brier", 0.12, 0.17),
    T("slope", 0.85, 1.15),
    H("Центр A: Se", 0.91, 0.97),
    H("Центр B: Se", 0.91, 0.97),
]


def swap(checks, name, new):
    return [new if item[0] == name else item for item in checks]


def statuses(checks, extra=()):
    values = [metric(n, d, t, ci, cr, target=rng) for n, d, t, ci, cr, rng in checks]
    values += list(extra)
    return [value for value in values if value != "not_applicable"]


SE_FAIL = H("Se", 0.80, 0.86, 0.79, 0.87)
SE_CONTAINS = H("Se", 0.87, 0.93)

SCENARIOS = [
    # (id, ready, feasible, primary checks, extra statuses, alternative checks or None, expected)
    (1, False, True, swap(OK, "Se", SE_FAIL), (), None, "неопределенно"),
    (2, True, False, OK, (), None, "неопределенно"),
    (3, True, True, swap(OK, "Se", SE_FAIL), (), None, "не соответствует"),
    (4, True, True, swap(OK, "Brier", L("Brier", 0.23, 0.27)), (), None, "не соответствует"),
    (5, True, True, swap(OK, "slope", T("slope", 0.25, 0.45)), (), None, "не соответствует"),
    (6, True, True, swap(OK, "Se", SE_CONTAINS), (), None, "неопределенно"),
    (7, True, True, swap(swap(OK, "Se", SE_CONTAINS), "Brier", L("Brier", 0.23, 0.27)), (), None, "не соответствует"),
    (8, True, True, swap(OK, "Центр B: Se", H("Центр B: Se", 0.70, 0.82, 0.68, 0.84)), (), None, "не соответствует"),
    (9, True, True, swap(OK, "Центр B: Se", H("Центр B: Se", 0.80, 0.98)), (), None, "неопределенно"),
    (10, True, True, OK, (metric("coverage", "higher-is-better", 0.85, None, None, applicable=False),), None, "не соответствует"),
    (11, True, True, OK, (metric("coverage", "higher-is-better", 0.85, None, None, applicable=False, na_allowed=True),), None, "соответствует"),
    (12, True, True, OK, (), swap(OK, "Se", H("Se", 0.88, 0.94)), "неопределенно"),
    (13, True, True, swap(OK, "Se", SE_FAIL), (), swap(OK, "Se", H("Se", 0.86, 0.92, 0.85, 0.93)), "неопределенно"),
    (14, True, True, OK, (), swap(OK, "Se", H("Se", 0.905, 0.955)), "соответствует"),
]


@pytest.mark.parametrize("sid, ready, feasible, checks, extra, alt, expected", SCENARIOS)
def test_table_4_15(sid, ready, feasible, checks, extra, alt, expected):
    primary = core_decision(statuses(checks, extra))
    alternatives = {"sigma1": core_decision(statuses(alt, extra))} if alt is not None else None
    status, row, _ = apply_rule(primary, ready, feasible, alternatives)
    assert status == expected, f"scenario {sid}: row {row}"


def test_interval_containing_threshold_is_inconclusive_not_fail():
    requirement = Requirement("Sensitivity", 0.90)
    result = MetricResult("Sensitivity", 0.90, 90, 100, 0.85, 0.94, ci_r_low=0.82, ci_r_high=0.95)
    assert assess_metric(result, requirement).status == "inconclusive"


def test_proven_violation_with_small_denominator_is_fail():
    requirement = Requirement("Sensitivity", 0.90)
    result = MetricResult("Sensitivity", 0.5, 10, 20, 0.30, 0.70, required_denominator=200,
                          ci_r_low=0.25, ci_r_high=0.75)
    assert assess_metric(result, requirement).status == "fail"


def test_both_intervals_contain_the_estimate():
    for n in (10, 85, 254):
        for x in range(0, n + 1, max(1, n // 7)):
            low, high = clopper_pearson_interval(x, n, 0.95)
            assert low <= x / n <= high
            w_low, w_high = wilson_interval(x, n, 0.95)
            assert w_low - 1e-12 <= x / n <= w_high + 1e-12


def _synthetic(n_pos, tp, n_neg=200, tn=180):
    cases, gt, predictions = [], [], {}
    for index in range(n_pos + n_neg):
        positive = index < n_pos
        label = "positive" if positive else "negative"
        correct = index < tp if positive else (index - n_pos) < tn
        prediction = label if correct else ("negative" if positive else "positive")
        case_id = f"c{index}"
        cases.append(TestCase(case_id, f"p{index}", label, "A" if index % 2 else "B"))
        gt.append(GTRecord(case_id, label))
        predictions[case_id] = prediction
    return cases, gt, EvaluationRun("m", "1", predictions)


def test_pipeline_threshold_inside_interval_gives_inconclusive():
    cases, gt, run = _synthetic(254, 229)  # Se = 0.902, Wilson CI contains 0.90
    passport = RequirementPassport("диагностика", (Requirement("Sensitivity", 0.90),))
    decision = evaluate(cases, gt, run, passport)
    assert decision.status == "неопределенно"
    assert decision.quality_report.metrics[0].ci_r_method == "clopper_pearson"
    assert decision.k_r == 1


def test_pipeline_proven_violation_and_infeasible_design():
    cases, gt, run = _synthetic(254, 203)  # Se = 0.80
    passport = RequirementPassport("диагностика", (Requirement("Sensitivity", 0.90),))
    assert evaluate(cases, gt, run, passport).status == "не соответствует"
    infeasible = evaluate(cases, gt, run, passport, design_feasible=False)
    assert infeasible.status == "неопределенно" and infeasible.rule_row == 1


def test_pipeline_missing_mandatory_output_is_fail():
    cases, gt, run = _synthetic(254, 245)
    passport = RequirementPassport(
        "прогноз", (Requirement("Sensitivity", 0.90), Requirement("AUROC", 0.80))
    )
    decision = evaluate(cases, gt, run, passport)
    assert decision.status == "не соответствует"
    allowed = RequirementPassport(
        "прогноз",
        (Requirement("Sensitivity", 0.90), Requirement("AUROC", 0.80, applicability="not_applicable")),
    )
    assert evaluate(cases, gt, run, allowed).status == "соответствует"


def test_k_r_counts_target_range_twice():
    passport = RequirementPassport(
        "прогноз",
        (
            Requirement("Sensitivity", 0.90),
            Requirement("slope", direction="target-range", target_range=(0.8, 1.2)),
        ),
    )
    assert passport.violation_conditions == 3


def test_sensitivity_makes_unstable_decision_inconclusive():
    cases, gt, run = _synthetic(254, 245)  # Se = 0.965, conforms
    passport = RequirementPassport("диагностика", (Requirement("Sensitivity", 0.90),))
    primary = evaluate(cases, gt, run, passport)
    assert primary.status == "соответствует"
    # admissible alternative: 6 uncertain positives counted as errors -> Se = 229/254
    alt_cases, alt_gt, alt_run = _synthetic(254, 229)
    alternative = evaluate(alt_cases, alt_gt, alt_run, passport)
    combined = decide_with_sensitivity(primary, {"uncertain_as_errors": alternative})
    assert combined.status == "неопределенно"
    assert combined.rule_row == 2 and combined.sensitivity_status == "неустойчиво"
    stable = decide_with_sensitivity(primary, {"same": primary})
    assert stable.status == "соответствует" and stable.sensitivity_status == "устойчиво"
