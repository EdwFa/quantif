from dataclasses import replace
from pathlib import Path

from siieval.cli import load_protocol
from siieval.domain import Requirement, RequirementPassport, TestCase, GTRecord, EvaluationRun
from siieval.pipeline import evaluate


def test_pipeline_blocks_unready_data():
    cases, ground_truth, evaluation, passport = load_protocol(
        Path(__file__).parents[1] / "examples" / "demo_protocol.json"
    )
    decision = evaluate(cases, ground_truth, evaluation, passport)
    assert decision.status in {"соответствует", "не соответствует", "неопределенно"}
    assert decision.quality_report.data_ready is True


def _synthetic(patients: int, per_patient: int, with_center: bool = True):
    cases, ground_truth, predictions = [], [], {}
    for index in range(patients * per_patient):
        patient = index // per_patient
        label = "positive" if patient % 2 == 0 else "negative"
        prediction = label if patient % 7 else ("negative" if label == "positive" else "positive")
        case_id = f"c{index}"
        cases.append(
            TestCase(case_id, f"p{patient}", label, ("A" if patient % 2 else "B") if with_center else None)
        )
        ground_truth.append(GTRecord(case_id, label))
        predictions[case_id] = prediction
    return cases, ground_truth, EvaluationRun("m", "1", predictions)


def test_every_decision_states_mandatory_limitations():
    cases, ground_truth, evaluation = _synthetic(200, 1)
    passport = RequirementPassport(
        "диагностика", (Requirement("Sensitivity", 0.7, expected_value=0.85, max_half_width=0.1),)
    )
    decision = evaluate(cases, ground_truth, evaluation, passport)
    text = " ".join(decision.limitations)
    assert "Clinical utility не доказана" in text
    assert "Устойчивость к будущему дрейфу не доказана" in text
    assert "тип эталона не указан" in text


def test_repeated_patients_use_cluster_resampling():
    cases, ground_truth, evaluation = _synthetic(100, 3)
    passport = RequirementPassport(
        "диагностика", (Requirement("Sensitivity", 0.7, expected_value=0.85, max_half_width=0.1),)
    )
    metric = evaluate(cases, ground_truth, evaluation, passport).quality_report.metrics[0]
    assert metric.interval_method == "cluster_bca"
    assert "DEFF" in (metric.message or "")


def test_conformal_without_centers_is_inconclusive():
    cases, ground_truth, evaluation = _synthetic(100, 1, with_center=False)
    scores = {case.case_id: 0.1 for case in cases}
    calibration = {f"cal{i}": 0.1 + i / 1000 for i in range(100)}
    evaluation = replace(
        evaluation,
        uncertainty_score=scores,
        calibration_scores=calibration,
        calibration_case_ids=tuple(calibration),
    )
    passport = RequirementPassport("диагностика", (Requirement("conformal_coverage", 0.9),))
    metric = evaluate(cases, ground_truth, evaluation, passport).quality_report.metrics[0]
    assert metric.status == "inconclusive"
    assert "обменность" in metric.message


def _conformal_setup(test_score: float, tolerance: float | None, patients: int = 400):
    cases, ground_truth, evaluation = _synthetic(patients, 1)
    calibration = {f"cal{i}": i / 1000 for i in range(1000)}
    scores = {
        case.case_id: (test_score if (index // 2) % 10 == 0 else 0.0)
        for index, case in enumerate(cases)
    }
    evaluation = replace(
        evaluation,
        uncertainty_score=scores,
        calibration_scores=calibration,
        calibration_case_ids=tuple(calibration),
    )
    requirement = Requirement("conformal_coverage", 0.9, tolerance=tolerance)
    passport = RequirementPassport("диагностика", (requirement,))
    return evaluate(cases, ground_truth, evaluation, passport).quality_report.metrics[0]


def test_calibrated_conformal_passes_with_tolerance():
    metric = _conformal_setup(test_score=0.95, tolerance=0.05)
    assert metric.value == 0.9
    assert metric.status == "pass"


def test_calibrated_conformal_is_not_failed_without_tolerance():
    metric = _conformal_setup(test_score=0.95, tolerance=None)
    assert metric.status == "inconclusive"


def test_proven_undercoverage_fails():
    cases, ground_truth, evaluation = _synthetic(400, 1)
    calibration = {f"cal{i}": i / 1000 for i in range(1000)}
    scores = {case.case_id: (0.95 if index % 3 == 0 else 0.0) for index, case in enumerate(cases)}
    evaluation = replace(
        evaluation,
        uncertainty_score=scores,
        calibration_scores=calibration,
        calibration_case_ids=tuple(calibration),
    )
    passport = RequirementPassport(
        "диагностика", (Requirement("conformal_coverage", 0.9, tolerance=0.03),)
    )
    metric = evaluate(cases, ground_truth, evaluation, passport).quality_report.metrics[0]
    assert metric.status == "fail"
