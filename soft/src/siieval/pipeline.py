"""Orchestration of the MVP evaluation pipeline."""

from __future__ import annotations

import math
from collections import Counter

from .acceptance import assess_metric, assess_scalar_metric
from .decision import apply_rule, core_decision
from .domain import (
    DecisionRecord,
    EvaluationRun,
    GTRecord,
    MetricResult,
    QualityReport,
    RequirementPassport,
    TestCase,
)
from .intervals import (
    bca_binomial_interval,
    binary_icc,
    clopper_pearson_interval,
    cluster_bca_interval,
    design_effect,
    required_binomial_n,
    simulated_bca_n,
    stratified_bca_interval,
    wilson_interval,
)
from .metrics import binary_metrics, multiclass_metrics
from .probability import bootstrap_metric_interval, probability_metric
from .shift import distribution_shift_report
from .uncertainty import (
    bootstrap_uncertainty_error_intervals,
    uncertainty_error_metrics,
    conformal_coverage_by_center,
)
from .validation import validate_inputs

MIN_PATIENT_CLUSTERS = 10

_DENOMINATOR_RULES = {
    "Sensitivity": (lambda y, p, c: y == c, lambda y, p, c: p == c),
    "Specificity": (lambda y, p, c: y != c, lambda y, p, c: p != c),
    "FNR": (lambda y, p, c: y == c, lambda y, p, c: p != c),
    "FPR": (lambda y, p, c: y != c, lambda y, p, c: p == c),
    "PPV": (lambda y, p, c: p == c, lambda y, p, c: y == c),
    "NPV": (lambda y, p, c: p != c, lambda y, p, c: y != c),
    "Accuracy": (lambda y, p, c: True, lambda y, p, c: (y == c) == (p == c)),
}


def _success_rows(
    aligned: list[tuple[str, str, str, str]], base_name: str, positive: str | None
) -> list[tuple[float, str, str]] | None:
    """0/1 outcomes within the metric denominator as (success, stratum, patient)."""
    rule = _DENOMINATOR_RULES.get(base_name)
    if rule is None or positive is None:
        return None
    in_denominator, success = rule
    return [
        (float(success(label, prediction, positive)), stratum, patient)
        for label, prediction, stratum, patient in aligned
        if in_denominator(label, prediction, positive)
    ]


def _clusters(rows: list[tuple[float, str, str]]) -> list[list[float]]:
    groups: dict[str, list[float]] = {}
    for success, _, patient in rows:
        groups.setdefault(patient, []).append(success)
    return list(groups.values())


def _planned_denominator(requirement, cache: dict[tuple, int | None]) -> int | None:
    """Plan the denominator with the same interval procedure used for inference."""
    if (
        requirement.expected_value is None
        or requirement.max_half_width is None
        or not 0 < requirement.expected_value < 1
    ):
        return None
    threshold = None if requirement.direction == "target-range" else requirement.threshold
    key = (
        requirement.interval_method,
        requirement.expected_value,
        requirement.max_half_width,
        requirement.confidence,
        threshold,
        requirement.direction,
    )
    if key in cache:
        return cache[key]
    planned = None
    for candidate_threshold in (threshold, None):
        try:
            if requirement.interval_method == "wilson":
                planned = required_binomial_n(
                    requirement.expected_value,
                    requirement.max_half_width,
                    requirement.confidence,
                    candidate_threshold,
                    requirement.direction,
                )
            else:
                planned = simulated_bca_n(
                    requirement.expected_value,
                    candidate_threshold,
                    requirement.direction,
                    requirement.confidence,
                    requirement.max_half_width,
                    simulations=100,
                    replicates=300,
                )
            break
        except ValueError:
            continue
    cache[key] = planned
    return planned


def evaluate(
    cases: list[TestCase],
    ground_truth: list[GTRecord],
    evaluation: EvaluationRun,
    passport: RequirementPassport,
    design_feasible: bool = True,
) -> DecisionRecord:
    """Evaluate one analysis scenario and apply rule 3.7.9 (rows 1 and 3).

    Row 2 (sensitivity to admissible scenarios) is applied by
    :func:`siieval.decision.decide_with_sensitivity` over several ``evaluate`` results.
    """
    validation = validate_inputs(cases, ground_truth, evaluation, passport)
    k_r = passport.violation_conditions
    gt_by_case = {item.case_id: item for item in ground_truth}
    aligned = [
        (
            gt_by_case[item.case_id].label,
            evaluation.predictions[item.case_id],
            item.stratum or "all",
            item.patient_id or item.case_id,
        )
        for item in cases
        if item.case_id in gt_by_case
        and gt_by_case[item.case_id].label is not None
        and item.case_id in evaluation.predictions
    ]
    labels = [item[0] for item in aligned]
    predictions = [item[1] for item in aligned]
    metric_map = binary_metrics(labels, predictions) if len(set(labels)) <= 2 else {}
    if not metric_map:
        metric_map = {
            f"{name}:{class_name}": values
            for class_name, group in multiclass_metrics(labels, predictions).items()
            for name, values in group.items()
        }
    patient_counts = Counter(item[3] for item in aligned)
    clustered = any(count > 1 for count in patient_counts.values())
    default_positive = sorted(set(labels) | set(predictions))[-1] if aligned else None

    results: list[MetricResult] = []
    requirements = {item.name: item for item in passport.requirements}
    additional_requirement_names = {
        name
        for name in requirements
        if name in {"PSI", "Wasserstein", "AUROC", "error_AUROC", "error_AUPRC", "conformal_coverage"}
        or name.startswith("AUROC:")
        or name.startswith("PSI:")
        or name.startswith("Wasserstein:")
    }
    planning_cache: dict[tuple, int | None] = {}
    for name, requirement in requirements.items():
        if name in additional_requirement_names:
            continue
        value, numerator, denominator = metric_map.get(name, (None, None, None))
        base_name, _, class_name = name.partition(":")
        rows = _success_rows(aligned, base_name, class_name or default_positive)
        low = high = None
        r_low = r_high = None
        r_method = None
        confidence_r = 1 - (1 - requirement.confidence) / k_r
        notes: list[str] = []
        method = requirement.interval_method
        required_denominator = _planned_denominator(requirement, planning_cache)
        if clustered and rows is not None and required_denominator is not None:
            clusters = _clusters(rows)
            icc = binary_icc(clusters)
            deff = design_effect(len(rows) / len(clusters), icc) if clusters else 1.0
            required_denominator = math.ceil(required_denominator * deff)
            notes.append(
                f"Повторные наблюдения: пациентов {len(clusters)}, ICC={icc:.3f}, "
                f"DEFF={deff:.3f}; требуемый объем пересчитан на дизайн-эффект."
            )
        if numerator is not None and denominator:
            if clustered and rows is not None:
                method = "cluster_bca"
                try:
                    low, high = cluster_bca_interval(
                        _clusters(rows),
                        requirement.confidence,
                        requirement.bootstrap_replicates,
                        min_clusters=MIN_PATIENT_CLUSTERS,
                    )
                    r_low, r_high = cluster_bca_interval(
                        _clusters(rows),
                        confidence_r,
                        requirement.bootstrap_replicates,
                        min_clusters=MIN_PATIENT_CLUSTERS,
                    )
                    r_method = "cluster_bca"
                except ValueError as exc:
                    notes.append(f"Ресэмплинг по пациентам невозможен: {exc}")
            elif method == "bca":
                low, high = bca_binomial_interval(
                    numerator,
                    denominator,
                    requirement.confidence,
                    requirement.bootstrap_replicates,
                )
            elif method == "stratified_bca":
                if rows is None:
                    low, high = bca_binomial_interval(
                        numerator,
                        denominator,
                        requirement.confidence,
                        requirement.bootstrap_replicates,
                    )
                elif rows:
                    try:
                        low, high = stratified_bca_interval(
                            [success for success, _, _ in rows],
                            lambda sample: sum(sample) / len(sample),
                            [stratum for _, stratum, _ in rows],
                            requirement.confidence,
                            requirement.bootstrap_replicates,
                        )
                    except ValueError as exc:
                        notes.append(str(exc))
            else:
                low, high = wilson_interval(numerator, denominator, requirement.confidence)
            if r_method is None and low is not None and high is not None:
                # Reject_i for a proportion: exact interval of level 1 - alpha / k_R (Section 3.1.2.2)
                r_low, r_high = clopper_pearson_interval(numerator, denominator, confidence_r)
                r_method = "clopper_pearson"
        result = MetricResult(
            name,
            value,
            numerator,
            denominator,
            low,
            high,
            required_denominator,
            method,
            "not-evaluated",
            " ".join(notes) or None,
            requirement.applicability,
            requirement.estimand or name,
            requirement.stratum,
            ci_r_low=r_low,
            ci_r_high=r_high,
            ci_r_method=r_method,
        )
        if not validation.ready:
            results.append(
                MetricResult(**{**result.__dict__, "status": "inconclusive", "message": "Данные не готовы."})
            )
            continue
        assessed = assess_metric(result, requirement)
        if notes and assessed.message != result.message:
            assessed = MetricResult(
                **{**assessed.__dict__, "message": " ".join([*notes, assessed.message or ""]).strip()}
            )
        results.append(assessed)

    additional_values: dict[str, tuple[float | None, float | None, float | None, str]] = {}
    if evaluation.reference_features and evaluation.test_features:
        shift_rows = distribution_shift_report(
            evaluation.reference_features, evaluation.test_features
        )
        for row in shift_rows:
            additional_values[f"PSI:{row['Признак']}"] = (
                float(row["PSI"]), None, None, "PSI"
            )
            additional_values[f"Wasserstein:{row['Признак']}"] = (
                float(row["Wasserstein"]), None, None, "Wasserstein"
            )
        if shift_rows:
            additional_values["PSI"] = (
                max(float(row["PSI"]) for row in shift_rows), None, None, "PSI"
            )
            additional_values["Wasserstein"] = (
                max(float(row["Wasserstein"]) for row in shift_rows),
                None,
                None,
                "Wasserstein",
            )
    uncertainty_values = evaluation.uncertainty_score or evaluation.uncertainty
    if uncertainty_values:
        scores = [
            uncertainty_values[case.case_id]
            for case in cases
            if case.case_id in uncertainty_values
            and case.case_id in gt_by_case
            and gt_by_case[case.case_id].label is not None
            and case.case_id in evaluation.predictions
        ]
        error_labels = [
            gt_by_case[case.case_id].label
            for case in cases
            if case.case_id in uncertainty_values
            and case.case_id in gt_by_case
            and gt_by_case[case.case_id].label is not None
            and case.case_id in evaluation.predictions
        ]
        error_predictions = [
            evaluation.predictions[case.case_id]
            for case in cases
            if case.case_id in uncertainty_values
            and case.case_id in gt_by_case
            and gt_by_case[case.case_id].label is not None
            and case.case_id in evaluation.predictions
        ]
        if scores:
            error_result = uncertainty_error_metrics(
                error_labels, error_predictions, scores
            )
            intervals = bootstrap_uncertainty_error_intervals(
                error_labels, error_predictions, scores, replicates=500
            )
            additional_values["error_AUROC"] = (
                error_result["error_auroc"],
                *(intervals["error_auroc"] or (None, None)),
                "bootstrap",
            )
            additional_values["error_AUPRC"] = (
                error_result["error_auprc"],
                *(intervals["error_auprc"] or (None, None)),
                "bootstrap",
            )
    if evaluation.probabilities:
        probability_rows = []
        for case in cases:
            record = gt_by_case.get(case.case_id)
            probability = evaluation.probabilities.get(case.case_id)
            label = None if record is None else record.label
            if label is None or not isinstance(probability, (int, float)):
                continue
            if label not in {"positive", "negative"}:
                continue
            probability_rows.append((int(label == "positive"), float(probability)))
        if probability_rows and len({item[0] for item in probability_rows}) == 2:
            outcome_labels = [item[0] for item in probability_rows]
            outcome_scores = [item[1] for item in probability_rows]
            try:
                auroc_value = probability_metric("AUROC", outcome_labels, outcome_scores)
                auroc_low, auroc_high = bootstrap_metric_interval(
                    "AUROC", outcome_labels, outcome_scores, replicates=500
                )
            except ValueError:
                auroc_value, auroc_low, auroc_high = None, None, None
            additional_values["AUROC"] = (auroc_value, auroc_low, auroc_high, "bootstrap")
    conformal_result: MetricResult | None = None
    if evaluation.calibration_scores and uncertainty_values and "conformal_coverage" in requirements:
        conformal_result = _conformal_by_center(
            cases, uncertainty_values, evaluation, requirements["conformal_coverage"], passport
        )
    for name, requirement in requirements.items():
        if name not in additional_requirement_names:
            continue
        if name == "conformal_coverage" and conformal_result is not None:
            results.append(
                conformal_result
                if validation.ready
                else MetricResult(**{**conformal_result.__dict__, "status": "inconclusive"})
            )
            continue
        if name not in additional_values:
            if requirement.applicability == "not_applicable":
                results.append(
                    MetricResult(
                        name=name,
                        value=None,
                        numerator=None,
                        denominator=None,
                        status="not_applicable",
                        applicability="not_applicable",
                        message="Компонент не применим к текущим выходам СИИ.",
                    )
                )
            elif requirement.required and _output_missing(name, evaluation):
                # Rule 3.7.9: a mandatory output that the system does not provide is a fail,
                # unless R(t) explicitly allows not_applicable.
                results.append(
                    MetricResult(
                        name=name,
                        value=None,
                        numerator=None,
                        denominator=None,
                        status="fail",
                        message="Обязательный выход СИИ отсутствует, а not_applicable не разрешен паспортом.",
                    )
                )
            else:
                results.append(
                    MetricResult(
                        name=name,
                        value=None,
                        numerator=None,
                        denominator=None,
                        status="inconclusive",
                        message="Недостаточно входов для расчета дополнительного критерия.",
                    )
                )
            continue
        value, low, high, method = additional_values[name]
        result = MetricResult(
            name=name,
            value=value,
            numerator=None,
            denominator=None,
            ci_low=low,
            ci_high=high,
            interval_method=method,
            estimand=requirement.estimand or name,
        )
        results.append(
            (
                assess_metric(result, requirement)
                if low is not None and high is not None
                else assess_scalar_metric(result, requirement)
            )
            if validation.ready
            else MetricResult(**{**result.__dict__, "status": "inconclusive"})
        )

    report = QualityReport(
        passport.protocol_id,
        evaluation.model_id,
        evaluation.model_version,
        validation.ready,
        validation.errors + validation.warnings,
        tuple(results),
    )
    results_by_name = {item.name: item for item in results}
    required_results = [
        results_by_name[requirement.name]
        for requirement in passport.requirements
        if requirement.required
        and requirement.name in results_by_name
        and results_by_name[requirement.name].status != "not_applicable"
    ]
    core = core_decision(item.status for item in required_results)
    status, row, _ = apply_rule(core, validation.ready, design_feasible)
    if row == 1:
        reasons = tuple(validation.errors) if not validation.ready else ()
        if not design_feasible:
            reasons = reasons + ("План испытания невыполним (TrialDesignPassport: infeasible).",)
    elif status == "не соответствует":
        reasons = tuple(f"Доказано нарушение критерия: {item.name}" for item in required_results if item.status == "fail")
    elif status == "неопределенно":
        reasons = tuple(f"Недостаточно данных: {item.name}" for item in required_results if item.status == "inconclusive")
    else:
        reasons = ("Выполнение всех обязательных критериев доказано.",)
    return DecisionRecord(
        status,
        passport.protocol_id,
        evaluation.model_id,
        evaluation.model_version,
        reasons,
        report,
        decision_limitations(cases, ground_truth, evaluation, passport, results, clustered),
        rule_row=row,
        design_feasible=design_feasible,
        scenario_statuses={"sigma0": core},
        k_r=k_r,
    )


def _output_missing(name: str, evaluation: EvaluationRun) -> bool:
    """True when the system does not provide the output a mandatory component needs."""
    if name in {"error_AUROC", "error_AUPRC"}:
        return not (evaluation.uncertainty_score or evaluation.uncertainty)
    if name == "conformal_coverage":
        return not (evaluation.uncertainty_score or evaluation.uncertainty) or not evaluation.calibration_scores
    if name == "AUROC" or name.startswith("AUROC:"):
        return not evaluation.probabilities
    if name.split(":")[0] in {"PSI", "Wasserstein"}:
        return not (evaluation.reference_features and evaluation.test_features)
    return False


def _conformal_by_center(cases, uncertainty_values, evaluation, requirement, passport) -> MetricResult:
    """Accept conformal coverage by the minimal per-center lower bound."""
    by_center: dict[str, list[float]] = {}
    for case in cases:
        if case.case_id in uncertainty_values:
            by_center.setdefault(case.center or "", []).append(uncertainty_values[case.case_id])
    alpha = 1 - (requirement.threshold or 0.9)
    base = dict(
        name="conformal_coverage",
        numerator=None,
        denominator=None,
        interval_method="conformal_by_center",
        estimand=requirement.estimand or "min_center_coverage",
    )
    if "" in by_center or not by_center:
        return MetricResult(
            **base,
            value=None,
            status="inconclusive",
            message=(
                "Центры не указаны: обменность калибровочных и тестовых данных "
                "между источниками не проверена."
            ),
        )
    tolerance = requirement.tolerance or 0.0
    bound = 1 - alpha - tolerance
    try:
        planned = required_binomial_n(
            1 - alpha, None, requirement.confidence, bound, "higher-is-better"
        )
    except ValueError:
        planned = None
    min_cases = max(passport.min_center_cases, planned or 0)
    rows = conformal_coverage_by_center(
        list(evaluation.calibration_scores.values()),
        by_center,
        alpha,
        requirement.confidence,
        min_cases,
    )
    details = "; ".join(
        f"{row['center']}: {row['covered']}/{row['n']} [{row['ci_low']:.3f}; {row['ci_high']:.3f}]"
        for row in rows
    )
    worst = min(rows, key=lambda row: row["ci_low"])
    result = MetricResult(
        **base,
        value=min(row["coverage"] for row in rows),
        ci_low=worst["ci_low"],
        ci_high=worst["ci_high"],
        required_denominator=min_cases,
        center=worst["center"],
    )
    rule = (
        f"Номинальное покрытие {1 - alpha:.3f}, допустимая погрешность {tolerance:.3f}, "
        f"граница приемки {bound:.3f}. По центрам: {details}."
    )
    undercovered = [row["center"] for row in rows if row["ci_high"] < bound]
    small = [row["center"] for row in rows if row["status"] == "insufficient_data"]
    if undercovered:
        status = "fail"
        message = f"Доказано недопокрытие в центрах {', '.join(undercovered)}. {rule}"
    elif small:
        status = "inconclusive"
        message = f"Недостаточно случаев в центрах {', '.join(small)} (< {min_cases}). {rule}"
    elif all(row["ci_low"] >= bound for row in rows):
        status = "pass"
        message = f"Нижние границы всех центров не ниже границы приемки. {rule}"
    else:
        status = "inconclusive"
        message = f"Интервал покрытия включает границу приемки. {rule}"
    if tolerance == 0.0:
        message += (
            " Допустимая погрешность не задана: корректно откалиброванный метод "
            "почти не может пройти такой критерий."
        )
    return MetricResult(**{**result.__dict__, "status": status, "message": message})


REFERENCE_STANDARD_NAMES = {
    "objective": "объективный эталон",
    "consensus": "консенсус экспертов",
    "temporal": "временной эталон (катамнез)",
    "procedural": "процедурный эталон",
    "mixed": "смешанный эталон",
}


def decision_limitations(
    cases: list[TestCase],
    ground_truth: list[GTRecord],
    evaluation: EvaluationRun,
    passport: RequirementPassport,
    results: list[MetricResult],
    clustered: bool,
) -> tuple[str, ...]:
    """Limitations attached to every conformity decision."""
    verified = sum(item.status == "verified" for item in ground_truth)
    unverified = passport.unverified_excluded + sum(
        item.status != "verified" for item in ground_truth
    )
    candidates = verified + unverified
    reference = REFERENCE_STANDARD_NAMES.get(
        passport.reference_standard or "", "тип эталона не указан"
    )
    sources = {item.source for item in ground_truth if item.source}
    limitations = [
        "Clinical utility не доказана: соответствие критериям испытания не подтверждает "
        "клиническую пользу, безопасность внедрения и улучшение исходов; влияние на решения "
        "врача и риск automation bias не оценивались.",
        "Устойчивость к будущему дрейфу не доказана: решение относится к зафиксированной "
        "тестовой выборке и периоду ее сбора; изменение популяции, оборудования или "
        "протоколов требует повторной оценки.",
        f"Эталон: {reference}. Показатели оценены относительно этого эталона на "
        f"верифицированной подвыборке ({verified} из {candidates} кандидатов; "
        f"неверифицированных {unverified}). Коррекция verification bias и модели латентных "
        "классов не применялись, поэтому обобщение на целевую популяцию ограничено.",
    ]
    if len(sources) > 1:
        limitations.append(
            f"Эталон получен из разных источников ({', '.join(sorted(sources))}); "
            "возможна дифференциальная верификация."
        )
    if clustered:
        limitations.append(
            "Обнаружены повторные наблюдения пациентов: интервалы построены ресэмплингом "
            "по пациентам, требуемый объем пересчитан на дизайн-эффект."
        )
    conformal = next((item for item in results if item.name == "conformal_coverage"), None)
    if conformal is not None and conformal.interval_method == "conformal_by_center":
        limitations.append(
            "Conformal coverage гарантировано только при обменности калибровочных и тестовых "
            "данных; критерий принят по минимальному покрытию среди центров."
        )
    return tuple(limitations)
