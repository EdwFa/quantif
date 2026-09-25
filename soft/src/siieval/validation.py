"""Input and independence checks for the frozen test set."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import EvaluationRun, GTRecord, RequirementPassport, TestCase


@dataclass(frozen=True)
class ValidationResult:
    ready: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def validate_inputs(
    cases: list[TestCase],
    ground_truth: list[GTRecord],
    evaluation: EvaluationRun,
    passport: RequirementPassport,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    case_ids = [case.case_id for case in cases]
    if not cases:
        errors.append("Тестовая выборка пуста.")
    if len(case_ids) != len(set(case_ids)):
        errors.append("Обнаружены дубликаты case_id.")
    patient_ids = [case.patient_id for case in cases]
    if len(patient_ids) != len(set(patient_ids)):
        warnings.append(
            "Несколько случаев принадлежат одному пациенту: интервалы строятся "
            "ресэмплингом по пациентам, объем пересчитывается на дизайн-эффект."
        )
    if passport.reference_standard is None:
        warnings.append(
            "Тип эталона не указан в паспорте: обобщение показателей на целевую "
            "популяцию не обосновано."
        )
    if passport.unverified_excluded < 0:
        errors.append("Число неверифицированных исключенных кандидатов не может быть отрицательным.")
    elif passport.unverified_excluded:
        share = passport.unverified_excluded / (passport.unverified_excluded + len(cases) or 1)
        warnings.append(
            f"Исключено без верификации эталоном: {passport.unverified_excluded} кандидатов "
            f"({share:.1%}); возможно смещение верификации."
        )
    sources = {item.source for item in ground_truth if item.source}
    if len(sources) > 1:
        warnings.append(
            f"Эталон получен из разных источников ({', '.join(sorted(sources))}); "
            "проверьте дифференциальную верификацию."
        )
    if evaluation.calibration_scores and any(case.center is None for case in cases):
        warnings.append(
            "Для части случаев не указан центр: conformal coverage нельзя проверить по центрам."
        )
    if not passport.requirements:
        errors.append("Паспорт требований не содержит показателей.")

    gt = {item.case_id: item for item in ground_truth}
    missing_gt = [case.case_id for case in cases if case.case_id not in gt]
    if missing_gt:
        errors.append(f"Отсутствуют эталонные метки для {len(missing_gt)} случаев.")
    excluded = [item.case_id for item in ground_truth if item.status != "verified"]
    if excluded:
        errors.append(f"Эталон не подтвержден или исключен для случаев: {', '.join(excluded)}.")

    missing_predictions = [case.case_id for case in cases if case.case_id not in evaluation.predictions]
    if missing_predictions:
        errors.append(f"Отсутствуют прогнозы модели для {len(missing_predictions)} случаев.")
    optional_outputs = {
        "uncertainty": evaluation.uncertainty,
        "aleatoric_uncertainty": evaluation.aleatoric_uncertainty,
        "epistemic_uncertainty": evaluation.epistemic_uncertainty,
        "uncertainty_score": evaluation.uncertainty_score,
        "ood_score": evaluation.ood_score,
        "abstentions": evaluation.abstentions,
    }
    expected_ids = set(case_ids)
    for output_name, values in optional_outputs.items():
        if values and set(values) != expected_ids:
            errors.append(
                f"{output_name}: набор case_id не совпадает с тестовой выборкой."
            )
        if output_name != "abstentions" and any(
            not isinstance(value, (int, float)) or not 0 <= value <= 1
            for value in values.values()
        ):
            errors.append(f"{output_name}: значения должны лежать в диапазоне [0, 1].")
    calibration_ids = set(evaluation.calibration_case_ids)
    if evaluation.calibration_scores and calibration_ids != set(evaluation.calibration_scores):
        errors.append("calibration_scores: case_id не совпадают с calibration_case_ids.")
    if evaluation.calibration_probabilities and set(evaluation.calibration_probabilities) != calibration_ids:
        errors.append("calibration_probabilities: case_id не совпадают с calibration_case_ids.")
    if evaluation.calibration_labels and set(evaluation.calibration_labels) != calibration_ids:
        errors.append("calibration_labels: case_id не совпадают с calibration_case_ids.")
    if calibration_ids & expected_ids:
        errors.append("Калибровочная и тестовая выборки пересекаются.")
    if bool(evaluation.reference_features) != bool(evaluation.test_features):
        errors.append("Для distribution shift нужны reference_features и test_features.")
    for feature_name, values in {
        **evaluation.reference_features,
        **evaluation.test_features,
    }.items():
        if not values:
            errors.append(f"{feature_name}: массив признака не должен быть пустым.")
        if any(not isinstance(value, (int, float)) for value in values):
            errors.append(f"{feature_name}: признаки должны быть числовыми.")
    if evaluation.model_id == "":
        errors.append("Не задан идентификатор модели.")
    return ValidationResult(not errors, tuple(errors), tuple(warnings))
