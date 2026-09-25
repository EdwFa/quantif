"""Calibration and probabilistic forecast evaluation page."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.probability import bootstrap_metric_interval, probability_metric, reliability_points
from siieval.uncertainty import (
    conformal_coverage,
    conformal_coverage_by_center,
    conformal_threshold,
)
from siieval.shift import distribution_shift_report, uncertainty_decomposition_report

metric_russian_names = {
    "AUROC": "AUROC — дискриминация риска",
    "Brier": "Brier Score — средняя квадратичная ошибка",
    "Log Loss": "Log Loss — логарифмическая потеря",
    "Calibration-in-the-large": "Калибровка в целом — систематическое смещение",
    "Calibration slope": "Наклон калибровки — соответствие масштаба риска",
}

st.set_page_config(page_title="Калибровка и неопределенность", layout="wide")
st.title("Калибровка и неопределенность")
st.caption("Оценка вероятностного выхода выполняется отдельно от точности классификации.")
st.markdown(
    """
**Как читать показатели:** Brier Score и Log Loss — ошибки, их меньшие значения
лучше. «Калибровка в целом» должна быть близка к 0, а наклон калибровки —
к 1. Доверительный интервал показывает неопределенность оценки.
"""
)

cases = st.session_state.get("cases", [])
ground_truth = st.session_state.get("ground_truth", [])
evaluation = st.session_state.get("evaluation")
passport = st.session_state.get("passport")

if not cases or evaluation is None:
    st.warning("Сначала загрузите данные на странице «Данные и паспорт испытаний».")
elif not evaluation.probabilities:
    st.warning("В EvaluationRun отсутствуют вероятностные прогнозы.")
else:
    gt_by_case = {item.case_id: item.label for item in ground_truth}
    sample = next(iter(evaluation.probabilities.values()))
    is_multiclass = isinstance(sample, dict)
    if is_multiclass:
        classes = sorted({item for value in evaluation.probabilities.values() for item in value})
        selected_classes = st.multiselect("Классы для оценки", classes, default=classes)
    else:
        selected_classes = ["positive"]

    confidence = st.number_input("Доверительный уровень", 0.5, 0.999, 0.95, 0.01)
    replicates = st.number_input("Число bootstrap-репликаций", 500, 20000, 2000, 500)

    if st.button("Рассчитать вероятностные показатели", type="primary"):
        results = []
        reliability_by_class = {}
        metric_names = ["AUROC", "Brier", "Log Loss", "Calibration-in-the-large", "Calibration slope"]
        for class_name in selected_classes:
            labels = []
            probabilities = []
            for case in cases:
                if case.case_id not in gt_by_case or case.case_id not in evaluation.probabilities:
                    continue
                probability_record = evaluation.probabilities[case.case_id]
                if is_multiclass:
                    if not isinstance(probability_record, dict) or class_name not in probability_record:
                        continue
                    probability = float(probability_record[class_name])
                    label = int(gt_by_case[case.case_id] == class_name)
                else:
                    if gt_by_case[case.case_id] not in {"positive", "negative"}:
                        continue
                    probability = float(probability_record)
                    label = int(gt_by_case[case.case_id] == "positive")
                labels.append(label)
                probabilities.append(probability)
            if len(set(labels)) < 2:
                continue
            reliability_by_class[class_name] = reliability_points(labels, probabilities)
            for base_name in metric_names:
                name = f"{base_name}:{class_name}" if is_multiclass else base_name
                value = probability_metric(base_name, labels, probabilities)
                low, high = bootstrap_metric_interval(
                    base_name, labels, probabilities, confidence, int(replicates)
                )
                requirement = next(
                    (item for item in passport.requirements if item.name == name),
                    None,
                ) if passport else None
                status = "справочно"
                if requirement:
                    if (
                        requirement.max_half_width is not None
                        and (high - low) / 2 > requirement.max_half_width
                    ):
                        status = "inconclusive"
                    elif requirement.direction == "lower-is-better":
                        status = "pass" if high <= (requirement.threshold or 1.0) else "fail"
                    elif requirement.direction == "target-range" and requirement.target_range:
                        status = (
                            "pass"
                            if low >= requirement.target_range[0] and high <= requirement.target_range[1]
                            else "fail"
                        )
                    else:
                        status = "pass" if low >= (requirement.threshold or 0.0) else "fail"
                results.append({
                    "Показатель": metric_russian_names[base_name],
                    "Обозначение": name,
                    "Оценка": value,
                    "CI low": low,
                    "CI high": high,
                    "Статус": status,
                })
        st.session_state.probability_results = results
        st.session_state.reliability_by_class = reliability_by_class

    results = st.session_state.get("probability_results")
    if results:
        st.dataframe(results, use_container_width=True)
        reliability = st.session_state.get("reliability_by_class", {})
        for class_name, points in reliability.items():
            if points:
                st.subheader(f"Reliability diagram: {class_name}")
                st.caption(
                    "По горизонтали — интервалы предсказанной вероятности; по вертикали — "
                    "частота события. Идеальная калибровка означает совпадение двух величин."
                )
                st.dataframe(
                    [
                        {
                            "Бин вероятности": f"{item['bin']:.2f}",
                            "Средняя предсказанная вероятность": round(item["predicted"], 4),
                            "Наблюдаемая частота": round(item["observed"], 4),
                            "Число случаев": int(item["count"]),
                        }
                        for item in points
                    ],
                    use_container_width=True,
                )
                chart_data = pd.DataFrame(
                    {
                        "Предсказанная вероятность": [item["predicted"] for item in points],
                        "Наблюдаемая частота": [item["observed"] for item in points],
                        "Число случаев": [item["count"] for item in points],
                    }
                )
                diagonal_data = pd.DataFrame(
                    {
                        "Предсказанная вероятность": [0.0, 1.0],
                        "Наблюдаемая частота": [0.0, 1.0],
                    }
                )
                points_chart = alt.Chart(chart_data).mark_circle().encode(
                    x=alt.X(
                        "Предсказанная вероятность:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        title="Предсказанная вероятность",
                    ),
                    y=alt.Y(
                        "Наблюдаемая частота:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        title="Наблюдаемая частота",
                    ),
                    size=alt.Size(
                        "Число случаев:Q",
                        scale=alt.Scale(range=[60, 700]),
                        title="Число случаев",
                    ),
                    tooltip=[
                        "Предсказанная вероятность",
                        "Наблюдаемая частота",
                        "Число случаев",
                    ],
                )
                ideal_line = alt.Chart(diagonal_data).mark_line(
                    strokeDash=[5, 5],
                    color="gray",
                ).encode(
                    x="Предсказанная вероятность:Q",
                    y="Наблюдаемая частота:Q",
                )
                st.altair_chart((ideal_line + points_chart).properties(height=420), use_container_width=True)

    st.header("Conformal prediction")
    calibration_scores = evaluation.calibration_scores
    if not calibration_scores:
        st.info(
            "Калибровочные scores не загружены. Conformal prediction не применяется, "
            "чтобы не подбирать порог на тестовой выборке."
        )
    else:
        alpha = st.number_input("Уровень ошибки conformal prediction (alpha)", 0.01, 0.5, 0.10, 0.01)
        test_uncertainty = evaluation.uncertainty_score or evaluation.uncertainty
        test_scores = [
            test_uncertainty.get(case.case_id)
            for case in cases
            if case.case_id in test_uncertainty
        ]
        if not test_scores:
            st.warning("Нет test uncertainty scores для расчета conformal coverage.")
        elif st.button("Рассчитать conformal coverage", type="secondary"):
            threshold = conformal_threshold(list(calibration_scores.values()), alpha)
            coverage = conformal_coverage(
                list(calibration_scores.values()), test_scores, alpha
            )
            by_center: dict[str, list[float]] = {}
            for case in cases:
                if case.case_id in test_uncertainty:
                    by_center.setdefault(case.center or "не указан", []).append(
                        test_uncertainty[case.case_id]
                    )
            passport = st.session_state.get("passport")
            st.session_state.conformal_result = {
                "alpha": alpha,
                "threshold": threshold,
                "coverage": coverage,
                "calibration_n": len(calibration_scores),
                "test_n": len(test_scores),
                "by_center": conformal_coverage_by_center(
                    list(calibration_scores.values()),
                    by_center,
                    alpha,
                    min_cases=getattr(passport, "min_center_cases", 30),
                ),
            }
        conformal_result = st.session_state.get("conformal_result")
        passport = st.session_state.get("passport")
        if conformal_result:
            st.json({k: v for k, v in conformal_result.items() if k != "by_center"})
            center_rows = conformal_result.get("by_center", [])
            if center_rows:
                st.subheader("Покрытие по центрам")
                st.dataframe(center_rows, use_container_width=True)
                worst = min(
                    (row for row in center_rows if row["ci_low"] is not None),
                    key=lambda row: row["ci_low"],
                    default=None,
                )
                if worst is not None:
                    requirement = next(
                        (
                            item
                            for item in getattr(passport, "requirements", ())
                            if item.name == "conformal_coverage"
                        ),
                        None,
                    )
                    tolerance = (requirement.tolerance or 0.0) if requirement else 0.0
                    bound = 1 - conformal_result["alpha"] - tolerance
                    verdict = "не ниже" if worst["ci_low"] >= bound else "ниже"
                    st.write(
                        f"Минимальная нижняя граница: центр **{worst['center']}**, "
                        f"{worst['ci_low']:.3f} — {verdict} границы приемки {bound:.3f} "
                        f"(1 − α − ε, ε = {tolerance:.3f})."
                    )
            st.caption(
                "Порог рассчитан только на отдельной калибровочной выборке. Гарантия покрытия "
                "выполняется только при обменности калибровочных и тестовых данных; "
                "поэтому покрытие проверяется отдельно в каждом центре."
            )

    st.header("Distribution shift и декомпозиция неопределенности")
    if evaluation.reference_features and evaluation.test_features:
        shift_rows = distribution_shift_report(
            evaluation.reference_features, evaluation.test_features
        )
        st.dataframe(shift_rows, use_container_width=True)
        st.caption(
            "PSI и Wasserstein оценивают изменение распределения признаков без "
            "использования тестовых меток."
        )
    else:
        st.info(
            "Reference/test features не загружены. Анализ distribution shift "
            "имеет статус not_applicable."
        )

    case_ids = [
        case.case_id
        for case in cases
        if case.case_id in evaluation.predictions
    ]
    decomposition = uncertainty_decomposition_report(
        case_ids,
        evaluation.aleatoric_uncertainty,
        evaluation.epistemic_uncertainty,
        evaluation.uncertainty_score or evaluation.uncertainty,
    )
    st.json(decomposition)
