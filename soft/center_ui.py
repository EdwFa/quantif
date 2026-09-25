"""Inter-center stability page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.center import aggregate_center_metrics, metrics_by_center
from siieval.intervals import bca_binomial_interval, required_binomial_n, wilson_interval

st.set_page_config(page_title="Межцентровая устойчивость", layout="wide")
st.title("Межцентровая устойчивость")
st.caption("Глобально приемлемая метрика не должна скрывать деградацию в отдельном центре.")

cases = st.session_state.get("cases", [])
ground_truth = st.session_state.get("ground_truth", [])
evaluation = st.session_state.get("evaluation")
passport = st.session_state.get("passport")

if not cases or evaluation is None:
    st.warning("Сначала загрузите данные на странице «Данные и паспорт испытаний».")
else:
    gt = {item.case_id: item.label for item in ground_truth}
    usable = [case for case in cases if case.case_id in gt and case.case_id in evaluation.predictions]
    labels = [gt[case.case_id] for case in usable]
    predictions = [evaluation.predictions[case.case_id] for case in usable]
    centers = [case.center for case in usable]
    classes = sorted(set(labels))
    metrics = ["Sensitivity", "Specificity", "PPV", "NPV"]
    rows = []
    requirements = {item.name: item for item in passport.requirements} if passport else {}
    for class_name in classes:
        by_center = metrics_by_center(centers, labels, predictions, positive=class_name)
        for center_name, values in by_center.items():
            for metric in metrics:
                value = values[metric][0]
                numerator, denominator = values[metric][1], values[metric][2]
                requirement = requirements.get(f"{metric}:{class_name}") or requirements.get(metric)
                status = "справочно"
                low = high = None
                required_n = None
                if requirement and value is not None and denominator:
                    if requirement.expected_value is not None and requirement.max_half_width:
                        if 0 < requirement.expected_value < 1:
                            try:
                                required_n = required_binomial_n(
                                    requirement.expected_value,
                                    requirement.max_half_width,
                                    requirement.confidence,
                                    None
                                    if requirement.direction == "target-range"
                                    else requirement.threshold,
                                    requirement.direction,
                                )
                            except ValueError:
                                required_n = None
                    if required_n and denominator < required_n:
                        status = "inconclusive"
                    else:
                        low, high = (
                            bca_binomial_interval(numerator, denominator, requirement.confidence)
                            if requirement.interval_method == "bca" and denominator > 1
                            else wilson_interval(numerator, denominator, requirement.confidence)
                        )
                        threshold = requirement.threshold
                        if threshold is None:
                            status = "inconclusive"
                        elif requirement.direction == "lower-is-better":
                            status = "pass" if high <= threshold else "fail"
                        else:
                            status = "pass" if low >= threshold else "fail"
                rows.append({
                    "Центр": center_name,
                    "Класс": class_name,
                    "Показатель": metric,
                    "Значение": "—" if value is None else f"{value:.6f}",
                    "CI": "—" if low is None else f"[{low:.6f}; {high:.6f}]",
                    "n": denominator,
                    "Требуемый n": required_n or "—",
                    "Статус": status,
                })
    st.dataframe(rows, use_container_width=True)
    st.subheader("Описательная глобальная агрегация")
    st.json(
        aggregate_center_metrics(centers, labels, predictions, positive=classes[0])
    )
    failed = sum(row["Статус"] == "fail" for row in rows)
    inconclusive = sum(row["Статус"] == "inconclusive" for row in rows)
    if failed:
        center_status = "не соответствует"
        st.error(f"Обнаружено локальных несоответствий: {failed}.")
    elif inconclusive:
        center_status = "неопределенно"
        st.warning(f"Нельзя формально закрыть проверку для {inconclusive} локальных показателей.")
    else:
        center_status = "соответствует"
        st.success("Локальных нарушений заданных точечных порогов не обнаружено.")
    st.session_state.center_result = {"status": center_status, "rows": rows}
    st.caption("Решение основано на интервальных оценках по центрам; отсутствие данных о центре не трактуется как соответствие.")
