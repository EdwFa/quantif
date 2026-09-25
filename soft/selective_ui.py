"""Selective classification and reject-option page."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.selective import risk_coverage_curve, selective_metrics
from siieval.uncertainty import (
    bootstrap_uncertainty_error_intervals,
    summarize_uncertainty_components,
    uncertainty_error_metrics,
)

st.set_page_config(page_title="Отказ и неопределенность", layout="wide")
st.title("Селективная классификация и отказ")
st.caption("СИИ может отказаться от ответа, если уверенность ниже заданного порога.")

cases = st.session_state.get("cases", [])
ground_truth = st.session_state.get("ground_truth", [])
evaluation = st.session_state.get("evaluation")

if not cases or evaluation is None:
    st.warning("Сначала загрузите данные на странице «Данные и паспорт испытаний».")
elif not evaluation.probabilities:
    st.warning("В EvaluationRun отсутствуют вероятностные прогнозы.")
else:
    gt_by_case = {item.case_id: item.label for item in ground_truth}
    case_ids = [
        case.case_id
        for case in cases
        if case.case_id in gt_by_case and case.case_id in evaluation.predictions
    ]
    labels = [gt_by_case[case_id] for case_id in case_ids]
    predictions = [evaluation.predictions[case_id] for case_id in case_ids]
    probabilities = [evaluation.probabilities[case_id] for case_id in case_ids]
    uncertainty_map = (
        evaluation.uncertainty_score
        or evaluation.uncertainty
    )
    uncertainty_values = [
        uncertainty_map.get(case_id)
        for case_id in case_ids
    ]
    threshold = st.slider("Порог уверенности для отказа", 0.0, 1.0, 0.8, 0.01)

    if st.button("Рассчитать селективные показатели", type="primary"):
        result = selective_metrics(labels, predictions, probabilities, threshold)
        confidence = [
            max(item.values()) if isinstance(item, dict) else max(float(item), 1 - float(item))
            for item in probabilities
        ]
        error_scores = [
            value if value is not None else 1 - confidence[index]
            for index, value in enumerate(uncertainty_values)
        ]
        result.update(uncertainty_error_metrics(labels, predictions, error_scores))
        result["uncertainty_error_intervals"] = bootstrap_uncertainty_error_intervals(
            labels, predictions, error_scores, replicates=1000
        )
        result["component_summary"] = summarize_uncertainty_components(
            case_ids,
            uncertainty_score=evaluation.uncertainty_score,
            aleatoric_uncertainty=evaluation.aleatoric_uncertainty,
            epistemic_uncertainty=evaluation.epistemic_uncertainty,
            ood_score=evaluation.ood_score,
        )
        curve = risk_coverage_curve(labels, predictions, probabilities)
        st.session_state.selective_result = result
        st.session_state.risk_coverage_curve = curve

    result = st.session_state.get("selective_result")
    if result:
        st.header("Результат")
        col1, col2, col3 = st.columns(3)
        col1.metric("Покрытие", f"{result['coverage']:.6f}")
        col2.metric("Селективный риск", "—" if result["selective_risk"] is None else f"{result['selective_risk']:.6f}")
        col3.metric("Доля отказов", f"{result['abstention_rate']:.6f}")
        st.write(f"Принято решений: {result['accepted']}; отказов: {result['abstained']}.")
        st.write(
            "Способность uncertainty выявлять ошибки: "
            f"AUROC={result['error_auroc'] if result['error_auroc'] is not None else '—'}, "
            f"AUPRC={result['error_auprc'] if result['error_auprc'] is not None else '—'}."
        )
        intervals = result.get("uncertainty_error_intervals", {})
        st.write(
            "Bootstrap CI: "
            + "; ".join(
                f"{name}=[{bounds[0]:.4f}; {bounds[1]:.4f}]"
                if bounds is not None
                else f"{name}=—"
                for name, bounds in intervals.items()
            )
        )
        st.subheader("Компоненты неопределенности")
        st.dataframe(
            [
                {"Компонент": name, **summary}
                for name, summary in result.get("component_summary", {}).items()
            ],
            use_container_width=True,
        )

        st.subheader("Показатели по классам")
        class_rows = []
        for class_name in sorted(set(labels)):
            indexes = [index for index, label in enumerate(labels) if label == class_name]
            class_rows.append({
                "Класс": class_name,
                "Покрытие": selective_metrics(
                    [labels[index] for index in indexes],
                    [predictions[index] for index in indexes],
                    [probabilities[index] for index in indexes],
                    threshold,
                )["coverage"],
                "Число случаев": len(indexes),
            })
        st.dataframe(class_rows, use_container_width=True)

        curve = st.session_state.get("risk_coverage_curve", [])
        if curve:
            st.subheader("Кривая риск–покрытие")
            st.caption(
                "При увеличении порога уверенности покрытие уменьшается. "
                "Цель — снижать риск отказом от наиболее неопределенных случаев."
            )
            curve_data = pd.DataFrame(curve)
            chart = alt.Chart(curve_data).mark_line(point=True).encode(
                x=alt.X("coverage:Q", title="Покрытие"),
                y=alt.Y("selective_risk:Q", title="Селективный риск"),
                tooltip=["threshold", "coverage", "selective_risk", "abstention_rate"],
            ).properties(height=400)
            st.altair_chart(chart, use_container_width=True)
