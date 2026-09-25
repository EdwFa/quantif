"""Paired comparison page for multiple diagnostic AI systems."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.comparison import (
    discordance_table,
    ranking_si,
    pareto_front,
    paired_bootstrap_interval,
    paired_metric_difference,
    validate_paired_predictions,
)

st.set_page_config(page_title="Сравнение СИИ", layout="wide")
st.title("Парное сравнение СИИ")
st.caption("Все модели оцениваются на одном замороженном тестовом наборе.")

cases = st.session_state.get("cases", [])
ground_truth_records = st.session_state.get("ground_truth", [])
evaluation = st.session_state.get("evaluation")

if not cases or evaluation is None:
    st.warning("Сначала загрузите данные на странице «Данные и паспорт испытаний».")
else:
    case_ids = [case.case_id for case in cases]
    labels = {item.case_id: item.label for item in ground_truth_records}
    default_a = dict(evaluation.predictions)
    default_b = {}
    for index, case_id in enumerate(case_ids):
        prediction = default_a.get(case_id)
        # Модель B намеренно имеет более высокую частоту ошибок:
        # это делает демонстрационное парное сравнение информативным.
        if index % 7 == 0 and prediction is not None:
            prediction = next(
                label for label in sorted(set(labels.values())) if label != prediction
            )
        default_b[case_id] = prediction

    st.header("1. Прогнозы моделей")
    if st.button("Сформировать демонстрационную пару моделей"):
        st.session_state.comparison_models = {
            "Модель A": default_a,
            "Модель B": default_b,
        }
    uploaded = st.file_uploader(
        "Или загрузите JSON с объектом models: {model_id: {case_id: prediction}}",
        type=["json"],
        key="comparison_upload",
    )
    if uploaded:
        try:
            payload = json.loads(uploaded.getvalue())
            st.session_state.comparison_models = payload["models"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            st.error(f"Ошибка формата прогнозов: {exc}")

    models = st.session_state.get("comparison_models", {})
    if len(models) < 2:
        st.info("Сформируйте демонстрационную пару или загрузите минимум две модели.")
    else:
        model_ids = list(models)
        model_a = st.selectbox("Модель A", model_ids, index=0)
        model_b = st.selectbox("Модель B", model_ids, index=1)
        confidence = st.number_input("Доверительный уровень", 0.5, 0.999, 0.95, 0.01)
        replicates = st.number_input("Число парных bootstrap-репликаций", 500, 20000, 2000, 500)

        valid, errors = validate_paired_predictions(case_ids, labels, models)
        if not valid:
            for error in errors:
                st.error(error)
        elif st.button("Рассчитать парное сравнение", type="primary"):
            ordered_labels = [labels[case_id] for case_id in case_ids]
            ordered_a = [models[model_a][case_id] for case_id in case_ids]
            ordered_b = [models[model_b][case_id] for case_id in case_ids]
            rows = []
            model_scores = {model_a: {}, model_b: {}}
            classes = sorted(set(ordered_labels))
            metrics = ["Sensitivity", "Specificity", "PPV", "NPV", "Accuracy"]
            for class_name in classes:
                for metric in metrics:
                    value_a, value_b, difference = paired_metric_difference(
                        metric, ordered_labels, ordered_a, ordered_b, positive=class_name
                    )
                    low, high = paired_bootstrap_interval(
                        metric,
                        ordered_labels,
                        ordered_a,
                        ordered_b,
                        confidence,
                        int(replicates),
                        positive=class_name,
                    )
                    rows.append({
                        "Показатель": metric,
                        "Класс": class_name,
                        model_a: f"{value_a:.6f}" if value_a is not None else "—",
                        model_b: f"{value_b:.6f}" if value_b is not None else "—",
                        "Разность A−B": f"{difference:.6f}" if difference is not None else "—",
                        "CI разности": f"[{low:.6f}; {high:.6f}]",
                        "Вывод": (
                            f"{model_a} лучше"
                            if low > 0
                            else f"{model_b} лучше"
                            if high < 0
                            else "достоверного превосходства нет"
                        ),
                    })
                    if value_a is not None and value_b is not None:
                        key = f"{metric}:{class_name}"
                        model_scores[model_a][key] = value_a
                        model_scores[model_b][key] = value_b
            st.session_state.comparison_rows = rows
            st.session_state.comparison_discordance = discordance_table(
                ordered_labels, ordered_a, ordered_b
            )
            directions = {name: "higher-is-better" for name in model_scores[model_a]}
            st.session_state.comparison_ranking = ranking_si(
                model_scores,
                {name: 1.0 for name in directions},
                directions,
            )
            st.session_state.comparison_pareto = pareto_front(model_scores, directions)

        if st.session_state.get("comparison_rows"):
            st.header("2. Результаты")
            st.dataframe(st.session_state.comparison_rows, use_container_width=True)
            st.subheader("Парность правильных решений")
            st.json(st.session_state.get("comparison_discordance", {}))
            st.subheader("V_SI и Pareto-фронт")
            st.dataframe(
                [
                    {"Модель": model, "V_SI": round(score, 6)}
                    for model, score in st.session_state.get("comparison_ranking", [])
                ],
                use_container_width=True,
            )
            st.write("Pareto-фронт:", ", ".join(st.session_state.get("comparison_pareto", [])))
            st.caption(
                "Разность и ее CI рассчитаны на одних и тех же случаях. "
                "Разные независимые датасеты для этого сравнения не используются."
            )
