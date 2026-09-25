"""Evaluation and reporting page."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.pipeline import evaluate
from siieval.reporting import (
    decision_to_json,
    decision_to_markdown,
    with_mandatory_limitations,
)

metric_russian_names = {
    "Sensitivity": "Чувствительность",
    "Specificity": "Специфичность",
    "PPV": "Положительная прогностическая ценность",
    "NPV": "Отрицательная прогностическая ценность",
    "FPR": "Частота ложноположительных результатов",
    "FNR": "Частота ложноотрицательных результатов",
    "Accuracy": "Доля правильных классификаций",
    "AUROC": "Дискриминация риска",
    "Brier": "Средняя квадратичная ошибка вероятности",
    "PSI": "Индекс стабильности распределения",
    "Wasserstein": "Расстояние Wasserstein",
    "error_AUROC": "AUROC выявления ошибок uncertainty",
    "error_AUPRC": "AUPRC выявления ошибок uncertainty",
    "conformal_coverage": "Conformal coverage",
}

st.set_page_config(page_title="Интервальная оценка", layout="wide")
st.title("Интервальная оценка")
st.caption("Оценка выполняется по сохраненному паспорту и загруженной тестовой выборке.")

passport = st.session_state.get("passport")
cases = st.session_state.get("cases", [])
ground_truth = st.session_state.get("ground_truth", [])
evaluation = st.session_state.get("evaluation")

if not passport:
    st.warning("Сначала перейдите на страницу «Данные и паспорт испытаний» и сохраните паспорт.")
elif not cases or evaluation is None:
    st.warning("Сначала загрузите тестовые данные на странице «Данные и паспорт испытаний».")
else:
    st.header("1. Параметры интервальной оценки")
    interval_method = st.selectbox(
        "Метод",
        ["wilson", "bca", "stratified_bca"],
        format_func=lambda item: {
            "wilson": "Уилсон",
            "bca": "BCa-бутстрэп",
            "stratified_bca": "Стратифицированный BCa-бутстрэп",
        }[item],
        help="Стратифицированный BCa сохраняет структуру центров/страт при ресэмплировании.",
    )
    replicates = st.number_input(
        "Число BCa-репликаций",
        min_value=500,
        max_value=20000,
        value=2000,
        step=500,
        disabled=interval_method == "wilson",
    )

    if st.button("Запустить интервальную оценку", type="primary"):
        configured_requirements = tuple(
            replace(
                requirement,
                interval_method=interval_method,
                bootstrap_replicates=int(replicates),
            )
            for requirement in passport.requirements
        )
        configured_passport = replace(passport, requirements=configured_requirements)
        with st.spinner("Расчет показателей и доверительных интервалов..."):
            st.session_state.decision = evaluate(cases, ground_truth, evaluation, configured_passport)

decision = st.session_state.get("decision")
if decision:
    st.header("2. Результат")
    st.metric("Итоговый статус", decision.status)
    st.dataframe(
        [
            {
                "Показатель": metric_russian_names.get(item.name.split(":", 1)[0], item.name),
                "Обозначение": item.name,
                "Оценка": item.value,
                "CI": f"[{item.ci_low:.4f}; {item.ci_high:.4f}]" if item.ci_low is not None else "—",
                "Метод": item.interval_method,
                "n": item.denominator,
                "Требуется n": item.required_denominator,
                "Статус": item.status,
            }
            for item in decision.quality_report.metrics
        ],
        use_container_width=True,
    )
    for reason in decision.reasons:
        st.write(f"- {reason}")
    st.subheader("Ограничения вывода")
    for limitation in with_mandatory_limitations(getattr(decision, "limitations", ())):
        st.info(limitation)
    messages = [item.message for item in decision.quality_report.metrics if item.message]
    if messages:
        st.subheader("Диагностические сообщения")
        for message in messages:
            st.warning(message)

    st.header("3. Отчет")
    st.download_button("Скачать DecisionRecord JSON", decision_to_json(decision), "decision_record.json")
    st.download_button("Скачать отчет Markdown", decision_to_markdown(decision), "quality_report.md")
    with st.expander("Полный DecisionRecord"):
        st.json(decision.to_dict())
