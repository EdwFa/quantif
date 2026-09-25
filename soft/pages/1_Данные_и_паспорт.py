"""Data loading and test-protocol passport page."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parents[1]))

from siieval.domain import EvaluationRun, GTRecord, Requirement, RequirementPassport, TestCase
from ui_shared import base_metric_names, build_demo_payload, metric_profiles, role_metrics

st.set_page_config(page_title="Данные и паспорт", layout="wide")
st.title("Данные и паспорт испытаний")
st.caption("Сначала зафиксируйте протокол и загрузите замороженную тестовую выборку.")

for key, default in {
    "cases": [],
    "ground_truth": [],
    "evaluation": None,
    "passport": None,
}.items():
    st.session_state.setdefault(key, default)
st.session_state.setdefault("role", "диагностика")
st.session_state.setdefault("classification_type", "Бинарная")

st.header("1. Тип задачи и клиническая роль")
st.selectbox("Тип классификации", ["Бинарная", "Многоклассовая"], key="classification_type")
if st.session_state.classification_type == "Многоклассовая":
    classes_text = st.text_input("Классы через запятую", "class_a,class_b,class_c")
    class_names = [item.strip() for item in classes_text.split(",") if item.strip()]
    if len(class_names) < 2:
        st.error("Для многоклассовой задачи необходимо указать минимум два класса.")
        class_names = ["class_a", "class_b", "class_c"]
    metric_names = [
        f"{name}:{class_name}" for class_name in class_names for name in base_metric_names
    ]
    st.caption("Основные показатели будут сформированы для каждого класса.")
else:
    class_names = ["positive", "negative"]
    metric_names = base_metric_names

st.selectbox("Клиническая роль", list(role_metrics), key="role")
context = (st.session_state.role, st.session_state.classification_type, tuple(class_names))
if st.session_state.get("_passport_context") != context:
    selected_base = role_metrics[st.session_state.role]
    st.session_state.selected_metrics = (
        [f"{name}:{class_name}" for class_name in class_names for name in selected_base]
        if st.session_state.classification_type == "Многоклассовая"
        else selected_base
    )
    st.session_state._passport_context = context

st.header("2. Паспорт испытаний")
with st.form("passport_form"):
    protocol_id = st.text_input("Идентификатор протокола", "demo-protocol")
    population = st.text_input("Целевая популяция", "Демонстрационная выборка")
    reference_names = {
        "objective": "Объективный (гистология, ПЦР и т.п.)",
        "consensus": "Консенсус экспертов",
        "temporal": "Временной (катамнез)",
        "procedural": "Процедурный",
        "mixed": "Смешанный",
    }
    col_ref, col_unverified, col_center = st.columns(3)
    with col_ref:
        reference_standard = st.selectbox(
            "Тип эталона",
            list(reference_names),
            format_func=reference_names.get,
            help="Показатели интерпретируются только относительно этого эталона.",
        )
    with col_unverified:
        unverified_excluded = st.number_input(
            "Исключено без верификации",
            min_value=0,
            value=0,
            step=1,
            help="Кандидаты, не вошедшие в выборку из-за отсутствия эталона (verification bias).",
        )
    with col_center:
        min_center_cases = st.number_input(
            "Минимум случаев в центре",
            min_value=5,
            value=30,
            step=5,
            help="Для центровой проверки conformal coverage.",
        )
    selected = st.multiselect(
        "Основные показатели",
        metric_names,
        key="selected_metrics",
        help="В многоклассовом режиме список содержит показатели для всех классов.",
    )
    requirements = []
    for name in selected:
        base_name = name.split(":", 1)[0]
        profile = metric_profiles[base_name]
        is_target_range = profile["direction"] == "target-range"
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        with col1:
            if is_target_range:
                low = st.number_input(
                    f"{name}: нижняя граница",
                    -1.0,
                    2.0,
                    float(profile["target_range"][0]),
                    0.01,
                    key=f"target-low-{name}",
                )
                high = st.number_input(
                    f"{name}: верхняя граница",
                    -1.0,
                    2.0,
                    float(profile["target_range"][1]),
                    0.01,
                    key=f"target-high-{name}",
                )
                threshold = None
            else:
                threshold = st.number_input(
                    f"{name}: порог",
                    0.0,
                    1.0,
                    float(profile["threshold"]),
                    0.01,
                    key=f"threshold-{name}",
                )
                low = high = None
        with col2:
            direction = st.selectbox(
                f"{name}: направление",
                ["higher-is-better", "lower-is-better", "target-range"],
                index=["higher-is-better", "lower-is-better", "target-range"].index(profile["direction"]),
                key=f"direction-{name}",
            )
        with col3:
            expected = st.number_input(
                f"{name}: ожидаемое",
                -1.0,
                2.0,
                float(profile["expected"]),
                0.01,
                key=f"expected-{name}",
            )
        with col4:
            width = st.number_input(
                f"{name}: полуширина CI",
                0.001,
                0.5,
                float(profile["width"]),
                0.01,
                key=f"width-{name}",
            )
        if direction == "target-range":
            threshold = None
            if low is None or high is None:
                low, high = expected - 2 * width, expected + 2 * width
        else:
            low = high = None
            if threshold is None:
                threshold = expected
        tolerance = None
        if "tolerance" in profile:
            tolerance = st.number_input(
                f"{name}: допустимая погрешность",
                0.0,
                0.2,
                float(profile["tolerance"]),
                0.005,
                format="%.3f",
                key=f"tolerance-{name}",
                help=(
                    "Критерий: нижняя граница покрытия в каждом центре не ниже "
                    "порог − погрешность. Без погрешности корректно откалиброванный "
                    "метод почти всегда отклоняется."
                ),
            )
        requirements.append(
            Requirement(
                name=name,
                threshold=threshold,
                direction=direction,
                expected_value=expected,
                max_half_width=width,
                target_range=(low, high) if direction == "target-range" else None,
                tolerance=tolerance,
            )
        )
    save_passport = st.form_submit_button("Сохранить паспорт испытаний")

if save_passport:
    if not requirements:
        st.error("Выберите хотя бы один основной показатель.")
    else:
        st.session_state.passport = RequirementPassport(
            role=st.session_state.role,
            requirements=tuple(requirements),
            protocol_id=protocol_id,
            population=population,
            reference_standard=reference_standard,
            unverified_excluded=int(unverified_excluded),
            min_center_cases=int(min_center_cases),
        )
        st.success("Паспорт испытаний сохранен.")

st.header("3. Загрузка данных")
col_demo, col_upload = st.columns(2)
with col_demo:
    is_multi = st.session_state.classification_type == "Многоклассовая"
    size = 300 * len(class_names)
    if st.button(f"Загрузить демонстрационный набор ({size} случаев)"):
        payload = build_demo_payload(300, is_multi, class_names)
        st.session_state.cases = [TestCase(**item) for item in payload["cases"]]
        st.session_state.ground_truth = [GTRecord(**item) for item in payload["ground_truth"]]
        st.session_state.evaluation = EvaluationRun(**payload["evaluation"])
        st.session_state.decision = None
        st.success(f"Загружено по 300 случаев для классов: {', '.join(class_names)}.")
with col_upload:
    uploaded = st.file_uploader("Загрузить JSON-протокол", type=["json"])
    if uploaded:
        try:
            payload = json.loads(uploaded.getvalue())
            st.session_state.cases = [TestCase(**item) for item in payload["cases"]]
            st.session_state.ground_truth = [GTRecord(**item) for item in payload["ground_truth"]]
            st.session_state.evaluation = EvaluationRun(**payload["evaluation"])
            st.session_state.decision = None
            st.success(f"Загружено случаев: {len(st.session_state.cases)}")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            st.error(f"Ошибка формата данных: {exc}")

if st.session_state.cases:
    st.info(f"В памяти приложения: {len(st.session_state.cases)} тестовых случаев.")
    current_evaluation = st.session_state.get("evaluation")
    if current_evaluation:
        available_outputs = {
            "Вероятности": bool(current_evaluation.probabilities),
            "Общий uncertainty": bool(current_evaluation.uncertainty_score or current_evaluation.uncertainty),
            "Aleatoric uncertainty": bool(current_evaluation.aleatoric_uncertainty),
            "Epistemic uncertainty": bool(current_evaluation.epistemic_uncertainty),
            "OOD-score": bool(current_evaluation.ood_score),
            "Отказ СИИ": bool(current_evaluation.abstentions),
            "Калибровочные scores": bool(current_evaluation.calibration_scores),
        }
        st.caption(
            "Доступные выходы модели: "
            + ", ".join(name for name, available in available_outputs.items() if available)
        )
