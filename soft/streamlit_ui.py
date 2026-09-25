"""Single-page Streamlit application for the evaluation MVP."""

from __future__ import annotations

import json

import streamlit as st

from siieval.domain import EvaluationRun, GTRecord, Requirement, RequirementPassport, TestCase
from siieval.pipeline import evaluate
from siieval.reporting import decision_to_json, decision_to_markdown

st.set_page_config(page_title="Оценка СИИ", layout="wide")
st.title("MVP оценки диагностической СИИ")
st.caption("Все операции выполняются последовательно на одной странице.")
st.info("Приложение не обучает модель и не заменяет клиническое или регуляторное решение.")

role_metrics = {
    "скрининг": ["Sensitivity", "NPV"],
    "подтверждение": ["Specificity", "PPV"],
    "диагностика": ["Sensitivity", "Specificity"],
    "прогноз": ["AUROC", "Brier", "Calibration-in-the-large", "Calibration slope"],
    "мониторинг": ["Sensitivity", "Specificity"],
    "СППВР": ["Brier", "Calibration-in-the-large", "Calibration slope", "PPV"],
}
base_metric_names = [
    "Sensitivity", "Specificity", "PPV", "NPV", "FPR", "FNR", "Accuracy",
    "Brier", "Calibration-in-the-large", "Calibration slope", "AUROC",
]
metric_profiles = {
    "Sensitivity": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "Specificity": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "PPV": {"threshold": 0.70, "direction": "higher-is-better", "expected": 0.75, "width": 0.05},
    "NPV": {"threshold": 0.95, "direction": "higher-is-better", "expected": 0.97, "width": 0.03},
    "FPR": {"threshold": 0.10, "direction": "lower-is-better", "expected": 0.05, "width": 0.03},
    "FNR": {"threshold": 0.10, "direction": "lower-is-better", "expected": 0.05, "width": 0.03},
    "Accuracy": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "AUROC": {"threshold": 0.70, "direction": "higher-is-better", "expected": 0.75, "width": 0.05},
    "Brier": {"threshold": 0.15, "direction": "lower-is-better", "expected": 0.10, "width": 0.03},
    "Calibration-in-the-large": {
        "direction": "target-range", "expected": 0.0, "width": 0.05, "target_range": (-0.10, 0.10)
    },
    "Calibration slope": {
        "direction": "target-range", "expected": 1.0, "width": 0.10, "target_range": (0.80, 1.20)
    },
}
metric_names = base_metric_names

for key, default in {
    "cases": [], "ground_truth": [], "evaluation": None, "passport": None, "decision": None,
}.items():
    st.session_state.setdefault(key, default)
st.session_state.setdefault("role", "диагностика")
st.session_state.setdefault("classification_type", "Бинарная")
st.session_state.setdefault("target_class", "class_a")


def build_demo_payload(
    per_class: int = 300,
    multiclass: bool = False,
    classes: list[str] | None = None,
) -> dict:
    cases, ground_truth, predictions = [], [], {}
    classes = classes or (["class_a", "class_b", "class_c"] if multiclass else ["positive", "negative"])
    for index in range(per_class * len(classes)):
        case_id = f"demo-{index + 1:04d}"
        label = classes[index // per_class]
        prediction = label
        if index % 10 == 0:
            prediction = classes[(classes.index(label) + 1) % len(classes)]
        cases.append({
            "case_id": case_id,
            "patient_id": f"patient-{index + 1:04d}",
            "true_label": label,
            "center": "A" if index % 2 == 0 else "B",
        })
        ground_truth.append({"case_id": case_id, "label": label, "source": "synthetic-consensus"})
        predictions[case_id] = prediction
    return {
        "cases": cases,
        "ground_truth": ground_truth,
        "evaluation": {"model_id": "demo-model", "model_version": "1.0", "predictions": predictions},
    }


st.header("1. Паспорт требований")
st.selectbox(
    "Тип классификации",
    ["Бинарная", "Многоклассовая"],
    key="classification_type",
    help="В многоклассовом режиме показатели рассчитываются one-vs-rest для каждого класса.",
)
if st.session_state.classification_type == "Многоклассовая":
    classes_text = st.text_input("Классы через запятую", "class_a,class_b,class_c")
    class_names = [item.strip() for item in classes_text.split(",") if item.strip()]
    if len(class_names) < 2:
        st.error("Для многоклассовой задачи необходимо указать минимум два класса.")
        class_names = ["class_a", "class_b", "class_c"]
    metric_names = [
        f"{name}:{class_name}"
        for class_name in class_names
        for name in base_metric_names
    ]
    st.caption("Для приемки учитываются все классы; отдельный главный класс не выбирается.")
else:
    class_names = ["positive", "negative"]
    metric_names = base_metric_names

st.selectbox(
    "Клиническая роль",
    list(role_metrics),
    key="role",
    help="При смене роли основные показатели автоматически заменяются на соответствующий набор.",
)

metrics_context = (st.session_state.role, st.session_state.classification_type, tuple(class_names))
if st.session_state.get("_metrics_context") != metrics_context:
    base_selection = role_metrics[st.session_state.role]
    st.session_state.selected_metrics = [
        f"{name}:{class_name}"
        for class_name in class_names
        for name in base_selection
    ] if st.session_state.classification_type == "Многоклассовая" else base_selection
    st.session_state._metrics_context = metrics_context

with st.form("requirements"):
    protocol_id = st.text_input("Идентификатор протокола", "demo-protocol")
    population = st.text_input("Целевая популяция", "Демонстрационная бинарная выборка")
    selected = st.multiselect(
        "Основные показатели",
        metric_names,
        key="selected_metrics",
        help="Набор автоматически определяется клинической ролью.",
    )
    interval_method = st.selectbox(
        "Метод интервальной оценки",
        ["wilson", "bca"],
        format_func=lambda item: "Уилсон" if item == "wilson" else "BCa-бутстрэп",
        help="BCa рекомендуется для малых, несбалансированных и стратифицированных выборок.",
    )
    bootstrap_replicates = st.number_input(
        "Число BCa-репликаций",
        min_value=500,
        max_value=20000,
        value=2000,
        step=500,
        disabled=interval_method != "bca",
    )
    requirements = []
    for name in selected:
        base_name = name.split(":", 1)[0]
        profile = metric_profiles[base_name]
        is_target_range = profile["direction"] == "target-range"
        col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 1, 1])
        with col1:
            if is_target_range:
                target_low = st.number_input(
                    f"{name}: нижняя граница",
                    min_value=-1.0,
                    max_value=2.0,
                    value=float(profile["target_range"][0]),
                    step=0.01,
                    key=f"target-low-{name}",
                )
                target_high = st.number_input(
                    f"{name}: верхняя граница",
                    min_value=-1.0,
                    max_value=2.0,
                    value=float(profile["target_range"][1]),
                    step=0.01,
                    key=f"target-high-{name}",
                )
                threshold = None
            else:
                threshold = st.number_input(
                    f"{name}: порог",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(profile["threshold"]),
                    step=0.01,
                    key=f"threshold-{name}",
                )
                target_low = target_high = None
        with col2:
            direction = st.selectbox(
                f"{name}: направление",
                ["higher-is-better", "lower-is-better", "target-range"],
                index=["higher-is-better", "lower-is-better", "target-range"].index(profile["direction"]),
                key=f"direction-{name}",
            )
        if direction == "target-range":
            if target_low is None or target_high is None:
                target_low = float(profile["expected"]) - 2 * float(profile["width"])
                target_high = float(profile["expected"]) + 2 * float(profile["width"])
            threshold = None
        else:
            if threshold is None:
                threshold = float(profile["expected"])
            target_low = target_high = None
        with col3:
            confidence = st.number_input(
                f"{name}: доверие", 0.5, 0.999, 0.95, 0.01, key=f"confidence-{name}"
            )
        with col4:
            expected_value = st.number_input(
                f"{name}: ожидаемое",
                min_value=-1.0,
                max_value=2.0,
                value=float(profile["expected"]),
                step=0.01,
                key=f"expected-{name}",
            )
        with col5:
            max_half_width = st.number_input(
                f"{name}: полуширина CI",
                min_value=0.001,
                max_value=0.5,
                value=float(profile["width"]),
                step=0.01,
                key=f"width-{name}",
            )
        requirements.append(Requirement(
            name=name,
            threshold=threshold,
            direction=direction,
            confidence=confidence,
            expected_value=expected_value,
            max_half_width=max_half_width,
            target_range=(target_low, target_high) if is_target_range else None,
            interval_method=interval_method,
            bootstrap_replicates=int(bootstrap_replicates),
        ))
    save_passport = st.form_submit_button("Сохранить паспорт")

if save_passport:
    if not requirements:
        st.error("Выберите хотя бы один показатель.")
    else:
        st.session_state.passport = RequirementPassport(
            role=st.session_state.role,
            requirements=tuple(requirements),
            protocol_id=protocol_id,
            population=population,
        )
        st.success("Паспорт требований сохранен.")

st.header("2. Тестовые данные")
col_demo, col_upload = st.columns(2)
with col_demo:
    demo_is_multiclass = st.session_state.classification_type == "Многоклассовая"
    demo_size = 300 * len(class_names)
    if st.button(f"Загрузить демонстрационную выборку ({demo_size} случаев)"):
        payload = build_demo_payload(
            per_class=300,
            multiclass=demo_is_multiclass,
            classes=class_names,
        )
        st.session_state.cases = [TestCase(**item) for item in payload["cases"]]
        st.session_state.ground_truth = [GTRecord(**item) for item in payload["ground_truth"]]
        st.session_state.evaluation = EvaluationRun(**payload["evaluation"])
        st.session_state.decision = None
        st.success(
            "Загружено по 300 случаев для каждого класса: "
            + ", ".join(class_names)
            + "."
        )
with col_upload:
    uploaded = st.file_uploader("Или загрузите JSON-протокол", type=["json"])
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
    st.write(f"Текущая выборка: {len(st.session_state.cases)} случаев.")

st.header("3. Оценка и решение")
if st.button("Запустить оценку", type="primary"):
    if not st.session_state.passport:
        st.error("Сначала сохраните паспорт требований.")
    elif not st.session_state.cases or not st.session_state.evaluation:
        st.error("Сначала загрузите тестовые данные.")
    else:
        st.session_state.decision = evaluate(
            st.session_state.cases,
            st.session_state.ground_truth,
            st.session_state.evaluation,
            st.session_state.passport,
        )

decision = st.session_state.decision
if decision:
    st.metric("Статус", decision.status)
    st.dataframe(
        [
            {
                "Метрика": item.name,
                "Оценка": item.value,
                "CI": f"[{item.ci_low:.4f}; {item.ci_high:.4f}]" if item.ci_low is not None else "—",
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
    st.header("4. Отчет")
    st.download_button("Скачать DecisionRecord JSON", decision_to_json(decision), "decision_record.json")
    st.download_button("Скачать отчет Markdown", decision_to_markdown(decision), "quality_report.md")
    with st.expander("Полный DecisionRecord"):
        st.json(decision.to_dict())
