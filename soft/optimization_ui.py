"""Sample-size and cost optimization page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from siieval.optimization import plan_requirements

st.set_page_config(page_title="Объем и стоимость", layout="wide")
st.title("Оптимизация объема и стоимости испытаний")
st.caption("Расчет является плановым: он не заменяет клиническое обоснование требований.")

passport = st.session_state.get("passport")
if not passport:
    st.warning("Сначала сохраните паспорт испытаний.")
else:
    col1, col2, col3 = st.columns(3)
    cost_positive = col1.number_input("Стоимость положительного случая", 0.0, 1_000_000.0, 100.0, 10.0)
    cost_negative = col2.number_input("Стоимость отрицательного случая", 0.0, 1_000_000.0, 20.0, 10.0)
    cost_verification = col3.number_input("Стоимость экспертной верификации", 0.0, 1_000_000.0, 50.0, 10.0)
    col4, col5 = st.columns(2)
    cost_additional = col4.number_input("Стоимость дополнительной проверки", 0.0, 1_000_000.0, 0.0, 10.0)
    fixed_cost = col5.number_input("Фиксированные затраты", 0.0, 1_000_000.0, 0.0, 100.0)
    ground_truth = st.session_state.get("ground_truth", [])
    labels = [item.label for item in ground_truth if item.label is not None]
    plan = plan_requirements(
        passport.requirements,
        labels,
        cost_positive,
        cost_negative,
        cost_verification,
        cost_additional,
    )
    rows = plan["rows"]
    total_variable_cost = plan["total_cost"]
    total_shortfall_cost = plan["shortfall_cost"]
    st.dataframe(rows, use_container_width=True)
    st.metric("Оценочная общая стоимость", f"{fixed_cost + total_variable_cost:,.2f}")
    st.metric("Стоимость недобора данных", f"{total_shortfall_cost:,.2f}")
    st.session_state.optimization_plan = {
        "rows": rows,
        "total_cost": fixed_cost + total_variable_cost,
        "shortfall_cost": total_shortfall_cost,
    }
    st.info(
        "Для многоклассового дизайна знаменатели разных one-vs-rest показателей "
        "могут перекрываться. Поэтому итоговая сумма является консервативной оценкой."
    )
