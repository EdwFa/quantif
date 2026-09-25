"""Final integrated decision page."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from siieval.uncertainty import capability_status
from siieval.reporting import final_decision_to_markdown, with_mandatory_limitations
from siieval.shift import distribution_shift_report, uncertainty_decomposition_report

st.set_page_config(page_title="Итоговое решение", layout="wide")
st.title("Итоговое решение")
st.caption(
    "Сводка результатов отдельных этапов испытания; clinical utility "
    "и безопасность автоматически не оцениваются."
)

interval_decision = st.session_state.get("decision")
probability_results = st.session_state.get("probability_results", [])
selective_result = st.session_state.get("selective_result")
comparison_rows = st.session_state.get("comparison_rows", [])
center_result = st.session_state.get("center_result")
optimization_plan = st.session_state.get("optimization_plan")

if not interval_decision:
    st.warning("Сначала выполните интервальную оценку.")
else:
    statuses = [item.status for item in interval_decision.quality_report.metrics]
    statuses.extend(
        item["Статус"]
        for item in probability_results
        if item["Статус"] in {"pass", "fail", "inconclusive"}
    )
    if center_result:
        statuses.append(center_result["status"])

    if "fail" in statuses or interval_decision.status == "не соответствует":
        final_status = "не соответствует"
    elif "inconclusive" in statuses or interval_decision.status == "неопределенно":
        final_status = "неопределенно"
    else:
        final_status = "соответствует"

    final_record = {
        "status": final_status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_id": interval_decision.protocol_id,
        "model_id": interval_decision.model_id,
        "model_version": interval_decision.model_version,
        "evidence": {
            "interval_evaluation": interval_decision.to_dict(),
            "probability_evaluation": probability_results,
            "selective_evaluation": selective_result,
            "paired_comparison": comparison_rows,
            "inter_center_stability": center_result,
            "optimization": optimization_plan,
            "distribution_shift": distribution_shift_report(
                getattr(st.session_state.get("evaluation"), "reference_features", {}),
                getattr(st.session_state.get("evaluation"), "test_features", {}),
            ),
            "uncertainty_decomposition": uncertainty_decomposition_report(
                list(getattr(st.session_state.get("evaluation"), "predictions", {})),
                getattr(st.session_state.get("evaluation"), "aleatoric_uncertainty", {}),
                getattr(st.session_state.get("evaluation"), "epistemic_uncertainty", {}),
                getattr(st.session_state.get("evaluation"), "uncertainty_score", {})
                or getattr(st.session_state.get("evaluation"), "uncertainty", {}),
            ),
            "uncertainty_capabilities": capability_status(
                getattr(st.session_state.get("evaluation"), "probabilities", None),
                getattr(st.session_state.get("evaluation"), "uncertainty_score", None)
                or getattr(st.session_state.get("evaluation"), "uncertainty", None),
                aleatoric=getattr(
                    st.session_state.get("evaluation"), "aleatoric_uncertainty", None
                ),
                epistemic=getattr(
                    st.session_state.get("evaluation"), "epistemic_uncertainty", None
                ),
                ood=getattr(st.session_state.get("evaluation"), "ood_score", None),
                abstentions=getattr(
                    st.session_state.get("evaluation"), "abstentions", None
                ),
                calibration_scores=getattr(
                    st.session_state.get("evaluation"), "calibration_scores", None
                ),
            ),
        },
        "limitations": with_mandatory_limitations(
            [
                *getattr(interval_decision, "limitations", ()),
                *(
                    []
                    if center_result
                    else ["Межцентровая устойчивость не оценивалась в этом запуске."]
                ),
            ]
        ),
    }
    st.session_state.final_decision_record = final_record
    final_markdown = final_decision_to_markdown(final_record)
    st.metric("Итоговый статус", final_status)
    st.warning("Clinical utility не доказана. Устойчивость к будущему дрейфу не доказана.")
    st.json(
        {
            "Интервальная оценка": interval_decision.status,
            "Вероятностные прогнозы": "рассчитаны" if probability_results else "не рассчитаны",
            "Селективный риск": "рассчитан" if selective_result else "не рассчитан",
            "Парное сравнение": "рассчитано" if comparison_rows else "не рассчитано",
        }
    )
    st.download_button(
        "Скачать итоговый DecisionRecord",
        json.dumps(final_record, ensure_ascii=False, indent=2),
        "final_decision_record.json",
        "application/json",
    )
    st.download_button(
        "Скачать итоговый отчет Markdown",
        final_markdown,
        "final_report.md",
        "text/markdown",
    )
    st.subheader("Предпросмотр итогового отчета")
    with st.expander("Открыть полный Markdown-отчет", expanded=True):
        st.markdown(final_markdown)
