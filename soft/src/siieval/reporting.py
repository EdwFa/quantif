"""Serialization and human-readable reporting."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from .domain import DecisionRecord

MANDATORY_LIMITATIONS = (
    "Clinical utility не доказана: соответствие критериям испытания не подтверждает "
    "клиническую пользу, безопасность внедрения и улучшение исходов.",
    "Устойчивость к будущему дрейфу не доказана: решение относится к зафиксированной "
    "тестовой выборке и периоду ее сбора.",
)


def with_mandatory_limitations(limitations: list[str] | tuple[str, ...]) -> list[str]:
    """Ensure both mandatory limitations are present in a final conclusion."""
    items = list(limitations)
    for mandatory, marker in zip(
        MANDATORY_LIMITATIONS, ("Clinical utility не доказана", "Устойчивость к будущему дрейфу")
    ):
        if not any(marker in item for item in items):
            items.insert(0 if marker.startswith("Clinical") else 1, mandatory)
    return items

METRIC_RUSSIAN_NAMES = {
    "Sensitivity": "Чувствительность",
    "Specificity": "Специфичность",
    "PPV": "Положительная прогностическая ценность",
    "NPV": "Отрицательная прогностическая ценность",
    "FPR": "Частота ложноположительных результатов",
    "FNR": "Частота ложноотрицательных результатов",
    "Accuracy": "Доля правильных классификаций",
    "AUROC": "Дискриминация риска",
    "Brier": "Средняя квадратичная ошибка вероятности",
    "Log Loss": "Логарифмическая потеря",
    "Calibration-in-the-large": "Калибровка в целом",
    "Calibration slope": "Наклон калибровки",
}


def decision_to_dict(decision: DecisionRecord) -> dict[str, Any]:
    return asdict(decision)


def decision_to_json(decision: DecisionRecord) -> str:
    return json.dumps(decision_to_dict(decision), ensure_ascii=False, indent=2)


def decision_to_markdown(decision: DecisionRecord) -> str:
    report = decision.quality_report
    lines = [
        "# Отчёт об оценке диагностической СИИ",
        "",
        f"- Статус: **{decision.status}**",
        f"- Протокол: `{decision.protocol_id}`",
        f"- Модель: `{decision.model_id}` / `{decision.model_version}`",
        f"- Готовность данных: `{report.data_ready}`",
        "",
        "## Ограничения вывода",
        "",
        *[f"- {item}" for item in with_mandatory_limitations(decision.limitations)],
        "",
        "## Метрики",
        "",
        "| Метрика | Оценка | CI | Метод | n / требуется | Статус |",
        "|---|---:|---:|---|---:|---|",
    ]
    for metric in report.metrics:
        value = "—" if metric.value is None else f"{metric.value:.4f}"
        ci = "—" if metric.ci_low is None else f"[{metric.ci_low:.4f}; {metric.ci_high:.4f}]"
        denominator = f"{metric.denominator or 0} / {metric.required_denominator or '—'}"
        display_name = METRIC_RUSSIAN_NAMES.get(metric.name.split(":", 1)[0], metric.name)
        lines.append(
            f"| {display_name} ({metric.name}) | {value} | {ci} | {metric.interval_method or '—'} | "
            f"{denominator} | {metric.status} |"
        )
        if metric.message:
            lines.append(f"| Примечание: {metric.message} |  |  |  |  |  |")
    lines.extend(["", "## Обоснование", ""])
    lines.extend(f"- {reason}" for reason in decision.reasons)
    if report.warnings:
        lines.extend(["", "## Предупреждения", ""])
        lines.extend(f"- {warning}" for warning in report.warnings)
    return "\n".join(lines) + "\n"


def final_decision_to_markdown(record: dict[str, Any]) -> str:
    """Build a readable Markdown report from the integrated final record."""
    evidence = record.get("evidence", {})
    lines = [
        "# Итоговый отчет об испытании диагностической СИИ",
        "",
        "## 1. Резюме решения",
        "",
        f"- **Итоговый статус:** {record.get('status', '—')}",
        f"- **Протокол:** `{record.get('protocol_id', '—')}`",
        f"- **Модель:** `{record.get('model_id', '—')}`",
        f"- **Версия:** `{record.get('model_version', '—')}`",
        f"- **Дата формирования:** {record.get('created_at', '—')}",
        "",
        "> Статус отражает результаты заданного протокола испытаний. "
        "**Clinical utility не доказана. Устойчивость к будущему дрейфу не доказана.**",
    ]

    interval = evidence.get("interval_evaluation", {})
    quality = interval.get("quality_report", {})
    lines.extend(["", "## 2. Готовность данных", ""])
    lines.append(f"- Готовность: **{quality.get('data_ready', '—')}**")
    warnings = quality.get("warnings", [])
    if warnings:
        lines.append("- Предупреждения:")
        lines.extend(f"  - {warning}" for warning in warnings)

    metrics = quality.get("metrics", [])
    lines.extend(["", "## 3. Интервальная оценка", ""])
    lines.extend(
        [
            "| Показатель | Оценка | Доверительный интервал | Метод | n | Требуется n | Статус |",
            "|---|---:|---|---|---:|---:|---|",
        ]
    )
    for metric in metrics:
        value = "—" if metric.get("value") is None else f"{metric['value']:.6f}"
        if metric.get("ci_low") is None:
            interval_text = "—"
        else:
            interval_text = f"[{metric['ci_low']:.6f}; {metric['ci_high']:.6f}]"
        lines.append(
            f"| {metric.get('name', '—')} | {value} | {interval_text} | "
            f"{metric.get('interval_method', '—')} | {metric.get('denominator', '—')} | "
            f"{metric.get('required_denominator', '—')} | {metric.get('status', '—')} |"
        )

    probability = evidence.get("probability_evaluation", [])
    lines.extend(["", "## 4. Вероятностные прогнозы и калибровка", ""])
    if probability:
        lines.extend(["| Показатель | Оценка | CI low | CI high | Статус |", "|---|---:|---:|---:|---|"])
        for row in probability:
            lines.append(
                f"| {row.get('Показатель', row.get('Обозначение', '—'))} | "
                f"{row.get('Оценка', '—')} | {row.get('CI low', '—')} | "
                f"{row.get('CI high', '—')} | {row.get('Статус', '—')} |"
            )
    else:
        lines.append("Результаты вероятностной оценки не сохранены.")

    selective = evidence.get("selective_evaluation")
    lines.extend(["", "## 5. Отказ и неопределенность", ""])
    if selective:
        for key, label in (
            ("coverage", "Покрытие"),
            ("selective_risk", "Селективный риск"),
            ("abstention_rate", "Доля отказов"),
            ("error_auroc", "AUROC выявления ошибок"),
            ("error_auprc", "AUPRC выявления ошибок"),
        ):
            lines.append(f"- {label}: **{selective.get(key, '—')}**")
    else:
        lines.append("Результаты селективной оценки не сохранены.")

    decomposition = evidence.get("uncertainty_decomposition")
    lines.extend(["", "## 6. Декомпозиция неопределенности", ""])
    if decomposition:
        lines.append(f"- Метод: `{decomposition.get('method', '—')}`")
        lines.append(
            f"- Аддитивность проверена: `{decomposition.get('additivity_checked', False)}`"
        )
        for name, summary in decomposition.get("components", {}).items():
            lines.append(
                f"- {name}: доступно {summary.get('available', 0)}, "
                f"coverage={summary.get('coverage', '—')}, "
                f"mean={summary.get('mean', '—')}"
            )
        lines.append(f"- Примечание: {decomposition.get('note', '—')}")
    else:
        lines.append("Декомпозиция неопределенности не сохранена.")

    shift = evidence.get("distribution_shift", [])
    lines.extend(["", "## 7. Distribution shift", ""])
    if shift:
        lines.extend(
            [
                "| Признак | n reference | n test | PSI | Wasserstein | Статус |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in shift:
            lines.append(
                f"| {row.get('Признак', '—')} | {row.get('n reference', '—')} | "
                f"{row.get('n test', '—')} | {row.get('PSI', '—')} | "
                f"{row.get('Wasserstein', '—')} | {row.get('Статус', '—')} |"
            )
    else:
        lines.append("Reference/test features не загружены.")

    comparison = evidence.get("paired_comparison", [])
    lines.extend(["", "## 8. Парное сравнение моделей", ""])
    if comparison:
        lines.extend(["| Показатель | Класс | Разность A−B | CI разности | Вывод |", "|---|---|---:|---|---|"])
        for row in comparison:
            lines.append(
                f"| {row.get('Показатель', '—')} | {row.get('Класс', '—')} | "
                f"{row.get('Разность A−B', '—')} | {row.get('CI разности', '—')} | "
                f"{row.get('Вывод', '—')} |"
            )
    else:
        lines.append("Результаты парного сравнения не сохранены.")

    center = evidence.get("inter_center_stability")
    lines.extend(["", "## 9. Межцентровая устойчивость", ""])
    if center:
        lines.append(f"- Статус: **{center.get('status', '—')}**")
        rows = center.get("rows", [])
        if rows:
            lines.extend(["", "| Центр | Класс | Показатель | Оценка | CI | n | Статус |", "|---|---|---|---:|---|---:|---|"])
            for row in rows:
                lines.append(
                    f"| {row.get('Центр', '—')} | {row.get('Класс', '—')} | "
                    f"{row.get('Показатель', '—')} | {row.get('Значение', '—')} | "
                    f"{row.get('CI', '—')} | {row.get('n', '—')} | {row.get('Статус', '—')} |"
                )
    else:
        lines.append("Межцентровая оценка не сохранена.")

    optimization = evidence.get("optimization")
    lines.extend(["", "## 10. Объем и стоимость испытаний", ""])
    if optimization:
        lines.append(f"- Общая стоимость: **{optimization.get('total_cost', '—')}**")
        lines.append(f"- Стоимость недобора: **{optimization.get('shortfall_cost', '—')}**")
    else:
        lines.append("Расчет объема и стоимости не сохранен.")

    lines.extend(["", "## 11. Ограничения", ""])
    lines.extend(f"- {item}" for item in with_mandatory_limitations(record.get("limitations", [])))
    lines.extend(["", "## 12. Причины решения", ""])
    for reason in interval.get("reasons", []):
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
