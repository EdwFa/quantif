"""Figures for the clinician-oriented Russian version of the article.

Run from the repository root:
  PYTHONPATH=soft python3 -m uncertainty_method.figures_clin
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from uncertainty_method.figures import _arrow, _box, _edge_label, plt
from uncertainty_method.figures_v2 import LANG, ORDER, STATUS_COLOR, illustration_figure

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "soft" / "article_uncertainty_results"
OUT = RESULTS / "figures_clin"

LETTER = dict(zip(ORDER, "АБВГД"))
SYSTEM = {
    "calibrated": "А. Корректная система",
    "overconfident": "Б. Завышенная уверенность",
    "random_score": "В. Неинформативный показатель неуверенности",
    "risk_underestimate": "Г. Занижение риска",
    "center_b_degraded": "Д. Хуже работает в новом центре",
}

LANG["ru_clin"] = {
    "systems": LETTER,
    "status": {"pass": "пригодна", "fail": "непригодна", "inconclusive": "данных недостаточно"},
    "panels": (
        "Чувствительность",
        "Прогностическая ценность\nотрицательного результата",
        "Наклон калибровки\n(1 — идеально)",
        "Систематическое смещение\nвероятности (0 — идеально)",
        "Распознавание пропущенных\nслучаев (AUC)",
        "Доля пропущенных случаев,\nпереданных врачу",
        "Выявляемость заболевания,\nцентр A",
        "Выявляемость заболевания,\nцентр B",
    ),
    "component": ("требование выполнено", "требование нарушено", "не определено (мало данных)"),
    "passport": "план",
    "share": "Доля повторов моделирования, %",
    "decimal": ",",
}


def flow(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 8.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 8.7)
    ax.axis("off")
    _box(ax, 0.2, 7.35, 3.5, 1.05, "Результаты системы по каждому\nпациенту контрольной выборки")
    _box(ax, 4.05, 7.35, 3.5, 1.05, "План проверки: требования\nи пороги, заданные заранее")
    _box(ax, 7.9, 7.35, 3.5, 1.05, "95% доверительный интервал\nдля каждого требования")
    _box(
        ax, 1.9, 5.5, 7.8, 1.3,
        "Требования, проверяемые по центрам, оцениваются в каждом центре отдельно.\n"
        "Нарушение в одном центре не перекрывается\nхорошим результатом в остальных.",
        fontsize=8.8,
    )
    _box(ax, 3.55, 4.1, 4.5, 0.95, "Доказано нарушение\nхотя бы одного требования?")
    _box(ax, 0.15, 2.2, 3.35, 1.35, "НЕПРИГОДНА\nдаже если по другим\nтребованиям данных мало", fill="0.86")
    _box(ax, 3.7, 2.3, 4.2, 1.15, "Есть требование, по которому\nданных недостаточно для вывода?")
    _box(ax, 3.7, 0.2, 4.2, 1.3, "ДАННЫХ НЕДОСТАТОЧНО\nрешение откладывается,\nнабор данных продолжается", fill="0.93")
    _box(ax, 8.2, 2.4, 3.2, 0.95, "Все требования\nдоказанно выполнены")
    _box(ax, 8.2, 0.2, 3.2, 1.3, "ПРИГОДНА\nдля заявленного\nсценария применения", fill="0.80")
    _arrow(ax, (3.7, 7.87), (4.05, 7.87))
    _arrow(ax, (7.55, 7.87), (7.9, 7.87))
    _arrow(ax, (9.65, 7.35), (5.8, 6.8))
    _arrow(ax, (5.8, 5.5), (5.8, 5.05))
    _arrow(ax, (3.55, 4.55), (1.85, 3.55))
    _edge_label(ax, 2.35, 4.2, "да")
    _arrow(ax, (5.8, 4.1), (5.8, 3.45))
    _edge_label(ax, 6.15, 3.75, "нет")
    _arrow(ax, (5.8, 2.3), (5.8, 1.5))
    _edge_label(ax, 6.15, 1.85, "да")
    _arrow(ax, (7.9, 2.87), (8.2, 2.87))
    _edge_label(ax, 8.05, 3.13, "нет")
    _arrow(ax, (9.8, 2.4), (9.8, 1.5))
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def replications(summary_path: Path, path: Path) -> None:
    rows = {r["system"]: r for r in csv.DictReader(summary_path.open(encoding="utf-8"))}
    status = LANG["ru_clin"]["status"]
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    labels, ticks, y = [], [], 0.0
    for name in ORDER:
        r = rows[name]
        for plan, key in (("исходный план", "decision_v1"), ("уточнённый план", "decision_v2")):
            left = 0.0
            for outcome in ("pass", "inconclusive", "fail"):
                share = 100.0 * float(r[f"{key}_{outcome}"])
                ax.barh(y, share, left=left, color=STATUS_COLOR[outcome], edgecolor="white", height=0.8)
                if share >= 6:
                    ax.text(left + share / 2, y, f"{share:.1f}".replace(".", ","), ha="center", va="center",
                            fontsize=7.5, color="white")
                left += share
            ticks.append(y)
            labels.append(f"{SYSTEM[name]} — {plan}")
            y += 1.0
        y += 0.6
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(LANG["ru_clin"]["share"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_COLOR[o], label=status[o]) for o in ("pass", "inconclusive", "fail")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    flow(OUT / "figure1_rule.png")
    v2 = RESULTS / "screening_v2"
    protocol = json.loads((ROOT / "soft" / "screening_protocol_v2.json").read_text(encoding="utf-8"))
    illustration_figure(v2 / "illustration.json", protocol, OUT / "figure2_five_systems.png", lang="ru_clin")
    replications(v2 / "summary.csv", OUT / "figure3_replications.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
