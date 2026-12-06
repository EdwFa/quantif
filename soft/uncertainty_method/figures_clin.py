"""Figures for the clinician-oriented Russian version of the article.

Run from the repository root:
  PYTHONPATH=soft python3 -m uncertainty_method.figures_clin
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from uncertainty_method.figures import plt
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
    """Top-down decision scheme: three preparation steps, two questions, three outcomes."""
    from matplotlib.patches import FancyBboxPatch

    blue, red, yellow = STATUS_COLOR["pass"], STATUS_COLOR["fail"], STATUS_COLOR["inconclusive"]
    fig, ax = plt.subplots(figsize=(10.6, 11.4))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 11.4)
    ax.axis("off")

    def box(x, y, w, h, title, body="", edge="0.25", face="white", lw=1.2, title_color="black", size=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=face, edgecolor=edge, linewidth=lw, zorder=2))
        if body:
            ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=size, fontweight="bold",
                    color=title_color, zorder=3)
            ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", fontsize=size - 1.2, zorder=3,
                    linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold",
                    color=title_color, zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", dx=0.0, dy=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "-|>", "color": "0.2", "lw": 1.4, "mutation_scale": 14}, zorder=1)
        if label:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, ha="center", va="center", fontsize=10,
                    fontweight="bold", bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"},
                    zorder=4)

    def badge(x, y, n):
        ax.add_patch(plt.Circle((x, y), 0.24, facecolor="0.25", edgecolor="none", zorder=4))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=10, fontweight="bold", color="white", zorder=5)

    L, W = 0.55, 5.9          # left column
    cx = L + W / 2
    R, RW = 7.15, 3.25        # right column (outcomes)

    # --- steps 1-3
    box(L, 9.75, W, 1.3, "До испытаний: план проверки",
        "требования, пороги и список центров\nутверждаются до просмотра данных", face="0.96")
    badge(L, 11.05, 1)
    box(L, 8.0, W, 1.3, "Контрольная выборка",
        "по каждому пациенту: диагноз, вероятность,\nпоказатель неуверенности, центр", face="0.96")
    badge(L, 9.3, 2)
    box(L, 5.95, W, 1.6, "Оценка каждого требования",
        "95% доверительный интервал сравнивается с порогом;\nтребования по центрам оцениваются\nв каждом центре отдельно", face="0.96")
    badge(L, 7.55, 3)
    arrow(cx, 9.75, cx, 9.3)
    arrow(cx, 8.0, cx, 7.55)

    # --- inset: three states of a requirement
    ix, iy, iw, ih = R, 5.95, RW, 3.35
    ax.add_patch(FancyBboxPatch((ix, iy), iw, ih, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="white", edgecolor="0.6", linewidth=1.0, linestyle="--", zorder=2))
    ax.text(ix + iw / 2, iy + ih - 0.3, "Состояние требования", ha="center", va="center", fontsize=9.5,
            fontweight="bold", zorder=3)
    tx = ix + 1.25
    ax.plot([tx, tx], [iy + 0.55, iy + ih - 0.62], linestyle="--", color="0.3", linewidth=1.2, zorder=3)
    ax.text(tx, iy + 0.33, "порог", ha="center", va="center", fontsize=8.5, color="0.3", zorder=3)
    ax.text(tx - 0.62, iy + 0.33, "хуже", ha="center", va="center", fontsize=8, color="0.45", style="italic", zorder=3)
    ax.text(tx + 0.62, iy + 0.33, "лучше", ha="center", va="center", fontsize=8, color="0.45", style="italic", zorder=3)
    for k, (x0, x1, color, label) in enumerate((
        (tx + 0.25, tx + 1.05, blue, "выполнено"),
        (tx - 1.0, tx - 0.25, red, "нарушено"),
        (tx - 0.45, tx + 0.5, yellow, "не определено"),
    )):
        yy = iy + ih - 0.95 - 0.72 * k
        ax.plot([x0, x1], [yy, yy], color=color, linewidth=3.2, solid_capstyle="butt", zorder=4)
        ax.plot([(x0 + x1) / 2], [yy], marker="o", color=color, markersize=7, zorder=5)
        ax.text(ix + iw - 0.12, yy + 0.27, label, ha="right", va="center", fontsize=8.8, color=color,
                fontweight="bold", zorder=4)
    arrow(L + W, 6.75, R, 6.75)

    # --- questions and outcomes
    box(L, 3.95, W, 1.35, "Доказано нарушение хотя бы одного требования\n(в том числе в одном центре)?", lw=1.8)
    box(L, 2.0, W, 1.35, "Остались требования,\nпо которым данных недостаточно?", lw=1.8)
    arrow(cx, 5.95, cx, 5.3)
    arrow(cx, 3.95, cx, 3.35, "нет", dx=0.42)
    arrow(cx, 2.0, cx, 1.4, "нет", dx=0.42)

    box(R, 3.95, RW, 1.35, "НЕПРИГОДНА", "отказ с указанием\nнарушенного требования",
        edge=red, face="#fbe9e9", lw=2.0, title_color=red)
    box(R, 2.0, RW, 1.35, "ДАННЫХ НЕДОСТАТОЧНО", "решение отложено,\nнабор данных продолжается",
        edge=yellow, face="#fbf3d6", lw=2.0, title_color="#9a7400")
    box(L, 0.1, W, 1.3, "ПРИГОДНА", "все требования доказанно выполнены:\nдопуск к заявленному сценарию",
        edge=blue, face="#e6eef6", lw=2.0, title_color=blue)
    arrow(L + W, 4.62, R, 4.62, "да", dy=0.25)
    arrow(L + W, 2.67, R, 2.67, "да", dy=0.25)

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
