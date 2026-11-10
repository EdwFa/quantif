"""Figures for the screening passport v2."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
from matplotlib.ticker import FuncFormatter  # noqa: E402

COMMA = FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", ","))

STATUS_COLOR = {"pass": "#4c78a8", "fail": "#e45756", "inconclusive": "#d9a400"}
STATUS_RU = {"pass": "соответствует", "fail": "не соответствует", "inconclusive": "неопределённо"}
SYSTEM_RU = {
    "calibrated": "Калибро-\nванная",
    "overconfident": "Переуве-\nренная",
    "random_score": "Случайный\nu",
    "risk_underestimate": "Занижен-\nный риск",
    "center_b_degraded": "Сдвиг\nв центре B",
}
ORDER = tuple(SYSTEM_RU)

LANG = {
    "ru": {
        "systems": SYSTEM_RU,
        "status": STATUS_RU,
        "panels": ("Чувствительность", "Прогностичность\nотрицательного результата", "Наклон калибровки",
                   "Калибровка в целом (intercept)", "AUC по пропускам", "Доля пропусков,\nвозвращённых врачу",
                   "Покрытие целевого класса,\nцентр A", "Покрытие целевого класса,\nцентр B"),
        "component": ("компонент: пройден", "компонент: провален", "компонент: незакрыт"),
        "passport": "паспорт",
        "share": "Доля имитаций",
        "decimal": ",",
    },
    "en": {
        "systems": {
            "calibrated": "Calibrated",
            "overconfident": "Over-\nconfident",
            "random_score": "Random\nu",
            "risk_underestimate": "Under-\nestimated risk",
            "center_b_degraded": "Shift in\ncenter B",
        },
        "status": {"pass": "pass", "fail": "fail", "inconclusive": "inconclusive"},
        "panels": ("Sensitivity", "Negative predictive value", "Calibration slope", "Calibration-in-the-large",
                   "AUC for misses", "Share of misses\nreturned to clinician", "Target-class coverage,\ncenter A",
                   "Target-class coverage,\ncenter B"),
        "component": ("component: met", "component: violated", "component: unresolved"),
        "passport": "specification",
        "share": "Share of replications",
        "decimal": ".",
    },
}


def _fmt(v: float, dec: str = ",") -> str:
    return f"{v:.3f}".replace(".", dec)


def _formatter(dec: str) -> FuncFormatter:
    return FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", dec))


def illustration_figure(illustration_path: Path, protocol: dict, path: Path, lang: str = "ru") -> None:
    L = LANG[lang]
    dec = L["decimal"]
    data = json.loads(illustration_path.read_text(encoding="utf-8"))["systems"]
    rules = protocol["delta_u"]
    q = protocol["quality_layer"]
    panels = [
        (L["panels"][0], "quality", "sensitivity", ("min", q["sensitivity_wilson_lower_min"])),
        (L["panels"][1], "quality", "npv", ("min", q["npv_wilson_lower_min"])),
        (L["panels"][2], "delta", "slope", ("range", rules["slope_range"])),
        (L["panels"][3], "delta", "citl", ("range", rules["citl_range"])),
        (L["panels"][4], "delta", "auc_miss", ("min", rules["auc_miss_lower_min"])),
        (L["panels"][5], "delta", "miss_return", ("min", rules["miss_return_lower_min"])),
        (L["panels"][6], "center", 0, ("min", rules["target_coverage_per_center_lower_min"])),
        (L["panels"][7], "center", 1, ("min", rules["target_coverage_per_center_lower_min"])),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4))
    for ax, (title, kind, key, (rule, value)) in zip(axes.ravel(), panels):
        for i, name in enumerate(ORDER):
            s = data[name]
            if kind == "center":
                row = s["target_centers"][key]
                est, lo, hi, status = row["estimate"], row["ci_low"], row["ci_high"], row["status"]
            else:
                comps = s["quality"] if kind == "quality" else s["delta_v2"]
                comp = next(c for c in comps if c["name"] == key)
                est, (lo, hi), status = comp["estimate"], comp["ci"], comp["status"]
            color = STATUS_COLOR[status]
            ax.errorbar(i, est, yerr=[[est - lo], [hi - est]], fmt="o", color=color, ecolor=color,
                        capsize=4, markersize=6, zorder=3)
            ax.text(i + 0.12, hi, _fmt(hi, dec), fontsize=6.5, color=color, va="bottom", ha="left")
            ax.text(i + 0.12, lo, _fmt(lo, dec), fontsize=6.5, color=color, va="top", ha="left")
        if rule == "min":
            ax.axhline(value, linestyle="--", color="0.35", linewidth=1, zorder=1)
        else:
            ax.axhspan(value[0], value[1], color="0.88", zorder=0)
        ax.set_xticks(range(len(ORDER)), [L["systems"][n] for n in ORDER], fontsize=7)
        ax.set_xlim(-0.5, len(ORDER) - 0.3)
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.margins(y=0.18)
        ax.yaxis.set_major_formatter(_formatter(dec))
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=lbl)
               for c, lbl in zip((STATUS_COLOR["pass"], STATUS_COLOR["fail"], STATUS_COLOR["inconclusive"]),
                                 L["component"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def replication_figure(summary_path: Path, path: Path, lang: str = "ru") -> None:
    L = LANG[lang]
    dec = L["decimal"]
    rows = {r["system"]: r for r in csv.DictReader(summary_path.open(encoding="utf-8"))}
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    labels, y = [], 0.0
    ticks = []
    for name in ORDER:
        r = rows[name]
        for version, key in (("v1", "decision_v1"), ("v2", "decision_v2")):
            left = 0.0
            for outcome in ("pass", "inconclusive", "fail"):
                share = float(r[f"{key}_{outcome}"])
                ax.barh(y, share, left=left, color=STATUS_COLOR[outcome], edgecolor="white", height=0.8)
                if share >= 0.06:
                    ax.text(left + share / 2, y, _fmt(share, dec), ha="center", va="center", fontsize=7.5, color="white")
                left += share
            ticks.append(y)
            labels.append(f"{L['systems'][name].replace('-' + chr(10), '').replace(chr(10), ' ')}, {L['passport']} {version}")
            y += 1.0
        y += 0.6
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(_formatter(dec))
    ax.set_xlabel(L["share"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_COLOR[o], label=L["status"][o])
               for o in ("pass", "inconclusive", "fail")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
