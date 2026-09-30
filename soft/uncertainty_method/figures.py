"""Figures for the revised manuscript. Replication 0 is the first locked seed, not a selected draw."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"

SCENARIO_LABELS = {
    "calibrated": "Калиброванный",
    "overconfident": "Переуверенный",
    "underconfident": "Недоуверенный",
    "random_score": "Случайный\nпоказатель",
    "rare_class": "Редкий\nкласс",
    "center_shift": "Сдвиг,\nсильный",
    "center_shift_moderate": "Сдвиг,\nумеренный",
    "small_sample": "Малая\nвыборка",
}
DECISION_LABELS = {
    "pass": "соответствует",
    "fail": "не соответствует",
    "inconclusive": "неопределённо",
}
CENTER_LABELS = {0: "Центр A", 1: "Центр B"}


def _reliability(y: np.ndarray, p_hat: np.ndarray, bins: int = 10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers, observed, counts = [], [], []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (p_hat >= left) & (p_hat < right if right < 1 else p_hat <= right)
        if np.any(mask):
            centers.append(float(p_hat[mask].mean()))
            observed.append(float(y[mask].mean()))
            counts.append(int(mask.sum()))
    return centers, observed, counts


def _roc(y: np.ndarray, score: np.ndarray):
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    n_pos = max(int(np.sum(y == 1)), 1)
    n_neg = max(int(np.sum(y == 0)), 1)
    return np.concatenate([[0.0], fps / n_neg]), np.concatenate([[0.0], tps / n_pos])


def _risk_coverage(error: np.ndarray, u: np.ndarray):
    order = np.argsort(u, kind="mergesort")
    ordered_error = error[order]
    n = ordered_error.size
    prefix = np.arange(1, n + 1)
    return prefix / n, np.cumsum(ordered_error) / prefix


def rebuild_figure_payload(arrays_path: Path, meta_path: Path) -> dict:
    arrays = np.load(arrays_path, allow_pickle=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    payload = {}
    for name, result in meta.items():
        payload[name] = {
            "y": arrays[f"{name}_y"],
            "p_hat": arrays[f"{name}_p_hat"],
            "u": arrays[f"{name}_u"],
            "y_hat": arrays[f"{name}_y_hat"],
            "center": arrays[f"{name}_center"],
            "u_cal": arrays[f"{name}_u_cal"],
            "result": result,
        }
    return payload


def write_screening_comparison(result_path: Path, path: Path) -> None:
    """Point and 95% interval for three screening systems on one latent sample."""
    payload = json.loads(Path(result_path).read_text(encoding="utf-8"))
    by_name = {item["system"]: item for item in payload["systems"]}
    order = ("calibrated", "overconfident", "random_score")
    labels = ("Калиброванная", "Переуверенная", "Случайный\nпоказатель")
    colors = ("#4c78a8", "#e45756", "#f58518")
    panels = (
        ("sensitivity", "Чувствительность", 0.80, None, (0.74, 1.0)),
        ("npv", "Прогностичность\nотрицательного результата", 0.95, None, (0.94, 1.005)),
        ("slope", "Наклон калибровки", None, (0.75, 1.25), (0.0, 1.45)),
        ("auc_miss", "AUC по пропускам", 0.60, None, (0.30, 1.0)),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    for ax, (metric, title, threshold, band, ylim) in zip(axes.ravel(), panels):
        span = ylim[1] - ylim[0]
        for index, (name, color) in enumerate(zip(order, colors)):
            point = by_name[name]["point_estimates"][metric]
            low, high = by_name[name]["interval_estimates"][metric]
            ax.errorbar(
                index,
                point,
                yerr=[[point - low], [high - point]],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=4,
                markersize=6,
                zorder=3,
            )
            low_text = f"{low:.3f}".replace(".", ",")
            high_text = f"{high:.3f}".replace(".", ",")
            if high - low < 0.08 * span:
                ax.text(
                    index + 0.16,
                    point,
                    f"{low_text}–{high_text}",
                    va="center",
                    ha="left",
                    fontsize=7,
                    color=color,
                    zorder=4,
                )
            else:
                ax.text(index + 0.14, high, high_text, va="bottom", ha="left", fontsize=7, color=color, zorder=4)
                ax.text(index + 0.14, low, low_text, va="top", ha="left", fontsize=7, color=color, zorder=4)
        if threshold is not None:
            ax.axhline(threshold, linestyle="--", color="0.35", linewidth=1, zorder=1)
        if band is not None:
            ax.axhspan(band[0], band[1], color="0.85", zorder=0)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlim(-0.45, 2.95)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_figures(payload: dict, figure_payload: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _flow(directory / "figure_1_method_flow.png")
    _reliability_figure(figure_payload, directory / "figure_2_reliability.png")
    _error_figure(figure_payload, directory / "figure_3_error_and_risk_coverage.png")
    _conformal_figure(figure_payload, directory / "figure_4_conformal_centers.png")
    _status_figure(payload, directory / "figure_s1_protocol_statuses.png")


def _box(ax, x, y, w, h, text, fill="0.97", fontsize=9):
    ax.add_patch(
        plt.Rectangle((x, y), w, h, fill=True, facecolor=fill, edgecolor="black", linewidth=1.15, zorder=2)
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def _arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.1}, zorder=1)


def _edge_label(ax, x, y, text):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        zorder=4,
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none"},
    )


def _flow(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 8.8))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 8.9)
    ax.axis("off")
    _box(ax, 0.2, 7.55, 3.5, 1.05, "Заблокированный результат,\nкалибровка и тест")
    _box(ax, 4.05, 7.55, 3.5, 1.05, "Паспорт: обязательные\nкомпоненты и пороги")
    _box(ax, 7.9, 7.55, 3.5, 1.05, "95% интервал\nкаждого компонента")
    _box(
        ax,
        1.9,
        5.65,
        7.8,
        1.35,
        "Локальная свёртка по центрам, если список закрыт:\n"
        "любой провал центра → провал компонента;\n"
        "иначе любой незакрытый центр → незакрытый компонент.\n"
        "Глобальная доля другой центр не компенсирует.",
        fontsize=8.5,
    )
    _box(ax, 3.55, 4.25, 4.5, 0.95, "Есть доказанный провал\nобязательного компонента?")
    _box(
        ax,
        0.15,
        2.35,
        3.35,
        1.35,
        "«не соответствует»\nдаже если данные не готовы\nили другой знаменатель мал",
        fill="0.86",
    )
    _box(
        ax,
        3.7,
        2.45,
        4.2,
        1.15,
        "Есть незакрытый компонент?\nинтервал, малый знаменатель\nили нет обязательного выхода",
    )
    _box(ax, 3.7, 0.25, 4.2, 1.35, "«неопределённо»\nпровала нет,\nзаключения тоже нет", fill="0.93")
    _box(ax, 8.2, 2.55, 3.2, 0.95, "Все обязательные\nинтервалы пройдены")
    _box(ax, 8.2, 0.25, 3.2, 1.35, "«соответствует»\nэто не клиническая польза", fill="0.80")
    _arrow(ax, (3.7, 8.07), (4.05, 8.07))
    _arrow(ax, (7.55, 8.07), (7.9, 8.07))
    _arrow(ax, (9.65, 7.55), (5.8, 7.0))
    _arrow(ax, (5.8, 5.65), (5.8, 5.2))
    _arrow(ax, (3.55, 4.7), (1.85, 3.7))
    _edge_label(ax, 2.35, 4.35, "да")
    _arrow(ax, (5.8, 4.25), (5.8, 3.6))
    _edge_label(ax, 6.15, 3.9, "нет")
    _arrow(ax, (5.8, 2.45), (5.8, 1.6))
    _edge_label(ax, 6.15, 1.95, "да")
    _arrow(ax, (7.9, 3.02), (8.2, 3.02))
    _edge_label(ax, 8.05, 3.28, "нет")
    _arrow(ax, (9.8, 2.55), (9.8, 1.6))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _reliability_figure(figure_payload: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True)
    titles = ("Калиброванный", "Переуверенный", "Недоуверенный")
    for ax, name, title in zip(axes, ("calibrated", "overconfident", "underconfident"), titles):
        item = figure_payload[name]
        centers, observed, _ = _reliability(item["y"], item["p_hat"])
        ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", linewidth=1)
        ax.plot(centers, observed, marker="o")
        ax.set_title(title)
        ax.set_xlabel("Средняя заявленная вероятность")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Наблюдаемая частота")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _error_figure(figure_payload: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for name, label in (("calibrated", "Информативный показатель"), ("random_score", "Случайный показатель")):
        item = figure_payload[name]
        error = (item["y_hat"] != item["y"]).astype(int)
        fpr, tpr = _roc(error, item["u"])
        coverage, risk = _risk_coverage(error, item["u"])
        axes[0].plot(fpr, tpr, label=label)
        axes[1].plot(coverage, risk, label=label)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="0.5", linewidth=1)
    axes[0].set_xlabel("Доля ложноположительных")
    axes[0].set_ylabel("Доля истинноположительных")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Селективное покрытие")
    axes[1].set_ylabel("Селективный риск")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _conformal_figure(figure_payload: dict, path: Path) -> None:
    rows = figure_payload["center_shift"]["result"]["centers"]
    labels = ["Глобально"] + [CENTER_LABELS.get(int(row["center"]), f"Центр {row['center']}") for row in rows]
    estimates = [figure_payload["center_shift"]["result"]["global_conformal"]] + [row["estimate"] for row in rows]
    lows = [np.nan] + [row["ci_low"] for row in rows]
    highs = [np.nan] + [row["ci_high"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, estimates, color="0.75")
    yerr_low = [0 if not np.isfinite(low) else est - low for est, low in zip(estimates, lows)]
    yerr_high = [0 if not np.isfinite(high) else high - est for est, high in zip(estimates, highs)]
    ax.errorbar(x, estimates, yerr=[yerr_low, yerr_high], fmt="none", ecolor="black", capsize=3)
    ax.axhline(0.90, linestyle="--", color="0.3", linewidth=1, label="Номинал 0,90")
    ax.axhline(0.85, linestyle=":", color="0.2", linewidth=1, label="Граница 0,85")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Покрытие")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _status_figure(payload: dict, path: Path) -> None:
    names = list(payload["scenarios"])
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    x = np.arange(len(names))
    width = 0.25
    for offset, status, color in ((-width, "pass", "#4c78a8"), (0, "fail", "#e45756"), (width, "inconclusive", "#f2cf5b")):
        values = [payload["scenarios"][name]["decisions"][status] for name in names]
        ax.bar(x + offset, values, width=width, label=DECISION_LABELS[status], color=color)
    ax.set_xticks(x, [SCENARIO_LABELS.get(name, name) for name in names], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Доля имитаций")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
