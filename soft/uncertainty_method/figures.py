"""Figures for the revised manuscript. Replication 0 is the first locked seed, not a selected draw."""

from __future__ import annotations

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


def write_figures(payload: dict, figure_payload: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _flow(directory / "figure_1_method_flow.png")
    _reliability_figure(figure_payload, directory / "figure_2_reliability.png")
    _error_figure(figure_payload, directory / "figure_3_error_and_risk_coverage.png")
    _conformal_figure(figure_payload, directory / "figure_4_conformal_centers.png")
    _status_figure(payload, directory / "figure_s1_protocol_statuses.png")


def _flow(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.4, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    width, height = 3.5, 1.45
    boxes = [
        (0.25, 6.1, "Заблокированное решение,\nкалибровка и тест"),
        (4.25, 6.1, "Паспорт задачи\nи пороги"),
        (8.25, 6.1, "Оценки и заданные\nинтервалы"),
        (1.15, 3.45, "Локальные статусы:\nпровал не компенсируется"),
        (7.35, 3.45, "Нет обязательного выхода\n→ «неопределённо»"),
        (4.15, 0.85, "Δ_U: провал → «не соответствует»;\nиначе незакрыто → «неопределённо»;\nиначе «соответствует»"),
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), width, height, fill=False, linewidth=1.2))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8)
    arrows = (
        ((3.75, 6.82), (4.25, 6.82)),
        ((7.75, 6.82), (8.25, 6.82)),
        ((9.2, 6.1), (3.5, 4.9)),
        ((10.0, 6.1), (8.7, 4.9)),
        ((2.9, 3.45), (5.2, 2.3)),
        ((9.1, 3.45), (6.6, 2.3)),
    )
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->"})
    fig.tight_layout()
    fig.savefig(path, dpi=150)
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
