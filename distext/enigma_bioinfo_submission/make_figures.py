"""Generate journal figures with laboratory/batch labels from existing Monte Carlo summaries."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
SRC = Path("/Users/edwfa/Downloads/Diss_AI/soft/article_uncertainty_results")
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
    }
)


def load_rows() -> dict[str, dict[str, float]]:
    with (SRC / "table_4_simulation_results.csv").open(newline="") as handle:
        return {row["scenario"]: {k: float(v) for k, v in row.items() if k != "scenario"} for row in csv.DictReader(handle)}


def rounded(ax, xy, w, h, text, fc="#e8eef5"):
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.0, edgecolor="#1f3b5b", facecolor=fc)
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=7.5)


def figure_flow() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rounded(ax, (0.03, 0.62), 0.22, 0.28, "Locked classifier $M^{(v)}$\nrole $t$\npassports $\\mathcal{U},\\mathcal{R}_U$")
    rounded(ax, (0.30, 0.62), 0.22, 0.28, "Independent $D_{cal}$\nfrozen $D_{test}$\nsample $\\pi_i$, batch $b_i$")
    rounded(ax, (0.57, 0.62), 0.18, 0.28, "Interval protocol\nWilson / BCa\nclustered BCa")
    rounded(ax, (0.80, 0.62), 0.17, 0.28, "Statuses $S_j$\n$Q_U$, $\\Delta_U$\nlimitations $\\mathcal{L}_U$")
    rounded(ax, (0.08, 0.12), 0.20, 0.32, "Calibration\nBrier, slope, ECE", fc="#f7f1e3")
    rounded(ax, (0.32, 0.12), 0.20, 0.32, "Error detection\nand no-call\n$AUC_{error}$, $Risk(\\tau)$", fc="#f7f1e3")
    rounded(ax, (0.56, 0.12), 0.20, 0.32, "Domain coverage\nlab / batch / gene", fc="#f7f1e3")
    rounded(ax, (0.80, 0.12), 0.17, 0.32, "Ready$_U$\nlock, GT, batch,\nreference", fc="#f7f1e3")
    for x0, x1 in ((0.25, 0.30), (0.52, 0.57), (0.75, 0.80)):
        ax.add_patch(FancyArrowPatch((x0, 0.76), (x1, 0.76), arrowstyle="->", mutation_scale=10, color="#1f3b5b"))
    ax.annotate("", xy=(0.50, 0.44), xytext=(0.50, 0.62), arrowprops=dict(arrowstyle="->", color="#1f3b5b"))
    fig.tight_layout()
    fig.savefig(FIG / "figure_1_protocol.png", bbox_inches="tight")
    plt.close(fig)


def figure_calibration(rows: dict[str, dict[str, float]]) -> None:
    labels = ["Calibrated", "Overconfident", "Underconfident"]
    keys = ["calibrated_informative", "overconfident_informative", "underconfident_informative"]
    acc = [rows[k]["accuracy_mean"] for k in keys]
    brier = [rows[k]["brier_mean"] for k in keys]
    slope = [rows[k]["calibration_slope_mean"] for k in keys]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axes[0].bar(labels, acc, color="#4c6f8c")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Accuracy")
    axes[1].bar(labels, brier, color="#c47b3a")
    axes[1].axhline(0.20, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Brier score")
    axes[2].bar(labels, slope, color="#6b8f71")
    axes[2].axhline(0.75, color="black", linestyle="--", linewidth=0.8)
    axes[2].axhline(1.25, color="black", linestyle="--", linewidth=0.8)
    axes[2].set_title("Calibration slope")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(FIG / "figure_2_calibration.png", bbox_inches="tight")
    plt.close(fig)


def figure_error(rows: dict[str, dict[str, float]]) -> None:
    labels = ["Informative score", "Random score"]
    keys = ["calibrated_informative", "calibrated_random_uncertainty"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    axes[0].bar(labels, [rows[k]["error_auroc_mean"] for k in keys], color="#4c6f8c")
    axes[0].axhline(0.60, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylim(0, 1)
    axes[0].set_title(r"Error-detection AUROC")
    axes[1].bar(labels, [rows[k]["selective_risk_mean"] for k in keys], color="#c47b3a")
    axes[1].axhline(0.20, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylim(0, 0.4)
    axes[1].set_title("Selective risk among accepted calls")
    fig.tight_layout()
    fig.savefig(FIG / "figure_3_nocall.png", bbox_inches="tight")
    plt.close(fig)


def figure_domain(rows: dict[str, dict[str, float]]) -> None:
    row = rows["center_shift"]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    names = ["Global", "Major laboratory", "Minor laboratory"]
    vals = [row["global_conformal_coverage_mean"], row["center_a_coverage_mean"], row["center_b_coverage_mean"]]
    colors = ["#4c6f8c", "#6b8f71", "#b5533c"]
    ax.bar(names, vals, color=colors)
    ax.axhline(0.90, color="black", linestyle="--", linewidth=0.8, label="nominal $1-\\alpha=0.90$")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Conformal coverage")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "figure_4_domain_coverage.png", bbox_inches="tight")
    plt.close(fig)


def figure_decisions(rows: dict[str, dict[str, float]]) -> None:
    order = [
        ("calibrated_informative", "Calibrated"),
        ("overconfident_informative", "Overconfident"),
        ("underconfident_informative", "Underconfident"),
        ("calibrated_random_uncertainty", "Random score"),
        ("rare_positive_class", "Rare class"),
        ("center_shift", "Domain shift"),
        ("small_sample", "Small sample"),
    ]
    labels = [name for _, name in order]
    fail = [rows[k]["final_fail_rate"] for k, _ in order]
    inc = [rows[k]["final_inconclusive_rate"] for k, _ in order]
    pas = [rows[k]["final_pass_rate"] for k, _ in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.bar(labels, pas, color="#6b8f71", label="pass")
    ax.bar(labels, inc, bottom=pas, color="#d4b45a", label="inconclusive")
    ax.bar(labels, fail, bottom=[p + i for p, i in zip(pas, inc)], color="#b5533c", label="fail")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Decision rate")
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "figure_5_decisions.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_rows()
    figure_flow()
    figure_calibration(rows)
    figure_error(rows)
    figure_domain(rows)
    figure_decisions(rows)


if __name__ == "__main__":
    main()
