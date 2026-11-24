"""English versions of the manuscript figures (for the MDPI submission).

Run from the repository root:
  PYTHONPATH=soft python3 -m uncertainty_method.figures_en
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uncertainty_method.figures import _arrow, _box, _edge_label, plt, rebuild_figure_payload
from uncertainty_method.figures_v2 import illustration_figure, replication_figure

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "soft" / "article_uncertainty_results"
OUT = RESULTS / "figures_en"


def flow_en(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 8.8))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 8.9)
    ax.axis("off")
    _box(ax, 0.2, 7.55, 3.5, 1.05, "Locked output,\ncalibration and test sets")
    _box(ax, 4.05, 7.55, 3.5, 1.05, "Specification: mandatory\ncomponents and margins")
    _box(ax, 7.9, 7.55, 3.5, 1.05, "95% interval\nfor every component")
    _box(
        ax, 1.9, 5.65, 7.8, 1.35,
        "Local aggregation over a prespecified list of centers:\n"
        "any violated center → component violated;\n"
        "otherwise any unresolved center → component unresolved.\n"
        "The pooled share does not compensate for a center.",
        fontsize=8.5,
    )
    _box(ax, 3.55, 4.25, 4.5, 0.95, "Is any mandatory component\nproven to be violated?")
    _box(ax, 0.15, 2.35, 3.35, 1.35, "FAIL\neven if data are not ready\nor another denominator is small", fill="0.86")
    _box(ax, 3.7, 2.45, 4.2, 1.15, "Is any component unresolved?\ninterval crosses the margin, small\ndenominator or missing output")
    _box(ax, 3.7, 0.25, 4.2, 1.35, "INCONCLUSIVE\nno proven violation,\nno conclusion either", fill="0.93")
    _box(ax, 8.2, 2.55, 3.2, 0.95, "All mandatory\nintervals met")
    _box(ax, 8.2, 0.25, 3.2, 1.35, "PASS\nnot a claim of\nclinical benefit", fill="0.80")
    _arrow(ax, (3.7, 8.07), (4.05, 8.07))
    _arrow(ax, (7.55, 8.07), (7.9, 8.07))
    _arrow(ax, (9.65, 7.55), (5.8, 7.0))
    _arrow(ax, (5.8, 5.65), (5.8, 5.2))
    _arrow(ax, (3.55, 4.7), (1.85, 3.7))
    _edge_label(ax, 2.35, 4.35, "yes")
    _arrow(ax, (5.8, 4.25), (5.8, 3.6))
    _edge_label(ax, 6.15, 3.9, "no")
    _arrow(ax, (5.8, 2.45), (5.8, 1.6))
    _edge_label(ax, 6.15, 1.95, "yes")
    _arrow(ax, (7.9, 3.02), (8.2, 3.02))
    _edge_label(ax, 8.05, 3.28, "no")
    _arrow(ax, (9.8, 2.55), (9.8, 1.6))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def conformal_centers_en(figure_payload: dict, path: Path) -> None:
    result = figure_payload["center_shift"]["result"]
    rows = result["centers"]
    labels = ["Pooled"] + [f"Center {'AB'[int(row['center'])]}" for row in rows]
    estimates = [result["global_conformal"]] + [row["estimate"] for row in rows]
    lows = [np.nan] + [row["ci_low"] for row in rows]
    highs = [np.nan] + [row["ci_high"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, estimates, color="0.75")
    yerr_low = [0 if not np.isfinite(lo) else e - lo for e, lo in zip(estimates, lows)]
    yerr_high = [0 if not np.isfinite(hi) else hi - e for e, hi in zip(estimates, highs)]
    ax.errorbar(x, estimates, yerr=[yerr_low, yerr_high], fmt="none", ecolor="black", capsize=3)
    ax.axhline(0.90, linestyle="--", color="0.3", linewidth=1, label="Nominal 0.90")
    ax.axhline(0.85, linestyle=":", color="0.2", linewidth=1, label="Margin 0.85")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Coverage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    flow_en(OUT / "figure1_flow.png")
    v2 = RESULTS / "screening_v2"
    protocol = json.loads((ROOT / "soft" / "screening_protocol_v2.json").read_text(encoding="utf-8"))
    illustration_figure(v2 / "illustration.json", protocol, OUT / "figure2_screening_illustration.png", lang="en")
    replication_figure(v2 / "summary.csv", OUT / "figure3_screening_replications.png", lang="en")
    payload = rebuild_figure_payload(RESULTS / "replication0.npz", RESULTS / "replication0_meta.json")
    conformal_centers_en(payload, OUT / "figure4_binary_centers.png")
    print("english figures written to", OUT)


if __name__ == "__main__":
    main()
