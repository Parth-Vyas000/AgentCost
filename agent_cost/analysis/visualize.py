"""
Visualization module — generates publication-quality figures.

All functions accept pre-aggregated data and write PNG files to *output_dir*.
Designed to work without a display (uses Agg backend).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# Shared style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
FIGSIZE = (8, 5)
DPI = 150


def plot_pareto_frontier(
    summaries: list[dict[str, Any]],
    frontier: list[dict[str, Any]],
    output_dir: str | Path = "outputs/figures",
    filename: str = "pareto_frontier.png",
) -> Path:
    """
    Scatter all configs with the Pareto frontier line highlighted.

    Returns the path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # All points
    for s in summaries:
        label = f"{s['architecture']}/{s['model']}"
        ax.scatter(
            s["mean_cost"],
            s["mean_accuracy"],
            s=80,
            zorder=3,
        )
        ax.annotate(
            label,
            (s["mean_cost"], s["mean_accuracy"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )

    # Frontier line
    if frontier:
        fx = [f["mean_cost"] for f in frontier]
        fy = [f["mean_accuracy"] for f in frontier]
        ax.plot(fx, fy, "r--o", linewidth=1.5, markersize=6, label="Pareto Frontier", zorder=4)

    ax.set_xlabel("Mean Cost per Task ($)")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("Cost – Accuracy Pareto Frontier")
    ax.legend(loc="lower right")
    fig.tight_layout()

    path = output_dir / filename
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_accuracy_heatmap(
    summaries: list[dict[str, Any]],
    output_dir: str | Path = "outputs/figures",
    filename: str = "accuracy_heatmap.png",
) -> Path:
    """
    Architecture × Model heatmap of mean accuracy.
    """
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(summaries)
    if df.empty:
        # Create an empty placeholder figure
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        path = output_dir / filename
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        return path

    pivot = df.pivot_table(
        index="architecture", columns="model", values="mean_accuracy", aggfunc="first"
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2%",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Accuracy by Architecture × Model")
    fig.tight_layout()

    path = output_dir / filename
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_variance_boxplots(
    runs: list[dict[str, Any]],
    output_dir: str | Path = "outputs/figures",
    filename: str = "variance_boxplots.png",
) -> Path:
    """
    Boxplot of per-run accuracy (0/1) grouped by architecture.
    """
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for r in runs:
        records.append(
            {
                "architecture": r.get("architecture", "?"),
                "model": r.get("model", "?"),
                "correct": 1 if r.get("eval_result", {}).get("correct") else 0,
                "cost": r.get("metrics", {}).get("cost", {}).get("total_cost", 0.0),
            }
        )
    df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if not df.empty:
        sns.boxplot(data=df, x="architecture", y="correct", ax=axes[0])
        axes[0].set_title("Accuracy Distribution by Architecture")
        axes[0].set_ylabel("Correct (0/1)")

        sns.boxplot(data=df, x="architecture", y="cost", ax=axes[1])
        axes[1].set_title("Cost Distribution by Architecture")
        axes[1].set_ylabel("Cost ($)")
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")

    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_cost_decomposition(
    summaries: list[dict[str, Any]],
    output_dir: str | Path = "outputs/figures",
    filename: str = "cost_decomposition.png",
) -> Path:
    """
    Stacked bar chart of mean cost per configuration.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = [f"{s['architecture']}\n{s['model']}" for s in summaries]
    costs = [s["mean_cost"] for s in summaries]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.bar(labels, costs, color=sns.color_palette("muted", len(labels)))
    ax.bar_label(bars, fmt="$%.4f", fontsize=8)
    ax.set_ylabel("Mean Cost per Task ($)")
    ax.set_title("Cost by Configuration")
    fig.tight_layout()

    path = output_dir / filename
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def generate_all_figures(
    runs: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    frontier: list[dict[str, Any]],
    output_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """Convenience — generate every standard figure and return their paths."""
    od = Path(output_dir)
    paths = [
        plot_pareto_frontier(summaries, frontier, od),
        plot_accuracy_heatmap(summaries, od),
        plot_variance_boxplots(runs, od),
        plot_cost_decomposition(summaries, od),
    ]
    return paths
