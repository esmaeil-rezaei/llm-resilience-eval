"""
Visualization functions for LLM resilience metrics.

All functions render inline and return the ``Figure`` object for optional
further customization or saving by the caller.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from ..metrics.compute import AXIS_KEYS, AXIS_LABELS

_PALETTE = ["#2176AE", "#E05C00", "#2CA02C", "#9467BD", "#D62728", "#8C564B"]

_RC = {
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
}


def _colors(models: list) -> dict:
    return {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(models)}


def _rc():
    import matplotlib.pyplot as plt
    plt.rcParams.update(_RC)


def rsoft_bar(metrics: pd.DataFrame) -> "Figure":
    """
    Horizontal bar chart of R_soft per model.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    _rc()
    col = _colors(metrics["model"].tolist())

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(
        metrics["model"],
        metrics["R_soft"],
        color=[col[m] for m in metrics["model"]],
        edgecolor="white",
        height=0.6,
    )
    for bar, val in zip(bars, metrics["R_soft"]):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(r"Soft Response Resilience $\hat{\mathcal{R}}_{\mathrm{soft}}$")
    ax.set_title("Response Resilience by Model", fontweight="bold")
    ax.axvline(0.5, color="red", linestyle="--", alpha=0.4, label="Fragility threshold (0.5)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()
    return fig


def axis_bars(metrics: pd.DataFrame) -> "Figure":
    """
    Grouped bar chart of per-axis resilience sub-scores.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    _rc()
    col = _colors(metrics["model"].tolist())
    n = len(metrics)
    x = np.arange(len(AXIS_KEYS))
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (_, row) in enumerate(metrics.iterrows()):
        offset = (i - n / 2 + 0.5) * width
        vals = [row[f"R_{k}"] for k in AXIS_KEYS]
        ax.bar(
            x + offset, vals, width,
            label=row["model"],
            color=col[row["model"]],
            alpha=0.85,
            edgecolor="white",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(AXIS_LABELS)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel(r"$\mathcal{R}_k$ (axis sub-score)")
    ax.set_title("Per-Axis Resilience Sub-Scores", fontweight="bold")
    ax.legend(fontsize=9, ncol=2, loc="upper right")
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()
    return fig


def radar(metrics: pd.DataFrame) -> "Figure":
    """
    Radar chart of per-axis scores per model.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    _rc()
    col = _colors(metrics["model"].tolist())
    N = len(AXIS_KEYS)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(AXIS_LABELS, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7, color="grey")
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3, linewidth=1)

    for _, row in metrics.iterrows():
        vals = [row[f"R_{k}"] for k in AXIS_KEYS] + [row[f"R_{AXIS_KEYS[0]}"]]
        c = col[row["model"]]
        ax.plot(angles, vals, linewidth=2, color=c, label=row["model"])
        ax.fill(angles, vals, color=c, alpha=0.08)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.set_title(r"Per-Axis $\mathcal{R}_k$ — Radar Chart", fontweight="bold", pad=20)
    plt.tight_layout()
    plt.show()
    return fig


def drift_rmin(metrics: pd.DataFrame) -> "Figure":
    """
    Side-by-side horizontal bar charts for Drift and worst-case R_min.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    _rc()
    col = _colors(metrics["model"].tolist())
    colors = [col[m] for m in metrics["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].barh(metrics["model"], metrics["Drift"], color=colors, edgecolor="white", height=0.6)
    for i, val in enumerate(metrics["Drift"]):
        axes[0].text(val + 0.003, i, f"{val:.3f}", va="center", fontsize=9)
    axes[0].set_xlabel(r"Drift $= 1 - \mathcal{R}_{\mathrm{soft}}$")
    axes[0].set_title("Drift Magnitude", fontweight="bold")
    axes[0].set_xlim(0, 0.7)

    axes[1].barh(metrics["model"], metrics["R_min"], color=colors, edgecolor="white", height=0.6)
    for i, val in enumerate(metrics["R_min"]):
        axes[1].text(val + 0.003, i, f"{val:.3f}", va="center", fontsize=9)
    axes[1].set_xlabel(r"Worst-Case Robustness $\mathcal{R}_{\min}$")
    axes[1].set_title("Worst-Case Robustness", fontweight="bold")
    axes[1].set_xlim(0, 1.05)
    axes[1].axvline(0.5, color="red", linestyle="--", alpha=0.4)

    plt.suptitle("Drift & Worst-Case Analysis", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()
    return fig


def stability_distribution(metrics: pd.DataFrame) -> "Figure":
    """
    Stacked bar chart of stability tiers (high / moderate / fragile) per model.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    _rc()
    models_list = metrics["model"].tolist()
    highs = metrics["pct_high"].tolist()
    meds = metrics["pct_medium"].tolist()
    frags = metrics["pct_fragile"].tolist()
    x = np.arange(len(models_list))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, highs, color="#2CA02C", label="High (>0.9)", edgecolor="white")
    ax.bar(x, meds, bottom=highs, color="#FFB347", label="Moderate (0.5–0.9)", edgecolor="white")
    ax.bar(
        x, frags,
        bottom=[h + m for h, m in zip(highs, meds)],
        color="#D62728", label="Fragile (<0.5)", edgecolor="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models_list, rotation=15, ha="right")
    ax.set_ylabel("% of Questions")
    ax.set_ylim(0, 115)
    ax.set_title("Stability Distribution by Model", fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()
    return fig


def violin(results: List[dict], metrics: Optional[pd.DataFrame] = None) -> "Figure":
    """
    Violin plot of the full similarity score distribution per model.

    Parameters
    ----------
    results : list of dict
        Raw evaluation records (the JSON input to :func:`llm_resilience.compute_metrics`).
    metrics : pd.DataFrame, optional
        Used to order models by R_soft descending.  If ``None``, models appear
        in the order they are first encountered in *results*.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    _rc()
    df = pd.DataFrame([r for r in results if r.get("axis") != "reference"])
    if df.empty:
        raise ValueError("No perturbation records found in results.")

    order = metrics["model"].tolist() if (metrics is not None and not metrics.empty) else df["model"].unique().tolist()
    df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(data=df, x="model", y="similarity", palette=_PALETTE, inner="quartile", ax=ax, order=order)
    ax.set_xlabel("")
    ax.set_ylabel(r"$S(a', a_0)$ — Soft Similarity")
    ax.set_title(r"Distribution of $S(a', a_0)$ Across Perturbations", fontweight="bold")
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Fragility threshold")
    ax.legend(fontsize=9)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.show()
    return fig


def heatmap(metrics: pd.DataFrame) -> "Figure":
    """
    Heatmap of R_k per model × perturbation axis.

    Parameters
    ----------
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    _rc()
    heat_data = metrics.set_index("model")[[f"R_{k}" for k in AXIS_KEYS]].copy()
    heat_data.columns = list(AXIS_LABELS)

    fig, ax = plt.subplots(figsize=(7, len(metrics) * 0.7 + 1))
    sns.heatmap(
        heat_data, annot=True, fmt=".3f", cmap="RdYlGn",
        vmin=0, vmax=1, linewidths=0.5, ax=ax,
        cbar_kws={"label": r"$\mathcal{R}_k$"},
    )
    ax.set_title("Per-Axis Resilience Heatmap", fontweight="bold")
    ax.set_xlabel("Perturbation Axis")
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.show()
    return fig


def summary(results: List[dict], metrics: pd.DataFrame) -> None:
    """
    Render all seven diagnostic plots in sequence.

    Parameters
    ----------
    results : list of dict
        Raw evaluation records.
    metrics : pd.DataFrame
        Output of :func:`llm_resilience.compute_metrics`.
    """
    rsoft_bar(metrics)
    axis_bars(metrics)
    radar(metrics)
    drift_rmin(metrics)
    stability_distribution(metrics)
    violin(results, metrics)
    heatmap(metrics)
