"""The two charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sql_truth.core.config import FIGURES_DIR
from sql_truth.modules.methods.service import (
    AGREEMENT,
    CHECKLIST,
    COMBINED,
    CONFIDENCE,
    MAIN_METHODS,
)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOURS = {CONFIDENCE: "#257de0", AGREEMENT: "#f47230", CHECKLIST: "#00b894", COMBINED: INK}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)
FIRST_SHOWN = 0.1  # with fewer answers the error rate jumps with every single question


def _save(figure, name: str) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    figure.savefig(FIGURES_DIR / name, dpi=160)
    plt.close(figure)


def plot_error_curves(curves: dict[str, pd.DataFrame], name: str) -> None:
    """One panel per run: error rate among the answers given, against the share answered."""
    figure, axes = plt.subplots(
        1, len(curves), figsize=(5.6 * len(curves) + 1.6, 4.4), sharey=True, squeeze=False
    )
    highest = max(curve[CONFIDENCE].iloc[-1] for curve in curves.values())
    for axis, (title, curve) in zip(axes[0], curves.items(), strict=True):
        shown = curve[curve["share_answered"] >= FIRST_SHOWN]
        overall = curve[CONFIDENCE].iloc[-1]
        axis.axhline(100 * overall, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        axis.annotate(
            f"Answer everything: {overall:.0%} wrong",
            (10, 100 * overall),
            xytext=(0, 5),
            textcoords="offset points",
            color=MUTED,
        )
        for method in MAIN_METHODS:
            x, y = 100 * shown["share_answered"], 100 * shown[method]
            axis.plot(x, y, color=COLOURS[method], lw=2, label=method)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Share of answers given, most trusted first (%)")
        axis.set_xlim(10, 100)
        axis.set_ylim(0, min(100, 130 * highest))
        axis.grid(axis="y", color=GRID, lw=1)
        axis.set_axisbelow(True)
    axes[0][0].set_ylabel("Wrong among the answers given (%)")
    axes[0][0].legend(frameon=False, loc="lower right")
    figure.tight_layout()
    _save(figure, name)


def plot_error_sizes(sizes: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 2.9))
    labels = [size.capitalize() for size in sizes["size"]][::-1]
    counts, shares = sizes["count"][::-1], sizes["share"][::-1]
    bars = axis.barh(labels, counts, height=0.56, color="#257de0")
    texts = [f"{count} ({share:.0%})" for count, share in zip(counts, shares, strict=True)]
    axis.bar_label(bars, texts, padding=4, color=INK)
    axis.set_xlim(0, counts.max() * 1.18)
    axis.set_xlabel(f"Silent errors with a numeric answer ({counts.sum()} in total)")
    axis.grid(axis="x", color=GRID, lw=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    _save(figure, "error_sizes.png")
