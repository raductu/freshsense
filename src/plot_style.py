"""Shared matplotlib style for every FreshSense figure (print-friendly, IEEE column width)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical order (blue, orange, aqua, yellow) - fixed, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e4e4e4"
SEQ_CMAP = "Blues"  # single-hue sequential for confusion matrices

COL_WIDTH_IN = 3.5  # one IEEE column


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 220, "savefig.bbox": "tight",
        "font.family": "DejaVu Serif", "font.size": 8,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "axes.titlesize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def watermark(ax, text: str = "SAMPLE - illustrative values, not a real run") -> None:
    """Stamp a figure whose numbers are not from a real training run."""
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color="#ec4647", alpha=0.6, rotation=20, fontweight="bold", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ec4647", alpha=0.7))
