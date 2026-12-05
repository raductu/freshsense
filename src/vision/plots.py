"""Figures for the CNN part of the blog (owner: Clara).

    python -m src.vision.plots            # uses real results/*.json when present
    python -m src.vision.plots --sample   # writes clearly watermarked SAMPLE figures

Figures (assets/figures/):
    cnn_confusion_matrix.png   confusion matrix of the best architecture
    cnn_training_curves.png    train/val accuracy per epoch (head + fine-tuning)
    cnn_arch_comparison.png    per-class F1, MobileNetV2 vs EfficientNetB0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import plot_style
from .config import ARCHS, parse_class

LABEL = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0"}


def short(c: str) -> str:
    food, fr = parse_class(c)
    return f"{'F' if fr == 'fresh' else 'S'}-{food}"


def load(results: Path, sample: bool):
    runs, hists = {}, {}
    for a in ARCHS:
        f = results / (f"sample/cnn_metrics_{a}.json" if sample else f"cnn_metrics_{a}.json")
        h = results / (f"sample/history_{a}.json" if sample else f"history_{a}.json")
        if f.exists():
            runs[a] = json.loads(f.read_text())
        if h.exists():
            hists[a] = json.loads(h.read_text())
    return runs, hists


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--fig-dir", default="assets/figures")
    args = ap.parse_args()
    runs, hists = load(Path(args.results_dir), args.sample)
    if not runs:
        raise SystemExit("No CNN results found. Train + evaluate first, or pass --sample.")
    plot_style.apply()
    fig_dir = Path(args.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    mark = (lambda ax: plot_style.watermark(ax)) if args.sample else (lambda ax: None)
    if not args.sample and any(r.get("data_kind") == "smoke" for r in runs.values()):
        mark = lambda ax: plot_style.watermark(ax, "SMOKE TEST - synthetic images")  # noqa: E731

    best = max(runs, key=lambda a: runs[a]["f1_macro"])
    r = runs[best]
    labels = [short(c) for c in r["class_names"]]

    # 1) confusion matrix (row-normalised colour, raw counts as text)
    cm = np.array(r["confusion_matrix"]); cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    ax.imshow(cmn, cmap=plot_style.SEQ_CMAP, vmin=0, vmax=1); ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                    color="white" if cmn[i, j] > 0.6 else plot_style.TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix - {LABEL[best]}\n(F = fresh, S = spoiled)")
    mark(ax); fig.savefig(fig_dir / "cnn_confusion_matrix.png"); plt.close(fig)

    # 2) training curves
    if hists:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for i, (a, h) in enumerate(hists.items()):
            ep = np.arange(1, len(h["accuracy"]) + 1)
            ax.plot(ep, h["accuracy"], color=plot_style.SERIES[i], ls="--", lw=1.5, label=f"{LABEL[a]} train")
            ax.plot(ep, h["val_accuracy"], color=plot_style.SERIES[i], label=f"{LABEL[a]} val")
            if h.get("head_epochs"):
                ax.axvline(h["head_epochs"] + 0.5, color=plot_style.TEXT_2, lw=0.8, ls=":")
        ax.set_xlabel("Epoch  (dotted line = start of fine-tuning)"); ax.set_ylabel("Accuracy")
        ax.legend(fontsize=6.5, loc="lower right"); ax.set_title("Training curves")
        mark(ax); fig.savefig(fig_dir / "cnn_training_curves.png"); plt.close(fig)

    # 3) per-class F1 comparison (dot plot: the differences are small, so no truncated bars)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(labels))
    for i, (a, rr) in enumerate(runs.items()):
        ax.plot(x + (i - (len(runs) - 1) / 2) * 0.18, [rr["per_class"][c]["f1"] for c in rr["class_names"]],
                "o", ms=6, color=plot_style.SERIES[i], label=LABEL[a], mec="white", mew=1)
    lo = min(rr["per_class"][c]["f1"] for rr in runs.values() for c in rr["class_names"])
    ax.set_ylim(max(0, lo - 0.03), 1.0)
    ax.set_xticks(x, labels, rotation=30, ha="right"); ax.set_ylabel("F1-score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    ax.set_title("Per-class F1 by architecture")
    mark(ax); fig.savefig(fig_dir / "cnn_arch_comparison.png"); plt.close(fig)
    print(f"CNN figures written to {fig_dir} (best = {best})")


if __name__ == "__main__":
    main()
