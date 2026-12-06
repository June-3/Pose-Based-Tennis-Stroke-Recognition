"""Regenerate every figure in the written report from saved results.

    uv run python scripts/make_report_figures.py

Reads only artefacts written by the experiments (no training):

    outputs/history_pose.json, history_pose_base.json, history_video.json
    results/results.json, results/ablation/summary.json

and writes print-ready PNGs (300 dpi, sized for a two-column paper) to
``report/figures/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from FinalProject import config  # noqa: E402
from FinalProject.utils import ensure_dir, read_json  # noqa: E402

FIG_DIR = PROJECT_ROOT / "report" / "figures"
COLUMN_IN = 3.45  # IEEE single-column width (inches)

#: Validated categorical slots (dataviz reference palette, light mode).
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

#: Short class labels for the confusion-matrix axes.
SHORT = {
    "backhand": "BH", "backhand2hands": "BH2", "backhand_slice": "BH-sl", "backhand_volley": "BH-vo",
    "flat_service": "Sv-flat", "forehand_flat": "FH-flat", "forehand_openstands": "FH-open",
    "forehand_slice": "FH-sl", "forehand_volley": "FH-vo", "kick_service": "Sv-kick",
    "slice_service": "Sv-sl", "smash": "Smash",
}


def _style():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "serif",
    })


def training_curves():
    """Fig. 1: train vs. val loss for Model A (base and mixup) and Model B.

    outputs:
        path of the written PNG
    """
    panels = [
        ("Model A, base recipe", read_json(config.OUTPUT_DIR / "history_pose_base.json"), None),
        ("Model A + mixup (final)", read_json(config.OUTPUT_DIR / "history_pose.json"), None),
        ("Model B (head | last block)", read_json(config.OUTPUT_DIR / "history_video.json"), config.VIDEO_TRAIN.head_epochs),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(2 * COLUMN_IN + 0.3, 1.55), sharey=True)
    for ax, (title, history, boundary) in zip(axes, panels):
        epochs = [row["epoch"] for row in history] if boundary is None else list(range(1, len(history) + 1))
        ax.plot(epochs, [row["train_loss"] for row in history], color=BLUE, label="train loss")
        ax.plot(epochs, [row["val_loss"] for row in history], color=ORANGE, label="val loss")
        best = int(np.argmax([row["val_macro_f1"] for row in history]))
        ax.plot(epochs[best], history[best]["val_loss"], "o", ms=3.5, color=ORANGE, mec="white", mew=0.8)
        if boundary is not None:
            ax.axvline(boundary + 0.5, color=MUTED, ls="--", lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(loc="upper right")
    fig.tight_layout(w_pad=0.6)
    path = FIG_DIR / "fig_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def ablation_bars():
    """Fig. 2: overfitting ablation, mean +/- std of val and test macro-F1 over 3 seeds.

    outputs:
        path of the written PNG
    """
    summary = read_json(PROJECT_ROOT / "results" / "ablation" / "summary.json")["summary"]
    labels = {"base": "base", "regularise": "dropout+WD", "label_smoothing": "label smooth.",
              "strong_augment": "strong aug.", "mixup": "mixup", "smaller_model": "smaller"}
    order = ["base", "regularise", "smaller_model", "strong_augment", "label_smoothing", "mixup"]
    rows = [next(e for e in summary if e["variant"] == name) for name in order]
    x = np.arange(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.65))
    for offset, key, color, label in [(-width / 2, "val_macro_f1", BLUE, "val macro-F1 (selects)"),
                                      (width / 2, "test_macro_f1", ORANGE, "test macro-F1")]:
        ax.bar(x + offset, [r[key] for r in rows], width * 0.92, yerr=[r[key + "_std"] for r in rows],
               color=color, label=label, error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": TEXT}, zorder=2)
    ax.set_xticks(x, [labels[r["variant"]] for r in rows], rotation=20, ha="right")
    ax.set_ylim(0.35, 0.74)
    ax.set_ylabel("macro-F1 (mean ± sd, 3 seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    path = FIG_DIR / "fig_ablation.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fusion_confusion():
    """Fig. 3: row-normalised test confusion matrix of the A+B fusion.

    outputs:
        path of the written PNG
    """
    matrix = np.array(read_json(PROJECT_ROOT / "results" / "results.json")["models"]["fusion"]["confusion_matrix"], float)
    norm = matrix / matrix.sum(axis=1, keepdims=True)
    names = [SHORT[name] for name in config.CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 3.0))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(12):
        for j in range(12):
            if matrix[i, j] > 0:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=5.5,
                        color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(12), names, rotation=60, ha="right")
    ax.set_yticks(range(12), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (24 clips per row)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "fig_confusion.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    _style()
    ensure_dir(FIG_DIR)
    for path in (training_curves(), ablation_bars(), fusion_confusion()):
        print("wrote", path.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
