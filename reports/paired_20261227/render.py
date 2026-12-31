"""Check the published aggregates and regenerate both figures offline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
MODELS = {"custom_cnn": "Compact CNN", "efficientnetb0": "EfficientNetB0"}
DELTA = "paired_efficientnetb0_minus_custom_cnn"
METRICS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced accuracy",
    "malignant_class_recall": "Target recall¹",
}
SCORE = "val_tuned_sensitivity_weighted_score"
CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
INK, MUTED, GRID = "#142D46", "#475D70", "#DCE6EB"
TEAL, BLUE, ORANGE = "#00766D", "#385CAC", "#BA4B20"


def check_counts(summary, source):
    """Recompute the four point estimates from each aggregate confusion matrix."""
    counts = []
    comparison = summary["comparison"]
    target = [CLASSES.index(label) for label in summary["exact_recall_classes"]]
    for model in MODELS:
        with (source / f"{model}_matrix.csv").open(newline="", encoding="utf-8") as file:
            header, *rows = csv.reader(file)
        if header != ["actual", *CLASSES] or [row[0] for row in rows] != CLASSES:
            raise ValueError(f"{model}: unexpected matrix axes")
        matrix = np.array([row[1:] for row in rows], dtype=int)
        actual = matrix.sum(axis=1)
        if matrix.sum() != summary["n_images"] or (matrix < 0).any() or (actual == 0).any():
            raise ValueError(f"{model}: invalid counts")
        counts.append(actual)
        hits = matrix.diagonal()
        recall = hits / actual
        metrics = [
            hits.sum() / actual.sum(),
            np.mean(2 * hits / (actual + matrix.sum(axis=0))),
            recall.mean(),
            recall[target].mean(),
        ]
        for name, value in zip(METRICS, metrics, strict=True):
            np.testing.assert_allclose(value, comparison[model][name]["estimate"], atol=1e-12, rtol=0)
        print(MODELS[model], dict(zip(METRICS, map(float, metrics), strict=True)))
    np.testing.assert_array_equal(*counts)
    hits = summary["correct_predictions"]
    if sum(hits.values()) != summary["n_images"]:
        raise ValueError("Inconsistent paired counts")
    for model in MODELS:
        fraction = (hits["both"] + hits[f"{model}_only"]) / summary["n_images"]
        np.testing.assert_allclose(fraction, comparison[model]["accuracy"]["estimate"])
    for name in METRICS:
        a, b = [comparison[model][name]["estimate"] for model in MODELS]
        np.testing.assert_allclose(b - a, comparison[DELTA][name]["estimate"], atol=1e-12, rtol=0)


def label(fig, x, y, text, size, color=INK, bold=False, align="left"):
    fig.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
             weight="bold" if bold else "normal", family="DejaVu Sans")


def comparison_figure(summary, output):
    values = summary["comparison"]
    fig = Figure(figsize=(12, 6), facecolor="white", dpi=150)
    label(fig, .04, .925, "HAM10000    /    INTERNAL TEST", 12, TEAL, True)
    label(fig, .04, .82, "Compact CNN and EfficientNetB0 on the same images", 22, bold=True)
    label(fig, .04, .727, f'{summary["n_images"]:,} images of {summary["n_lesions"]:,} lesions'
          '   •   Class adjustments fitted on validation   •   All scores on a 0–100 scale', 12.5, MUTED)

    label(fig, .04, .61, "Metric", 12, bold=True)
    label(fig, .323, .61, "CNN", 12, BLUE, True, "right")
    label(fig, .482, .61, "EfficientNetB0", 12, TEAL, True, "right")
    label(fig, .531, .61, "Difference in points  ·  95% interval", 12, bold=True)

    ax = fig.add_axes((.535, .174, .267, .39))
    ax.set_ylim(-.5, 3.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=10.5)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.axvline(0, color=MUTED, lw=1.2)
    for i, (name, title) in enumerate(METRICS.items()):
        y = .174 + (3.5 - i) * .39 / 4
        label(fig, .04, y, title, 13)
        for model, x, color in zip(MODELS, (.323, .482), (BLUE, TEAL), strict=True):
            label(fig, x, y, f'{100 * values[model][name]["estimate"]:.1f}', 13, color, True, "right")
        delta = values[DELTA][name]
        lo, point, hi = [100 * delta[k] for k in ("lower", "estimate", "upper")]
        ax.plot([lo, hi], [3 - i] * 2, color=INK, lw=2.3, solid_capstyle="round")
        ax.scatter(point, 3 - i, s=80, color=TEAL if point > 0 else BLUE, edgecolors="white", zorder=3)
        label(fig, .962, y, f"{point:+.1f}", 14, INK, True, "right")
    ax.margins(x=.08)
    label(fig, .04, .064, "¹ Mean exact recall for mel, bcc and akiec. Positive differences favor EfficientNetB0."
          " One training seed per model.", 11, MUTED)
    fig.savefig(output)


def learning_figure(output, source):
    with (source / "learning_curves.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    fig = Figure(figsize=(12, 8), facecolor="white", dpi=150)
    label(fig, .04, .944, "HAM10000    /    TRAINING", 12, TEAL, True)
    label(fig, .04, .873, "Learning curves over 30 epochs", 23, bold=True)
    label(fig, .04, .81, "Training loss", 12, BLUE, True)
    label(fig, .21, .81, "Validation loss", 12, TEAL, True)
    label(fig, .40, .81, "●   Three checkpoints selected on validation", 12, ORANGE, True)
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(left=.095, right=.965, bottom=.16, top=.707, hspace=.23, wspace=.105)
    for j, (model, name) in enumerate(MODELS.items()):
        epochs = [row for row in rows if row["model"] == model]
        x = np.array([int(row["epoch"]) for row in epochs])
        np.testing.assert_array_equal(x, np.arange(1, 31))
        loss, val_loss, score = np.array([[row[k] for row in epochs] for k in ("loss", "val_loss", SCORE)], float)
        if not np.isfinite([loss, val_loss, score]).all():
            raise ValueError(f"{name}: missing or invalid values")
        top = np.argsort(-score, kind="stable")[:3]
        print(name, "selected epochs", x[top])
        upper, lower = axes[:, j]
        upper.set_title(name, loc="left", weight="bold", color=INK, fontsize=15, pad=12)
        upper.plot(x, loss, ".-", lw=2, color=BLUE)
        upper.plot(x, val_loss, ".-", lw=2, color=TEAL)
        lower.plot(x, score, ".-", lw=2, color=TEAL)
        lower.scatter(x[top], score[top], s=62, color=ORANGE, edgecolors="white", zorder=4)
        lower.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        lower.set_xlabel("Epoch", fontsize=11, color=MUTED)
        for ax in (upper, lower):
            ax.set(xticks=[1, 5, 10, 15, 20, 25, 30], xlim=(.5, 30.5))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=.9)
            ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10)
            ax.spines[:].set_visible(False)
            if j:
                ax.axvspan(.5, 5.5, color="#EEF2F6", zorder=-1)
    # Set each shared scale only after both curves have contributed their extrema.
    for row in axes:
        row[0].set_ylim(0, 1.12 * max(ax.dataLim.ymax for ax in row))
    axes[0, 0].set_ylabel("Cross-entropy loss", color=INK, fontsize=11)
    axes[1, 0].set_ylabel("Validation selection score", color=INK, fontsize=11)
    label(fig, .04, .044, "Shading marks the five epochs with a frozen ImageNet backbone."
          " Each dot represents one completed epoch.", 11, MUTED)
    fig.savefig(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.input_dir
    output.mkdir(exist_ok=True, parents=True)
    summary = json.loads((args.input_dir / "paired_comparison.json").read_text(encoding="utf-8"))
    check_counts(summary, args.input_dir)
    comparison_figure(summary, output / "comparison.png")
    learning_figure(output / "learning_curves.png", args.input_dir)


if __name__ == "__main__":
    main()
