"""Rebuild the figure from aggregate counts only. No private inputs required."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
LABELS = {
    "nv": ("Melanocytic nevi", "Nævus mélanocytaires"),
    "mel": ("Melanoma", "Mélanome"),
    "bkl": ("Benign keratosis-like lesions", "Lésions de type kératose bénigne"),
    "bcc": ("Basal cell carcinoma", "Carcinome basocellulaire"),
    "akiec": ("Actinic keratoses / Bowen’s", "Kératoses actiniques / Bowen"),
    "vasc": ("Vascular lesions", "Lésions vasculaires"),
    "df": ("Dermatofibroma", "Dermatofibrome"),
}


def read_counts():
    with (ROOT / "confusion_matrix.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        labels = next(reader)[1:]
        rows = list(reader)
    if labels != [row[0] for row in rows] or labels != list(LABELS):
        raise ValueError("Class order must agree across axes and label names.")
    matrix = np.asarray([row[1:] for row in rows], dtype=int)
    if matrix.shape != (len(labels), len(labels)) or (matrix < 0).any():
        raise ValueError("Expected a square confusion matrix of nonnegative counts.")
    if not matrix.sum(axis=0).all() or not matrix.sum(axis=1).all():
        raise ValueError("This figure requires support and predictions for every class.")
    return matrix.diagonal(), matrix.sum(axis=1), matrix.sum(axis=0)


def render(output: Path, french: bool = False):
    correct, actual, predicted = read_counts()
    print(f"Accuracy: {correct.sum() / actual.sum():.2%}")
    print(f"Macro-F1: {np.mean(2 * correct / (actual + predicted)):.4f}")
    print(f"Balanced accuracy: {np.mean(correct / actual):.2%}")
    mel = list(LABELS).index("mel")
    ink, muted, teal, blue = "#142D46", "#475D70", "#007669", "#335FAD"
    fig = Figure(figsize=(12, 8), facecolor="white", dpi=150)

    def label(x, y, text, size, color=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            va="center",
            ha=align,
            weight="bold" if bold else "normal",
            family="DejaVu Sans",
        )

    def pct(number):
        value = f"{number:.1%}"
        return value.replace(".", ",").replace("%", " %") if french else value

    def count(number):
        value = f"{number:,}"
        return value.replace(",", " ") if french else value

    label(
        0.04, 0.94, "HAM10000    /    CNN MULTIMODAL" if french else "HAM10000    /    MULTIMODAL CNN", 12, teal, True
    )
    label(0.04, 0.866, "Rappel et précision par classe" if french else "Recall and precision by class", 25, bold=True)
    images = count(actual.sum())
    label(
        0.04,
        0.80,
        (
            f"Test interne sur {images} images de 1 121 lésions  •  Ajustement sur validation"
            if french
            else f"Internal test on {images} images of 1,121 lesions  •  Class scaling tuned on validation"
        ),
        13,
        muted,
    )
    label(0.04, 0.705, "Classe" if french else "Class", 13, bold=True)
    label(0.422, 0.705, "Images", 13, bold=True, align="right")
    for x, name, color in (
        (0.46, "Rappel" if french else "Recall", teal),
        (0.73, "Précision" if french else "Precision", blue),
    ):
        label(x, 0.705, name, 13, color, True)

    for i, key in enumerate(LABELS):
        y = 0.635 - i * 0.073
        label(0.04, y, LABELS[key][int(french)], 12.5, bold=key == "mel")
        label(0.422, y, count(actual[i]), 12.5, muted, align="right")
        for x, denominator, color in ((0.46, actual[i], teal), (0.73, predicted[i], blue)):
            value = correct[i] / denominator
            ax = fig.add_axes((x, y - 0.010, 0.153, 0.020))
            ax.barh(0, 1, color="#E5EDF2", height=1)
            ax.barh(0, value, color=color, height=1)
            ax.set(xlim=(0, 1), ylim=(-0.5, 0.5))
            ax.set_axis_off()
            label(x + 0.232, y, pct(value), 12, color, True, "right")

    for y in (0.672, 0.154):
        fig.add_artist(Line2D([0.04, 0.962], [y, y], transform=fig.transFigure, color="#CCD8DE", linewidth=1))
    hits, total = count(correct[mel]), count(predicted[mel])
    label(
        0.04,
        0.103,
        (
            f"Sur {total} images classées « mélanome », {hits} portaient cette étiquette."
            if french
            else f"Of {total} images predicted as melanoma, {hits} had that reference label."
        ),
        13,
        bold=True,
    )
    label(
        0.04,
        0.05,
        (
            "Une seule expérience, sans validation externe. Les classes rares ont peu d’exemples."
            if french
            else "One run without external validation. Estimates for rare classes rely on few images."
        ),
        11.5,
        muted,
    )
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fr", action="store_true", help="Render the French version.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.output or ROOT / ("performance_fr.png" if args.fr else "performance.png"), args.fr)
