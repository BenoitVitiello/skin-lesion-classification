"""Render the historical model-comparison figures used by this report."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "figures"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-dir", type=Path, required=True)
    parser.add_argument("--efficientnet-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics = {
        "CNN personnalisé": load(args.cnn_dir / "test_metrics.json"),
        "EfficientNetB0": load(args.efficientnet_dir / "test_metrics.json"),
    }
    colors = {"CNN personnalisé": "#2563EB", "EfficientNetB0": "#F97316"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    labels = [
        "Exactitude",
        "Macro-F1",
        "Balanced acc.",
        "Rappel classes\nmalignes",
        "Score pondéré\nsensibilité",
        "Macro-AUC OVR",
    ]
    keys = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "malignant_recall",
        "clinical_score",
        "macro_auc_ovr",
    ]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for offset, (name, payload) in zip((-width / 2, width / 2), metrics.items()):
        values = [float(payload[key]) for key in keys]
        bars = ax.bar(x + offset, values, width, label=name, color=colors[name])
        ax.bar_label(
            bars,
            labels=[f"{value:.3f}" for value in values],
            padding=3,
            fontsize=8,
        )
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score sur le split test")
    ax.set_xticks(x, labels)
    fig.suptitle(
        "Le CNN personnalisé domine les métriques orientées sensibilité",
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        "Résultats historiques — 1 seed, ancien protocole d'ensemble/calibration",
        ha="center",
        fontsize=9,
        color="#52525B",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "01_global_model_comparison")

    class_labels = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
    x = np.arange(len(class_labels))
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for offset, (name, payload) in zip((-width / 2, width / 2), metrics.items()):
        recalls = payload["per_class_recall"]
        values = [float(recalls[label]) for label in class_labels]
        bars = ax.bar(x + offset, values, width, label=name, color=colors[name])
        ax.bar_label(
            bars,
            labels=[f"{value:.2f}" for value in values],
            padding=3,
            fontsize=8,
        )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Rappel")
    ax.set_xticks(x, class_labels)
    fig.suptitle("Les classes rares restent le principal point faible", y=0.985)
    fig.text(
        0.5,
        0.935,
        "mel, bcc et akiec sont les classes malignes du score pondéré",
        ha="center",
        fontsize=9,
        color="#52525B",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "02_per_class_recall")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    for ax, (name, payload) in zip(axes, metrics.items()):
        raw = payload["raw_without_inference_scaling"]
        x_values = [float(raw["accuracy"]), float(payload["accuracy"])]
        y_values = [float(raw["malignant_recall"]), float(payload["malignant_recall"])]
        ax.plot(
            x_values,
            y_values,
            color=colors[name],
            linewidth=2.5,
            marker="o",
            markersize=8,
        )
        ax.annotate(
            "Brut",
            (x_values[0], y_values[0]),
            xytext=(7, 8),
            textcoords="offset points",
        )
        ax.annotate(
            "Ajusté",
            (x_values[1], y_values[1]),
            xytext=(7, -18),
            textcoords="offset points",
        )
        ax.set_title(name)
        ax.set_xlabel("Exactitude")
        ax.set_xlim(0.68, 0.81)
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Rappel moyen des classes malignes")
    fig.suptitle(
        "La pondération augmente la sensibilité au prix de l'exactitude",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.01,
        "Ce compromis a été optimisé sur validation ; les valeurs test restent historiques.",
        ha="center",
        fontsize=9,
        color="#52525B",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, "03_accuracy_sensitivity_tradeoff")


if __name__ == "__main__":
    main()
