"""Render the README results figures from the artifacts.

All numbers come from metadata.json / test_report.json / artifacts/cv, so the
figures cannot drift from the code. Outputs to docs/figures/.

Usage:
    python tools/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import preprocess as pp

ARTIFACTS = REPO / "artifacts"
FIG = REPO / "docs" / "figures"
ORDER = ["tfidf-lr", "tfidf-svc", "cnn-text", "bigru-text", "use-head", "distilbert-text"]


def load() -> tuple[dict, dict, dict]:
    metas = {
        name: json.loads((ARTIFACTS / name / "metadata.json").read_text(encoding="utf-8"))
        for name in ORDER
        if (ARTIFACTS / name / "metadata.json").exists()
    }
    report_path = ARTIFACTS / "test_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    cv = {}
    cv_dir = ARTIFACTS / "cv"
    for path in sorted(cv_dir.glob("*.json")) if cv_dir.is_dir() else []:
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("summary"):
            cv[state["config"]] = state["summary"]
    return metas, report, cv


def comparison(metas: dict, report: dict, cv: dict) -> None:
    names = [n for n in ORDER if n in cv]
    if not names:
        return
    means = [cv[n]["macro_f1_mean"] for n in names]
    stds = [cv[n]["macro_f1_std"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color="#4c72b0", alpha=0.9)
    ax.bar_label(bars, fmt="%.3f", padding=8, fontsize=8)

    labelled = False
    for i, name in enumerate(names):
        if name in report and "macro_f1" in report[name]:
            ax.scatter(
                i,
                report[name]["macro_f1"],
                marker="D",
                color="#c44e52",
                zorder=3,
                label=None if labelled else "official test",
            )
            labelled = True
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.set_title("5-fold CV macro-F1 (mean +/- std) with official test marker")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def test_comparison(report: dict) -> None:
    names = [n for n in ORDER if n in report and "macro_f1" in report[n]]
    if not names:
        return
    values = [report[n]["macro_f1"] for n in names]
    colors = ["#55a868" if n == "distilbert-text" else "#4c72b0" for n in names]

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(names))
    bars = ax.bar(x, values, color=colors, alpha=0.9)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0.80, 0.92)
    ax.set_title("Official 25k test macro-F1 (all comparison models)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "test_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def confusions(report: dict) -> None:
    names = [n for n in ORDER if n in report and "confusion_matrix" in report[n]]
    if not names:
        return
    fig, axes = plt.subplots(
        1, len(names) + 1, figsize=(4.2 * len(names) + 0.8, 4.2),
        gridspec_kw={"width_ratios": [1] * len(names) + [0.05]},
    )
    panels, cax = axes[:-1], axes[-1]
    im = None
    for ax, name in zip(panels, names):
        matrix = np.asarray(report[name]["confusion_matrix"], dtype=float)
        normalised = matrix / matrix.sum(axis=1, keepdims=True)
        im = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(pp.CLASSES)))
        ax.set_yticks(range(len(pp.CLASSES)))
        ax.set_xticklabels(pp.CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(pp.CLASSES, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{name} (macro-F1 {report[name]['macro_f1']:.3f})")
        for i in range(len(pp.CLASSES)):
            for j in range(len(pp.CLASSES)):
                ax.text(
                    j,
                    i,
                    f"{normalised[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if normalised[i, j] > 0.5 else "black",
                )
    assert im is not None
    fig.colorbar(im, cax=cax, label="row-normalised (recall)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def training_curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, name in zip(axes, ("cnn-text", "bigru-text", "distilbert-text")):
        path = ARTIFACTS / name / "history.csv"
        if not path.exists():
            continue
        hist = pd.read_csv(path)
        epochs = (hist["epoch"] + 1).to_numpy()
        train_acc = hist["accuracy"].to_numpy()
        val_acc = hist["val_accuracy"].to_numpy()
        ax.plot(epochs, train_acc, label="train", color="#4c72b0")
        ax.plot(epochs, val_acc, label="val (fold 0)", color="#c44e52")
        best = int(val_acc.argmax())
        ax.scatter(epochs[best], val_acc[best], marker="*", s=120, color="#c44e52", zorder=3)
        ax.annotate(
            f"best {val_acc[best]:.3f}",
            (epochs[best], val_acc[best]),
            textcoords="offset points",
            xytext=(-10, 10),
            fontsize=8,
        )
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{name} (early stopping on val accuracy)")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    metas, report, cv = load()
    comparison(metas, report, cv)
    test_comparison(report)
    confusions(report)
    training_curves()
    print("FIGURES-OK", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
