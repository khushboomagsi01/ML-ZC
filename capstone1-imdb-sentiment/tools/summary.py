"""Print the results tables used in the README straight from the artifacts.

Reads artifacts/<config>/metadata.json (validation numbers) and
artifacts/test_report.json (official test numbers written by test.py), so the
README cannot drift from what the code actually produced.

Usage:
    python tools/summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import preprocess as pp

ARTIFACTS = REPO / "artifacts"
ORDER = ["tfidf-lr", "tfidf-svc", "cnn-text", "bigru-text", "use-head", "distilbert-text"]


def load_metadata() -> dict[str, dict]:
    rows = {}
    for name in ORDER:
        path = ARTIFACTS / name / "metadata.json"
        if path.exists():
            rows[name] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def load_test_report() -> dict[str, dict]:
    path = ARTIFACTS / "test_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def params_label(meta: dict) -> str:
    if meta.get("params"):
        return f"{meta['params']:,}"
    if meta.get("num_features"):
        return f"{meta['num_features']:,} features"
    return "-"


def main() -> None:
    metas = load_metadata()
    report = load_test_report()

    print("| Config | Params | Val acc | Val macro-F1 | Val ROC-AUC | Test acc | Test macro-F1 | Test ROC-AUC |")
    print("|---|---|---|---|---|---|---|---|")
    for name, meta in metas.items():
        test = report.get(name, {})

        def fmt(row: dict, key: str) -> str:
            value = row.get(key)
            return f"{value:.4f}" if isinstance(value, (int, float)) else "-"

        print(
            f"| `{name}` | {params_label(meta)} | {fmt(meta, 'val_accuracy')} "
            f"| {fmt(meta, 'val_macro_f1')} | {fmt(meta, 'val_roc_auc')} "
            f"| {fmt(test, 'accuracy')} | {fmt(test, 'macro_f1')} | {fmt(test, 'roc_auc')} |"
        )

    cv = {}
    cv_dir = ARTIFACTS / "cv"
    paths = sorted(cv_dir.glob("*.json")) if cv_dir.is_dir() else []
    for path in paths:
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("summary"):
            cv[state["config"]] = state["summary"]
    if cv:
        print()
        print("| Config | CV folds | CV accuracy | CV macro-F1 | CV ROC-AUC |")
        print("|---|---|---|---|---|")
        for name, s in cv.items():
            auc = (
                f"{s['roc_auc_mean']:.4f} +/- {s['roc_auc_std']:.4f}"
                if s.get("roc_auc_mean") is not None
                else "-"
            )
            print(
                f"| `{name}` | {s['folds']} | {s['accuracy_mean']:.4f} +/- {s['accuracy_std']:.4f} "
                f"| {s['macro_f1_mean']:.4f} +/- {s['macro_f1_std']:.4f} | {auc} |"
            )

    print()
    print("| Class | " + " | ".join(f"`{n}` recall" for n in metas) + " |")
    print("|---|" + "---|" * len(metas))
    for i, cls in enumerate(pp.CLASSES):
        cells = []
        for name in metas:
            matrix = report.get(name, {}).get("confusion_matrix")
            if matrix is None:
                cells.append("-")
            else:
                total = sum(matrix[i])
                cells.append(f"{matrix[i][i] / total:.3f}" if total else "-")
        print(f"| {cls} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
