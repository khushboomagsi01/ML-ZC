"""Assert that README numbers and links match the artifacts on disk.

Guards against the usual drift: a retrained model updates metadata.json but the
README keeps the old score, or a figure is renamed and the link breaks.

Usage:
    python tools/check_readme.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import preprocess as pp

README = REPO / "README.md"
ARTIFACTS = REPO / "artifacts"
ORDER = ["tfidf-lr", "tfidf-svc", "cnn-text", "bigru-text", "use-head", "distilbert-text"]


def main() -> None:
    text = README.read_text(encoding="utf-8")
    checks: list[tuple[str, bool]] = []

    def check(label: str, ok: bool) -> None:
        checks.append((label, bool(ok)))

    check("md5 pinned", pp.ARCHIVE_MD5 in text)
    check("review count", "50,000" in text)
    check("train/test counts", "25,000" in text)
    check("classes listed", all(cls in text for cls in pp.CLASSES))
    check("k8s evidence", (REPO / "docs" / "k8s_evidence.txt").exists())

    for name in ORDER:
        meta_path = ARTIFACTS / name / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check(f"{name} config", f"`{name}`" in text)
        if isinstance(meta.get("val_accuracy"), (int, float)):
            check(f"{name} val acc", f"{meta['val_accuracy']:.4f}" in text)
            check(f"{name} val macro-F1", f"{meta['val_macro_f1']:.4f}" in text)
        state_path = ARTIFACTS / "cv" / f"{name}.json"
        if state_path.exists():
            summary = json.loads(state_path.read_text(encoding="utf-8")).get("summary")
            if summary:
                check(
                    f"{name} CV mean/std",
                    f"{summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f}" in text,
                )

    report_path = ARTIFACTS / "test_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for name, row in report.items():
            if isinstance(row.get("accuracy"), (int, float)):
                check(f"{name} test acc", f"{row['accuracy']:.4f}" in text)
                check(f"{name} test macro-F1", f"{row['macro_f1']:.4f}" in text)

    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if re.match(r"https?://", target):
            continue
        check(f"figure {target}", (README.parent / target).is_file())

    failed = [label for label, ok in checks if not ok]
    for label, ok in checks:
        if not ok:
            print(f"MISSING: {label}")
    if failed:
        raise SystemExit(f"README-CHECK-FAILED {len(failed)}/{len(checks)}")
    print(f"README-OK {len(checks)}/{len(checks)}")


if __name__ == "__main__":
    main()
