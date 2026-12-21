"""Copy the small JSON metadata the gateway needs into its build context.

The SavedModels live in the TF Serving image; the gateway only needs the
per-model metadata to discover models and expose /metadata. Keeping the image
self-contained matters for Kubernetes (no bind mounts).

Usage:  python tools/sync_gateway_artifacts.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARTIFACTS = REPO / "artifacts"
TARGET = REPO / "gateway" / "artifacts"


def main() -> None:
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    models = sorted(p.parent.name for p in ARTIFACTS.glob("*/1"))
    if not models:
        raise SystemExit("no exported models found - run train.py first")
    for name in models:
        dest = TARGET / name
        dest.mkdir()
        meta_path = ARTIFACTS / name / "metadata.json"
        shutil.copy2(meta_path, dest / "metadata.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("input") == "tokens":
            tokenizer = meta.get("tokenizer_file", "tokenizer.json")
            shutil.copy2(ARTIFACTS / name / tokenizer, dest / tokenizer)
    print(f"synced {len(models)} model metadata files -> {TARGET.relative_to(REPO)}")


if __name__ == "__main__":
    main()
