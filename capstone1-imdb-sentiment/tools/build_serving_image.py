"""Build the TF Serving image with the trained models baked in.

Baked, not volume-mounted: TF Serving's loader hangs when the model base path
lives on a Windows bind mount (the WSL2 9P bridge). Copying the models into the
image also matches the Kubernetes deployment (`kind load`).

Usage:  python tools/build_serving_image.py [--tag imdb/tfserving:latest]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARTIFACTS = REPO / "artifacts"
MODEL_CONFIG = "imdb.config"

IGNORE_NAMES = {"metadata.json", "history.csv"}


def discover_models() -> list[str]:
    return sorted(p.parent.name for p in ARTIFACTS.glob("*/1"))


def write_config(models: list[str]) -> str:
    blocks = "\n".join(
        f"""  config {{
    name: "{name}"
    base_path: "/models/{name}"
    model_platform: "tensorflow"
  }}"""
        for name in models
    )
    return f"model_config_list {{\n{blocks}\n}}\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="imdb/tfserving:latest")
    args = parser.parse_args()

    models = discover_models()
    if not models:
        sys.exit("no exported models found - run train.py first")
    print("baking models:", ", ".join(models))

    with tempfile.TemporaryDirectory() as tmp:
        ctx = Path(tmp)
        for name in models:
            shutil.copytree(
                ARTIFACTS / name,
                ctx / name,
                ignore=shutil.ignore_patterns(*IGNORE_NAMES),
            )
        (ctx / MODEL_CONFIG).write_text(write_config(models))
        (ctx / "Dockerfile").write_text(
            "FROM tensorflow/serving:2.21.0\n"
            f"COPY {MODEL_CONFIG} /config/{MODEL_CONFIG}\n"
            + "".join(f"COPY {name} /models/{name}\n" for name in models)
        )
        subprocess.run(["docker", "build", "-t", args.tag, str(ctx)], check=True)
    print("SERVING-IMAGE-OK")


if __name__ == "__main__":
    main()
