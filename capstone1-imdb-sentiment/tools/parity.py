"""Compare local SavedModel inference with TF Serving REST predictions.

The gateway contract depends on the SavedModel accepting raw strings. This check
loads a sample of official-test reviews, runs the local SavedModel directly, and
sends the same strings to TF Serving. A small max-abs-difference proves the
exported graph and the served graph agree.

Usage:
    python tools/parity.py --url http://localhost:8501 --samples 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests
import tensorflow as tf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import preprocess as pp

ARTIFACTS = REPO / "artifacts"
MODELS = ("cnn-text", "bigru-text", "distilbert-text")


def _metadata(model_name: str) -> dict:
    return json.loads(
        (ARTIFACTS / model_name / "metadata.json").read_text(encoding="utf-8")
    )


def _tokenized(model_name: str, texts: list[str]) -> dict[str, np.ndarray]:
    from tokenizers import Tokenizer

    meta = _metadata(model_name)
    path = ARTIFACTS / model_name / meta.get("tokenizer_file", "tokenizer.json")
    encoded = Tokenizer.from_file(str(path)).encode_batch(texts)
    return {
        "token_ids": np.asarray([row.ids for row in encoded], dtype=np.int32),
        "padding_mask": np.asarray(
            [row.attention_mask for row in encoded], dtype=np.int32
        ),
    }


def local_predict(model_name: str, texts: list[str]) -> np.ndarray:
    model = tf.saved_model.load(str(ARTIFACTS / model_name / "1"))
    infer = model.signatures["serving_default"]
    if _metadata(model_name).get("input") == "tokens":
        inputs = _tokenized(model_name, texts)
        outputs = infer(
            token_ids=tf.constant(inputs["token_ids"]),
            padding_mask=tf.constant(inputs["padding_mask"]),
        )
    else:
        outputs = infer(text=tf.constant(texts))
    return list(outputs.values())[0].numpy()


def remote_predict(url: str, model_name: str, texts: list[str]) -> np.ndarray:
    if _metadata(model_name).get("input") == "tokens":
        inputs = _tokenized(model_name, texts)
        instances = [
            {"token_ids": ids.tolist(), "padding_mask": mask.tolist()}
            for ids, mask in zip(inputs["token_ids"], inputs["padding_mask"])
        ]
    else:
        instances = [{"text": text} for text in texts]
    response = requests.post(
        f"{url}/v1/models/{model_name}:predict",
        json={"instances": instances},
        timeout=60,
    )
    response.raise_for_status()
    body = response.json()
    return np.asarray(body.get("predictions", body.get("outputs")), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()

    df = pp.load_manifest()
    test = pp.test_split(df).sample(args.samples, random_state=42)
    texts = test["text"].tolist()

    report = {}
    for name in MODELS:
        if not (ARTIFACTS / name / "1").exists():
            continue
        local = local_predict(name, texts)
        remote = remote_predict(args.url, name, texts)
        if local.shape != remote.shape:
            raise SystemExit(f"{name}: shape mismatch {local.shape} vs {remote.shape}")
        diff = float(np.abs(local - remote).max())
        report[name] = {
            "samples": len(texts),
            "shape": list(local.shape),
            "max_abs_diff": round(diff, 8),
            "agree": bool(diff < 1e-5),
        }
        print(f"{name}: max_abs_diff={diff:.8f} agree={diff < 1e-5}")

    print(json.dumps(report, indent=2))
    if not all(row["agree"] for row in report.values()):
        raise SystemExit("SERVING-PARITY-FAILED")
    print("SERVING-PARITY-OK")


if __name__ == "__main__":
    main()
