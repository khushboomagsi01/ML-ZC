"""Re-evaluate exported models on the untouched official IMDB test split.

This is the independent path: servable models are loaded from their SavedModel
and sent raw review text, exactly like TF Serving (the TextVectorization layer
lives inside the graph). Offline models load their sklearn pipeline or frozen
USE head. If the exported artifact and the training-time evaluation disagree,
this script exposes it.

Usage:  python test.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

import preprocess as pp

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def artifacts() -> list[tuple[str, bool]]:
    """(config, is_servable) for every directory holding a metadata.json."""
    found = []
    for meta_path in sorted(ARTIFACTS.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        found.append((meta_path.parent.name, bool(meta.get("servable", True))))
    return found


def predict_saved_model(model_dir: Path, texts, batch_size: int = 64) -> np.ndarray:
    model = tf.saved_model.load(str(model_dir))
    infer = model.signatures["serving_default"]
    input_key = next(iter(infer.structured_input_signature[1]))
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = tf.constant(list(texts[start : start + batch_size]))
        outputs = infer(**{input_key: batch})
        batches.append(list(outputs.values())[0].numpy())
    return np.concatenate(batches)


def predict_tokenized(
    model_dir: Path, texts, tokenizer_path: Path, batch_size: int = 64
) -> np.ndarray:
    """Run a SavedModel whose serving signature is token_ids + padding_mask."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = tf.saved_model.load(str(model_dir))
    infer = model.signatures["serving_default"]
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer.encode_batch(list(texts[start : start + batch_size]))
        token_ids = np.asarray([row.ids for row in encoded], dtype=np.int32)
        padding_mask = np.asarray(
            [row.attention_mask for row in encoded], dtype=np.int32
        )
        outputs = infer(
            token_ids=tf.constant(token_ids),
            padding_mask=tf.constant(padding_mask),
        )
        batches.append(list(outputs.values())[0].numpy())
    return np.concatenate(batches)


def predict_tfidf(model_dir: Path, texts) -> np.ndarray:
    model = joblib.load(model_dir / "model.joblib")
    return model.predict_proba(list(texts))


def predict_use(model_dir: Path, review_ids) -> np.ndarray:
    cache = np.load(ARTIFACTS / "use_embeddings.npz", allow_pickle=True)
    embeddings = cache["embeddings"]
    lookup = {str(name): i for i, name in enumerate(cache["names"])}
    x = np.stack([embeddings[lookup[name]] for name in review_ids])
    model = tf.keras.models.load_model(str(model_dir / "head.keras"))
    return model.predict(x, batch_size=256, verbose=0)


def _metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    result = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 5),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    try:
        result["roc_auc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 5)
    except ValueError:
        result["roc_auc"] = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip",
        default="",
        help="comma-separated configs to keep from the existing test_report.json",
    )
    args = parser.parse_args()
    skip = {name.strip() for name in args.skip.split(",") if name.strip()}

    df = pp.load_manifest()
    test = pp.test_split(df)
    print(f"official test split: {len(test)} reviews")

    models = artifacts()
    if not models:
        raise SystemExit("no artifacts found - run train.py first")

    report_path = ARTIFACTS / "test_report.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {}
    )
    for name, servable in models:
        if name in skip:
            print(f"{name:12s} skipped (keeping existing report entry)")
            continue
        meta = json.loads((ARTIFACTS / name / "metadata.json").read_text(encoding="utf-8"))
        if servable and meta.get("input") == "tokens":
            tokenizer_path = ARTIFACTS / name / meta.get("tokenizer_file", "tokenizer.json")
            probs = predict_tokenized(
                ARTIFACTS / name / "1", test["text"].tolist(), tokenizer_path
            )
            mode = "servable-tokenized"
        elif servable:
            probs = predict_saved_model(ARTIFACTS / name / "1", test["text"].tolist())
            mode = "servable"
        elif (ARTIFACTS / name / "model.joblib").exists():
            probs = predict_tfidf(ARTIFACTS / name, test["text"].tolist())
            mode = "offline-sklearn"
        elif (ARTIFACTS / name / "head.keras").exists():
            probs = predict_use(ARTIFACTS / name, test["review_id"].tolist())
            mode = "offline-use"
        else:
            print(f"{name:12s} skipped (no SavedModel, model.joblib or head.keras)")
            continue

        metrics = _metrics(test["label"].to_numpy(), probs)
        report[name] = {"mode": mode, **metrics}
        print(
            f"{name:12s} ({mode}) test accuracy {metrics['accuracy']:.4f}  "
            f"macro-F1 {metrics['macro_f1']:.4f}  AUC {metrics['roc_auc']}"
        )

    report_path.write_text(json.dumps(report, indent=2))
    print("TEST-OK")


if __name__ == "__main__":
    main()
