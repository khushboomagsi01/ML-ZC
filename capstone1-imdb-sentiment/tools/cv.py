"""5-fold cross-validation over the official IMDB train split.

Protocol (capstone3-plan.md D3): for every fold, train on four folds and evaluate
on the held-out fold, then report mean +/- std accuracy, macro-F1 and ROC-AUC.
The official 25,000-review test split is never touched. A fixed epoch budget is
used (no early stopping on the held-out fold), so the fold is never used for
model selection. Results are written incrementally to artifacts/cv/<config>.json
so the runner resumes after an interruption.

Usage:
    python tools/cv.py --configs tfidf-lr,cnn-text,bigru-text
    python tools/cv.py --configs cnn-text --folds 0,1 --epochs 4
    python tools/cv.py --configs bigru-text --device gpu --mixed-precision
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import features
import preprocess as pp

ARTIFACTS = REPO / "artifacts"
OUT = ARTIFACTS / "cv"
SEED = 42
USE_CACHE = ARTIFACTS / "use_embeddings.npz"


def _metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    result: dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 5),
        "per_class_recall": {
            cls: round(float((y_pred[y_true == i] == i).mean()), 5)
            for i, cls in enumerate(pp.CLASSES)
        },
    }
    try:
        result["roc_auc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 5)
    except ValueError:
        result["roc_auc"] = None
    return result


def _load_state(name: str) -> dict:
    path = OUT / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"config": name, "folds": {}, "summary": None}


def _save_state(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{state['config']}.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )


def _summarize(state: dict) -> None:
    folds = list(state["folds"].values())
    if not folds:
        return
    acc = np.array([f["accuracy"] for f in folds])
    f1 = np.array([f["macro_f1"] for f in folds])
    auc = np.array([f["roc_auc"] for f in folds if f["roc_auc"] is not None])
    state["summary"] = {
        "folds": len(folds),
        "accuracy_mean": round(float(acc.mean()), 5),
        "accuracy_std": round(float(acc.std()), 5),
        "macro_f1_mean": round(float(f1.mean()), 5),
        "macro_f1_std": round(float(f1.std()), 5),
        "roc_auc_mean": round(float(auc.mean()), 5) if len(auc) else None,
        "roc_auc_std": round(float(auc.std()), 5) if len(auc) else None,
    }
    _save_state(state)
    s = state["summary"]
    print(
        f"CV-SUMMARY {state['config']}: acc {s['accuracy_mean']:.4f} +/- "
        f"{s['accuracy_std']:.4f}, macro-F1 {s['macro_f1_mean']:.4f} +/- "
        f"{s['macro_f1_std']:.4f} ({s['folds']} folds)"
    )


def _tfidf_fold(state: dict, df, fold: int, args, configs) -> None:
    import train as T

    cfg = configs[state["config"]]
    train, val = pp.split_cv(df, fold)
    model = T.build_tfidf_model(cfg["kind"])
    started = time.time()
    model.fit(train["text"], train["label"])
    seconds = time.time() - started
    probs = model.predict_proba(val["text"])
    result = _metrics(val["label"].to_numpy(), probs)
    result["train_seconds"] = round(seconds, 1)
    state["folds"][str(fold)] = result
    _save_state(state)
    print(f"  fold {fold}: acc {result['accuracy']:.4f} f1 {result['macro_f1']:.4f} ({seconds:.1f}s)")


def _keras_fold(state: dict, df, fold: int, args, configs) -> None:
    import tensorflow as tf
    import train as T

    cfg = configs[state["config"]]
    epochs = args.epochs or cfg["epochs"]
    train, val = pp.split_cv(df, fold)

    tf.keras.utils.set_random_seed(SEED + fold)
    vectorizer = features.build_vectorizer(train["text"])
    model = T.build_text_model(cfg["kind"], vectorizer, cfg["dropout"], cfg["embedding_dim"])
    train_ds = T.make_dataset(train, True, cfg["batch_size"], SEED + fold)
    val_ds = T.make_dataset(val, False, cfg["batch_size"], SEED + fold)

    steps = math.ceil(len(train) / cfg["batch_size"])
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        cfg["learning_rate"], steps * epochs, alpha=0.01
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(schedule),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    started = time.time()
    model.fit(train_ds, epochs=epochs, verbose=0)
    seconds = time.time() - started
    probs = model.predict(val_ds, verbose=0)
    result = _metrics(val["label"].to_numpy(), probs)
    result["epochs"] = epochs
    result["train_seconds"] = round(seconds, 1)
    state["folds"][str(fold)] = result
    _save_state(state)
    print(f"  fold {fold}: acc {result['accuracy']:.4f} f1 {result['macro_f1']:.4f} ({seconds:.1f}s)")


def _use_fold(state: dict, df, fold: int, args, configs) -> None:
    import tensorflow as tf
    import train as T

    cfg = configs[state["config"]]
    epochs = args.epochs or cfg["epochs"]
    data = np.load(USE_CACHE, allow_pickle=True)
    lookup = {str(name): i for i, name in enumerate(data["names"])}
    embeddings = data["embeddings"]

    train, val = pp.split_cv(df, fold)

    def matrix(part) -> np.ndarray:
        return np.stack([embeddings[lookup[name]] for name in part["review_id"]])

    x_train, y_train = matrix(train), train["label"].to_numpy()
    x_val, y_val = matrix(val), val["label"].to_numpy()

    tf.keras.utils.set_random_seed(SEED + fold)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(x_train.shape[1],)),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(cfg["dropout"]),
            tf.keras.layers.Dense(len(pp.CLASSES), activation="softmax"),
        ]
    )
    steps = math.ceil(len(train) / cfg["batch_size"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            tf.keras.optimizers.schedules.CosineDecay(
                cfg["learning_rate"], steps * epochs, alpha=0.01
            )
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    started = time.time()
    model.fit(x_train, y_train, batch_size=cfg["batch_size"], epochs=epochs, verbose=0)
    seconds = time.time() - started
    probs = model.predict(x_val, batch_size=cfg["batch_size"], verbose=0)
    result = _metrics(y_val, probs)
    result["epochs"] = epochs
    result["train_seconds"] = round(seconds, 1)
    state["folds"][str(fold)] = result
    _save_state(state)
    print(f"  fold {fold}: acc {result['accuracy']:.4f} f1 {result['macro_f1']:.4f} ({seconds:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="tfidf-lr,cnn-text,bigru-text")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--mixed-precision", action="store_true")
    args = parser.parse_args()

    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    df = pp.load_manifest()

    import train as T

    for name in names:
        if name not in T.CONFIGS:
            raise SystemExit(f"unknown config {name!r}; known: {sorted(T.CONFIGS)}")
        if name == "use-head" and not USE_CACHE.exists():
            raise SystemExit(f"{USE_CACHE} missing - run tools/extract_use_embeddings.py")

    T.configure_runtime(args.device, args.mixed_precision)

    for name in names:
        state = _load_state(name)
        todo = [f for f in folds if str(f) not in state["folds"]]
        print(f"{name}: {len(todo)} folds to run ({todo})")
        for fold in todo:
            kind = T.CONFIGS[name]["kind"]
            if kind in {"tfidf", "tfidf-svc"}:
                _tfidf_fold(state, df, fold, args, T.CONFIGS)
            elif kind == "use":
                _use_fold(state, df, fold, args, T.CONFIGS)
            else:
                _keras_fold(state, df, fold, args, T.CONFIGS)
        _summarize(state)


if __name__ == "__main__":
    main()
