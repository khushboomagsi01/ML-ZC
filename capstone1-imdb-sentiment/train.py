"""Train one IMDB sentiment config and export it for TF Serving.

Protocol: the official 25,000-review test split is never touched here. Models
are developed on 20,000 train reviews with 5,000 held out (fold 0), and
``tools/cv.py`` reports 5-fold CV over the full 25,000-review train split.

GPU support: TensorFlow uses a visible GPU automatically. ``--device gpu`` makes
a missing GPU an error, ``--mixed-precision`` enables float16 compute on GPU,
and ``--device cpu`` hides GPUs for a reproducible CPU run. The core models also
train on CPU, so the GPU is optional.

Usage:
    python train.py --config cnn-text --epochs 6
    python train.py --config bigru-text --device gpu --mixed-precision
    python train.py --config tfidf-lr
    python train.py --config use-head          # needs the USE cache first
    python train.py --config distilbert-text --device gpu   # KerasHub + GPU
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import features
import preprocess as pp

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SEED = 42

CONFIGS = {
    "tfidf-lr": {
        "kind": "tfidf",
        "epochs": 0,
        "batch_size": 0,
        "servable": False,
    },
    "tfidf-svc": {
        "kind": "tfidf-svc",
        "epochs": 0,
        "batch_size": 0,
        "servable": False,
    },
    "cnn-text": {
        "kind": "cnn",
        "epochs": 6,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "dropout": 0.4,
        "embedding_dim": 128,
        "servable": True,
    },
    "bigru-text": {
        "kind": "bigru",
        "epochs": 6,
        "batch_size": 64,
        "learning_rate": 8e-4,
        "dropout": 0.3,
        "embedding_dim": 128,
        "servable": True,
    },
    "use-head": {
        "kind": "use",
        "epochs": 20,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "dropout": 0.3,
        "servable": False,
    },
    "distilbert-text": {
        "kind": "distilbert",
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 2e-5,
        "sequence_length": 256,
        "max_tokens": 30_522,
        "servable": True,
    },
}

DISTILBERT_PRESET = "hf://keras/distil_bert_base_en_uncased"


def configure_runtime(device: str = "auto", mixed_precision: bool = False) -> dict:
    """Configure visible devices and optional float16 policy; return audit info."""
    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        gpus = []
    elif device == "gpu" and not gpus:
        raise SystemExit(
            "GPU requested but TensorFlow sees none. Use the GPU container "
            "(`make train-gpu`) or install a CUDA-enabled TensorFlow build."
        )

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    policy = "float32"
    if mixed_precision:
        if gpus and device != "cpu":
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            policy = "mixed_float16"
        else:
            print("mixed precision requested without a visible GPU - staying float32")

    info = {
        "tensorflow": tf.__version__,
        "device": device,
        "gpus": [d.name for d in gpus],
        "mixed_precision": policy,
    }
    print(f"runtime: {json.dumps(info)}")
    return info


def make_dataset(df, training: bool, batch_size: int, seed: int) -> tf.data.Dataset:
    texts = tf.constant(df["text"].to_numpy(dtype=str))
    labels = tf.constant(df["label"].to_numpy(dtype=np.int64), tf.int64)
    ds = tf.data.Dataset.from_tensor_slices((texts, labels))
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_text_model(
    kind: str,
    vectorizer: tf.keras.layers.TextVectorization,
    dropout: float,
    embedding_dim: int,
) -> tf.keras.Model:
    text = tf.keras.Input(shape=(), dtype=tf.string, name="text")
    x = vectorizer(text)
    x = tf.keras.layers.Embedding(
        vectorizer.vocabulary_size(), embedding_dim, name="embedding"
    )(x)
    if kind == "cnn":
        x = tf.keras.layers.SpatialDropout1D(0.2)(x)
        x = tf.keras.layers.Conv1D(128, 5, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    elif kind == "bigru":
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(64, return_sequences=True)
        )(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    else:
        raise ValueError(f"unknown text model kind: {kind}")
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(len(pp.CLASSES), activation="softmax", name="probabilities")(x)
    return tf.keras.Model(text, out, name=f"{kind}-text")


def _metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    result: dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 5),
    }
    try:
        result["roc_auc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 5)
    except ValueError:
        result["roc_auc"] = None
    return result


def _base_metadata(
    config: str, cfg: dict, runtime: dict, params: int, epochs: int, seconds: float
) -> dict:
    return {
        "config": config,
        "kind": cfg["kind"],
        "servable": cfg["servable"],
        "classes": pp.CLASSES,
        "max_tokens": cfg.get("max_tokens", pp.MAX_TOKENS),
        "sequence_length": cfg.get("sequence_length", pp.SEQUENCE_LENGTH),
        "split": {
            "protocol": "5-fold CV on the official train split; fold 0 is dev validation",
            "val_fold": pp.DEV_VAL_FOLD,
            "num_folds": pp.NUM_FOLDS,
            "test": "official 25,000-review test split, touched only by test.py",
        },
        "params": params,
        "epochs": epochs,
        "seed": SEED,
        "runtime": runtime,
        "train_seconds": round(float(seconds), 1),
    }


def build_tfidf_model(kind: str) -> Pipeline:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    if kind == "tfidf":
        classifier = LogisticRegression(
            C=1.0, max_iter=2000, solver="liblinear", random_state=SEED
        )
    else:
        classifier = CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", max_iter=5000, random_state=SEED),
            cv=3,
            method="sigmoid",
        )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def train_tfidf(config: str, cfg: dict, train, val, runtime: dict) -> None:
    started = time.time()
    model = build_tfidf_model(cfg["kind"])
    model.fit(train["text"], train["label"])
    vectorizer = model.named_steps["tfidf"]
    seconds = time.time() - started

    probs = model.predict_proba(val["text"])
    metrics = _metrics(val["label"].to_numpy(), probs)
    out = ARTIFACTS / config
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")

    meta = _base_metadata(
        config, cfg, runtime, len(vectorizer.vocabulary_), 0, seconds
    )
    meta.update(
        {
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "num_features": len(vectorizer.vocabulary_),
            "note": "offline comparison model: sklearn pipeline, no SavedModel",
        }
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"ARTIFACT-OK {config} val_acc={metrics['accuracy']:.4f} val_macro_f1={metrics['macro_f1']:.4f}")


def train_keras(config: str, cfg: dict, train, val, epochs: int, runtime: dict) -> None:
    tf.keras.utils.set_random_seed(SEED)
    vectorizer = features.build_vectorizer(train["text"])
    model = build_text_model(
        cfg["kind"], vectorizer, cfg["dropout"], cfg["embedding_dim"]
    )
    train_ds = make_dataset(train, True, cfg["batch_size"], SEED)
    val_ds = make_dataset(val, False, cfg["batch_size"], SEED)

    steps = math.ceil(len(train) / cfg["batch_size"])
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        cfg["learning_rate"], steps * epochs, alpha=0.01
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(schedule),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    model.summary()

    out = ARTIFACTS / config
    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=2, restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    started = time.time()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )
    seconds = time.time() - started

    probs = model.predict(val_ds, verbose=0)
    metrics = _metrics(val["label"].to_numpy(), probs)
    version = out / "1"
    shutil.rmtree(version, ignore_errors=True)
    model.export(str(version))

    meta = _base_metadata(
        config, cfg, runtime, int(model.count_params()), len(history.history["loss"]), seconds
    )
    meta.update(
        {
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "vocab_size": int(vectorizer.vocabulary_size()),
            "embedding_dim": cfg["embedding_dim"],
        }
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"ARTIFACT-OK {config} val_acc={metrics['accuracy']:.4f} val_macro_f1={metrics['macro_f1']:.4f}")


def train_use(config: str, cfg: dict, train, val, epochs: int, runtime: dict) -> None:
    cache = ARTIFACTS / "use_embeddings.npz"
    if not cache.exists():
        raise SystemExit(f"{cache} missing - run python tools/extract_use_embeddings.py")

    data = np.load(cache, allow_pickle=True)
    lookup = {str(name): i for i, name in enumerate(data["names"])}
    embeddings = data["embeddings"]

    def matrix(df) -> np.ndarray:
        return np.stack([embeddings[lookup[name]] for name in df["review_id"]])

    x_train, y_train = matrix(train), train["label"].to_numpy()
    x_val, y_val = matrix(val), val["label"].to_numpy()

    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(x_train.shape[1],), name="use_embedding"),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(cfg["dropout"]),
            tf.keras.layers.Dense(len(pp.CLASSES), activation="softmax", name="probabilities"),
        ],
        name="use-head",
    )
    steps = math.ceil(len(train) / cfg["batch_size"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            tf.keras.optimizers.schedules.CosineDecay(
                cfg["learning_rate"], steps * epochs, alpha=0.01
            )
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    out = ARTIFACTS / config
    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    started = time.time()
    history = model.fit(
        x_train, y_train, batch_size=cfg["batch_size"], validation_data=(x_val, y_val),
        epochs=epochs, callbacks=callbacks,
    )
    seconds = time.time() - started

    probs = model.predict(x_val, batch_size=cfg["batch_size"], verbose=0)
    metrics = _metrics(y_val, probs)
    model.save(str(out / "head.keras"))
    meta = _base_metadata(
        config, cfg, runtime, int(model.count_params()), len(history.history["loss"]), seconds
    )
    meta.update(
        {
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "embedding_dim": int(x_train.shape[1]),
            "note": "offline comparison model: frozen USE embeddings, no SavedModel",
        }
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"ARTIFACT-OK {config} val_acc={metrics['accuracy']:.4f} val_macro_f1={metrics['macro_f1']:.4f}")


def train_distilbert(
    config: str, cfg: dict, train, val, epochs: int, runtime: dict
) -> None:
    """Fine-tune DistilBERT with KerasHub and export a token-id SavedModel.

    KerasHub's preprocessor stays in the training graph. ``model.export`` writes
    the classifier without the preprocessor, so the served signature expects
    ``token_ids`` and ``padding_mask``. We save a matching HF ``tokenizer.json``
    next to the SavedModel for the gateway and ``test.py``.
    """
    import keras_hub

    tf.keras.utils.set_random_seed(SEED)
    preprocessor = keras_hub.models.DistilBertPreprocessor.from_preset(
        DISTILBERT_PRESET, sequence_length=cfg["sequence_length"]
    )
    model = keras_hub.models.DistilBertTextClassifier.from_preset(
        DISTILBERT_PRESET,
        num_classes=len(pp.CLASSES),
        preprocessor=preprocessor,
        activation="softmax",
    )
    train_ds = make_dataset(train, True, cfg["batch_size"], SEED)
    val_ds = make_dataset(val, False, cfg["batch_size"], SEED)

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=cfg["learning_rate"], weight_decay=0.01, clipnorm=1.0
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    model.summary()

    out = ARTIFACTS / config
    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=1, restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    started = time.time()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )
    seconds = time.time() - started

    probs = model.predict(val_ds, verbose=0)
    metrics = _metrics(val["label"].to_numpy(), probs)
    version = out / "1"
    shutil.rmtree(version, ignore_errors=True)
    model.export(str(version))

    from tokenizers import BertWordPieceTokenizer

    preprocessor.tokenizer.save_assets(str(out))
    tokenizer = BertWordPieceTokenizer(
        str(out / "vocabulary.txt"), lowercase=True, strip_accents=False
    )
    tokenizer.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    tokenizer.enable_truncation(max_length=cfg["sequence_length"])
    tokenizer.enable_padding(
        pad_id=0, pad_token="[PAD]", length=cfg["sequence_length"]
    )
    tokenizer.save(str(out / "tokenizer.json"))

    meta = _base_metadata(
        config,
        cfg,
        runtime,
        int(model.count_params()),
        len(history.history["loss"]),
        seconds,
    )
    meta.update(
        {
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "vocab_size": int(preprocessor.tokenizer.vocabulary_size()),
            "pretrained": DISTILBERT_PRESET,
            "input": "tokens",
            "tokenizer": "distilbert-wordpiece",
            "tokenizer_file": "tokenizer.json",
        }
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(
        f"ARTIFACT-OK {config} val_acc={metrics['accuracy']:.4f} "
        f"val_macro_f1={metrics['macro_f1']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="cnn-text", choices=sorted(CONFIGS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument(
        "--mixed-precision", action="store_true", help="float16 compute on GPU only"
    )
    args = parser.parse_args()

    cfg = dict(CONFIGS[args.config])
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.sequence_length is not None:
        cfg["sequence_length"] = args.sequence_length
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]

    df = pp.load_manifest()
    train, val = pp.split_dev(df)
    print(
        f"{args.config}: {len(train)} train / {len(val)} val reviews, "
        f"{epochs} epochs, batch {cfg['batch_size']}"
    )

    runtime = configure_runtime(args.device, args.mixed_precision)

    if cfg["kind"] in {"tfidf", "tfidf-svc"}:
        train_tfidf(args.config, cfg, train, val, runtime)
    elif cfg["kind"] == "use":
        train_use(args.config, cfg, train, val, epochs, runtime)
    elif cfg["kind"] == "distilbert":
        train_distilbert(args.config, cfg, train, val, epochs, runtime)
    else:
        train_keras(args.config, cfg, train, val, epochs, runtime)


if __name__ == "__main__":
    main()
