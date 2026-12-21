"""Single source of truth for the IMDB manifest, splits and text contract.

The Stanford archive is downloaded by ``data/download_data.py``; this module
turns the extracted ``aclImdb`` tree into one CSV and assigns deterministic
cross-validation folds. It is deliberately TensorFlow-free so the gateway image
stays small and the text contract cannot drift between training and serving.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

REPO = Path(__file__).resolve().parent
RAW = REPO / "data" / "raw"
DATASET = RAW / "aclImdb"
PROCESSED = REPO / "data" / "processed"
MANIFEST = PROCESSED / "reviews.csv"
DUPLICATES = PROCESSED / "duplicates.json"
ARCHIVE = RAW / "aclImdb_v1.tar.gz"

ARCHIVE_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
ARCHIVE_MD5 = "7c2ac02c03563afcf9b574c7e56c153a"

CLASSES = ["negative", "positive"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
NUM_FOLDS = 5
DEV_VAL_FOLD = 0
SEED = 42

MAX_TOKENS = 20_000
SEQUENCE_LENGTH = 256

TRAIN_PER_CLASS = 12_500
TEST_PER_CLASS = 12_500

REQUIRED_COLUMNS = {"split", "label", "text", "review_id"}


def normalise_text(text: str) -> str:
    """Lowercase, unescape HTML and collapse whitespace - for hashing only."""
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip().lower()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalise_text(text).encode("utf-8")).hexdigest()


def build_manifest(force: bool = False) -> "pd.DataFrame":
    """Scan the extracted archive and write data/processed/reviews.csv."""
    import pandas as pd

    if MANIFEST.exists() and not force:
        return pd.read_csv(MANIFEST)

    if not DATASET.is_dir():
        raise FileNotFoundError(
            f"{DATASET} not found - run `make data` (or python data/download_data.py) first"
        )

    rows = []
    for split in ("train", "test"):
        for label, folder_name in (("negative", "neg"), ("positive", "pos")):
            folder = DATASET / split / folder_name
            files = sorted(folder.glob("*.txt"))
            expected = TRAIN_PER_CLASS if split == "train" else TEST_PER_CLASS
            if len(files) != expected:
                raise ValueError(
                    f"{folder}: expected {expected} files, found {len(files)}"
                )
            for path in files:
                rows.append(
                    {
                        "split": split,
                        "label": CLASS_TO_IDX[label],
                        "text": path.read_text(encoding="utf-8", errors="replace"),
                        "review_id": f"{split}/{label}/{path.stem}",
                    }
                )

    df = pd.DataFrame(rows)
    df["text_hash"] = [text_hash(t) for t in df["text"]]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)

    test_hashes = list(df.loc[df["split"] == "test", "text_hash"])
    duplicates = df.loc[
        (df["split"] == "train") & df["text_hash"].isin(test_hashes), "review_id"
    ].tolist()
    DUPLICATES.write_text(
        json.dumps({"train_rows_matching_test": len(duplicates), "review_ids": duplicates}, indent=2)
    )
    return df


def _assign_folds(df: "pd.DataFrame") -> "pd.DataFrame":
    from sklearn.model_selection import StratifiedKFold

    df = df.copy()
    df["cv_fold"] = -1
    train_mask = df["split"] == "train"
    train = df.loc[train_mask]
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(len(train), -1, dtype=int)
    for fold, (_, val_idx) in enumerate(skf.split(train["text"], train["label"])):
        folds[val_idx] = fold
    df.loc[train_mask, "cv_fold"] = folds
    return df


def load_manifest(drop_duplicates: bool = True) -> "pd.DataFrame":
    """Load the manifest, drop train/test duplicates and assign CV folds."""
    import pandas as pd

    if not MANIFEST.exists():
        build_manifest()
    df = pd.read_csv(MANIFEST)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{MANIFEST} is missing columns: {sorted(missing)}")

    if "text_hash" not in df.columns:
        df["text_hash"] = [text_hash(t) for t in df["text"]]

    if drop_duplicates:
        test_hashes = list(df.loc[df["split"] == "test", "text_hash"])
        duplicate_mask = (df["split"] == "train") & df["text_hash"].isin(test_hashes)
        df = df.loc[~duplicate_mask].copy()

    df["label"] = df["label"].astype("int64")
    df = _assign_folds(df)
    df["n_words"] = df["text"].str.split().str.len().astype("int32")
    df["n_chars"] = df["text"].str.len().astype("int32")
    return df


def split_dev(df: "pd.DataFrame") -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Development split: four CV folds train, fold 0 validation."""
    train_pool = df.loc[df["split"] == "train"]
    train = train_pool.loc[train_pool["cv_fold"] != DEV_VAL_FOLD].copy()
    val = train_pool.loc[train_pool["cv_fold"] == DEV_VAL_FOLD].copy()
    return train, val


def split_cv(df: "pd.DataFrame", fold: int) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """One fold of the 5-fold CV over the official train split."""
    if fold not in range(NUM_FOLDS):
        raise ValueError(f"fold must be 0..{NUM_FOLDS - 1}, got {fold}")
    train_pool = df.loc[df["split"] == "train"]
    train = train_pool.loc[train_pool["cv_fold"] != fold].copy()
    val = train_pool.loc[train_pool["cv_fold"] == fold].copy()
    return train, val


def test_split(df: "pd.DataFrame") -> "pd.DataFrame":
    return df.loc[df["split"] == "test"].copy()


def validate_manifest(df: "pd.DataFrame") -> dict:
    """Assert the published shape of the raw 50,000-review manifest."""
    counts = df.groupby(["split", "label"]).size().to_dict()
    expected = {
        ("train", 0): TRAIN_PER_CLASS,
        ("train", 1): TRAIN_PER_CLASS,
        ("test", 0): TEST_PER_CLASS,
        ("test", 1): TEST_PER_CLASS,
    }
    if counts != expected:
        raise ValueError(f"split/class counts differ from the published dataset: {counts}")
    if len(df) != 50_000:
        raise ValueError(f"expected 50,000 rows, got {len(df)}")
    if (df["text"].str.len() == 0).any():
        raise ValueError("empty review text found")
    return {
        "rows": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "class_counts": {CLASSES[i]: int(df[df["label"] == i].shape[0]) for i in range(2)},
        "train_rows_matching_test": int(
            json.loads(DUPLICATES.read_text())["train_rows_matching_test"]
            if DUPLICATES.exists()
            else 0
        ),
    }


def summarize(df: "pd.DataFrame") -> dict:
    """Descriptive summary used by the download script and the EDA notebook."""
    train = df.loc[df["split"] == "train"]
    test = df.loc[df["split"] == "test"]
    duplicate_info = (
        json.loads(DUPLICATES.read_text()) if DUPLICATES.exists() else {"train_rows_matching_test": 0}
    )
    return {
        "rows": int(len(df)),
        "train": int(len(train)),
        "test": int(len(test)),
        "classes": CLASSES,
        "class_counts": {
            "train": train["label"].value_counts().sort_index().to_dict(),
            "test": test["label"].value_counts().sort_index().to_dict(),
        },
        "words": {
            "train_min": int(train["n_words"].min()),
            "train_median": float(train["n_words"].median()),
            "train_mean": round(float(train["n_words"].mean()), 1),
            "train_max": int(train["n_words"].max()),
            "test_median": float(test["n_words"].median()),
        },
        "duplicates": duplicate_info,
    }
