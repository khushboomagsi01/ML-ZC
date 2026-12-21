"""Cache frozen Universal Sentence Encoder embeddings for the transfer model.

The USE head is an offline comparison model, so its embeddings are computed once
and stored as ``artifacts/use_embeddings.npz``. The encoder can run on GPU when
one is visible; the cache itself is device-independent.

Usage:
    python tools/extract_use_embeddings.py
    python tools/extract_use_embeddings.py --device gpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import features
import preprocess as pp

ARTIFACTS = REPO / "artifacts"
OUT = ARTIFACTS / "use_embeddings.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    import tensorflow as tf
    import train as T

    T.configure_runtime(args.device, mixed_precision=False)

    df = pp.load_manifest()
    texts = df["text"].tolist()
    names = df["review_id"].tolist()
    print(f"embedding {len(texts)} reviews with USE")

    model = features.load_use_module()
    started = time.time()
    batches = []
    for start in range(0, len(texts), args.batch_size):
        batch = tf.constant(texts[start : start + args.batch_size])
        batches.append(model(batch).numpy())
        if start % (args.batch_size * 20) == 0:
            print(f"  {start}/{len(texts)}")
    embeddings = np.concatenate(batches).astype(np.float32)
    seconds = time.time() - started

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, names=np.asarray(names), embeddings=embeddings)
    print(
        f"USE-OK {embeddings.shape} -> {OUT} "
        f"({OUT.stat().st_size / 1e6:.1f} MB, {seconds:.1f}s)"
    )


if __name__ == "__main__":
    main()
