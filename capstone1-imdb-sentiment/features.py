"""TensorFlow text front-end shared by training and serving.

The ``TextVectorization`` layer is serialised *inside* every exported model, so
TF Serving receives raw review text and performs standardisation, vocabulary
lookup and padding itself. The gateway therefore forwards strings unchanged -
there is no separate tokenizer that can drift between training and serving.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

import preprocess as pp

USE_URL = "https://tfhub.dev/google/universal-sentence-encoder/4"


def build_vectorizer(
    train_texts,
    max_tokens: int = pp.MAX_TOKENS,
    sequence_length: int = pp.SEQUENCE_LENGTH,
) -> tf.keras.layers.TextVectorization:
    """Adapt a TextVectorization layer on training text only."""
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize="lower_and_strip_punctuation",
        split="whitespace",
        name="text_vectorization",
    )
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(train_texts, dtype=str)).batch(256)
    vectorizer.adapt(ds)
    return vectorizer


def tokenize(vectorizer: tf.keras.layers.TextVectorization, texts) -> np.ndarray:
    return vectorizer(np.asarray(texts, dtype=str)).numpy()


def load_use_module():
    """Load the frozen Universal Sentence Encoder as a TF Hub module.

    TensorFlow Hub is imported lazily so the CPU-only core roster does not need
    a network call or the optional dependency at import time. The module is
    called directly on a tensor batch; wrapping it in a Keras layer is avoided
    because tensorflow-hub 0.16 does not support Keras 3 symbolic tensors.
    """
    import tensorflow_hub as hub

    return hub.load(USE_URL)
