"""FastAPI gateway in front of TF Serving.

The gateway forwards raw review text unchanged. Each SavedModel contains its own
TextVectorization layer, so TF Serving performs standardisation, vocabulary
lookup and padding inside the graph - there is no separate tokenizer to drift
between training and serving.

Endpoints:

    GET  /health        -> {"status": "ok", "models": [...]}
    GET  /metadata      -> classes, input spec, per-model metadata
    POST /predict       -> {"text": "...", "model": "cnn-text"}
    POST /predict/batch -> {"texts": ["...", "..."], "model": "cnn-text"}
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

import preprocess as pp

TFSERVING_URL = os.getenv("TFSERVING_URL", "http://localhost:8501")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "cnn-text")
ARTIFACTS = Path("/artifacts") if Path("/artifacts").is_dir() else pp.REPO / "artifacts"

app = FastAPI(title="IMDB sentiment review triage", version="0.1.0")


def _discover_models() -> dict[str, dict]:
    models = {}
    for meta_path in sorted(ARTIFACTS.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("servable", True) and "config" in meta:
            models[meta["config"]] = meta
    return models


MODELS: dict[str, dict] = {}
TOKENIZERS: dict[str, Tokenizer] = {}


@app.on_event("startup")
def load_models() -> None:
    global MODELS, TOKENIZERS
    MODELS = _discover_models()
    if not MODELS:
        raise RuntimeError(f"no servable model metadata found under {ARTIFACTS}")
    TOKENIZERS = {}
    for name, meta in MODELS.items():
        if meta.get("input") == "tokens":
            path = ARTIFACTS / name / meta.get("tokenizer_file", "tokenizer.json")
            TOKENIZERS[name] = Tokenizer.from_file(str(path))


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, description="raw review text")
    model: str = Field(DEFAULT_MODEL, description="one of the /metadata model names")


class PredictBatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    model: str = Field(DEFAULT_MODEL, description="one of the /metadata model names")


def _instances(model: str, texts: list[str]) -> list[dict]:
    tokenizer = TOKENIZERS.get(model)
    if tokenizer is None:
        return [{"text": text} for text in texts]
    encoded = tokenizer.encode_batch(texts)
    return [
        {"token_ids": row.ids, "padding_mask": row.attention_mask}
        for row in encoded
    ]


def _serve(model: str, texts: list[str]) -> np.ndarray:
    url = f"{TFSERVING_URL}/v1/models/{model}:predict"
    payload = {"instances": _instances(model, texts)}
    try:
        response = requests.post(url, json=payload, timeout=20)
    except requests.ConnectionError as exc:
        raise HTTPException(503, f"TF Serving unreachable: {exc}") from exc
    if response.status_code != 200:
        raise HTTPException(502, f"TF Serving error {response.status_code}: {response.text[:200]}")

    body = response.json()
    predictions = body.get("predictions", body.get("outputs"))
    if predictions is None:
        raise HTTPException(502, f"unexpected TF Serving payload keys: {sorted(body)}")
    probs = np.asarray(predictions, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] != len(pp.CLASSES):
        raise HTTPException(500, f"unexpected prediction shape {probs.shape}")
    return probs


def _result(model: str, probs: np.ndarray) -> dict:
    order = probs.argsort()[::-1]
    return {
        "class": pp.CLASSES[int(order[0])],
        "probability": float(probs[order[0]]),
        "probabilities": {pp.CLASSES[i]: round(float(probs[i]), 5) for i in order},
        "model": model,
    }


def _check_model(model: str) -> None:
    if model not in MODELS:
        raise HTTPException(404, f"unknown model {model!r}; known: {sorted(MODELS)}")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": sorted(MODELS), "default_model": DEFAULT_MODEL}


@app.get("/metadata")
def metadata() -> dict:
    return {
        "default_model": DEFAULT_MODEL,
        "classes": pp.CLASSES,
        "max_tokens": pp.MAX_TOKENS,
        "sequence_length": pp.SEQUENCE_LENGTH,
        "models": MODELS,
    }


@app.post("/predict")
def predict(payload: PredictIn) -> dict:
    _check_model(payload.model)
    probs = _serve(payload.model, [payload.text])[0]
    return _result(payload.model, probs)


@app.post("/predict/batch")
def predict_batch(payload: PredictBatchIn) -> dict:
    _check_model(payload.model)
    probs = _serve(payload.model, payload.texts)
    return {
        "model": payload.model,
        "predictions": [_result(payload.model, row) for row in probs],
    }
