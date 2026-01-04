from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import REQUEST_COUNT, REQUEST_LATENCY

MODEL_VERSION = "v1.0"
MODEL_PATH = Path("models/baseline.joblib")

app = FastAPI(title="W9D2 Model Serving", version=MODEL_VERSION)


class PredictRequest(BaseModel):
    x1: float = Field(..., description="Feature 1")
    x2: float = Field(..., description="Feature 2")


class PredictResponse(BaseModel):
    score: float
    model_version: str


_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, response: Response):
    start = time.perf_counter()
    endpoint = "/predict"
    method = "POST"

    try:
        model = get_model()
        X = np.array([[payload.x1, payload.x2]], dtype=float)

        # Return probability for class 1 if possible
        if hasattr(model, "predict_proba"):
            score = float(model.predict_proba(X)[0, 1])
        else:
            score = float(model.predict(X)[0])

        response.status_code = 200
        return PredictResponse(score=score, model_version=MODEL_VERSION)

    finally:
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY.labels(endpoint=endpoint, method=method).observe(elapsed)
        REQUEST_COUNT.labels(
            endpoint=endpoint,
            method=method,
            http_status=str(response.status_code),
        ).inc()


@app.get("/metrics")
def metrics():
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
