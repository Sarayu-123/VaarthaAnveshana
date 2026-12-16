# backend/app.py

import gc
import json
import os
import re
import time
import traceback
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import joblib
from langdetect import detect
import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from backend.evidence import retrieve_evidence

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_LOAD_ERROR = None
METRICS_DATA: dict = {}

LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "hindi": "hi",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
}
SUPPORTED_LANGUAGES = set(LANGUAGE_NAME_TO_CODE.values())

TELUGU_RE = re.compile(r"[\u0c00-\u0c7f]")
GUJARATI_RE = re.compile(r"[\u0a80-\u0aff]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")

DEFAULT_WEIGHTS = (0.30, 0.70)

app = FastAPI(title="VaarthaAnveshana — Multilingual Fake News Verifier")

cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

print("🔄 Loading models...", flush=True)

embed_model = None
clf = None
tfidf_pipeline = None
SEM_WEIGHT, TFIDF_WEIGHT = DEFAULT_WEIGHTS

try:
    import torch

    torch.set_num_threads(1)

    local_model_dir = os.path.join(BASE_DIR, "models", "embed_model")
    has_local_weights = os.path.exists(
        os.path.join(local_model_dir, "model.safetensors")
    ) or os.path.exists(os.path.join(local_model_dir, "pytorch_model.bin"))
    model_source = (
        local_model_dir
        if has_local_weights
        else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    embed_model = SentenceTransformer(
        model_source,
        device="cpu",
        model_kwargs={"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True},
    )
    gc.collect()

    clf = joblib.load(os.path.join(BASE_DIR, "models", "clf_baseline.joblib"))
    tfidf_pipeline = joblib.load(os.path.join(BASE_DIR, "models", "tfidf_pipeline.joblib"))

    metrics_path = os.path.join(BASE_DIR, "models", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as mf:
            METRICS_DATA = json.load(mf)
        weights_cfg = METRICS_DATA.get("ensemble_weights") or {}
        if "semantic" in weights_cfg and "tfidf" in weights_cfg:
            SEM_WEIGHT = float(weights_cfg["semantic"])
            TFIDF_WEIGHT = float(weights_cfg["tfidf"])

    gc.collect()
    print("✅ Semantic and TF-IDF models loaded successfully.", flush=True)
except Exception as e:
    MODEL_LOAD_ERROR = str(e)
    print("❌ Error loading models:", e, flush=True)


class InputText(BaseModel):
    """Prediction request payload."""

    text: str = Field(..., max_length=5000)
    language_hint: Optional[str] = None
    include_evidence: bool = True


def _resolve_language(text: str, hint: Optional[str]) -> str:
    """Detect language using Unicode script checks, hint fallback, and langdetect."""
    stripped = (text or "").strip()
    hint_code = None
    if hint:
        normalized = hint.strip().lower()
        if normalized and normalized not in {"auto", "auto-detect"}:
            hint_code = LANGUAGE_NAME_TO_CODE.get(normalized, normalized)

    if len(TELUGU_RE.findall(stripped)) >= 2:
        return "te"
    if len(GUJARATI_RE.findall(stripped)) >= 2:
        return "gu"
    if len(DEVANAGARI_RE.findall(stripped)) >= 2:
        if hint_code in {"hi", "mr"}:
            return hint_code
        try:
            detected_dev = detect(stripped)
            if detected_dev in {"hi", "mr"}:
                return detected_dev
        except Exception:
            pass
        return "hi"

    try:
        detected = detect(stripped)
    except Exception:
        detected = "unknown"

    # langdetect often guesses random Latin codes ("ro", "no", "af") on short headlines.
    if hint_code in SUPPORTED_LANGUAGES and (
        len(stripped) < 60 or detected not in SUPPORTED_LANGUAGES
    ):
        return hint_code
    if detected == "unknown" and hint_code:
        return hint_code
    if (
        hint_code is None
        and detected not in SUPPORTED_LANGUAGES
        and len(stripped) < 40
        and ASCII_LETTER_RE.search(stripped)
        and not NON_ASCII_RE.search(stripped)
    ):
        return "en"
    return detected


def extract_top_signals(pipeline, text: str, top_k: int = 6) -> List[dict]:
    """Return top contributing TF-IDF terms pushing toward FAKE or REAL."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    features = vectorizer.transform([text])
    indices = features.nonzero()[1]
    if len(indices) == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    scored = []
    for idx in indices:
        contrib = float(features[0, idx] * coefs[idx])
        if abs(contrib) > 1e-6:
            scored.append((abs(contrib), contrib, str(feature_names[idx])))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "term": term,
            "direction": "FAKE" if contrib > 0 else "REAL",
            "weight": round(mag, 4),
        }
        for mag, contrib, term in scored[:top_k]
    ]


@app.get("/health")
def health_check():
    """Service readiness endpoint."""
    if MODEL_LOAD_ERROR:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": MODEL_LOAD_ERROR},
        )
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    """Return held-out model benchmark metrics."""
    if not METRICS_DATA:
        return JSONResponse(
            status_code=404,
            content={"error": "Evaluation metrics not found."},
        )
    return METRICS_DATA


@app.post("/predict")
def predict_text(data: InputText):
    """Classify news text, explain lexical signals, and fetch external evidence."""
    started_at = time.perf_counter()
    try:
        if MODEL_LOAD_ERROR:
            return JSONResponse(
                status_code=503,
                content={"error": f"Model startup failed: {MODEL_LOAD_ERROR}"},
            )

        text = data.text.strip()
        if not text:
            return JSONResponse(status_code=400, content={"error": "No text provided"})

        lang = _resolve_language(text, data.language_hint)

        emb = np.asarray(embed_model.encode([text]), dtype=np.float32)
        semantic_prob = clf.predict_proba(emb)[0]
        tfidf_prob = tfidf_pipeline.predict_proba([text])[0]
        prob = SEM_WEIGHT * semantic_prob + TFIDF_WEIGHT * tfidf_prob

        pred = int(np.argmax(prob))
        confidence = float(prob[pred])
        top_signals = extract_top_signals(tfidf_pipeline, text, top_k=6)

        if data.include_evidence:
            evidence, evidence_status = retrieve_evidence(
                text, lang=lang if lang != "unknown" else "en"
            )
        else:
            evidence, evidence_status = [], "disabled"

        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 1)

        return {
            "prediction": "FAKE" if pred == 1 else "REAL",
            "confidence": confidence,
            "language_detected": lang,
            "ensemble_weights": {"semantic": SEM_WEIGHT, "tfidf": TFIDF_WEIGHT},
            "semantic_confidence": float(semantic_prob[pred]),
            "tfidf_confidence": float(tfidf_prob[pred]),
            "semantic_fake_prob": float(semantic_prob[1]),
            "tfidf_fake_prob": float(tfidf_prob[1]),
            "ensemble_fake_prob": float(prob[1]),
            "top_signals": top_signals,
            "evidence": evidence,
            "evidence_status": evidence_status,
            "latency_ms": latency_ms,
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


frontend_path = os.path.join(BASE_DIR, "frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port)
