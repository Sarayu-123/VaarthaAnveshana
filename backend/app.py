# backend/app.py

import gc
import json
import os
import traceback
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import joblib
from langdetect import detect
import numpy as np
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from backend.evidence import retrieve_evidence

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_LOAD_ERROR = None
METRICS_DATA: dict = {}

LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "hindi": "hi",
    "telugu": "te",
    "tamil": "ta",
    "kannada": "kn",
    "malayalam": "ml",
    "marathi": "mr",
    "bengali": "bn",
    "gujarati": "gu",
    "punjabi": "pa",
    "odia": "or",
}

app = FastAPI(title="VaarthaAnveshana — Multilingual Fake News Verifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("🔄 Loading models...", flush=True)

embed_model = None
clf = None
tfidf_pipeline = None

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

    gc.collect()
    print("✅ Semantic and TF-IDF models loaded successfully.", flush=True)
except Exception as e:
    MODEL_LOAD_ERROR = str(e)
    print("❌ Error loading models:", e, flush=True)


class InputText(BaseModel):
    """Prediction request payload."""

    text: str
    language_hint: Optional[str] = None
    include_evidence: bool = True


def _resolve_language(text: str, hint: Optional[str]) -> str:
    """Detect language safely and fall back to user hint if needed."""
    hint_code = None
    if hint:
        normalized = hint.strip().lower()
        if normalized and normalized not in {"auto", "auto-detect"}:
            hint_code = LANGUAGE_NAME_TO_CODE.get(normalized, normalized)

    try:
        detected = detect(text)
    except Exception:
        detected = "unknown"

    if detected == "unknown" and hint_code:
        return hint_code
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
    try:
        if MODEL_LOAD_ERROR:
            return {"error": f"Model startup failed: {MODEL_LOAD_ERROR}"}

        text = data.text.strip()
        if not text:
            return {"error": "No text provided"}

        lang = _resolve_language(text, data.language_hint)

        emb = np.asarray(embed_model.encode([text]), dtype=np.float32)
        semantic_prob = clf.predict_proba(emb)[0]
        tfidf_prob = tfidf_pipeline.predict_proba([text])[0]
        prob = (semantic_prob + tfidf_prob) / 2.0
        pred = int(np.argmax(prob))
        confidence = float(prob[pred])

        top_signals = extract_top_signals(tfidf_pipeline, text, top_k=6)

        if data.include_evidence:
            evidence, evidence_status = retrieve_evidence(
                text, lang=lang if lang != "unknown" else "en"
            )
        else:
            evidence, evidence_status = [], "disabled"

        return {
            "prediction": "FAKE" if pred == 1 else "REAL",
            "confidence": confidence,
            "language_detected": lang,
            "semantic_confidence": float(semantic_prob[pred]),
            "tfidf_confidence": float(tfidf_prob[pred]),
            "semantic_fake_prob": float(semantic_prob[1]),
            "tfidf_fake_prob": float(tfidf_prob[1]),
            "ensemble_fake_prob": float(prob[1]),
            "top_signals": top_signals,
            "evidence": evidence,
            "evidence_status": evidence_status,
            "embedding_preview": emb[0][:8].tolist(),
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


frontend_path = os.path.join(BASE_DIR, "frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port)
