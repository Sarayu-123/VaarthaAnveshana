"""Train and evaluate VaarthaAnveshana semantic and TF-IDF fake-news classifiers."""

from datetime import datetime, timezone
import html
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "train.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOCAL_EMBED_DIR = os.path.join(MODELS_DIR, "embed_model")
CLF_PATH = os.path.join(MODELS_DIR, "clf_baseline.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_pipeline.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

# Preserve Unicode combining marks (e.g., Devanagari/Telugu/Gujarati matras)
MULTILINGUAL_TOKEN_PATTERN = r"[^\s.,!?;:\"'“”‘’()\[\]{}<>/\\|@#$%^&*_+=~`।॥—–-]{2,}"

WIRE_DATELINE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z.\s-]{0,30}\s*)?\((?:Reuters|AP|AFP|PTI|ANI)\)\s*[-–—:]?\s*",
    flags=re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
RT_PREFIX_RE = re.compile(r"\bRT\b\s*:?\s*", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")

# TF-IDF outperforms embeddings on lexical cues, so weight TF-IDF 70% and semantic 30%.
SEM_WEIGHT = 0.30
TFIDF_WEIGHT = 0.70


def clean_training_text(text: str) -> str:
    """Strip wire-service dateline leaks, HTML entities, URLs, and @mentions."""
    cleaned = html.unescape(str(text or ""))
    cleaned = WIRE_DATELINE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\breuters\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)
    cleaned = RT_PREFIX_RE.sub(" ", cleaned)
    return WS_RE.sub(" ", cleaned).strip()


def extract_lead_headline(text: str) -> str:
    """Return balanced lead headline from longer multi-sentence items to reduce length skew."""
    if len(text.split()) < 28:
        return ""
    lead = re.split(r"(?<=[.!?।])\s+", text.strip(), maxsplit=1)[0].strip()
    return lead if 5 <= len(lead.split()) <= 24 else ""


def sample_balanced_leads(
    texts: list[str],
    labels: np.ndarray,
    languages: list[str],
) -> tuple[list[str], np.ndarray]:
    """Build 1:1 FAKE/REAL lead headlines per language from training rows only."""
    by_lang: dict[str, dict[int, list[str]]] = {}
    for txt, lbl, lang in zip(texts, labels.tolist(), languages):
        lead = extract_lead_headline(txt)
        if not lead or lead == txt:
            continue
        by_lang.setdefault(lang, {0: [], 1: []})[int(lbl)].append(lead)

    extra_texts: list[str] = []
    extra_labels: list[int] = []
    for lang in sorted(by_lang):
        real_leads = by_lang[lang][0]
        fake_leads = by_lang[lang][1]
        n = min(len(real_leads), len(fake_leads))
        if n == 0:
            continue
        extra_texts.extend(real_leads[:n])
        extra_labels.extend([0] * n)
        extra_texts.extend(fake_leads[:n])
        extra_labels.extend([1] * n)
    return extra_texts, np.asarray(extra_labels, dtype=int)


def compute_binary_metrics(y_true, y_pred, y_prob_fake) -> dict:
    """Compute standard binary classification metrics for 0=REAL, 1=FAKE."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_fake)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def build_tfidf_pipeline() -> Pipeline:
    """Construct the multilingual TF-IDF + LogisticRegression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                    stop_words=list(ENGLISH_STOP_WORDS),
                    token_pattern=MULTILINGUAL_TOKEN_PATTERN,
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, C=2.0, random_state=42),
            ),
        ]
    )


def load_embedding_model() -> SentenceTransformer:
    """Load local SentenceTransformer if available, otherwise fetch from HuggingFace."""
    has_local = os.path.exists(
        os.path.join(LOCAL_EMBED_DIR, "model.safetensors")
    ) or os.path.exists(os.path.join(LOCAL_EMBED_DIR, "pytorch_model.bin"))
    source = (
        LOCAL_EMBED_DIR
        if has_local
        else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    print(f"Loading embedding model from: {source}", flush=True)
    return SentenceTransformer(source, device="cpu")


def main() -> None:
    """Clean wire-dateline leaks, run stratified holdout eval, and persist artifacts."""
    print(f"Loading dataset from {DATA_PATH}...", flush=True)
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str).map(clean_training_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    texts = df["text"].tolist()
    labels = df["label"].astype(int).to_numpy()
    languages = (
        df["language"].astype(str).tolist()
        if "language" in df.columns
        else ["unknown"] * len(df)
    )
    strat_key = [f"{lang}_{lbl}" for lang, lbl in zip(languages, labels)]
    if pd.Series(strat_key).value_counts().min() < 2:
        strat_key = labels

    indices = np.arange(len(texts))
    idx_train, idx_test = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=strat_key,
    )

    X_txt_train = [texts[i] for i in idx_train]
    X_txt_test = [texts[i] for i in idx_test]
    y_train, y_test = labels[idx_train], labels[idx_test]
    lang_train = [languages[i] for i in idx_train]
    lang_test = [languages[i] for i in idx_test]

    train_leads, train_lead_y = sample_balanced_leads(X_txt_train, y_train, lang_train)
    full_leads, full_lead_y = sample_balanced_leads(texts, labels, languages)
    print(
        f"Balanced short-headline views: {len(train_leads)} train-split, {len(full_leads)} full-refit",
        flush=True,
    )

    embed_model = load_embedding_model()
    print(f"Encoding {len(texts)} base texts...", flush=True)
    base_embeddings = np.asarray(
        embed_model.encode(texts, batch_size=64, show_progress_bar=True),
        dtype=np.float32,
    )
    print(f"Encoding {len(full_leads)} balanced lead headlines...", flush=True)
    full_lead_emb = (
        np.asarray(
            embed_model.encode(full_leads, batch_size=64, show_progress_bar=False),
            dtype=np.float32,
        )
        if full_leads
        else np.empty((0, base_embeddings.shape[1]), dtype=np.float32)
    )
    train_lead_emb = (
        np.asarray(
            embed_model.encode(train_leads, batch_size=64, show_progress_bar=False),
            dtype=np.float32,
        )
        if train_leads
        else np.empty((0, base_embeddings.shape[1]), dtype=np.float32)
    )

    X_emb_train = (
        np.vstack([base_embeddings[idx_train], train_lead_emb])
        if len(train_lead_emb)
        else base_embeddings[idx_train]
    )
    y_sem_train = (
        np.concatenate([y_train, train_lead_y]) if len(train_lead_y) else y_train
    )
    X_emb_test = base_embeddings[idx_test]

    print("Evaluating semantic, TF-IDF, and 30/70 weighted ensemble on holdout...", flush=True)
    eval_sem_clf = LogisticRegression(max_iter=1000, random_state=42)
    eval_sem_clf.fit(X_emb_train, y_sem_train)
    sem_probs = eval_sem_clf.predict_proba(X_emb_test)

    eval_tfidf = build_tfidf_pipeline()
    eval_tfidf.fit(X_txt_train + train_leads, y_sem_train)
    tfidf_probs = eval_tfidf.predict_proba(X_txt_test)

    ens_probs = SEM_WEIGHT * sem_probs + TFIDF_WEIGHT * tfidf_probs

    sem_pred = np.argmax(sem_probs, axis=1)
    tfidf_pred = np.argmax(tfidf_probs, axis=1)
    ens_pred = np.argmax(ens_probs, axis=1)

    per_language = {}
    for lang in sorted(set(lang_test)):
        mask = np.array([l == lang for l in lang_test])
        y_l = y_test[mask]
        p_l = ens_pred[mask]
        prob_l = ens_probs[mask, 1]
        per_language[lang] = {
            "support": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_l, p_l)), 4),
            "f1": round(float(f1_score(y_l, p_l, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_l, prob_l)), 4)
            if len(set(y_l)) > 1
            else None,
        }

    metrics = {
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(idx_train)),
            "test_samples": int(len(idx_test)),
            "label_distribution": {
                "real_0": int((labels == 0).sum()),
                "fake_1": int((labels == 1).sum()),
            },
            "languages": sorted(set(languages)),
            "sources": sorted(df["source"].dropna().unique().tolist())
            if "source" in df.columns
            else [],
        },
        "ensemble_weights": {
            "semantic": SEM_WEIGHT,
            "tfidf": TFIDF_WEIGHT,
        },
        "models": {
            "semantic": compute_binary_metrics(y_test, sem_pred, sem_probs[:, 1]),
            "tfidf": compute_binary_metrics(y_test, tfidf_pred, tfidf_probs[:, 1]),
            "ensemble": compute_binary_metrics(y_test, ens_pred, ens_probs[:, 1]),
        },
        "per_language_ensemble": per_language,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    print("Held-out evaluation summary:", json.dumps(metrics["models"], indent=2), flush=True)
    print("Refitting final models on full dataset and saving artifacts...", flush=True)
    X_emb_full = (
        np.vstack([base_embeddings, full_lead_emb])
        if len(full_lead_emb)
        else base_embeddings
    )
    y_full = np.concatenate([labels, full_lead_y]) if len(full_lead_y) else labels

    final_sem_clf = LogisticRegression(max_iter=1000, random_state=42)
    final_sem_clf.fit(X_emb_full, y_full)

    final_tfidf = build_tfidf_pipeline()
    final_tfidf.fit(texts + full_leads, y_full)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(final_sem_clf, CLF_PATH)
    joblib.dump(final_tfidf, TFIDF_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training completed successfully!", flush=True)


if __name__ == "__main__":
    main()
