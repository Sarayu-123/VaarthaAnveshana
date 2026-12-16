"""Train and evaluate VaarthaAnveshana semantic and TF-IDF fake-news classifiers."""

import json
import os
from datetime import datetime, timezone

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

# TF-IDF outperforms embeddings on lexical cues, so weight TF-IDF 70% and semantic 30%.
SEM_WEIGHT = 0.30
TFIDF_WEIGHT = 0.70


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
    """Run stratified holdout evaluation and persist refitted models and metrics."""
    print(f"Loading dataset from {DATA_PATH}...", flush=True)
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"]).reset_index(drop=True)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()
    languages = (
        df["language"].astype(str).tolist()
        if "language" in df.columns
        else ["unknown"] * len(df)
    )
    strat_key = [f"{lang}_{lbl}" for lang, lbl in zip(languages, labels)]
    if pd.Series(strat_key).value_counts().min() < 2:
        strat_key = labels

    embed_model = load_embedding_model()
    print(f"Encoding {len(texts)} texts...", flush=True)
    embeddings = np.asarray(
        embed_model.encode(texts, batch_size=64, show_progress_bar=True),
        dtype=np.float32,
    )

    indices = np.arange(len(texts))
    idx_train, idx_test = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=strat_key,
    )

    X_emb_train, X_emb_test = embeddings[idx_train], embeddings[idx_test]
    X_txt_train = [texts[i] for i in idx_train]
    X_txt_test = [texts[i] for i in idx_test]
    y_train, y_test = labels[idx_train], labels[idx_test]
    lang_test = [languages[i] for i in idx_test]

    print("Evaluating semantic, TF-IDF, and 30/70 weighted ensemble on holdout...", flush=True)
    eval_sem_clf = LogisticRegression(max_iter=1000, random_state=42)
    eval_sem_clf.fit(X_emb_train, y_train)
    sem_probs = eval_sem_clf.predict_proba(X_emb_test)

    eval_tfidf = build_tfidf_pipeline()
    eval_tfidf.fit(X_txt_train, y_train)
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
    final_sem_clf = LogisticRegression(max_iter=1000, random_state=42)
    final_sem_clf.fit(embeddings, labels)

    final_tfidf = build_tfidf_pipeline()
    final_tfidf.fit(texts, labels)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(final_sem_clf, CLF_PATH)
    joblib.dump(final_tfidf, TFIDF_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training completed successfully!", flush=True)


if __name__ == "__main__":
    main()
