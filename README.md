# 📰 VaarthaAnveshana

[![CI](https://github.com/Sarayu-123/VaarthaAnveshana/actions/workflows/ci.yml/badge.svg)](https://github.com/Sarayu-123/VaarthaAnveshana/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel)](https://vaarthaanveshana.vercel.app)

### Multilingual Fake News Verification using NLP & Machine Learning

**Live App:** [https://vaarthaanveshana.vercel.app](https://vaarthaanveshana.vercel.app)

VaarthaAnveshana is a multilingual fake-news classification application supporting **English, Hindi, Telugu, Marathi, and Gujarati** using **Sentence Transformer semantic embeddings**, **TF-IDF with Logistic Regression**, token-level attribution, and live external context lookup.

The system combines semantic and lexical signals (`30%` semantic / `70%` TF-IDF) to classify submitted news claims as **REAL** or **FAKE**, detect the language, highlight top predictive terms, and retrieve related Google News & Wikipedia references.

---

## ✨ Features

* 🌐 **Multilingual Text Analysis**

  * Detects the language of the submitted text.
  * Uses a multilingual Sentence Transformer for semantic representation.

* 🧠 **Semantic Analysis**

  * Uses `paraphrase-multilingual-MiniLM-L12-v2` to generate semantic embeddings.

* 🔤 **TF-IDF Analysis**

  * Extracts unigram and bigram features from the input text.

* 🤖 **Machine Learning Classification**

  * Uses Logistic Regression for classification.

* 🔀 **Dual Prediction Approach**

  * Combines predictions from:

    * Semantic embedding-based classification
    * TF-IDF-based classification

* 📊 **Confidence Score**

  * Displays the probability associated with the predicted class.

* 🖥️ **Web Interface**

  * Interactive frontend for entering and analyzing news text.

* ⚡ **FastAPI Backend**

  * Provides a `/predict` API endpoint for classification.

* 🐳 **Docker Support**

  * Includes a Dockerfile for containerized execution.

---

## 🧠 How VaarthaAnveshana Works

The application processes the submitted text through two complementary NLP pipelines.

```text
                    NEWS TEXT
                        │
                        ▼
                Language Detection
                        │
             ┌──────────┴──────────┐
             │                     │
             ▼                     ▼
     Sentence Transformer       TF-IDF
          Embeddings           Features
             │                     │
             ▼                     ▼
     Semantic Classifier      Logistic Regression
             │                     │
             └──────────┬──────────┘
                        │
                        ▼
              Probability Combination
                        │
                        ▼
                Final Prediction
                        │
                 ┌──────┴──────┐
                 ▼             ▼
               REAL           FAKE
```

### Step 1 — Language Detection

The submitted text is analyzed using `langdetect` to identify its language.

### Step 2 — Semantic Representation

The text is converted into semantic embeddings using:

`paraphrase-multilingual-MiniLM-L12-v2`

These embeddings capture the semantic meaning of the input text.

### Step 3 — Semantic Classification

The generated embeddings are passed to a trained classifier to obtain class probabilities.

### Step 4 — TF-IDF Representation

The same text is transformed using TF-IDF with:

* Unigrams
* Bigrams
* Sublinear TF scaling

### Step 5 — TF-IDF Classification

The TF-IDF representation is passed to a Logistic Regression classifier.

### Step 6 — Prediction Combination

The probability outputs from the semantic (`0.30` weight) and TF-IDF (`0.70` weight) classifiers are combined into a calibrated weighted ensemble probability.

The class with the highest combined probability becomes the final prediction.

---

## 🔬 Machine Learning Approach

### Semantic Model

```text
Model:
paraphrase-multilingual-MiniLM-L12-v2
```

The Sentence Transformer converts text into dense numerical embeddings that capture semantic relationships.

### TF-IDF Model

The application uses a persisted scikit-learn `Pipeline` (`models/tfidf_pipeline.joblib`) with a Unicode-aware token pattern that keeps Indic combining characters intact:

```text
TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_features=30000,
    sublinear_tf=True,
    stop_words=list(ENGLISH_STOP_WORDS),
)
```

This represents the input using informative words and two-word phrases across English and Indian scripts while filtering high-frequency English stopwords.

### Classifier & Explainability

The semantic embeddings and TF-IDF features are scored independently using `LogisticRegression` (`models/clf_baseline.joblib` and `models/tfidf_pipeline.joblib`), combined via a `30/70` weighted blend (`0.30` semantic + `0.70` TF-IDF), and paired with per-token TF-IDF feature contributions (`top_signals`) plus live external reference lookup (`backend/evidence.py`) via Google News RSS and Wikipedia.

---

## 📈 Dataset & Benchmark Evaluation

Models are trained and evaluated on a **4,000-sample balanced dataset** (`2,000 REAL` / `2,000 FAKE`, wire datelines, `@mentions`, and `RT` tags cleaned, plus per-language 1:1 balanced lead-headline training views to curb short-text length bias) combining:

* `GonzaloA/fake_news` — 1,200 English general/political news items (600 REAL / 600 FAKE, wire datelines stripped)
* `nanyy1025/covid_fake_news` — 1,200 English health & social-claim items (600 REAL / 600 FAKE, URLs and mentions stripped)
* `maitry30/Multilingual_Fake_News_Detection` — 1,600 Indian news & fact-check items across Hindi (`hi`), Telugu (`te`), Marathi (`mr`), and Gujarati (`gu`) (200 REAL / 200 FAKE per language)

### Held-Out 80/20 Stratified Evaluation (`n = 800`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Semantic (`MiniLM-L12-v2` + LR) | 84.50% | 0.8520 | 0.8350 | 0.8434 | 0.9118 |
| Lexical (`TF-IDF` + LR) | 90.12% | 0.8983 | 0.9050 | 0.9016 | 0.9609 |
| **Ensemble (30/70 Weighted)** | **91.63%** | **0.9215** | **0.9100** | **0.9157** | **0.9667** |

### Per-Language Ensemble Performance (`n = 800`)

| Language | Support | Accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| English (`en`) | 480 | 88.33% | 0.8824 | 0.9502 |
| Gujarati (`gu`) | 80 | 93.75% | 0.9383 | 0.9881 |
| Hindi (`hi`) | 80 | 97.50% | 0.9750 | 0.9862 |
| Marathi (`mr`) | 80 | 97.50% | 0.9750 | 0.9925 |
| Telugu (`te`) | 80 | 97.50% | 0.9744 | 0.9856 |

*(Full machine-readable metrics are persisted in `models/metrics.json` and served live at `GET /metrics`.)*

---

## 📊 Prediction Output

The API returns information such as:

```json
{
  "prediction": "FAKE",
  "confidence": 0.84,
  "language_detected": "en",
  "ensemble_weights": { "semantic": 0.3, "tfidf": 0.7 },
  "semantic_confidence": 0.78,
  "tfidf_confidence": 0.87,
  "top_signals": [
    { "term": "miracle", "direction": "FAKE", "weight": 0.412 }
  ],
  "evidence_status": "ok",
  "latency_ms": 42.3,
  "evidence": [
    {
      "title": "Related news or Wikipedia article",
      "source": "Google News / Wikipedia",
      "url": "https://...",
      "kind": "news"
    }
  ]
}
```

### Output Fields

| Field                 | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| `prediction`          | Final `REAL` or `FAKE` classification                      |
| `confidence`          | Weighted ensemble probability for the predicted class      |
| `language_detected`   | Detected language code (with user hint fallback)           |
| `ensemble_weights`    | Weights applied to semantic and TF-IDF probabilities       |
| `semantic_confidence` | Probability from the semantic embedding classifier         |
| `tfidf_confidence`    | Probability from the TF-IDF classifier                     |
| `top_signals`         | Top contributing TF-IDF n-grams and their class direction  |
| `latency_ms`          | Server-side inference + evidence latency in milliseconds   |
| `evidence`            | Live related articles from Google News RSS & Wikipedia API |
| `evidence_status`     | Status of external reference lookup (`ok`, `no_matches`, etc.) |

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Backend

* FastAPI
* Uvicorn
* Pydantic

### Natural Language Processing

* Sentence Transformers
* LangDetect
* TF-IDF

### Machine Learning

* Scikit-learn
* Logistic Regression
* Joblib

### Data Processing

* Pandas
* NumPy

### Frontend

* HTML
* CSS
* JavaScript

### Containerization

* Docker

---

## 📁 Project Structure

```text
VaarthaAnveshana/
│
├── backend/
│   ├── app.py
│   │   └── FastAPI backend, /health, /metrics, and /predict API
│   └── evidence.py
│       └── Google News RSS & Wikipedia context retrieval
│
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│       └── Web interface, explainability view & evidence panel
│
├── data/
│   └── train.csv
│       └── 4,000-row balanced multilingual training dataset
│
├── models/
│   ├── clf_baseline.joblib
│   │   └── Trained semantic embedding classifier
│   ├── tfidf_pipeline.joblib
│   │   └── Persisted TF-IDF + Logistic Regression pipeline
│   ├── metrics.json
│   │   └── Held-out 80/20 evaluation & per-language benchmarks
│   └── embed_model/
│       └── Saved Sentence Transformer model
│
├── tests/
│   └── test_app.py
│       └── Automated pytest API & unit tests
│
├── .github/workflows/ci.yml
├── docs/SETUP_GUIDE.md
├── Dockerfile
├── Dockerfile.vercel
├── vercel.json
├── requirements.txt
├── requirements-dev.txt
├── trainbaseline.py
├── .gitignore
└── README.md
```

---

## 🚀 Running the Project Locally

### Prerequisites

Make sure the following are installed:

* Python 3.10+
* pip
* Git

### 1. Clone the Repository

```bash
git clone https://github.com/Sarayu-123/VaarthaAnveshana.git
```

### 2. Navigate to the Project

```bash
cd VaarthaAnveshana
```

### 3. Create a Virtual Environment

#### Windows

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
```

### 5. Run Tests (Optional)

```bash
pytest -v
```

### 6. Start the FastAPI Server

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 7860
```

### 7. Open the Application

Open the following URL in your browser:

```text
http://127.0.0.1:7860/
```

---

## 🔌 API

### POST `/predict`

The `/predict` endpoint accepts news text and returns the classification result.

### Request

```json
{
  "text": "Your news statement here."
}
```

### Example using cURL

```bash
curl -X POST "http://127.0.0.1:7860/predict" \
     -H "Content-Type: application/json" \
     -d "{\"text\":\"Your news statement here.\"}"
```

---

## 🖥️ Application Architecture

```text
                        VaarthaAnveshana
                              │
                              ▼
                        Web Interface
                              │
                              │ POST /predict
                              ▼
                        FastAPI Backend
                              │
               ┌──────────────┴──────────────┐
               │                             │
               ▼                             ▼
       Language Detection             Text Processing
                                             │
                              ┌──────────────┴──────────────┐
                              │                             │
                              ▼                             ▼
                    Sentence Transformer              TF-IDF
                              │                             │
                              ▼                             ▼
                    Semantic Classifier          Logistic Regression
                              │                             │
                              └──────────────┬──────────────┘
                                             │
                                             ▼
                                   Probability Combination
                                             │
                                             ▼
                                      REAL / FAKE
```

---

## 🐳 Docker

The project includes a Dockerfile for containerized execution.

### Build the Docker Image

```bash
docker build -t vaarthaanveshana .
```

### Run the Container

```bash
docker run -p 7860:7860 vaarthaanveshana
```

Then open:

```text
http://localhost:7860/
```

---

## ⚠️ Limitations

VaarthaAnveshana is a **machine-learning-based classification system** and should not be considered an authoritative fact-checking service.

The prediction depends on factors such as:

* Quality and distribution of the training data
* Language of the input
* Domain of the news text
* Model generalization
* Characteristics of the submitted text

The confidence score represents the model's classification probability and should **not be interpreted as absolute certainty** that a claim is factually true or false.

The external reference lookup retrieves related Google News and Wikipedia matches as context for human verification rather than computing automated factual entailment.

---

## 🔮 Future Enhancements

* 📰 Integration with fact-checking databases
* 🌐 Improved multilingual datasets
* 📚 Source credibility analysis
* 📊 Model evaluation and analytics dashboard
* 🧠 Retrieval-Augmented Generation for evidence-based verification

---

## 🎯 Project Highlights

VaarthaAnveshana brings together multiple areas of AI and software development:

```text
Natural Language Processing
          +
Semantic Embeddings
          +
TF-IDF
          +
Machine Learning
          +
FastAPI
          +
Frontend Development
          +
Docker
```

The project demonstrates the integration of an NLP/ML pipeline into a complete web application rather than using the model only as an isolated experiment.

---

## 📌 Project Status

**Status:** Active Development

The current version focuses on multilingual fake-news classification using semantic embeddings and TF-IDF-based machine learning.

---

## 👩‍💻 Author

### N. Ch. Krishna Sri Sarayu

B.Tech — Computer Science Engineering
Specialization — Artificial Intelligence & Machine Learning

**GitHub:**
[https://github.com/Sarayu-123](https://github.com/Sarayu-123)

---

## ⭐ Support

If you find VaarthaAnveshana interesting, consider giving the repository a ⭐ on GitHub.

---

<p align="center">

### 📰 VaarthaAnveshana

**Vaartha · Anveshana · Intelligence through Language**

</p>
