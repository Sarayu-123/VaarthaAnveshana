# Setup Guide — VaarthaAnveshana

## Prerequisites

- Python 3.10+ (`3.11` recommended)
- Git
- Docker (optional, for containerized builds)

## 1. Create and Activate a Virtual Environment

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install Dependencies

Install CPU-only PyTorch first to avoid downloading large CUDA libraries, then install application and test dependencies:

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
```

## 3. Train & Evaluate Models (Optional)

Pre-trained model artifacts (`models/clf_baseline.joblib`, `models/tfidf_pipeline.joblib`, and `models/metrics.json`) are committed in the repository. To retrain from `data/train.csv` and regenerate evaluation metrics:

```bash
python trainbaseline.py
```

## 4. Run the Application Locally

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860/` in your browser.

## 5. Run Automated Tests

```bash
pytest -v
```

## 6. Run with Docker

```bash
docker build -t vaarthaanveshana .
docker run -p 7860:7860 vaarthaanveshana
```
