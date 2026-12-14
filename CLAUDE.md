# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Fake news classifier: a FastAPI backend (`backend/`) serves scikit-learn models trained on the `data/Fake.csv` / `data/True.csv` dataset, logs every prediction to PostgreSQL, and a React + Vite frontend (`frontend/`) shows predictions, history and stats.

## Commands

Backend (run from `backend/`; the `app.` and `train.` package imports assume it):

```bash
venv\Scripts\activate                    # Python 3.13 venv in backend/venv (git-ignored)
cp .env.example .env                     # set DATABASE_URL (required) and CORS_ORIGINS; driver is psycopg v3
pip install -r requirements.txt          # requirements-dl.txt adds torch/tensorflow for future LSTM/BERT
python -m train.train_all                # retrain all models on one shared split (or train.train_logistic / train_svm / train_random_forest)
uvicorn app.main:app --reload            # API on http://127.0.0.1:8000 (frontend hardcodes this URL)
python test_db.py                        # check the PostgreSQL connection
```

`train_lstm.py`, `train_bert.py`, `tests/test_prediction.py` and `README.md` are empty; there is no test suite yet. Node is at `C:\Program Files\nodejs` if it is not on PATH.

Frontend (run from `frontend/`):

```bash
npm install
npm run dev       # Vite dev server
npm run build
npm run lint      # ESLint
```

## Architecture

**Request flow:** `POST /predict {text, model}` → schema validation (`schemas/prediction.py`: 20–50,000 chars, `model` ∈ `logistic|svm|random_forest`) → `services/predictor.predict_news` → `preprocessing.clean_text` → model pipeline `predict_proba` → route saves a `Prediction` row via the injected session → `{prediction: "FAKE"|"REAL", confidence, fake_probability, model, explanation}`. Label 1 = FAKE, 0 = REAL.

- **Training** (`train/common.py`): loads both CSVs, cleans text, drops empty, conflicting-label and duplicate articles, then makes one stratified 80/20 split (`random_state=42`) used by every model. Each model is saved as an sklearn `Pipeline(tfidf, clf)` in `ml_models/<name>.pkl`, so the TF-IDF vectorizer is fitted only on that model's train split and travels with it. SVM is `CalibratedClassifierCV(LinearSVC, sigmoid)` so every model has `predict_proba`. Training also writes test-set metrics (accuracy/precision/recall/F1/ROC-AUC, confusion matrix, per-class, train time, batch inference ms) plus dataset cleaning stats to `ml_models/metrics.json`, keyed by API model name; retrain to refresh it. `ml_models/tfidf_vectorizer.pkl`, `backend/models/*.pkl` and `lstm_model.h5` are legacy and unused.
- **Preprocessing** (`services/preprocessing.py`): strips the leading `CITY (Reuters) - ` dateline and source/publishing boilerplate (`BOILERPLATE_PATTERNS`: image credits like "Featured image via … Getty Images", "Via:"/"Read more:" attributions, tweet embeds and @handles, "Reporting/Editing by" credits, the word "Reuters"), each of which occurs almost only in one class of this dataset; then lowercases, removes URLs/non-letters, drops NLTK stopwords. Used identically at training and inference; changing it requires retraining.
- **Models** (`services/model_manager.py`): loaded once in the FastAPI lifespan from absolute paths. A model that fails to load is skipped and its `/predict` calls return 503; `GET /health` lists loaded models and load errors.
- **Config/DB**: `app/config.py` reads `backend/.env` (git-ignored). `database/db.py` provides `get_db()` for `Depends`; tables are created at startup (`init_db`). `SQLAlchemyError` anywhere → 503 via the handler in `main.py`.
- **Explainability** (`services/explainer.py`): linear models → TF-IDF value × coefficient per term (signed, FAKE/REAL; calibrated SVM averages its fold estimators' coefficients); Random Forest → TF-IDF value × feature importance (no direction). Coefficients are cached per loaded model.
- Other endpoints: `POST /compare {text}` (all loaded models + agreement; **not** saved to the DB), `GET /models` (metrics.json + load status), `GET /history?limit=` (includes `model`), `DELETE /history`, `GET /stats` (counts + avg confidence as a percentage), `GET /model-stats` (count per model).

**Frontend:** `src/api.js` is an axios instance with base URL `http://127.0.0.1:8000`. `App.jsx` sets up react-router pages in `src/pages/` (Home = predict form + explanation, Compare → `/compare`, Models → `/models`, Dashboard → `/stats`, History → `/history`, Analytics → `/model-stats` with recharts). `src/format.js` holds shared formatters (probabilities never render as 100%/0%) and model labels; `components/Explanation.jsx` always shows the not-a-fact-check disclaimer. The React Compiler ESLint rules forbid calling setState synchronously in effects: fetch with `API.get(...).then(set...)` inside `useEffect`. Styling is Tailwind v4 via `@tailwindcss/vite`.

## Engineering Rules
1. **Inspect before editing:** Read existing files and verify dependencies before modifying code; preserve working features.
2. **Fix vectorizer mismatch & zero data leakage:** Fit TF-IDF vectorizers strictly on the training split (`train_test_split(..., stratify=y)`), never on the full dataset. Deduplicate articles before splitting, and ensure every model uses its own properly saved vectorizer (or a shared pipeline fitted once).
3. **Valid confidence scores:** Replace `|decision_function| / 5` with `CalibratedClassifierCV` for `LinearSVC` so all models output calibrated probabilities—never hardcode 100%.
4. **No mock data:** Replace the hardcoded metrics table in the frontend `Models` page with real test-set evaluation artifacts served by FastAPI, and ensure all dashboard charts pull real data from PostgreSQL.
5. **Explainability disclaimer:** Top TF-IDF features show statistical model signals, not factual verification—always reflect this in the UI.
6. **Incremental workflow:** Complete one phase at a time, verify endpoints/tests, and summarize changed files before moving on.

## Implementation Roadmap
- **Phase 1 (Core Reliability & ML Fixes):** Fix TF-IDF vectorizer mismatch and deduplication across `train_*.py`, calibrate `LinearSVC`, move PostgreSQL URL to `.env` with proper FastAPI `Depends(get_db)` session management, add input validation/CORS/error handling, and verify `POST /predict`, `/history`, and `/stats`.
- **Phase 2 (Academic Value & Evaluation):** Save real test metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, training/inference time) to JSON/DB, replace the hardcoded frontend `Models` table, build the **Model Comparison** page (all models on one article + agreement/disagreement), and add **TF-IDF Explainability**.
- **Phase 3 (UI & Analytics Polish):** Upgrade sidebar navigation, dark/light theme, Recharts analytics dashboard with date/model filters, and **About / Methodology** page.
- **Phase 4 (Testing, Docker & Thesis Docs):** Add `pytest` + frontend tests, `docker-compose.yml` (PostgreSQL + FastAPI + React), `README.md`, and `docs/THESIS_ARCHITECTURE.md` with Mermaid diagrams.
