# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Fake news classifier: a FastAPI backend (`backend/`) serves scikit-learn models trained on ISOT (`data/Fake.csv` / `data/True.csv`) plus the non-ISOT part of WELFake, logs every prediction to PostgreSQL, and a React + Vite frontend (`frontend/`) shows predictions, history and stats.

## Commands

Backend (run from `backend/`; the `app.` and `train.` package imports assume it):

```bash
venv\Scripts\activate                    # Python 3.13 venv in backend/venv (git-ignored)
cp .env.example .env                     # set DATABASE_URL (required) and CORS_ORIGINS; driver is psycopg v3
pip install -r requirements-dev.txt      # pinned runtime deps + pytest/httpx; requirements-dl.txt adds torch/tensorflow for future LSTM/BERT
python -m train.train_all                # retrain all models (needs WELFake downloaded, else ISOT only)
uvicorn app.main:app --reload            # API on http://127.0.0.1:8000
python -m pytest                         # backend tests; one: python -m pytest tests/test_api.py::test_stats
python test_db.py                        # check the PostgreSQL connection
alembic upgrade head                     # apply migrations by hand (the API also does it at startup)
python -m data.download_welfake          # fetch WELFake (245 MB, md5-checked) into data/external/ (git-ignored)
python -m train.cross_dataset            # cross-dataset experiment -> ml_models/cross_dataset.json (~6 min)
```

Tests use a temporary SQLite DB (`tests/conftest.py` sets `DATABASE_URL` before importing the app) and the real `.pkl` models, so no PostgreSQL is needed. `train_lstm.py` and `train_bert.py` are empty. Node is at `C:\Program Files\nodejs` if it is not on PATH.

Frontend (run from `frontend/`):

```bash
npm install
npm run dev       # Vite dev server
npm run build
npm run lint      # ESLint
npm test          # Vitest + Testing Library (jsdom); one file: npx vitest run src/format.test.js
```

Frontend tests mock `src/api.js` with `vi.mock` and render through `src/test/render.jsx` (`renderWithProviders`: theme, toasts, `MemoryRouter`; pass `{ router: false }` for `<App />`); `src/test/fixtures.js` has API-shaped fixtures and `fakeGet(url)`. Write `beforeEach(() => { ... })` with braces: a returned mock is treated as a teardown and called. `src/test/setup.js` stubs `ResizeObserver` for Recharts.

Docker: `docker compose up --build` from the repo root (postgres:17, backend on :8000, nginx frontend on :5173; `VITE_API_URL` is a frontend build arg). Docker Desktop (WSL2 backend) is installed; `docker.exe` is in `C:\Program Files\Docker\Docker\resources\bin` if not on PATH. The compose DB has no host port, so it does not clash with the local PostgreSQL service on 5432. CI: `.github/workflows/ci.yml` (pytest, lint + Vitest + build, then a compose smoke test). Docs: `README.md` (install on Docker/Windows/Linux), `docs/THESIS_ARCHITECTURE.md` (thesis: requirements, method, results, limitations, implemented vs planned; Mermaid), `docs/API.md` (examples are real captured responses), `docs/USER_MANUAL.md` (quotes UI labels and error texts). Keep numbers, test counts and UI labels in sync after retraining or UI changes; state only verified results.

## Architecture

**Request flow:** `POST /predict {text, model}` → schema validation (`schemas/prediction.py`: 20–50,000 chars, `model` ∈ `logistic|svm|random_forest|naive_bayes`) → `services/predictor.predict_news` → `preprocessing.clean_text` → model pipeline `predict_proba` → route saves a `Prediction` row via the injected session → `{prediction: "FAKE"|"REAL", confidence, fake_probability, model, explanation}`. Label 1 = FAKE, 0 = REAL.

- **Training** (`train/common.py`): `load_training_data()` loads ISOT and the external set (`train/external.py`), each cleaned and stripped of empty, conflicting-label and duplicate articles, and splits each stratified 80/20 (`random_state=42`); models train on the concatenated train splits and are scored on the combined test set and on each test set (`by_test_set` in metrics.json, plus `training_data`). Each model is saved as an sklearn `Pipeline(tfidf, clf)` in `ml_models/<name>.pkl`, so the TF-IDF vectorizer is fitted only on that model's train split and travels with it. SVM is `CalibratedClassifierCV(LinearSVC, sigmoid)` and Naive Bayes `CalibratedClassifierCV(ComplementNB, sigmoid)`, so every model has calibrated `predict_proba`. A new model needs a `train/train_<name>.py` module (MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier, main), entries in `train_all.py`, `cross_dataset.py` `MODEL_MODULES`, `model_manager.MODEL_FILES`, the `ModelName` Literal and frontend `MODEL_LABELS`. Training also writes test-set metrics (accuracy/precision/recall/F1/ROC-AUC/Brier, confusion matrix, per-class, train time, batch inference ms) plus dataset cleaning stats to `ml_models/metrics.json`, keyed by API model name; retrain to refresh it. `ml_models/tfidf_vectorizer.pkl`, `backend/models/*.pkl` and `lstm_model.h5` are legacy and unused.
- **Cross-dataset experiment** (`train/cross_dataset.py`): external set = WELFake minus every article whose cleaned text or normalised title is in ISOT. WELFake's docs say 0 = fake, but its labels are actually 1 = fake (verified against the ISOT overlap), same as this project. Setups A (ISOT only), B (ISOT + external, = served models), C (external only), each scored on the ISOT and external test splits. `/models` returns it as `cross_dataset`, shown on the Models and About pages.
- **Preprocessing** (`services/preprocessing.py`): strips the leading `CITY (Reuters) - ` dateline and source/publishing boilerplate (`BOILERPLATE_PATTERNS`: image credits like "Featured image via … Getty Images", "Via:"/"Read more:" attributions, tweet embeds and @handles, "Reporting/Editing by" credits, the word "Reuters", plus WELFake markers such as NYT briefing lines, newsletter/share prompts and Breitbart footers), each of which occurs almost only in one class; then lowercases, removes URLs/non-letters, drops NLTK stopwords. Used identically at training and inference; changing it requires retraining.
- **Models** (`services/model_manager.py`): loaded once in the FastAPI lifespan from absolute paths. A model that fails to load is skipped and its `/predict` calls return 503; `GET /health` lists loaded models and load errors.
- **Config/DB**: `app/config.py` reads `backend/.env` (git-ignored). `database/db.py` provides `get_db()` for `Depends` and `migrate_db()`, which runs `alembic upgrade head` at startup. Schema changes need a new revision in `backend/migrations/versions/` (`alembic revision --autogenerate -m ...` from `backend/`); `0001` creates the table only if missing so pre-Alembic databases upgrade cleanly. Each row stores `processing_ms`, `source` (`predict`|`compare`) and `comparison_id`. Request logging middleware logs method, path, status and time only (no query strings or article text); `LOG_LEVEL` in `.env`. `SQLAlchemyError` anywhere → 503 via the handler in `main.py`.
- **Explainability** (`services/explainer.py`): linear models → TF-IDF value × coefficient per term (signed, FAKE/REAL; for Naive Bayes the weight is `feature_log_prob_[FAKE] - feature_log_prob_[REAL]`; calibrated models average their fold estimators' weights; `tests/test_ml.py` checks the weights reproduce each estimator's own score); Random Forest → TF-IDF value × feature importance (no direction). Coefficients are cached per loaded model.
- Other endpoints: `POST /compare {text}` (all loaded models + agreement; one row per model saved with `source=compare` and a shared `comparison_id`), `GET /models` (metrics.json + load status), `GET /history` (paginated `{items, total, page, page_size, pages}`; `q` search with LIKE wildcards escaped, `prediction`/`model`/`source` filters, `sort=newest|oldest`; items carry a 280-char `preview`, not the full article), `GET`/`DELETE /history/{id}`, `DELETE /history`, `GET /analytics?start=&end=&model=&source=` (`routes/analytics.py`: summary, gap-filled daily FAKE/REAL counts, per-model breakdown, confidence bands; UTC dates; portable SQL only, no `date_trunc`/`floor`, so it also runs on SQLite), `GET /stats` (counts + avg confidence as a percentage + `predict_count`/`compare_count`), `GET /model-stats` (count per model).

**Frontend:** `src/api.js` is an axios instance with base URL `VITE_API_URL` or `http://127.0.0.1:8000`. `App.jsx` nests all pages under `components/Layout.jsx` (sidebar nav, collapsible on mobile, theme toggle). Pages in `src/pages/`: Home (predict + explanation), Compare → `/compare` (results table with processing time), Explainability → `POST /explain` (not saved) + `GET /models/{m}/features`, Dashboard → `/stats` + `/history?page_size=5` + `/analytics` + `/models` with refresh, Analytics → `/analytics` with date/model/source filters, History → `/history` (search, filters, sort, pagination, detail modal, single delete), Models ("Model performance") → `/models` with dot-plot comparisons, About (methodology; its numbers come from `/models`). Shared UI: `toast/` (`ToastProvider` in `main.jsx`, `useToast()` → `toast.success/error`), `components/Modal.jsx` (`Modal`, `ConfirmDialog`; Escape, focus trap, focus return), `components/Skeleton.jsx`, `ScoreDotPlot` (scores are close together, so dots on a zoomed axis, never truncated bars), `TermList`, `HighlightedText`; `chartUtils.jsx` has `verdictBars`/`verdictSeries` for stacked REAL/FAKE bars and `format.js` has `byModelOrder`, `formatMs`, `formatDateTime`.

- **Theme:** class-based dark mode (`@custom-variant dark` in `index.css`); `theme/ThemeProvider.jsx` toggles `<html class="dark">` and persists to `localStorage`, and an inline script in `index.html` applies it before first paint. Colours are CSS variables exposed as Tailwind colours (`bg-surface`, `text-ink`, `text-ink-2`, `border-line`, `bg-real`, `bg-fake`, `bg-accent`), so most markup needs no `dark:` variants; shared classes (`.page`, `.card`, `.field`, `.btn-primary`, `.notice`, ...) live in `@layer components`. Recharts needs hex values: `theme/tokens.js` mirrors the variables (keep both in sync) and `useChartTokens()` picks the current set.
- **Charts** follow the dataviz palette: REAL = blue, FAKE = orange (validated colour-blind safe in both modes; red/green is avoided). Every chart sits in `ChartCard` (`components/charts.jsx`) with a legend and a "Show table" view; `components/chartUtils.jsx` has `roundedBar` (4px rounded data-end, square base) and `useAxisProps`. Verdicts render via `components/Verdict.jsx` (coloured dot + ink text, never coloured text).
- `src/format.js` holds shared formatters (probabilities never render as 100%/0%) and `MODEL_LABELS`, whose key order is the canonical model order. `components/Explanation.jsx` always shows the not-a-fact-check disclaimer.
- ESLint: the React Compiler rules forbid calling setState synchronously in effects (fetch with `API.get(...).then(set...)` inside `useEffect`), and react-refresh requires component files to export only components (put hooks/helpers in separate modules). Styling is Tailwind v4 via `@tailwindcss/vite`.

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
