# Fake News Detection

[![CI](https://github.com/kambooo/fake_news_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/kambooo/fake_news_detection/actions/workflows/ci.yml)

A web application that classifies English news articles as **FAKE** or **REAL** using classical machine-learning models (TF-IDF + Logistic Regression, calibrated Linear SVM, Random Forest, calibrated Complement Naive Bayes). It explains each prediction with the terms that pushed the model, compares all models on one article, logs every prediction to PostgreSQL and shows analytics over that history.

> The models learn the **writing style** of their training data, not facts. A prediction is a statistical signal, not a fact check.

- **Backend:** FastAPI, SQLAlchemy 2, PostgreSQL, scikit-learn (`backend/`)
- **Frontend:** React 19, Vite, Tailwind CSS v4, Recharts (`frontend/`)
- **Architecture and design notes:** [docs/THESIS_ARCHITECTURE.md](docs/THESIS_ARCHITECTURE.md)

## Features

| Page | What it does |
|---|---|
| Predict | Classify an article with one model; shows the FAKE probability and the top contributing terms |
| Compare | Runs every model on the same article: verdict, confidence, P(FAKE) and processing time per model, plus agreement; each result is saved, marked as a comparison |
| Explainability | Explains one article with any model (highlighted words, not saved) and shows the terms each model weights most overall |
| Dashboard | Totals, models available, FAKE/REAL share, model usage, model F1 and the latest predictions, with a refresh button |
| Analytics | Daily FAKE/REAL counts, per-model breakdown and confidence bands, filterable by date range, model and source |
| History | Search, verdict/model/source filters, date sort and pagination; full-article view and single or full deletion with confirmation |
| Model performance | Test-set metrics (accuracy, precision, recall, F1, ROC-AUC, Brier score, confusion matrix, timing), comparison charts and the cross-dataset experiment |
| About | Datasets, preprocessing, evaluation method and limitations |

Light and dark themes are available; chart colours are colour-blind safe.

## Data and results

The served models are trained on two datasets combined:

- **ISOT Fake News** (`backend/data/Fake.csv`, `True.csv`): 38,302 unique articles after cleaning and deduplication.
- **WELFake** (Verma et al., 2021, CC BY 4.0): 23,883 articles that are **not** already in ISOT. It is downloaded separately (see below) and is not committed.

Each dataset is split 80/20 (stratified, `random_state=42`) and the train splits are concatenated. Results on the combined test set of 12,438 articles:

| Model | Accuracy | F1 (FAKE) | F1 on ISOT test | F1 on WELFake test |
|---|---|---|---|---|
| Linear SVM (calibrated) | 0.937 | 0.931 | 0.958 | 0.890 |
| Logistic Regression | 0.925 | 0.916 | 0.949 | 0.867 |
| Random Forest | 0.893 | 0.879 | 0.929 | 0.806 |
| Naive Bayes (calibrated) | 0.862 | 0.855 | 0.940 | 0.744 |

Source-specific boilerplate (Reuters datelines, image credits, tweet embeds, newsletter footers, etc.) is stripped before training, because it identifies the class almost perfectly and would otherwise inflate the scores. The cross-dataset experiment (Models page) shows that models trained on ISOT alone score 54–61% accuracy on unseen WELFake articles, close to the 56% of always answering REAL, which is why the app uses combined training.

## Quick start with Docker

Requires Docker with Compose.

```bash
docker compose up --build
```

- Frontend: http://localhost:5173
- API: http://localhost:8000 (interactive docs at `/docs`)

The trained models in `backend/ml_models/` are copied into the backend image; no training is needed. Set `POSTGRES_PASSWORD` in a root `.env` file to change the database password (default `postgres`). The API URL is built into the frontend bundle; change the `VITE_API_URL` build argument in `docker-compose.yml` if the API is not on `localhost:8000`.

## Local development

Prerequisites: Python 3.13, Node.js 22+, PostgreSQL 17.

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate              # Linux/macOS: source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env               # then set DATABASE_URL
uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

`DATABASE_URL` uses the psycopg 3 driver, e.g. `postgresql://postgres:PASSWORD@localhost:5432/fake_news_db`. The schema is managed by Alembic migrations, which the API applies at startup (or run `alembic upgrade head`). `CORS_ORIGINS` lists the allowed frontend origins.

### Frontend

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

Set `VITE_API_URL` to use an API other than `http://127.0.0.1:8000`.

### Retraining

```bash
cd backend
python -m data.download_welfake    # 245 MB, checksum-verified, into data/external/
python -m train.train_all          # trains all four models, writes ml_models/*.pkl and metrics.json
python -m train.cross_dataset      # optional: cross-dataset experiment -> ml_models/cross_dataset.json
```

Without WELFake, `train_all` falls back to ISOT only. Changing the preprocessing in `app/services/preprocessing.py` requires retraining.

## Tests

```bash
cd backend && python -m pytest                       # 107 tests; temporary SQLite DB, no PostgreSQL needed
cd backend && python -m pytest tests/test_ml.py      # one file
cd backend && python -m pytest -k history            # tests whose name contains "history"
cd frontend && npm test                              # 64 tests, Vitest + Testing Library (jsdom)
cd frontend && npx vitest run src/pages/History.test.jsx
cd frontend && npm run lint
```

| Suite | File | What it checks |
|---|---|---|
| Backend | `tests/test_api.py` | Every endpoint: predictions for each model, validation errors, comparisons saved per model, history search/filters/sort/pagination/detail/delete, statistics and analytics against hand-computed numbers, CORS |
| Backend | `tests/test_ml.py` | Saved models are fitted TF-IDF pipelines; probabilities are valid; explanation weights reproduce each model's own score; evaluation metrics against a hand-computed example; deduplication and stratified split |
| Backend | `tests/test_preprocessing.py`, `test_explainer.py` | Dateline and boilerplate removal, explanation directions, `/explain` and `/models/{model}/features` |
| Backend | `tests/test_migrations.py` | Fresh and pre-migration databases upgrade (and downgrade) correctly, keeping existing rows |
| Backend | `tests/test_reliability.py` | Database failures give 503 and other errors 500 without leaking details; sessions are rolled back and closed; logs exclude query strings; API docs are served |
| Frontend | `src/App.test.jsx` | Sidebar navigation to every page |
| Frontend | `src/pages/*.test.jsx` | Predict workflow and error messages, Compare, History (filters, search, paging, detail dialog, confirmed delete), Dashboard, Analytics filters, Explainability |
| Frontend | `src/components/*.test.jsx`, `src/toast/*.test.jsx` | Confirmation dialog (focus, Escape, focus trap), notifications, dot plot, highlighting, explanation, chart table view, theme |

GitHub Actions (`.github/workflows/ci.yml`) runs both test suites, the lint and the build on every push and pull request, then builds the Docker Compose stack and checks that the models load, a prediction is saved to PostgreSQL and the frontend is served.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/predict` | `{text, model}` → prediction, probability, explanation; saved to history |
| POST | `/compare` | `{text}` → every model's result, processing time and agreement; saved with `source=compare` |
| GET | `/models` | Metrics, dataset statistics, cross-dataset results, load status |
| GET | `/models/{model}/features?top_n=` | The terms a model weights most overall |
| POST | `/explain` | `{text, model, top_n}` → prediction with explanation; not saved |
| GET | `/history?page=&page_size=&q=&prediction=&model=&source=&sort=` | Saved predictions: search, filters, date sort, pagination |
| GET | `/history/{id}` | One saved prediction with the full article |
| DELETE | `/history/{id}` | Delete one saved prediction |
| DELETE | `/history` | Delete all saved predictions |
| GET | `/stats`, `/model-stats` | Totals and counts per model |
| GET | `/analytics?start=&end=&model=` | Daily counts, per-model breakdown, confidence bands |
| GET | `/health` | Loaded models and load errors |

`model` is one of `logistic`, `svm`, `random_forest`, `naive_bayes`. Article text must be 20–50,000 characters.

## Licence and data credits

- ISOT Fake News Dataset: Ahmed, Traore and Saad, University of Victoria.
- WELFake: Verma, Agrawal, Amorim and Prodan (2021), IEEE Transactions on Computational Social Systems, [doi:10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253), CC BY 4.0.
