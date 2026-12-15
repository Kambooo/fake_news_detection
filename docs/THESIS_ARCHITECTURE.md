# System Architecture: Fake News Detection

This document describes the architecture, data flow, machine-learning pipeline and evaluation design of the fake news detection system. Diagrams use Mermaid and render on GitHub.

## 1. Overview

The system is a three-tier web application:

1. **Presentation tier:** a React single-page application (SPA) built with Vite, styled with Tailwind CSS and charted with Recharts.
2. **Application tier:** a FastAPI service that cleans the text, runs the scikit-learn models, generates explanations and computes analytics.
3. **Data tier:** PostgreSQL, which stores every prediction made through `/predict`. Trained models and their evaluation metrics are files (`backend/ml_models/`) loaded at startup.

Model training happens offline, in separate scripts (`backend/train/`). The API never trains. It only loads the serialized pipelines.

```mermaid
flowchart LR
    user([User / browser])

    subgraph Frontend["React SPA (Vite, nginx in Docker)"]
        pages["Pages: Predict, Compare, Dashboard,<br/>Analytics, History, Models, About"]
        api_client["api.js (axios)"]
        pages --> api_client
    end

    subgraph Backend["FastAPI service"]
        routes["Routes<br/>prediction.py, analytics.py"]
        schemas["Pydantic schemas<br/>(validation)"]
        predictor["predictor.py"]
        prep["preprocessing.py"]
        explainer["explainer.py"]
        manager["model_manager.py"]
        routes --> schemas
        routes --> predictor
        predictor --> prep
        predictor --> manager
        predictor --> explainer
    end

    files[("ml_models/<br/>*.pkl, metrics.json,<br/>cross_dataset.json")]
    db[("PostgreSQL<br/>predictions")]

    subgraph Offline["Offline training (backend/train)"]
        data[("ISOT CSVs +<br/>WELFake CSV")]
        train["train_all.py / common.py"]
        cross["cross_dataset.py"]
        data --> train
        data --> cross
    end

    user --> pages
    api_client -- "HTTP / JSON" --> routes
    routes -- "SQLAlchemy session" --> db
    manager -- "load at startup" --> files
    train -- "joblib + JSON" --> files
    cross -- "JSON" --> files
```

### Technology choices

| Concern | Choice | Reason |
|---|---|---|
| API | FastAPI + Pydantic v2 | Typed request/response schemas, automatic validation and OpenAPI docs |
| Persistence | PostgreSQL via SQLAlchemy 2 (psycopg 3) | Relational history for analytics; ORM keeps the SQL portable (tests run on SQLite) |
| Models | scikit-learn `Pipeline(TfidfVectorizer, classifier)` | Fast on CPU, interpretable linear weights, vectorizer saved together with the model |
| Frontend | React 19 + Vite + Tailwind v4 + Recharts | Component model, fast builds, CSS-variable theming for light/dark mode |
| Deployment | Docker Compose (postgres, backend, nginx frontend) | One command reproduces the whole system |

## 2. Prediction request flow

`POST /predict` validates the input, cleans the text with the same function used in training, runs the selected pipeline, explains the result and saves it.

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as React (Home page)
    participant API as FastAPI /predict
    participant V as Pydantic schema
    participant P as predictor.py
    participant C as preprocessing.clean_text
    participant M as model pipeline (TF-IDF + clf)
    participant E as explainer.py
    participant DB as PostgreSQL

    U->>FE: paste article, choose model
    FE->>API: POST /predict {text, model}
    API->>V: validate (20–50,000 chars, known model)
    alt invalid input
        V-->>FE: 422 with error detail
    end
    API->>P: predict_news(text, model)
    P->>C: clean_text(text)
    C-->>P: cleaned tokens
    alt cleaned text empty
        P-->>FE: 422 "no usable words"
    end
    P->>M: predict_proba([cleaned])
    M-->>P: P(FAKE)
    P->>E: explain(pipeline, cleaned)
    E-->>P: top terms with weights
    P-->>API: prediction, confidence, fake_probability, explanation
    API->>DB: INSERT prediction row (session from Depends(get_db))
    alt database unavailable
        DB-->>FE: 503 "Database unavailable"
    end
    API-->>FE: 200 JSON
    FE-->>U: verdict, probability bar, explanation, disclaimer
```

Confidence is the probability of the predicted class: `max(P(FAKE), 1 − P(FAKE))`. Because every model exposes `predict_proba` (the SVM is calibrated), confidence is a real probability rather than a scaled decision score.

`POST /compare` follows the same path for every loaded model, saves one row per model with `source = compare` and a shared `comparison_id`, and adds an agreement summary (`unanimous`, `majority`, `split`) and the mean FAKE probability.

### Error handling

| Condition | Status | Where |
|---|---|---|
| Text too short/long, unknown model | 422 | Pydantic schema |
| Text has no words left after cleaning | 422 | `EmptyTextError` in the route |
| Requested model failed to load | 503 | `ModelUnavailableError` |
| Any `SQLAlchemyError` | 503 | exception handler in `main.py` |
| Anything else | 500 (generic message) | exception handler in `main.py` |

## 3. Text preprocessing

The same `clean_text` function runs at training and at inference time, so the model never sees text that was cleaned differently.

```mermaid
flowchart TD
    raw["Raw article text"] --> dl["Strip leading dateline<br/>'WASHINGTON (Reuters) - ', 'CITY — ', 'Monday, 3 Jan 2017'"]
    dl --> bp["Remove source boilerplate<br/>(BOILERPLATE_PATTERNS)"]
    bp --> lower["Lowercase"]
    lower --> url["Remove URLs"]
    url --> letters["Replace non-letters with spaces"]
    letters --> stop["Drop NLTK English stopwords"]
    stop --> clean["Cleaned text → TF-IDF"]
```

**Why boilerplate removal matters.** In ISOT, almost every real article starts with a `CITY (Reuters) -` dateline and almost every fake one carries markers such as "Featured image via Getty Images", embedded tweets or `21st Century Wire` signatures. WELFake has its own markers (New York Times briefing lines, Breitbart footers, newsletter prompts). A model can reach near-perfect accuracy by learning these markers alone, which says nothing about the article's content. The patterns were found by comparing phrase frequencies per class and the most common opening and closing 4-grams of articles, then removed.

## 4. Training pipeline

```mermaid
flowchart TD
    isot[("ISOT<br/>Fake.csv + True.csv<br/>44,898 articles")] --> clean1["clean_text"]
    clean1 --> dedup1["Drop empty, conflicting-label<br/>and duplicate articles<br/>→ 38,302"]
    dedup1 --> split1["Stratified 80/20 split<br/>random_state = 42"]

    wel[("WELFake<br/>72,134 articles")] --> clean2["clean_text"]
    clean2 --> overlap["Remove articles whose cleaned text<br/>or normalised title is in ISOT<br/>(44,220 removed)"]
    overlap --> dedup2["Drop conflicting and duplicate<br/>→ 23,883"]
    dedup2 --> split2["Stratified 80/20 split<br/>random_state = 42"]

    split1 -- "train" --> trainset["Combined train set<br/>49,747 articles"]
    split2 -- "train" --> trainset
    split1 -- "test" --> testset["Combined test set<br/>12,438 articles"]
    split2 -- "test" --> testset

    trainset --> fit["Fit Pipeline(TfidfVectorizer, classifier)<br/>vectorizer fitted on train split only"]
    fit --> lr["Logistic Regression"]
    fit --> svm["CalibratedClassifierCV(LinearSVC,<br/>sigmoid, cv=5)"]
    fit --> rf["Random Forest (200 trees)"]
    fit --> nb["CalibratedClassifierCV(ComplementNB,<br/>sigmoid, cv=5)"]

    lr & svm & rf & nb --> eval["Evaluate on combined test set<br/>and on each dataset's test split"]
    testset --> eval
    eval --> pkl[("ml_models/*.pkl<br/>joblib, compress=3")]
    eval --> metrics[("ml_models/metrics.json")]
```

Design decisions that prevent data leakage:

- **Deduplicate before splitting.** ISOT has about 5,900 duplicate articles; without deduplication, copies of a test article would appear in the training set.
- **Remove the ISOT overlap from WELFake.** WELFake partly contains ISOT. Matching on both the cleaned text and the normalised title removes articles that would otherwise appear in both datasets.
- **Fit TF-IDF on the train split only.** The vectorizer is part of each saved `Pipeline`, so its vocabulary and IDF weights come only from training data and travel with the model.
- **One shared split.** All four models use the same split, so their metrics are directly comparable.

TF-IDF settings: `max_features=50,000`, word uni- and bi-grams, `min_df=2`, sublinear term frequency.

**Labels.** 1 = FAKE, 0 = REAL. WELFake's documentation says 0 = fake, but its data uses 1 = fake. This was verified against the articles it shares with ISOT.

### Evaluation metrics

For each model, `metrics.json` stores accuracy, precision, recall, F1 (FAKE as the positive class), ROC-AUC, the Brier score (mean squared error of the FAKE probability, which also reflects calibration), the confusion matrix, per-class precision/recall/F1, training time and batch inference time per article. These are reported for the combined test set and separately for each dataset's test split. The Models page shows them.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| Linear SVM (calibrated) | 0.937 | 0.919 | 0.943 | 0.931 | 0.982 | 0.048 |
| Logistic Regression | 0.925 | 0.914 | 0.918 | 0.916 | 0.979 | 0.059 |
| Random Forest | 0.893 | 0.885 | 0.874 | 0.879 | 0.963 | 0.098 |
| Naive Bayes (calibrated) | 0.862 | 0.805 | 0.913 | 0.855 | 0.929 | 0.102 |

No hyperparameters were tuned: every model uses scikit-learn defaults except the settings named above, so the comparison reflects the algorithms with standard settings rather than their best achievable scores. Naive Bayes, the classic text baseline, has the highest recall but the lowest precision, and its F1 drops most on the WELFake test split (0.744, against 0.940 on ISOT).

## 5. Cross-dataset experiment

A classifier trained and tested on a single dataset can score highly by learning that dataset's quirks. To measure generalisation, `train/cross_dataset.py` trains each model in three setups and scores each on both test splits:

```mermaid
flowchart LR
    subgraph Train["Training data"]
        A["A: ISOT only"]
        B["B: ISOT + WELFake<br/>(served by the app)"]
        C["C: WELFake only"]
    end
    subgraph Test["Test splits (held out)"]
        TI["ISOT test"]
        TW["WELFake test"]
    end
    A --> TI & TW
    B --> TI & TW
    C --> TI & TW
    TI & TW --> out[("cross_dataset.json<br/>→ Models and About pages")]
```

Setup A scores well on ISOT but only 54–61% accuracy on WELFake, close to the 56% of always answering REAL. The ISOT-only models therefore do not transfer to news from other sources. Setup B keeps most of the in-domain performance and substantially improves the external score, so the app serves the setup-B models.

## 6. Explainability

The explanation shows which words in the article moved the model's output. It is a statistical signal, not fact verification, and the UI always says so.

| Model | Term contribution | Direction |
|---|---|---|
| Logistic Regression | TF-IDF value × coefficient | Signed: positive → FAKE, negative → REAL |
| Calibrated Linear SVM | TF-IDF value × mean coefficient of the 5 calibration folds | Signed |
| Random Forest | TF-IDF value × feature importance | Unsigned (importance only) |

Coefficients are computed once per loaded model and cached.

## 7. Data model

Only predictions are persisted. Training metrics are versioned files, not database rows. The schema is versioned with Alembic (`backend/migrations`); the API applies pending migrations at startup. A comparison is stored as one row per model sharing a `comparison_id`, so analytics can include or exclude comparisons with the `source` filter.

```mermaid
erDiagram
    PREDICTIONS {
        int id PK
        text article "original article text"
        string prediction "FAKE or REAL"
        float confidence "probability of the predicted class, 0-1"
        string model "logistic | svm | random_forest | naive_bayes"
        float processing_ms "cleaning + model time, NULL for old rows"
        string source "predict | compare"
        string comparison_id "groups the rows of one comparison"
        datetime created_at "UTC, set on insert, indexed"
    }
```

The analytics endpoint aggregates this table on the fly: totals and average confidence, daily FAKE/REAL counts (missing days filled with zeros, at most 731 days), counts per model and counts per confidence band (50–60% … 90–100%). It uses only portable SQL (`CASE` expressions and `GROUP BY`) so the same code runs on PostgreSQL in production and SQLite in the tests.

## 8. Backend structure

```mermaid
flowchart TD
    main["app/main.py<br/>lifespan: load models, create tables<br/>CORS, exception handlers"]
    main --> r1["routes/prediction.py<br/>/predict /compare /models<br/>/history /stats /model-stats"]
    main --> r2["routes/analytics.py<br/>/analytics"]
    r1 & r2 --> sch["schemas/*.py"]
    r1 & r2 --> dbm["database/db.py, models.py<br/>engine, get_db(), Prediction"]
    r1 --> pr["services/predictor.py"]
    pr --> pp["services/preprocessing.py"]
    pr --> mm["services/model_manager.py"]
    pr --> ex["services/explainer.py"]
    cfg["app/config.py<br/>.env: DATABASE_URL, CORS_ORIGINS"] --> main
    cfg --> dbm
    tr["train/common.py, external.py"] --> pp
```

The training code imports `clean_text` from the application package, so training and serving cannot drift apart.

## 9. Frontend structure

```mermaid
flowchart TD
    main["main.jsx"] --> theme["ThemeProvider<br/>(light/dark, localStorage)"]
    theme --> app["App.jsx (React Router)"]
    app --> layout["Layout.jsx<br/>sidebar, theme toggle"]
    layout --> home["Home<br/>/predict"]
    layout --> compare["Compare<br/>/compare"]
    layout --> explain["Explainability<br/>/explain, /models/{m}/features"]
    layout --> dash["Dashboard<br/>/stats, /history, /analytics, /models"]
    layout --> analytics["Analytics<br/>/analytics"]
    layout --> history["History<br/>/history"]
    layout --> models["Model performance<br/>/models"]
    layout --> about["About<br/>/models"]

    home & compare & explain --> verdict["Verdict, Explanation, TermList,<br/>HighlightedText"]
    dash & analytics & models --> charts["charts.jsx, ScoreDotPlot<br/>ChartCard, Legend, DataTable, StatTile"]
    history --> modal["Modal, ConfirmDialog"]
    models & about --> cross["CrossDataset"]
    home & compare & explain & dash & analytics & history & models & about --> api["api.js (axios)"]
    main --> toast["ToastProvider<br/>(notifications)"]
```

Colours are CSS variables mapped to Tailwind classes, so components need no dark-mode variants. Charts use a colour-blind-safe blue (REAL) / orange (FAKE) pair, and every chart has a legend and a table view. Model scores are drawn as dot plots rather than bars: the scores lie close together (0.86–0.94 accuracy), and bars would either hide the differences (axis from 0) or exaggerate them (truncated axis); the dot plots print their axis range. Highlighted words in explanations are marked by colour and by underline style (solid for FAKE, dotted for REAL), so they do not rely on colour alone. Loading states use skeleton placeholders, destructive actions need confirmation in a modal dialog, and outcomes are reported with notifications announced to screen readers.

## 10. Deployment

```mermaid
flowchart LR
    browser([Browser]) -- ":5173" --> nginx["frontend<br/>nginx serving the built SPA"]
    browser -- ":8000 (API calls)" --> api["backend<br/>uvicorn + FastAPI<br/>models baked into image"]
    api -- "db:5432" --> pg[("db<br/>postgres:17<br/>volume pgdata")]
```

`docker compose up --build` starts the three services. The backend waits for PostgreSQL's health check, and the frontend's API URL is set at build time (`VITE_API_URL`).

## 11. Testing

| Layer | Tool | Covered |
|---|---|---|
| Backend API | pytest + FastAPI `TestClient`, temporary SQLite database | Every endpoint (success, validation errors, empty-after-cleaning), comparisons saved per model, history search/filters/sort/pagination/detail/delete, statistics and analytics against hand-computed numbers, CORS, OpenAPI documentation |
| Machine learning | pytest | Saved models are fitted TF-IDF pipelines with valid probabilities; explanation weights reproduce each model's own decision score (so explanations add up to what the model computed); evaluation metrics against a hand-computed example; deduplication and stratified, reproducible split; dateline and boilerplate removal |
| Database and reliability | pytest | Migrations on fresh and pre-migration databases; lost database connections give 503 and other errors 500 without leaking details; sessions are rolled back and closed; request logs exclude query strings |
| Frontend | Vitest + Testing Library (jsdom), API mocked | Navigation to every page; prediction workflow and error messages; Compare, History (filters, debounced search, paging, detail dialog, confirmed delete), Dashboard, Analytics and Explainability pages; dialog focus handling; notifications; formatters, charts' table view, theme |
| System | GitHub Actions + Docker Compose | Builds the full stack on every push; checks all models load, a prediction is persisted in PostgreSQL and the SPA is served |

## 12. Limitations

- The models learn the style of their training sources (mostly US political news from the mid-2010s), not the truth of claims. Articles in other styles, languages or time periods may be misclassified.
- Bag-of-words features ignore word order beyond bigrams and cannot check facts against external knowledge.
- Labels are per source, not per claim: a true sentence published on a site labelled "fake" is still labelled fake.
- Analytics describe the predictions made through this app, not the prevalence of fake news.
