# Fake News Detection System: Design, Implementation and Evaluation

This document is the technical description of the system for the engineering thesis. It covers the objectives and requirements, the architecture, the data and machine-learning method, the results, the implementation of the backend and frontend, testing, limitations and further work. All numbers come from the files the system produced (`backend/ml_models/metrics.json` and `cross_dataset.json`); nothing is estimated. Diagrams use Mermaid and render on GitHub.

Related documents: [API reference](API.md), [user manual](USER_MANUAL.md), [README](../README.md) (installation and commands).

## Contents

1. [Introduction and objectives](#1-introduction-and-objectives)
2. [Requirements](#2-requirements)
3. [System architecture](#3-system-architecture)
4. [Technology choices](#4-technology-choices)
5. [Database design](#5-database-design)
6. [Datasets](#6-datasets)
7. [Text preprocessing](#7-text-preprocessing)
8. [Feature extraction: TF-IDF](#8-feature-extraction-tf-idf)
9. [Classification algorithms](#9-classification-algorithms)
10. [Training and evaluation method](#10-training-and-evaluation-method)
11. [Results](#11-results)
12. [Explainability](#12-explainability)
13. [Backend implementation](#13-backend-implementation)
14. [Frontend implementation](#14-frontend-implementation)
15. [Testing](#15-testing)
16. [Limitations](#16-limitations)
17. [Future development](#17-future-development)
18. [Implemented and planned features](#18-implemented-and-planned-features)

## 1. Introduction and objectives

Fake news is false or misleading content presented as news. Checking claims by hand does not scale, so automatic classifiers are studied as a first filter: they flag articles whose wording resembles known fake news, and a person then checks them. This project builds such a classifier as a complete web application and evaluates how far its results can be trusted.

Objectives:

1. Train and compare several classical text classifiers that label an English news article as FAKE or REAL, and compare them with a fine-tuned transformer model (DistilBERT).
2. Evaluate them without data leakage, and measure whether they generalise beyond the dataset they were trained on.
3. Explain each prediction by showing the words that influenced it, and state clearly that this is not fact checking.
4. Provide a web application to classify articles, compare models, browse saved predictions and analyse them.
5. Make the system reproducible: one command to run it, automated tests and continuous integration.

The main finding, reported in §11, is that models trained on one popular dataset (ISOT) reach 95–98% accuracy on its own test split but only 54–61% on articles from other sources. Fine-tuned DistilBERT reaches 99.6% on ISOT and still only 66% on other sources. The served models are therefore trained on two datasets.

## 2. Requirements

### Functional requirements

| ID | Requirement | Status |
|---|---|---|
| F1 | Classify a pasted article as FAKE or REAL with a chosen model and show the probability | Implemented (`POST /predict`, Predict page) |
| F2 | Offer at least three different classification algorithms | Implemented: four TF-IDF models, plus DistilBERT (F11) |
| F3 | Run all models on the same article and show where they agree or disagree | Implemented (`POST /compare`, Compare page) |
| F4 | Explain a prediction with the terms that influenced it | Implemented (explanation in every prediction, Explainability page) |
| F5 | Show the terms each model weights most overall | Implemented (`GET /models/{model}/features`) |
| F6 | Save every prediction with its model, confidence, time and processing time | Implemented (PostgreSQL `predictions` table) |
| F7 | Browse saved predictions with search, filters, sorting and pagination; view and delete single entries; clear all | Implemented (History page) |
| F8 | Show statistics and charts of saved predictions, filterable by date, model and source | Implemented (Dashboard, Analytics pages) |
| F9 | Show each model's test-set metrics and the cross-dataset experiment | Implemented (Model performance page) |
| F10 | Describe the datasets, method and limitations in the application | Implemented (About page) |
| F11 | Classify with a transformer model (DistilBERT) | Implemented as an optional model: served when PyTorch and the fine-tuned weights are installed locally (§9) |

### Non-functional requirements

| ID | Requirement | How it is met |
|---|---|---|
| N1 | Valid probabilities | Every model exposes calibrated `predict_proba`; no confidence is derived from a scaled decision score, and the UI never shows 0% or 100% |
| N2 | No data leakage between training and test data | Deduplication before splitting, ISOT overlap removed from WELFake, TF-IDF fitted on the training split only (§10) |
| N3 | Response time | Cleaning and classification take about 1–40 ms per article on a laptop CPU for the TF-IDF models, depending on the model and article length (measured `processing_ms`). DistilBERT takes about 13 ms on a GPU and 54 ms on a CPU, plus its explanation (§11) |
| N4 | Input validation | Text of 20–50,000 characters, known model names; invalid input returns 422 with a message |
| N5 | Fault tolerance | A model that fails to load is reported and only its requests fail (503); database errors return 503; unexpected errors return 500 without internal details |
| N6 | Privacy of logs | Request logs contain method, path, status and duration only, never article text or query strings |
| N7 | Accessibility | Colour-blind-safe palette, verdicts never shown by colour alone, keyboard-usable dialogs with focus handling, table view for every chart, notifications announced to screen readers, reduced-motion support |
| N8 | Reproducibility | Fixed random seeds, pinned dependency versions, Docker Compose stack, schema migrations |
| N9 | Maintainability | Automated backend and frontend tests and lint, run by GitHub Actions on every push |
| N10 | Security | CORS limited to configured origins; ORM queries with bound parameters; search wildcards escaped. There is no authentication: the system is a single-user prototype and must not be exposed publicly as is |

## 3. System architecture

The system has three tiers:

1. **Presentation tier:** a React single-page application (SPA).
2. **Application tier:** a FastAPI service that cleans the text, runs the models, generates explanations and computes statistics.
3. **Data tier:** PostgreSQL, which stores the predictions. Trained models and their evaluation results are files (`backend/ml_models/`) loaded at startup.

Training runs offline in separate scripts (`backend/train/`). The API never trains; it only loads the saved pipelines.

```mermaid
flowchart LR
    user([User / browser])

    subgraph Frontend["React SPA (Vite, nginx in Docker)"]
        pages["Pages: Predict, Compare, Explainability,<br/>Dashboard, Analytics, History,<br/>Model performance, About"]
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
        transformer["transformer_model.py<br/>(optional, PyTorch)"]
        routes --> schemas
        routes --> predictor
        predictor --> prep
        predictor --> manager
        predictor --> explainer
        manager --> transformer
    end

    files[("ml_models/<br/>*.pkl, distilbert/,<br/>metrics.json, cross_dataset.json")]
    db[("PostgreSQL<br/>predictions")]

    subgraph Offline["Offline training (backend/train)"]
        data[("ISOT CSVs +<br/>WELFake CSV")]
        train["train_all.py / common.py"]
        cross["cross_dataset.py"]
        bert["train_distilbert.py<br/>(GPU)"]
        data --> train
        data --> cross
        data --> bert
    end

    user --> pages
    api_client -- "HTTP / JSON" --> routes
    routes -- "SQLAlchemy session" --> db
    manager -- "load at startup" --> files
    train -- "joblib + JSON" --> files
    cross -- "JSON" --> files
    bert -- "weights + JSON" --> files
```

### Deployment

```mermaid
flowchart LR
    browser([Browser]) -- ":5173" --> nginx["frontend<br/>nginx serving the built SPA"]
    browser -- ":8000 (API calls)" --> api["backend<br/>uvicorn + FastAPI<br/>models baked into image"]
    api -- "db:5432" --> pg[("db<br/>postgres:17<br/>volume pgdata")]
```

`docker compose up --build` starts the three services. The backend waits for PostgreSQL's health check and applies database migrations at startup. The frontend's API URL is set at build time (`VITE_API_URL`). The database has no host port, so it does not clash with a local PostgreSQL installation. The Docker image contains the four TF-IDF models only: PyTorch and the 269 MB DistilBERT weights would multiply the image size, and the weights are not stored in Git. DistilBERT is served when the backend runs locally with them installed (README, "Optional: DistilBERT").

## 4. Technology choices

| Concern | Choice | Reason |
|---|---|---|
| API | FastAPI 0.168 + Pydantic v2 | Typed request and response schemas, automatic validation, generated OpenAPI documentation |
| Persistence | PostgreSQL 17 via SQLAlchemy 2.1 (psycopg 3) | Relational history suits filtering and aggregation; the ORM keeps the SQL portable, so tests run on SQLite |
| Schema changes | Alembic | Versioned migrations applied at startup; existing data is kept |
| Machine learning | scikit-learn 1.10 `Pipeline(TfidfVectorizer, classifier)` | Trains in about a minute on a CPU, predicts in under a millisecond per article, gives interpretable weights, and saves the vectorizer together with the model |
| Transformer model (optional) | PyTorch 2.11 (CUDA 12.8) + Hugging Face Transformers 5.27, `distilbert-base-uncased` | DistilBERT keeps about 97% of BERT's language-understanding performance at 60% of its size, so it fine-tunes on a 6 GB consumer GPU and runs on a CPU |
| Text cleaning | NLTK stopword list and regular expressions | Simple, deterministic and identical at training and inference time |
| Frontend | React 19, Vite 8, React Router | Component model, fast development builds |
| Styling and charts | Tailwind CSS v4, Recharts | Utility classes on CSS variables give light and dark themes without duplicate styles; Recharts renders accessible SVG charts |
| Tests | pytest, FastAPI `TestClient`; Vitest, Testing Library | Tests call the real API and render real components with the API mocked |
| Deployment | Docker Compose; GitHub Actions | One command reproduces the system; every push is tested |

Classical models were chosen over deep learning for the first version because they train on a CPU in minutes, are fast to serve, and their weights can be read directly, which makes the explanations exact (§12). DistilBERT was added afterwards as an optional fifth model, to measure what a pretrained language model gains over bag-of-words features, at the cost of a GPU for training and slower, approximate explanations.

## 5. Database design

Only predictions are stored. Training metrics are versioned files, not database rows. The schema is managed by Alembic (`backend/migrations/versions`):

- `0001_initial` creates the `predictions` table if it does not exist, so databases created before Alembic upgrade cleanly.
- `0002_prediction_metadata` adds `processing_ms`, `source` (default `predict` for existing rows) and `comparison_id`, and indexes `created_at` and `comparison_id`.

```mermaid
erDiagram
    PREDICTIONS {
        int id PK
        text article "original article text"
        string prediction "FAKE or REAL"
        float confidence "probability of the predicted class, 0-1"
        string model "logistic | svm | random_forest | naive_bayes | distilbert"
        float processing_ms "cleaning + model time, NULL for old rows"
        string source "predict | compare"
        string comparison_id "groups the rows of one comparison"
        datetime created_at "UTC, set on insert, indexed"
    }
```

A comparison is stored as one row per model sharing a `comparison_id`. This keeps one row per model decision, so per-model statistics need no special cases, and the `source` filter can include or exclude comparisons. Explanations from the Explainability page are not stored.

`created_at` is indexed because the history is sorted and the analytics are filtered by date. Search uses `LIKE` with escaped wildcards; for a much larger table, a PostgreSQL full-text index would be the next step.

The analytics endpoint aggregates the table on request: totals and average confidence, daily FAKE/REAL counts (missing days filled with zeros, at most 731 days), counts per model and counts per confidence band (50–60% … 90–100%). It uses portable SQL only (`CASE` and `GROUP BY`, no `date_trunc`), so the same code runs on PostgreSQL and on SQLite in the tests.

## 6. Datasets

| | ISOT Fake News | WELFake (non-ISOT part) |
|---|---|---|
| Source | Ahmed, Traore and Saad, University of Victoria | Verma et al. (2021), Zenodo, CC BY 4.0 |
| Raw articles | 44,898 | 72,134 |
| Empty after cleaning | 732 | 933 |
| Also in ISOT (removed) | – | 44,220 |
| Exact duplicates removed | 5,864 | 3,098 |
| Conflicting labels removed | 0 | 0 |
| **Articles used** | **38,302** (17,381 fake, 20,921 real) | **23,883** (10,461 fake, 13,422 real) |
| Test split (20%) | 7,661 | 4,777 |

ISOT collects real articles from Reuters and fake articles from sites flagged by PolitiFact and Wikipedia, mostly US politics from the mid-2010s. WELFake merges four earlier datasets, one of which is ISOT. Removing every WELFake article whose cleaned text or normalised title appears in ISOT leaves 23,883 articles from other sources, which serve as an external test set and as additional training data.

**Labels.** The project uses 1 = FAKE and 0 = REAL. The WELFake documentation states 0 = fake, but the data uses 1 = fake; this was verified on the articles it shares with ISOT, whose labels are known.

Labels in both datasets are assigned per source, not per claim: every article from a site judged unreliable is labelled fake. §16 discusses what this means.

## 7. Text preprocessing

The same `clean_text` function (`app/services/preprocessing.py`) runs at training and at inference time, and the training code imports it from the application package, so the two can never differ.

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

**Why boilerplate is removed.** In ISOT, almost every real article starts with a `CITY (Reuters) -` dateline, and many fake ones carry markers such as "Featured image via Getty Images", embedded tweets or `21st Century Wire` signatures. WELFake has its own markers (New York Times briefing lines, Breitbart footers, newsletter prompts). A model can reach near-perfect accuracy by learning these markers alone, which says nothing about the article's content and fails on any article without them. The patterns were found by comparing phrase frequencies per class and the most common opening and closing 4-grams of each class, then removed with regular expressions. §12 shows that some source traces remain.

Stemming and lemmatisation are not applied, so the terms in explanations are the words as written.

DistilBERT gets a lighter version, `prepare_transformer_text`: the dateline, the boilerplate and URLs are removed in the same way, but case, punctuation and stopwords are kept, because the model's tokenizer and pretraining rely on full sentences. Both versions are computed from the same deduplicated articles, so all five models are trained and tested on the same split.

## 8. Feature extraction: TF-IDF

Each article becomes a sparse vector with one value per vocabulary term. TF-IDF (term frequency–inverse document frequency) gives a term a high value when it is frequent in the article but rare in the collection:

$$\text{tfidf}(t, d) = \big(1 + \ln \text{tf}(t, d)\big) \cdot \left(\ln \frac{1 + n}{1 + \text{df}(t)} + 1\right)$$

where tf is the count of term *t* in article *d* (sublinear scaling replaces it with 1 + ln tf), *n* is the number of training articles and df is the number of training articles containing *t*. Each vector is then L2-normalised, so long and short articles are comparable.

Settings: word unigrams and bigrams, terms in at least 2 training articles (`min_df=2`), the 50,000 most frequent terms kept, sublinear term frequency.

The vectorizer is the first step of each saved `Pipeline`, so it is fitted on the training split only and travels with its model. The test split is transformed with the vocabulary and IDF weights learned from training data, as new articles are in production.

## 9. Classification algorithms

All five classifiers output P(FAKE). Apart from the settings below, the four TF-IDF models use scikit-learn defaults; no hyperparameters were tuned, so the comparison shows the algorithms with standard settings, not their best achievable scores.

| Model | Configuration | How it decides |
|---|---|---|
| Logistic Regression | `LogisticRegression(max_iter=1000)`, L2 regularisation, C = 1 | A weighted sum of the TF-IDF values passed through the logistic function gives P(FAKE) directly |
| Linear SVM (calibrated) | `CalibratedClassifierCV(LinearSVC(C=1), method="sigmoid", cv=5)` | A linear SVM finds the maximum-margin separating hyperplane; its decision score is not a probability, so Platt scaling (a sigmoid fitted on held-out folds) converts it. The five fold models are averaged |
| Random Forest | `RandomForestClassifier(n_estimators=200)` | 200 decision trees, each grown on a bootstrap sample with a random subset of features at each split; P(FAKE) is the average of the trees' votes. Non-linear, but much larger and slower |
| Naive Bayes (calibrated) | `CalibratedClassifierCV(ComplementNB(alpha=1), method="sigmoid", cv=5)` | Complement Naive Bayes, a variant suited to text, estimates each term's weight from the other class's term counts; its probabilities are known to be badly calibrated, hence the sigmoid calibration |

Naive Bayes is the classic baseline for text classification, logistic regression and linear SVMs are the usual strong linear models for TF-IDF features, and Random Forest represents a non-linear ensemble.

### DistilBERT (optional)

DistilBERT is a 6-layer transformer (66 million parameters) distilled from BERT and pretrained on English books and Wikipedia. Unlike TF-IDF, it reads the words in order and represents each one in the context of the whole passage. `train/train_distilbert.py` fine-tunes `distilbert-base-uncased` with a classification head:

| Setting | Value |
|---|---|
| Input | `prepare_transformer_text` (§7), truncated to the first 256 tokens (about 200 words) |
| Optimiser | AdamW, learning rate 3·10⁻⁵, weight decay 0.01, gradient clipping at 1.0 |
| Schedule | Linear warm-up over the first 6% of steps, then linear decay; 2 epochs, batch size 16, seed 42 |
| Calibration | Temperature scaling: the logits are divided by a temperature *T* fitted on a held-out 10% of the training split (stratified); for the served model *T* = 1.80 |
| Hardware | NVIDIA GTX 1660 (6 GB), 32-bit floats; mixed precision was 4.7 times slower on this GPU, which has no tensor cores |

The truncation is a real limitation: a long article is judged on its beginning only. Temperature scaling was needed because the fine-tuned network was over-confident; *T* > 1 softens its probabilities without changing any prediction. As with the TF-IDF models, no hyperparameters were tuned on the test data.

## 10. Training and evaluation method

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

Measures against data leakage:

- **Deduplicate before splitting.** ISOT contains 5,864 duplicate articles; without deduplication, copies of test articles would be in the training set and inflate the scores.
- **Remove the ISOT overlap from WELFake.** Matching on both the cleaned text and the normalised title removes articles that would otherwise appear in both datasets.
- **Fit TF-IDF on the training split only** (§8).
- **One shared split.** All models use the same split, so their results are directly comparable. Each dataset is split separately and stratified, so both datasets and both classes are represented in the same proportions in training and test data.
- **DistilBERT's calibration data comes from the training split.** It is fine-tuned on 90% of the training split (44,772 articles) and its temperature is fitted on the remaining 10% (4,975); the test split is used only for the final evaluation.

### Metrics

FAKE is the positive class. For each model, `metrics.json` records:

- **Accuracy**, the share of correct predictions.
- **Precision**, the share of articles labelled FAKE that are fake, and **recall**, the share of fake articles that were found.
- **F1**, the harmonic mean of precision and recall.
- **ROC-AUC**, the probability that a random fake article gets a higher P(FAKE) than a random real one; it does not depend on the 0.5 threshold.
- **Brier score**, the mean squared difference between P(FAKE) and the true label (0 is perfect); unlike the others it also penalises over- or under-confident probabilities.
- The confusion matrix, per-class precision/recall/F1, training time and batch inference time per article.

They are computed on the combined test set and separately on each dataset's test split.

### Cross-dataset experiment

A classifier trained and tested on one dataset can score highly by learning that dataset's quirks. `train/cross_dataset.py` trains each TF-IDF model in three setups, and `train/train_distilbert.py --setups B A C` does the same for DistilBERT; each is scored on both test splits:

```mermaid
flowchart LR
    subgraph Train["Training data"]
        A["A: ISOT only"]
        B["B: ISOT + WELFake<br/>(served by the app)"]
        C["C: WELFake only"]
    end
    subgraph Test["Test splits (held out)"]
        TI["ISOT test (7,661)"]
        TW["WELFake test (4,777)"]
    end
    A --> TI & TW
    B --> TI & TW
    C --> TI & TW
    TI & TW --> out[("cross_dataset.json<br/>→ Models and About pages")]
```

## 11. Results

### Combined test set (12,438 articles)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| DistilBERT (fine-tuned) | 0.986 | 0.990 | 0.978 | 0.984 | 0.999 | 0.011 |
| Linear SVM (calibrated) | 0.937 | 0.919 | 0.943 | 0.931 | 0.982 | 0.048 |
| Logistic Regression | 0.925 | 0.914 | 0.918 | 0.916 | 0.979 | 0.059 |
| Random Forest | 0.893 | 0.885 | 0.874 | 0.879 | 0.963 | 0.098 |
| Naive Bayes (calibrated) | 0.862 | 0.805 | 0.913 | 0.855 | 0.929 | 0.102 |

Confusion matrices (rows: true class; columns: predicted REAL, predicted FAKE; 6,870 real and 5,568 fake articles):

| Model | Real → REAL | Real → FAKE | Fake → REAL | Fake → FAKE |
|---|---|---|---|---|
| DistilBERT | 6,813 | 57 | 120 | 5,448 |
| Linear SVM | 6,406 | 464 | 318 | 5,250 |
| Logistic Regression | 6,389 | 481 | 457 | 5,111 |
| Random Forest | 6,238 | 632 | 703 | 4,865 |
| Naive Bayes | 5,636 | 1,234 | 484 | 5,084 |

F1 per test split:

| Model | ISOT test | WELFake test |
|---|---|---|
| DistilBERT | 0.993 | 0.968 |
| Linear SVM | 0.958 | 0.890 |
| Logistic Regression | 0.949 | 0.867 |
| Random Forest | 0.929 | 0.806 |
| Naive Bayes | 0.940 | 0.744 |

Training time and batch inference time. The TF-IDF models were measured on the development computer's CPU (Intel Core i5-8400), DistilBERT on its GPU (NVIDIA GTX 1660), so the two groups are not directly comparable:

| Model | Device | Training | Inference (ms / article) | Saved size |
|---|---|---|---|---|
| Logistic Regression | CPU | 48 s | 0.41 | 1.0 MB |
| Linear SVM | CPU | 50 s | 0.42 | 2.6 MB |
| Random Forest | CPU | 110 s | 0.49 | 52.7 MB |
| Naive Bayes | CPU | 50 s | 0.43 | 10.0 MB |
| DistilBERT | GPU | 41.3 min | 12.1 | 268.5 MB |

Training times include fitting the TF-IDF vectorizer and, for the calibrated models, five cross-validation folds; DistilBERT's includes two epochs over 44,772 articles and fitting the temperature. A single request through the API, including cleaning, took about 1–40 ms for the TF-IDF models on the same machine. For DistilBERT, classifying one article took on average 13 ms on the GPU and 54 ms on the CPU, and its explanation (§12) another 33 ms on the GPU and 132 ms on the CPU (20 ISOT articles).

Observations:

- DistilBERT is best on every metric: it makes 177 errors on the 12,438 test articles where the best TF-IDF model makes 782, and its Brier score is four times lower. The gain is largest on the more varied WELFake split (F1 0.968 against 0.890).
- The cost is training on a GPU, inference 30 times slower even on a GPU, a model 100–250 times larger than the linear ones, and explanations that are approximate rather than exact (§12).
- Among the TF-IDF models, the calibrated linear SVM is best on every metric, closely followed by logistic regression. With tens of thousands of sparse features, a linear boundary is enough; the non-linear Random Forest is slower, 20–50 times larger, and less accurate.
- Naive Bayes finds most fake articles (recall 0.913) but labels many real articles fake (1,234 false positives, precision 0.805). It also loses most on the WELFake split, whose sources are more varied.
- The Brier scores rank the models the same way as F1: the better classifiers also give better-calibrated probabilities.
- All models score lower on WELFake than on ISOT, so a single headline number overstates how well they handle news from varied sources.

### Cross-dataset results

Accuracy on the ISOT / WELFake test splits:

| Model | A: ISOT only | B: ISOT + WELFake (served) | C: WELFake only |
|---|---|---|---|
| DistilBERT | 0.996 / 0.661 | 0.994 / 0.973 | 0.773 / 0.975 |
| Linear SVM | 0.984 / 0.550 | 0.963 / 0.896 | 0.708 / 0.952 |
| Logistic Regression | 0.978 / 0.568 | 0.955 / 0.875 | 0.712 / 0.937 |
| Random Forest | 0.965 / 0.607 | 0.940 / 0.817 | 0.651 / 0.893 |
| Naive Bayes | 0.945 / 0.539 | 0.946 / 0.726 | 0.676 / 0.905 |

TF-IDF models trained on ISOT alone reach 95–98% on ISOT but only 54–61% on WELFake, close to the 56% obtained by always answering REAL. The reverse direction (setup C) also drops, to 65–71% on ISOT. Each dataset therefore teaches mostly its own sources' style. Training on both (setup B) costs at most 2.5 points on ISOT and gains 19–35 points on WELFake, which is why the application serves the setup-B models.

DistilBERT does not clearly transfer better. Trained on ISOT alone, it reaches the highest accuracy on WELFake (66.1%, 5 points above the best TF-IDF model) but the lowest F1 for the FAKE class (0.469 against 0.60–0.66), and its ROC-AUC (0.733) is no better than Random Forest's (0.743). The models fail in opposite directions: the ISOT-only TF-IDF models label 59–75% of the WELFake real articles FAKE, while DistilBERT labels 66% of the WELFake fake articles REAL (recall 0.34). Because 56% of the WELFake test articles are real, erring towards REAL raises accuracy without separating the classes any better. In the other direction (setup C) DistilBERT is better on every measure: 77.3% accuracy on ISOT against 65–71%, F1 0.722 against 0.51–0.62 and ROC-AUC 0.825 against 0.75–0.80. Pretraining on general English therefore helps in one direction only, and a fine-tuned transformer still learns mainly the style of its training sources. With both datasets (setup B) it loses only 0.2 points on ISOT and gains 31 points on WELFake.

For all models, the setup-B numbers come from sources similar to the training data; on articles from entirely new sources, accuracy should be expected to be lower.

## 12. Explainability

Every prediction includes the terms that moved the model's output, and the Explainability page highlights them in the article. The explanation describes the model's statistical signal, not the truth of the article, and the interface says so next to every explanation.

| Model | Term contribution | Direction |
|---|---|---|
| Logistic Regression | TF-IDF value × coefficient | Signed: positive → FAKE, negative → REAL |
| Calibrated Linear SVM | TF-IDF value × mean coefficient of the 5 calibration folds | Signed |
| Calibrated Naive Bayes | TF-IDF value × (log P(term \| FAKE) − log P(term \| REAL)), averaged over the 5 folds | Signed |
| Random Forest | TF-IDF value × feature importance | Unsigned (importance only) |
| DistilBERT | Gradient × input: gradient of (FAKE logit − REAL logit) with respect to each token's input embedding, multiplied by that embedding and summed over its dimensions; summed over the tokens of a word and over repeats of the word | Signed |

For the linear models the contributions are exact: the tests check that the sum of all contributions plus the intercept reproduces each estimator's own decision score. Random Forest decisions depend on combinations of features, so the importance-weighted terms show what the forest relies on overall rather than an exact decomposition. Weights are computed once per loaded model and cached.

DistilBERT has no per-term weights to read: the effect of a word depends on its context. Gradient × input is a first-order approximation of how much each word pushes the logit difference, so the terms show where the model was most sensitive, not an exact decomposition of its output. It needs one backward pass per article (33 ms on the GPU, 132 ms on the CPU). Only the first 256 tokens the model actually read can appear, and stopwords, punctuation and single characters are left out of the list, as they are for the TF-IDF models. For the same reason DistilBERT has no global term list (`GET /models/distilbert/features` returns 404); it is explained per article only.

### What the models learned overall

`GET /models/{model}/features` returns the terms with the largest weights. Examples from the served models:

| Model | Strongest REAL terms | Strongest FAKE terms |
|---|---|---|
| Logistic Regression | said, president donald, weekdays, pic twitter, mr | us, watch, hillary, october, via |
| Linear SVM | (similar to logistic regression) | also: entire story, sputnik |
| Naive Bayes | rohingya, catalan, myanmar, hariri, puigdemont, bit ly | video via, via youtube, pravda ru, js, fjs, filessupport, wire subscribe, member tv |
| Random Forest (unsigned) | said, president donald, hillary, weekdays | |

Two kinds of signal are visible:

- **Remaining source traces.** Terms such as "js", "fjs", "filessupport", "wire subscribe" and "pravda ru" are fragments of embedded scripts, subscription prompts and site names that the boilerplate removal did not catch. They identify a source, not a falsehood.
- **Topic and period.** "rohingya", "catalan" and "puigdemont" are 2017 news topics covered by Reuters; "hillary" and "october" are typical of the 2016 election coverage on the fake sites. Reporting style also matters: "said" (attributed quotes) and "mr" (Reuters house style) point to REAL.

So the models partly recognise where and when an article was written. This is why accuracy falls on new sources (§11) and why a prediction must not be read as a verdict on the facts.

## 13. Backend implementation

### Structure

```mermaid
flowchart TD
    main["app/main.py<br/>lifespan: load models, run migrations<br/>CORS, request logging, exception handlers"]
    main --> r1["routes/prediction.py<br/>/predict /compare /explain<br/>/models /models/{m}/features<br/>/history /history/{id} /stats /model-stats /health"]
    main --> r2["routes/analytics.py<br/>/analytics"]
    r1 & r2 --> sch["schemas/*.py<br/>Pydantic request and response models"]
    r1 & r2 --> dbm["database/db.py, models.py<br/>engine, get_db(), migrate_db(), Prediction"]
    dbm --> mig["migrations/ (Alembic)"]
    r1 --> pr["services/predictor.py"]
    pr --> pp["services/preprocessing.py"]
    pr --> mm["services/model_manager.py"]
    pr --> ex["services/explainer.py"]
    mm --> tm["services/transformer_model.py<br/>DistilBERT wrapper (optional)"]
    cfg["app/config.py<br/>.env: DATABASE_URL, CORS_ORIGINS, LOG_LEVEL"] --> main
    cfg --> dbm
    tr["train/common.py, external.py"] --> pp
```

- **Startup.** The FastAPI lifespan loads every model once (`model_manager.load_models`). A model that fails to load is recorded and skipped; `/health` lists it, and only requests for that model fail. Then `migrate_db()` runs `alembic upgrade head`.
- **Optional transformer.** PyTorch is imported only when DistilBERT is loaded. If PyTorch or the weights in `ml_models/distilbert/` are missing, `/health` reports why, `/predict` with `model = distilbert` returns 503, and Compare runs the four TF-IDF models. `TransformerClassifier` (`services/transformer_model.py`) has the same `predict_proba` interface as a scikit-learn pipeline, so prediction, comparison and evaluation code treat all five models alike; it runs on the GPU when CUDA is available and on the CPU otherwise.
- **Sessions.** Each request gets a SQLAlchemy session from the `get_db()` dependency, which closes it afterwards and rolls back on error.
- **Validation.** Pydantic schemas check text length, model names, paging limits and filter values before any code runs, and describe the responses for the OpenAPI documentation.
- **Logging.** A middleware logs method, path, status code and duration of each request. Query strings and article text are never logged, since search terms and articles may be sensitive.

### Prediction request flow

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as React (Predict page)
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
    P->>C: clean_text(text) (DistilBERT: prepare_transformer_text)
    C-->>P: cleaned tokens
    alt cleaned text empty
        P-->>FE: 422 "no usable words"
    end
    P->>M: predict_proba([cleaned])
    M-->>P: P(FAKE)
    P->>E: explain(pipeline, cleaned)
    E-->>P: top terms with weights
    P-->>API: prediction, confidence, fake_probability, explanation, processing_ms
    API->>DB: INSERT prediction row (source = predict)
    alt database unavailable
        DB-->>FE: 503 "Database unavailable"
    end
    API-->>FE: 200 JSON
    FE-->>U: verdict, probability, explanation, disclaimer
```

Confidence is the probability of the predicted class, `max(P(FAKE), 1 − P(FAKE))`. The verdict is FAKE when P(FAKE) ≥ 0.5.

`POST /compare` runs the same path for every loaded model, saves one row per model with `source = compare` and a shared `comparison_id`, and adds an agreement summary (`unanimous`, `majority` or `split`) and the mean P(FAKE). `POST /explain` returns the same result with a chosen number of terms (1–30 per direction) and saves nothing.

### Error handling

| Condition | Status | Where |
|---|---|---|
| Text too short or long, unknown model, invalid filter | 422 | Pydantic schema |
| No words left after cleaning | 422 | `EmptyTextError` mapped in the route |
| Requested model not loaded | 503 | `ModelUnavailableError` mapped in the route |
| Saved prediction not found | 404 | History routes |
| Any `SQLAlchemyError` | 503 | Exception handler in `main.py` |
| Anything else | 500 with a generic message | Exception handler in `main.py` |

The full endpoint list with example requests and responses is in the [API reference](API.md).

## 14. Frontend implementation

```mermaid
flowchart TD
    main["main.jsx"] --> theme["ThemeProvider<br/>(light/dark, localStorage)"]
    main --> toast["ToastProvider<br/>(notifications)"]
    theme --> app["App.jsx (React Router)"]
    app --> layout["Layout.jsx<br/>sidebar, theme toggle"]
    layout --> home["Predict<br/>/predict"]
    layout --> compare["Compare<br/>/compare"]
    layout --> explain["Explainability<br/>/explain, /models/{m}/features"]
    layout --> dash["Dashboard<br/>/stats, /history, /analytics, /models"]
    layout --> analytics["Analytics<br/>/analytics"]
    layout --> history["History<br/>/history, /history/{id}"]
    layout --> models["Model performance<br/>/models"]
    layout --> about["About<br/>/models"]

    home & compare & explain --> verdict["Verdict, Explanation, TermList,<br/>HighlightedText"]
    dash & analytics & models --> charts["charts.jsx, ScoreDotPlot<br/>ChartCard, Legend, DataTable, StatTile"]
    history --> modal["Modal, ConfirmDialog"]
    models & about --> cross["CrossDataset"]
    home & compare & explain & dash & analytics & history & models & about --> api["api.js (axios)"]
```

- **Pages.** Each page fetches its data from the API through one axios instance (`api.js`). Pages show skeleton placeholders while loading and an error message when the API cannot be reached. All figures shown in the interface, including the About page's numbers, come from the API; nothing is hard-coded.
- **Theme.** Colours are CSS variables exposed as Tailwind colours, so components need no separate dark-mode styles. The chosen theme is stored in `localStorage` and applied before the first paint, so the page does not flash.
- **Charts.** REAL is blue and FAKE is orange, a pair checked to remain distinguishable for the common types of colour blindness in both themes; red and green are avoided. Every chart has a legend and a table view. Model scores are drawn as dot plots on a zoomed axis whose range is printed, because the scores lie close together (0.86–0.99 accuracy): bars starting at zero would hide the differences and bars on a truncated axis would exaggerate them.
- **Explanations.** Highlighted words are marked by colour and by underline style (solid for FAKE, dotted for REAL), so they do not depend on colour alone. Every explanation carries the not-a-fact-check notice and a note on how its method works.
- **Optional model.** Model selectors read `/health` and show a model the API has not loaded as "(not available)" and disabled, so DistilBERT can only be chosen where it is installed. The Model performance page marks DistilBERT's timings as GPU measurements.
- **Interaction.** History search is debounced (a request is sent after the user stops typing), changing a filter returns to the first page, destructive actions need confirmation in a modal dialog (Escape closes it, focus is trapped inside and returns to the button that opened it), and results are reported with notifications announced to screen readers. Animations are disabled when the system asks for reduced motion.

## 15. Testing

| Layer | Tool | Covered |
|---|---|---|
| Backend API | pytest + FastAPI `TestClient`, temporary SQLite database | Every endpoint (success, validation errors, empty-after-cleaning), comparisons saved per model, history search, filters, sort, pagination, detail and delete, statistics and analytics against hand-computed numbers, CORS, OpenAPI documentation |
| Machine learning | pytest | Saved models are fitted TF-IDF pipelines with valid probabilities; explanation weights reproduce each model's own decision score; evaluation metrics against a hand-computed example; deduplication and a stratified, reproducible split; dateline and boilerplate removal; DistilBERT probabilities, explanation signs and API use (run only when it is installed) |
| Database and reliability | pytest | Migrations on fresh and pre-migration databases (upgrade and downgrade, rows kept); lost database connections give 503 and other errors 500 without leaking details; sessions are rolled back and closed; logs exclude query strings |
| Frontend | Vitest + Testing Library (jsdom), API mocked | Navigation to every page; prediction workflow and error messages; Compare, History, Dashboard, Analytics and Explainability pages; dialog focus handling; notifications; formatters, chart table views, theme |
| System | GitHub Actions + Docker Compose | On every push: both test suites, lint and build, then the full stack is built and checked: all models load, a prediction is saved in PostgreSQL and the SPA is served |

The suites contain 114 backend and 66 frontend tests; all pass. Four backend tests need DistilBERT and are skipped without it, and one checks the 503 response when it is missing and is skipped when it is installed; CI therefore runs 110 backend tests. The backend tests use the real trained models, so a retrained model that breaks the API contract or the explanation maths fails the tests.

## 16. Limitations

- **Style, not truth.** The models learn the wording of their training sources, not whether claims are true. §12 shows they partly recognise sources, topics and the period of the articles. A well-written false article in a news-agency style can be classified REAL, and a true article in a tabloid style FAKE.
- **Source-level labels.** Both datasets label articles by the reputation of the site that published them, so the models learn "resembles sites judged unreliable", not "contains false claims".
- **Narrow domain.** The training data is mostly English-language US politics and world news from the mid-2010s. Accuracy on other topics, languages, periods or formats (social-media posts, short claims) is unknown and likely lower; the cross-dataset results (§11) show how much accuracy can drop on new sources.
- **Bag of words.** TF-IDF ignores word order beyond bigrams and has no knowledge of the world, so the models cannot check facts or detect sarcasm or context. DistilBERT reads word order and context, but it has no access to facts either, and its higher scores do not remove the cross-dataset gap (§11).
- **DistilBERT reads only the beginning.** Articles are truncated to 256 tokens (about 200 words), so the rest of a long article does not affect its prediction.
- **DistilBERT needs extra resources.** Fine-tuning took 41 minutes on a GPU; it is served only where PyTorch and the 269 MB weights are installed, not in the Docker image, and its explanations are approximate.
- **Incomplete cleaning.** Some source traces (script fragments, subscription prompts, site names) remain in the training text (§12) and inflate the in-dataset scores.
- **No hyperparameter tuning.** Results use standard settings; tuned models might score slightly higher.
- **Prototype security.** There is no authentication or rate limiting; the application is intended for local or trusted use.
- **Analytics describe this app's usage**, not the prevalence of fake news.

## 17. Future development

- **Longer input for the transformer.** Classify long articles in overlapping 256-token windows and combine the results, or use a model with a longer context, so the whole article counts.
- **Better attributions.** Compare gradient × input with integrated gradients or occlusion (removing words and measuring the change), and check which agrees best with the model's behaviour.
- **Transformer in Docker.** A separate CPU-only PyTorch image variant with the weights downloaded at build time.
- **Better cleaning.** Remove the remaining script and subscription fragments found in §12, and test whether the cross-dataset gap narrows.
- **More and newer data.** Add datasets from other years, topics and languages, and evaluate on sources not seen in training (for example, leave-one-source-out testing).
- **Hyperparameter search** with cross-validation on the training split.
- **Claim-level checking.** Link articles to fact-checking databases, so the system can point to evidence rather than style.
- **Production hardening.** User accounts, rate limiting, PostgreSQL full-text search for history, and monitoring.

## 18. Implemented and planned features

| Area | Implemented | Planned |
|---|---|---|
| Models | Logistic Regression, calibrated Linear SVM, Random Forest, calibrated Naive Bayes; fine-tuned, temperature-scaled DistilBERT (optional, local) | DistilBERT in Docker; full-length input for long articles |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, Brier, confusion matrices, timing; per-dataset scores; cross-dataset experiment for all five models | Hyperparameter tuning; leave-one-source-out evaluation |
| Explainability | Per-prediction term contributions for every model (gradient × input for DistilBERT); highlighted text; global top terms for the TF-IDF models | Integrated gradients or occlusion for DistilBERT |
| Application | Predict, Compare, Explainability, Dashboard, Analytics, History, Model performance and About pages; light and dark themes | – |
| Data | PostgreSQL with Alembic migrations; history search, filters, pagination, deletion | Full-text search |
| Quality | 114 backend and 66 frontend tests, lint, GitHub Actions, Docker Compose smoke test | – |
| Operations | Docker Compose; request logging; error handling | Authentication, rate limiting |
