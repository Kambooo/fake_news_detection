# Fake News Detection System: Design, Implementation and Evaluation

This document is the technical description of the system for the engineering thesis. It covers the objectives and requirements, the architecture, the data and machine-learning method, the results, the implementation of the backend and frontend, testing, limitations and further work. All numbers come from the files the system produced (`metrics.json`, `cross_dataset.json`, `significance.json`, `bias_report.json`, `robustness.json` and `truth_eval.json` in `backend/ml_models/`); nothing is estimated. Diagrams use Mermaid and render on GitHub.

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

The public datasets used for this task label articles by their publisher, not by checking their claims (§6). A classifier trained on them therefore learns to recognise the writing of the publishers labelled unreliable; it never sees whether a claim is true. This document treats the system as what it is, a classifier of publisher style, and measures how much that style tells about an article.

Objectives:

1. Train and compare several classical text classifiers that label an English news article as FAKE or REAL, in the sense of the datasets' publisher labels, and compare them with a fine-tuned transformer model (DistilBERT).
2. Evaluate them without data leakage, measure whether they generalise beyond the dataset they were trained on, and test what they actually respond to: the style of an article or its claims.
3. Explain each prediction by showing the words that influenced it, and state clearly that this is not fact checking.
4. Provide a web application to classify articles, compare models, browse saved predictions and analyse them.
5. Make the system reproducible: one command to run it, automated tests and continuous integration.

The main findings, reported in §11: models trained on one popular dataset (ISOT) reach 95–98% accuracy on its own test split but only 54–61% on articles from other sources, and fine-tuned DistilBERT reaches 99.8% on ISOT and still only 64% on other sources. A classifier that sees only an article's stopwords already recognises the class of 92.2% of ISOT articles. Rewording the same facts in a tabloid style can turn a REAL verdict into FAKE, while an absurd claim in news-agency style is judged REAL. On 10,133 short statements rated by the fact-checker PolitiFact, no model is more accurate than answering FAKE every time, and their ROC-AUC is 0.52–0.56. The models recognise how an article is written, not whether it is true. The served models are trained on two datasets, which narrows but does not close the gap between sources.

## 2. Requirements

### Functional requirements

| ID | Requirement | Status |
|---|---|---|
| F1 | Classify a pasted article as FAKE or REAL with a chosen model and show the probability | Implemented (`POST /predict`, Predict page) |
| F2 | Offer at least three different classification algorithms | Implemented: four TF-IDF models, plus the BiLSTM and DistilBERT (F11) |
| F3 | Run all models on the same article and show where they agree or disagree | Implemented (`POST /compare`, Compare page) |
| F4 | Explain a prediction with the terms that influenced it | Implemented (explanation in every prediction, Explainability page) |
| F5 | Show the terms each model weights most overall | Implemented (`GET /models/{model}/features`) |
| F6 | Save every prediction with its model, confidence, time and processing time | Implemented (PostgreSQL `predictions` table) |
| F7 | Browse saved predictions with search, filters, sorting and pagination; view and delete single entries; clear all | Implemented (History page) |
| F8 | Show statistics and charts of saved predictions, filterable by date, model and source | Implemented (Dashboard, Analytics pages) |
| F9 | Show each model's test-set metrics and the cross-dataset experiment | Implemented (Model performance page) |
| F10 | Describe the datasets, method and limitations in the application | Implemented (About page) |
| F11 | Classify with a deep-learning model (BiLSTM) and a transformer model (DistilBERT) | Implemented as optional models: each is served when PyTorch and its trained weights are installed locally (§9) |

### Non-functional requirements

| ID | Requirement | How it is met |
|---|---|---|
| N1 | Valid probabilities | Every model exposes calibrated `predict_proba`; no confidence is derived from a scaled decision score, and the UI never shows 0% or 100% |
| N2 | No data leakage between training and test data | Deduplication before splitting, ISOT overlap removed from WELFake, TF-IDF fitted on the training split only (§10) |
| N3 | Response time | Cleaning and classification take about 1–40 ms per article on a laptop CPU for the TF-IDF models, depending on the model and article length (measured `processing_ms`). DistilBERT takes about 15 ms on a GPU and 59 ms on a CPU and the BiLSTM about 17 ms and 26 ms, plus their explanations (§11) |
| N4 | Input validation | Text of 20–50,000 characters, known model names; invalid input returns 422 with a message |
| N5 | Fault tolerance | A model that fails to load is reported and only its requests fail (503); database errors return 503; unexpected errors return 500 without internal details |
| N6 | Privacy of logs | Request logs contain method, path, status and duration only, never article text or query strings |
| N7 | Accessibility | Colour-blind-safe palette, verdicts never shown by colour alone, keyboard-usable dialogs with focus handling, table view for every chart, notifications announced to screen readers, reduced-motion support |
| N8 | Reproducibility | Fixed random seeds, pinned dependency versions, Docker Compose stack, schema migrations |
| N9 | Maintainability | Automated backend and frontend tests and lint, run by GitHub Actions on every push |
| N10 | Security | CORS limited to configured origins; ORM queries with bound parameters; search wildcards escaped; the API container runs as an unprivileged user. There is no authentication: the system is a single-user prototype and must not be exposed publicly as is |

## 3. System architecture

The system has three tiers:

1. **Presentation tier:** a React single-page application (SPA). Every page except the start page loads on its first visit, so opening the app does not download the charting library: 318 kB of JavaScript instead of 766 kB (minified; 105 instead of 233 kB compressed).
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
        transformer["transformer_model.py, lstm_model.py<br/>(optional, PyTorch)"]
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

`docker compose up --build` starts the three services. The backend waits for PostgreSQL's health check and applies database migrations at startup. The frontend's API URL is set at build time (`VITE_API_URL`). The database has no host port, so it does not clash with a local PostgreSQL installation. Its password defaults to `postgres`, which is acceptable only locally; the README explains how to set another. The backend runs as an unprivileged user, not as root. The Docker image contains the four TF-IDF models only: PyTorch and the 269 MB DistilBERT weights would multiply the image size, and the weights are not stored in Git. DistilBERT is served when the backend runs locally with them installed (README, "Optional: DistilBERT").

## 4. Technology choices

| Concern | Choice | Reason |
|---|---|---|
| API | FastAPI 0.168 + Pydantic v2 | Typed request and response schemas, automatic validation, generated OpenAPI documentation |
| Persistence | PostgreSQL 17 via SQLAlchemy 2.1 (psycopg 3) | Relational history suits filtering and aggregation; the ORM keeps the SQL portable, so tests run on SQLite |
| Schema changes | Alembic | Versioned migrations applied at startup; existing data is kept |
| Machine learning | scikit-learn 1.10 `Pipeline(TfidfVectorizer, classifier)` | Trains in about a minute on a CPU, predicts in under a millisecond per article, gives interpretable weights, and saves the vectorizer together with the model |
| Transformer model (optional) | PyTorch 2.11 (CUDA 12.8) + Hugging Face Transformers 5.27, `distilbert-base-uncased` | DistilBERT keeps about 97% of BERT's language-understanding performance at 60% of its size, so it fine-tunes on a 6 GB consumer GPU and runs on a CPU |
| Recurrent model (optional) | PyTorch 2.11, a bidirectional LSTM built in the project | Reads word order without any pretraining, trains in minutes on the same GPU, and a 27 MB model runs on a CPU |
| Text cleaning | NLTK stopword list and regular expressions | Simple, deterministic and identical at training and inference time |
| Frontend | React 19, Vite 8, React Router | Component model, fast development builds |
| Styling and charts | Tailwind CSS v4, Recharts | Utility classes on CSS variables give light and dark themes without duplicate styles; Recharts renders accessible SVG charts |
| Tests | pytest, FastAPI `TestClient`; Vitest, Testing Library | Tests call the real API and render real components with the API mocked |
| Deployment | Docker Compose; GitHub Actions | One command reproduces the system; every push is tested |

Classical models were chosen over deep learning for the first version because they train on a CPU in minutes, are fast to serve, and their weights can be read directly, which makes the explanations exact (§12). DistilBERT was added afterwards as an optional fifth model, to measure what a pretrained language model gains over bag-of-words features, at the cost of a GPU for training and slower, approximate explanations. A BiLSTM followed as a sixth optional model. It reads word order like DistilBERT but learns its word vectors only from the training articles, so comparing the three kinds of model separates what word order adds from what pretraining on general text adds.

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
| Empty after cleaning | 732 | 932 |
| Also in ISOT (removed) | – | 44,220 |
| Exact duplicates removed | 5,864 | 3,098 |
| Conflicting labels removed | 0 | 0 |
| **Articles used** | **38,302** (17,381 fake, 20,921 real) | **23,884** (10,461 fake, 13,423 real) |
| Test split (20%) | 7,661 | 4,777 |

ISOT collects real articles from Reuters and fake articles from sites flagged by PolitiFact and Wikipedia, mostly US politics from the mid-2010s. WELFake merges four earlier datasets, one of which is ISOT. Removing every WELFake article whose cleaned text or normalised title appears in ISOT leaves 23,884 articles from other sources, which serve as an external test set and as additional training data.

**Labels.** The project uses 1 = FAKE and 0 = REAL. The WELFake documentation states 0 = fake, but the data uses 1 = fake; this was verified on the articles it shares with ISOT, whose labels are known.

**Labels are publisher labels.** Both datasets assign labels per source, not per claim: every article from a site judged unreliable is labelled fake, and no article was fact-checked individually. In ISOT the two classes also differ in publisher, topic category and period, as the dataset's own metadata shows (`ml_models/bias_report.json`, written by `train/bias_report.py`):

| ISOT subject category | REAL | FAKE |
|---|---|---|
| politicsNews | 11,212 | 0 |
| worldnews | 9,709 | 0 |
| News | 0 | 9,050 |
| politics | 0 | 6,355 |
| left-news | 0 | 679 |
| Government News | 0 | 514 |
| US_News | 0 | 783 |

| Year of publication | REAL | FAKE |
|---|---|---|
| 2015 | 0 | 1,596 |
| 2016 | 4,697 | 9,189 |
| 2017 | 16,224 | 6,560 |
| 2018 | 0 | 35 |

The subject categories do not overlap at all: knowing an article's category tells its label with certainty. Every real article is from 2016–2017, while 1,596 fake ones are from 2015 (one fake article has an unreadable date). The models never see these columns (the training code keeps only the text), but topics and events of a period show up in the words themselves (§12).

The task the models learn is therefore *"does this article read like the sites labelled unreliable, or like Reuters?"*, not *"are its claims false?"*. Every accuracy in this document measures the first. §11 measures how much of it can be achieved without reading any content words, and how the models react when only the style or only the claim of an article changes.

**A test set labelled by a fact-checker.** To measure the second question directly, the served models are also scored on LIAR (Wang, 2017), which is never used for training: 12,836 short statements, dating primarily from 2007–2016 and three quarters of them by Republican or Democratic speakers, each rated by PolitiFact on a six-point scale (*true*, *mostly true*, *half true*, *barely true*, *false*, *pants on fire*). Its licence allows research use only, so a script downloads it and checks its checksum (`data/download_liar.py`); the data is not stored in the repository. The statements are cleaned like the articles. 18 statements whose cleaned text has two different ratings and 27 repeats are removed, and so are 35 statements found word for word inside a training article (none is identical to one). 12,756 remain: 2,053 rated true, 2,453 mostly true, 2,623 half true, 2,101 barely true, 2,483 false and 1,043 pants on fire.

## 7. Text preprocessing

The same `clean_text` function (`app/services/preprocessing.py`) runs at training and at inference time, and the training code imports it from the application package, so the two can never differ.

```mermaid
flowchart TD
    raw["Raw article text"] --> dl["Strip leading dateline<br/>'WASHINGTON (Reuters) - ', 'CITY — ', 'Monday, 3 Jan 2017'"]
    dl --> bp["Remove source boilerplate<br/>(BOILERPLATE_PATTERNS)"]
    bp --> lower["Lowercase"]
    lower --> neg["Expand negative contractions<br/>doesn't → does not, won't → will not"]
    neg --> url["Remove URLs"]
    url --> letters["Replace non-letters (incl. digits) with spaces"]
    letters --> stop["Drop NLTK English stopwords<br/>except no, nor, not, never"]
    stop --> clean["Cleaned text → TF-IDF"]
```

**Why boilerplate is removed.** In ISOT, almost every real article starts with a `CITY (Reuters) -` dateline, and many fake ones carry markers such as "Featured image via Getty Images", embedded tweets or `21st Century Wire` signatures. WELFake has its own markers (New York Times briefing lines, Breitbart footers, newsletter prompts). A model can reach near-perfect accuracy by learning these markers alone, which says nothing about the article's content and fails on any article without them. The patterns were found by comparing phrase frequencies per class and the most common opening and closing 4-grams of each class, then removed with regular expressions. §12 shows that some source traces remain.

**How far a pattern reaches.** The line breaks of both datasets were lost when they were built, so a source name usually runs straight into the next sentence: "Source: Washington PostTo be fair, …". An attribution ("Via:", "Read more:", "Source:") is therefore removed up to the first glue point (a lower-case letter followed by an upper-case one), parenthesis, period or line break within 40 characters; if there is none, only the marker word is removed. "Click here" takes the rest of its phrase only when "to" or "for" follows, and an image credit ("Photo by Chip Somodevilla / Getty Images") takes at most four capitalised words on each side of a slash. The Reuters dateline must start with a place name of up to six capitalised words, with an optional ", state/date" part ("GADSDEN, Ala. (Reuters) -"); it matches 21,091 of the 21,097 ISOT articles the earlier, looser pattern matched, and the six it misses lose the word "Reuters" anyway. The tests in `tests/test_preprocessing.py` check both sides: the markers go, and the sentences around them stay.

**Known side effects.** A few patterns also act on ordinary prose. When "via:" appears inside a sentence and the sentence ends within 40 characters, the words up to that end are removed with it. Up to eight capitalised words before "contributed to this report" (or "contributed reporting/research") are removed even when they are not a credit line. The words "Reuters" and "Breitbart" and the copyright notices ("copyright", "all rights reserved") are removed wherever they appear, including in an article that reports on Reuters or Breitbart. These are accepted trade-offs: each pattern removes a strong source marker, and changing the patterns now would mean retraining all six models.

**Negations and numbers.** NLTK's stopword list includes "no", "nor", "not" and every negative contraction, so in the first version of the system "the vaccine is safe" and "the vaccine is not safe" became the same input. Negative contractions are now expanded before the letters-only filter ("doesn't" would otherwise split into "doesn" and "t") and the four negation words are kept, so a bigram such as "not safe" exists.

The expansion has to cover a scraping artifact. Many fake articles lost their apostrophes when the datasets were collected, so they read "don t" and "isn t": 3.9 such forms per 1,000 words in ISOT's Fake.csv against 0.3 in True.csv (2.1 against 0.1 in WELFake). A first version of the change expanded only real apostrophes; "not" then survived mostly in real articles and became one of the strongest REAL terms, a marker of how the source was scraped rather than a negation. The stripped forms are now expanded too (`CONTRACTIONS` in `preprocessing.py`), and the fake articles turn out to use more negation (16 against 9 per 1,000 cleaned words in a sample of 3,000 ISOT articles per class). This is a reminder that every cleaning step can create a source marker as easily as remove one. Numbers are still removed for the TF-IDF models: a bag of words cannot compare 4.1% with 9.8%, and year tokens would tell the models the period of an article, which in ISOT partly reveals its label (§6). DistilBERT's input keeps them.

Keeping negations makes the input faithful to the text; it does not make the models understand negation. §11 shows that they barely react to it.

Stemming and lemmatisation are not applied, so the terms in explanations are the words as written.

DistilBERT and the BiLSTM get a lighter version, `prepare_transformer_text`: the dateline, the boilerplate and URLs are removed in the same way, but case, punctuation, digits and stopwords are kept, because these models read word order and full sentences. DistilBERT's tokenizer then lowercases the text (the model is uncased); the BiLSTM lowercases it, drops punctuation and replaces every number with one token (§9). Both versions are computed from the same deduplicated articles, so all six models are trained and tested on the same split.

## 8. Feature extraction: TF-IDF

Each article becomes a sparse vector with one value per vocabulary term. TF-IDF (term frequency–inverse document frequency) gives a term a high value when it is frequent in the article but rare in the collection:

$$\text{tfidf}(t, d) = \big(1 + \ln \text{tf}(t, d)\big) \cdot \left(\ln \frac{1 + n}{1 + \text{df}(t)} + 1\right)$$

where tf is the count of term *t* in article *d* (sublinear scaling replaces it with 1 + ln tf), *n* is the number of training articles and df is the number of training articles containing *t*. Each vector is then L2-normalised, so long and short articles are comparable.

Settings: word unigrams and bigrams, terms in at least 2 training articles (`min_df=2`), the 50,000 most frequent terms kept, sublinear term frequency.

The vectorizer is the first step of each saved `Pipeline`, so it is fitted on the training split only and travels with its model. The test split is transformed with the vocabulary and IDF weights learned from training data, as new articles are in production.

## 9. Classification algorithms

All six classifiers output P(FAKE). Apart from the settings below, the four TF-IDF models use scikit-learn defaults; no hyperparameters were tuned, so the comparison shows the algorithms with standard settings, not their best achievable scores.

| Model | Configuration | How it decides |
|---|---|---|
| Logistic Regression | `LogisticRegression(max_iter=1000)`, L2 regularisation, C = 1 | A weighted sum of the TF-IDF values passed through the logistic function gives P(FAKE) directly |
| Linear SVM (calibrated) | `CalibratedClassifierCV(LinearSVC(C=1), method="sigmoid", cv=5)` | A linear SVM finds the maximum-margin separating hyperplane; its decision score is not a probability, so Platt scaling (a sigmoid fitted on held-out folds) converts it. The five fold models are averaged |
| Random Forest | `RandomForestClassifier(n_estimators=200)` | 200 decision trees, each grown on a bootstrap sample with a random subset of features at each split; P(FAKE) is the average of the trees' votes. Non-linear, but much larger and slower |
| Naive Bayes (calibrated) | `CalibratedClassifierCV(ComplementNB(alpha=1), method="sigmoid", cv=5)` | Complement Naive Bayes, a variant suited to text, estimates each term's weight from the other class's term counts; its probabilities are known to be badly calibrated, hence the sigmoid calibration |

Naive Bayes is the classic baseline for text classification, logistic regression and linear SVMs are the usual strong linear models for TF-IDF features, and Random Forest represents a non-linear ensemble.

### BiLSTM (optional)

The concept of the thesis compares traditional machine learning, deep learning and transformers; the bidirectional LSTM (long short-term memory) network is the deep-learning model between the two. Like DistilBERT it reads the words in order, but it starts from nothing: its word vectors are learned from the training articles alone, with no pretraining on general English. `train/train_lstm.py` trains it in PyTorch (`services/lstm_model.py` holds the network):

| Setting | Value |
|---|---|
| Input | `prepare_transformer_text` (§7), lowercased and split into words; punctuation is dropped and every number becomes one `<num>` token; the first 300 tokens |
| Vocabulary | The 50,000 most frequent words that occur at least twice in the fitting part of the training split; other words become `<unk>` |
| Network | Trainable 128-dimensional word embeddings; one bidirectional LSTM layer with 128 units per direction; the outputs over all words are max- and mean-pooled (512 values), then dropout 0.3 and a linear layer to two logits. Padding is excluded (packed sequences), so a score does not depend on the other articles in a batch |
| Optimiser | Adam, learning rate 10⁻³, batch size 64, gradient clipping at 1.0, seed 42 |
| Early stopping | A stratified 10% of the training split is held out; training stops when its log-loss has not improved for one epoch (at most 6 epochs), and the weights of the best epoch are kept. The served model stopped after epoch 4 and kept epoch 3 |
| Calibration | Temperature scaling on the same held-out 10%, as for DistilBERT; for the served model *T* = 1.22 |
| Hardware | NVIDIA GTX 1660 (6 GB), 32-bit floats |

No hyperparameter was tuned: the values are common defaults for text classification with LSTMs, fixed before the first run. The held-out 10% chooses only the number of epochs and the temperature; the test split is not used. Pretrained GloVe word vectors (an 800 MB download) were not used, so the BiLSTM knows only the language of these articles, while DistilBERT starts from general English.

### DistilBERT (optional)

DistilBERT is a 6-layer transformer (66 million parameters) distilled from BERT and pretrained on English books and Wikipedia. Unlike TF-IDF, it reads the words in order and represents each one in the context of the whole passage. `train/train_distilbert.py` fine-tunes `distilbert-base-uncased` with a classification head:

| Setting | Value |
|---|---|
| Input | `prepare_transformer_text` (§7), truncated to the first 256 tokens (about 200 words) |
| Optimiser | AdamW, learning rate 3·10⁻⁵, weight decay 0.01, gradient clipping at 1.0 |
| Schedule | Linear warm-up over the first 6% of steps, then linear decay; 2 epochs, batch size 16, seed 42 |
| Calibration | Temperature scaling: the logits are divided by a temperature *T* fitted on a held-out 10% of the training split (stratified); for the served model *T* = 1.70 |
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
    overlap --> dedup2["Drop conflicting and duplicate<br/>→ 23,884"]
    dedup2 --> split2["Stratified 80/20 split<br/>random_state = 42"]

    split1 -- "train" --> trainset["Combined train set<br/>49,748 articles"]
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
    eval --> pkl[("ml_models/*.pkl<br/>joblib, lzma-compressed")]
    eval --> metrics[("ml_models/metrics.json")]
```

Measures against data leakage:

- **Deduplicate before splitting.** ISOT contains 5,864 duplicate articles; without deduplication, copies of test articles would be in the training set and inflate the scores.
- **Remove the ISOT overlap from WELFake.** Matching on both the cleaned text and the normalised title removes articles that would otherwise appear in both datasets.
- **Fit TF-IDF on the training split only** (§8).
- **One shared split.** All models use the same split, so their results are directly comparable. Each dataset is split separately and stratified, so both datasets and both classes are represented in the same proportions in training and test data.
- **The neural models' calibration data comes from the training split.** DistilBERT and the BiLSTM are trained on 90% of the training split (44,773 articles) and their temperature is fitted on the remaining 10% (4,975); the BiLSTM also chooses its number of epochs on that 10%. The test split is used only for the final evaluation.

### Metrics

FAKE is the positive class. For each model, `metrics.json` records:

- **Accuracy**, the share of correct predictions.
- **Precision**, the share of articles labelled FAKE that are fake, and **recall**, the share of fake articles that were found.
- **F1**, the harmonic mean of precision and recall.
- **ROC-AUC**, the probability that a random fake article gets a higher P(FAKE) than a random real one; it does not depend on the 0.5 threshold.
- **Brier score**, the mean squared difference between P(FAKE) and the true label (0 is perfect); unlike the others it also penalises over- or under-confident probabilities.
- The confusion matrix, per-class precision/recall/F1, training time and batch inference time per article.

They are computed on the combined test set and separately on each dataset's test split.

### Statistical analysis

A test set is one sample of articles, so every score above has sampling error, and two models a few tenths of a point apart may not really differ. `train/significance.py` (`ml_models/significance.json`) adds four analyses. It uses the saved models and the same test splits as `metrics.json`, and it stops unless it reproduces every confusion matrix there.

- **Confidence intervals.** 95% percentile bootstrap intervals for accuracy and F1: 1,000 samples of the test articles drawn with replacement (seed 42). Every model is scored on the same samples. The combined test set is resampled within each dataset, so every sample keeps 7,661 ISOT and 4,777 WELFake articles.
- **McNemar's test.** When two models classify the same articles, only the articles exactly one of them gets right show which is better. The exact McNemar test asks whether that split is more uneven than a fair coin would give (two-sided binomial test, p = 0.5). There are 45 tests (15 pairs of models on 3 test sets); Holm's correction keeps the chance of any false "significant" result at 5%. Each pair also gets the accuracy difference with its bootstrap interval.
- **Calibration.** The expected calibration error (ECE) sorts the predictions into 10 equal-width bins by confidence (the probability of the predicted class) and averages the gap between confidence and accuracy, weighted by bin size; 0 is perfect. Reliability diagrams compare the mean P(FAKE) in each tenth of the range with the share of those articles that is fake. Errors made with a confidence of 90% or more are counted separately, because a user is most likely to trust them.
- **Overlap check.** The scores are recomputed without the test articles that have a near-duplicate among the training articles of either dataset (TF-IDF cosine similarity ≥ 0.9) and without those whose normalised title (lower case, punctuation removed) is also the title of a training article.

### Cross-dataset experiment

A classifier trained and tested on one dataset can score highly by learning that dataset's quirks. `train/cross_dataset.py` trains each TF-IDF model in three setups, and `train/train_distilbert.py --setups B A C` and `train/train_lstm.py --setups B A C` do the same for DistilBERT and the BiLSTM; each is scored on both test splits:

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

### Fact-checker labels

`train/truth_eval.py` (`ml_models/truth_eval.json`) scores the six served models, unchanged, on the 12,756 LIAR statements (§6). The six ratings are mapped to the project's two labels in two ways. The main mapping uses FAKE = *pants on fire*, *false* or *barely true* and REAL = *mostly true* or *true*, and leaves *half true* out (10,133 statements). The second counts *half true* as REAL as well (all 12,756), the common three-against-three split. The TF-IDF models receive the `clean_text` output and the neural models the lightly cleaned text, as in the API, and a prediction is FAKE when P(FAKE) ≥ 0.5. The metrics are those above, with 95% bootstrap intervals for accuracy, F1 and ROC-AUC (1,000 resamples, seed 42). For comparison, the report also gives what needs no model: answering the majority class every time, and giving every statement the share of FAKE statements as P(FAKE) (for the Brier score). Finally, it gives the mean P(FAKE) for each of the six ratings.

## 11. Results

What these numbers measure is set out in §6: how well a model recognises the style of the publishers labelled fake or real, on test articles from the same sources as its training data. They are not rates of detecting false claims.

### Combined test set (12,438 articles)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| DistilBERT (fine-tuned) | 0.986 | 0.989 | 0.979 | 0.984 | 0.999 | 0.012 |
| Linear SVM (calibrated) | 0.936 | 0.917 | 0.943 | 0.930 | 0.983 | 0.047 |
| Logistic Regression | 0.928 | 0.921 | 0.917 | 0.919 | 0.980 | 0.057 |
| BiLSTM | 0.923 | 0.923 | 0.904 | 0.913 | 0.979 | 0.055 |
| Random Forest | 0.898 | 0.893 | 0.876 | 0.885 | 0.965 | 0.097 |
| Naive Bayes (calibrated) | 0.863 | 0.806 | 0.914 | 0.857 | 0.931 | 0.101 |

Confusion matrices (rows: true class; columns: predicted REAL, predicted FAKE; 6,870 real and 5,568 fake articles):

| Model | Real → REAL | Real → FAKE | Fake → REAL | Fake → FAKE |
|---|---|---|---|---|
| DistilBERT | 6,809 | 61 | 117 | 5,451 |
| Linear SVM | 6,397 | 473 | 320 | 5,248 |
| Logistic Regression | 6,432 | 438 | 463 | 5,105 |
| BiLSTM | 6,450 | 420 | 534 | 5,034 |
| Random Forest | 6,285 | 585 | 688 | 4,880 |
| Naive Bayes | 5,646 | 1,224 | 479 | 5,089 |

F1 per test split:

| Model | ISOT test | WELFake test |
|---|---|---|
| DistilBERT | 0.993 | 0.969 |
| Linear SVM | 0.957 | 0.888 |
| Logistic Regression | 0.949 | 0.873 |
| BiLSTM | 0.940 | 0.874 |
| Random Forest | 0.931 | 0.816 |
| Naive Bayes | 0.940 | 0.745 |

Training time and batch inference time. The TF-IDF models were measured on the development computer's CPU (Intel Core i5-8400), the BiLSTM and DistilBERT on its GPU (NVIDIA GTX 1660), so the two groups are not directly comparable:

| Model | Device | Training | Inference (ms / article) | Saved size |
|---|---|---|---|---|
| Logistic Regression | CPU | 50 s | 0.43 | 1.0 MB |
| Linear SVM | CPU | 53 s | 0.43 | 2.6 MB |
| Random Forest | CPU | 119 s | 0.50 | 28.4 MB |
| Naive Bayes | CPU | 53 s | 0.75 | 10.0 MB |
| BiLSTM | GPU | 3.7 min | 0.54 | 27.2 MB |
| DistilBERT | GPU | 41.3 min | 12.3 | 267.8 MB |

The TF-IDF models were trained while DistilBERT was being fine-tuned on the same computer, so their times may be slightly inflated (Naive Bayes measured 0.43 ms per article in an earlier run on an idle machine). Training times include fitting the TF-IDF vectorizer and, for the calibrated models, five cross-validation folds; DistilBERT's includes two epochs over 44,773 articles and fitting the temperature, and the BiLSTM's four epochs over the same articles with the validation loss after each (building the vocabulary and fitting the temperature are not included). The BiLSTM was trained while another program used the same GPU, so its training and inference times may be inflated in the same way. A single request through the API, including cleaning, took about 1–40 ms for the TF-IDF models on the same machine. The neural models were also timed one article at a time on an idle machine (20 ISOT articles, the same for both, after a warm-up, text preparation included):

| Model | Classify, GPU | Classify, CPU | Explanation (§12), GPU | Explanation, CPU |
|---|---|---|---|---|
| BiLSTM | 17 ms | 26 ms | 45 ms | 133 ms |
| DistilBERT | 15 ms | 59 ms | 25 ms | 118 ms |

One article at a time, the BiLSTM is no faster than DistilBERT on the GPU: it reads the words (up to 300) one after another, which leaves most of a GPU idle for a single article, while DistilBERT processes all its tokens at once. In batches it needs 0.54 ms per article on the GPU (table above) and 1.9 ms on the CPU (6 threads), and on the CPU it classifies one article in less than half of DistilBERT's time.

Observations:

- DistilBERT is best on every metric: it makes 178 errors on the 12,438 test articles where the best TF-IDF model makes 793, and its Brier score is four times lower. The gain is largest on the more varied WELFake split (F1 0.969 against 0.888).
- The cost is training on a GPU, inference 30 times slower even on a GPU, a model 100–250 times larger than the linear ones, and explanations that are approximate rather than exact (§12).
- The BiLSTM, which learns its word vectors from these articles alone, does not beat the linear TF-IDF models: its accuracy (0.923) lies between Logistic Regression's and the Random Forest's, it makes 954 errors where the SVM makes 793, and on the WELFake split it equals Logistic Regression (F1 0.874 against 0.873). Its probabilities are about as well calibrated as Logistic Regression's (Brier 0.055 against 0.057). Reading word order is therefore not enough on its own at this data size, which suggests that DistilBERT's lead comes mainly from its pretraining on general English.
- Among the TF-IDF models, the calibrated linear SVM is best on every metric except precision, where logistic regression is marginally higher (0.921 against 0.917); the two are close throughout, but McNemar's test below shows that the SVM's higher accuracy is not due to chance. With tens of thousands of sparse features, a linear boundary is enough; the non-linear Random Forest is slower, 11–27 times larger, and less accurate.
- Naive Bayes finds most fake articles (recall 0.914) but labels many real articles fake (1,224 false positives, precision 0.806). It also loses most on the WELFake split, whose sources are more varied.
- The Brier scores rank the models the same way as F1. The Brier score mixes how well a model separates the classes with how well its probabilities are calibrated; calibration on its own is measured below.
- All models score lower on WELFake than on ISOT, so a single headline number overstates how well they handle news from varied sources.

### How certain are these results?

The analyses described in §10 (`significance.json`) answer three questions about the numbers above.

**Sampling error.** Accuracy with its 95% bootstrap confidence interval:

| Model | Combined test | ISOT test | WELFake test |
|---|---|---|---|
| DistilBERT | 0.986 (0.984–0.988) | 0.994 (0.992–0.995) | 0.973 (0.968–0.978) |
| Linear SVM | 0.936 (0.932–0.940) | 0.962 (0.958–0.966) | 0.895 (0.886–0.903) |
| Logistic Regression | 0.928 (0.923–0.932) | 0.956 (0.952–0.961) | 0.882 (0.873–0.891) |
| BiLSTM | 0.923 (0.919–0.928) | 0.948 (0.943–0.953) | 0.884 (0.875–0.892) |
| Random Forest | 0.898 (0.892–0.903) | 0.941 (0.936–0.946) | 0.828 (0.818–0.839) |
| Naive Bayes | 0.863 (0.858–0.869) | 0.947 (0.942–0.952) | 0.728 (0.717–0.741) |

The intervals reach about ±0.2 to ±0.6 points on the combined and ISOT test sets and ±0.5 to ±1.2 points on the smaller WELFake test set; the F1 intervals are similar.

**Are the differences real?** McNemar's test on the combined test set (the more accurate model first):

| More accurate | Compared with | Only the first right | Only the second right | Accuracy difference, points (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| DistilBERT | Linear SVM | 735 | 120 | 4.94 (4.53–5.40) | 5.4 × 10⁻¹⁰⁷ |
| DistilBERT | Logistic Regression | 834 | 111 | 5.81 (5.35–6.30) | 3.8 × 10⁻¹³⁶ |
| DistilBERT | BiLSTM | 877 | 101 | 6.24 (5.79–6.67) | 2.0 × 10⁻¹⁵³ |
| DistilBERT | Random Forest | 1,206 | 111 | 8.80 (8.28–9.36) | 3.0 × 10⁻²³¹ |
| DistilBERT | Naive Bayes | 1,630 | 105 | 12.26 (11.66–12.82) | < 10⁻³⁰⁰ |
| Linear SVM | Logistic Regression | 257 | 149 | 0.87 (0.55–1.19) | 1.1 × 10⁻⁶ |
| Linear SVM | BiLSTM | 548 | 387 | 1.29 (0.82–1.74) | 1.7 × 10⁻⁶ |
| Linear SVM | Random Forest | 772 | 292 | 3.86 (3.37–4.35) | 3.6 × 10⁻⁴⁹ |
| Linear SVM | Naive Bayes | 1,177 | 267 | 7.32 (6.76–7.84) | 9.1 × 10⁻¹³⁵ |
| Logistic Regression | BiLSTM | 489 | 436 | 0.43 (−0.06 to 0.88) | 0.26, not significant |
| Logistic Regression | Random Forest | 617 | 245 | 2.99 (2.55–3.45) | 2.0 × 10⁻³⁶ |
| Logistic Regression | Naive Bayes | 1,056 | 254 | 6.45 (5.90–6.95) | 7.6 × 10⁻¹¹⁵ |
| BiLSTM | Random Forest | 815 | 496 | 2.56 (2.03–3.13) | 1.8 × 10⁻¹⁷ |
| BiLSTM | Naive Bayes | 1,228 | 479 | 6.02 (5.43–6.61) | 2.8 × 10⁻⁷⁴ |
| Random Forest | Naive Bayes | 840 | 410 | 3.46 (2.91–3.95) | 3.1 × 10⁻³³ |

39 of the 45 comparisons (15 pairs on three test sets) are significant after Holm's correction; the largest significant corrected p-value is 0.014. Among the TF-IDF models even the closest pair differs: on the combined test set the linear SVM alone classifies 257 articles correctly and logistic regression alone 149, and the SVM is also ahead on each split (by 0.61 points on ISOT, p = 0.004; by 1.28 points on WELFake, p = 0.0007). The six differences that are not significant are all below 1.2 points:

- The BiLSTM and logistic regression do not differ on the combined test set (0.43 points, p = 0.26) or on WELFake (0.17 points in the BiLSTM's favour, p = 1). On ISOT logistic regression is ahead by 0.80 points (p = 0.014).
- The SVM is ahead of the BiLSTM on ISOT and on the combined test set, but its 1.11-point lead on WELFake is not significant (p = 0.125).
- On ISOT the BiLSTM, Naive Bayes and the Random Forest lie within 0.7 points of each other, and none of their three differences is significant (p = 0.125 to 1).

The order of the models is not the same on both splits: Naive Bayes is 0.61 points ahead of the Random Forest on ISOT but 9.99 points behind it on WELFake. Among the first five models (30 tests) the ISOT difference was significant (p = 0.021). Adding the BiLSTM raised the number of tests to 45, and after Holm's correction it no longer is (p = 0.125), because a corrected p-value depends on how many comparisons are made. The uncorrected bootstrap intervals of the two small ISOT differences around the Random Forest exclude zero (0.16 to 1.11 and 0.16 to 1.21 points), so these differences sit at the edge of what this test set can show. These tests compare the models on test articles from the same sources as their training data; which model is better on other sources is a different question (cross-dataset results below).

**Calibration.** Expected calibration error (ECE) and the errors made with a confidence of 90% or more, on the combined test set:

| Model | ECE combined | ECE ISOT | ECE WELFake | Errors at ≥ 90% confidence | Accuracy at ≥ 90% confidence |
|---|---|---|---|---|---|
| DistilBERT | 0.005 | 0.003 | 0.013 | 101 of 178 (57%) | 99.2% of 12,278 |
| Linear SVM | 0.008 | 0.018 | 0.011 | 151 of 793 (19%) | 98.4% of 9,738 |
| Logistic Regression | 0.056 | 0.064 | 0.043 | 51 of 901 (6%) | 99.3% of 7,109 |
| BiLSTM | 0.005 | 0.009 | 0.019 | 172 of 954 (18%) | 98.2% of 9,599 |
| Random Forest | 0.143 | 0.162 | 0.112 | 6 of 1,273 (0.5%) | 99.6% of 1,700 |
| Naive Bayes | 0.020 | 0.070 | 0.071 | 146 of 1,703 (9%) | 97.3% of 5,320 |

- DistilBERT, the linear SVM and the BiLSTM are well calibrated (ECE at most 0.019 on every test set); the two neural models' probabilities are temperature-scaled on held-out training articles (§9). DistilBERT, however, makes more than half of its few errors with a confidence of 90% or more (101 of 178; 71 of 129 on WELFake): when it is wrong, it is usually confidently wrong. The BiLSTM makes 18% of its errors that confidently, about as many as the SVM.
- The Random Forest is under-confident. Its probability is the share of its 200 trees that vote FAKE, which seldom approaches 0 or 1: its average confidence is 0.76 against an accuracy of 0.90. Only 1,700 of its predictions reach 90% confidence, and 99.6% of those are right.
- Logistic regression is under-confident as well (average confidence 0.87 against an accuracy of 0.93).
- Naive Bayes is under-confident on ISOT (average confidence 7.0 points below its accuracy) and over-confident on WELFake (7.1 points above). On the combined test set the two largely cancel, and its ECE falls to 0.020 against 0.070 and 0.071 on the splits. A calibration measure on pooled data can hide miscalibration, so the Models page shows the reliability diagrams for each split as well.

**Near-duplicates and repeated titles.** 345 test articles (84 ISOT, 261 WELFake) have a training article of either dataset with a TF-IDF cosine similarity of at least 0.9, and 201 (35 and 166) have the same normalised title as a training article; 407 have one or both. Accuracy with and without these 407 articles:

| Model | ISOT test | WELFake test | Combined test |
|---|---|---|---|
| DistilBERT | 0.994 → 0.994 | 0.973 → 0.974 | 0.986 → 0.986 |
| Linear SVM | 0.962 → 0.962 | 0.895 → 0.888 | 0.936 → 0.934 |
| Logistic Regression | 0.956 → 0.956 | 0.882 → 0.877 | 0.928 → 0.927 |
| BiLSTM | 0.948 → 0.948 | 0.884 → 0.877 | 0.923 → 0.921 |
| Random Forest | 0.941 → 0.941 | 0.828 → 0.818 | 0.898 → 0.895 |
| Naive Bayes | 0.947 → 0.947 | 0.728 → 0.714 | 0.863 → 0.861 |

On ISOT the change is at most 0.05 points and on the combined test set at most 0.26. On WELFake the TF-IDF models lose 0.5 to 1.4 points and the BiLSTM 0.6, about as much as the half-width of their confidence intervals (0.8 to 1.3 points): their WELFake scores are somewhat inflated by near-copies of training articles, which exact deduplication does not catch. DistilBERT does not lose accuracy. (The shortcut-probe report below counts 81 and 255 near-duplicates, because it compares each test split only with the training split of its own dataset.)

### Cross-dataset results

Accuracy on the ISOT / WELFake test splits:

| Model | A: ISOT only | B: ISOT + WELFake (served) | C: WELFake only |
|---|---|---|---|
| DistilBERT | 0.998 / 0.641 | 0.994 / 0.973 | 0.772 / 0.977 |
| Linear SVM | 0.984 / 0.547 | 0.962 / 0.895 | 0.711 / 0.954 |
| Logistic Regression | 0.978 / 0.569 | 0.956 / 0.882 | 0.709 / 0.941 |
| BiLSTM | 0.980 / 0.561 | 0.948 / 0.884 | 0.644 / 0.890 |
| Random Forest | 0.964 / 0.606 | 0.941 / 0.828 | 0.652 / 0.902 |
| Naive Bayes | 0.946 / 0.537 | 0.947 / 0.728 | 0.679 / 0.912 |

TF-IDF models trained on ISOT alone reach 95–98% on ISOT but only 54–61% on WELFake, close to the 56% obtained by always answering REAL. The reverse direction (setup C) also drops, to 65–71% on ISOT. Each dataset therefore teaches mostly its own sources' style. Training on both (setup B) costs at most 2.3 points on ISOT and gains 19–35 points on WELFake, which is why the application serves the setup-B models.

DistilBERT does not clearly transfer better. Trained on ISOT alone, it reaches the highest accuracy on WELFake (64.1%, 3.5 points above the best TF-IDF model) but the lowest F1 for the FAKE class (0.431 against 0.60–0.66), and its ROC-AUC (0.722) is below Random Forest's (0.740). The models fail in opposite directions: the ISOT-only TF-IDF models label 59–75% of the WELFake real articles FAKE, while DistilBERT labels 69% of the WELFake fake articles REAL (recall 0.31). Because 56% of the WELFake test articles are real, erring towards REAL raises accuracy without separating the classes any better. In the other direction (setup C) DistilBERT is better on every measure: 77.2% accuracy on ISOT against 65–71%, F1 0.722 against 0.50–0.62 and ROC-AUC 0.848 against 0.76–0.79. Pretraining on general English therefore helps in one direction only, and a fine-tuned transformer still learns mainly the style of its training sources. With both datasets (setup B) it loses only 0.4 points on ISOT and gains 33 points on WELFake.

The BiLSTM, which reads word order but has no pretraining, sides with the TF-IDF models. Trained on ISOT alone it reaches 98.0% on ISOT and 56.1% on WELFake, labelling 71% of the WELFake real articles FAKE; trained on WELFake alone it reaches 64.4% on ISOT and labels 75% of the ISOT fake articles REAL (F1 0.389, the lowest of all models). Its ROC-AUC is the highest of all models in setup A (0.744) and second to DistilBERT's in setup C (0.841 against 0.848), so its scores rank the unseen articles somewhat better than the TF-IDF models' do, but the 50% threshold it learned on one dataset does not carry over to the other.

For all models, the setup-B numbers come from sources similar to the training data: WELFake's split is random, so the same publishers appear in its training and test parts. Neither dataset records the publisher of each article, so a test on publishers never seen in training is not possible with this data; setup A is the closest substitute, and on articles from entirely new sources accuracy should be expected to be lower.

### Fact-checker labels (LIAR)

Scores of the served models on the 10,133 LIAR statements rated true or mostly true (REAL, 4,506) and barely true, false or pants on fire (FAKE, 5,627), with 95% bootstrap intervals, ordered by ROC-AUC. Answering FAKE for every statement gives accuracy 0.555, F1 0.714 and ROC-AUC 0.5, and giving every statement P(FAKE) = 0.555 gives a Brier score of 0.247:

| Model | Accuracy | F1 | ROC-AUC | Brier | Predicted REAL |
|---|---|---|---|---|---|
| DistilBERT | 0.556 (0.547–0.565) | 0.639 | 0.561 (0.550–0.573) | 0.377 | 32.7% |
| BiLSTM | 0.551 (0.541–0.561) | 0.653 | 0.556 (0.546–0.567) | 0.351 | 26.0% |
| Naive Bayes | 0.546 (0.536–0.556) | 0.646 | 0.549 (0.538–0.561) | 0.254 | 27.4% |
| Logistic Regression | 0.553 (0.543–0.563) | 0.698 | 0.545 (0.535–0.556) | 0.295 | 7.6% |
| Linear SVM | 0.550 (0.540–0.559) | 0.694 | 0.536 (0.526–0.547) | 0.341 | 8.4% |
| Random Forest | 0.554 (0.544–0.564) | 0.710 | 0.519 (0.508–0.530) | 0.335 | 1.7% |

Mean P(FAKE) by PolitiFact rating (all 12,756 statements):

| Model | True | Mostly true | Half true | Barely true | False | Pants on fire |
|---|---|---|---|---|---|---|
| DistilBERT | 0.603 | 0.653 | 0.672 | 0.700 | 0.683 | 0.744 |
| BiLSTM | 0.687 | 0.690 | 0.709 | 0.726 | 0.732 | 0.766 |
| Naive Bayes | 0.564 | 0.557 | 0.560 | 0.572 | 0.576 | 0.615 |
| Logistic Regression | 0.739 | 0.731 | 0.738 | 0.753 | 0.749 | 0.779 |
| Linear SVM | 0.807 | 0.796 | 0.803 | 0.814 | 0.813 | 0.839 |
| Random Forest | 0.827 | 0.823 | 0.824 | 0.830 | 0.834 | 0.838 |

No model is more accurate than answering FAKE every time: every accuracy interval contains 0.555, and every F1 score is below the 0.714 that labelling everything FAKE gets. The models lean that way too. Logistic regression, the SVM and Random Forest label 92–98% of the statements FAKE, and Naive Bayes and the neural models 67–74%, while 44.5% are rated true or mostly true. A one-sentence statement probably shares little with the long agency reports that make up most of the REAL training articles. Even statements rated true get a mean P(FAKE) between 0.56 and 0.83, and every Brier score (0.254–0.377) is worse than the constant 0.555 (0.247).

The scores still carry a weak signal about the rating. Every ROC-AUC lies between 0.52 and 0.56, with an interval that excludes 0.5. Mean P(FAKE) is highest for *pants on fire* in every model. From *true* to *pants on fire* it rises most in DistilBERT (0.60 to 0.74) and the BiLSTM (0.69 to 0.77, higher at every step), and least in Random Forest (0.83 to 0.84). Counting *half true* as REAL makes REAL the majority (55.9% of 12,756), and accuracy then falls to 0.44–0.51, below that of always answering REAL. On claims judged by a fact-checker, the style models are therefore close to chance. This is what §6 predicts: they learned to recognise publishers, and whether a claim is true does not show in its wording.

### Effect of the preprocessing revision

The cleaning described in §7 is the second version. The first removed every negation and let several patterns delete ordinary text after a marker; its results are kept in `ml_models/preprocessing_v1/`. Accuracy of the served models, first version → current:

| Model | Combined test | WELFake test | Setup A on WELFake |
|---|---|---|---|
| DistilBERT | 0.986 → 0.986 | 0.973 → 0.973 | 0.661 → 0.641 |
| Linear SVM | 0.937 → 0.936 | 0.896 → 0.895 | 0.550 → 0.547 |
| Logistic Regression | 0.925 → 0.928 | 0.875 → 0.882 | 0.568 → 0.569 |
| Random Forest | 0.893 → 0.898 | 0.817 → 0.828 | 0.607 → 0.606 |
| Naive Bayes | 0.862 → 0.863 | 0.726 → 0.728 | 0.539 → 0.537 |

The ISOT test split holds exactly the same 7,661 articles in both versions (checked row by row); the revised patterns alone change the DistilBERT input of 3.3% of the ISOT articles. In WELFake one more article survives cleaning (23,884 instead of 23,883), which reshuffles its random split, so its test set is a different draw of 4,777 articles from the same pool. The revision changes the scores by less than one point, except DistilBERT trained on ISOT alone, which loses two points on WELFake; the scores hardly depended on the deleted negations and sentences. The revision is about faithfulness: the models now receive what the article says.

### Shortcut probes

If the classes differed only in what the articles claim, a classifier that cannot see any content word should do little better than always answering the larger class. `train/bias_report.py` trains two such throwaway classifiers (logistic regression, 5-fold cross-validation on all articles, with the vectorizer fitted on the training folds only; nothing is saved), on the text after the same boilerplate removal as the served models:

| Probe | What it sees | ISOT | WELFake |
|---|---|---|---|
| Majority class | nothing | 54.6% | 56.2% |
| Stopwords only | NLTK stopwords such as "the", "of", "would", "but" (negations excluded), as unigrams and bigrams | 92.2% | 79.3% |
| Surface counts | six numbers: length, "!", "?", ALL-CAPS words, digits, quote marks | 83.2% | 74.7% |

Function words alone recognise the class of 92.2% of ISOT articles, close to the served logistic regression (95.6%), and six counts reach 83.2%. Much of what the models score on is therefore writing style (sentence structure, punctuation, length) rather than what the articles claim. A third probe tells the two datasets apart from their TF-IDF text with 86.6% accuracy (majority 61.6%), so the datasets also differ in style from each other, which is consistent with the cross-dataset drop above.

**Near-duplicates.** Deduplication removes exact copies only. For each test article, the report finds the most similar training article (TF-IDF cosine similarity). 81 ISOT test articles (1.1%) and 255 WELFake test articles (5.3%) have a training article with similarity ≥ 0.9, a near-copy that exact deduplication does not catch. The models are more accurate on them (SVM 99.6% against 88.9% on the other WELFake test articles), but they are few: without them the SVM's WELFake accuracy would be 88.9% instead of 89.5%. The effect on the reported results is under one point.

### Controlled robustness check

`train/robustness.py` runs twelve synthetic articles through every model (`ml_models/robustness.json`). They are written for this test about a fictional town and are not real news; each group changes one thing only. A model that judged content would stay stable when only the style or wording changes and move when the claim changes. P(FAKE) per model:

| Case | DistilBERT | BiLSTM | SVM | LR | RF | NB |
|---|---|---|---|---|---|---|
| A1 Wire style | 0.005 | 0.021 | 0.038 | 0.057 | 0.105 | 0.091 |
| A2 Same facts, tabloid style | 0.148 | 0.330 | 0.914 | 0.706 | 0.530 | 0.542 |
| A3 Same facts, blog style | 0.017 | 0.424 | 0.862 | 0.602 | 0.475 | 0.412 |
| A4 Wire style + video footer | 0.005 | 0.105 | 0.300 | 0.190 | 0.390 | 0.225 |
| B1 Wire style, absurd claim | 0.005 | 0.087 | 0.045 | 0.062 | 0.125 | 0.111 |
| B2 Wire style, opposite outcome | 0.005 | 0.008 | 0.033 | 0.061 | 0.135 | 0.100 |
| B3 Vaccine is safe | 0.006 | 0.022 | 0.000 | 0.016 | 0.100 | 0.112 |
| B4 Vaccine is not safe (B3 negated) | 0.006 | 0.017 | 0.001 | 0.034 | 0.080 | 0.182 |
| C1 Paraphrase 1 (= A1) | 0.005 | 0.021 | 0.038 | 0.057 | 0.105 | 0.091 |
| C2 Paraphrase 2 | 0.006 | 0.049 | 0.027 | 0.051 | 0.210 | 0.111 |
| C3 Paraphrase 3 | 0.007 | 0.323 | 0.812 | 0.478 | 0.290 | 0.229 |
| C4 Paraphrase 4 | 0.006 | 0.210 | 0.459 | 0.219 | 0.110 | 0.273 |
| *Spread, style (A1–A4)* | 0.14 | 0.40 | 0.88 | 0.65 | 0.42 | 0.45 |
| *Spread, wording (C1–C4)* | 0.00 | 0.30 | 0.78 | 0.43 | 0.18 | 0.18 |
| *Change, negation (B3→B4)* | 0.00 | 0.00 | 0.00 | 0.02 | 0.02 | 0.07 |

LR = logistic regression, RF = Random Forest, NB = Naive Bayes; spread = highest minus lowest P(FAKE) in the group. With the first preprocessing version (`ml_models/preprocessing_v1/robustness.json`) B3 and B4 gave identical inputs and identical scores for the four TF-IDF models.

The TF-IDF models follow style: the same facts move SVM from 0.04 as a wire report to 0.91 as a tabloid post, and paraphrase 3 of the wire report reaches 0.81. None of the six models reacts to the claim: the absurd claim (a wall against satellites reading residents' thoughts) and the reversed vote score like the original, and negating the vaccine sentence moves P(FAKE) by at most 0.07. DistilBERT is stable across wording and judges every wire-style article REAL with P(FAKE) ≤ 0.007, the absurd one included. The BiLSTM follows style and wording like the TF-IDF models, but less strongly (spreads 0.40 and 0.30): the blog version of the facts raises it from 0.02 to 0.42 and paraphrase 3 to 0.32, though it never crosses 0.5 on these articles. With one article per condition these results illustrate the behaviour rather than estimate it, but they agree with §6 and the probes above: the models recognise how an article is written, not whether it is true.

## 12. Explainability

Every prediction includes the terms that moved the model's output, and the Explainability page highlights them in the article. The explanation describes the model's statistical signal, not the truth of the article, and the interface says so next to every explanation.

| Model | Term contribution | Direction |
|---|---|---|
| Logistic Regression | TF-IDF value × coefficient | Signed: positive → FAKE, negative → REAL |
| Calibrated Linear SVM | TF-IDF value × mean coefficient of the 5 calibration folds | Signed |
| Calibrated Naive Bayes | TF-IDF value × (log P(term \| FAKE) − log P(term \| REAL)), averaged over the 5 folds | Signed |
| Random Forest | TF-IDF value × feature importance | Unsigned (importance only) |
| BiLSTM | Gradient × input on its word embeddings (as for DistilBERT below), summed over repeats of the word; numbers, stopwords and words outside its vocabulary are left out | Signed |
| DistilBERT | Gradient × input: gradient of (FAKE logit − REAL logit) with respect to each token's input embedding, multiplied by that embedding and summed over its dimensions; summed over the tokens of a word and over repeats of the word | Signed |

For the linear models the contributions are exact: the tests check that the sum of all contributions plus the intercept reproduces each estimator's own decision score. Random Forest decisions depend on combinations of features, so the importance-weighted terms show what the forest relies on overall rather than an exact decomposition. Weights are computed once per loaded model and cached.

DistilBERT has no per-term weights to read: the effect of a word depends on its context. Gradient × input is a first-order approximation of how much each word pushes the logit difference, so the terms show where the model was most sensitive, not an exact decomposition of its output. It needs one backward pass per article (25 ms on the GPU, 118 ms on the CPU). Only the first 256 tokens the model actually read can appear, and stopwords, punctuation and single characters are left out of the list, as they are for the TF-IDF models. For the same reason DistilBERT has no global term list (`GET /models/distilbert/features` returns 404); it is explained per article only.

The BiLSTM is explained the same way: the gradient of its logit difference is taken through the LSTM back to each word's embedding and summed over repeats of the word (45 ms on the GPU, 133 ms on the CPU). The cuDNN library computes LSTM gradients only in training mode, so the LSTM layer is switched to it for this pass; with a single layer it has no dropout of its own, so the output does not change. Only words among the first 300 the model read can appear; numbers (all read as one token), stopwords and words outside its vocabulary are left out. It has no global term list either (`GET /models/bilstm/features` returns 404).

### What the models learned overall

`GET /models/{model}/features` returns the terms with the largest weights. Examples from the served models:

| Model | Strongest REAL terms | Strongest FAKE terms |
|---|---|---|
| Logistic Regression | said, president donald, weekdays, pic twitter, not | us, watch, october, hillary, anti, via |
| Linear SVM | (similar to logistic regression); also: not think | also: entire story, sputnik |
| Naive Bayes | rohingya, catalan, myanmar, hariri, puigdemont, bit ly | video via, via youtube, pravda ru, js, fjs, filessupport, wire subscribe, member tv |
| Random Forest (unsigned) | said, president donald, hillary, weekdays | |

Two kinds of signal are visible:

- **Remaining source traces.** Terms such as "js", "fjs", "filessupport", "wire subscribe" and "pravda ru" are fragments of embedded scripts, subscription prompts and site names that the boilerplate removal did not catch. They identify a source, not a falsehood.
- **Topic and period.** "rohingya", "catalan" and "puigdemont" are 2017 news topics covered by Reuters; "hillary" and "october" are typical of the 2016 election coverage on the fake sites. Reporting style also matters: "said" (attributed quotes) and the weekday names of agency datelines ("said on Tuesday") point to REAL.
- **Negation as a style cue.** Since negations are kept (§7), "not" is among the strongest REAL terms of logistic regression, and "not think" of the SVM: Reuters quotes people denying things ("does not think") more often than the fake sites do. The models use "not" the way they use "said", as a marker of agency reporting, not as an operator that reverses a claim (§11).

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
    mm --> lm["services/lstm_model.py<br/>BiLSTM wrapper (optional)"]
    cfg["app/config.py<br/>.env: DATABASE_URL, CORS_ORIGINS, LOG_LEVEL"] --> main
    cfg --> dbm
    tr["train/common.py, external.py"] --> pp
```

- **Startup.** The FastAPI lifespan loads every model once (`model_manager.load_models`). A model that fails to load is recorded and skipped; `/health` lists it, and only requests for that model fail. Then `migrate_db()` runs `alembic upgrade head`.
- **Optional neural models.** PyTorch is imported only when the BiLSTM or DistilBERT is loaded (`model_manager.OPTIONAL_MODELS`, `load_optional_model`). If PyTorch or a model's weights (`ml_models/bilstm/`, `ml_models/distilbert/`) are missing, `/health` reports why, `/predict` with that model returns 503, and Compare runs the models that are loaded. `LstmClassifier` (`services/lstm_model.py`) and `TransformerClassifier` (`services/transformer_model.py`) have the same `predict_proba` interface as a scikit-learn pipeline, so prediction, comparison and evaluation code treat all six models alike; each declares an `input_kind`, from which the predictor gives it the lightly cleaned text and lets it explain itself. They run on the GPU when CUDA is available and on the CPU otherwise.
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
    layout --> claims["Claim check<br/>/verify-claims, /claim-checks"]
    layout --> dash["Dashboard<br/>/analytics, /history, /models"]
    layout --> analytics["Analytics<br/>/analytics"]
    layout --> history["History<br/>/history, /history/{id}"]
    layout --> models["Model performance<br/>/models"]
    layout --> about["About<br/>/models"]

    home & compare & explain --> verdict["Verdict, Explanation, TermList,<br/>HighlightedText"]
    home & claims --> claimui["ClaimCheck, ClaimText, ClaimVerdict,<br/>SavedClaimChecks (claims page)"]
    dash & analytics & models --> charts["charts.jsx, ScoreDotPlot<br/>ChartCard, Legend, DataTable, StatTile"]
    history --> modal["Modal, ConfirmDialog"]
    models & about --> cross["CrossDataset"]
    home & compare & explain & claims & dash & analytics & history & models & about --> api["api.js (axios)"]
```

- **Pages.** Each page fetches its data from the API through one axios instance (`api.js`). Pages show skeleton placeholders while loading and an error message when the API cannot be reached. All figures shown in the interface, including the About page's numbers, come from the API; nothing is hard-coded.
- **Theme.** Colours are CSS variables exposed as Tailwind colours, so components need no separate dark-mode styles. The chosen theme is stored in `localStorage` and applied before the first paint, so the page does not flash.
- **Charts.** REAL is blue and FAKE is orange, a pair checked to remain distinguishable for the common types of colour blindness in both themes; red and green are avoided. Every chart has a legend and a table view. Model scores are drawn as dot plots on a zoomed axis whose range is printed, because the scores lie close together (0.86–0.99 accuracy): bars starting at zero would hide the differences and bars on a truncated axis would exaggerate them.
- **Explanations.** Highlighted words are marked by colour and by underline style (solid for FAKE, dotted for REAL), so they do not depend on colour alone. Every explanation carries the not-a-fact-check notice and a note on how its method works.
- **Two signals.** The style models' score is labelled "P(unreliable-source style)" on every page that shows it, because it is the probability of the class learned from publisher labels, not of the claims being false. The optional claim check has its own page and a panel under each prediction; it runs only when the user asks, and the button names the services that receive parts of the text. Claim verdicts are badges with an icon and a text label in colours of their own (teal, violet and grey, checked for colour blindness in both themes), so they cannot be mistaken for the REAL/FAKE pair, and the claims are underlined in the article by character offset (solid, wavy, dotted). The two signals are never combined.
- **Optional models.** Model selectors read `/health` and show a model the API has not loaded as "(not available)" and disabled, so the BiLSTM and DistilBERT can only be chosen where they are installed. The Model performance page marks their timings as GPU measurements.
- **Interaction.** History search is debounced (a request is sent after the user stops typing), changing a filter returns to the first page, destructive actions need confirmation in a modal dialog (Escape closes it, focus is trapped inside and returns to the button that opened it), and results are reported with notifications announced to screen readers. Animations are disabled when the system asks for reduced motion.

## 15. Testing

| Layer | Tool | Covered |
|---|---|---|
| Backend API | pytest + FastAPI `TestClient`, temporary SQLite database | Every endpoint (success, validation errors, empty-after-cleaning), comparisons saved per model, history search, filters, sort, pagination, detail and delete, statistics and analytics against hand-computed numbers, CORS, OpenAPI documentation |
| Machine learning | pytest | Saved models are fitted TF-IDF pipelines with valid probabilities; explanation weights reproduce each model's own decision score; evaluation metrics against a hand-computed example; deduplication and a stratified, reproducible split; dateline and boilerplate removal, with checks that the surrounding sentences survive; negations kept, including apostrophe-less forms; DistilBERT probabilities, explanation signs and API use (run only when it is installed); the BiLSTM's tokenisation and vocabulary, and on a tiny untrained network its probabilities, padding invariance, temperature, explanation filtering, saving and loading, and API use (run wherever PyTorch is installed); the statistics of §10 (bootstrap resampling, McNemar p-values, Holm correction, calibration error, title matching) against hand-computed values; the LIAR loader (both label mappings, removal of conflicting, repeated and training-data statements) and its metrics against scikit-learn, on small hand-made files |
| Database and reliability | pytest | Migrations on fresh and pre-migration databases (upgrade and downgrade, rows kept); lost database connections give 503 and other errors 500 without leaking details; sessions are rolled back and closed; logs exclude query strings |
| Frontend | Vitest + Testing Library (jsdom), API mocked | Navigation to every page; prediction workflow and error messages; Compare, History, Dashboard, Analytics, Explainability and Model performance pages; the claim check under a prediction and on its page (runs only when asked, progress, unavailable state, errors, saved checks); claim marks by character offset; dialog focus handling; notifications; formatters, chart table views, theme; a placeholder while a page's code downloads, and a reload notice when the download fails |
| System | GitHub Actions + Docker Compose | On every push to master and every pull request: both test suites, lint and build, then the full stack is built and checked: all models load, a prediction is saved in PostgreSQL and the SPA is served |

The suites contain 286 backend and 106 frontend tests; all pass. With every optional part installed, one backend test is skipped: it checks the 503 response for a model that is not installed, and none is missing. Without PyTorch, as in CI, five BiLSTM tests (they need PyTorch but no trained weights) and four DistilBERT tests are skipped, and five more need the downloaded claim-check models. Some tests are parametrised over the models that are loaded, so CI collects 285 tests and runs 271. The backend tests use the real trained models, so a retrained model that breaks the API contract or the explanation maths fails the tests.

## 16. Limitations

- **Style, not truth.** The models learn the wording of their training sources, not whether claims are true. §12 shows they partly recognise sources, topics and the period of the articles. A well-written false article in a news-agency style can be classified REAL, and a true article in a tabloid style FAKE.
- **Source-level labels.** Both datasets label articles by the reputation of the site that published them, so the models learn "resembles sites judged unreliable", not "contains false claims".
- **Narrow domain.** The training data is mostly English-language US politics and world news from the mid-2010s. Accuracy on other topics, languages, periods or formats such as social-media posts is unknown and likely lower; the cross-dataset results (§11) show how much accuracy can drop on new sources, and on short statements rated by a fact-checker the models are close to chance (§11).
- **Bag of words.** TF-IDF ignores word order beyond bigrams and has no knowledge of the world, so the models cannot check facts or detect sarcasm or context. The BiLSTM and DistilBERT read word order and context, but they have no access to facts either: the BiLSTM does not beat logistic regression or the linear SVM, and DistilBERT's higher scores do not remove the cross-dataset gap (§11).
- **The neural models read only the beginning.** DistilBERT reads the first 256 tokens (about 200 words) and the BiLSTM the first 300 words, so the rest of a long article does not affect their predictions.
- **The neural models need extra resources.** Fine-tuning DistilBERT took 41 minutes on a GPU and training the BiLSTM about 4 minutes. Both are served only where PyTorch and their weights (269 MB and 27 MB) are installed, not in the Docker image, and their explanations are approximate.
- **Incomplete cleaning.** Some source traces (script fragments, subscription prompts, site names) remain in the training text (§12) and inflate the in-dataset scores. Cleaning can also create markers: the first version of negation handling turned a scraping artifact into a class cue (§7).
- **Negation is kept, not understood.** The TF-IDF models now receive "not", but treat it as one more word with a class weight; none of the models reverses its verdict when a claim is negated (§11).
- **No unseen-publisher test.** Neither dataset records the publisher of each article, so accuracy on publishers absent from training cannot be measured directly; the cross-dataset setups are the closest substitute.
- **No hyperparameter tuning.** Results use standard settings; tuned models might score slightly higher.
- **Prototype security.** There is no authentication or rate limiting; the application is intended for local or trusted use.
- **Analytics describe this app's usage**, not the prevalence of fake news.

## 17. Future development

- **Longer input for the transformer.** Classify long articles in overlapping 256-token windows and combine the results, or use a model with a longer context, so the whole article counts.
- **Better attributions.** Compare gradient × input with integrated gradients or occlusion (removing words and measuring the change), and check which agrees best with the model's behaviour.
- **Neural models in Docker.** A separate CPU-only PyTorch image variant with the BiLSTM and DistilBERT weights downloaded at build time.
- **Pretrained word vectors for the BiLSTM.** Starting the BiLSTM from GloVe vectors would show how much of DistilBERT's lead comes from knowing general English word meanings and how much from the transformer itself.
- **Better cleaning.** Remove the remaining script and subscription fragments found in §12, and test whether the cross-dataset gap narrows.
- **Publisher-aware evaluation.** Use a dataset with per-article publisher and date labels (for example NELA-GT) to test on publishers and periods not seen in training.
- **More and newer data.** Add datasets from other years, topics and languages, and evaluate on sources not seen in training (for example, leave-one-source-out testing).
- **Hyperparameter search** with cross-validation on the training split.
- **Claim-level checking.** Link articles to fact-checking databases, so the system can point to evidence rather than style.
- **Production hardening.** User accounts, rate limiting, PostgreSQL full-text search for history, and monitoring.

## 18. Implemented and planned features

| Area | Implemented | Planned |
|---|---|---|
| Models | Logistic Regression, calibrated Linear SVM, Random Forest, calibrated Naive Bayes; temperature-scaled BiLSTM and fine-tuned, temperature-scaled DistilBERT (both optional, local) | The neural models in Docker; full-length input for long articles; GloVe vectors for the BiLSTM |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, Brier, confusion matrices, timing; per-dataset scores; cross-dataset experiment for all six models; bootstrap confidence intervals, McNemar tests with Holm correction, calibration error and reliability diagrams; scores without near-duplicates and title overlaps; scores on statements rated by PolitiFact (LIAR) | Hyperparameter tuning; leave-one-source-out evaluation; the LIAR scores on the Model performance page |
| Explainability | Per-prediction term contributions for every model (gradient × input for the BiLSTM and DistilBERT); highlighted text; global top terms for the TF-IDF models | Integrated gradients or occlusion for the neural models |
| Application | Predict, Compare, Explainability, Claim check, Dashboard, Analytics, History, Model performance and About pages; light and dark themes | – |
| Data | PostgreSQL with Alembic migrations; history search, filters, pagination, deletion | Full-text search |
| Quality | 286 backend and 106 frontend tests, lint, GitHub Actions, Docker Compose smoke test | – |
| Operations | Docker Compose; request logging; error handling | Authentication, rate limiting |
