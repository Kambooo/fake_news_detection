# Fake News Detection System: Design, Implementation and Evaluation

This document is the technical description of the system. It covers the objectives and requirements, the architecture, the data and machine-learning method, the results, the implementation of the backend and frontend, testing, limitations and further work. All numbers come from the files the system produced (`metrics.json`, `tuning.json`, `cross_dataset.json`, `significance.json`, `bias_report.json`, `robustness.json`, `truth_eval.json`, `claim_check_eval.json`, `claim_diagnosis.json`, `claim_timing.json` and `fever_eval.json` in `backend/ml_models/`, and the claim check's version 1.0 results in `ml_models/claim_check_v1/`); nothing is estimated. Diagrams use Mermaid and render on GitHub.

Related documents: [API reference](API.md), [user manual](USER_MANUAL.md), [README](../README.md) (installation and commands), [demo](DEMO.md) (prepared articles, and a true fact told casually next to a false one in wire style, with the expected output of both signals).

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

Style cannot show whether a claim is true, so the system has a second, optional signal: a claim check that picks the factual claims of an article, looks for evidence on Wikipedia and lets a natural language inference (NLI) model judge each claim as supported, contradicted or undecided. The two signals answer different questions and are never combined into one score (§4).

Objectives:

1. Train and compare several classical text classifiers that label an English news article as FAKE or REAL, in the sense of the datasets' publisher labels, and compare them with a recurrent network trained from scratch (BiLSTM) and a fine-tuned transformer model (DistilBERT).
2. Evaluate them without data leakage, measure whether they generalise beyond the dataset they were trained on, and test what they actually respond to: the style of an article or its claims.
3. Explain each prediction by showing the words that influenced it, and state clearly that this is not fact checking.
4. Provide a web application to classify articles, compare models, browse saved predictions and analyse them.
5. Make the system reproducible: one command to run it, automated tests and continuous integration.
6. Add a second, separate signal that checks single factual claims against outside evidence, and measure where it can decide and where it cannot.

The main findings, reported in §11: models trained on one popular dataset (ISOT) reach 95–98% accuracy on its own test split but only 54–61% on articles from other sources, and fine-tuned DistilBERT reaches 99.8% on ISOT and still only 64% on other sources. A classifier that sees only an article's stopwords already recognises the class of 92.2% of ISOT articles. Rewording the same facts in a tabloid style can turn a REAL verdict into FAKE, while an absurd claim in news-agency style is judged REAL. On 10,133 short statements rated by the fact-checker PolitiFact, no model is more accurate than answering FAKE every time, and their ROC-AUC is 0.52–0.56. The models recognise how an article is written, not whether it is true. The served models are trained on two datasets, which narrows but does not close the gap between sources. The claim check's settings were chosen on claims of the FEVER benchmark, which are written from Wikipedia sentences. It decided 29 of 40 claims about well-known facts, 27 of them correctly. In three news-agency-style articles, each in a version with a true and one with a false key claim, every style model said REAL for all six versions, while the claim check judged five of the six key claims correctly and left the sixth undecided. On real news articles, however, it decided only 36 of 599 claims (6.0%): Wikipedia rarely covers the particular events that news reports. Under the written marking rules, 12 of the 17 SUPPORTED verdicts were correct but only 1 of the 19 CONTRADICTED: most contradictions came from passages about another person, event or period. The relevance gate that works best on FEVER (macro-F1 0.620 on FEVER claims not used for the choice, against 0.585 for the first version) also let wrong verdicts through on text that Wikipedia does not cover: in articles about a fictional town, 7 of 40 claims got a verdict, which can only be wrong. The served gate is therefore stricter: it gives 1 such verdict, and 0.594 on FEVER.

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
| F9 | Show each model's test-set metrics, the cross-dataset experiment and the scores on fact-checked statements | Implemented (Model performance page) |
| F10 | Describe the datasets, method and limitations in the application | Implemented (About page) |
| F11 | Classify with a deep-learning model (BiLSTM) and a transformer model (DistilBERT) | Implemented as optional models: each is served when PyTorch and its trained weights are installed locally (§9) |
| F12 | Check an article's factual claims against outside evidence and show a verdict with its evidence for each claim, separately from the style verdict | Implemented as an optional module (`POST /verify-claims`; Claim check page, and **Check claims** under a prediction; §9) |
| F13 | Save claim checks; list, reopen and delete them | Implemented (`claim_checks` table, `/claim-checks`) |

### Non-functional requirements

| ID | Requirement | How it is met |
|---|---|---|
| N1 | Valid probabilities | Every model exposes calibrated `predict_proba`; no confidence is derived from a scaled decision score, and the UI never shows 0% or 100% |
| N2 | No data leakage between training and test data | Deduplication before splitting, ISOT overlap removed from WELFake, TF-IDF fitted on the training split only (§10) |
| N3 | Response time | Cleaning and classification take about 1–70 ms per article on a laptop CPU for the TF-IDF models, depending on the model and article length (measured `processing_ms`; the Random Forest takes longest). DistilBERT takes about 15 ms on a GPU and 59 ms on a CPU and the BiLSTM about 17 ms and 26 ms, plus their explanations (§11). The optional claim check takes 1.4 s on the GPU and 7.8 s on the CPU for an article with 8 claims whose evidence is cached; a first check waits for Wikipedia's rate limit (97 s for 8 claims when not stopped), so the API stops it after 90 s and reports the claims it did not reach |
| N4 | Input validation | Text of 20–50,000 characters, known model names; invalid input returns 422 with a message |
| N5 | Fault tolerance | A model that fails to load is reported and only its requests fail (503); database errors return 503; unexpected errors return 500 without internal details |
| N6 | Privacy | Request logs contain method, path, status and duration only, never article text or query strings. Only the optional claim check sends anything out, and only when the user asks: search terms taken from the claims to Wikipedia, and the claims to Google Fact Check Tools if a key is set; a note next to every **Check claims** button names the services |
| N7 | Accessibility | Colour-blind-safe palette, verdicts never shown by colour alone, keyboard-usable dialogs with focus handling, table view for every chart, notifications announced to screen readers, reduced-motion support |
| N8 | Reproducibility | Fixed random seeds, pinned dependency versions, Docker Compose stack, schema migrations; the claim check's pretrained models are pinned to fixed revisions |
| N9 | Maintainability | Automated backend and frontend tests and lint, run by GitHub Actions on every push |
| N10 | Security | CORS limited to configured origins; ORM queries with bound parameters; search wildcards escaped; the API container runs as an unprivileged user. There is no authentication: the system is a single-user prototype and must not be exposed publicly as is |

## 3. System architecture

The system has three tiers:

1. **Presentation tier:** a React single-page application (SPA). Every page except the start page loads on its first visit, so opening the app does not download the charting library: 318 kB of JavaScript instead of 766 kB (minified; 105 instead of 233 kB compressed).
2. **Application tier:** a FastAPI service that cleans the text, runs the models, generates explanations, computes statistics and, if it is installed, checks claims against Wikipedia.
3. **Data tier:** PostgreSQL, which stores the predictions and the claim checks. Trained models, the claim check's pretrained models and the evaluation results are files (`backend/ml_models/`) loaded at startup.

Training runs offline in separate scripts (`backend/train/`). The API never trains; it only loads the saved pipelines.

```mermaid
flowchart LR
    user([User / browser])

    subgraph Frontend["React SPA (Vite, nginx in Docker)"]
        pages["Pages: Predict, Compare, Explainability,<br/>Claim check, Dashboard, Analytics,<br/>History, Model performance, About"]
        api_client["api.js (axios)"]
        pages --> api_client
    end

    subgraph Backend["FastAPI service"]
        routes["Routes<br/>prediction.py, analytics.py, claims.py"]
        schemas["Pydantic schemas<br/>(validation)"]
        predictor["predictor.py"]
        prep["preprocessing.py"]
        explainer["explainer.py"]
        manager["model_manager.py"]
        transformer["transformer_model.py, lstm_model.py<br/>(optional, PyTorch)"]
        claims["services/claims/<br/>extract, retrieve, nli, verify<br/>(optional, PyTorch)"]
        routes --> schemas
        routes --> predictor
        routes --> claims
        predictor --> prep
        predictor --> manager
        predictor --> explainer
        manager --> transformer
    end

    files[("ml_models/<br/>*.pkl, bilstm/, distilbert/, nli/, embedder/,<br/>metrics.json, cross_dataset.json")]
    db[("PostgreSQL<br/>predictions, claim_checks")]
    wiki(["Wikipedia API,<br/>Google Fact Check Tools<br/>(only with a key)"])
    cache[("data/cache/<br/>evidence cache")]

    subgraph Offline["Offline training (backend/train)"]
        data[("ISOT CSVs +<br/>WELFake CSV")]
        train["train_all.py / common.py"]
        cross["cross_dataset.py"]
        bert["train_distilbert.py,<br/>train_lstm.py (GPU)"]
        data --> train
        data --> cross
        data --> bert
    end

    user --> pages
    api_client -- "HTTP / JSON" --> routes
    routes -- "SQLAlchemy session" --> db
    manager -- "load at startup" --> files
    claims -- "load at startup" --> files
    claims -- "HTTPS, paced" --> wiki
    claims --> cache
    train -- "joblib + JSON" --> files
    cross -- "JSON" --> files
    bert -- "weights + JSON" --> files
```

### Claim-check pipeline

The claim check (`app/services/claims/`, §9) is a separate path through the API. It runs only when the user asks (`POST /verify-claims`), and the API starts and serves the style models without it; `/health` says whether it is available and, if not, why.

```mermaid
flowchart LR
    article["Article text"] --> extract["extract.py<br/>sentences (NLTK Punkt),<br/>rules pick at most 8<br/>check-worthy claims,<br/>datelines and framing removed"]
    extract --> query["retrieve.py<br/>search terms: names and years,<br/>else the first content words"]
    query -->|"paced requests"| wiki(["Wikipedia: search,<br/>then the best page in full"])
    query -.->|"only with a key"| fc(["Google Fact Check Tools"])
    query ---|"answers kept 30 days"| cache[("data/cache/")]
    wiki --> passages["3-sentence passages<br/>ranked by MiniLM similarity,<br/>the top 5 kept"]
    passages --> nli["nli.py<br/>DeBERTa-v3 NLI:<br/>P(entailment), P(contradiction)"]
    passages --> numbers["numbers.py<br/>number and date check<br/>(shown, does not decide)"]
    fc --> nli
    nli --> verify["verify.py<br/>relevance ≥ 0.5, support ≥ 0.8,<br/>contradiction ≥ 0.9<br/>(both met: conflict)"]
    numbers --> verify
    verify --> result["Verdict and evidence per claim,<br/>counts, no overall verdict"]
    result --> db[("claim_checks")]
```

Each claim needs two Wikipedia requests, and Wikimedia answers 10 requests a minute from a client without contact details in its User-Agent (200 with them), so the first check of an article with 8 claims takes over a minute and a half; with the evidence cached it takes 1–2 s on a GPU (§11). A source that fails for some claims adds a warning to the result; the request fails (504) only if no evidence could be fetched for any claim.

### Deployment

```mermaid
flowchart LR
    browser([Browser]) -- ":5173" --> nginx["frontend<br/>nginx serving the built SPA"]
    browser -- ":8000 (API calls)" --> api["backend<br/>uvicorn + FastAPI<br/>models baked into image"]
    api -- "db:5432" --> pg[("db<br/>postgres:17<br/>volume pgdata")]
```

`docker compose up --build` starts the three services. The backend waits for PostgreSQL's health check and applies database migrations at startup. The frontend's API URL is set at build time (`VITE_API_URL`). The database has no host port, so it does not clash with a local PostgreSQL installation. Its password defaults to `postgres`, which is acceptable only locally; the README explains how to set another. The backend runs as an unprivileged user, not as root. The Docker image contains the four TF-IDF models only: PyTorch and the 269 MB DistilBERT weights would multiply the image size, and the weights are not stored in Git. For the same reason the image has no claim check, whose two pretrained models take 469 MB (378 MB for the NLI model, 91 MB for the sentence embedder). The BiLSTM, DistilBERT and the claim check are served when the backend runs locally with them installed (README, sections "Optional: …").

## 4. Technology choices

| Concern | Choice | Reason |
|---|---|---|
| API | FastAPI 0.168 + Pydantic v2 | Typed request and response schemas, automatic validation, generated OpenAPI documentation |
| Persistence | PostgreSQL 17 via SQLAlchemy 2.1 (psycopg 3) | Relational history suits filtering and aggregation; the ORM keeps the SQL portable, so tests run on SQLite |
| Schema changes | Alembic | Versioned migrations applied at startup; existing data is kept |
| Machine learning | scikit-learn 1.10 `Pipeline(TfidfVectorizer, classifier)` | Trains in about a minute on a CPU, predicts in under a millisecond per article, gives interpretable weights, and saves the vectorizer together with the model |
| Transformer model (optional) | PyTorch 2.11 (CUDA 12.8) + Hugging Face Transformers 5.27, `distilbert-base-uncased` | DistilBERT keeps about 97% of BERT's language-understanding performance at 60% of its size, so it fine-tunes on a 6 GB consumer GPU and runs on a CPU |
| Recurrent model (optional) | PyTorch 2.11, a bidirectional LSTM built in the project | Reads word order without any pretraining, trains in minutes on the same GPU, and a 27 MB model runs on a CPU |
| Claim check (optional) | NLI model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT), sentence embedder `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0), NLTK Punkt, httpx and the MediaWiki API | Pretrained models, so nothing is trained and no claims labelled true or false are needed. The NLI model was fine-tuned on MultiNLI, FEVER-NLI and ANLI (FEVER pairs claims with Wikipedia evidence, the task closest to this one) and runs on a 6 GB GPU or a CPU; the small embedder (91 MB) ranks the passages before the slower NLI model reads the best five; Wikipedia is broad, free and needs no key |
| Text cleaning | NLTK stopword list and regular expressions | Simple, deterministic and identical at training and inference time |
| Frontend | React 19, Vite 8, React Router | Component model, fast development builds |
| Styling and charts | Tailwind CSS v4, Recharts | Utility classes on CSS variables give light and dark themes without duplicate styles; Recharts renders accessible SVG charts |
| Tests | pytest, FastAPI `TestClient`; Vitest, Testing Library | Tests call the real API and render real components with the API mocked |
| Deployment | Docker Compose; GitHub Actions | One command reproduces the system; every push is tested |

Classical models were chosen over deep learning for the first version because they train on a CPU in minutes, are fast to serve, and their weights can be read directly, which makes the explanations exact (§12). DistilBERT was added afterwards as an optional fifth model, to measure what a pretrained language model gains over bag-of-words features, at the cost of a GPU for training and slower, approximate explanations. A BiLSTM followed as a sixth optional model. It reads word order like DistilBERT but learns its word vectors only from the training articles, so comparing the three kinds of model separates what word order adds from what pretraining on general text adds.

**Why the claim check gives no overall score.** The two signals answer different questions: the style score says how much an article reads like the sources labelled unreliable in the training data, the claim check whether single claims agree with an encyclopedia. Weighting them into one number would need articles labelled by the truth of their claims, which the project does not have (§6), and would hide which signal caused a result. Most claims get NOT ENOUGH EVIDENCE (§11), which counts neither for nor against an article, so the verdict counts cannot be turned into a probability either. The interface therefore shows the two signals side by side, each with its own labels and colours, and the claim check gives verdicts per claim only.

## 5. Database design

Two tables store the predictions and the claim checks. Training metrics are versioned files, not database rows. The schema is managed by Alembic (`backend/migrations/versions`):

- `0001_initial` creates the `predictions` table if it does not exist, so databases created before Alembic upgrade cleanly.
- `0002_prediction_metadata` adds `processing_ms`, `source` (default `predict` for existing rows) and `comparison_id`, and indexes `created_at` and `comparison_id`.
- `0003_claim_checks` creates the `claim_checks` table of the optional claim check.

```mermaid
erDiagram
    PREDICTIONS {
        int id PK
        text article "original article text"
        string prediction "FAKE or REAL"
        float confidence "probability of the predicted class, 0-1"
        string model "logistic | svm | random_forest | naive_bayes | bilstm | distilbert"
        float processing_ms "cleaning + model time, NULL for old rows"
        string source "predict | compare"
        string comparison_id "groups the rows of one comparison"
        datetime created_at "UTC, set on insert, indexed"
    }
    CLAIM_CHECKS {
        int id PK
        datetime created_at "UTC, set on insert, indexed"
        text article "the checked text"
        json results "claims, evidence, scores, warnings, versions"
        int claims_checked
        int supported
        int contradicted
        int not_enough_evidence
        float processing_ms
        string nli_model "NLI model and revision"
    }
```

A comparison is stored as one row per model sharing a `comparison_id`. This keeps one row per model decision, so per-model statistics need no special cases, and the `source` filter can include or exclude comparisons. Explanations from the Explainability page are not stored.

A claim check is one row of `claim_checks`: the article, the whole response as JSON (the claims with their offsets, the evidence and its scores, warnings, model versions and thresholds), and the verdict counts and processing time as columns for the list of saved checks. Claim checks are never written to `predictions`, so the history, statistics and analytics describe the style models only.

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

**Test material for the claim check.** The claim check is pretrained and has no training data of its own. It is tested on five sets (§10): 40 short claims about well-known facts, written for this project in true/false and negated pairs; nine short articles written for this project, each with one true or false key claim; the twelve robustness articles about a fictional town (§11) and three news-agency-style articles about real facts, each in a true and a false version; 100 test articles of the two datasets; and 100 LIAR statements. Since version 1.1 the claim check is also tested, and tuned, on FEVER (Thorne et al., 2018), a benchmark of claims that annotators wrote from Wikipedia sentences and labelled SUPPORTS, REFUTES or NOT ENOUGH INFO, with the sentences that decide them as evidence. Its shared-task development set has two halves of 9,999 claims, `paper_dev` and `paper_test`: every setting of version 1.1 was chosen on a sample of `paper_dev`, and `paper_test` was only scored (§10). FEVER gives its evidence as sentence numbers in a 2017 Wikipedia dump of well over 1 GB, so the text of the evidence sentences comes from a published copy (copenlu/fever_gold_evidence). `data/download_fever.py` downloads the files (17 MB) and checks their checksums; they are used for evaluation only and not stored in the repository. FEVER's annotations are under the licences of the Wikipedia pages they come from, otherwise CC BY-SA 3.0. Two caveats: the NLI model was partly trained on FEVER's training claims, so its results there are a best case rather than its performance on news; and FEVER's claims are short, clean sentences, so the extractor and its clean-up are not tested on them. The PolitiFact part of FakeNewsNet is not used: it gives the articles' web addresses, so the articles would have to be collected from the original sites.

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

All six classifiers output P(FAKE). Apart from the settings below, the four TF-IDF models use scikit-learn defaults. Their main settings were chosen by a small hyperparameter search on a validation set taken from the training split (§10, *Hyperparameter search*): the regularisation strength of logistic regression and the SVM, the smoothing of Naive Bayes, and the number and depth of the Random Forest's trees. The search kept the SVM's default.

| Model | Configuration | How it decides |
|---|---|---|
| Logistic Regression | `LogisticRegression(alpha=0.125, max_iter=1000)`, L2 regularisation, C = 1/alpha = 8 (default 1) | A weighted sum of the TF-IDF values passed through the logistic function gives P(FAKE) directly |
| Linear SVM (calibrated) | `CalibratedClassifierCV(LinearSVC(C=1), method="sigmoid", cv=5)` | A linear SVM finds the maximum-margin separating hyperplane; its decision score is not a probability, so Platt scaling (a sigmoid fitted on held-out folds) converts it. The five fold models are averaged |
| Random Forest | `RandomForestClassifier(n_estimators=300)`, trees grown to full depth (default 100 trees; 200 before the search) | 300 decision trees, each grown on a bootstrap sample with a random subset of features at each split; P(FAKE) is the average of the trees' votes. Non-linear, but much larger and slower |
| Naive Bayes (calibrated) | `CalibratedClassifierCV(ComplementNB(alpha=0.01), method="sigmoid", cv=5)` (default alpha 1) | Complement Naive Bayes, a variant suited to text, estimates each term's weight from the other class's term counts; its probabilities are known to be badly calibrated, hence the sigmoid calibration |

C is the inverse of the regularisation strength: a larger C lets a linear model fit the training articles more closely. scikit-learn 1.10 sets it for logistic regression as alpha = 1/C, so C = 8 is written as alpha = 0.125. Naive Bayes's alpha is a different quantity: a pseudo-count added to every term count, so a smaller alpha trusts the observed counts more.

Naive Bayes is the classic baseline for text classification, logistic regression and linear SVMs are the usual strong linear models for TF-IDF features, and Random Forest represents a non-linear ensemble.

### BiLSTM (optional)

The project compares traditional machine learning, deep learning and transformers; the bidirectional LSTM (long short-term memory) network is the deep-learning model between the two. Like DistilBERT it reads the words in order, but it starts from nothing: its word vectors are learned from the training articles alone, with no pretraining on general English. `train/train_lstm.py` trains it in PyTorch (`services/lstm_model.py` holds the network):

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

The truncation is a real limitation: a long article is judged on its beginning only. Temperature scaling was needed because the fine-tuned network was over-confident; *T* > 1 softens its probabilities without changing any prediction. Its training settings are common values for fine-tuning DistilBERT and were not tuned; as for every model, nothing was chosen on the test data.

### Claim check (optional second signal)

The claim check is not a classifier, and nothing in it is trained in this project. For each check-worthy sentence of an article it searches Wikipedia for passages and lets a pretrained natural language inference (NLI) model decide whether a passage *entails* the sentence, *contradicts* it, or neither. The answer is a verdict per claim, SUPPORTED, CONTRADICTED or NOT ENOUGH EVIDENCE, with the evidence behind it (`app/services/claims/`; the pipeline is drawn in §3):

1. **Claim extraction** (`extract.py`). The article is split into sentences with NLTK's pretrained Punkt model, extended with titles it does not know, such as "Gov.". Rules skip the sentences an encyclopedia cannot confirm, each with a reason that the interface shows: fewer than 6 or more than 60 words, questions, quotations alone, opinions ("I think", "should"), first-person statements, sentences that start with a pronoun, publishing boilerplate (the patterns of §7), and sentences without a capitalised name, a number or a date. Reported speech ("X said that Y", "Y, X said", "Y, according to X") is checked as Y, because an encyclopedia records events, not who said what. Version 1.1 cleans the checked text further (`CLAIM_CLEANUP`, on by default): a dateline written with a hyphen ("KATHMANDU - ") or at the start of a later line (after a headline) is left out, and so are findings ("a study has found that Y"), an attribution followed by another clause ("Y, a panel said on Wednesday, revising …") and framing before a colon ("Scientists FINALLY admit what they've been hiding for YEARS: Y", "BREAKING: Y"). A frame that denies or hedges ("there is no way a jury would have determined that Y") is kept, because it does not claim Y. Only one layer of reporting is removed, so in "A survey has found that Y, officials said" the survey stays. Relative clauses stay as well: removing "who was born in Kenya" would hide the false part of a claim. Sentences with more kinds of signal (name, number, date) come first; at most 8 are checked, in text order. Each claim keeps its character offsets, so the interface can mark it in the article. A *personal message* would lose nearly all its sentences to the first-person rule, so when the whole text is conversational (the rule of §11, *Casual messages*), its sentences are read without their personal framing (`CLAIM_INFORMAL`, on by default): "my cousin reminded me last night that Y", "I heard that Y", "apparently Y" and a personal frame before a colon ("Fun fact my roommate told me …: Y") become Y, filler ("ok so", "honestly") and chat words are dropped, and so is a personal aside at the end (", i had no idea it was that old!!"); opinions and questions are still skipped. Such a claim's search leaves out a capitalised first word that is its only name ("The berlin wall fell in 1989" is searched as *berlin wall fell 1989*). Results record whether a text was read this way (`summary.informal`, `versions.informal`).
2. **Evidence retrieval** (`retrieve.py`). The search terms are the claim's names (runs of capitalised words) and years, or its first content words if it has no names; the whole sentence would usually find nothing, because Wikipedia's search expects every word in a page. One request returns the three best pages with their introductions and a second the best page in full. Version 1.1 adds a *subject search* as an option (`CLAIM_SEARCH=subject`; the default stays the search above, `terms`, for the reason given in §11): words of five or more capitals ("FINALLY") are not taken for names; when the claim opens with a name ("Mount Everest is …") and no page found is titled with it, that name is searched on its own and its pages come first; and the page read in full is the one titled with the claim's subject or another of its names, not simply the first result. The pages are cut into passages of three sentences; the 40 per page that share most words with the claim are ranked by the cosine similarity of their sentence embeddings (all-MiniLM-L6-v2) to the claim, and the five most similar go on. With a Google Fact Check Tools key, published fact-checks of similar claims are added. Requests are paced to Wikimedia's rate limit, retried once after HTTP 429 or 503, and cached on disk for 30 days; when Wikipedia cannot be reached, an older cached answer is used and the result says so.
3. **Natural language inference** (`nli.py`). DeBERTa-v3-base, fine-tuned on MultiNLI, FEVER-NLI and ANLI, reads each passage as the premise and the claim as the hypothesis and gives P(entailment), P(neutral) and P(contradiction).
4. **Decision** (`verify.py`), per claim:

| Rule | Setting |
|---|---|
| Relevance gate | Only evidence with a similarity of at least 0.5 to the claim may decide, as in version 1.0 (the FEVER grid chose 0.4; §11 gives the reason for keeping 0.5). NLI models often call a passage on the same topic but about another year or figure a contradiction |
| Support | P(entailment) ≥ 0.8 (version 1.0: 0.5) |
| Contradiction | P(contradiction) ≥ 0.9 (version 1.0: 0.7): stricter, because a wrong CONTRADICTED does more harm than a wrong SUPPORTED |
| Number check (version 1.1) | `numbers.py` compares the claim's lengths (m, km, ft, mi), temperatures (°C, °F) and years of a past event ("fell in 1975", "was born on 4 May 1961") with the values of each Wikipedia passage sentence about the claim's subject. A value of the same property (height, length, depth, width; boiling or freezing point; the same event) that differs by more than 10% (lengths) or 2 °C, or another year when the claim's year appears nowhere in the passage, is shown with the passage ("Number check (height): the claim says …; this passage says …"). With `CLAIM_NUMBER_CHECK=decide`, a relevant passage with such a value counts as contradicting the claim, whatever the NLI model says; the default, `show`, only shows it (§11) |
| Conflict | If relevant evidence both supports and contradicts the claim, the verdict is NOT ENOUGH EVIDENCE, marked as a conflict |
| Fact-checks | A published rating decides only if it is unambiguous ("False", "True" and the like) and the NLI model finds that the reviewed claim and the article's claim match in the direction the logic needs: a TRUE rating carries over if the reviewed claim entails the article's claim, a FALSE rating if the article's claim entails the reviewed one |
| Time limit | 90 s per article; claims not reached by then are reported as not checked |

There is no overall verdict for the article. In version 1.0 the thresholds were defaults set by hand, the relevance gate from the similarities of passages that decided a few hand-written claims about well-known facts, like those of the sanity set (§10). Version 1.1 chose the support and contradiction thresholds on FEVER's development claims (§10, §11), together with the search and the number check's mode, by rules written down before the first result. The grid also chose a relevance gate of 0.4, which was overruled after the other evaluations: it let passages about other subjects decide claims that Wikipedia does not cover (§11). Every result records the model revisions, thresholds and switches it was made with (`versions`); `CLAIM_SEARCH=terms`, `CLAIM_CLEANUP=0`, `CLAIM_NUMBER_CHECK=off` and the old thresholds give back version 1.0.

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

    trainset -.->|"10% held out"| tune["Hyperparameter search<br/>train/tune.py → tuning.json"]
    tune -.->|settings| fit
    trainset --> fit["Fit Pipeline(TfidfVectorizer, classifier)<br/>vectorizer fitted on train split only"]
    fit --> lr["Logistic Regression<br/>(C = 8)"]
    fit --> svm["CalibratedClassifierCV(LinearSVC C = 1,<br/>sigmoid, cv=5)"]
    fit --> rf["Random Forest (300 trees)"]
    fit --> nb["CalibratedClassifierCV(ComplementNB<br/>alpha = 0.01, sigmoid, cv=5)"]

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
- **Hyperparameters are chosen on the training split.** The search for the TF-IDF models scores its candidates on the same held-out 10% (*Hyperparameter search* below); no setting was chosen on the test split.

### Metrics

FAKE is the positive class. For each model, `metrics.json` records:

- **Accuracy**, the share of correct predictions.
- **Precision**, the share of articles labelled FAKE that are fake, and **recall**, the share of fake articles that were found.
- **F1**, the harmonic mean of precision and recall.
- **ROC-AUC**, the probability that a random fake article gets a higher P(FAKE) than a random real one; it does not depend on the 0.5 threshold.
- **Brier score**, the mean squared difference between P(FAKE) and the true label (0 is perfect); unlike the others it also penalises over- or under-confident probabilities.
- The confusion matrix, per-class precision/recall/F1, training time and batch inference time per article.

They are computed on the combined test set and separately on each dataset's test split.

### Hyperparameter search

`train/tune.py` chose the settings of the four TF-IDF models (§9) before their final training (`ml_models/tuning.json`):

- **Validation set.** The stratified 10% of the training split that the neural models hold out (4,975 articles, 2,227 of them fake). The TF-IDF vectorizer, with the settings of §8, is fitted once on the other 90% (44,773 articles) and shared by every candidate.
- **Candidates.** A few values around each default, always including the value used before the search:

| Model | Setting | Values tried | Chosen |
|---|---|---|---|
| Logistic Regression | C (set as alpha = 1/C) | 0.25, 0.5, 1, 2, 4, 8, 16, 32 | 8 (was 1) |
| Linear SVM | C | 0.03, 0.1, 0.3, 1, 3 | 1 (unchanged) |
| Random Forest | Number of trees × maximum depth | 100, 200, 300 × unlimited, 100, 50 | 300, unlimited (was 200, unlimited) |
| Naive Bayes | alpha | 0.01, 0.03, 0.1, 0.3, 1 | 0.01 (was 1) |

- **Criterion.** The lowest Brier score on the validation set, because the application shows a probability, not only a verdict, and the Brier score rewards both separating the classes and calibrated probabilities. Accuracy, F1, ROC-AUC and log-loss are recorded for every candidate as well.
- **Size limit.** A forest whose saved file would exceed 50 MB, the size above which GitHub warns about a file, was not eligible. The size is estimated from the forest's number of tree nodes, at the 10.7 bytes per node of the forest saved before the search (28.4 MB). 300 trees come to about 43 MB, so 400 (about 57 MB) were not tried.
- **Final training.** The chosen values were written into the training scripts (`tests/test_tune.py` checks that they match `tuning.json`), the four models were trained once on the whole training split, and only then evaluated on the test split; no choice was revisited afterwards. The results from before the search are kept in `ml_models/before_tuning/` and compared in §11.

On the validation set (Brier score, lower is better):

| Model | Before the search | Chosen | Validation accuracy, before → chosen |
|---|---|---|---|
| Linear SVM | 0.0449 | 0.0449 | 93.8% (unchanged) |
| Logistic Regression | 0.0565 | 0.0459 | 93.3% → 93.6% |
| Naive Bayes | 0.0970 | 0.0901 | 86.6% → 87.9% |
| Random Forest | 0.0965 | 0.0959 | 89.9% → 90.0% |

Logistic regression gains most from weaker regularisation. At C = 16 and 32 its Brier score rises again, although C = 16 has the highest validation accuracy (94.0%): between such neighbours the criterion decides. The SVM's default C = 1 was already the best of its five values. More trees help the Random Forest only slightly, while limiting its depth to 50 makes it worse (Brier 0.105). Naive Bayes improved steadily as its smoothing shrank, so its best value lies at the edge of the grid and a smaller alpha might score slightly better; the gains were shrinking (0.0909 at 0.03, 0.0901 at 0.01).

The search is small on purpose: one validation split instead of cross-validation, a handful of values per setting, and no tuning of the vectorizer, the BiLSTM or DistilBERT. It answers whether the default settings handicapped the TF-IDF models, not what their best possible scores are.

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

### Claim-check evaluation

`train/eval_claims.py` evaluates the claim check with its served settings: the thresholds and switches of §9, 8 claims per article and 5 passages per claim, no fact-check key, and no contact details in the User-Agent, so 10 Wikipedia requests a minute. Each part writes one section of `ml_models/claim_check_eval.json` with its date and settings. Nothing was tuned on these sets. Wikipedia's answers are cached (`data/cache/eval/`), so a rerun with the same search terms reads the same evidence and sends no requests. Every part ran with version 1.0 and again with version 1.1, after its settings had been chosen on FEVER; the version 1.0 results are kept in `ml_models/claim_check_v1/`.

- **FEVER** (`train/eval_fever.py`, `ml_models/fever_eval.json`; §6). Two measurements on each half. *Oracle:* the NLI step alone. For 500 SUPPORTS and 500 REFUTES claims (seed 42), each gold evidence set is the premise, every sentence preceded by its page title because FEVER's sentences often name their subject only by a pronoun, and the decision rule runs as if every set were relevant. *Pipeline:* 300 claims, 100 per label (seed 42), through retrieval, NLI and the decision rule as in the application, without extraction (FEVER's claims are single sentences), with live Wikipedia. FEVER's evidence comes from the 2017 dump and pages have changed since, so this is not the shared task's FEVER score. Every record keeps the pages found, whether a page of the gold evidence was among them, and the passages scored, so another NLI model, other thresholds and the number check can be compared offline on the same evidence; two runs on the same claims are compared with paired bootstrap intervals (1,000 resamples). Every choice of version 1.1 was made on `paper_dev` by rules written down before the first result (§11); `paper_test` was scored once with version 1.0 and once with the chosen settings. The relevance gate was then set back to 0.5 for a reason outside FEVER, after both values had been replayed on the stored test records (`--part override`), so `paper_test` is not untouched for that one setting.
- **Sanity set.** 40 claims about well-known facts (capitals, geography, history, science): 14 true/false pairs and 6 negation pairs. Each claim is checked on its own, without extraction. The expected verdict is never NOT ENOUGH EVIDENCE, so that answer counts as a miss, and wrong verdicts are counted apart from misses.
- **Fixed test articles.** Nine short articles in a news style, each built around one key claim with an expected verdict: a false height, temperature or date (Mount Everest is 6,120 metres tall, pure water boils at 50 °C, the Berlin Wall fell in 1975), a false place (the Eiffel Tower was completed for an exhibition in Lyon, the Amazon flows into the Indian Ocean), a negation (Canberra is not the capital of Australia) and three true claims, one of them in a tabloid style. They were first checked in the application, and they stay a fixed test, run end to end with extraction: nothing is tuned on them. Version 1.1's fixes address failures that their diagnosis found, so the articles are not an independent test of those fixes; the fixes' settings were chosen on FEVER, and the articles were run once afterwards. `train/diagnose_claims.py` traces each article stage by stage (`ml_models/claim_diagnosis.json`): for every sentence, whether it became a claim; for every claim, the search terms, the pages found, the passages with their similarity, the NLI probabilities and the rule that decided the verdict. For a missed key claim it names the first stage that fails (extraction, retrieval, the relevance gate or the NLI model) and checks what the right Wikipedia page, named by hand for each article, would have given.
- **Robustness articles.** The twelve Northbridge articles of the robustness check (§11). The town is fictional, so every claim should get NOT ENOUGH EVIDENCE, and the absurd claim of B1 must not be SUPPORTED. Three news-agency-style articles about real, stable facts are added, each in a true and a false version that differ only in one key claim: the Amazon flows into the Atlantic or the Pacific Ocean (R1), the Berlin Wall fell in 1989 or 1979 (R2), Wellington or Auckland is the capital of New Zealand (R3). Both signals score every version.
- **News articles.** 100 test articles, 25 labelled FAKE and 25 REAL from each dataset's test split (seed 42), checked with live Wikipedia: claims per article, the share of each verdict, and the time. A first pass without a time limit measures the uncached time per article; a second pass from the cache applies the served limit of 90 s and checks that the verdicts repeat. The publisher labels say nothing about single claims, so they cannot serve as expected verdicts. Instead, up to 50 of the decided verdicts (all of them, if fewer were decided) are written to a review sheet, to be marked as correct, wrong, or based on irrelevant evidence, noting where a wrong CONTRADICTED comes from the article's age. The marks follow rules stored with the results, and the share correct is given with a 95% Wilson interval.
- **LIAR statements.** 100 statements (§6), 50 from each side of the main mapping (seed 42), with PolitiFact's "Says …" prefix removed, so that the claim itself is checked.
- **Time.** `train/claim_timing.py` (`ml_models/claim_timing.json`) checks three test articles with 8 claims each, first with an empty cache and then from the cache, on the GPU and on the CPU, with the served NLI model, a smaller one (DeBERTa-v3-xsmall) and a larger one (DeBERTa-v3-large). Both versions were measured at normal process priority, since on the CPU the time also depends on other load.

## 11. Results

What these numbers measure is set out in §6: how well a model recognises the style of the publishers labelled fake or real, on test articles from the same sources as its training data. They are not rates of detecting false claims.

### Combined test set (12,438 articles)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| DistilBERT (fine-tuned) | 0.986 | 0.989 | 0.979 | 0.984 | 0.999 | 0.012 |
| Logistic Regression | 0.938 | 0.931 | 0.930 | 0.930 | 0.984 | 0.047 |
| Linear SVM (calibrated) | 0.936 | 0.917 | 0.943 | 0.930 | 0.983 | 0.047 |
| BiLSTM | 0.923 | 0.923 | 0.904 | 0.913 | 0.979 | 0.055 |
| Random Forest | 0.896 | 0.893 | 0.872 | 0.882 | 0.965 | 0.097 |
| Naive Bayes (calibrated) | 0.871 | 0.816 | 0.919 | 0.865 | 0.939 | 0.094 |

Confusion matrices (rows: true class; columns: predicted REAL, predicted FAKE; 6,870 real and 5,568 fake articles):

| Model | Real → REAL | Real → FAKE | Fake → REAL | Fake → FAKE |
|---|---|---|---|---|
| DistilBERT | 6,809 | 61 | 117 | 5,451 |
| Logistic Regression | 6,484 | 386 | 388 | 5,180 |
| Linear SVM | 6,397 | 473 | 320 | 5,248 |
| BiLSTM | 6,450 | 420 | 534 | 5,034 |
| Random Forest | 6,287 | 583 | 711 | 4,857 |
| Naive Bayes | 5,716 | 1,154 | 449 | 5,119 |

F1 per test split:

| Model | ISOT test | WELFake test |
|---|---|---|
| DistilBERT | 0.993 | 0.969 |
| Logistic Regression | 0.953 | 0.896 |
| Linear SVM | 0.957 | 0.888 |
| BiLSTM | 0.940 | 0.873 |
| Random Forest | 0.930 | 0.813 |
| Naive Bayes | 0.943 | 0.759 |

Training time and batch inference time. The TF-IDF models were measured on the development computer's CPU (Intel Core i5-8400), the BiLSTM and DistilBERT on its GPU (NVIDIA GTX 1660), so the two groups are not directly comparable:

| Model | Device | Training | Inference (ms / article) | Saved size |
|---|---|---|---|---|
| Logistic Regression | CPU | 50 s | 0.42 | 0.8 MB |
| Linear SVM | CPU | 53 s | 0.42 | 2.4 MB |
| Random Forest | CPU | 143 s | 0.50 | 42.6 MB |
| Naive Bayes | CPU | 49 s | 0.43 | 9.2 MB |
| BiLSTM | GPU | 3.7 min | 0.54 | 27.2 MB |
| DistilBERT | GPU | 41.3 min | 12.3 | 267.8 MB |

The TF-IDF times come from the retraining after the hyperparameter search (§10), when no GPU training ran on the same computer; the files are compressed with lzma. Training times include fitting the TF-IDF vectorizer and, for the calibrated models, five cross-validation folds; DistilBERT's includes two epochs over 44,773 articles and fitting the temperature, and the BiLSTM's four epochs over the same articles with the validation loss after each (building the vocabulary and fitting the temperature are not included). The BiLSTM was trained while another program used the same GPU, so its training and inference times may be inflated in the same way. A single request through the API, including cleaning, took about 1–70 ms for the TF-IDF models on the same machine, the Random Forest the longest: timed directly, it needs a median of 60 ms for one article with its 300 trees, against 38 ms with the 200 trees it had before the search (§10). The neural models were also timed one article at a time on an idle machine (20 ISOT articles, the same for both, after a warm-up, text preparation included):

| Model | Classify, GPU | Classify, CPU | Explanation (§12), GPU | Explanation, CPU |
|---|---|---|---|---|
| BiLSTM | 17 ms | 26 ms | 45 ms | 133 ms |
| DistilBERT | 15 ms | 59 ms | 25 ms | 118 ms |

One article at a time, the BiLSTM is no faster than DistilBERT on the GPU: it reads the words (up to 300) one after another, which leaves most of a GPU idle for a single article, while DistilBERT processes all its tokens at once. In batches it needs 0.54 ms per article on the GPU (table above) and 1.9 ms on the CPU (6 threads), and on the CPU it classifies one article in less than half of DistilBERT's time.

Observations:

- DistilBERT is best on every metric: it makes 178 errors on the 12,438 test articles where the best TF-IDF model makes 774, and its Brier score is four times lower. The gain is largest on the more varied WELFake split (F1 0.969 against 0.896).
- The cost is training on a GPU, inference 30 times slower even on a GPU, a model 110–320 times larger than the linear ones, and explanations that are approximate rather than exact (§12).
- The BiLSTM, which learns its word vectors from these articles alone, does not beat the linear TF-IDF models: its accuracy (0.923) lies between the linear SVM's and the Random Forest's, it makes 954 errors where logistic regression makes 774 and the SVM 793, and on the WELFake split its F1 is 2.3 points below logistic regression's (0.873 against 0.896). Its Brier score (0.055) lies between the linear models' (0.047) and those of Naive Bayes and the Random Forest (0.094 and 0.097). Reading word order is therefore not enough on its own at this data size, which suggests that DistilBERT's lead comes mainly from its pretraining on general English.
- Among the TF-IDF models, logistic regression and the calibrated linear SVM are level. With the settings from the hyperparameter search (§10), logistic regression is marginally ahead on accuracy (0.938 against 0.936), precision, ROC-AUC and Brier score, the SVM on recall (0.943 against 0.930), and their F1 is the same (0.930); McNemar's test below finds no difference on the combined test set. With tens of thousands of sparse features, a linear boundary is enough; the non-linear Random Forest is slower, 18–51 times larger, and less accurate.
- Naive Bayes finds most fake articles (recall 0.919) but labels many real articles fake (1,154 false positives, precision 0.816). It also loses most on the WELFake split, whose sources are more varied.
- The Brier scores rank the models as F1 does, except that Naive Bayes (0.094) is slightly ahead of the Random Forest (0.097): the forest separates the classes better (ROC-AUC 0.965 against 0.939) but its probabilities are under-confident (below). The Brier score mixes how well a model separates the classes with how well its probabilities are calibrated; calibration on its own is measured below.
- All models score lower on WELFake than on ISOT, so a single headline number overstates how well they handle news from varied sources.

### How certain are these results?

The analyses described in §10 (`significance.json`) answer three questions about the numbers above.

**Sampling error.** Accuracy with its 95% bootstrap confidence interval:

| Model | Combined test | ISOT test | WELFake test |
|---|---|---|---|
| DistilBERT | 0.986 (0.984–0.988) | 0.994 (0.992–0.995) | 0.973 (0.968–0.978) |
| Logistic Regression | 0.938 (0.934–0.942) | 0.959 (0.955–0.963) | 0.904 (0.896–0.912) |
| Linear SVM | 0.936 (0.932–0.940) | 0.962 (0.958–0.966) | 0.895 (0.886–0.903) |
| BiLSTM | 0.923 (0.919–0.928) | 0.948 (0.943–0.953) | 0.884 (0.875–0.892) |
| Random Forest | 0.896 (0.890–0.901) | 0.940 (0.934–0.946) | 0.825 (0.815–0.835) |
| Naive Bayes | 0.871 (0.866–0.877) | 0.949 (0.945–0.954) | 0.745 (0.735–0.758) |

The intervals reach about ±0.2 to ±0.6 points on the combined and ISOT test sets and ±0.5 to ±1.2 points on the smaller WELFake test set; the F1 intervals are similar.

**Are the differences real?** McNemar's test on the combined test set (the more accurate model first):

| More accurate | Compared with | Only the first right | Only the second right | Accuracy difference, points (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| DistilBERT | Logistic Regression | 715 | 119 | 4.79 (4.37–5.23) | 7.8 × 10⁻¹⁰³ |
| DistilBERT | Linear SVM | 735 | 120 | 4.94 (4.53–5.40) | 5.7 × 10⁻¹⁰⁷ |
| DistilBERT | BiLSTM | 877 | 101 | 6.24 (5.79–6.67) | 2.0 × 10⁻¹⁵³ |
| DistilBERT | Random Forest | 1,224 | 108 | 8.97 (8.47–9.54) | 2.5 × 10⁻²³⁸ |
| DistilBERT | Naive Bayes | 1,531 | 106 | 11.46 (10.87–12.03) | 2.2 × 10⁻³²² |
| Logistic Regression | Linear SVM | 122 | 103 | 0.15 (−0.08 to 0.39) | 0.46, not significant |
| Logistic Regression | BiLSTM | 553 | 373 | 1.45 (1.00–1.89) | 5.1 × 10⁻⁸ |
| Logistic Regression | Random Forest | 787 | 267 | 4.18 (3.71–4.65) | 1.4 × 10⁻⁵⁸ |
| Logistic Regression | Naive Bayes | 1,111 | 282 | 6.67 (6.11–7.21) | 7.3 × 10⁻¹¹⁵ |
| Linear SVM | BiLSTM | 548 | 387 | 1.29 (0.82–1.74) | 1.9 × 10⁻⁶ |
| Linear SVM | Random Forest | 784 | 283 | 4.03 (3.54–4.50) | 1.6 × 10⁻⁵³ |
| Linear SVM | Naive Bayes | 1,074 | 264 | 6.51 (5.99–7.04) | 1.8 × 10⁻¹¹⁴ |
| BiLSTM | Random Forest | 837 | 497 | 2.73 (2.19–3.26) | 1.9 × 10⁻¹⁹ |
| BiLSTM | Naive Bayes | 1,134 | 485 | 5.22 (4.64–5.81) | 1.6 × 10⁻⁵⁸ |
| Random Forest | Naive Bayes | 753 | 444 | 2.48 (1.96–2.98) | 5.9 × 10⁻¹⁸ |

42 of the 45 comparisons (15 pairs on three test sets) are significant after Holm's correction; the largest significant corrected p-value is 0.041. The three differences that are not significant are all below 1.2 points:

- Logistic regression and the linear SVM do not differ on the combined test set: logistic regression alone classifies 122 articles correctly and the SVM alone 103 (0.15 points, p = 0.46). They do differ on the splits, in opposite directions: the SVM is ahead on ISOT by 0.34 points (p = 0.041) and logistic regression on WELFake by 0.94 points (p = 0.0007).
- The SVM is ahead of the BiLSTM on ISOT and on the combined test set, but its 1.11-point lead on WELFake is not significant (p = 0.078).
- On ISOT, Naive Bayes and the BiLSTM differ by 0.14 points (p = 0.66).

The order of the models is therefore not the same on both splits: besides the two linear models, Naive Bayes is 0.94 points ahead of the Random Forest on ISOT (p = 0.003) but 7.98 points behind it on WELFake. Logistic regression is ahead of the BiLSTM on every test set (by 1.07 to 2.05 points), where with its settings from before the hyperparameter search the two did not differ on the combined test set or on WELFake. These tests compare the models on test articles from the same sources as their training data; which model is better on other sources is a different question (cross-dataset results below).

**Calibration.** Expected calibration error (ECE) and the errors made with a confidence of 90% or more, on the combined test set:

| Model | ECE combined | ECE ISOT | ECE WELFake | Errors at ≥ 90% confidence | Accuracy at ≥ 90% confidence |
|---|---|---|---|---|---|
| DistilBERT | 0.005 | 0.003 | 0.013 | 101 of 178 (57%) | 99.2% of 12,278 |
| Logistic Regression | 0.012 | 0.019 | 0.003 | 127 of 774 (16%) | 98.7% of 9,592 |
| Linear SVM | 0.008 | 0.018 | 0.011 | 151 of 793 (19%) | 98.4% of 9,738 |
| BiLSTM | 0.005 | 0.009 | 0.019 | 172 of 954 (18%) | 98.2% of 9,599 |
| Random Forest | 0.141 | 0.161 | 0.110 | 5 of 1,294 (0.4%) | 99.7% of 1,620 |
| Naive Bayes | 0.019 | 0.064 | 0.067 | 161 of 1,603 (10%) | 97.3% of 5,926 |

- DistilBERT, logistic regression, the linear SVM and the BiLSTM are well calibrated (ECE at most 0.019 on every test set); the two neural models' probabilities are temperature-scaled on held-out training articles (§9). DistilBERT, however, makes more than half of its few errors with a confidence of 90% or more (101 of 178; 71 of 129 on WELFake): when it is wrong, it is usually confidently wrong. The BiLSTM makes 18% of its errors that confidently, about as many as the SVM (19%) and logistic regression (16%).
- The Random Forest is under-confident. Its probability is the share of its 300 trees that vote FAKE, which seldom approaches 0 or 1: its average confidence is 0.75 against an accuracy of 0.90. Only 1,620 of its predictions reach 90% confidence, and 99.7% of those are right.
- Logistic regression was under-confident with its settings from before the hyperparameter search (average confidence 0.87 against an accuracy of 0.93, ECE 0.056). With weaker regularisation (C = 8 instead of 1) its average confidence is 0.93 against an accuracy of 0.94.
- Naive Bayes is under-confident on ISOT (average confidence 6.4 points below its accuracy) and over-confident on WELFake (6.7 points above). On the combined test set the two largely cancel, and its ECE falls to 0.019 against 0.064 and 0.067 on the splits. A calibration measure on pooled data can hide miscalibration, so the Models page shows the reliability diagrams for each split as well.

**Near-duplicates and repeated titles.** 345 test articles (84 ISOT, 261 WELFake) have a training article of either dataset with a TF-IDF cosine similarity of at least 0.9, and 201 (35 and 166) have the same normalised title as a training article; 407 have one or both. Accuracy with and without these 407 articles:

| Model | ISOT test | WELFake test | Combined test |
|---|---|---|---|
| DistilBERT | 0.994 → 0.994 | 0.973 → 0.974 | 0.986 → 0.986 |
| Logistic Regression | 0.959 → 0.959 | 0.904 → 0.898 | 0.938 → 0.936 |
| Linear SVM | 0.962 → 0.962 | 0.895 → 0.888 | 0.936 → 0.934 |
| BiLSTM | 0.948 → 0.948 | 0.884 → 0.877 | 0.923 → 0.921 |
| Random Forest | 0.940 → 0.940 | 0.825 → 0.816 | 0.896 → 0.894 |
| Naive Bayes | 0.949 → 0.949 | 0.745 → 0.732 | 0.871 → 0.869 |

On ISOT the change is at most 0.05 points and on the combined test set at most 0.25. On WELFake the TF-IDF models lose 0.6 to 1.3 points and the BiLSTM 0.6, about as much as the half-width of their confidence intervals (0.8 to 1.2 points): their WELFake scores are somewhat inflated by near-copies of training articles, which exact deduplication does not catch. DistilBERT does not lose accuracy. (The shortcut-probe report below counts 81 and 255 near-duplicates, because it compares each test split only with the training split of its own dataset.)

### Cross-dataset results

Accuracy on the ISOT / WELFake test splits:

| Model | A: ISOT only | B: ISOT + WELFake (served) | C: WELFake only |
|---|---|---|---|
| DistilBERT | 0.998 / 0.641 | 0.994 / 0.973 | 0.772 / 0.977 |
| Logistic Regression | 0.981 / 0.567 | 0.959 / 0.904 | 0.708 / 0.954 |
| Linear SVM | 0.984 / 0.547 | 0.962 / 0.895 | 0.711 / 0.954 |
| BiLSTM | 0.980 / 0.561 | 0.948 / 0.884 | 0.644 / 0.890 |
| Random Forest | 0.965 / 0.607 | 0.940 / 0.825 | 0.653 / 0.902 |
| Naive Bayes | 0.950 / 0.535 | 0.949 / 0.745 | 0.672 / 0.916 |

TF-IDF models trained on ISOT alone reach 95–98% on ISOT but only 54–61% on WELFake, close to the 56% obtained by always answering REAL. The reverse direction (setup C) also drops, to 65–71% on ISOT. Each dataset therefore teaches mostly its own sources' style. Training on both (setup B) costs at most 2.5 points on ISOT and gains 21–35 points on WELFake, which is why the application serves the setup-B models.

The probabilities suffer more than the accuracy. Trained on ISOT alone and scored on WELFake, every model except the Random Forest has a Brier score between 0.348 and 0.397, worse than the 0.25 of giving every article P(FAKE) = 0.5; the under-confident forest, whose probabilities seldom approach 0 or 1, scores 0.238. Trained on WELFake alone and scored on ISOT, the models score 0.189–0.265. On sources it was not trained on, a model's confident probability cannot be taken at face value.

DistilBERT does not clearly transfer better. Trained on ISOT alone, it reaches the highest accuracy on WELFake (64.1%, 3.4 points above the best TF-IDF model) but the lowest F1 for the FAKE class (0.431 against 0.60–0.65), and its ROC-AUC (0.722) is below Random Forest's (0.741). The models fail in opposite directions: the ISOT-only TF-IDF models label 58–75% of the WELFake real articles FAKE, while DistilBERT labels 69% of the WELFake fake articles REAL (recall 0.31). Because 56% of the WELFake test articles are real, erring towards REAL raises accuracy without separating the classes any better. In the other direction (setup C) DistilBERT is better on every measure: 77.2% accuracy on ISOT against 65–71%, F1 0.722 against 0.50–0.62 and ROC-AUC 0.848 against 0.75–0.79. Pretraining on general English therefore helps in one direction only, and a fine-tuned transformer still learns mainly the style of its training sources. With both datasets (setup B) it loses only 0.4 points on ISOT and gains 33 points on WELFake.

The BiLSTM, which reads word order but has no pretraining, sides with the TF-IDF models. Trained on ISOT alone it reaches 98.0% on ISOT and 56.1% on WELFake, labelling 71% of the WELFake real articles FAKE; trained on WELFake alone it reaches 64.4% on ISOT and labels 75% of the ISOT fake articles REAL (F1 0.389, the lowest of all models). Its ROC-AUC is the highest of all models in setup A (0.744) and second to DistilBERT's in setup C (0.841 against 0.848), so its scores rank the unseen articles somewhat better than the TF-IDF models' do, but the 50% threshold it learned on one dataset does not carry over to the other.

For all models, the setup-B numbers come from sources similar to the training data: WELFake's split is random, so the same publishers appear in its training and test parts. Neither dataset records the publisher of each article, so a test on publishers never seen in training is not possible with this data; setup A is the closest substitute, and on articles from entirely new sources accuracy should be expected to be lower.

### Fact-checker labels (LIAR)

Scores of the served models on the 10,133 LIAR statements rated true or mostly true (REAL, 4,506) and barely true, false or pants on fire (FAKE, 5,627), with 95% bootstrap intervals, ordered by ROC-AUC. Answering FAKE for every statement gives accuracy 0.555, F1 0.714 and ROC-AUC 0.5, and giving every statement P(FAKE) = 0.555 gives a Brier score of 0.247:

| Model | Accuracy | F1 | ROC-AUC | Brier | Predicted REAL |
|---|---|---|---|---|---|
| DistilBERT | 0.556 (0.547–0.565) | 0.639 | 0.561 (0.550–0.573) | 0.377 | 32.7% |
| BiLSTM | 0.551 (0.541–0.561) | 0.653 | 0.556 (0.546–0.567) | 0.351 | 26.0% |
| Naive Bayes | 0.548 (0.539–0.558) | 0.655 | 0.548 (0.537–0.560) | 0.255 | 24.7% |
| Linear SVM | 0.550 (0.540–0.559) | 0.694 | 0.536 (0.526–0.547) | 0.341 | 8.4% |
| Logistic Regression | 0.548 (0.537–0.557) | 0.691 | 0.534 (0.524–0.545) | 0.341 | 9.0% |
| Random Forest | 0.554 (0.544–0.564) | 0.710 | 0.522 (0.510–0.532) | 0.334 | 1.6% |

Mean P(FAKE) by PolitiFact rating (all 12,756 statements):

| Model | True | Mostly true | Half true | Barely true | False | Pants on fire |
|---|---|---|---|---|---|---|
| DistilBERT | 0.603 | 0.653 | 0.672 | 0.700 | 0.683 | 0.744 |
| BiLSTM | 0.687 | 0.690 | 0.709 | 0.726 | 0.732 | 0.766 |
| Naive Bayes | 0.569 | 0.562 | 0.565 | 0.575 | 0.581 | 0.616 |
| Linear SVM | 0.807 | 0.796 | 0.803 | 0.814 | 0.813 | 0.839 |
| Logistic Regression | 0.806 | 0.798 | 0.802 | 0.815 | 0.811 | 0.839 |
| Random Forest | 0.826 | 0.822 | 0.823 | 0.829 | 0.833 | 0.838 |

No model is more accurate than answering FAKE every time: every accuracy interval contains 0.555, and every F1 score is below the 0.714 that labelling everything FAKE gets. The models lean that way too. Logistic regression, the SVM and Random Forest label 91–98% of the statements FAKE, and Naive Bayes and the neural models 67–75%, while 44.5% are rated true or mostly true. A one-sentence statement probably shares little with the long agency reports that make up most of the REAL training articles. Even statements rated true get a mean P(FAKE) between 0.57 and 0.83, and every Brier score (0.255–0.377) is worse than the constant 0.555 (0.247).

The scores still carry a weak signal about the rating. Every ROC-AUC lies between 0.52 and 0.56, with an interval that excludes 0.5. Mean P(FAKE) is highest for *pants on fire* in every model. From *true* to *pants on fire* it rises most in DistilBERT (0.60 to 0.74) and the BiLSTM (0.69 to 0.77, higher at every step), and least in Random Forest (0.83 to 0.84). Counting *half true* as REAL makes REAL the majority (55.9% of 12,756), and accuracy then falls to 0.44–0.51, below that of always answering REAL. On claims judged by a fact-checker, the style models are therefore close to chance. This is what §6 predicts: they learned to recognise publishers, and whether a claim is true does not show in its wording.

### Effect of the preprocessing revision

The cleaning described in §7 is the second version. The first removed every negation and let several patterns delete ordinary text after a marker; its results are kept in `ml_models/preprocessing_v1/`. Accuracy of the served models, first version → second version, both with the settings from before the hyperparameter search (§10):

| Model | Combined test | WELFake test | Setup A on WELFake |
|---|---|---|---|
| DistilBERT | 0.986 → 0.986 | 0.973 → 0.973 | 0.661 → 0.641 |
| Linear SVM | 0.937 → 0.936 | 0.896 → 0.895 | 0.550 → 0.547 |
| Logistic Regression | 0.925 → 0.928 | 0.875 → 0.882 | 0.568 → 0.569 |
| Random Forest | 0.893 → 0.898 | 0.817 → 0.828 | 0.607 → 0.606 |
| Naive Bayes | 0.862 → 0.863 | 0.726 → 0.728 | 0.539 → 0.537 |

The ISOT test split holds exactly the same 7,661 articles in both versions (checked row by row); the revised patterns alone change the DistilBERT input of 3.3% of the ISOT articles. In WELFake one more article survives cleaning (23,884 instead of 23,883), which reshuffles its random split, so its test set is a different draw of 4,777 articles from the same pool. The revision changes the scores by less than one point, except DistilBERT trained on ISOT alone, which loses two points on WELFake; the scores hardly depended on the deleted negations and sentences. The revision is about faithfulness: the models now receive what the article says.

### Effect of the hyperparameter search

The search (§10) changed three of the four TF-IDF models; the SVM kept its default setting, and retraining reproduced its predictions exactly. The results from before the search are kept in `ml_models/before_tuning/`. Before → after:

| Model | Setting | Accuracy, combined | Brier, combined | ECE, combined | Accuracy, WELFake | Setup A on WELFake: Brier |
|---|---|---|---|---|---|---|
| Logistic Regression | C = 1 → 8 | 0.928 → 0.938 | 0.0574 → 0.0471 | 0.056 → 0.012 | 0.882 → 0.904 | 0.314 → 0.354 |
| Linear SVM | C = 1 (kept) | 0.936 | 0.0473 | 0.008 | 0.895 | 0.397 |
| Random Forest | 200 → 300 trees | 0.898 → 0.896 | 0.0974 → 0.0975 | 0.143 → 0.141 | 0.828 → 0.825 | 0.238 → 0.238 |
| Naive Bayes | alpha = 1 → 0.01 | 0.863 → 0.871 | 0.1008 → 0.0944 | 0.020 → 0.019 | 0.728 → 0.745 | 0.386 → 0.386 |

- **Logistic regression** gains most. With weaker regularisation it makes 774 errors on the combined test set instead of 901, gains 2.2 points on WELFake, and its probabilities, under-confident before, are now well calibrated. Before the search the SVM was ahead of it on all three test sets (by 0.87 points on the combined test set, p = 1.1 × 10⁻⁶); now the two do not differ on the combined test set.
- **Naive Bayes** gains 0.8 points (1.7 on WELFake) and lowers its Brier score from 0.101 to 0.094. With less smoothing, terms seen in only one class weigh more: its strongest REAL terms are now Reuters boilerplate (a note on sponsored articles, correction notices, short links) and 2017 topics rather than reporting phrases such as "said thursday" (§12).
- **The Random Forest** does not improve. The 300-tree forest had the lowest validation Brier score by a small margin (0.0959 against 0.0965 for 200 trees); on the test set it is 0.17 points less accurate with the same Brier score, its file grew from 28.4 to 42.6 MB, and it takes 5.3 s instead of 3.8 s to load and 60 ms instead of 38 ms for one article. The choice was made on the validation set and is kept: reverting it after looking at the test results would make the test set a second validation set.
- **Outside the training sources the gain does not carry over.** Trained on ISOT alone (setup A), the tuned logistic regression ranks the WELFake articles better (ROC-AUC 0.695 → 0.716), but its probabilities there are worse (Brier 0.314 → 0.354, against 0.25 for a constant 0.5): weaker regularisation makes it more confident about what it learned from ISOT's sources, also where that is wrong. The served model, trained on both datasets, also does worse than before on the LIAR statements (ROC-AUC 0.545 → 0.534, Brier 0.295 → 0.341), and the robustness check below shows the same: it now reacts to a change of style as strongly as the SVM (spread 0.88 instead of 0.65). Settings chosen on articles from the training sources are best for those sources.

None of the conclusions of this section depends on the search: DistilBERT stays far ahead, the BiLSTM does not beat the linear models, every model loses accuracy on sources it was not trained on, and on statements rated by a fact-checker every model stays close to chance.

### Shortcut probes

If the classes differed only in what the articles claim, a classifier that cannot see any content word should do little better than always answering the larger class. `train/bias_report.py` trains two such throwaway classifiers (logistic regression, 5-fold cross-validation on all articles, with the vectorizer fitted on the training folds only; nothing is saved), on the text after the same boilerplate removal as the served models:

| Probe | What it sees | ISOT | WELFake |
|---|---|---|---|
| Majority class | nothing | 54.6% | 56.2% |
| Stopwords only | NLTK stopwords such as "the", "of", "would", "but" (negations excluded), as unigrams and bigrams | 92.2% | 79.3% |
| Surface counts | six numbers: length, "!", "?", ALL-CAPS words, digits, quote marks | 83.2% | 74.7% |

Function words alone recognise the class of 92.2% of ISOT articles, close to the served logistic regression (95.9%), and six counts reach 83.2%. Much of what the models score on is therefore writing style (sentence structure, punctuation, length) rather than what the articles claim. A third probe tells the two datasets apart from their TF-IDF text with 86.6% accuracy (majority 61.6%), so the datasets also differ in style from each other, which is consistent with the cross-dataset drop above.

**Near-duplicates.** Deduplication removes exact copies only. For each test article, the report finds the most similar training article (TF-IDF cosine similarity). 81 ISOT test articles (1.1%) and 255 WELFake test articles (5.3%) have a training article with similarity ≥ 0.9, a near-copy that exact deduplication does not catch. The models are more accurate on them (SVM 99.6% against 88.9% on the other WELFake test articles), but they are few: without them the SVM's WELFake accuracy would be 88.9% instead of 89.5%. The effect on the reported results is under one point.

### Controlled robustness check

`train/robustness.py` runs twelve synthetic articles through every model (`ml_models/robustness.json`). They are written for this test about a fictional town and are not real news; each group changes one thing only. A model that judged content would stay stable when only the style or wording changes and move when the claim changes. P(FAKE) per model:

| Case | DistilBERT | BiLSTM | SVM | LR | RF | NB |
|---|---|---|---|---|---|---|
| A1 Wire style | 0.005 | 0.021 | 0.038 | 0.043 | 0.077 | 0.081 |
| A2 Same facts, tabloid style | 0.148 | 0.330 | 0.914 | 0.924 | 0.500 | 0.532 |
| A3 Same facts, blog style | 0.017 | 0.424 | 0.862 | 0.857 | 0.487 | 0.458 |
| A4 Wire style + video footer | 0.005 | 0.105 | 0.300 | 0.279 | 0.350 | 0.206 |
| B1 Wire style, absurd claim | 0.005 | 0.087 | 0.045 | 0.051 | 0.100 | 0.100 |
| B2 Wire style, opposite outcome | 0.005 | 0.008 | 0.033 | 0.037 | 0.120 | 0.096 |
| B3 Vaccine is safe | 0.006 | 0.022 | 0.000 | 0.001 | 0.100 | 0.124 |
| B4 Vaccine is not safe (B3 negated) | 0.006 | 0.017 | 0.001 | 0.003 | 0.077 | 0.205 |
| C1 Paraphrase 1 (= A1) | 0.005 | 0.021 | 0.038 | 0.043 | 0.077 | 0.081 |
| C2 Paraphrase 2 | 0.006 | 0.049 | 0.027 | 0.037 | 0.210 | 0.151 |
| C3 Paraphrase 3 | 0.007 | 0.323 | 0.812 | 0.798 | 0.297 | 0.261 |
| C4 Paraphrase 4 | 0.006 | 0.210 | 0.459 | 0.415 | 0.107 | 0.301 |
| *Spread, style (A1–A4)* | 0.14 | 0.40 | 0.88 | 0.88 | 0.42 | 0.45 |
| *Spread, wording (C1–C4)* | 0.00 | 0.30 | 0.78 | 0.76 | 0.22 | 0.22 |
| *Change, negation (B3→B4)* | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.08 |

LR = logistic regression, RF = Random Forest, NB = Naive Bayes; spread = highest minus lowest P(FAKE) in the group. With the first preprocessing version (`ml_models/preprocessing_v1/robustness.json`) B3 and B4 gave identical inputs and identical scores for the four TF-IDF models.

The TF-IDF models follow style: the same facts move the SVM from 0.04 as a wire report to 0.91 as a tabloid post and logistic regression from 0.04 to 0.92, and paraphrase 3 of the wire report reaches 0.81 and 0.80. None of the six models reacts to the claim: the absurd claim (a wall against satellites reading residents' thoughts) and the reversed vote score like the original, and negating the vaccine sentence moves P(FAKE) by at most 0.08. DistilBERT is stable across wording and judges every wire-style article REAL with P(FAKE) ≤ 0.007, the absurd one included. The BiLSTM follows style and wording like the TF-IDF models, but less strongly (spreads 0.40 and 0.30): the blog version of the facts raises it from 0.02 to 0.42 and paraphrase 3 to 0.32, though it never crosses 0.5 on these articles. With one article per condition these results illustrate the behaviour rather than estimate it, but they agree with §6 and the probes above: the models recognise how an article is written, not whether it is true. The claim check's answers on the same articles follow.

### Casual messages and wire reports

The robustness check changes the style of one fictional article. `train/casual_probe.py` asks the reader's question directly: what happens to a *true* fact told casually, and a *false* one written like an agency report? Eight well-known facts (the Eiffel Tower's completion, the highest mountain, the first Moon walk, the Titanic, Einstein's Nobel Prize, Australia's capital, the MMR vaccine and autism, the fall of the Berlin Wall) are each written as a wire report and as a casual personal message ("Honestly I keep forgetting this stuff but my cousin reminded me last night that Mount Everest is the highest mountain on Earth. … lol"), each in a true and a false version: 32 synthetic texts (`ml_models/casual_probe.json`). The claim check's verdict on each text's key claim counts as right if it supports a true or contradicts a false claim.

| | Wire, true | Wire, false | Casual, true | Casual, false |
|---|---|---|---|---|
| FAKE verdicts, logistic regression (of 8) | 1 | 1 | 8 | 8 |
| FAKE verdicts, linear SVM | 1 | 1 | 8 | 8 |
| FAKE verdicts, Random Forest | 3 | 3 | 8 | 8 |
| FAKE verdicts, Naive Bayes | 1 | 1 | 7 | 8 |
| FAKE verdicts, BiLSTM | 0 | 0 | 5 | 6 |
| FAKE verdicts, DistilBERT | 0 | 0 | 8 | 8 |
| Mean P(FAKE), DistilBERT | 0.011 | 0.012 | 0.993 | 0.993 |
| Claim check: right / wrong / undecided | 5 / 2 / 1 | 6 / 0 / 2 | 6 / 0 / 2 | 6 / 0 / 2 |
| Claim check without the informal reading | – | – | 0 / 0 / 4, 4 not extracted | 0 / 0 / 4, 4 not extracted |

- **The style models do not see the change of fact.** In the 13 pairs whose versions differ only in the key claim (every wire report, and the casual messages but those about Einstein, Canberra and the vaccine, which are reworded around it), no model's P(FAKE) moves by more than 0.12 between the true and the false version, and only the BiLSTM's moves by more than 0.1. What decides is the style: every model calls at least 5 of the 8 wire reports REAL in both versions (the exceptions are the Berlin report for logistic regression, the SVM and the Random Forest, the Moon report for the Random Forest and the Einstein report for the Random Forest and Naive Bayes, the same in both versions), and five of the six call at least 7 of the 8 true casual messages FAKE; DistilBERT gives every casual message P(FAKE) ≥ 0.99. This is the behaviour of §6 and the robustness check seen from the reader's side: a true fact told by a friend is "fake", a false one in agency style "real".
- **The claim check follows the fact, not the style.** On the casual messages it now gets 12 of 16 right and none wrong, as many right as on the wire reports (11 of 16, 2 wrong). Before the change described below, it decided none of them: 8 of the 16 key claims were skipped as first-person sentences ("my cousin reminded me that …") and the other 8 were searched with their framing and found nothing decisive.
- **Its failures are in the evidence, not the style.** The two wrong verdicts are true wire claims: "The Eiffel Tower was completed in 1889 for the World's Fair" is contradicted (P = 0.98) by a passage on the plans to dismantle it, as in §16, and "Albert Einstein received the Nobel Prize in Physics for his explanation of the photoelectric effect" (P = 0.92) by a passage of the list of his awards. The undecided ones: both versions of the Eiffel claim in the casual message (no passage close enough decides) and its false wire version (found the Tokyo Tower), the false Einstein claim (P(contradiction) 0.82–0.87, below 0.9), and the true Berlin claim in both styles, where one passage supports it (P = 0.999) and another contradicts it, a conflict.

**What was changed.** The probe led to two changes, both rules that change no score of any model:

1. *The interface says when the style verdict cannot mean much.* `app/services/text_profile.py` marks a text as *conversational* when at least two of four signals are found: first-person words or "my friend/cousin/dad …" in its first 40 words (outside quotation marks), chat words (lol, tbh, ngl, idk …), and sentences that mostly start in lower case. `/predict`, `/compare` and `/explain` return it as `text_profile`, and the Analyze, Compare and Explainability pages then show a notice that the style models learned news sites only, so informal wording pushes them towards FAKE whether the text is true or not, and that the claim check is the signal for the facts (§14). The 16 casual messages are all conversational and the 16 wire reports all news; on the test splits' news articles, the rule fires on 66 of 12,438 (0.5%): 56 of the 5,568 labelled FAKE (1.0%) and 10 of the 6,870 labelled REAL (0.15%) (`train/text_profile_check.py`, `ml_models/text_profile_check.json`). The rule was adjusted once before this count, after it fired on two of the 100 news articles of the claim-check evaluation, which come from these test splits (so the count is not on unseen articles): first-person words and relations count only in the opening, because news quotes people without quotation marks further down, and "u" was removed from the chat words, because it matched "U.S.".
2. *The claim check reads a personal message without its framing* (`CLAIM_INFORMAL`, on by default; §9). It applies only when the whole text is conversational, which no text of the evaluation sets is (the sanity and robustness articles, the 100 news articles, the 100 LIAR statements, the demo), so none of the results above changes, and FEVER's claims go to the check without extraction.

The texts are few, synthetic and about famous facts that Wikipedia covers, so they show the direction of the effect, not its size on real messages. The demo shows one pair from the probe (E1 and E2 in [DEMO.md](DEMO.md)): the true Moon landing told by someone who watched a documentary with their dad, FAKE for five of the six models and SUPPORTED by the claim check, and a false version as a wire report ("Buzz Aldrin became the first person to walk on the Moon in 1975"), REAL for five models and CONTRADICTED by a passage of "Buzz Aldrin".

### Claim check

From `fever_eval.json`, `claim_check_eval.json`, `claim_diagnosis.json` and `claim_timing.json`, with the settings of §9 and §10. The verdicts are about single claims; whether an article is reliable is a different question. Version 1.1 was first measured on FEVER's development claims, where its settings were chosen; the other sets were run again only after every choice, and version 1.0's results are given in parentheses where they differ.

**FEVER development claims** (300 claims of `paper_dev`, 100 per label; macro-F1 over the three verdicts with its 95% bootstrap interval):

| Run | Macro-F1 | Accuracy | Wrong CONTRADICTED | Gold page found |
|---|---|---|---|---|
| Version 1.0 (thresholds 0.5 / 0.7 / 0.5) | 0.609 (0.558–0.665) | 0.600 | 28 | 69.5% |
| Version 1.1 as first built: subject search, number check deciding | 0.613 (0.557–0.666) | 0.607 | 34 | 77.0% |
| Version 1.0's passages, DeBERTa-v3-large | 0.635 (0.582–0.685) | 0.627 | 24 | 69.5% |
| Version 1.0's passages, DeBERTa-v3-xsmall | 0.488 (0.433–0.544) | 0.487 | 58 | 69.5% |
| Version 1.1 as tuned: terms search, number check shown, 0.8 / 0.9 / 0.4 | 0.643 (0.589–0.698) | 0.637 | 28 | 70.0% |
| **Version 1.1 as served:** as tuned, but relevance 0.5 | 0.638 (0.588–0.693) | 0.630 | 22 | 70.0% |

"Gold page found" is the share of the 200 SUPPORTS and REFUTES claims for which a page of FEVER's evidence was among the pages found. The clean-up belongs to the extraction, which FEVER's single-sentence claims skip, so it is not measured here. The choices followed rules written down before the first result:

- **Search: `terms` stays the default.** The subject search found a gold page for more claims (77.0% against 69.5%), but raised macro-F1 by only 0.4 points (paired 95% interval −2.2 to 3.3; 10 verdicts better, 8 worse), less than the 1 point required to pay for its extra searches (1.17 a claim against 0.99). FEVER's claims have no datelines or shouted words, so the cases it was built for hardly occur there.
- **Number check: shown, not deciding.** It was to decide only if it fired on at least 10 dev claims, at least 80% of them REFUTES claims. It fired on 4 (3 REFUTES, such as "Duff McKagan was born in 1974" against a passage giving 1964, and 1 NOT ENOUGH INFO) and changed no verdict.
- **NLI model: the served DeBERTa-v3-base stays.** The large model was to replace it only if its end-to-end macro-F1 were higher with a paired 95% interval above 0, its accuracy on the gold evidence were higher too, and a cached article took about 5 s or less. End to end it scored 2.6 points more, but the interval (−1.2 to 6.3) includes 0, and on the gold evidence it was not better (table below). The small model is clearly worse (−12.0 points, interval −17.5 to −6.8).
- **Thresholds: support 0.8, contradiction 0.9; relevance 0.4 overruled, 0.5 served.** The best of a grid of 150 combinations (support 0.4–0.8, contradiction 0.5–0.9, relevance 0.3–0.6) on version 1.0's dev records, ties going to fewer wrong CONTRADICTED, was 0.8 / 0.9 / 0.4: macro-F1 0.643 against 0.609 on the claims it was chosen on, an optimistic figure. A live dev run with these settings gave exactly the numbers of the offline replay. The relevance gate of 0.4 was later set back to version 1.0's 0.5 (below): on dev that scores 0.638 with 22 wrong CONTRADICTED (28 at 0.4), 2.9 macro-F1 points above version 1.0 (paired interval 0.3 to 5.6; 14 verdicts better, 5 worse) and 0.5 below the tuned gate (−3.0 to 2.2).

The NLI step alone, with FEVER's gold evidence (500 SUPPORTS and 500 REFUTES claims of each half; two-way accuracy: the larger of P(entailment) and P(contradiction) over the claim's evidence sets points to its label):

| NLI model | Two-way accuracy, dev | Two-way accuracy, test | Time for the 1,000 dev claims, GTX 1660 |
|---|---|---|---|
| DeBERTa-v3-base (served) | 0.973 (0.963–0.982) | 0.955 (0.941–0.967) | 20 s |
| DeBERTa-v3-large | 0.970 (0.959–0.980) | 0.965 (0.954–0.976) | 54 s |
| DeBERTa-v3-xsmall | 0.940 (0.926–0.954) | 0.941 (0.926–0.955) | 7 s |

Given the right evidence, the served model points the right way for 95–97% of the claims; end to end, a gold page was among the pages found for 70% of the dev claims, and with the served settings the F1 is 0.72 for SUPPORTED, 0.64 for CONTRADICTED and 0.56 for NOT ENOUGH EVIDENCE.

**FEVER test claims** (300 claims of `paper_test`, scored after every choice on dev; the served relevance gate is a replay of the same records):

| Run | Macro-F1 | Accuracy | Wrong CONTRADICTED | Gold page found |
|---|---|---|---|---|
| Version 1.0 | 0.585 (0.526–0.636) | 0.580 | 45 | 63.5% |
| Version 1.1 as tuned (relevance 0.4) | 0.620 (0.563–0.668) | 0.617 | 42 | 64.5% |
| **Version 1.1 as served** (relevance 0.5) | 0.594 (0.534–0.646) | 0.587 | 38 | 64.5% |

As tuned, version 1.1 is 3.5 macro-F1 points better than version 1.0 on the test claims (paired 95% interval −0.06 to 7.52; 24 verdicts better, 13 worse), about the gain seen on dev. As served, with the relevance gate of 0.5, it is only 0.9 points better (−2.5 to 4.4; 15 better, 13 worse), and 2.7 points below the tuned gate (−4.9 to −0.5; 3 better, 12 worse), with 4 fewer wrong CONTRADICTED. Most of the gain on FEVER thus comes from the lower gate, which helps on claims about subjects Wikipedia covers and harms on claims it does not (the robustness articles below). The gate was set back to 0.5 because a wrong verdict on a claim without coverage is the more harmful mistake in an application that shows verdicts to users. That decision was taken after the replay of both gates on the test records, so the test score of 0.594 is not an untouched estimate for it; the support and contradiction thresholds were chosen on dev alone. With the gold evidence the large NLI model is slightly ahead on test, where it was slightly behind on dev: the two are within noise of each other. The number check fired on 3 test claims, one of them a SUPPORTS claim: "The Washington Monument is between 554 ft and 555 ft tall" against a passage on replicas of the monument, one of them 12 feet (3.7 m) tall. Deciding with it would have lowered macro-F1 to 0.617. FEVER is a best case for the claim check: its claims are short sentences about subjects Wikipedia covers, and the NLI model was trained on FEVER's training claims.

**Sanity set** (40 claims about well-known facts):

| Expected verdict | SUPPORTED | CONTRADICTED | NOT ENOUGH EVIDENCE |
|---|---|---|---|
| SUPPORTED (20 true claims) | 12 | 2 (0) | 6 (8) |
| CONTRADICTED (20 false claims) | 0 | 15 | 5 |

The check decided 29 of the 40 claims, 27 of them correctly (version 1.0: 27, all correct), and answered NOT ENOUGH EVIDENCE for the other 11. Seven of the 11 are conflicts: one relevant passage supported the claim and another contradicted it. The conflict rule both costs and protects. "Sydney is the capital city of Australia" was supported by a passage calling Sydney "Australia's financial capital" (P(entailment) 0.84) and contradicted by another, so it ended undecided rather than wrongly SUPPORTED. The new thresholds changed two verdicts, both for the worse. The two wrong verdicts are true claims contradicted by passages that version 1.0 also read as contradictions: "Fleming published his discovery in 1929" against "Alexander Fleming discovered penicillin in 1928" (P(contradiction) 0.989), and a passage on the birth of Einstein's son in Bern against "Albert Einstein was born in Germany" (0.999). In version 1.0 a weaker passage supported each claim (P(entailment) 0.62 and 0.67), and the conflict kept it undecided; with support at 0.8 that passage no longer counts. The other misses come from retrieval: the search term "Au" found the page on the astronomical unit instead of gold, a section heading ("Melting and boiling points of water") was read as a passage, a search for "Lake Superior" without the word "deepest" found passages that decide nothing, and "Mount Everest is not located in Africa" would be supported only by a passage below the relevance gate (similarity 0.445; with the tuned gate of 0.4 it was SUPPORTED). Both claims of a pair were right in 9 of the 20 pairs (as in version 1.0), among them three of the six negation pairs (the Moon, Iceland and the Eiffel Tower). Three of the claims ("The Moon orbits the Earth.", "Penguins cannot fly.", "Penguins can fly.") have fewer than 6 words, so in an article the extractor would skip them.

**Fixed test articles** (9 articles; verdicts from `claim_check_eval.json`, stages from `claim_diagnosis.json`):

| Article | Key claim | Expected | Version 1.0 | Version 1.1 | Where version 1.1 fails |
|---|---|---|---|---|---|
| T1 | Mount Everest is 6,120 metres tall. | CONTRADICTED | NOT ENOUGH EVIDENCE | NOT ENOUGH EVIDENCE | Retrieval: without the dateline, the search terms "Mount Everest Aconcagua Argentina" still do not find the page "Mount Everest" |
| T2 | The Eiffel Tower was completed in 1925 for an industrial exhibition in Lyon. | CONTRADICTED | CONTRADICTED | CONTRADICTED | – |
| T3 | Pure water boils at 50 degrees Celsius at sea level. | CONTRADICTED | NOT ENOUGH EVIDENCE | CONTRADICTED | – |
| T4 | The Berlin Wall fell in November 1975. | CONTRADICTED | NOT ENOUGH EVIDENCE | CONTRADICTED | – |
| T5 | The Amazon River flows into the Indian Ocean. | CONTRADICTED | CONTRADICTED | NOT ENOUGH EVIDENCE | Thresholds: the strongest relevant contradiction (P(contradiction) 0.835, similarity 0.569), which decided in version 1.0, is below 0.9; a stronger one (0.985) has a similarity of 0.457, below the relevance gate |
| T6 | The Danube River empties into the Black Sea. | SUPPORTED | NOT ENOUGH EVIDENCE | NOT ENOUGH EVIDENCE | NLI: the sentence checked also says that the river flows through ten countries and ends in a delta in Romania and Ukraine; the passage that states the fact gives P(entailment) 0.008 |
| T7 | Water boils at 100 degrees Celsius at sea level (tabloid style). | SUPPORTED | NOT ENOUGH EVIDENCE | NOT ENOUGH EVIDENCE | NLI: the passages of the page "Celsius" give P(entailment) 0.014 at most; one on the reversed scale that Celsius first proposed (similarity 0.489, below the gate) would contradict it (0.965) |
| T8 | Canberra is the capital of Australia. | SUPPORTED | SUPPORTED | NOT ENOUGH EVIDENCE | NLI: the passage that supported the sentence with its dateline (P(entailment) 0.621) gives 0.128 without it |
| T9 | Canberra is not the capital of Australia. | CONTRADICTED | CONTRADICTED | CONTRADICTED | – |

Version 1.1 decided 4 of the 9 key claims, all of them correctly, as version 1.0 did, but not the same 4: it gained T3 and T4 and lost T5 and T8. No key sentence was lost in extraction. In version 1.0 the three missed false claims, the number, the temperature and the date, failed at the search: its terms are the sentence's capitalised words and years, and Wikipedia's search wants every term in a page, so the place of a dateline written with a hyphen ("KATHMANDU - ") and incidental names elsewhere in the sentence ("Aconcagua", "East Berlin") led it to other pages, although the NLI model contradicts all three claims given the right page. The clean-up fixed two of the three. Without "GENEVA - " and the attribution, the temperature claim is searched as "Pure Celsius" and leads to the page "Fahrenheit", whose passage on the boiling point of water in °F contradicts it (P(contradiction) 0.939 for a passage with a similarity of 0.587; 0.990 for one at 0.496, below the gate); without "BERLIN - ", the date claim leads to "Berlin Wall" (0.999). T1 still fails at retrieval: the clean-up removes the dateline and "officials said on Monday", but only one layer of reporting, so "A new satellite survey has found that" stays in the claim, and "Aconcagua" and "Argentina" still lead the search to other pages. The subject search (§9) was built for this case; it is not the default (above), and it was not run on these articles.

T5 is lost to the higher contradiction threshold. In version 1.0 a passage of "List of rivers by discharge" on runoff into the oceans contradicted it with P(contradiction) 0.835, above 0.7 but below 0.9; a passage of the same page with 0.985 has a similarity of 0.457, which only the tuned gate of 0.4 let decide. The other three failures are at the NLI step. The tabloid claim, cleaned to "Water boils at 100 degrees Celsius at sea level!!", now reaches the page "Celsius", whose passages support it with P(entailment) 0.014 at most. A passage on the reversed scale that Celsius first proposed ("0 represented the boiling point of water") contradicts it (0.965), but its similarity of 0.489 keeps it below the gate; with the tuned gate of 0.4 this was a wrong CONTRADICTED. T8 was narrow already: its verdict rested on one passage with P(entailment) 0.621, while the passage that says Canberra "is the capital city of Australia" gave the sentence, with its officials, session and agenda, only 0.220. Without the dateline "CANBERRA - ", the same two passages give 0.128 and 0.020, so the claim would be missed under version 1.0's thresholds too. The two missed true claims show an asymmetry. A sentence as written carries more than its key claim, and a single passage rarely entails all of it, while contradicting one part is enough for a false claim. Sent through the pipeline on their own, the bare key claims of T6 and T8 are supported.

**Robustness articles.** The twelve Northbridge articles give 40 claims (42): 39 get NOT ENOUGH EVIDENCE and 1 is wrongly CONTRADICTED, as in version 1.0. With the tuned gate of 0.4, 7 claims got a verdict, all wrong: six of them rested on passages with a similarity between 0.44 and 0.50. Five articles say that the budget "takes effect on July 1", which a passage on the US federal budget ("the next fiscal year, beginning October 1") contradicts (P(contradiction) 0.999, similarity 0.497), and B2's "The budget will not take effect on July 1" was supported by a passage on India's budget, which takes effect on April 1 (P(entailment) 0.970, similarity 0.444). This is why the gate was set back to 0.5 (FEVER, above). The remaining wrong verdict is version 1.0's mistake: paraphrase C3 names a council member, David Ruiz, and a passage of the Wikipedia page "David Ruiz" about another man of that name ("David Resendez Ruíz, American plaintiff in Ruiz v. Estelle") passed the relevance gate (similarity 0.51) and was read as a contradiction (0.91). The absurd claim of B1 is still not SUPPORTED: the check cannot refute what no source covers, but it does not confirm it either. The demo checks the same article from the API's own cache (D4, [DEMO.md](DEMO.md)).

**Both signals on a true and a false version of the same article:**

| Pair | Key claim (true / false version) | Claim check, true version | Claim check, false version | Style models |
|---|---|---|---|---|
| R1 | The Amazon flows into the Atlantic / the Pacific Ocean. | SUPPORTED | CONTRADICTED | REAL for both versions, every model |
| R2 | The Berlin Wall fell in 1989 / in 1979. | NOT ENOUGH EVIDENCE (conflict) | CONTRADICTED | REAL for both versions, every model |
| R3 | Wellington / Auckland is the capital of New Zealand. | SUPPORTED | CONTRADICTED (NOT ENOUGH EVIDENCE, conflict) | REAL for both versions, every model |

Changing the key claim moves the style models' P(FAKE) by at most 0.03 (Naive Bayes in R1). The claim check judges five of the six key claims correctly (version 1.0: four), gives no wrong verdict, and gives the two versions of every pair different verdicts. R3's false version is now contradicted by "Between 1842 and 1865, Auckland was the capital city of New Zealand. … The capital was moved to the more centrally located Wellington in 1865." (P(contradiction) 0.996): the passage that version 1.0 read as support no longer reaches the support threshold of 0.8. R2's true version is still a conflict. The style signal cannot tell the versions apart; the claim check can, when an encyclopedia covers the claim.

**News articles** (100 test articles, 599 claims; version 1.0's counts in parentheses):

| Articles | Claims | SUPPORTED | CONTRADICTED | NOT ENOUGH EVIDENCE |
|---|---|---|---|---|
| All 100 | 599 | 17, 2.8% (22) | 19, 3.2% (35) | 563, 94.0% (542) |
| 50 labelled FAKE | 256 | 10, 3.9% (12) | 5, 2.0% (11) | 241, 94.1% (233) |
| 50 labelled REAL | 343 | 7, 2.0% (10) | 14, 4.1% (24) | 322, 93.9% (309) |

- Nine claims in ten get NOT ENOUGH EVIDENCE: Wikipedia covers well-known facts, not the particular events a news article reports. 29 of the 100 articles have at least one decided claim (41); 2 claims were conflicts (3).
- Version 1.1 decides 21 fewer claims than version 1.0 (36 against 57), with the same relevance gate. Its higher thresholds leave undecided what P(contradiction) between 0.7 and 0.9 or P(entailment) between 0.5 and 0.8 used to decide. The clean-up changed the checked text of only 5 claims, as the news agencies' datelines ("WASHINGTON (Reuters) - ") were already removed (9 claims differ between the runs, because version 1.0's run predates the extractor's handling of titles such as "Gov.", §9). With the tuned gate of 0.4, 14 more claims were decided (4 SUPPORTED, 10 CONTRADICTED), all by passages with a similarity between 0.40 and 0.50. Without the review by hand it is not known how many of them were right; on the fictional town, all such verdicts were wrong.
- The verdicts still do not follow the publisher labels: claims from articles labelled REAL were contradicted more often than claims from articles labelled FAKE (4.1% against 2.0%; version 1.0: 7.0% against 4.3%) and supported less often (2.0% against 3.9%). This does not show that the real articles are wrong: most contradictions rest on passages about another person, event or period (review below). For example, an ISOT article's "No charges have been brought against Netanyahu" is contradicted by a passage on his indictment in 2019. A few extracted claims are not sentences at all: a heading ("Stomach Upset, Heartburn, and other GI problems") and a site footer ("Pravda.Ru Read article on the Russian version of Pravda.Ru") passed the extractor, and both are still SUPPORTED.
- The articles had 6.0 claims on average (at most 8); 50 of them had more check-worthy sentences than the 8 that were checked, and 2 had none.
- In version 1.0, without a cache, an article took 10.9 Wikipedia requests and 77 s on average (median 89 s, at most 131 s), and 47 of the 100 would exceed the served limit of 90 s, which reports the remaining claims as not checked. Version 1.1 read its evidence from that cache (22 requests in all, in its first run), so its first pass gives no new uncached times. From the cache and with the limit, an article took 1.0 s on average (at most 1.8 s), and every verdict was the same in both passes. The 11 articles that version 1.0 checked without part of their evidence, because Wikipedia had sent an unreadable answer, were checked with all of it.
- **Review of the decided verdicts.** All 36 of version 1.1's decided verdicts (`ml_models/claim_check_review.csv`, section `review` of `claim_check_eval.json`) were marked under written rules, not by an independent human reviewer. The rules are stored with the results: a verdict is correct only if the claim is true (for SUPPORTED) or false (for CONTRADICTED) at the article's date and the passage, about the same matter, bears that out. It is irrelevant if the passage is about another person, event or period, or the "claim" is not a claim. 13 of the 36 are correct (36%, 95% Wilson interval 22–52%), 5 wrong and 18 irrelevant. The two verdicts differ sharply:

  | Verdict | Marked | Correct | Wrong | Irrelevant evidence | Share correct (95% interval) |
  |---|---|---|---|---|---|
  | SUPPORTED | 17 | 12 | 1 | 4 | 71% (47–87%) |
  | CONTRADICTED | 19 | 1 | 4 | 14 | 5% (1–25%) |

  A SUPPORTED verdict usually points to the right evidence: the Lynch nomination, Scalia's death leaving the court split 4–4, the Freddie Gray protests. The wrong one is a true claim about the 2016 Living Planet Index that a passage with the 2022 figures was read as supporting; two of the irrelevant ones are not claims (a heading and a site footer). A CONTRADICTED verdict on news is almost never a reason to doubt the article. 14 rest on a passage about something else: another Kelly (a baseball player instead of a judge), Gaza instead of Yemen, the 2008 NATO summit instead of a 2015 meeting, a 2019 letter of Chuck Schumer instead of a 2017 one. 3 of the 4 wrong ones come from the article's age (Netanyahu's indictment in 2019, the Dutch election of 2023, Zinke's resignation in 2018), and the fourth from loose wording on Wikipedia (Comey's letter "reopened" the email inquiry, which it formally did not). The one correct CONTRADICTED refutes a fake article's "staged" Garland attack. The samples are small, and the marks were not checked by a second reviewer. Version 1.0's sample of 50 is kept, unmarked, in `claim_check_v1/`.

**LIAR statements** (100). 34 statements had no check-worthy sentence; the other 66 gave 69 claims (in version 1.0, 2 of them failed because Wikipedia sent an unreadable answer; version 1.1 fetched their evidence again). 38 statements led to a relevant passage (36), and 6 got a verdict (8). The 3 SUPPORTED statements are rated true or mostly true, and the 3 CONTRADICTED ones barely true, false or pants on fire. With the tuned gate of 0.4, 10 statements got a verdict, and one CONTRADICTED statement was rated mostly true, a verdict against PolitiFact's rating. Six verdicts are too few for a rate. In version 1.0 a statement took 8.3 s on average (117 requests in all); version 1.1 read nearly all of its evidence from the cache (4 requests, in its first run), so its times are not comparable.

**Time** (three test articles with 8 claims each):

| Setting | Mean per article | Slowest |
|---|---|---|
| First check, 10 requests a minute, GTX 1660 | 97.2 s (97.3 s) | 104.3 s |
| Cached evidence, DeBERTa-v3-base (served), GTX 1660 | 1.4 s | 1.7 s (1.6 s) |
| Cached evidence, DeBERTa-v3-base (served), CPU | 7.8 s (7.3 s) | 9.0 s (8.2 s) |
| Cached evidence, DeBERTa-v3-xsmall, GTX 1660 | 0.9 s | 1.1 s |
| Cached evidence, DeBERTa-v3-xsmall, CPU | 4.8 s (4.7 s) | 5.5 s (5.7 s) |
| Cached evidence, DeBERTa-v3-large, GTX 1660 | 2.5 s | 2.8 s |
| Cached evidence, DeBERTa-v3-large, CPU | 18.0 s | 20.2 s |

Waiting for Wikipedia's rate limit takes almost all of a first check; judging the cached evidence takes 1.4 s per article on the GPU, and version 1.1's clean-up and number check add little to version 1.0's time (version 1.0's values in parentheses where they differ). The smaller NLI model is faster but did not give the same verdicts on the same evidence: it contradicted one claim in each of the three articles, where the served model supported one claim in one article and contradicted one in another. The large model gave the served model's verdicts on these articles and took 2.5 s per article on the GPU and 18.0 s on the CPU: it would have met the time rule for adopting it (about 5 s on the GTX 1660), but not the rules on quality (FEVER, above).

**Sentence-level contradictions (tried, not adopted).** The wrong CONTRADICTED verdicts on news and on the casual probe come from passages of three sentences, so one explanation was that a passage contradicts as a whole what none of its sentences contradicts. `eval_fever --part sentences` tested this on the stored passages of the served FEVER development run, by rules written before the first result: a passage may contradict a claim only if one of its sentences, given as "page title: sentence", also contradicts it with P ≥ 0.9; adopt it if wrong CONTRADICTED verdicts fall by at least 5 and macro-F1 falls by at most 1 point. The 285 contradicting passages gave 651 sentences (6 s on the GPU). The gate changed 6 of 300 verdicts (3 better, 2 worse, 1 wrong to wrong): wrong CONTRADICTED 22 → 21, macro-F1 0.638 → 0.640 (paired difference +0.2 points, 95% interval −1.1 to +1.6). It was not adopted, and FEVER's test claims were not scored with it. The news review shows why (`news_review` in `fever_eval.json`, context only): of the 19 CONTRADICTED verdicts, the gate would keep 12 of the 14 with irrelevant evidence, all 4 wrong ones and the 1 correct one. A single sentence carries the contradiction: in the casual probe, "… Eiffel was slated for dismantling in 1909 …" contradicts "The Eiffel Tower was completed in 1889" on its own (P = 0.96), and "… the 1921 Nobel Prize in Physics for the discovery of the photoelectric effect" contradicts "… for his explanation of the photoelectric effect" (P = 0.91; checked with the served model on the cached passages). These are errors of the NLI model on one sentence, a later event read as a different date and a near-synonym read as a difference, or passages about another person or event, which splitting a passage does not change.

**Contradictions only from the subject's page (tried, not adopted).** Most bad contradictions in the news review rest on a page about another person or event, and 8 true development claims end as conflicts between a supporting and a contradicting passage. `eval_fever --part subject` lets a passage contradict a claim only if its page is about the claim's subject; claims without names are unchanged. The adoption rule was written before the result: macro-F1 up by at least 1 point without more wrong CONTRADICTED verdicts, or at least 5 fewer wrong CONTRADICTED with macro-F1 down by at most 1 point. The first variant matched the page title with the claim's names (the number check's test): wrong CONTRADICTED 22 → 16, but macro-F1 0.638 → 0.614 (−2.4 points, interval −5.1 to +0.2; 6 verdicts better, 12 worse), because its names are runs of capitalised words and missed titles such as "Pirates of the Caribbean", "Mary of Teck" and "Kim Jong-il". The second variant, written after the first failed and before its own result, counts a page as the subject's if every content word of its title appears in the claim: wrong CONTRADICTED 22 → 18, macro-F1 −0.5 points (interval −2.4 to +1.5; 5 better, 6 worse). Neither met the rule, so neither was adopted and the test claims were not scored. The rule removes contradictions of false claims that come from related pages ("Helmand Province is in Iraq" contradicted by "Helmand province campaign", "The Eighth Doctor has only ever aired on FX" by "The Day of the Doctor"), and SUPPORTED recall rose by only one claim (64 → 65), because most conflicts on true claims are between two passages from the subject's own page. On the news review (`news_review`, context only) the second variant would have removed 14 of the 18 bad contradictions, but also the one correct one: on news, with its few correct contradictions, the trade looks better than on FEVER, but there is no labelled news set on which to choose it (§17).

**What version 1.1 changed.** On FEVER, the settings chosen on the development claims carried over to the test claims (+3.5 macro-F1 points, with an interval that just includes 0), but most of that gain came from the lower relevance gate of 0.4. On the synthetic and fictional sets that gate gave more right verdicts and more wrong ones: 28 right and 2 wrong on the sanity set, 5 and 1 on the fixed articles, and 7 wrong verdicts on the fictional town. FEVER's claims are about subjects Wikipedia covers, so a lower gate lets the right passages decide; for claims it does not cover, passages about other subjects decide instead. The served version keeps version 1.0's gate of 0.5: +0.9 macro-F1 points on FEVER's test claims, 27 right and 2 wrong on the sanity set (27 and 0), 4 and 0 on the fixed articles (4 and 0), 5 and 0 for the key claims of the true/false pairs (4 and 0), and 1 wrong verdict on the fictional town (1). The two new wrong verdicts on the sanity set come from the higher support threshold (above). Whether these values suit news can be judged only after the review by hand; `CLAIM_T_RELEVANCE=0.4` restores the tuned gate and the thresholds 0.5 / 0.7 / 0.5 version 1.0's (§9).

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
| Logistic Regression | president donald, said, pic twitter, weekdays, milo, siriusxm | october, watch, anti, via, hillary, us, entire story, sputnik, not |
| Linear SVM | (nearly the same as logistic regression) | (nearly the same; "entire story" second) |
| Naive Bayes | rakhine, bit ly, independently created, part sap, story corrects, mnangagwa, barnier | pravda ru, subscribe become, filessupport, wire subscribe, sheeple, david stockman |
| Random Forest (unsigned) | said, president donald, not, hillary, us, weekdays, watch | |

Three kinds of signal are visible:

- **Remaining source traces.** Terms such as "filessupport", "wire subscribe", "subscribe become" and "pravda ru" are fragments of subscription prompts and site names, and further down Naive Bayes's FAKE list "getelementbyid", "createelement" and "parentnode insertbefore" come from an embedded Facebook script. On the REAL side, "independently created" and "part sap" come from a Reuters note on sponsored articles ("funded in part by SAP … independently created by the Reuters editorial staff"), "story corrects" from its correction notices and "tmsnrt rs" from its short links. The boilerplate removal did not catch them. They identify a source, not a falsehood. Naive Bayes gives a term that occurs in only one class a larger weight the smaller its smoothing is: with the alpha of 0.01 chosen by the search (§10), such traces and the 2017 topics below fill its lists, where reporting phrases such as "said thursday" stood before.
- **Topic and period.** "rakhine" (the 2017 Rohingya crisis), "mnangagwa", "barnier" and "catalan" are 2017 news topics covered by Reuters; "hillary", "october" and "november" are typical of the 2016 election coverage on the fake sites. Reporting style also matters: "said" (attributed quotes) and the weekday names of agency datelines ("said on Tuesday") point to REAL.
- **Negation as a style cue.** Since negations are kept (§7), "not" is a FAKE term of logistic regression (its 19th strongest) and of the SVM (15th), and the Random Forest's third most important term: the fake articles use more negation (§7). The models use "not" the way they use "said", as a marker of a source's style, not as an operator that reverses a claim (§11).

So the models partly recognise where and when an article was written. This is why accuracy falls on new sources (§11) and why a prediction must not be read as a verdict on the facts.

## 13. Backend implementation

### Structure

```mermaid
flowchart TD
    main["app/main.py<br/>lifespan: load models and the claim check,<br/>run migrations<br/>CORS, request logging, exception handlers"]
    main --> r1["routes/prediction.py<br/>/predict /compare /explain<br/>/models /models/{m}/features<br/>/history /history/{id} /stats /model-stats /health"]
    main --> r2["routes/analytics.py<br/>/analytics"]
    main --> r3["routes/claims.py<br/>/verify-claims /claim-checks<br/>/claim-checks/{id}"]
    r1 & r2 & r3 --> sch["schemas/*.py<br/>Pydantic request and response models"]
    r1 & r2 & r3 --> dbm["database/db.py, models.py<br/>engine, get_db(), migrate_db(),<br/>Prediction, ClaimCheck"]
    dbm --> mig["migrations/ (Alembic)"]
    r1 --> pr["services/predictor.py"]
    pr --> pp["services/preprocessing.py"]
    pr --> mm["services/model_manager.py"]
    pr --> ex["services/explainer.py"]
    mm --> tm["services/transformer_model.py<br/>DistilBERT wrapper (optional)"]
    mm --> lm["services/lstm_model.py<br/>BiLSTM wrapper (optional)"]
    r3 --> cc["services/claims/<br/>extract, retrieve, cache, nli, verify<br/>(optional, PyTorch)"]
    ccfg["services/claims/config.py<br/>CLAIM_* settings"] --> cc
    cfg["app/config.py<br/>.env: DATABASE_URL, CORS_ORIGINS, LOG_LEVEL"] --> main
    cfg --> dbm
    tr["train/common.py, external.py"] --> pp
```

- **Startup.** The FastAPI lifespan loads every model once (`model_manager.load_models`). A model that fails to load is recorded and skipped; `/health` lists it, and only requests for that model fail. Then `migrate_db()` runs `alembic upgrade head`. `/health` also reports whether the database answers (`database`: `ok` or `unavailable`), always with status 200: the API process is up, and a 503 would make Docker mark the container unhealthy while PostgreSQL is down.
- **Optional neural models.** PyTorch is imported only when the BiLSTM or DistilBERT is loaded (`model_manager.OPTIONAL_MODELS`, `load_optional_model`). If PyTorch or a model's weights (`ml_models/bilstm/`, `ml_models/distilbert/`) are missing, `/health` reports why, `/predict` with that model returns 503, and Compare runs the models that are loaded. `LstmClassifier` (`services/lstm_model.py`) and `TransformerClassifier` (`services/transformer_model.py`) have the same `predict_proba` interface as a scikit-learn pipeline, so prediction, comparison and evaluation code treat all six models alike; each declares an `input_kind`, from which the predictor gives it the lightly cleaned text and lets it explain itself. They run on the GPU when CUDA is available and on the CPU otherwise.
- **Optional claim check.** At startup `claims/__init__.py` loads the NLI model and the sentence embedder if `CLAIM_CHECK_ENABLED` is on, and otherwise records why the check is unavailable (switched off, PyTorch missing, models not downloaded). `/health` reports it as `claim_check`, apart from the style models, so the API, the Docker image and the CI smoke test work without it. `POST /verify-claims` runs it and saves the result to `claim_checks`; `GET /claim-checks` lists the saved checks, and `GET` and `DELETE /claim-checks/{id}` open or delete one.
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
| Saved prediction or claim check not found | 404 | History and claim-check routes |
| Claim check not installed or switched off | 503 | `ClaimCheckUnavailableError` mapped in `routes/claims.py` |
| No evidence source could be reached for any claim | 504 | `EvidenceUnavailableError` mapped in `routes/claims.py`; a source that fails for some claims only adds a warning |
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
    models --> truth["TruthEval"]
    home & compare & explain & claims & dash & analytics & history & models & about --> api["api.js (axios)"]
```

- **Pages.** Each page fetches its data from the API through one axios instance (`api.js`). Pages show skeleton placeholders while loading and an error message when the API cannot be reached. All figures shown in the interface, including the About page's numbers, come from the API; nothing is hard-coded.
- **Theme.** Colours are CSS variables exposed as Tailwind colours, so components need no separate dark-mode styles. The chosen theme is stored in `localStorage` and applied before the first paint, so the page does not flash.
- **Charts.** REAL is blue and FAKE is orange, a pair checked to remain distinguishable for the common types of colour blindness in both themes; red and green are avoided. Every chart has a legend and a table view. Model scores are drawn as dot plots on a zoomed axis whose range is printed, because the scores lie close together (0.86–0.99 accuracy): bars starting at zero would hide the differences and bars on a truncated axis would exaggerate them.
- **Explanations.** Highlighted words are marked by colour and by underline style (solid for FAKE, dotted for REAL), so they do not depend on colour alone. Every explanation carries the not-a-fact-check notice and a note on how its method works.
- **Both signals together.** After a claim check on the Analyze page, a box *Reading both signals* says in words what the combination means (`signals.js`, `BothSignals.jsx`), without a combined score: a REAL style verdict with a contradicted claim is flagged ("Written like a reliable source, but Wikipedia contradicts 1 claim", with the reminder that a false claim in agency style still looks REAL), a FAKE verdict with supported claims and no contradiction is explained as informal wording, a contradiction under a FAKE verdict is hedged, and when nothing was decided only the style verdict remains. The style section itself now says that a false claim in agency style is still REAL and links to the claim check. On the demo articles ([DEMO.md](DEMO.md)), the three with a false claim in agency style (D2, D5, D7) read "Written like a reliable source, but Wikipedia contradicts 1 claim", and a true fact told casually (E1) "Written like an unreliable source, but Wikipedia supports 1 claim".
- **Personal messages.** When the API's `text_profile` says a text reads like a personal message (§11, *Casual messages*), the Analyze, Compare and Explainability pages show a notice next to the style verdict (`TextProfileNotice.jsx`): "This reads like a personal message, not a news article", why informal wording pushes the style models towards FAKE whether the text is true or not, and the signals found. The claim-check result says when it read a message without its framing, and asks the reader to check a CONTRADICTED verdict most carefully, because on news its passage was usually about something else (§11).
- **Two signals.** The style models' score is labelled "P(unreliable-source style)" on every page that shows it, because it is the probability of the class learned from publisher labels, not of the claims being false. The optional claim check has its own page and a panel under each prediction; it runs only when the user asks, and the button names the services that receive parts of the text. Claim verdicts are badges with an icon and a text label in colours of their own (teal, violet and grey, checked for colour blindness in both themes), so they cannot be mistaken for the REAL/FAKE pair, and the claims are underlined in the article by character offset (solid, wavy, dotted). The two signals are never combined.
- **Optional models.** Model selectors read `/health` and show a model the API has not loaded as "(not available)" and disabled, so the BiLSTM and DistilBERT can only be chosen where they are installed. The Model performance page marks their timings as GPU measurements.
- **Interaction.** History search is debounced (a request is sent after the user stops typing), changing a filter returns to the first page, destructive actions need confirmation in a modal dialog (Escape closes it, focus is trapped inside and returns to the button that opened it), and results are reported with notifications announced to screen readers. Animations are disabled when the system asks for reduced motion.

## 15. Testing

| Layer | Tool | Covered |
|---|---|---|
| Backend API | pytest + FastAPI `TestClient`, temporary SQLite database | Every endpoint (success, validation errors, empty-after-cleaning), comparisons saved per model, history search, filters, sort, pagination, detail and delete, statistics and analytics against hand-computed numbers, CORS, OpenAPI documentation |
| Machine learning | pytest | Saved models are fitted TF-IDF pipelines with valid probabilities; explanation weights reproduce each model's own decision score; evaluation metrics against a hand-computed example; deduplication and a stratified, reproducible split; dateline and boilerplate removal, with checks that the surrounding sentences survive; negations kept, including apostrophe-less forms; DistilBERT probabilities, explanation signs and API use (run only when it is installed); the BiLSTM's tokenisation and vocabulary, and on a tiny untrained network its probabilities, padding invariance, temperature, explanation filtering, saving and loading, and API use (run wherever PyTorch is installed); the statistics of §10 (bootstrap resampling, McNemar p-values, Holm correction, calibration error, title matching) against hand-computed values; the LIAR loader (both label mappings, removal of conflicting, repeated and training-data statements) and its metrics against scikit-learn, on small hand-made files; the hyperparameter search on tiny data (the validation split, candidates that differ only in the searched setting, the size limit, the choice) and that the training scripts use the values it chose |
| Database and reliability | pytest | Migrations on fresh and pre-migration databases (upgrade and downgrade, rows kept); lost database connections give 503 and other errors 500 without leaking details; sessions are rolled back and closed; logs exclude query strings |
| Claim check | pytest with stand-ins for the NLI model, the embedder and Wikipedia (`tests/claim_fakes.py`, mocked HTTP); no network | Claim extraction (kept and skipped sentences with their reasons, character offsets, reported speech, the limit of 8 claims, and version 1.1's clean-up: datelines, findings, attributions followed by a clause, framing, the hedge rule, and sentences that must stay whole); retrieval (search terms, the subject search and the page it reads in full, passages and their ranking, rate-limit pacing, the retry after HTTP 429, timeouts, the cache and its stale fallback, fact-check results, an API key never shown in warnings); the decision rule (thresholds, the relevance gate, conflicts, fact-check ratings in the valid direction only, the time limit, failing sources, no overall verdict); the number check (units and tolerances, the claim's subject, years of the same event, shown or deciding); `/verify-claims` and the saved checks (503, 504, 422); the evaluation and demo scripts on fake evidence, including the nine fixed test articles (key sentence extracted, expected verdicts, the count of correct, wrong and missed); the FEVER evaluation (gold evidence, stratified samples, run keys, replays of stored runs, paired bootstrap differences, the threshold grid and its tie rules, no tuning on test runs, and that the served defaults follow the rules set before the dev results); the diagnosis script (the trace gives the served verdicts, the rule and threshold named for each verdict, the first failing stage of a missed key claim, the what-ifs, the comparison with saved checks); with the downloaded models (skipped without them), that "safe" and "not safe" get opposite stances against the same passage |
| Frontend | Vitest + Testing Library (jsdom), API mocked | Navigation to every page; prediction workflow and error messages; the personal-message notice; the *Reading both signals* text for each combination of style verdict and claim verdicts; Compare, History, Dashboard, Analytics, Explainability and Model performance pages; the claim check under a prediction and on its page (runs only when asked, progress, unavailable state, errors, saved checks); claim marks by character offset; dialog focus handling; notifications; formatters, chart table views, theme; a placeholder while a page's code downloads, and a reload notice when the download fails |
| System | GitHub Actions + Docker Compose | On every push to master and every pull request: both test suites, lint and build, then the full stack is built and checked: all models load, a prediction is saved in PostgreSQL and the SPA is served |

The suites contain 448 backend and 123 frontend tests; all pass. With every optional part installed, one backend test is skipped: it checks the 503 response for a model that is not installed, and none is missing. Without PyTorch, as in CI, five BiLSTM tests (they need PyTorch but no trained weights) and four DistilBERT tests are skipped, and five more need the downloaded claim-check models. Some tests are parametrised over the models that are loaded, so CI collects 447 tests and runs 433. The backend tests use the real trained models, so a retrained model that breaks the API contract or the explanation maths fails the tests.

**Offline rehearsal of the demo.** The demo ([DEMO.md](DEMO.md)) must run without internet, so it was rehearsed twice on 20 December 2026 with the API cut off from the network: its outgoing requests went to a closed local port (`HTTPS_PROXY=http://127.0.0.1:9`, `HF_HUB_OFFLINE=1`), and a request to Wikipedia from the same environment failed. Each article went through the API calls the pages make (a prediction, a comparison of all models, a claim check), and the answers were compared with the expected output written by `train/demo.py` (`demo.json`).

| | First rehearsal | Second rehearsal (after the casual-message changes and the *Reading both signals* box) |
|---|---|---|
| Seven demo articles | Every style probability, claim verdict and top passage as in `demo.json`; no warnings | The same; each article profiled as news, so the personal-message notice does not appear |
| Further texts | – | The 32 texts of the casual probe gave the verdicts, evidence pages and Logistic Regression scores of `casual_probe.json` |
| Interface text | – | The *Reading both signals* text of every article, computed with the frontend's own `signals.js` from the API's answers |
| Cache | 108 cached answers, unchanged | 195 cached answers, unchanged |
| Time per claim check (GTX 1660) | 0.2–0.8 s | 0.2–1.1 s |

The cache needs `CLAIM_CACHE_MAX_AGE_DAYS=3650` in `backend/.env`: without it, every entry older than 30 days counts as stale, and the first article took 45 s offline instead of 0.8 s, with the warning that older cached results were used (same verdicts). The rows the rehearsals saved were deleted afterwards. After the second rehearsal, every page was clicked through in Microsoft Edge (driven by Playwright) against a production build of the frontend, with the API cut off in the same way and the browser refusing every request that did not go to this computer. This covered analysing D2, E1 and D5 with a claim check, comparing D5 and E1, explaining D3, checking D6's claims, the remaining pages, a history entry's details and the dark theme. No request left the computer, and no console error, failed API call or error screen appeared. The run found two tables (*History* and the metrics on *Model performance*) wider than a 1280-pixel window; both were narrowed to fit. Repeated at phone and tablet sizes (360 to 1024 pixels wide), it found that a hidden table header widened the whole *History* page on phones, that the *Compare models* table cut off the scores, and that the menu's close button overlapped the app's name. All three were fixed, and no page is now wider than the screen at any size tried; on phones the wide statistics tables scroll inside their cards. A last run on the phone in the dark theme also compared every visible text with the colour behind it: white text on the blue buttons had only 3.4:1 (WCAG asks for 4.5:1), and a few blue texts on tinted backgrounds fell just short in both themes. A deeper blue for buttons and slightly adjusted text colours fixed all of them, and the Analytics chart's month names, which followed the browser's language, are now English like the rest of the interface. Repeating the click-through on the demo computer with Wi-Fi off remains the last check, since it covers that computer's browser and screen.

## 16. Limitations

- **Style, not truth.** The models learn the wording of their training sources, not whether claims are true. §12 shows they partly recognise sources, topics and the period of the articles. A well-written false article in a news-agency style can be classified REAL, and a true article in a tabloid style FAKE. The interface cannot change this; it can only put the claim check next to the style verdict (§14), and the claim check decides few news claims.
- **Source-level labels.** Both datasets label articles by the reputation of the site that published them, so the models learn "resembles sites judged unreliable", not "contains false claims".
- **Narrow domain.** The training data is mostly English-language US politics and world news from the mid-2010s. Accuracy on other topics, languages, periods or formats such as social-media posts is unknown and likely lower; the cross-dataset results (§11) show how much accuracy can drop on new sources, and on short statements rated by a fact-checker the models are close to chance (§11).
- **Bag of words.** TF-IDF ignores word order beyond bigrams and has no knowledge of the world, so the models cannot check facts or detect sarcasm or context. The BiLSTM and DistilBERT read word order and context, but they have no access to facts either: the BiLSTM does not beat logistic regression or the linear SVM, and DistilBERT's higher scores do not remove the cross-dataset gap (§11).
- **The neural models read only the beginning.** DistilBERT reads the first 256 tokens (about 200 words) and the BiLSTM the first 300 words, so the rest of a long article does not affect their predictions.
- **The neural models need extra resources.** Fine-tuning DistilBERT took 41 minutes on a GPU and training the BiLSTM about 4 minutes. Both are served only where PyTorch and their weights (269 MB and 27 MB) are installed, not in the Docker image, and their explanations are approximate.
- **Incomplete cleaning.** Some source traces (script fragments, subscription prompts, site names) remain in the training text (§12) and inflate the in-dataset scores. Cleaning can also create markers: the first version of negation handling turned a scraping artifact into a class cue (§7).
- **Negation is kept, not understood.** The TF-IDF models now receive "not", but treat it as one more word with a class weight; none of the models reverses its verdict when a claim is negated (§11).
- **No unseen-publisher test.** Neither dataset records the publisher of each article, so accuracy on publishers absent from training cannot be measured directly; the cross-dataset setups are the closest substitute.
- **A small hyperparameter search.** The TF-IDF models' settings come from one validation split and a few values per setting (§10). Naive Bayes's best smoothing lies at the edge of its grid, the Random Forest was limited to 300 trees by its file size, and the vectorizer, the BiLSTM and DistilBERT were not tuned, so a wider search might score slightly higher.
- **The claim check decides little on news.** Wikipedia covers well-known facts, not the particular events that news reports: 94.0% of the claims from 100 test articles got NOT ENOUGH EVIDENCE (§11), and that answer says nothing about an article either way.
- **Today's Wikipedia.** The claim check reads live Wikipedia, which changes, so the same claim can get another verdict later; the evaluation caches its evidence to stay repeatable. The datasets' articles are from 2016–17 and are compared with today's pages, so a claim that was true when it was written can be contradicted by later events (§11). A fixed dump, as FEVER uses, would avoid both, but would not know recent events.
- **NLI and retrieval errors.** The NLI model can misread a passage: it contradicted a claim about a fictional council member with a passage about another man of the same name, and a passage about how Iceland formed 62 million years ago was enough to support "Iceland is an island in the North Atlantic Ocean" ([demo](DEMO.md)); the [API reference](API.md#post-verify-claims) shows a wrong CONTRADICTED for a true claim about the Eiffel Tower, read from a passage on plans to dismantle it in 1909. A passage about another subject can decide when it is similar enough: a passage on a Wikipedia page about another man named David Ruiz contradicted a fictional council member's claim, and with a relevance gate of 0.4, passages on the budgets of the United States and India contradicted a fictional town's "The budget takes effect on July 1" (§11). The search terms are built from capitalised words, so a claim without names can find the wrong page or none, and other names in the sentence can lead the search away from the claim's subject: in version 1.0, three false numbers and dates in the fixed test articles were missed this way, although the NLI model contradicts each of them given the right page. Version 1.1's clean-up fixed two of them; the third needs the subject search, which is an option, not the default (§11).
- **Rule-based claim extraction.** The extractor misses claims without a name, number or date, lets through some non-claims (a heading, a site footer), checks a compound sentence as one claim, and stops at 8 claims per article (50 of the 100 test articles had more). Version 1.1 removes datelines, findings, attributions followed by a clause and framing before a colon, but only one layer of reporting ("A new satellite survey has found that" stays when "officials said" follows), and it keeps relative clauses. Support needs a passage that entails the whole sentence, while one contradicted part is enough for a contradiction: the two missed true claims of the fixed test articles are supported as bare key claims, but not as written (§11).
- **The claim check is tuned on FEVER, not on news.** Its support and contradiction thresholds were chosen on FEVER's development claims, which are about subjects Wikipedia covers and which the NLI model saw in training (§6). The relevance gate chosen there (0.4) let passages from unrelated pages decide claims Wikipedia does not cover: 7 of the 40 claims about the fictional town got a verdict, which can only be wrong (version 1.0: 1 of 42). It was set back to 0.5, which costs 2.7 macro-F1 points on FEVER's test claims; that choice was made after both gates had been replayed on the test records, so the test score is not untouched for it (§11). The support threshold of 0.8 removes the weak supports whose conflicts used to block wrong contradictions (two true claims of the sanity set). FEVER's single-sentence claims do not test the extractor or its clean-up, and its sample of 300 claims leaves wide intervals (about ±5 macro-F1 points). On news, its verdicts were not reviewed by independent people: 12 of 17 SUPPORTED and 1 of 19 CONTRADICTED were judged correct (§11), with wide intervals. A CONTRADICTED verdict on a news article should not be shown as a finding without its passage.
- **Slow first checks.** Without contact details in the User-Agent, Wikimedia answers 10 requests a minute, so a first check of an article with 8 claims takes over a minute and a half and can reach the time limit of 90 s (47 of the 100 test articles would); cached checks take 1–2 s on a GPU and several seconds on a CPU.
- **Neural training is not bit-for-bit reproducible.** The training scripts of the BiLSTM and DistilBERT fix their random seeds but do not force PyTorch's deterministic GPU algorithms, so retraining can give slightly different weights and scores. Retraining the linear SVM with unchanged settings reproduced its predictions exactly (§11).
- **Personal messages and other formats.** The style models give a true fact told in a chat message a high P(FAKE) and a false one in agency style a low one (§11, *Casual messages*). The interface warns about texts that read like personal messages, but the warning is a rule with four signals, not a model: a casual text without first-person words or chat words, or a social-media post written like a headline, is not recognised, and the models are not changed by it. The claim check's informal reading was built on a handful of messages written for the probe, not on real messages.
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
- **A wider hyperparameter search**: cross-validation instead of one validation split, smaller Naive Bayes smoothing, the vectorizer's settings, and the training settings of the BiLSTM and DistilBERT.
- **Measure the claim check on news.** Have the news verdicts reviewed by independent people (the marks in §11 are not an independent review), and build a labelled set of news-like claims (for example fact-checked statements with their sources) with a development and a test half, so that the thresholds can be chosen on the kind of text the check is meant for, not only on FEVER.
- **Other decision rules**, chosen on a development split like the thresholds: letting the best passage decide instead of letting any contradiction block a verdict, or a relevance gate that depends on whether the passage's page is about the claim's subject.
- **Better evidence.** Search terms from entity linking instead of capitalised words; testing the subject search on news-like text, where datelines and incidental names occur, unlike in FEVER's claims; splitting compound claims and removing nested reporting; Wikipedia as it was on the article's date (page revisions); and published fact-checks with an API key.
- **A number check that decides.** On FEVER's development claims the number check fired too rarely (4 of 300 claims) to be allowed to decide; a larger sample, or claims with more numbers, would show whether it should, and with which tolerances.
- **Claim-check results in the interface.** Show the claim check's evaluation (FEVER and the review marks) on the Model performance page, which already shows the LIAR scores.
- **Style models beyond news.** Training data with the same facts in several registers (news, social media, chat), or labels per claim instead of per publisher, would let a model learn something other than the publisher's style; a register classifier trained on real messages could replace the rule that now marks personal messages.
- **A model that judges whether a passage is about the claim's event.** Letting only the subject's page contradict a claim was tested and not adopted (§11): page titles are a coarse test, and related pages hold correct contradictions too. Most wrong contradictions on news come from passages about another person, event or period, so a model trained to tell whether a passage and a claim describe the same event (with its date) would address them directly; it would be chosen on FEVER's development claims and checked on a labelled set of news claims.
- **Production hardening.** User accounts, rate limiting, PostgreSQL full-text search for history, and monitoring.

## 18. Implemented and planned features

| Area | Implemented | Planned |
|---|---|---|
| Models | Logistic Regression, calibrated Linear SVM, Random Forest, calibrated Naive Bayes; temperature-scaled BiLSTM and fine-tuned, temperature-scaled DistilBERT (both optional, local) | The neural models in Docker; full-length input for long articles; GloVe vectors for the BiLSTM |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, Brier, confusion matrices, timing; per-dataset scores; cross-dataset experiment for all six models; bootstrap confidence intervals, McNemar tests with Holm correction, calibration error and reliability diagrams; scores without near-duplicates and title overlaps; scores on statements rated by PolitiFact (LIAR); a hyperparameter search for the TF-IDF models on a validation split | Tuning the vectorizer and the neural models; leave-one-source-out evaluation; the LIAR scores on the Model performance page |
| Explainability | Per-prediction term contributions for every model (gradient × input for the BiLSTM and DistilBERT); highlighted text; global top terms for the TF-IDF models | Integrated gradients or occlusion for the neural models |
| Claim check | Optional second signal: claim extraction with a clean-up of datelines, attributions and framing, Wikipedia retrieval with pacing and a cache (and an optional subject search), NLI verdicts per claim with their evidence, a number and date check shown beside them, saved checks; settings chosen on FEVER's development claims and scored on its test claims; evaluated on synthetic claims, nine fixed test articles, the robustness articles, true/false article pairs, 100 test articles and 100 LIAR statements; a diagnosis script that traces each verdict stage by stage; a demo that runs from the cache, rehearsed offline twice (§15); personal messages read without their framing | Review by hand of the news verdicts; a labelled news-like set for tuning and testing; search terms from entity linking; results on the Model performance page |
| Application | Predict, Compare, Explainability, Claim check, Dashboard, Analytics, History, Model performance and About pages; light and dark themes; a notice on texts that read like personal messages | A register classifier trained on real messages |
| Data | PostgreSQL with Alembic migrations; history search, filters, pagination, deletion | Full-text search |
| Quality | 448 backend and 123 frontend tests, lint, GitHub Actions, Docker Compose smoke test | – |
| Operations | Docker Compose; request logging; error handling | Authentication, rate limiting |
