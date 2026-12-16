# API reference

The backend is a FastAPI service. When it is running, interactive documentation generated from the code is available at `http://127.0.0.1:8000/docs` (Swagger UI) and `/redoc`, and the machine-readable schema at `/openapi.json`. This page summarises the endpoints with real responses captured from the running API (long arrays shortened with `…`).

- Base URL: `http://127.0.0.1:8000` (local) or `http://localhost:8000` (Docker).
- Requests and responses are JSON. Timestamps are UTC without a time-zone suffix (`2026-12-15T00:57:45.686452`).
- `model` is one of `logistic`, `svm`, `random_forest`, `naive_bayes`, `distilbert`. DistilBERT is optional: where PyTorch or its weights are not installed (for example in Docker), requests for it return `503`.
- Article text must be 20–50,000 characters after trimming whitespace.
- There is no authentication: the system is a single-user prototype. CORS only admits the origins in `CORS_ORIGINS`.

## Contents

| Method | Path | Purpose | Saved? |
|---|---|---|---|
| POST | [`/predict`](#post-predict) | Classify one article with one model | yes |
| POST | [`/compare`](#post-compare) | Classify one article with every model | yes, one row per model |
| POST | [`/explain`](#post-explain) | Classify and explain one article | no |
| GET | [`/models`](#get-models) | Evaluation metrics, dataset statistics, cross-dataset and significance results, load status | – |
| GET | [`/models/{model}/features`](#get-modelsmodelfeatures) | The terms a model weights most | – |
| GET | [`/history`](#get-history) | Saved predictions: search, filter, sort, paginate | – |
| GET | [`/history/{id}`](#get-historyid) | One saved prediction with the full article | – |
| DELETE | [`/history/{id}`](#delete-historyid) | Delete one saved prediction | – |
| DELETE | [`/history`](#delete-history) | Delete all saved predictions | – |
| GET | [`/stats`](#get-stats) | Totals and average confidence | – |
| GET | [`/model-stats`](#get-model-stats) | Number of saved predictions per model | – |
| GET | [`/analytics`](#get-analytics) | Filterable aggregates for charts | – |
| GET | [`/health`](#get-health) | Loaded models and load errors | – |

## Errors

| Status | When | Body |
|---|---|---|
| 422 | Invalid input (validation) | `{"detail": [{"loc": ["body", "text"], "msg": "Value error, Text must be at least 20 characters.", …}]}` |
| 422 | Text has no words left after cleaning | `{"detail": "The text contains no usable words after cleaning."}` |
| 404 | Unknown prediction id | `{"detail": "Prediction not found."}` |
| 404 | Global term weights requested for DistilBERT | `{"detail": "This model has no global term weights; explain an article instead."}` |
| 503 | The requested model failed to load or is not installed | `{"detail": "Model 'svm' is unavailable (…)."}` |
| 503 | Database unreachable or failing | `{"detail": "Database unavailable. Please try again later."}` |
| 500 | Any other error | `{"detail": "Internal server error."}` |

Error bodies never contain stack traces, SQL or connection strings; details go to the server log only.

---

## POST /predict

Classify an article with one model, explain the result and save it to history (`source = "predict"`).

Request:

```json
{ "text": "The Senate voted on Tuesday to approve the spending bill, sending the measure to the House of Representatives, where leaders said they expected it to pass.", "model": "svm" }
```

`model` is optional and defaults to `logistic`.

Response `200`:

```json
{
  "prediction": "REAL",
  "confidence": 0.9992,
  "fake_probability": 0.0008,
  "model": "svm",
  "processing_ms": 21.34,
  "explanation": {
    "method": "linear_contribution",
    "directional": true,
    "terms": [
      { "term": "sending", "weight": 0.08403, "direction": "FAKE" },
      { "term": "voted", "weight": 0.06365, "direction": "FAKE" },
      …
      { "term": "tuesday", "weight": -0.53246, "direction": "REAL" },
      { "term": "said", "weight": -0.49816, "direction": "REAL" },
      …
    ]
  }
}
```

- `fake_probability` is the model's calibrated probability of FAKE; `confidence` is the probability of the predicted label, `max(p, 1 − p)`.
- `processing_ms` covers text cleaning, TF-IDF and the classifier (not the explanation or the database write).
- `explanation.terms` lists up to 10 terms per direction. For the Random Forest `method` is `importance_weighted`, `directional` is `false` and `direction` is `null`.
- For DistilBERT, `method` is `gradient_x_input`: each weight is the gradient of (FAKE logit − REAL logit) times the input embedding, summed over the word's tokens. The weights are approximate and on a different scale from the TF-IDF models. `processing_ms` again excludes the explanation. Example with `"model": "distilbert"` for the article "The president announced on Tuesday that the government will expand its infrastructure program, officials said. The plan includes new funding for roads, bridges and public transport, and Congress is expected to vote on it next month." (after a warm-up request to `/explain`):

```json
{
  "prediction": "REAL", "confidence": 0.9953, "fake_probability": 0.0047, "model": "distilbert", "processing_ms": 36.86,
  "explanation": {
    "method": "gradient_x_input",
    "directional": true,
    "terms": [
      { "term": "congress", "weight": 0.02737, "direction": "FAKE" },
      { "term": "officials", "weight": 0.02593, "direction": "FAKE" },
      …
      { "term": "announced", "weight": -0.02726, "direction": "REAL" },
      { "term": "president", "weight": -0.00796, "direction": "REAL" },
      …
    ]
  }
}
```

## POST /compare

Run every loaded model on one article. Each model's result is saved as its own history row with `source = "compare"` and the returned `comparison_id`.

Request: `{ "text": "…" }` (the Senate article above)

Response `200`, with DistilBERT installed:

```json
{
  "comparison_id": "c2c4202db1b54274ab8205116b8f086a",
  "results": [
    { "prediction": "REAL", "confidence": 0.9773, "fake_probability": 0.0227, "model": "logistic", "processing_ms": 1.26 },
    { "prediction": "REAL", "confidence": 0.9992, "fake_probability": 0.0008, "model": "svm", "processing_ms": 4.43 },
    { "prediction": "REAL", "confidence": 0.92, "fake_probability": 0.08, "model": "random_forest", "processing_ms": 44.21 },
    { "prediction": "REAL", "confidence": 0.9443, "fake_probability": 0.0557, "model": "naive_bayes", "processing_ms": 7.02 },
    { "prediction": "REAL", "confidence": 0.9952, "fake_probability": 0.0048, "model": "distilbert", "processing_ms": 118.06 }
  ],
  "agreement": "unanimous",
  "consensus": "REAL",
  "fake_votes": 0,
  "real_votes": 5,
  "mean_fake_probability": 0.0328,
  "unavailable_models": []
}
```

`agreement` is `unanimous`, `majority` or `split` (an even vote, then `consensus` is `null`; only possible with four models). Without DistilBERT (as in the Docker image) `results` has four entries and `unavailable_models` is `["distilbert"]`. Each model's `processing_ms` includes the shared cleaning step, so it is the time that model would need on its own.

## POST /explain

Same as `/predict` but **not saved**, with a configurable number of terms. Used by the Explainability page.

Request: `{ "text": "…", "model": "logistic", "top_n": 3 }` (`top_n` 1–30, default 10)

Response `200`: the `/predict` response shape.

## GET /models

Evaluation results written by training (`ml_models/metrics.json`), the cross-dataset experiment (`ml_models/cross_dataset.json`), the statistical analysis (`ml_models/significance.json`) and whether each model loaded.

```json
{
  "metrics_available": true,
  "dataset": { "isot": { "raw_articles": 44898, "unique_articles": 38302, … }, "external": { … }, "test_size": 0.2, "random_state": 42, … },
  "cross_dataset": { "setups": { "A": "Train on ISOT", … }, "models": { … } },
  "significance": {
    "settings": { "positive_class": "FAKE", "bootstrap": { "resamples": 1000, "seed": 42, … }, … },
    "models": ["logistic", "svm", "random_forest", "naive_bayes", "distilbert"],
    "unavailable": {},
    "test_sets": { "isot": { "articles": 7661, "fake": 3476, "near_duplicates": 84, "title_overlaps": 35, … }, … },
    "intervals": { "logistic": { "combined": { "accuracy": { "estimate": 0.927561, "low": 0.922737, "high": 0.932145 }, "f1": { … } }, … }, … },
    "mcnemar": [
      { "test_set": "combined", "a": "logistic", "b": "svm", "a_only_correct": 149, "b_only_correct": 257,
        "accuracy_difference": { "estimate": -0.008683, "low": -0.011899, "high": -0.005546 },
        "p_value": 9.25687e-08, "p_holm": 4.62843e-07, "significant": true },
      …
    ],
    "calibration": { "logistic": { "combined": { "ece": 0.056229, "errors": 901, "confident_errors": 51, "accuracy_when_confident": 0.992826,
      "reliability": [{ "low": 0.0, "high": 0.1, "articles": 4319, "mean_predicted": 0.03888, "observed_fake": 0.003936 }, …], … }, … }, … },
    "subsets": { "logistic": { "external": { "all": { "accuracy": 0.881934, "f1": 0.873144 }, "without_either": { "accuracy": 0.876989, "f1": 0.857217 }, … }, … }, … },
    "checks": { "metrics_json": { "compared": 15, "max_abs_difference": 1.1e-16, "mismatches": [] } }
  },
  "models": [
    {
      "key": "logistic",
      "loaded": true,
      "load_error": null,
      "metrics": {
        "display_name": "Logistic Regression",
        "accuracy": 0.9276, "precision": 0.921, "recall": 0.9168, "f1": 0.9189, "roc_auc": 0.9798, "brier": 0.0574,
        "confusion_matrix": [[6432, 438], [463, 5105]],
        "by_test_set": { "isot": { "f1": 0.9494, "size": 7661, … }, "external": { "f1": 0.8731, "size": 4777, … } },
        "training_seconds": 50.4, "inference_ms_per_article": 0.427, …
      }
    },
    …
  ]
}
```

The confusion matrix rows are the true labels `[REAL, FAKE]`, the columns the predicted labels.

`cross_dataset` and `significance` are `null` until `python -m train.cross_dataset` and `python -m train.significance` have been run. `significance` holds, per model and test set (`isot`, `external`, `combined`): 95% bootstrap intervals for accuracy and F1 (`intervals`); the expected calibration error, reliability-diagram bins and the errors made at ≥ 90% confidence (`calibration`); and accuracy and F1 without near-duplicates and title overlaps (`subsets`). `mcnemar` has one entry per pair of models and test set, with the exact McNemar p-value and the Holm-corrected `p_holm`; `significant` is `p_holm < 0.05`. `test_sets` gives each split's size, its near-duplicate and title-overlap counts and a SHA-256 fingerprint of its articles; `checks.metrics_json` records that the point estimates reproduce `metrics.json` (the script stops otherwise).

## GET /models/{model}/features

The terms a model weights most heavily overall, independent of any article. Query: `top_n` (1–100, default 20).

```json
{
  "model": "svm",
  "method": "linear_contribution",
  "directional": true,
  "fake_terms": [ { "term": "october", "weight": 3.587341 }, { "term": "entire story", "weight": 3.476437 }, … ],
  "real_terms": [ { "term": "said", "weight": -7.3444 }, { "term": "president donald", "weight": -6.900711 }, … ],
  "terms": []
}
```

For the Random Forest, `directional` is `false`, `fake_terms`/`real_terms` are empty and `terms` holds the highest feature importances. Weights are not comparable between models. DistilBERT has no global weights: `/models/distilbert/features` returns `404`.

## GET /history

Saved predictions, newest first by default.

| Query | Values | Default |
|---|---|---|
| `page` | ≥ 1 | 1 |
| `page_size` | 1–100 | 20 |
| `q` | text to search in the article (case-insensitive; `%` and `_` match literally), ≤ 200 chars | – |
| `prediction` | `FAKE`, `REAL` | – |
| `model` | a model name | – |
| `source` | `predict`, `compare` | – |
| `start`, `end` | dates `YYYY-MM-DD` (UTC, both inclusive); `start` must not be after `end` | – |
| `sort` | `newest`, `oldest` | `newest` |

Response `200` (`GET /history?page_size=2&model=svm`):

```json
{
  "items": [
    {
      "id": 3,
      "preview": "The Senate voted on Tuesday to approve the spending bill, sending the measure to the House of Representatives, where leaders said they expected it to pass.",
      "article_length": 155,
      "prediction": "REAL",
      "confidence": 0.9992,
      "model": "svm",
      "processing_ms": 4.43,
      "source": "compare",
      "comparison_id": "c2c4202db1b54274ab8205116b8f086a",
      "created_at": "2026-12-15T23:16:25.097311"
    },
    …
  ],
  "total": 2,
  "page": 1,
  "page_size": 2,
  "pages": 1
}
```

`preview` holds the first 280 characters; fetch `/history/{id}` for the full text. Rows saved before processing time was recorded have `processing_ms: null`.

## GET /history/{id}

One saved prediction: the `/history` item fields plus `article`, the full text. `404` if it does not exist.

## DELETE /history/{id}

Delete one saved prediction. `204 No Content`, or `404` if it does not exist.

## DELETE /history

Delete every saved prediction. Response `200`: `{ "message": "History cleared", "deleted": 12 }`.

## GET /stats

```json
{
  "total_predictions": 7,
  "fake_count": 0,
  "real_count": 7,
  "avg_confidence": 97.58,
  "predict_count": 2,
  "compare_count": 5
}
```

`avg_confidence` is a percentage (0–100). `compare_count` counts rows, one per model per comparison.

## GET /model-stats

```json
[ { "model": "distilbert", "count": 2 }, { "model": "logistic", "count": 1 }, { "model": "naive_bayes", "count": 1 }, { "model": "random_forest", "count": 1 }, { "model": "svm", "count": 2 } ]
```

## GET /analytics

Aggregates for the Analytics and Dashboard charts.

| Query | Values |
|---|---|
| `start`, `end` | dates `YYYY-MM-DD` (UTC, both inclusive); `start` must not be after `end` |
| `model` | a model name |
| `source` | `predict`, `compare` |

Response `200` (`GET /analytics?source=compare`, lists shortened):

```json
{
  "start": null, "end": null, "model": null, "source": "compare",
  "summary": { "total": 5, "fake": 0, "real": 5, "fake_share": 0.0, "avg_confidence": 0.9672, "predict_count": 0, "compare_count": 5 },
  "daily": [ { "date": "2026-12-15", "fake": 0, "real": 5 } ],
  "per_model": [ { "model": "distilbert", "total": 1, "fake": 0, "real": 1, "fake_share": 0.0, "avg_confidence": 0.9952 }, … ],
  "confidence_bands": [ { "band": "50-60%", "fake": 0, "real": 0 }, …, { "band": "90-100%", "fake": 0, "real": 5 } ]
}
```

- `daily` has one entry per day in the range, including days without predictions (zeros), up to 731 days.
- `avg_confidence` here is a fraction (0–1) and `null` when there are no predictions.

## GET /health

```json
{ "models_loaded": ["distilbert", "logistic", "naive_bayes", "random_forest", "svm"], "model_errors": {} }
```

Used by the Docker health check. A model that failed to load appears in `model_errors` with the reason, and its requests return `503`. With DistilBERT installed, `models_loaded` also contains `distilbert`. Without it, `model_errors` gives the reason, for example `{"distilbert": "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)"}`, or, when the weights are missing (as in the Docker image), `"no fine-tuned weights in …/ml_models/distilbert (python -m train.train_distilbert)"`.
