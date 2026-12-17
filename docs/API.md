# API reference

The backend is a FastAPI service. When it is running, interactive documentation generated from the code is available at `http://127.0.0.1:8000/docs` (Swagger UI) and `/redoc`, and the machine-readable schema at `/openapi.json`. This page summarises the endpoints with real responses captured from the running API (long arrays shortened with `…`).

- Base URL: `http://127.0.0.1:8000` (local) or `http://localhost:8000` (Docker).
- Requests and responses are JSON. Timestamps are UTC without a time-zone suffix (`2026-12-15T00:57:45.686452`).
- `model` is one of `logistic`, `svm`, `random_forest`, `naive_bayes`, `bilstm`, `distilbert`. The BiLSTM and DistilBERT are optional: where PyTorch or a model's weights are not installed (for example in Docker), requests for it return `503`.
- The claim check (`/verify-claims`) is optional too: it needs PyTorch, the downloaded NLI and embedding models and NLTK's `punkt_tab` data (see the README), and returns `503` without them. It is the only endpoint that calls outside services (Wikipedia, and Google Fact Check Tools if a key is set).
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
| POST | [`/verify-claims`](#post-verify-claims) | Check an article's factual claims against Wikipedia and fact-checks | yes, in `claim_checks` |
| GET | [`/claim-checks`](#get-claim-checks) | Saved claim checks, paginated | – |
| GET | [`/claim-checks/{id}`](#get-claim-checksid) | One saved claim check with the full article | – |
| DELETE | [`/claim-checks/{id}`](#delete-claim-checksid) | Delete one saved claim check | – |
| GET | [`/health`](#get-health) | Loaded models, load errors and claim-check status | – |

## Errors

| Status | When | Body |
|---|---|---|
| 422 | Invalid input (validation) | `{"detail": [{"loc": ["body", "text"], "msg": "Value error, Text must be at least 20 characters.", …}]}` |
| 422 | Text has no words left after cleaning | `{"detail": "The text contains no usable words after cleaning."}` |
| 404 | Unknown prediction id | `{"detail": "Prediction not found."}` |
| 404 | Global term weights requested for the BiLSTM or DistilBERT | `{"detail": "This model has no global term weights; explain an article instead."}` |
| 404 | Unknown claim check id | `{"detail": "Claim check not found."}` |
| 503 | The requested model failed to load or is not installed | `{"detail": "Model 'svm' is unavailable (…)."}` |
| 503 | The claim check is not installed or switched off | `{"detail": "Claim checking is unavailable: switched off (CLAIM_CHECK_ENABLED=0)."}` |
| 504 | `/verify-claims` could reach no evidence source for any claim | `{"detail": "Wikipedia could not be reached. No evidence could be retrieved; try again later."}` |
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
  "processing_ms": 19.34,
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

- For the BiLSTM (`"model": "bilstm"`), `method` is also `gradient_x_input`, computed on its word embeddings and summed over the word's occurrences; numbers, stopwords and words outside its vocabulary are left out. The same article (after a warm-up request to `/explain`):

```json
{
  "prediction": "REAL", "confidence": 0.9988, "fake_probability": 0.0012, "model": "bilstm", "processing_ms": 5.18,
  "explanation": {
    "method": "gradient_x_input",
    "directional": true,
    "terms": [
      { "term": "vote", "weight": 0.68944, "direction": "FAKE" },
      { "term": "infrastructure", "weight": 0.35355, "direction": "FAKE" },
      …
      { "term": "tuesday", "weight": -1.20557, "direction": "REAL" },
      { "term": "month", "weight": -0.75683, "direction": "REAL" },
      …
    ]
  }
}
```

The two neural models weigh the same words differently (DistilBERT pushes "announced" towards REAL, the BiLSTM towards FAKE), so their explanations are not comparable term by term. The BiLSTM's strongest REAL term is the weekday of the agency dateline style ("on Tuesday"), as for the TF-IDF models.

## POST /compare

Run every loaded model on one article. Each model's result is saved as its own history row with `source = "compare"` and the returned `comparison_id`.

Request: `{ "text": "…" }` (the Senate article above)

Response `200`, with the BiLSTM and DistilBERT installed (after a warm-up request to `/explain` for each model):

```json
{
  "comparison_id": "c62928da1ac04ab9974d7b50193682a2",
  "results": [
    { "prediction": "REAL", "confidence": 0.9965, "fake_probability": 0.0035, "model": "logistic", "processing_ms": 1.13 },
    { "prediction": "REAL", "confidence": 0.9992, "fake_probability": 0.0008, "model": "svm", "processing_ms": 4.27 },
    { "prediction": "REAL", "confidence": 0.92, "fake_probability": 0.08, "model": "random_forest", "processing_ms": 66.83 },
    { "prediction": "REAL", "confidence": 0.948, "fake_probability": 0.052, "model": "naive_bayes", "processing_ms": 6.76 },
    { "prediction": "REAL", "confidence": 0.9978, "fake_probability": 0.0022, "model": "bilstm", "processing_ms": 4.83 },
    { "prediction": "REAL", "confidence": 0.9952, "fake_probability": 0.0048, "model": "distilbert", "processing_ms": 24.9 }
  ],
  "agreement": "unanimous",
  "consensus": "REAL",
  "fake_votes": 0,
  "real_votes": 6,
  "mean_fake_probability": 0.0239,
  "unavailable_models": []
}
```

`agreement` is `unanimous`, `majority` or `split` (an even vote, then `consensus` is `null`; only possible with an even number of models). Without the BiLSTM and DistilBERT (as in the Docker image) `results` has four entries and `unavailable_models` is `["bilstm", "distilbert"]`. Each model's `processing_ms` includes the shared cleaning step, so it is the time that model would need on its own.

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
    "models": ["logistic", "svm", "random_forest", "naive_bayes", "bilstm", "distilbert"],
    "unavailable": {},
    "test_sets": { "isot": { "articles": 7661, "fake": 3476, "near_duplicates": 84, "title_overlaps": 35, … }, … },
    "intervals": { "logistic": { "combined": { "accuracy": { "estimate": 0.937771, "low": 0.933749, "high": 0.941791 }, "f1": { … } }, … }, … },
    "mcnemar": [
      { "test_set": "combined", "a": "logistic", "b": "svm", "a_only_correct": 122, "b_only_correct": 103,
        "accuracy_difference": { "estimate": 0.001528, "low": -0.000804, "high": 0.003859 },
        "p_value": 0.230064, "p_holm": 0.460128, "significant": false },
      …
    ],
    "calibration": { "logistic": { "combined": { "ece": 0.011712, "errors": 774, "confident_errors": 127, "accuracy_when_confident": 0.98676,
      "reliability": [{ "low": 0.0, "high": 0.1, "articles": 5484, "mean_predicted": 0.018465, "observed_fake": 0.011123 }, …], … }, … }, … },
    "subsets": { "logistic": { "external": { "all": { "accuracy": 0.904124, "f1": 0.896239 }, "without_either": { "accuracy": 0.898275, "f1": 0.880526 }, … }, … }, … },
    "checks": { "metrics_json": { "compared": 18, "max_abs_difference": 1.1e-16, "mismatches": [] } }
  },
  "models": [
    {
      "key": "logistic",
      "loaded": true,
      "load_error": null,
      "metrics": {
        "display_name": "Logistic Regression",
        "accuracy": 0.9378, "precision": 0.9307, "recall": 0.9303, "f1": 0.9305, "roc_auc": 0.9837, "brier": 0.0471,
        "confusion_matrix": [[6484, 386], [388, 5180]],
        "by_test_set": { "isot": { "f1": 0.953, "size": 7661, … }, "external": { "f1": 0.8962, "size": 4777, … } },
        "training_seconds": 49.9, "inference_ms_per_article": 0.415, …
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

For the Random Forest, `directional` is `false`, `fake_terms`/`real_terms` are empty and `terms` holds the highest feature importances. Weights are not comparable between models. The BiLSTM and DistilBERT have no global weights: `/models/bilstm/features` and `/models/distilbert/features` return `404`.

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
      "processing_ms": 4.27,
      "source": "compare",
      "comparison_id": "c62928da1ac04ab9974d7b50193682a2",
      "created_at": "2026-12-17T03:26:48.034933"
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
  "total_predictions": 8,
  "fake_count": 0,
  "real_count": 8,
  "avg_confidence": 98.14,
  "predict_count": 2,
  "compare_count": 6
}
```

`avg_confidence` is a percentage (0–100). `compare_count` counts rows, one per model per comparison.

## GET /model-stats

```json
[ { "model": "bilstm", "count": 1 }, { "model": "distilbert", "count": 2 }, { "model": "logistic", "count": 1 }, { "model": "naive_bayes", "count": 1 }, { "model": "random_forest", "count": 1 }, { "model": "svm", "count": 2 } ]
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
  "summary": { "total": 6, "fake": 0, "real": 6, "fake_share": 0.0, "avg_confidence": 0.9761, "predict_count": 0, "compare_count": 6 },
  "daily": [ { "date": "2026-12-17", "fake": 0, "real": 6 } ],
  "per_model": [ { "model": "bilstm", "total": 1, "fake": 0, "real": 1, "fake_share": 0.0, "avg_confidence": 0.9978 }, … ],
  "confidence_bands": [ { "band": "50-60%", "fake": 0, "real": 0 }, …, { "band": "90-100%", "fake": 0, "real": 6 } ]
}
```

- `daily` has one entry per day in the range, including days without predictions (zeros), up to 731 days.
- `avg_confidence` here is a fraction (0–1) and `null` when there are no predictions.

## POST /verify-claims

Check the factual claims of an article against Wikipedia, and against published fact-checks if `FACTCHECK_API_KEY` is set, and save the result in the `claim_checks` table. This is a second signal next to the style models: the response gives a verdict per claim and the counts, but no overall FAKE/REAL verdict and no combined score, and nothing is written to the prediction history. Like DistilBERT the module is optional; without it the endpoint returns `503` and `/health` says why.

The check sends parts of the article to outside services. Wikipedia receives search terms taken from each claim (names, a year or keywords) and the title of the page it returned. Google Fact Check Tools, if a key is set, receives each checked claim (at most 400 characters). The frontend calls this endpoint only when the user asks for it: **Check claims** on the Claim check page, or under a prediction on the Analyze page.

Request (the same body as `/predict`, without `model`):

```json
{ "text": "PARIS (Reuters) - The Eiffel Tower in Paris was completed in 1889 for the World's Fair, the city's tourist office said on Monday. Mount Everest is the highest mountain in Africa, a tour guide told visitors. The city council approved 60 million euros for repainting the tower on Tuesday. I think everyone should visit Paris at least once." }
```

How the verdicts are reached:

1. **Claims.** The text is split into sentences (NLTK Punkt) on the original text, so `start`/`end` index into what was sent. A sentence is check-worthy if it has a name, a number or a date and 6–60 words. Questions, quotes, opinions ("I think", "should"), first-person sentences, sentences that start with a pronoun and boilerplate are skipped (`summary.skipped` counts the reasons). For reported speech ("X said that Y", "Y, X said", "Y, according to X") only Y is checked (`checked`). At most 8 claims per article: those with the most kinds of signal, returned in text order.
2. **Evidence.** For each claim, one Wikipedia search (`query`) returns the introductions of the top 3 pages, and the top page is also read in full. The pages are split into passages of 3 sentences, which are ranked by cosine similarity to the claim (sentence embeddings, all-MiniLM-L6-v2). The 5 most similar passages are kept, plus up to 3 fact-checks.
3. **NLI.** A natural language inference model (DeBERTa-v3, trained on MultiNLI, FEVER-NLI and ANLI) gives P(entailment), P(neutral) and P(contradiction) for each passage (premise) and the claim (hypothesis).
4. **Decision rule.** Only evidence with similarity ≥ 0.5 may decide (`relevant`). `SUPPORTED` if relevant evidence has P(entailment) ≥ 0.5; `CONTRADICTED` if relevant evidence has P(contradiction) ≥ 0.7, which is stricter because a wrong "contradicted" does more harm. If both happen on different passages, the verdict is `NOT_ENOUGH_EVIDENCE` with `conflict: true`, and both passages are marked `decisive`. Otherwise it is `NOT_ENOUGH_EVIDENCE`, and `note` says why.
5. **Fact-checks.** The publisher's rating is shown as written and decides only when it is unambiguous: false ratings are `false`, `pants on fire`, `fake`, `incorrect`, `not true`, `fabricated`, `four pinocchios`, `totally false`, `completely false`; true ratings are `true`, `correct`, `accurate`, `geppetto checkmark` (case and a final `.`/`!` ignored). A true rating supports the claim only if the reviewed claim entails it (P ≥ 0.5). A false rating contradicts it only if the claim entails the reviewed claim (`claim_implies_reviewed` ≥ 0.5). A related claim rated false says nothing about a different claim.

The thresholds are defaults set from a few hand-checked examples; they are recorded in `versions.thresholds` with every result.

Response `200` (real, from a local run with the evidence partly cached; each claim had 5 passages, shortened here):

```json
{
  "id": 1,
  "claims": [
    {
      "index": 0,
      "text": "The Eiffel Tower in Paris was completed in 1889 for the World's Fair, the city's tourist office said on Monday.",
      "start": 18,
      "end": 129,
      "checked": "The Eiffel Tower in Paris was completed in 1889 for the World's Fair",
      "signals": ["name", "date"],
      "query": "Eiffel Tower Paris World's Fair 1889",
      "verdict": "CONTRADICTED",
      "conflict": false,
      "note": null,
      "evidence": [
        {
          "source": "wikipedia",
          "title": "Eiffel Tower",
          "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
          "text": "Originally commissioned as a temporary structure for the 1889 Exposition Universelle, Eiffel was slated for dismantling in 1909, at which point ownership would have reverted to the City of Paris. While the original design contest necessitated that the tower be easily disassembled, the structure was spared from scheduled demolition due to its demonstrated utility in early 20th-century scientific and technological advancements, specifically radio telegraphy. Following the expiration of the original concession, the tower was permitted to remain, subsequently becoming an integral part of the International Time Service in 1910.",
          "similarity": 0.7133,
          "entailment": 0.047,
          "neutral": 0.0133,
          "contradiction": 0.9397,
          "relevant": true,
          "stance": "CONTRADICTED",
          "decisive": true,
          "rating": null,
          "publisher": null,
          "claim_implies_reviewed": null
        },
        {
          "source": "wikipedia",
          "title": "Eiffel Tower",
          "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
          "text": "The Eiffel Tower was the world's tallest structure when completed in 1889, a distinction it retained until 1929 when the Chrysler Building in New York City was topped out. The tower also lost its standing as the world's tallest tower to the Tokyo Tower in 1958 but retains its status as the tallest freestanding (non-guyed) structure in France.",
          "similarity": 0.6837,
          "entailment": 0.0013,
          "neutral": 0.9981,
          "contradiction": 0.0007,
          "relevant": true,
          "stance": null,
          "decisive": false,
          "rating": null,
          "publisher": null,
          "claim_implies_reviewed": null
        },
        …
      ]
    },
    {
      "index": 1,
      "text": "Mount Everest is the highest mountain in Africa, a tour guide told visitors.",
      "start": 130,
      "end": 206,
      "checked": "Mount Everest is the highest mountain in Africa",
      "signals": ["name"],
      "query": "Mount Everest Africa",
      "verdict": "CONTRADICTED",
      "conflict": false,
      "note": null,
      "evidence": [
        {
          "source": "wikipedia",
          "title": "List of people who died climbing Mount Everest",
          "url": "https://en.wikipedia.org/wiki/List_of_people_who_died_climbing_Mount_Everest",
          "text": "At least 346 people have died while attempting to reach—or return from—the summit of Mount Everest which, at 8,848.86 m (29,031 ft 8+1⁄2 in), is Earth's highest mountain and a particularly desirable peak for mountaineers. The most recent years without known deaths on the mountain are 1977, in which only two people reached the summit, and 2020, when permits were suspended by Nepal because of the COVID-19 pandemic.",
          "similarity": 0.5909,
          "entailment": 0.0002,
          "neutral": 0.0026,
          "contradiction": 0.9971,
          "relevant": true,
          "stance": "CONTRADICTED",
          "decisive": true,
          "rating": null,
          "publisher": null,
          "claim_implies_reviewed": null
        },
        {
          "source": "wikipedia",
          "title": "1996 Mount Everest disaster",
          "url": "https://en.wikipedia.org/wiki/1996_Mount_Everest_disaster",
          "text": "The Dark Side of Everest (2003), National Geographic Channel, discusses climbers' motivations, the ethics and challenges involved when climbers encounter trouble at high altitudes, and specific disasters, e.g. the 10–11 May 1996 Mount Everest disaster and Bruce Herrod's death on 25 May 1996.",
          "similarity": 0.4718,
          "entailment": 0.0019,
          "neutral": 0.1232,
          "contradiction": 0.8749,
          "relevant": false,
          "stance": "CONTRADICTED",
          "decisive": false,
          "rating": null,
          "publisher": null,
          "claim_implies_reviewed": null
        },
        …
      ]
    },
    {
      "index": 2,
      "text": "The city council approved 60 million euros for repainting the tower on Tuesday.",
      "start": 207,
      "end": 286,
      "checked": "The city council approved 60 million euros for repainting the tower on Tuesday.",
      "signals": ["number"],
      "query": "city council approved million",
      "verdict": "NOT_ENOUGH_EVIDENCE",
      "conflict": false,
      "note": "No passage was close enough to the claim to decide.",
      "evidence": [
        {
          "source": "wikipedia",
          "title": "New York City Council",
          "url": "https://en.wikipedia.org/wiki/New_York_City_Council",
          "text": "Council members currently receive $148,500 a year in base salary, which the council increased from $112,500 in early 2016. The salary raise came with new ethics guidelines and restrictions; most outside income is prohibited, and members no longer receive additional compensation for serving on committees.",
          "similarity": 0.4505,
          "entailment": 0.0012,
          "neutral": 0.9977,
          "contradiction": 0.0011,
          "relevant": false,
          "stance": null,
          "decisive": false,
          "rating": null,
          "publisher": null,
          "claim_implies_reviewed": null
        },
        …
      ]
    }
  ],
  "summary": {
    "supported": 0,
    "contradicted": 2,
    "not_enough_evidence": 1,
    "conflicts": 0,
    "claims_checked": 3,
    "not_checked": 0,
    "claims_found": 3,
    "sentences": 4,
    "skipped": { "opinion": 1 }
  },
  "sources": { "wikipedia": true, "factcheck": false },
  "warnings": [],
  "processing_ms": 8319.5,
  "versions": {
    "module": "1.0",
    "nli_model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a",
    "embedder": "sentence-transformers/all-MiniLM-L6-v2@1110a24",
    "thresholds": { "support": 0.5, "contradict": 0.7, "relevance": 0.5 },
    "top_passages": 5,
    "max_claims": 8
  }
}
```

The first verdict is **wrong**, and it was kept here on purpose. The Eiffel Tower was completed in 1889 for the World's Fair (the Exposition Universelle). The NLI model reads the passage about the tower as a temporary structure "slated for dismantling in 1909" as a contradiction of "completed in 1889" (P = 0.94; the small NLI model makes the same mistake). No single passage states both the year and the World's Fair, so nothing can support the whole claim. The passage "when completed in 1889" entails "The Eiffel Tower was completed in 1889" with P = 0.997, but it is neutral to the whole claim. This is why every verdict comes with its evidence. The Everest verdict is right; the three "1996 Mount Everest disaster" passages also point to a contradiction, but they are below the relevance threshold and decide nothing. The city-council sentence cannot be checked without its context, so its closest passages (about the New York City Council) are not relevant.

| Field | Meaning |
|---|---|
| `id` | Row id in `claim_checks` (for `/claim-checks/{id}`) |
| `claims[].text`, `start`, `end` | The sentence as written and its character offsets: `text == article[start:end]` |
| `claims[].checked` | What was checked: the sentence, or only the reported content Y of "X said that Y" |
| `claims[].signals` | Why the sentence was picked: `name`, `number`, `date` (a year counts as a date) |
| `claims[].query` | The Wikipedia search terms (`""` if the claim was not checked) |
| `claims[].verdict` | `SUPPORTED`, `CONTRADICTED` or `NOT_ENOUGH_EVIDENCE` |
| `claims[].conflict` | Relevant evidence both supports and contradicts the claim; the verdict is then `NOT_ENOUGH_EVIDENCE` |
| `claims[].note` | Why the verdict is `NOT_ENOUGH_EVIDENCE`: "Some evidence supports the claim and some contradicts it.", "Evidence could not be retrieved.", "No matching Wikipedia page was found.", "No passage was close enough to the claim to decide.", "The closest passages neither clearly support nor clearly contradict the claim." or "Not checked: the time limit for one article was reached."; otherwise `null` |
| `evidence[]` | Decisive evidence first, then the most similar: `source` (`wikipedia` or `factcheck`), `title`, `url`, `text` (a passage, or the claim a fact-checker reviewed), `similarity`, the three NLI probabilities, `relevant`, `stance` (what this item says on its own: `SUPPORTED`, `CONTRADICTED` or `null`), `decisive`; for fact-checks also `rating`, `publisher` and `claim_implies_reviewed` |
| `summary` | Counts per verdict (claims not checked in time are not counted as `not_enough_evidence`), `conflicts`, `claims_checked`, `not_checked`, `claims_found` (check-worthy sentences before the limit of 8), `sentences`, and `skipped` per reason |
| `sources` | Which outside services were asked |
| `warnings` | What went wrong without failing the request, for example "Wikipedia did not answer within 10 s; claims were checked without Wikipedia evidence.", "…; only the introductions of Wikipedia pages were read.", "Wikipedia could not be reached; older cached results were used." or "The time limit of 90 s was reached: 2 of 8 claims were not checked." |
| `processing_ms` | Time for the whole check |
| `versions` | Module version, NLI model and embedder with their pinned revisions, thresholds, `top_passages`, `max_claims` |

Errors: `422` as for `/predict`; `503` "Claim checking is unavailable: …" with the reason, for example "switched off (CLAIM_CHECK_ENABLED=0)" or "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)"; `504` when no source could be reached for any claim and nothing was cached, for example "Wikipedia could not be reached. No evidence could be retrieved; try again later."

Time: with cached evidence an article of 8 claims takes about 1.4 s on the GTX 1660 and 7.3 s on the CPU (mean of 3 articles, `ml_models/claim_timing.json`). The first check of an article is limited by Wikipedia: each claim needs 2 requests, and Wikimedia allows 10 requests a minute from clients whose `User-Agent` has no contact details (200 with an e-mail address or URL in `CLAIM_CHECK_USER_AGENT`). At 10 a minute 8 claims took 91–104 s, so the time limit of 90 s per article can stop the check: the claims left are returned with the note "Not checked: …" and a warning, and checking the article again uses the cache. Results are cached in `backend/data/cache/` for 30 days; when Wikipedia cannot be reached, older cached results are used with a warning.

## GET /claim-checks

Saved claim checks, newest first. Query: `page` (≥ 1, default 1) and `page_size` (1–100, default 20). The Claim check page lists the newest 10.

Response `200` (`GET /claim-checks?page_size=5`):

```json
{
  "items": [
    {
      "id": 1,
      "created_at": "2026-12-16T08:53:57.807362",
      "preview": "PARIS (Reuters) - The Eiffel Tower in Paris was completed in 1889 for the World's Fair, the city's tourist office said on Monday. Mount Everest is the highest mountain in Africa, a tour guide told visitors. The city council approved 60 million euros for repainting the tower on Tu",
      "article_length": 337,
      "claims_checked": 3,
      "supported": 0,
      "contradicted": 2,
      "not_enough_evidence": 1,
      "processing_ms": 8319.5
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 5,
  "pages": 1
}
```

`preview` holds the first 280 characters of the article.

## GET /claim-checks/{id}

One saved claim check: the `/verify-claims` response plus `created_at` and `article`, the full text. `404` if it does not exist.

## DELETE /claim-checks/{id}

Delete one saved claim check. `204 No Content`, or `404` if it does not exist.

## GET /health

```json
{
  "models_loaded": ["bilstm", "distilbert", "logistic", "naive_bayes", "random_forest", "svm"],
  "model_errors": {},
  "claim_check": {
    "available": true,
    "reason": null,
    "nli_model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a",
    "embedder": "sentence-transformers/all-MiniLM-L6-v2@1110a24",
    "sources": { "wikipedia": true, "factcheck": false }
  }
}
```

Used by the Docker health check. A model that failed to load appears in `model_errors` with the reason, and its requests return `503`. With the BiLSTM and DistilBERT installed, `models_loaded` also contains `bilstm` and `distilbert`. Without them, `model_errors` gives the reason, for example `{"bilstm": "PyTorch is not installed (pip install -r requirements-dl.txt)", "distilbert": "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)"}`, or, when the weights are missing (as in the Docker image), `"no trained weights in …/ml_models/bilstm (python -m train.train_lstm)"` and `"no fine-tuned weights in …/ml_models/distilbert (python -m train.train_distilbert)"`.

`claim_check` reports the optional claim check under its own key, never in `models_loaded` or `model_errors`, so the CI smoke test, which checks those two exactly, is not affected. `nli_model` and `embedder` name the Hugging Face repository and the pinned revision; `sources` says which outside services a check asks (`factcheck` is `true` only when `FACTCHECK_API_KEY` is set). Without the module, `available` is `false` and `reason` says why, for example in the Docker image:

```json
"claim_check": { "available": false, "reason": "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)", "nli_model": null, "embedder": null, "sources": null }
```

Other reasons: "switched off (CLAIM_CHECK_ENABLED=0)", "NLTK sentence data missing (python -m nltk.downloader punkt_tab)", or a missing model, such as "no NLI model in …/ml_models/nli (python -m data.download_claim_models)".
