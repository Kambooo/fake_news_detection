// Small, hand-written API responses shaped like the backend's real ones.

export const STATS = {
  total_predictions: 3,
  fake_count: 1,
  real_count: 2,
  avg_confidence: 80.5,
  predict_count: 2,
  compare_count: 1,
};

export function historyItem(id, overrides = {}) {
  return {
    id,
    preview: `Article number ${id} about the budget`,
    article_length: 300,
    prediction: "REAL",
    confidence: 0.9,
    model: "svm",
    processing_ms: 4.2,
    source: "predict",
    comparison_id: null,
    created_at: "2026-12-15T10:00:00",
    ...overrides,
  };
}

export function historyPage(items, { total = items.length, page = 1, pageSize = 20 } = {}) {
  return { items, total, page, page_size: pageSize, pages: Math.ceil(total / pageSize) };
}

const metrics = (name, f1) => ({
  display_name: name,
  accuracy: f1 + 0.01,
  precision: f1,
  recall: f1,
  f1,
  roc_auc: 0.97,
  brier: 0.06,
  confusion_matrix: [[90, 10], [8, 92]],
  training_seconds: 50,
  inference_ms_per_article: 0.4,
  test_size: 200,
  training_data: ["ISOT", "WELFake (non-ISOT)"],
  by_test_set: { isot: { f1: f1 + 0.02, size: 120 }, external: { f1: f1 - 0.05, size: 80 } },
  trained_at: "2026-12-15T00:00:00+00:00",
  sklearn_version: "1.10.0",
});

const datasetStats = {
  raw_articles: 1000,
  empty_dropped: 10,
  duplicates_dropped: 50,
  unique_articles: 940,
  fake_articles: 400,
  real_articles: 540,
};

export const MODELS = {
  metrics_available: true,
  dataset: {
    isot: datasetStats,
    external: { ...datasetStats, isot_overlap_removed: 100 },
    test_size: 0.2,
    random_state: 42,
  },
  cross_dataset: null,
  models: [
    { key: "logistic", loaded: true, load_error: null, metrics: metrics("Logistic Regression", 0.91) },
    { key: "svm", loaded: true, load_error: null, metrics: metrics("Linear SVM (calibrated)", 0.93) },
  ],
};

export const ANALYTICS = {
  start: null,
  end: null,
  model: null,
  source: null,
  summary: {
    total: 3,
    fake: 1,
    real: 2,
    fake_share: 0.3333,
    avg_confidence: 0.805,
    predict_count: 2,
    compare_count: 1,
  },
  daily: [{ date: "2026-12-15", fake: 1, real: 2 }],
  per_model: [
    { model: "svm", total: 2, fake: 1, real: 1, fake_share: 0.5, avg_confidence: 0.8 },
    { model: "logistic", total: 1, fake: 0, real: 1, fake_share: 0, avg_confidence: 0.81 },
  ],
  confidence_bands: [{ band: "80-90%", fake: 1, real: 2 }],
};

export function features(model) {
  return {
    model,
    method: "linear_contribution",
    directional: true,
    fake_terms: [{ term: "watch", weight: 6.6 }],
    real_terms: [{ term: "said", weight: -17.3 }],
    terms: [],
  };
}

/** Route API.get calls by URL to the fixtures above. */
export const HEALTH = {
  models_loaded: ["logistic", "naive_bayes", "random_forest", "svm"],
  model_errors: { distilbert: "PyTorch and transformers are not installed" },
};

export function fakeGet(url) {
  const responses = {
    "/stats": STATS,
    "/history": historyPage([historyItem(1), historyItem(2, { prediction: "FAKE" })]),
    "/analytics": ANALYTICS,
    "/models": MODELS,
    "/health": HEALTH,
  };
  if (url.startsWith("/models/")) return Promise.resolve({ data: features(url.split("/")[2]) });
  if (url in responses) return Promise.resolve({ data: responses[url] });
  return Promise.reject(new Error(`unexpected GET ${url}`));
}

/** An axios-style error carrying the backend's JSON body. */
export function apiError(detail, status = 422) {
  return Object.assign(new Error(`Request failed with status code ${status}`), {
    response: { status, data: { detail } },
  });
}
