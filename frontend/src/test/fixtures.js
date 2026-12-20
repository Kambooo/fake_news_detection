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

const ci = (estimate, low, high) => ({ estimate, low, high });
const bySet = (make) => ({ isot: make(), external: make(), combined: make() });

function reliability(shift) {
  return Array.from({ length: 10 }, (_, i) => {
    const empty = i === 5;
    return {
      low: i / 10,
      high: (i + 1) / 10,
      articles: empty ? 0 : 20,
      mean_predicted: empty ? null : i / 10 + 0.05,
      observed_fake: empty ? null : Math.min(1, Math.max(0, i / 10 + 0.05 + shift)),
    };
  });
}

const testSet = (articles, nearDuplicates, titleOverlaps, either) => ({
  articles,
  fake: Math.round(articles * 0.45),
  near_duplicates: nearDuplicates,
  title_overlaps: titleOverlaps,
  kept: {
    all: articles,
    without_near_duplicates: articles - nearDuplicates,
    without_title_overlaps: articles - titleOverlaps,
    without_either: articles - either,
  },
});

const mcnemar = (testSetName, aOnly, bOnly, difference, pValue, pHolm) => ({
  test_set: testSetName,
  a: "logistic",
  b: "svm",
  a_only_correct: aOnly,
  b_only_correct: bOnly,
  accuracy_difference: difference,
  p_value: pValue,
  p_holm: pHolm,
  significant: pHolm < 0.05,
});

/** Shaped like ml_models/significance.json; matches the two models below. */
export const SIGNIFICANCE = {
  created: "2026-12-16T12:00:00+00:00",
  settings: {
    positive_class: "FAKE",
    decision_threshold: 0.5,
    bootstrap: { resamples: 1000, seed: 42, interval: "95% percentile", combined: "resampled within each dataset" },
    mcnemar: { test: "exact two-sided binomial test", correction: "Holm over all tests", tests: 3, alpha: 0.05 },
    calibration: { ece: "10 bins", reliability: "10 bins of P(FAKE)", confident_threshold: 0.9 },
    subsets: { near_duplicate: "cosine >= 0.9", title_overlap: "normalised title" },
  },
  models: ["logistic", "svm"],
  unavailable: {},
  test_sets: {
    isot: testSet(120, 4, 2, 5),
    external: testSet(80, 1, 1, 2),
    combined: testSet(200, 5, 3, 7),
  },
  intervals: {
    logistic: {
      isot: { accuracy: ci(0.925, 0.88, 0.96), f1: ci(0.93, 0.89, 0.965) },
      external: { accuracy: ci(0.8, 0.71, 0.8875), f1: ci(0.86, 0.78, 0.93) },
      combined: { accuracy: ci(0.92, 0.88, 0.955), f1: ci(0.91, 0.87, 0.945) },
    },
    svm: {
      isot: { accuracy: ci(0.95, 0.91, 0.983), f1: ci(0.95, 0.91, 0.98) },
      external: { accuracy: ci(0.8875, 0.81, 0.95), f1: ci(0.88, 0.8, 0.94) },
      combined: { accuracy: ci(0.94, 0.905, 0.97), f1: ci(0.93, 0.89, 0.96) },
    },
  },
  // exact two-sided binomial p-values, Holm-corrected over the three tests
  mcnemar: [
    mcnemar("isot", 1, 4, ci(-0.025, -0.05, 0), 0.375, 0.578125),
    mcnemar("external", 0, 7, ci(-0.0875, -0.15, -0.025), 0.015625, 0.046875),
    mcnemar("combined", 2, 6, ci(-0.02, -0.045, 0.005), 0.289062, 0.578125),
  ],
  calibration: {
    logistic: bySet(() => ({
      ece: 0.064,
      errors: 16,
      confident_errors: 2,
      share_of_errors: 0.125,
      confident_predictions: 150,
      accuracy_when_confident: 0.986667,
      reliability: reliability(-0.08),
    })),
    svm: bySet(() => ({
      ece: 0.018,
      errors: 12,
      confident_errors: 6,
      share_of_errors: 0.5,
      confident_predictions: 170,
      accuracy_when_confident: 0.964706,
      reliability: reliability(0.02),
    })),
  },
  subsets: {
    logistic: bySet(() => ({
      all: { accuracy: 0.92, f1: 0.91 },
      without_near_duplicates: { accuracy: 0.919, f1: 0.909 },
      without_title_overlaps: { accuracy: 0.92, f1: 0.91 },
      without_either: { accuracy: 0.918, f1: 0.909 },
    })),
    svm: bySet(() => ({
      all: { accuracy: 0.94, f1: 0.93 },
      without_near_duplicates: { accuracy: 0.941, f1: 0.931 },
      without_title_overlaps: { accuracy: 0.94, f1: 0.93 },
      without_either: { accuracy: 0.941, f1: 0.931 },
    })),
  },
  checks: { metrics_json: { compared: 6, max_abs_difference: 0, mismatches: [] } },
};

/** Shaped like ml_models/truth_eval.json (LIAR); the two models below. */
const liarScores = (accuracy, low, high, auc, aucLow) => ({
  accuracy,
  roc_auc: auc,
  intervals: {
    accuracy: { estimate: accuracy, low, high },
    roc_auc: { estimate: auc, low: aucLow, high: auc + 0.01 },
  },
});
const byRating = (start) =>
  Object.fromEntries(
    ["true", "mostly-true", "half-true", "barely-true", "false", "pants-fire"].map((rating, i) => [
      rating,
      { statements: 10, mean_p_fake: start + i * 0.01, share_predicted_fake: 0.5 },
    ]),
  );
export const TRUTH_EVAL = {
  note: "The served style models on LIAR statements rated by PolitiFact.",
  dataset: {
    source: "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip",
    statements: 60,
    in_training_data: { same_text: 0, inside_an_article: 2 },
  },
  mappings: {
    five_labels: {
      FAKE: ["barely-true", "false", "pants-fire"],
      REAL: ["true", "mostly-true"],
      left_out: ["half-true"],
      statements: 50,
      baseline: { majority_class: "FAKE", majority_accuracy: 0.555 },
    },
  },
  // the order the script wrote them in, not the canonical one
  models: {
    svm: { display_name: "Linear SVM (calibrated)", five_labels: liarScores(0.6, 0.57, 0.63, 0.56, 0.54), by_rating: byRating(0.7) },
    logistic: { display_name: "Logistic Regression", five_labels: liarScores(0.55, 0.53, 0.57, 0.5, 0.49), by_rating: byRating(0.8) },
  },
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
  significance: SIGNIFICANCE,
  truth_eval: null,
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

export const HEALTH = {
  models_loaded: ["logistic", "naive_bayes", "random_forest", "svm"],
  model_errors: {
    bilstm: "PyTorch is not installed",
    distilbert: "PyTorch and transformers are not installed",
  },
  claim_check: {
    available: true,
    reason: null,
    nli_model: "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a",
    embedder: "sentence-transformers/all-MiniLM-L6-v2@1110a24",
    sources: { wikipedia: true, factcheck: false },
  },
};

// POST /verify-claims, shaped like the response captured in docs/API.md.
export const CLAIM_ARTICLE =
  "Berlin is the capital of Germany, officials said on Monday. Mount Everest is the highest " +
  "mountain in Africa. The council approved 60 million euros on Tuesday. I think it is great.";

function span(sentence) {
  const start = CLAIM_ARTICLE.indexOf(sentence);
  return { text: sentence, start, end: start + sentence.length };
}

function evidence(title, text, scores, flags = {}) {
  return {
    source: "wikipedia",
    title,
    url: `https://en.wikipedia.org/wiki/${title.replaceAll(" ", "_")}`,
    text,
    similarity: scores[0],
    entailment: scores[1],
    neutral: 1 - scores[1] - scores[2],
    contradiction: scores[2],
    relevant: scores[0] >= 0.5,
    stance: null,
    decisive: false,
    rating: null,
    publisher: null,
    claim_implies_reviewed: null,
    number_check: null,
    ...flags,
  };
}

export const CLAIM_CHECK = {
  id: 7,
  claims: [
    {
      index: 0,
      ...span("Berlin is the capital of Germany, officials said on Monday."),
      checked: "Berlin is the capital of Germany",
      signals: ["name"],
      query: "Berlin Germany",
      verdict: "SUPPORTED",
      conflict: false,
      note: null,
      evidence: [
        evidence("Berlin", "Berlin is the capital and largest city of Germany.", [0.786, 0.998, 0.001], {
          stance: "SUPPORTED",
          decisive: true,
        }),
        evidence("Berlin", "Berlin is a global city of culture, politics, media and science.", [0.749, 0.006, 0.001]),
      ],
    },
    {
      index: 1,
      ...span("Mount Everest is the highest mountain in Africa."),
      checked: "Mount Everest is the highest mountain in Africa.",
      signals: ["name"],
      query: "Mount Everest Africa",
      verdict: "CONTRADICTED",
      conflict: false,
      note: null,
      evidence: [
        evidence("List of people who died climbing Mount Everest", "Mount Everest is Earth's highest mountain.", [0.591, 0.0002, 0.9971], {
          stance: "CONTRADICTED",
          decisive: true,
        }),
        evidence("1996 Mount Everest disaster", "On 10-11 May 1996, eight climbers died on Mount Everest.", [0.46, 0.0019, 0.864], {
          stance: "CONTRADICTED",
        }),
      ],
    },
    {
      index: 2,
      ...span("The council approved 60 million euros on Tuesday."),
      checked: "The council approved 60 million euros on Tuesday.",
      signals: ["number"],
      query: "council approved million",
      verdict: "NOT_ENOUGH_EVIDENCE",
      conflict: false,
      note: "No passage was close enough to the claim to decide.",
      evidence: [evidence("New York City Council", "Council members receive $148,500 a year.", [0.45, 0.0012, 0.0011])],
    },
  ],
  summary: {
    supported: 1,
    contradicted: 1,
    not_enough_evidence: 1,
    conflicts: 0,
    claims_checked: 3,
    not_checked: 0,
    claims_found: 3,
    sentences: 4,
    skipped: { opinion: 1 },
    informal: false,
  },
  sources: { wikipedia: true, factcheck: false },
  warnings: [],
  processing_ms: 8319.5,
  versions: {
    module: "1.1",
    nli_model: "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a",
    embedder: "sentence-transformers/all-MiniLM-L6-v2@1110a24",
    thresholds: { support: 0.5, contradict: 0.7, relevance: 0.5 },
    top_passages: 5,
    max_claims: 8,
    search: "subject",
    cleanup: true,
    number_check: "decide",
    informal: true,
  },
};

export const CLAIM_CHECK_PAGE = {
  items: [
    {
      id: 7,
      created_at: "2026-12-16T08:53:57.807362",
      preview: CLAIM_ARTICLE,
      article_length: CLAIM_ARTICLE.length,
      claims_checked: 3,
      supported: 1,
      contradicted: 1,
      not_enough_evidence: 1,
      processing_ms: 8319.5,
    },
  ],
  total: 1,
  page: 1,
  page_size: 10,
  pages: 1,
};

/** Route API.get calls by URL to the fixtures above. */
export function fakeGet(url) {
  const responses = {
    "/stats": STATS,
    "/history": historyPage([historyItem(1), historyItem(2, { prediction: "FAKE" })]),
    "/analytics": ANALYTICS,
    "/models": MODELS,
    "/health": HEALTH,
    "/claim-checks": CLAIM_CHECK_PAGE,
  };
  if (url.startsWith("/models/")) return Promise.resolve({ data: features(url.split("/")[2]) });
  if (url.startsWith("/claim-checks/")) {
    return Promise.resolve({
      data: { ...CLAIM_CHECK, created_at: "2026-12-16T08:53:57.807362", article: CLAIM_ARTICLE },
    });
  }
  if (url in responses) return Promise.resolve({ data: responses[url] });
  return Promise.reject(new Error(`unexpected GET ${url}`));
}

/** An axios-style error carrying the backend's JSON body. */
export function apiError(detail, status = 422) {
  return Object.assign(new Error(`Request failed with status code ${status}`), {
    response: { status, data: { detail } },
  });
}
