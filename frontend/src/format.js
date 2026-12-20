// Probabilities from calibrated models can round to 100% / 0%; never show those.
export function formatProbability(p) {
  if (p == null || Number.isNaN(p)) return "–";
  if (p >= 0.9995) return ">99.9%";
  if (p <= 0.0005) return "<0.1%";
  return `${(p * 100).toFixed(1)}%`;
}

/**
 * The style models' score is P(FAKE): how strongly the wording resembles the
 * articles from unreliable sites in the training data. Named for what it
 * measures, on every page that shows it.
 */
export const STYLE_SCORE_LABEL = "P(unreliable-source style)";

/**
 * P(FAKE) of a prediction. Saved predictions keep only `confidence`, the
 * probability of the predicted class, so P(FAKE) follows from the verdict.
 */
export function styleProbability({ prediction, confidence, fake_probability: fakeProbability }) {
  if (fakeProbability != null) return fakeProbability;
  if (confidence == null) return null;
  return prediction === "FAKE" ? confidence : 1 - confidence;
}

export function formatMetric(value, digits = 2) {
  if (value == null) return "–";
  return `${(value * 100).toFixed(digits)}%`;
}

export const MODEL_LABELS = {
  logistic: "Logistic Regression",
  svm: "Linear SVM (calibrated)",
  random_forest: "Random Forest",
  naive_bayes: "Naive Bayes (calibrated)",
  bilstm: "BiLSTM",
  distilbert: "DistilBERT",
};

/** The optional neural models: they need PyTorch and are explained per article only. */
export const NEURAL_MODELS = ["bilstm", "distilbert"];

export function apiErrorMessage(error, fallback) {
  const detail = error.response?.data?.detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => d.msg.replace(/^Value error, /, "")).join("\n");
  }
  return detail || fallback;
}

/** Backend timestamps are naive UTC ("2026-12-15T01:07:34"); show local time. */
export function formatDateTime(iso, short = false) {
  if (!iso) return "–";
  const utc = /[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`;
  const date = new Date(utc);
  return short
    ? date.toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" })
    : date.toLocaleString();
}

/** Training durations: seconds below 2 minutes, then minutes (DistilBERT trains for ~40 min). */
export function formatSeconds(seconds) {
  if (seconds == null) return "–";
  return seconds < 120 ? `${seconds.toFixed(1)} s` : `${(seconds / 60).toFixed(1)} min`;
}

/** Milliseconds, with one decimal below 10 ms. */
export function formatMs(ms) {
  if (ms == null) return "–";
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms).toLocaleString()} ms`;
}

const MODEL_ORDER = Object.keys(MODEL_LABELS);

/** Sort rows by the canonical model order (unknown models last). */
export function byModelOrder(getKey = (row) => row.model) {
  const rank = (row) => {
    const i = MODEL_ORDER.indexOf(getKey(row));
    return i === -1 ? MODEL_ORDER.length : i;
  };
  return (a, b) => rank(a) - rank(b);
}
