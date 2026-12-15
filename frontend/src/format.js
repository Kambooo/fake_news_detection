// Probabilities from calibrated models can round to 100% / 0%; never show those.
export function formatProbability(p) {
  if (p == null || Number.isNaN(p)) return "–";
  if (p >= 0.9995) return ">99.9%";
  if (p <= 0.0005) return "<0.1%";
  return `${(p * 100).toFixed(1)}%`;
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
};

export function apiErrorMessage(error, fallback) {
  const detail = error.response?.data?.detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => d.msg.replace(/^Value error, /, "")).join("\n");
  }
  return detail || fallback;
}
