import { useState } from "react";
import API from "../api";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatProbability, MODEL_LABELS } from "../format";

const AGREEMENT_TEXT = {
  unanimous: (r) => `All ${r.results.length} models agree: ${r.consensus}`,
  majority: (r) =>
    `Models disagree – majority says ${r.consensus} (${Math.max(r.fake_votes, r.real_votes)} of ${r.results.length})`,
  split: () => "Models are split evenly – no consensus",
};

const AGREEMENT_STYLE = {
  unanimous: "bg-green-50 border-green-300 text-green-800 dark:bg-green-950/40 dark:border-green-800 dark:text-green-200",
  majority: "bg-amber-50 border-amber-300 text-amber-800 dark:bg-amber-950/40 dark:border-amber-800 dark:text-amber-200",
  split: "bg-red-50 border-red-300 text-red-800 dark:bg-red-950/40 dark:border-red-800 dark:text-red-200",
};

function Compare() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runComparison = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError("");

    try {
      const response = await API.post("/compare", { text });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setResult(null);
      setError(apiErrorMessage(err, "Comparison failed. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div>
        <h1 className="page-title">Compare models</h1>
        <p className="page-subtitle">
          Run every model on the same article and see where they agree.
          Each model's result is saved to history, marked as a comparison.
        </p>

        <div className="card">
          <textarea
            className="field h-48 w-full p-4"
            placeholder="Paste a news article here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />

          <button
            onClick={runComparison}
            disabled={loading}
            className="btn-primary mt-4 w-full"
          >
            {loading ? "Comparing..." : "Compare All Models"}
          </button>

          {error && (
            <p className="notice mt-4 whitespace-pre-line">{error}</p>
          )}
        </div>

        {result && (
          <>
            <div
              className={`mt-6 border rounded-xl p-4 text-lg font-semibold ${AGREEMENT_STYLE[result.agreement]}`}
            >
              {AGREEMENT_TEXT[result.agreement](result)}
              <span className="block text-sm font-normal mt-1">
                Average probability of FAKE across models:{" "}
                {formatProbability(result.mean_fake_probability)}
              </span>
            </div>

            <div className="mt-6 grid md:grid-cols-3 gap-6">
              {result.results.map((r) => {
                return (
                  <div key={r.model} className="card">
                    <h2 className="text-lg font-bold mb-3">
                      {MODEL_LABELS[r.model] ?? r.model}
                    </h2>
                    <Verdict value={r.prediction} size="lg" />
                    <p className="mt-2">
                      Confidence: {formatProbability(r.confidence)}
                    </p>

                    <div className="mt-4">
                      <div className="mb-1 flex justify-between text-xs muted">
                        <span>REAL</span>
                        <span>P(FAKE) = {formatProbability(r.fake_probability)}</span>
                        <span>FAKE</span>
                      </div>
                      <div className="relative h-3 w-full rounded-full bg-gradient-to-r from-real/40 to-fake/40">
                        <div
                          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-5 rounded bg-ink ring-2 ring-surface"
                          style={{ left: `${r.fake_probability * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {result.unavailable_models.length > 0 && (
              <p className="mt-4 text-sm muted">
                Not loaded:{" "}
                {result.unavailable_models
                  .map((m) => MODEL_LABELS[m] ?? m)
                  .join(", ")}
              </p>
            )}

            <p className="mt-6 text-xs muted">
              Model agreement is not proof: all models learned from the same
              dataset and can share the same blind spots.
            </p>
          </>
        )}
      </div>
    </div>
  );
}

export default Compare;
