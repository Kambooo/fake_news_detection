import { useState } from "react";
import API from "../api";
import { apiErrorMessage, formatProbability, MODEL_LABELS } from "../format";

const AGREEMENT_TEXT = {
  unanimous: (r) => `All ${r.results.length} models agree: ${r.consensus}`,
  majority: (r) =>
    `Models disagree – majority says ${r.consensus} (${Math.max(r.fake_votes, r.real_votes)} of ${r.results.length})`,
  split: () => "Models are split evenly – no consensus",
};

const AGREEMENT_STYLE = {
  unanimous: "bg-green-50 border-green-300 text-green-800",
  majority: "bg-amber-50 border-amber-300 text-amber-800",
  split: "bg-red-50 border-red-300 text-red-800",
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
    <div className="min-h-screen bg-slate-100 p-8">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-4xl font-bold mb-2">Compare Models</h1>
        <p className="text-gray-600 mb-6">
          Run every model on the same article and see where they agree.
          Comparisons are not saved to history.
        </p>

        <div className="bg-white rounded-2xl shadow p-6">
          <textarea
            className="w-full h-48 border border-gray-300 rounded-xl p-4 focus:outline-none focus:ring-2 focus:ring-blue-500"
            placeholder="Paste a news article here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />

          <button
            onClick={runComparison}
            disabled={loading}
            className="w-full mt-4 bg-blue-600 hover:bg-blue-700 disabled:opacity-60 text-white font-semibold py-3 rounded-xl transition"
          >
            {loading ? "Comparing..." : "Compare All Models"}
          </button>

          {error && (
            <p className="mt-4 text-red-700 whitespace-pre-line">{error}</p>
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
                const isFake = r.prediction === "FAKE";
                return (
                  <div key={r.model} className="bg-white rounded-xl shadow p-6">
                    <h2 className="text-lg font-bold mb-3">
                      {MODEL_LABELS[r.model] ?? r.model}
                    </h2>
                    <p
                      className={`text-3xl font-bold ${isFake ? "text-red-600" : "text-green-600"}`}
                    >
                      {r.prediction}
                    </p>
                    <p className="mt-2">
                      Confidence: {formatProbability(r.confidence)}
                    </p>

                    <div className="mt-4">
                      <div className="flex justify-between text-xs text-gray-500 mb-1">
                        <span>REAL</span>
                        <span>P(FAKE) = {formatProbability(r.fake_probability)}</span>
                        <span>FAKE</span>
                      </div>
                      <div className="relative w-full bg-gradient-to-r from-green-200 to-red-200 rounded-full h-3">
                        <div
                          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-5 bg-slate-800 rounded"
                          style={{ left: `${r.fake_probability * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {result.unavailable_models.length > 0 && (
              <p className="mt-4 text-sm text-gray-600">
                Not loaded:{" "}
                {result.unavailable_models
                  .map((m) => MODEL_LABELS[m] ?? m)
                  .join(", ")}
              </p>
            )}

            <p className="mt-6 text-xs text-gray-500">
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
